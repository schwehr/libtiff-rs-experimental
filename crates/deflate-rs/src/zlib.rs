// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 1950 zlib stream framing, streaming [`ZlibEncoder`] / [`ZlibDecoder`],
//! and one-shot zlib/raw-DEFLATE compression helpers.

use crate::deflate::{BitWriter, DeflateEngine, resolve_zlib_level};
use crate::error::{
    DEFAULT_MAX_OUTPUT_BYTES, DecoderFormat, DeflateError, Flush, Result, Strategy, StreamProgress,
    StreamStatus, WrapperFormat,
};
use crate::gzip::{GzipHeader, GzipHeaderParser, encode_gzip_header};
use crate::inflate::InflateEngine;

/// Compute RFC 1950 Adler-32 checksum via `tiff_simd::checksum::adler32`.
///
/// Pass `init = 1` for a fresh stream.
#[inline]
#[must_use]
pub fn adler32(init: u32, data: &[u8]) -> u32 {
    tiff_simd::checksum::adler32(init, data)
}

/// Compute IEEE 802.3 CRC-32 checksum via `tiff_simd::checksum::crc32_ieee`.
///
/// Pass `init = 0` for a fresh stream.
#[inline]
#[must_use]
pub fn crc32(init: u32, data: &[u8]) -> u32 {
    tiff_simd::checksum::crc32_ieee(init, data)
}

/// Upper bound on compressed byte count produced by `zlib` single-pass compression.
#[must_use]
pub const fn compress_bound(source_len: usize) -> usize {
    source_len
        .saturating_add(source_len >> 12)
        .saturating_add(source_len >> 14)
        .saturating_add(source_len >> 25)
        .saturating_add(13)
}

/// Upper bound on raw DEFLATE output length for single-pass compression.
#[must_use]
pub const fn raw_compress_bound(source_len: usize) -> usize {
    let blocks = if source_len == 0 {
        1
    } else {
        source_len.div_ceil(65535)
    };
    source_len.saturating_add(blocks.saturating_mul(5))
}

/// Encode the 2-byte RFC 1950 zlib header (`CMF`, `FLG`) with `FCHECK` parity.
#[must_use]
pub fn encode_zlib_header(
    window_bits: u8,
    level: i32,
    strategy: Strategy,
    has_dict: bool,
) -> [u8; 2] {
    let cinfo = window_bits.saturating_sub(8) & 0x0F;
    let cmf = (cinfo << 4) | 8;
    let flevel = if strategy == Strategy::HuffmanOnly || strategy == Strategy::Rle || level < 2 {
        0
    } else if level < 6 {
        1
    } else if level == 6 {
        2
    } else {
        3
    };
    let fdict = u8::from(has_dict) << 5;
    let mut flg = (flevel << 6) | fdict;
    let rem = (u16::from(cmf) * 256 + u16::from(flg)) % 31;
    if rem != 0 {
        flg += (31 - rem) as u8;
    }
    [cmf, flg]
}

/// Validate a 2-byte RFC 1950 zlib header, returning `(window_bits, has_fdict)`.
pub fn parse_zlib_header(cmf: u8, flg: u8, max_window_bits: Option<u8>) -> Result<(u8, bool)> {
    if (cmf & 0x0F) != 8 {
        return Err(DeflateError::CorruptStream(
            "unknown zlib compression method",
        ));
    }
    let cinfo = cmf >> 4;
    if cinfo > 7 {
        return Err(DeflateError::CorruptStream("invalid zlib window size"));
    }
    let win_bits = cinfo + 8;
    if let Some(max_wb) = max_window_bits
        && win_bits > max_wb
    {
        return Err(DeflateError::CorruptStream(
            "zlib window size exceeds configured limit",
        ));
    }
    if !(u16::from(cmf) * 256 + u16::from(flg)).is_multiple_of(31) {
        return Err(DeflateError::CorruptStream("zlib header FCHECK mismatch"));
    }
    let fdict = (flg & 0x20) != 0;
    Ok((win_bits, fdict))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EncodePhase {
    Ready,
    Streaming,
    Finished,
}

/// Streaming stateful compressor supporting RFC 1950 (zlib), RFC 1951 (raw DEFLATE),
/// and RFC 1952 (gzip), levels `0..=9` (`-1` = default `6`), strategies, `deflate_params`,
/// `reset`, and partial input/output slices.
pub struct ZlibEncoder {
    engine: Box<DeflateEngine>,
    writer: BitWriter,
    out_pos: usize,
    format: WrapperFormat,
    phase: EncodePhase,
    header_written: bool,
    dict_adler: Option<u32>,
    gzip_header: GzipHeader,
    checksum: u32,
    total_in: u64,
    total_out: u64,
    last_flushed: bool,
}

impl ZlibEncoder {
    /// Create a streaming `zlib` encoder (`window_bits = 15`, `Strategy::Default`).
    pub fn new(level: i32) -> Result<Self> {
        Self::with_options(level, WrapperFormat::Zlib, 15, Strategy::Default)
    }

    /// Create a streaming `zlib` encoder with an explicit [`Strategy`].
    pub fn with_strategy(level: i32, strategy: Strategy) -> Result<Self> {
        Self::with_options(level, WrapperFormat::Zlib, 15, strategy)
    }

    /// Create a streaming raw DEFLATE encoder (`window_bits = 15`, `Strategy::Default`).
    pub fn new_raw(level: i32) -> Result<Self> {
        Self::with_options(level, WrapperFormat::Raw, 15, Strategy::Default)
    }

    /// Create a streaming gzip encoder (`window_bits = 15`, `Strategy::Default`).
    pub fn new_gzip(level: i32) -> Result<Self> {
        Self::with_options(level, WrapperFormat::Gzip, 15, Strategy::Default)
    }

    /// Create a streaming encoder with full format, `window_bits` (`8..=15`), and strategy control.
    pub fn with_options(
        level: i32,
        format: WrapperFormat,
        window_bits: u8,
        strategy: Strategy,
    ) -> Result<Self> {
        let engine = DeflateEngine::new(level, window_bits, strategy)?;
        let init_check = match format {
            WrapperFormat::Zlib | WrapperFormat::Raw => 1,
            WrapperFormat::Gzip => 0,
        };
        Ok(Self {
            engine: Box::new(engine),
            writer: BitWriter::new(),
            out_pos: 0,
            format,
            phase: EncodePhase::Ready,
            header_written: false,
            dict_adler: None,
            gzip_header: GzipHeader::default(),
            checksum: init_check,
            total_in: 0,
            total_out: 0,
            last_flushed: false,
        })
    }

    /// Configure gzip header metadata before compression begins.
    pub fn set_gzip_header(&mut self, header: GzipHeader) -> Result<()> {
        if self.format != WrapperFormat::Gzip {
            return Err(DeflateError::InvalidStreamState(
                "gzip header is only valid for Gzip format",
            ));
        }
        if self.header_written || self.phase != EncodePhase::Ready {
            return Err(DeflateError::InvalidStreamState(
                "cannot set gzip header after compression started",
            ));
        }
        self.gzip_header = header;
        Ok(())
    }

    /// Set a preset dictionary before feeding data (returns dictionary Adler-32).
    pub fn set_dictionary(&mut self, dict: &[u8]) -> Result<u32> {
        if self.format == WrapperFormat::Gzip {
            return Err(DeflateError::InvalidStreamState(
                "preset dictionary not supported for gzip",
            ));
        }
        if self.phase != EncodePhase::Ready || self.header_written {
            return Err(DeflateError::InvalidStreamState(
                "cannot set dictionary after compression started",
            ));
        }
        let dict_id = adler32(1, dict);
        self.engine.set_dictionary(dict);
        if self.format == WrapperFormat::Zlib {
            self.dict_adler = if dict.is_empty() { None } else { Some(dict_id) };
        }
        Ok(dict_id)
    }

    /// Reset stream state while keeping allocated buffers, level, strategy, and format.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.writer.clear();
        self.out_pos = 0;
        self.phase = EncodePhase::Ready;
        self.header_written = false;
        self.dict_adler = None;
        self.gzip_header = GzipHeader::default();
        self.checksum = match self.format {
            WrapperFormat::Zlib | WrapperFormat::Raw => 1,
            WrapperFormat::Gzip => 0,
        };
        self.total_in = 0;
        self.total_out = 0;
        self.last_flushed = false;
    }

    /// Current compression level (`0..=9`).
    #[must_use]
    pub fn level(&self) -> i32 {
        self.engine.level()
    }

    /// Current compression strategy.
    #[must_use]
    pub fn strategy(&self) -> Strategy {
        self.engine.strategy()
    }

    /// Running Adler-32 (zlib/raw) or CRC-32 (gzip) of all consumed input bytes.
    #[must_use]
    pub const fn checksum(&self) -> u32 {
        self.checksum
    }

    /// Total uncompressed input bytes consumed so far.
    #[must_use]
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Total compressed output bytes emitted to caller buffers so far.
    #[must_use]
    pub const fn total_out(&self) -> u64 {
        self.total_out
    }

    /// Pending output bytes and partial trailing bits (`0..=7`) not yet written to caller output.
    #[must_use]
    pub fn pending(&self) -> (usize, u8) {
        let (bytes, bits) = self.writer.pending();
        (bytes.saturating_sub(self.out_pos), bits)
    }

    /// Worst-case compressed byte count for `source_len` bytes in a single pass.
    #[must_use]
    pub fn compress_bound(&self, source_len: usize) -> usize {
        let wb = self.engine.window_bits();
        let step = if wb < 15 { 1usize << (wb - 1) } else { 16384 };
        let cadence = step.min(self.engine.buf_half());
        let blocks = source_len.max(1).div_ceil(cadence);
        let raw_bound = source_len
            .saturating_add(blocks.saturating_mul(5))
            .saturating_add(2);
        let dict_extra = if self.dict_adler.is_some() { 4 } else { 0 };
        match self.format {
            WrapperFormat::Raw => raw_bound,
            WrapperFormat::Zlib => raw_bound
                .saturating_add(6)
                .saturating_add(dict_extra)
                .max(compress_bound(source_len).saturating_add(dict_extra)),
            WrapperFormat::Gzip => {
                let hdr = &self.gzip_header;
                let extra_len = hdr
                    .extra
                    .as_ref()
                    .map_or(0, |e| 2usize.saturating_add(e.len()));
                let name_len = hdr.name.as_ref().map_or(0, |n| n.len().saturating_add(1));
                let comment_len = hdr
                    .comment
                    .as_ref()
                    .map_or(0, |c| c.len().saturating_add(1));
                let hcrc_len = usize::from(hdr.hcrc) * 2;
                let wrapper = 18usize
                    .saturating_add(extra_len)
                    .saturating_add(name_len)
                    .saturating_add(comment_len)
                    .saturating_add(hcrc_len);
                raw_bound
                    .saturating_add(wrapper)
                    .max(compress_bound(source_len).saturating_add(wrapper.saturating_sub(6)))
            }
        }
    }

    fn ensure_header(&mut self) -> Result<()> {
        if self.header_written {
            return Ok(());
        }
        match self.format {
            WrapperFormat::Raw => {}
            WrapperFormat::Zlib => {
                let hdr = encode_zlib_header(
                    self.engine.window_bits(),
                    self.engine.level(),
                    self.engine.strategy(),
                    self.dict_adler.is_some(),
                );
                self.writer.buf.extend_from_slice(&hdr);
                if let Some(dict_id) = self.dict_adler {
                    self.writer.buf.extend_from_slice(&dict_id.to_be_bytes());
                }
            }
            WrapperFormat::Gzip => {
                encode_gzip_header(&self.gzip_header, self.engine.level(), &mut self.writer.buf)?;
            }
        }
        self.header_written = true;
        Ok(())
    }

    fn drain_to_output(&mut self, output: &mut [u8], out_written: &mut usize) {
        let avail_pending = self.writer.buf.len() - self.out_pos;
        if avail_pending == 0 {
            return;
        }
        let avail_out = output.len() - *out_written;
        if avail_out == 0 {
            return;
        }
        let copy_len = avail_pending.min(avail_out);
        output[*out_written..*out_written + copy_len]
            .copy_from_slice(&self.writer.buf[self.out_pos..self.out_pos + copy_len]);
        *out_written += copy_len;
        self.out_pos += copy_len;
        self.total_out += copy_len as u64;
        if self.out_pos == self.writer.buf.len() {
            self.writer.buf.clear();
            self.out_pos = 0;
        }
    }

    fn write_trailer(&mut self) {
        self.writer.align_to_byte();
        match self.format {
            WrapperFormat::Raw => {}
            WrapperFormat::Zlib => {
                self.writer
                    .buf
                    .extend_from_slice(&self.checksum.to_be_bytes());
            }
            WrapperFormat::Gzip => {
                self.writer
                    .buf
                    .extend_from_slice(&self.checksum.to_le_bytes());
                self.writer
                    .buf
                    .extend_from_slice(&(self.total_in as u32).to_le_bytes());
            }
        }
    }

    /// Dynamically update compression level and strategy mid-stream (`deflateParams` semantics).
    ///
    /// Flushes any previously buffered input as a completed block using the old settings before
    /// switching. If `output` fills before the flush completes, returns `StreamStatus::BufError`
    /// without altering the active level or strategy so the caller may retry with more output space.
    pub fn deflate_params(
        &mut self,
        level: i32,
        strategy: Strategy,
        output: &mut [u8],
    ) -> Result<StreamProgress> {
        let resolved = resolve_zlib_level(level)?;
        if self.phase == EncodePhase::Finished {
            return Err(DeflateError::InvalidStreamState(
                "cannot change parameters on finished stream",
            ));
        }
        let mut produced = 0usize;
        self.drain_to_output(output, &mut produced);
        if self.out_pos < self.writer.buf.len() {
            return Ok(StreamProgress {
                consumed: 0,
                produced,
                status: StreamStatus::BufError,
            });
        }

        let changed =
            i32::from(resolved) != self.engine.level() || strategy != self.engine.strategy();
        if changed && (self.engine.has_buffered_data() || self.phase == EncodePhase::Streaming) {
            self.ensure_header()?;
            self.engine.compress_step(&mut self.writer, true, false);
            self.writer.flush_whole_bytes();
            self.drain_to_output(output, &mut produced);
            if self.out_pos < self.writer.buf.len() {
                return Ok(StreamProgress {
                    consumed: 0,
                    produced,
                    status: StreamStatus::BufError,
                });
            }
        }
        self.engine.set_params(level, strategy)?;
        Ok(StreamProgress {
            consumed: 0,
            produced,
            status: StreamStatus::Ok,
        })
    }

    /// Compress a chunk of `input` into `output` using the requested [`Flush`] mode.
    pub fn compress(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: Flush,
    ) -> Result<StreamProgress> {
        if self.phase == EncodePhase::Finished {
            if self.out_pos < self.writer.buf.len() {
                let mut produced = 0usize;
                self.drain_to_output(output, &mut produced);
                let status = if self.out_pos == self.writer.buf.len() {
                    StreamStatus::StreamEnd
                } else if produced == 0 {
                    StreamStatus::BufError
                } else {
                    StreamStatus::Ok
                };
                return Ok(StreamProgress {
                    consumed: 0,
                    produced,
                    status,
                });
            }
            return Err(DeflateError::InvalidStreamState(
                "compress called after StreamEnd",
            ));
        }

        self.ensure_header()?;
        let mut consumed = 0usize;
        let mut produced = 0usize;

        self.drain_to_output(output, &mut produced);
        if self.out_pos < self.writer.buf.len() {
            let status = if produced == 0 {
                StreamStatus::BufError
            } else {
                StreamStatus::Ok
            };
            return Ok(StreamProgress {
                consumed: 0,
                produced,
                status,
            });
        }

        while consumed < input.len() {
            let fed = self.engine.feed_input(&input[consumed..]);
            if fed > 0 {
                self.phase = EncodePhase::Streaming;
                let chunk = &input[consumed..consumed + fed];
                match self.format {
                    WrapperFormat::Zlib => self.checksum = adler32(self.checksum, chunk),
                    WrapperFormat::Gzip => self.checksum = crc32(self.checksum, chunk),
                    WrapperFormat::Raw => {}
                }
                consumed += fed;
                self.total_in += fed as u64;
                self.last_flushed = false;
            }
            let at_end_of_input = consumed == input.len();
            let do_flush = at_end_of_input && flush != Flush::None;
            let do_final = at_end_of_input && flush == Flush::Finish;
            self.engine
                .compress_step(&mut self.writer, do_flush, do_final);
            self.writer.flush_whole_bytes();
            self.drain_to_output(output, &mut produced);
            if self.out_pos < self.writer.buf.len() {
                break;
            }
        }

        if consumed == input.len() && !self.engine.is_finished() {
            match flush {
                Flush::None => {}
                Flush::Block => {
                    if !self.last_flushed || self.engine.has_buffered_data() {
                        self.engine.compress_step(&mut self.writer, true, false);
                        self.writer.flush_whole_bytes();
                        self.last_flushed = true;
                    }
                }
                Flush::Partial => {
                    if !self.last_flushed || self.engine.has_buffered_data() {
                        self.engine.compress_step(&mut self.writer, true, false);
                        self.writer.write_partial_flush_marker();
                        self.last_flushed = true;
                    }
                }
                Flush::Sync => {
                    if !self.last_flushed || self.engine.has_buffered_data() {
                        self.engine.compress_step(&mut self.writer, true, false);
                        self.writer.write_sync_flush_marker();
                        self.last_flushed = true;
                    }
                }
                Flush::Full => {
                    if !self.last_flushed || self.engine.has_buffered_data() {
                        self.engine.compress_step(&mut self.writer, true, false);
                        self.writer.write_sync_flush_marker();
                        self.engine.clear_history();
                        self.last_flushed = true;
                    }
                }
                Flush::Finish => {
                    self.engine.compress_step(&mut self.writer, true, true);
                    self.write_trailer();
                    self.phase = EncodePhase::Finished;
                }
            }
            self.drain_to_output(output, &mut produced);
        } else if self.engine.is_finished() && self.phase != EncodePhase::Finished {
            self.write_trailer();
            self.phase = EncodePhase::Finished;
            self.drain_to_output(output, &mut produced);
        }

        let status = if self.phase == EncodePhase::Finished && self.out_pos == self.writer.buf.len()
        {
            StreamStatus::StreamEnd
        } else if consumed == 0 && produced == 0 {
            StreamStatus::BufError
        } else {
            StreamStatus::Ok
        };

        Ok(StreamProgress {
            consumed,
            produced,
            status,
        })
    }

    /// Compress an entire `input` slice into a newly allocated `Vec<u8>` and finish the stream.
    pub fn compress_to_vec(&mut self, input: &[u8]) -> Result<Vec<u8>> {
        if self.phase == EncodePhase::Finished {
            return Err(DeflateError::InvalidStreamState(
                "compress called after StreamEnd",
            ));
        }
        self.ensure_header()?;
        let mut out = Vec::with_capacity(self.compress_bound(input.len()).min(2 * 1024 * 1024));
        if self.out_pos < self.writer.buf.len() {
            let chunk = &self.writer.buf[self.out_pos..];
            out.extend_from_slice(chunk);
            self.total_out += chunk.len() as u64;
            self.writer.buf.clear();
            self.out_pos = 0;
        }
        let mut in_off = 0usize;
        while in_off < input.len() {
            let fed = self.engine.feed_input(&input[in_off..]);
            if fed > 0 {
                self.phase = EncodePhase::Streaming;
                let chunk = &input[in_off..in_off + fed];
                match self.format {
                    WrapperFormat::Zlib => self.checksum = adler32(self.checksum, chunk),
                    WrapperFormat::Gzip => self.checksum = crc32(self.checksum, chunk),
                    WrapperFormat::Raw => {}
                }
                in_off += fed;
                self.total_in += fed as u64;
                self.last_flushed = false;
            }
            let at_end = in_off == input.len();
            self.engine.compress_step(&mut self.writer, at_end, at_end);
            self.writer.flush_whole_bytes();
            if !self.writer.buf.is_empty() {
                out.extend_from_slice(&self.writer.buf);
                self.total_out += self.writer.buf.len() as u64;
                self.writer.buf.clear();
            }
        }
        if !self.engine.is_finished() {
            self.engine.compress_step(&mut self.writer, true, true);
        }
        self.write_trailer();
        self.phase = EncodePhase::Finished;
        if !self.writer.buf.is_empty() {
            out.extend_from_slice(&self.writer.buf);
            self.total_out += self.writer.buf.len() as u64;
            self.writer.buf.clear();
        }
        Ok(out)
    }
}

enum DecodePhase {
    AutoDetect0,
    ZlibHeader0,
    ZlibHeader1 { cmf: u8 },
    ZlibDictId { read: usize, buf: [u8; 4] },
    NeedDict(u32),
    GzipHeader,
    Deflate,
    ZlibTrailer { read: usize, buf: [u8; 4] },
    GzipTrailer { read: usize, buf: [u8; 8] },
    Finished,
}

/// Streaming stateful decompressor supporting RFC 1950 (zlib), RFC 1951 (raw DEFLATE),
/// RFC 1952 (gzip), and zlib/gzip auto-detection across arbitrary partial input/output slices.
pub struct ZlibDecoder {
    engine: Box<InflateEngine>,
    format: DecoderFormat,
    active_format: WrapperFormat,
    auto_window_bits: bool,
    phase: DecodePhase,
    gzip_parser: GzipHeaderParser,
    has_gzip_header: bool,
    checksum: u32,
    total_in: u64,
    total_out: u64,
}

impl Default for ZlibDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ZlibDecoder {
    /// Create a streaming `zlib` decoder (`window_bits = 15`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(DecoderFormat::Zlib, 15).expect("valid default zlib decoder options")
    }

    /// Create a streaming raw DEFLATE decoder (`window_bits = 15`).
    pub fn new_raw() -> Result<Self> {
        Self::with_options(DecoderFormat::Raw, 15)
    }

    /// Create a streaming gzip decoder (`window_bits = 15`).
    pub fn new_gzip() -> Result<Self> {
        Self::with_options(DecoderFormat::Gzip, 15)
    }

    /// Create a streaming decoder auto-detecting zlib vs gzip headers.
    pub fn new_auto() -> Result<Self> {
        Self::with_options(DecoderFormat::Auto, 15)
    }

    /// Create a streaming decoder with explicit [`DecoderFormat`] and `window_bits`
    /// (`0` = adopt window size from zlib header, or `8..=15`).
    pub fn with_options(format: DecoderFormat, window_bits: u8) -> Result<Self> {
        let auto_window_bits = window_bits == 0;
        let init_wb = if auto_window_bits { 15 } else { window_bits };
        if !(8..=15).contains(&init_wb) {
            return Err(DeflateError::InvalidWindowBits(i32::from(window_bits)));
        }
        if auto_window_bits && format == DecoderFormat::Raw {
            return Err(DeflateError::InvalidWindowBits(0));
        }
        let engine = InflateEngine::new(init_wb)?;
        let (active_format, phase, checksum) = match format {
            DecoderFormat::Raw => (WrapperFormat::Raw, DecodePhase::Deflate, 1),
            DecoderFormat::Zlib => (WrapperFormat::Zlib, DecodePhase::ZlibHeader0, 1),
            DecoderFormat::Gzip => (WrapperFormat::Gzip, DecodePhase::GzipHeader, 0),
            DecoderFormat::Auto => (WrapperFormat::Zlib, DecodePhase::AutoDetect0, 1),
        };
        Ok(Self {
            engine: Box::new(engine),
            format,
            active_format,
            auto_window_bits,
            phase,
            gzip_parser: GzipHeaderParser::new(),
            has_gzip_header: false,
            checksum,
            total_in: 0,
            total_out: 0,
        })
    }

    /// Configure a cumulative decoded-byte `DoS` upper limit (or `None` to disable).
    pub fn set_max_output_bytes(&mut self, limit: Option<u64>) {
        self.engine.set_max_output_bytes(limit);
    }

    /// Provide the preset dictionary after [`StreamStatus::NeedDict`] (or before raw inflation).
    pub fn set_dictionary(&mut self, dict: &[u8]) -> Result<()> {
        match self.phase {
            DecodePhase::NeedDict(expected) => {
                let actual = adler32(1, dict);
                if actual != expected {
                    return Err(DeflateError::DictionaryMismatch { expected, actual });
                }
                self.engine.set_dictionary(dict);
                self.phase = DecodePhase::Deflate;
                Ok(())
            }
            DecodePhase::Deflate if self.format == DecoderFormat::Raw => {
                self.engine.set_dictionary(dict);
                Ok(())
            }
            _ => Err(DeflateError::InvalidStreamState(
                "dictionary provided in invalid decoder state",
            )),
        }
    }

    /// Reset decoder state while retaining allocated tables, window, format, and limits.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.gzip_parser.reset();
        self.has_gzip_header = false;
        self.total_in = 0;
        self.total_out = 0;
        let (active_format, phase, checksum) = match self.format {
            DecoderFormat::Raw => (WrapperFormat::Raw, DecodePhase::Deflate, 1),
            DecoderFormat::Zlib => (WrapperFormat::Zlib, DecodePhase::ZlibHeader0, 1),
            DecoderFormat::Gzip => (WrapperFormat::Gzip, DecodePhase::GzipHeader, 0),
            DecoderFormat::Auto => (WrapperFormat::Zlib, DecodePhase::AutoDetect0, 1),
        };
        self.active_format = active_format;
        self.phase = phase;
        self.checksum = checksum;
    }

    /// Return the parsed gzip header once gzip header parsing has completed.
    #[must_use]
    pub fn gzip_header(&self) -> Option<&GzipHeader> {
        if self.has_gzip_header {
            Some(self.gzip_parser.parsed_header())
        } else {
            None
        }
    }

    /// Running Adler-32 (zlib/raw) or CRC-32 (gzip) of decoded bytes so far.
    #[must_use]
    pub const fn checksum(&self) -> u32 {
        self.checksum
    }

    /// Total compressed input bytes consumed so far.
    #[must_use]
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Total uncompressed output bytes produced so far.
    #[must_use]
    pub const fn total_out(&self) -> u64 {
        self.total_out
    }

    /// Unused bit count (`0..=7`) left in the last consumed DEFLATE byte.
    #[must_use]
    pub fn unused_bits(&self) -> u8 {
        self.engine.unused_bits()
    }

    /// Decompress a chunk from `input` into `output`.
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<StreamProgress> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;

        loop {
            match self.phase {
                DecodePhase::AutoDetect0 => {
                    if in_pos >= input.len() {
                        break;
                    }
                    let b = input[in_pos];
                    if b == 0x1F {
                        self.active_format = WrapperFormat::Gzip;
                        self.checksum = 0;
                        self.phase = DecodePhase::GzipHeader;
                    } else {
                        self.active_format = WrapperFormat::Zlib;
                        self.checksum = 1;
                        self.phase = DecodePhase::ZlibHeader0;
                    }
                }
                DecodePhase::ZlibHeader0 => {
                    if in_pos >= input.len() {
                        break;
                    }
                    let cmf = input[in_pos];
                    in_pos += 1;
                    self.phase = DecodePhase::ZlibHeader1 { cmf };
                }
                DecodePhase::ZlibHeader1 { cmf } => {
                    if in_pos >= input.len() {
                        break;
                    }
                    let flg = input[in_pos];
                    in_pos += 1;
                    let max_wb = if self.auto_window_bits {
                        None
                    } else {
                        Some(self.engine.window_bits())
                    };
                    let (hdr_wb, fdict) = parse_zlib_header(cmf, flg, max_wb)?;
                    if self.auto_window_bits {
                        self.engine.reset_window_bits(hdr_wb)?;
                    }
                    if fdict {
                        self.phase = DecodePhase::ZlibDictId {
                            read: 0,
                            buf: [0; 4],
                        };
                    } else {
                        self.phase = DecodePhase::Deflate;
                    }
                }
                DecodePhase::ZlibDictId { mut read, mut buf } => {
                    while read < 4 && in_pos < input.len() {
                        buf[read] = input[in_pos];
                        read += 1;
                        in_pos += 1;
                    }
                    if read < 4 {
                        self.phase = DecodePhase::ZlibDictId { read, buf };
                        break;
                    }
                    let dict_id = u32::from_be_bytes(buf);
                    self.phase = DecodePhase::NeedDict(dict_id);
                    self.total_in += in_pos as u64;
                    return Ok(StreamProgress {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::NeedDict(dict_id),
                    });
                }
                DecodePhase::NeedDict(dict_id) => {
                    return Ok(StreamProgress {
                        consumed: in_pos,
                        produced: out_pos,
                        status: StreamStatus::NeedDict(dict_id),
                    });
                }
                DecodePhase::GzipHeader => {
                    let done = self.gzip_parser.step(input, &mut in_pos)?;
                    if !done {
                        break;
                    }
                    self.has_gzip_header = true;
                    self.phase = DecodePhase::Deflate;
                }
                DecodePhase::Deflate => {
                    let (used, written, done) = self
                        .engine
                        .decompress(&input[in_pos..], &mut output[out_pos..])?;
                    if written > 0 {
                        let chunk = &output[out_pos..out_pos + written];
                        match self.active_format {
                            WrapperFormat::Zlib => self.checksum = adler32(self.checksum, chunk),
                            WrapperFormat::Gzip => self.checksum = crc32(self.checksum, chunk),
                            WrapperFormat::Raw => {}
                        }
                        out_pos += written;
                        self.total_out += written as u64;
                    }
                    in_pos += used;
                    if done {
                        match self.active_format {
                            WrapperFormat::Raw => {
                                self.phase = DecodePhase::Finished;
                                break;
                            }
                            WrapperFormat::Zlib => {
                                self.phase = DecodePhase::ZlibTrailer {
                                    read: 0,
                                    buf: [0; 4],
                                };
                            }
                            WrapperFormat::Gzip => {
                                self.phase = DecodePhase::GzipTrailer {
                                    read: 0,
                                    buf: [0; 8],
                                };
                            }
                        }
                    } else {
                        break;
                    }
                }
                DecodePhase::ZlibTrailer { mut read, mut buf } => {
                    while read < 4 && in_pos < input.len() {
                        buf[read] = input[in_pos];
                        read += 1;
                        in_pos += 1;
                    }
                    if read < 4 {
                        self.phase = DecodePhase::ZlibTrailer { read, buf };
                        break;
                    }
                    let expected = u32::from_be_bytes(buf);
                    if expected != self.checksum {
                        return Err(DeflateError::CorruptStream(
                            "zlib Adler-32 checksum mismatch",
                        ));
                    }
                    self.phase = DecodePhase::Finished;
                    break;
                }
                DecodePhase::GzipTrailer { mut read, mut buf } => {
                    while read < 8 && in_pos < input.len() {
                        buf[read] = input[in_pos];
                        read += 1;
                        in_pos += 1;
                    }
                    if read < 8 {
                        self.phase = DecodePhase::GzipTrailer { read, buf };
                        break;
                    }
                    let expected_crc = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                    let expected_isize = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                    if expected_crc != self.checksum {
                        return Err(DeflateError::CorruptStream("gzip CRC-32 checksum mismatch"));
                    }
                    if expected_isize != (self.total_out as u32) {
                        return Err(DeflateError::CorruptStream("gzip ISIZE length mismatch"));
                    }
                    self.phase = DecodePhase::Finished;
                    break;
                }
                DecodePhase::Finished => break,
            }
        }

        self.total_in += in_pos as u64;
        let status = if matches!(self.phase, DecodePhase::Finished) {
            StreamStatus::StreamEnd
        } else if in_pos == 0 && out_pos == 0 {
            StreamStatus::BufError
        } else {
            StreamStatus::Ok
        };
        Ok(StreamProgress {
            consumed: in_pos,
            produced: out_pos,
            status,
        })
    }

    /// Decompress an entire stream into a `Vec<u8>`, enforcing [`DEFAULT_MAX_OUTPUT_BYTES`]
    /// whenever no explicit `max_output_bytes` limit is configured on this decoder.
    pub fn decompress_to_vec(&mut self, input: &[u8]) -> Result<Vec<u8>> {
        let limit = self
            .engine
            .max_output_bytes()
            .map_or(Some(DEFAULT_MAX_OUTPUT_BYTES), |v| {
                Some(usize::try_from(v).unwrap_or(usize::MAX))
            });
        self.decompress_to_vec_with_limit(input, limit)
    }

    /// Decompress an entire stream into a `Vec<u8>` with an explicit byte cap (`None` = unlimited).
    pub fn decompress_to_vec_with_limit(
        &mut self,
        input: &[u8],
        limit: Option<usize>,
    ) -> Result<Vec<u8>> {
        let prev_limit = self.engine.max_output_bytes();
        self.engine.set_max_output_bytes(limit.map(|v| v as u64));
        let res = self.decompress_to_vec_inner(input, limit);
        self.engine.set_max_output_bytes(prev_limit);
        res
    }

    fn decompress_to_vec_inner(&mut self, input: &[u8], limit: Option<usize>) -> Result<Vec<u8>> {
        let cap_limit = limit.unwrap_or(usize::MAX);
        let init_cap = if cap_limit == 0 {
            0
        } else {
            (input.len().saturating_mul(3))
                .clamp(4096, 16 * 1024 * 1024)
                .min(cap_limit)
        };
        let mut out = vec![0u8; init_cap];
        let mut written = 0usize;
        let mut in_off = 0usize;
        loop {
            if written == out.len() {
                if written < cap_limit {
                    let grow = out.len().max(4096);
                    let next_len = out.len().saturating_add(grow).min(cap_limit);
                    out.resize(next_len, 0);
                } else {
                    let mut probe = [0u8; 1];
                    let prog = self.decompress(&input[in_off..], &mut probe)?;
                    in_off += prog.consumed;
                    match prog.status {
                        StreamStatus::StreamEnd => {
                            out.truncate(written);
                            return Ok(out);
                        }
                        StreamStatus::Ok => {}
                        StreamStatus::NeedDict(adler32) => {
                            return Err(DeflateError::NeedDictionary { adler32 });
                        }
                        StreamStatus::BufError => {
                            return Err(DeflateError::CorruptStream("unexpected end of stream"));
                        }
                    }
                    continue;
                }
            }
            let prog = self.decompress(&input[in_off..], &mut out[written..])?;
            in_off += prog.consumed;
            written += prog.produced;
            match prog.status {
                StreamStatus::StreamEnd => {
                    out.truncate(written);
                    return Ok(out);
                }
                StreamStatus::Ok => {}
                StreamStatus::NeedDict(adler32) => {
                    return Err(DeflateError::NeedDictionary { adler32 });
                }
                StreamStatus::BufError => {
                    return Err(DeflateError::CorruptStream("unexpected end of stream"));
                }
            }
        }
    }
}

/// Compress `input` into a standalone RFC 1950 zlib byte vector (`level` `-1..=9`).
pub fn zlib_compress(input: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new(level)?;
    enc.compress_to_vec(input)
}

/// Decompress an RFC 1950 zlib byte slice into a `Vec<u8>` bounded by [`DEFAULT_MAX_OUTPUT_BYTES`].
pub fn zlib_decompress(input: &[u8]) -> Result<Vec<u8>> {
    zlib_decompress_with_limit(input, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Decompress an RFC 1950 zlib byte slice into a `Vec<u8>` with an explicit byte cap.
pub fn zlib_decompress_with_limit(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut dec = ZlibDecoder::new();
    dec.set_max_output_bytes(Some(max_output_bytes as u64));
    dec.decompress_to_vec(input)
}

/// Compress `input` into a standalone raw RFC 1951 DEFLATE byte vector (`level` `-1..=9`).
pub fn deflate_compress(input: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new_raw(level)?;
    enc.compress_to_vec(input)
}

/// Decompress a raw RFC 1951 DEFLATE slice into a `Vec<u8>` bounded by [`DEFAULT_MAX_OUTPUT_BYTES`].
pub fn deflate_decompress(input: &[u8]) -> Result<Vec<u8>> {
    deflate_decompress_with_limit(input, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Decompress a raw RFC 1951 DEFLATE slice into a `Vec<u8>` with an explicit byte cap.
pub fn deflate_decompress_with_limit(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut dec = ZlibDecoder::new_raw()?;
    dec.set_max_output_bytes(Some(max_output_bytes as u64));
    dec.decompress_to_vec(input)
}
