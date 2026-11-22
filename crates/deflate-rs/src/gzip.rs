// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 1952 gzip header/trailer parsing, encoding, and one-shot compression/decompression.

use crate::error::{DEFAULT_MAX_OUTPUT_BYTES, DeflateError, Result};
use crate::zlib::{ZlibDecoder, ZlibEncoder};

const GZIP_ID1: u8 = 0x1F;
const GZIP_ID2: u8 = 0x8B;
const GZIP_CM_DEFLATE: u8 = 8;
const FLAG_TEXT: u8 = 0x01;
const FLAG_HCRC: u8 = 0x02;
const FLAG_EXTRA: u8 = 0x04;
const FLAG_NAME: u8 = 0x08;
const FLAG_COMMENT: u8 = 0x10;
const FLAG_RESERVED: u8 = 0xE0;

/// Maximum length accepted for stored optional gzip `FNAME` or `FCOMMENT` metadata.
pub const MAX_GZIP_HEADER_FIELD: usize = 65535;

/// RFC 1952 gzip member header metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GzipHeader {
    /// Hint indicating uncompressed payload is probably ASCII text (`FTEXT`).
    pub text: bool,
    /// Modification timestamp in seconds since Unix epoch (`MTIME`).
    pub mtime: u32,
    /// Extra compression flags (`XFL`: `2` max compression, `4` fastest, `0` other).
    pub xfl: u8,
    /// Operating system identifier (`3` Unix, `255` unknown).
    pub os: u8,
    /// Optional `FEXTRA` subfield payload (up to `65535` bytes).
    pub extra: Option<Vec<u8>>,
    /// Optional original filename (`FNAME`, must not contain interior NUL bytes).
    pub name: Option<Vec<u8>>,
    /// Optional file comment (`FCOMMENT`, must not contain interior NUL bytes).
    pub comment: Option<Vec<u8>>,
    /// Whether a 16-bit header CRC (`FHCRC`) is present or should be emitted.
    pub hcrc: bool,
}

impl Default for GzipHeader {
    fn default() -> Self {
        Self {
            text: false,
            mtime: 0,
            xfl: 0,
            os: 255,
            extra: None,
            name: None,
            comment: None,
            hcrc: false,
        }
    }
}

/// Encode an RFC 1952 gzip header into `out`, returning the encoded byte length.
pub fn encode_gzip_header(header: &GzipHeader, level: i32, out: &mut Vec<u8>) -> Result<()> {
    if let Some(extra) = &header.extra
        && extra.len() > 65535
    {
        return Err(DeflateError::InvalidParameter(
            "gzip FEXTRA exceeds 65535 bytes",
        ));
    }
    if let Some(name) = &header.name
        && name.contains(&0)
    {
        return Err(DeflateError::InvalidParameter(
            "gzip FNAME contains interior NUL byte",
        ));
    }
    if let Some(comment) = &header.comment
        && comment.contains(&0)
    {
        return Err(DeflateError::InvalidParameter(
            "gzip FCOMMENT contains interior NUL byte",
        ));
    }

    let start = out.len();
    let mut flg = 0u8;
    if header.text {
        flg |= FLAG_TEXT;
    }
    if header.hcrc {
        flg |= FLAG_HCRC;
    }
    if header.extra.is_some() {
        flg |= FLAG_EXTRA;
    }
    if header.name.is_some() {
        flg |= FLAG_NAME;
    }
    if header.comment.is_some() {
        flg |= FLAG_COMMENT;
    }
    let xfl = if header.xfl != 0 {
        header.xfl
    } else if level >= 9 {
        2
    } else if level == 1 {
        4
    } else {
        0
    };

    out.push(GZIP_ID1);
    out.push(GZIP_ID2);
    out.push(GZIP_CM_DEFLATE);
    out.push(flg);
    out.extend_from_slice(&header.mtime.to_le_bytes());
    out.push(xfl);
    out.push(header.os);

    if let Some(extra) = &header.extra {
        out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        out.extend_from_slice(extra);
    }
    if let Some(name) = &header.name {
        out.extend_from_slice(name);
        out.push(0);
    }
    if let Some(comment) = &header.comment {
        out.extend_from_slice(comment);
        out.push(0);
    }
    if header.hcrc {
        let crc16 = (tiff_simd::checksum::crc32_ieee(0, &out[start..]) & 0xFFFF) as u16;
        out.extend_from_slice(&crc16.to_le_bytes());
    }
    Ok(())
}

/// Parse an RFC 1952 gzip header from a complete buffer, returning `(header, payload_offset)`.
pub fn parse_gzip_header_slice(input: &[u8]) -> Result<(GzipHeader, usize)> {
    if input.len() < 10 {
        return Err(DeflateError::CorruptStream("truncated gzip header"));
    }
    if input[0] != GZIP_ID1 || input[1] != GZIP_ID2 {
        return Err(DeflateError::CorruptStream("invalid gzip magic bytes"));
    }
    if input[2] != GZIP_CM_DEFLATE {
        return Err(DeflateError::CorruptStream(
            "unsupported gzip compression method",
        ));
    }
    let flg = input[3];
    if (flg & FLAG_RESERVED) != 0 {
        return Err(DeflateError::CorruptStream(
            "reserved gzip header flags set",
        ));
    }
    let mtime = u32::from_le_bytes([input[4], input[5], input[6], input[7]]);
    let xfl = input[8];
    let os = input[9];
    let mut pos = 10usize;

    let extra = if (flg & FLAG_EXTRA) != 0 {
        if pos + 2 > input.len() {
            return Err(DeflateError::CorruptStream("truncated gzip FEXTRA length"));
        }
        let xlen = usize::from(u16::from_le_bytes([input[pos], input[pos + 1]]));
        pos += 2;
        if pos + xlen > input.len() {
            return Err(DeflateError::CorruptStream("truncated gzip FEXTRA payload"));
        }
        let v = input[pos..pos + xlen].to_vec();
        pos += xlen;
        Some(v)
    } else {
        None
    };

    let name = if (flg & FLAG_NAME) != 0 {
        let nul = input[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or(DeflateError::CorruptStream("unterminated gzip FNAME"))?;
        if nul > MAX_GZIP_HEADER_FIELD {
            return Err(DeflateError::CorruptStream(
                "gzip FNAME exceeds maximum length",
            ));
        }
        let v = input[pos..pos + nul].to_vec();
        pos += nul + 1;
        Some(v)
    } else {
        None
    };

    let comment = if (flg & FLAG_COMMENT) != 0 {
        let nul = input[pos..]
            .iter()
            .position(|&b| b == 0)
            .ok_or(DeflateError::CorruptStream("unterminated gzip FCOMMENT"))?;
        if nul > MAX_GZIP_HEADER_FIELD {
            return Err(DeflateError::CorruptStream(
                "gzip FCOMMENT exceeds maximum length",
            ));
        }
        let v = input[pos..pos + nul].to_vec();
        pos += nul + 1;
        Some(v)
    } else {
        None
    };

    let hcrc = (flg & FLAG_HCRC) != 0;
    if hcrc {
        if pos + 2 > input.len() {
            return Err(DeflateError::CorruptStream("truncated gzip FHCRC"));
        }
        let expected = u16::from_le_bytes([input[pos], input[pos + 1]]);
        let actual = (tiff_simd::checksum::crc32_ieee(0, &input[..pos]) & 0xFFFF) as u16;
        if actual != expected {
            return Err(DeflateError::CorruptStream("gzip header CRC16 mismatch"));
        }
        pos += 2;
    }

    Ok((
        GzipHeader {
            text: (flg & FLAG_TEXT) != 0,
            mtime,
            xfl,
            os,
            extra,
            name,
            comment,
            hcrc,
        },
        pos,
    ))
}

/// Streaming gzip header parser used by [`ZlibDecoder`](crate::zlib::ZlibDecoder).
pub(crate) struct GzipHeaderParser {
    fixed: [u8; 10],
    fixed_len: usize,
    phase: GzipParsePhase,
    xlen: usize,
    header_crc: u32,
    hcrc_bytes: [u8; 2],
    hcrc_len: usize,
    out_header: GzipHeader,
    field_buf: Vec<u8>,
}

#[derive(Clone, Copy)]
enum GzipParsePhase {
    Fixed,
    ExtraLen0,
    ExtraLen1,
    ExtraData,
    Name,
    Comment,
    Hcrc,
}

impl GzipHeaderParser {
    pub(crate) fn new() -> Self {
        Self {
            fixed: [0; 10],
            fixed_len: 0,
            phase: GzipParsePhase::Fixed,
            xlen: 0,
            header_crc: 0,
            hcrc_bytes: [0; 2],
            hcrc_len: 0,
            out_header: GzipHeader::default(),
            field_buf: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.fixed_len = 0;
        self.phase = GzipParsePhase::Fixed;
        self.xlen = 0;
        self.header_crc = 0;
        self.hcrc_len = 0;
        self.out_header = GzipHeader::default();
        self.field_buf.clear();
    }

    pub(crate) fn parsed_header(&self) -> &GzipHeader {
        &self.out_header
    }

    pub(crate) fn step(&mut self, input: &[u8], in_pos: &mut usize) -> Result<bool> {
        while *in_pos < input.len() {
            let b = input[*in_pos];
            match self.phase {
                GzipParsePhase::Fixed => {
                    self.fixed[self.fixed_len] = b;
                    self.fixed_len += 1;
                    *in_pos += 1;
                    if self.fixed_len == 1 && b != GZIP_ID1 {
                        return Err(DeflateError::CorruptStream("invalid gzip ID1 byte"));
                    }
                    if self.fixed_len == 2 && b != GZIP_ID2 {
                        return Err(DeflateError::CorruptStream("invalid gzip ID2 byte"));
                    }
                    if self.fixed_len == 3 && b != GZIP_CM_DEFLATE {
                        return Err(DeflateError::CorruptStream(
                            "unsupported gzip compression method",
                        ));
                    }
                    if self.fixed_len == 4 && (b & FLAG_RESERVED) != 0 {
                        return Err(DeflateError::CorruptStream(
                            "reserved gzip header flags set",
                        ));
                    }
                    if self.fixed_len == 10 {
                        let flg = self.fixed[3];
                        self.out_header.text = (flg & FLAG_TEXT) != 0;
                        self.out_header.mtime = u32::from_le_bytes([
                            self.fixed[4],
                            self.fixed[5],
                            self.fixed[6],
                            self.fixed[7],
                        ]);
                        self.out_header.xfl = self.fixed[8];
                        self.out_header.os = self.fixed[9];
                        self.out_header.hcrc = (flg & FLAG_HCRC) != 0;
                        if self.out_header.hcrc {
                            self.header_crc = tiff_simd::checksum::crc32_ieee(0, &self.fixed);
                        }
                        if self.advance_from_flags(flg) {
                            return Ok(true);
                        }
                    }
                }
                GzipParsePhase::ExtraLen0 => {
                    if self.out_header.hcrc {
                        self.header_crc = tiff_simd::checksum::crc32_ieee(self.header_crc, &[b]);
                    }
                    self.xlen = usize::from(b);
                    *in_pos += 1;
                    self.phase = GzipParsePhase::ExtraLen1;
                }
                GzipParsePhase::ExtraLen1 => {
                    if self.out_header.hcrc {
                        self.header_crc = tiff_simd::checksum::crc32_ieee(self.header_crc, &[b]);
                    }
                    self.xlen |= usize::from(b) << 8;
                    *in_pos += 1;
                    self.field_buf.clear();
                    if self.xlen == 0 {
                        self.out_header.extra = Some(Vec::new());
                        if self.advance_after_extra() {
                            return Ok(true);
                        }
                    } else {
                        self.phase = GzipParsePhase::ExtraData;
                    }
                }
                GzipParsePhase::ExtraData => {
                    let take = (self.xlen - self.field_buf.len()).min(input.len() - *in_pos);
                    let chunk = &input[*in_pos..*in_pos + take];
                    if self.out_header.hcrc {
                        self.header_crc = tiff_simd::checksum::crc32_ieee(self.header_crc, chunk);
                    }
                    self.field_buf.extend_from_slice(chunk);
                    *in_pos += take;
                    if self.field_buf.len() == self.xlen {
                        self.out_header.extra = Some(core::mem::take(&mut self.field_buf));
                        if self.advance_after_extra() {
                            return Ok(true);
                        }
                    }
                }
                GzipParsePhase::Name => {
                    if self.out_header.hcrc {
                        self.header_crc = tiff_simd::checksum::crc32_ieee(self.header_crc, &[b]);
                    }
                    *in_pos += 1;
                    if b == 0 {
                        self.out_header.name = Some(core::mem::take(&mut self.field_buf));
                        if self.advance_after_name() {
                            return Ok(true);
                        }
                    } else {
                        if self.field_buf.len() >= MAX_GZIP_HEADER_FIELD {
                            return Err(DeflateError::CorruptStream(
                                "gzip FNAME exceeds maximum length",
                            ));
                        }
                        self.field_buf.push(b);
                    }
                }
                GzipParsePhase::Comment => {
                    if self.out_header.hcrc {
                        self.header_crc = tiff_simd::checksum::crc32_ieee(self.header_crc, &[b]);
                    }
                    *in_pos += 1;
                    if b == 0 {
                        self.out_header.comment = Some(core::mem::take(&mut self.field_buf));
                        if self.advance_after_comment() {
                            return Ok(true);
                        }
                    } else {
                        if self.field_buf.len() >= MAX_GZIP_HEADER_FIELD {
                            return Err(DeflateError::CorruptStream(
                                "gzip FCOMMENT exceeds maximum length",
                            ));
                        }
                        self.field_buf.push(b);
                    }
                }
                GzipParsePhase::Hcrc => {
                    self.hcrc_bytes[self.hcrc_len] = b;
                    self.hcrc_len += 1;
                    *in_pos += 1;
                    if self.hcrc_len == 2 {
                        let expected = u16::from_le_bytes(self.hcrc_bytes);
                        let actual = (self.header_crc & 0xFFFF) as u16;
                        if actual != expected {
                            return Err(DeflateError::CorruptStream("gzip header CRC16 mismatch"));
                        }
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    fn advance_from_flags(&mut self, flg: u8) -> bool {
        if (flg & FLAG_EXTRA) != 0 {
            self.phase = GzipParsePhase::ExtraLen0;
            false
        } else {
            self.advance_after_extra()
        }
    }

    fn advance_after_extra(&mut self) -> bool {
        let flg = self.fixed[3];
        if (flg & FLAG_NAME) != 0 {
            self.field_buf.clear();
            self.phase = GzipParsePhase::Name;
            false
        } else {
            self.advance_after_name()
        }
    }

    fn advance_after_name(&mut self) -> bool {
        let flg = self.fixed[3];
        if (flg & FLAG_COMMENT) != 0 {
            self.field_buf.clear();
            self.phase = GzipParsePhase::Comment;
            false
        } else {
            self.advance_after_comment()
        }
    }

    fn advance_after_comment(&mut self) -> bool {
        let flg = self.fixed[3];
        if (flg & FLAG_HCRC) != 0 {
            self.phase = GzipParsePhase::Hcrc;
            false
        } else {
            true
        }
    }
}

/// Compress `input` into a standalone RFC 1952 gzip byte vector using streaming `ZlibEncoder`.
pub fn gzip_compress(input: &[u8], level: i32) -> Result<Vec<u8>> {
    gzip_compress_with_header(input, level, &GzipHeader::default())
}

/// Compress `input` into an RFC 1952 gzip stream carrying an explicit [`GzipHeader`].
pub fn gzip_compress_with_header(input: &[u8], level: i32, header: &GzipHeader) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new_gzip(level)?;
    enc.set_gzip_header(header.clone())?;
    enc.compress_to_vec(input)
}

/// Decompress a single RFC 1952 gzip member into a `Vec<u8>` bounded by [`DEFAULT_MAX_OUTPUT_BYTES`].
pub fn gzip_decompress(input: &[u8]) -> Result<Vec<u8>> {
    gzip_decompress_with_limit(input, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Decompress a single RFC 1952 gzip member into a `Vec<u8>` with an explicit byte cap.
pub fn gzip_decompress_with_limit(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut dec = ZlibDecoder::new_gzip()?;
    dec.set_max_output_bytes(Some(max_output_bytes as u64));
    dec.decompress_to_vec(input)
}
