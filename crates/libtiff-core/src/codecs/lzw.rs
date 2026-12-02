// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! TIFF `LZW` (`COMPRESSION_LZW = 5`) encoder and decoder with legacy quirk fallback
//! and strict malformed-stream guards.

use std::sync::Arc;

use crate::codec_bridge::{OutputBudgetGuard, TrackedSlot, check_decompression_budget_resolved};
use crate::codecs::{Codec, CodecParams};
use crate::common::{AllocTracker, OpenOptions, Result, TiffError, compression};

const BITS_MIN: u8 = 9;
const BITS_MAX: u8 = 12;
const CODE_CLEAR: u16 = 256;
const CODE_EOI: u16 = 257;
const CODE_FIRST: u16 = 258;
const CSIZE: usize = 4096;
const HSIZE: usize = 8192;
const HMASK: usize = HSIZE - 1;
const HSHIFT: u32 = 32 - HSIZE.trailing_zeros();
const IS_CONST_BIT: u64 = 1u64 << 63;
const NO_CODE: u16 = u16::MAX;
const DEFAULT_OPEN_OPTIONS: OpenOptions = OpenOptions {
    max_single_mem_alloc: None,
    max_cumulated_mem_alloc: None,
    max_compression_ratio: None,
    strip_chop: true,
};

/// Bitstream and width-bump variant used while decoding a TIFF `LZW` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LzwDecodeMode {
    /// Automatically select standard `MSB-first` early-change or legacy `LSB-first`
    /// (`data[0] == 0x00 && (data[1] & 1) != 0`).
    #[default]
    Auto,
    /// Standard TIFF 6.0 `MSB-first` bitstream with early-change width bump (`free_ent == maxcode`).
    StandardMsb,
    /// Legacy `MSB-first` bitstream without early-change width bump (`free_ent > maxcode`).
    LegacyMsbNoEarlyChange,
    /// Legacy `LSB-first` (`LZWDecodeCompat`) bitstream without early-change width bump.
    LegacyLsbCompat,
}

#[inline]
const fn max_code_for_bits(nbits: u8) -> u16 {
    (1u16 << nbits) - 1
}

trait LzwBitOrder {
    fn extract_u32(bytes: [u8; 4], boff: u32, nbits: u8, maxcode: u16) -> u16;
}

struct MsbBitOrder;

impl LzwBitOrder for MsbBitOrder {
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    fn extract_u32(bytes: [u8; 4], boff: u32, nbits: u8, _maxcode: u16) -> u16 {
        let w = u32::from_be_bytes(bytes);
        ((w << boff) >> (32 - u32::from(nbits))) as u16
    }
}

struct LsbBitOrder;

impl LzwBitOrder for LsbBitOrder {
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    fn extract_u32(bytes: [u8; 4], boff: u32, _nbits: u8, maxcode: u16) -> u16 {
        let w = u32::from_le_bytes(bytes);
        ((w >> boff) & u32::from(maxcode)) as u16
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::cast_possible_truncation)]
fn read_lzw_code_tail<O: LzwBitOrder>(
    input: &[u8],
    bit_pos: usize,
    nbits: u8,
    maxcode: u16,
) -> u32 {
    let need_end = bit_pos + usize::from(nbits);
    if need_end > input.len().saturating_mul(8) {
        return u32::MAX;
    }
    let byte_pos = bit_pos >> 3;
    let boff = (bit_pos & 7) as u32;
    let mut buf = [0u8; 4];
    let rem = input.len() - byte_pos;
    buf[..rem].copy_from_slice(&input[byte_pos..]);
    u32::from(O::extract_u32(buf, boff, nbits, maxcode))
}

struct MsbBitWriter<'a> {
    out: &'a mut Vec<u8>,
    guard: Option<&'a mut OutputBudgetGuard>,
    // Valid bits are MSB-aligned at bit 63 (`bits_in_buf` in `0..64`); lower bits are 0.
    bit_buf: u64,
    bits_in_buf: u8,
}

impl MsbBitWriter<'_> {
    #[inline]
    fn write_initial_clear(&mut self) {
        self.bit_buf = u64::from(CODE_CLEAR) << (64 - BITS_MIN);
        self.bits_in_buf = BITS_MIN;
    }

    #[inline]
    fn ensure_bytes(&mut self, additional: usize) -> Result<()> {
        if let Some(guard) = self.guard.as_deref_mut() {
            return guard.ensure_capacity(self.out, additional);
        }
        self.out.reserve(additional);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn ensure_bytes_cold(&mut self, additional: usize) -> Result<()> {
        self.ensure_bytes(additional)
    }

    #[cold]
    #[inline(never)]
    fn reserve_uncapped_cold(&mut self, additional: usize) {
        self.out.reserve(additional);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_code(&mut self, code: u16, nbits: u8) -> Result<()> {
        self.write_code_mode::<false>(code, nbits)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_code_mode<const UNCAPPED: bool>(&mut self, code: u16, nbits: u8) -> Result<()> {
        let new_bits = self.bits_in_buf + nbits;
        if new_bits < 64 {
            self.bit_buf |= u64::from(code) << (64 - new_bits);
            self.bits_in_buf = new_bits;
            return Ok(());
        }
        let overflow = new_bits - 64;
        let full = self.bit_buf | (u64::from(code) >> overflow);
        if self.out.capacity() - self.out.len() < 8 {
            if UNCAPPED {
                self.reserve_uncapped_cold(8);
            } else {
                self.ensure_bytes_cold(8)?;
            }
        }
        self.out.extend_from_slice(&full.to_be_bytes());
        self.bit_buf = if overflow > 0 {
            u64::from(code) << (64 - overflow)
        } else {
            0
        };
        self.bits_in_buf = overflow;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    fn flush(&mut self) -> Result<()> {
        let tail_bytes = usize::from(self.bits_in_buf.div_ceil(8));
        if tail_bytes > 0 {
            self.ensure_bytes(tail_bytes)?;
        }
        while self.bits_in_buf >= 8 {
            self.out.push((self.bit_buf >> 56) as u8);
            self.bit_buf <<= 8;
            self.bits_in_buf -= 8;
        }
        if self.bits_in_buf > 0 {
            self.out.push((self.bit_buf >> 56) as u8);
            self.bit_buf = 0;
            self.bits_in_buf = 0;
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct DecodeTables {
    // Packed `u64`: `offset(u32) | (length(u16) << 32) | (first_char(u8) << 48) | (is_const << 63)`.
    entries: Vec<u64>,
    entries_res: TrackedSlot,
    uncapped_tracker: Option<Arc<AllocTracker>>,
    uncapped_anonymous: bool,
}

impl DecodeTables {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            entries_res: TrackedSlot::new(),
            uncapped_tracker: None,
            uncapped_anonymous: false,
        }
    }

    fn ensure_allocated(&mut self, tracker: &Arc<AllocTracker>, is_external: bool) -> Result<()> {
        self.entries_res
            .reserve_vec_for_len(tracker, &mut self.entries, CSIZE)?;
        if self.entries.len() != CSIZE {
            self.entries.resize(CSIZE, 0);
        }
        if tracker.is_capped() {
            self.uncapped_tracker = None;
            self.uncapped_anonymous = false;
        } else if is_external {
            self.uncapped_tracker = Some(Arc::clone(tracker));
            self.uncapped_anonymous = false;
        } else {
            self.uncapped_tracker = None;
            self.uncapped_anonymous = true;
        }
        Ok(())
    }

    #[inline]
    fn is_ready_uncapped(&self, external: Option<&Arc<AllocTracker>>) -> bool {
        if self.entries.len() != CSIZE {
            return false;
        }
        match external {
            Some(t) => {
                !t.is_capped()
                    && self
                        .uncapped_tracker
                        .as_ref()
                        .is_some_and(|prev| Arc::ptr_eq(prev, t))
            }
            None => self.uncapped_anonymous,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.entries.shrink_to_fit();
        self.entries_res.release();
        self.uncapped_tracker = None;
        self.uncapped_anonymous = false;
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_backref_small(output: &mut [u8], out_pos: usize, src: usize, len: usize) {
    let (written, rest) = output.split_at_mut(out_pos);
    let s = &written[src..src + len];
    let d = &mut rest[..len];
    if len >= 4 {
        let lo: [u8; 4] = s[..4].try_into().unwrap();
        let hi: [u8; 4] = s[len - 4..len].try_into().unwrap();
        d[..4].copy_from_slice(&lo);
        d[len - 4..len].copy_from_slice(&hi);
    } else {
        d[0] = s[0];
        d[len >> 1] = s[len >> 1];
        d[len - 1] = s[len - 1];
    }
}

#[inline]
fn emit_backref_gt16(output: &mut [u8], out_pos: usize, src: usize, str_len: usize) -> usize {
    let copy_len = str_len.min(output.len() - out_pos);
    let (written, rest) = output.split_at_mut(out_pos);
    rest[..copy_len].copy_from_slice(&written[src..src + copy_len]);
    copy_len
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::cast_possible_truncation)]
fn emit_kwkwk_gt16(
    output: &mut [u8],
    out_pos: usize,
    prev_src: usize,
    plen: usize,
    prev_first: u8,
) -> usize {
    let rem = output.len() - out_pos;
    if plen < rem {
        let (written, rest) = output.split_at_mut(out_pos);
        if (16..=512).contains(&plen) {
            let src_s = &written[prev_src..prev_src + plen];
            let dst_s = &mut rest[..plen];
            for (d, s) in dst_s.chunks_exact_mut(16).zip(src_s.chunks_exact(16)) {
                d.copy_from_slice(s);
            }
            let tail = plen - 16;
            let blk: [u8; 16] = src_s[tail..].try_into().unwrap();
            dst_s[tail..].copy_from_slice(&blk);
        } else {
            rest[..plen].copy_from_slice(&written[prev_src..prev_src + plen]);
        }
        rest[plen] = prev_first;
        plen + 1
    } else {
        let (written, rest) = output.split_at_mut(out_pos);
        rest[..rem].copy_from_slice(&written[prev_src..prev_src + rem]);
        rem
    }
}

#[cold]
#[inline(never)]
fn emit_backref_small_tail(output: &mut [u8], out_pos: usize, src: usize, str_len: usize) -> usize {
    let copy_len = str_len.min(output.len() - out_pos);
    copy_backref_small(output, out_pos, src, copy_len);
    copy_len
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::cast_possible_truncation)]
fn decode_kwkwk(output: &mut [u8], out_pos: usize, prev: u64) -> (usize, u64) {
    let out_len = output.len();
    let plen = usize::from((prev >> 32) as u16);
    if (prev & IS_CONST_BIT) != 0 {
        let ch = (prev >> 48) as u8;
        let fill_len = (plen + 1).min(out_len - out_pos);
        if fill_len <= 16 && out_pos + 16 <= out_len {
            output[out_pos..out_pos + 16].copy_from_slice(&[ch; 16]);
        } else {
            output[out_pos..out_pos + fill_len].fill(ch);
        }
        let token_packed =
            IS_CONST_BIT | (u64::from(ch) << 48) | (((plen + 1) as u64) << 32) | (out_pos as u64);
        return (fill_len, token_packed);
    }
    let prev_src = (prev & 0xFFFF_FFFF) as usize;
    let prev_first = output[prev_src];
    let token_packed = (((plen + 1) as u64) << 32) | (out_pos as u64);
    let added = if plen < 8 && out_pos + plen < out_len {
        copy_backref_small(output, out_pos, prev_src, plen);
        output[out_pos + plen] = prev_first;
        plen + 1
    } else if plen < 16 && prev_src <= out_pos && out_pos + 16 <= out_len {
        let blk: [u8; 16] = output[prev_src..prev_src + 16].try_into().unwrap();
        output[out_pos..out_pos + 16].copy_from_slice(&blk);
        output[out_pos + plen] = prev_first;
        plen + 1
    } else {
        emit_kwkwk_gt16(output, out_pos, prev_src, plen, prev_first)
    };
    (added, token_packed)
}

#[cold]
#[inline(never)]
fn lzw_err_eof(out_pos: usize, out_len: usize) -> TiffError {
    TiffError::CodecError(format!(
        "LZWDecode: unexpected EOF at output byte {out_pos}/{out_len}"
    ))
}

#[cold]
#[inline(never)]
fn lzw_err_eoi(out_pos: usize, out_len: usize) -> TiffError {
    TiffError::CodecError(format!(
        "LZWDecode: premature EOI at output byte {out_pos}/{out_len}"
    ))
}

#[cold]
#[inline(never)]
fn lzw_err_not_ready_decode() -> TiffError {
    TiffError::InvalidParameter(String::from(
        "LzwCodec::setup_decode must be called before decoding",
    ))
}

#[cold]
#[inline(never)]
fn lzw_err_expected_literal(code: u16) -> TiffError {
    TiffError::CodecError(format!(
        "LZWDecode: expected literal byte after CLEAR, got code {code}"
    ))
}

#[cold]
#[inline(never)]
fn lzw_err_oob(code: u16, free_ent: u16) -> TiffError {
    TiffError::CodecError(format!(
        "LZWDecode: out-of-range code {code} (free_ent={free_ent})"
    ))
}

/// Decodes a non-empty TIFF `LZW` stream with monomorphized bit order and width-bump rule.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn decode_lzw_impl<O: LzwBitOrder, const EARLY_OFFSET: u16>(
    input: &[u8],
    output: &mut [u8],
    tables: &mut DecodeTables,
) -> Result<usize> {
    let Ok(entries): core::result::Result<&mut [u64; CSIZE], _> =
        tables.entries.as_mut_slice().try_into()
    else {
        return Err(TiffError::CodecError(String::from(
            "LZW: decoder table not initialized",
        )));
    };
    let out_len = output.len();
    if u32::try_from(out_len).is_err() {
        return Err(TiffError::Overflow("LZWDecode: output exceeds 4 GiB"));
    }

    let mut bit_pos = 0usize;
    let mut out_pos = 0usize;

    macro_rules! next_code {
        ($nb:expr, $mc:expr, $on_eof:expr) => {{
            let byte_pos = bit_pos >> 3;
            if let Some(chunk) = input.get(byte_pos..byte_pos + 4) {
                let boff = (bit_pos & 7) as u32;
                bit_pos += usize::from($nb);
                O::extract_u32(chunk.try_into().unwrap(), boff, $nb, $mc)
            } else {
                let c = read_lzw_code_tail::<O>(input, bit_pos, $nb, $mc);
                if c == u32::MAX {
                    return Err($on_eof);
                }
                bit_pos += usize::from($nb);
                c as u16
            }
        }};
    }

    let first_code = next_code!(
        BITS_MIN,
        max_code_for_bits(BITS_MIN),
        TiffError::CodecError(String::from(
            "LZWDecode: unexpected EOF reading initial CLEAR code",
        ))
    );
    if first_code != CODE_CLEAR {
        return Err(TiffError::CodecError(format!(
            "LZWDecode: stream must start with CLEAR (256), got {first_code}"
        )));
    }

    'clear: while out_pos < out_len {
        let mut nbits = BITS_MIN;
        let mut maxcode = max_code_for_bits(BITS_MIN);
        let mut free_ent = CODE_FIRST;
        let mut bump = maxcode + EARLY_OFFSET;

        let first = loop {
            let c = next_code!(nbits, maxcode, lzw_err_eof(out_pos, out_len));
            if c == CODE_CLEAR {
                continue;
            }
            if c == CODE_EOI {
                return Err(lzw_err_eoi(out_pos, out_len));
            }
            if c >= CODE_CLEAR {
                return Err(lzw_err_expected_literal(c));
            }
            break c as u8;
        };

        let mut prev: u64 =
            IS_CONST_BIT | (u64::from(first) << 48) | (1u64 << 32) | (out_pos as u64);
        output[out_pos] = first;
        out_pos += 1;

        while out_pos < out_len {
            let code = next_code!(nbits, maxcode, lzw_err_eof(out_pos, out_len));

            let token_packed: u64;

            if code.wrapping_sub(CODE_FIRST) < free_ent - CODE_FIRST {
                let entry = entries[usize::from(code) & 0xFFF];
                let src = (entry & 0xFFFF_FFFF) as usize;
                let str_len = (entry >> 32) as usize;
                token_packed = ((str_len as u64) << 32) | (out_pos as u64);

                if str_len <= 8 {
                    let out8 = out_pos + 8;
                    if src <= out_pos && out8 <= out_len {
                        let blk: [u8; 8] = output[src..src + 8].try_into().unwrap();
                        output[out_pos..out8].copy_from_slice(&blk);
                        out_pos += str_len;
                    } else {
                        out_pos += emit_backref_small_tail(output, out_pos, src, str_len);
                    }
                } else if str_len <= 16 {
                    let out16 = out_pos + 16;
                    if src <= out_pos && out16 <= out_len {
                        let blk: [u8; 16] = output[src..src + 16].try_into().unwrap();
                        output[out_pos..out16].copy_from_slice(&blk);
                        out_pos += str_len;
                    } else {
                        out_pos += emit_backref_gt16(output, out_pos, src, str_len);
                    }
                } else if src <= out_pos && out_pos + str_len <= out_len {
                    let (written, rest) = output.split_at_mut(out_pos);
                    rest[..str_len].copy_from_slice(&written[src..src + str_len]);
                    out_pos += str_len;
                } else {
                    out_pos += emit_backref_gt16(output, out_pos, src, str_len);
                }
            } else if code < CODE_CLEAR {
                let b = code as u8;
                token_packed =
                    IS_CONST_BIT | (u64::from(b) << 48) | (1u64 << 32) | (out_pos as u64);
                output[out_pos] = b;
                out_pos += 1;
            } else if code == free_ent && usize::from(code) < CSIZE {
                let (added, tp) = decode_kwkwk(output, out_pos, prev);
                out_pos += added;
                token_packed = tp;
            } else if code == CODE_CLEAR {
                continue 'clear;
            } else if code == CODE_EOI {
                return Err(lzw_err_eoi(out_pos, out_len));
            } else {
                return Err(lzw_err_oob(code, free_ent));
            }

            if usize::from(free_ent) < CSIZE {
                entries[usize::from(free_ent) & 0xFFF] = ((prev << 16) >> 16) + (1u64 << 32);
                free_ent += 1;
                if free_ent >= bump {
                    nbits += 1;
                    maxcode = max_code_for_bits(nbits);
                    bump = if nbits == BITS_MAX {
                        u16::MAX
                    } else {
                        maxcode + EARLY_OFFSET
                    };
                }
            }

            prev = token_packed;
        }
    }

    Ok(out_pos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum EncodePhase {
    #[default]
    Uninitialized,
    Ready,
    Streaming,
    Finished,
}

/// TIFF `LZW` (`COMPRESSION_LZW = 5`) encoder and decoder.
#[derive(Debug)]
pub struct LzwCodec {
    decode_mode: LzwDecodeMode,
    decode_ready: bool,
    tables: DecodeTables,
    enc_phase: EncodePhase,
    // Generation-stamped slots: `(gen << 32) | ((key as u64) << 12) | code`.
    enc_hash: Vec<u64>,
    enc_hash_res: TrackedSlot,
    enc_gen: u32,
    enc_nbits: u8,
    enc_maxcode: u16,
    enc_free_ent: u16,
    enc_pending: u16,
    enc_bit_buf: u64,
    enc_bits_in_buf: u8,
    enc_tracker: Option<(Arc<AllocTracker>, bool)>,
    enc_open_options: OpenOptions,
    enc_out_res: TrackedSlot,
    enc_out_base_cap: Option<usize>,
}

impl Clone for LzwCodec {
    fn clone(&self) -> Self {
        Self::with_decode_mode(self.decode_mode)
    }
}

impl Default for LzwCodec {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn bump_enc_gen(enc_hash: &mut [u64], enc_gen: &mut u32) {
    if *enc_gen == u32::MAX {
        enc_hash.fill(0);
        *enc_gen = 1;
    } else {
        *enc_gen += 1;
    }
}

#[cold]
#[inline(never)]
fn emit_clear_and_reset_dict<const UNCAPPED: bool>(
    writer: &mut MsbBitWriter<'_>,
    enc_hash: &mut [u64; HSIZE],
    enc_gen: &mut u32,
    nbits: u8,
) -> Result<u64> {
    writer.write_code_mode::<UNCAPPED>(CODE_CLEAR, nbits)?;
    bump_enc_gen(enc_hash, enc_gen);
    Ok(u64::from(*enc_gen) << 32)
}

impl LzwCodec {
    /// Creates a new `LzwCodec` using [`LzwDecodeMode::Auto`].
    #[must_use]
    pub const fn new() -> Self {
        Self::with_decode_mode(LzwDecodeMode::Auto)
    }

    /// Creates a new `LzwCodec` configured with an explicit [`LzwDecodeMode`].
    #[must_use]
    pub const fn with_decode_mode(decode_mode: LzwDecodeMode) -> Self {
        Self {
            decode_mode,
            decode_ready: false,
            tables: DecodeTables::new(),
            enc_phase: EncodePhase::Uninitialized,
            enc_hash: Vec::new(),
            enc_hash_res: TrackedSlot::new(),
            enc_gen: 1,
            enc_nbits: BITS_MIN,
            enc_maxcode: max_code_for_bits(BITS_MIN),
            enc_free_ent: CODE_FIRST,
            enc_pending: NO_CODE,
            enc_bit_buf: 0,
            enc_bits_in_buf: 0,
            enc_tracker: None,
            enc_open_options: DEFAULT_OPEN_OPTIONS,
            enc_out_res: TrackedSlot::new(),
            enc_out_base_cap: None,
        }
    }

    fn ensure_encode_scratch(&mut self, tracker: &Arc<AllocTracker>) -> Result<()> {
        self.enc_hash_res
            .reserve_vec_for_len(tracker, &mut self.enc_hash, HSIZE)?;
        if self.enc_hash.len() == HSIZE {
            self.enc_clear_hash();
        } else {
            self.enc_hash.resize(HSIZE, 0);
            self.enc_gen = 1;
        }
        Ok(())
    }

    #[inline]
    fn enc_clear_hash(&mut self) {
        bump_enc_gen(&mut self.enc_hash, &mut self.enc_gen);
    }

    #[inline]
    fn enc_write_code(
        &mut self,
        output: &mut Vec<u8>,
        guard: Option<&mut OutputBudgetGuard>,
        code: u16,
    ) -> Result<()> {
        let mut writer = MsbBitWriter {
            out: output,
            guard,
            bit_buf: self.enc_bit_buf,
            bits_in_buf: self.enc_bits_in_buf,
        };
        let res = writer.write_code(code, self.enc_nbits);
        self.enc_bit_buf = writer.bit_buf;
        self.enc_bits_in_buf = writer.bits_in_buf;
        res
    }

    fn enc_reset_table(&mut self) {
        self.enc_clear_hash();
        self.enc_nbits = BITS_MIN;
        self.enc_maxcode = max_code_for_bits(BITS_MIN);
        self.enc_free_ent = CODE_FIRST;
    }

    #[cold]
    #[inline(never)]
    fn invalidate_after_encode_error(&mut self) {
        self.enc_reset_table();
        self.enc_phase = EncodePhase::Uninitialized;
        self.enc_pending = NO_CODE;
        self.enc_bit_buf = 0;
        self.enc_bits_in_buf = 0;
    }

    fn encode_chunk_with_guard(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        guard: Option<&mut OutputBudgetGuard>,
    ) -> Result<()> {
        if guard.is_none() {
            self.encode_chunk_with_guard_mode::<true>(input, output, None)
        } else {
            self.encode_chunk_with_guard_mode::<false>(input, output, guard)
        }
    }

    fn encode_chunk_with_guard_mode<const UNCAPPED: bool>(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        guard: Option<&mut OutputBudgetGuard>,
    ) -> Result<()> {
        match self.enc_phase {
            EncodePhase::Uninitialized => {
                return Err(TiffError::InvalidParameter(String::from(
                    "LzwCodec::setup_encode must be called before encoding",
                )));
            }
            EncodePhase::Finished => {
                return Err(TiffError::InvalidParameter(String::from(
                    "LzwCodec: cannot encode after post_encode finalized stream",
                )));
            }
            EncodePhase::Ready | EncodePhase::Streaming => {}
        }
        if input.is_empty() {
            return Ok(());
        }
        if let Err(err) = self.encode_chunk_inner::<UNCAPPED>(input, output, guard) {
            self.invalidate_after_encode_error();
            return Err(err);
        }
        Ok(())
    }

    #[inline]
    fn enc_tracker_is_capped(&self) -> bool {
        self.enc_tracker
            .as_ref()
            .is_some_and(|(t, _)| t.is_capped())
    }

    #[inline]
    fn encode_chunk_inner<const UNCAPPED: bool>(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
        mut guard: Option<&mut OutputBudgetGuard>,
    ) -> Result<()> {
        let initial_reserve = input.len().min(65_536) + 16;
        if let Some(g) = guard.as_deref_mut() {
            if !self.enc_tracker_is_capped() {
                g.ensure_capacity(output, initial_reserve)?;
            }
        } else {
            output.reserve(initial_reserve);
        }

        let Ok(enc_hash): core::result::Result<&mut [u64; HSIZE], _> =
            self.enc_hash.as_mut_slice().try_into()
        else {
            return Err(TiffError::CodecError(String::from(
                "LZW: encoder hash table not initialized",
            )));
        };
        let mut writer = MsbBitWriter {
            out: output,
            guard,
            bit_buf: self.enc_bit_buf,
            bits_in_buf: self.enc_bits_in_buf,
        };
        let mut nbits = self.enc_nbits;
        let mut maxcode = self.enc_maxcode;
        let mut free_ent = self.enc_free_ent;
        let mut gen_shift = u64::from(self.enc_gen) << 32;

        let mut idx = 0usize;
        if self.enc_phase == EncodePhase::Ready {
            writer.write_initial_clear();
            self.enc_pending = u16::from(input[0]);
            self.enc_phase = EncodePhase::Streaming;
            idx = 1;
        }

        let mut ent = self.enc_pending;
        'bytes: for &byte in &input[idx..] {
            let key = (u32::from(ent) << 8) | u32::from(byte);
            let key_shifted = gen_shift | (u64::from(key) << 12);
            let h = ((u32::from(byte).wrapping_mul(0x9E37_79B1)) >> HSHIFT) as usize;
            let mut slot = (h ^ usize::from(ent)) & HMASK;
            let entry = enc_hash[slot];
            if (entry & !0xFFF) == key_shifted {
                #[allow(clippy::cast_possible_truncation)]
                {
                    ent = (entry & 0xFFF) as u16;
                }
                continue;
            }
            if entry >= gen_shift {
                let step = (HMASK - slot) | 1;
                loop {
                    slot = (slot + step) & HMASK;
                    let c_entry = enc_hash[slot];
                    if (c_entry & !0xFFF) == key_shifted {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            ent = (c_entry & 0xFFF) as u16;
                        }
                        continue 'bytes;
                    }
                    if c_entry < gen_shift {
                        break;
                    }
                }
            }
            writer.write_code_mode::<UNCAPPED>(ent, nbits)?;
            enc_hash[slot] = key_shifted | u64::from(free_ent);
            free_ent += 1;
            if usize::from(free_ent) >= CSIZE - 2 {
                // Dictionary full after inserting 4093 (`free_ent == 4094`):
                // emit CLEAR at 12-bit width and reset in O(1) via generation bump.
                gen_shift = emit_clear_and_reset_dict::<UNCAPPED>(
                    &mut writer,
                    enc_hash,
                    &mut self.enc_gen,
                    nbits,
                )?;
                nbits = BITS_MIN;
                maxcode = max_code_for_bits(BITS_MIN);
                free_ent = CODE_FIRST;
            } else if free_ent > maxcode && nbits < BITS_MAX {
                nbits += 1;
                maxcode = max_code_for_bits(nbits);
            }
            ent = u16::from(byte);
        }
        self.enc_pending = ent;
        self.enc_nbits = nbits;
        self.enc_maxcode = maxcode;
        self.enc_free_ent = free_ent;
        self.enc_bit_buf = writer.bit_buf;
        self.enc_bits_in_buf = writer.bits_in_buf;
        Ok(())
    }

    fn sync_out_res_delta(&mut self, output: &Vec<u8>) -> Result<()> {
        if let Some((tracker, _)) = self.enc_tracker.as_ref()
            && let Some(base_cap) = self.enc_out_base_cap
        {
            let delta = output.capacity().saturating_sub(base_cap) as u64;
            return self.enc_out_res.reserve_bytes(tracker, delta);
        }
        Ok(())
    }

    /// Streams additional uncompressed bytes into the active strip/tile encoder state.
    pub fn encode_chunk(&mut self, input: &[u8], output: &mut Vec<u8>) -> Result<()> {
        let mut guard = match self.enc_tracker.as_ref() {
            Some((tracker, has_external)) => {
                let base_cap = *self
                    .enc_out_base_cap
                    .get_or_insert_with(|| if *has_external { output.capacity() } else { 0 });
                tracker.check_single(output.capacity() as u64)?;
                let prior_delta = output.capacity().saturating_sub(base_cap) as u64;
                self.enc_out_res.reserve_bytes(tracker, prior_delta)?;
                Some(OutputBudgetGuard::new(Arc::clone(tracker), true, output)?)
            }
            None => None,
        };
        let res = self.encode_chunk_with_guard(input, output, guard.as_mut());
        drop(guard);
        let sync_res = self.sync_out_res_delta(output);
        res?;
        sync_res
    }
}

impl Codec for LzwCodec {
    fn name(&self) -> &'static str {
        "LZW"
    }

    fn scheme(&self) -> u16 {
        compression::LZW
    }

    fn supports_predictor(&self) -> bool {
        true
    }

    fn setup_decode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        let tracker = params.resolved_tracker()?;
        self.tables
            .ensure_allocated(&tracker, params.alloc_tracker.is_some())?;
        self.decode_ready = true;
        Ok(())
    }

    fn pre_decode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if !self.decode_ready {
            self.setup_decode(params)?;
        }
        Ok(())
    }

    #[inline]
    fn decode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        if !self.decode_ready {
            return Err(lzw_err_not_ready_decode());
        }
        let fast_uncapped_ok = params.open_options.max_single_mem_alloc.is_none()
            && params.open_options.max_cumulated_mem_alloc.is_none()
            && params.open_options.max_compression_ratio.is_none()
            && self.tables.is_ready_uncapped(params.alloc_tracker.as_ref());
        let _output_guard = if fast_uncapped_ok {
            if let Some(tracker) = params.alloc_tracker.as_ref() {
                tracker.check_decompression_ratio(input.len() as u64, output.len() as u64)?;
            }
            None
        } else {
            let (tracker, output_guard) = check_decompression_budget_resolved(
                params,
                input.len(),
                output.len(),
                output.len(),
            )?;
            self.tables
                .ensure_allocated(&tracker, params.alloc_tracker.is_some())?;
            output_guard
        };
        if output.is_empty() {
            return Ok(0);
        }
        if input.is_empty() {
            return Err(TiffError::CodecError(String::from(
                "LZWDecode: empty compressed input for non-empty output",
            )));
        }

        match self.decode_mode {
            LzwDecodeMode::StandardMsb => {
                decode_lzw_impl::<MsbBitOrder, 0>(input, output, &mut self.tables)
            }
            LzwDecodeMode::LegacyMsbNoEarlyChange => {
                decode_lzw_impl::<MsbBitOrder, 1>(input, output, &mut self.tables)
            }
            LzwDecodeMode::LegacyLsbCompat => {
                decode_lzw_impl::<LsbBitOrder, 1>(input, output, &mut self.tables)
            }
            LzwDecodeMode::Auto => {
                // Legacy LSB-first LZW streams begin with CLEAR (256) packed LSB-first:
                // byte 0 == 0x00 and bit 0 of byte 1 == 1. Broken MSB streams are rejected strictly.
                if input.len() >= 2 && input[0] == 0x00 && (input[1] & 0x01) != 0 {
                    decode_lzw_impl::<LsbBitOrder, 1>(input, output, &mut self.tables)
                } else {
                    decode_lzw_impl::<MsbBitOrder, 0>(input, output, &mut self.tables)
                }
            }
        }
    }

    fn setup_encode(&mut self, params: &CodecParams) -> Result<()> {
        let _ = params.effective_row_bytes()?;
        let tracker = params.resolved_tracker()?;
        self.ensure_encode_scratch(&tracker)?;
        self.enc_tracker = Some((tracker, params.alloc_tracker.is_some()));
        self.enc_open_options = params.open_options.clone();
        self.enc_out_res.release();
        self.enc_out_base_cap = None;
        self.enc_reset_table();
        self.enc_pending = NO_CODE;
        self.enc_bit_buf = 0;
        self.enc_bits_in_buf = 0;
        self.enc_phase = EncodePhase::Ready;
        Ok(())
    }

    fn pre_encode(&mut self, params: &CodecParams, _sample_plane: u16) -> Result<()> {
        if self.enc_phase == EncodePhase::Uninitialized {
            self.setup_encode(params)?;
            return Ok(());
        }
        if !self.is_fast_uncapped_encode(params) {
            let tracker = params.resolved_tracker()?;
            self.enc_hash_res
                .reserve_vec_for_len(&tracker, &mut self.enc_hash, HSIZE)?;
            self.enc_tracker = Some((tracker, params.alloc_tracker.is_some()));
            self.enc_open_options = params.open_options.clone();
        }
        self.enc_out_res.release();
        self.enc_out_base_cap = None;
        self.enc_reset_table();
        self.enc_pending = NO_CODE;
        self.enc_bit_buf = 0;
        self.enc_bits_in_buf = 0;
        self.enc_phase = EncodePhase::Ready;
        Ok(())
    }

    fn encode_strip_or_tile(
        &mut self,
        params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        if self.is_fast_uncapped_encode(params) {
            self.enc_out_res.release();
            self.enc_out_base_cap = None;
            self.encode_chunk_with_guard_mode::<true>(input, output, None)?;
            return self.post_encode_with_guard(output, None);
        }
        let tracker = params.resolved_tracker()?;
        if self.enc_phase != EncodePhase::Uninitialized {
            self.enc_hash_res
                .reserve_vec_for_len(&tracker, &mut self.enc_hash, HSIZE)?;
        }
        let has_external = params.alloc_tracker.is_some();
        self.enc_tracker = Some((Arc::clone(&tracker), has_external));
        self.enc_open_options = params.open_options.clone();
        self.enc_out_res.release();
        self.enc_out_base_cap = None;
        let mut guard = OutputBudgetGuard::new(tracker, has_external, output)?;
        self.encode_chunk_with_guard_mode::<false>(input, output, Some(&mut guard))?;
        self.post_encode_with_guard(output, Some(&mut guard))
    }

    fn post_encode(&mut self, params: &CodecParams, output: &mut Vec<u8>) -> Result<()> {
        let same_budget = (
            self.enc_open_options.max_single_mem_alloc,
            self.enc_open_options.max_cumulated_mem_alloc,
            self.enc_open_options.max_compression_ratio,
        ) == (
            params.open_options.max_single_mem_alloc,
            params.open_options.max_cumulated_mem_alloc,
            params.open_options.max_compression_ratio,
        );
        let tracker = if params.alloc_tracker.is_none()
            && let Some((ref prev_tracker, false)) = self.enc_tracker
            && same_budget
        {
            Arc::clone(prev_tracker)
        } else {
            let next = params.resolved_tracker()?;
            if self.enc_phase != EncodePhase::Uninitialized
                && !self
                    .enc_tracker
                    .as_ref()
                    .is_some_and(|(prev, _)| Arc::ptr_eq(prev, &next))
            {
                self.enc_hash_res
                    .reserve_vec_for_len(&next, &mut self.enc_hash, HSIZE)?;
                self.enc_tracker = Some((Arc::clone(&next), params.alloc_tracker.is_some()));
                self.enc_open_options = params.open_options.clone();
                self.enc_out_res.release();
                self.enc_out_base_cap = None;
            }
            next
        };
        let guard_has_external = if let Some(base_cap) = self.enc_out_base_cap
            && self
                .enc_tracker
                .as_ref()
                .is_some_and(|(t, _)| Arc::ptr_eq(t, &tracker))
        {
            let prior_delta = output.capacity().saturating_sub(base_cap) as u64;
            self.enc_out_res.reserve_bytes(&tracker, prior_delta)?;
            true
        } else {
            params.alloc_tracker.is_some()
        };
        let mut guard = OutputBudgetGuard::new(tracker, guard_has_external, output)?;
        let res = self.post_encode_with_guard(output, Some(&mut guard));
        drop(guard);
        if res.is_ok() {
            self.enc_out_res.release();
            self.enc_out_base_cap = None;
        }
        res
    }

    fn cleanup(&mut self) {
        self.decode_ready = false;
        self.enc_phase = EncodePhase::Uninitialized;
        self.tables.clear();
        self.enc_hash.clear();
        self.enc_hash.shrink_to_fit();
        self.enc_hash_res.release();
        self.enc_gen = 1;
        self.enc_pending = NO_CODE;
        self.enc_bit_buf = 0;
        self.enc_bits_in_buf = 0;
        self.enc_tracker = None;
        self.enc_open_options = DEFAULT_OPEN_OPTIONS;
        self.enc_out_res.release();
        self.enc_out_base_cap = None;
    }
}

impl LzwCodec {
    #[inline]
    fn is_fast_uncapped_encode(&self, params: &CodecParams) -> bool {
        params.open_options.max_single_mem_alloc.is_none()
            && params.open_options.max_cumulated_mem_alloc.is_none()
            && params.open_options.max_compression_ratio.is_none()
            && self.enc_hash.len() == HSIZE
            && self.enc_tracker.as_ref().is_some_and(|(t, has_ext)| {
                !t.is_capped()
                    && match params.alloc_tracker.as_ref() {
                        None => !has_ext,
                        Some(ext) => *has_ext && Arc::ptr_eq(t, ext),
                    }
            })
    }

    fn post_encode_with_guard(
        &mut self,
        output: &mut Vec<u8>,
        guard: Option<&mut OutputBudgetGuard>,
    ) -> Result<()> {
        match self.enc_phase {
            EncodePhase::Uninitialized => {
                return Err(TiffError::InvalidParameter(String::from(
                    "LzwCodec::setup_encode must be called before post_encode",
                )));
            }
            EncodePhase::Finished => return Ok(()),
            EncodePhase::Ready | EncodePhase::Streaming => {}
        }
        if let Err(err) = self.post_encode_flush(output, guard) {
            self.invalidate_after_encode_error();
            return Err(err);
        }
        Ok(())
    }

    fn post_encode_flush(
        &mut self,
        output: &mut Vec<u8>,
        mut guard: Option<&mut OutputBudgetGuard>,
    ) -> Result<()> {
        if self.enc_phase == EncodePhase::Ready {
            self.enc_bit_buf = u64::from(CODE_CLEAR) << (64 - BITS_MIN);
            self.enc_bits_in_buf = BITS_MIN;
        } else {
            self.enc_write_code(output, guard.as_deref_mut(), self.enc_pending)?;
            self.enc_pending = NO_CODE;
            // Account for the virtual entry appended alongside the flushed code before EOI (C16-3).
            self.enc_free_ent += 1;
            if self.enc_free_ent > self.enc_maxcode && self.enc_nbits < BITS_MAX {
                self.enc_nbits += 1;
                self.enc_maxcode = max_code_for_bits(self.enc_nbits);
            }
        }
        self.enc_write_code(output, guard.as_deref_mut(), CODE_EOI)?;
        let mut writer = MsbBitWriter {
            out: output,
            guard,
            bit_buf: self.enc_bit_buf,
            bits_in_buf: self.enc_bits_in_buf,
        };
        writer.flush()?;
        self.enc_bit_buf = 0;
        self.enc_bits_in_buf = 0;
        self.enc_phase = EncodePhase::Finished;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_codes_msb(codes: &[(u16, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = 0u64;
        let mut bits = 0u8;
        for &(c, n) in codes {
            buf = (buf << n) | u64::from(c);
            bits += n;
            while bits >= 8 {
                bits -= 8;
                out.push(u8::try_from(buf >> bits).unwrap());
                buf &= (1u64 << bits) - 1;
            }
        }
        if bits > 0 {
            out.push(u8::try_from(buf << (8 - bits)).unwrap());
        }
        out
    }

    fn pack_codes_lsb(codes: &[(u16, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = 0u64;
        let mut bits = 0u8;
        for &(c, n) in codes {
            buf |= u64::from(c) << bits;
            bits += n;
            while bits >= 8 {
                out.push((buf & 0xFF) as u8);
                buf >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push((buf & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn lzw_requires_leading_clear_and_truncates_output_overrun() {
        let mut lzw = LzwCodec::new();
        let params = CodecParams::for_strip(compression::LZW, 3, 1, 8, 1).unwrap();
        lzw.setup_decode(&params).unwrap();
        // Missing leading CLEAR (256): starts directly with literal 'A' (65)
        let no_clear = [0x20u8, 0xA0, 0x80];
        assert!(
            lzw.decode_strip_or_tile(&params, &no_clear, &mut [0; 3])
                .is_err()
        );

        // LegacyLsbCompat also enforces leading CLEAR (256) per LibTIFF LZWDecodeCompat.
        let mut lsb = LzwCodec::with_decode_mode(LzwDecodeMode::LegacyLsbCompat);
        lsb.setup_decode(&params).unwrap();
        // First 9-bit LSB code = 0x041 ('A'), not CLEAR (0x100).
        assert!(
            lsb.decode_strip_or_tile(&params, &[0x41, 0x02, 0x00], &mut [0; 3])
                .is_err()
        );
    }

    #[test]
    fn lzw_kwkwk_and_dictionary_reset_roundtrip() {
        let mut lzw = LzwCodec::new();
        let mut raw = vec![0x41u8; 1024];
        for i in 0..8192u32 {
            raw.push(u8::try_from(((i.wrapping_mul(37)) ^ (i >> 3)) & 0xFF).unwrap());
        }
        let params =
            CodecParams::for_strip(compression::LZW, u32::try_from(raw.len()).unwrap(), 1, 8, 1)
                .unwrap();
        let mut encoded = Vec::new();
        lzw.setup_encode(&params).unwrap();
        lzw.pre_encode(&params, 0).unwrap();
        lzw.encode_strip_or_tile(&params, &raw, &mut encoded)
            .unwrap();

        // Small second strip exercises sparse slot reset (used_slots <= 1024).
        let small = b"ABABABABA";
        let small_params = CodecParams::for_strip(
            compression::LZW,
            u32::try_from(small.len()).unwrap(),
            1,
            8,
            1,
        )
        .unwrap();
        let mut small_enc = Vec::new();
        lzw.pre_encode(&small_params, 0).unwrap();
        lzw.encode_strip_or_tile(&small_params, small, &mut small_enc)
            .unwrap();

        lzw.setup_decode(&params).unwrap();
        let mut decoded = vec![0u8; raw.len()];
        assert_eq!(
            lzw.decode_strip_or_tile(&params, &encoded, &mut decoded)
                .unwrap(),
            raw.len()
        );
        assert_eq!(decoded, raw);

        // Truncated output boundary on repeated run exercises KwKwK / partial string truncation.
        let mut trunc = [0u8; 4];
        assert_eq!(
            lzw.decode_strip_or_tile(&params, &encoded, &mut trunc)
                .unwrap(),
            4
        );
        assert_eq!(trunc, [0x41; 4]);

        let mut small_dec = vec![0u8; small.len()];
        assert_eq!(
            lzw.decode_strip_or_tile(&small_params, &small_enc, &mut small_dec)
                .unwrap(),
            small.len()
        );
        assert_eq!(small_dec, small);
    }

    #[test]
    fn lzw_tracks_state_and_output_budget_and_generation_wrap() {
        let mut lzw = LzwCodec::new();
        let mut params = CodecParams::for_strip(compression::LZW, 512, 1, 8, 1).unwrap();
        // `DecodeTables` allocates 32 KiB and `enc_hash` allocates 64 KiB; 16 KiB cap rejects before allocating.
        params.open_options.max_cumulated_mem_alloc = Some(16 * 1024);
        let tiny_tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&tiny_tracker));
        crate::codecs::test_asserts::assert_alloc_limit(lzw.setup_decode(&params));
        crate::codecs::test_asserts::assert_alloc_limit(lzw.setup_encode(&params));
        assert_eq!(tiny_tracker.used_bytes(), 0);

        // Allow enc_hash (64 KiB) + small output headroom (48 B): zeros fit, incompressible fails.
        params.alloc_tracker = None;
        params.open_options.max_cumulated_mem_alloc = Some((HSIZE * 8) as u64 + 48);
        let tight_tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&tight_tracker));
        lzw.setup_encode(&params).unwrap();
        let zeros = vec![0u8; 512];
        let mut z_enc = Vec::new();
        lzw.encode_strip_or_tile(&params, &zeros, &mut z_enc)
            .unwrap();
        assert!(z_enc.len() <= 48);

        let noisy: Vec<u8> = (0usize..512)
            .map(|i| ((i * 73 + 11) & 0xFF).to_le_bytes()[0])
            .collect();
        lzw.pre_encode(&params, 0).unwrap();
        crate::codecs::test_asserts::assert_alloc_limit(lzw.encode_strip_or_tile(
            &params,
            &noisy,
            &mut Vec::new(),
        ));
        lzw.cleanup();
        assert_eq!(tight_tracker.used_bytes(), 0);

        // Exercise `enc_gen == u32::MAX` wrap path inside encode loop and cleanup reset.
        let mut raw = Vec::with_capacity(20_000);
        let mut rng = 0x1234_5678_u32;
        for _ in 0..20_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            raw.push((rng & 0xFF) as u8);
        }
        let wrap_params =
            CodecParams::for_strip(compression::LZW, u32::try_from(raw.len()).unwrap(), 1, 8, 1)
                .unwrap();
        lzw.setup_encode(&wrap_params).unwrap();
        lzw.enc_gen = u32::MAX - 1;
        lzw.enc_clear_hash();
        assert_eq!(lzw.enc_gen, u32::MAX);
        let mut enc = Vec::new();
        lzw.encode_strip_or_tile(&wrap_params, &raw, &mut enc)
            .unwrap();
        assert!(lzw.enc_gen >= 1 && lzw.enc_gen < 64);
        lzw.setup_decode(&wrap_params).unwrap();
        let mut dec = vec![0u8; raw.len()];
        assert_eq!(
            lzw.decode_strip_or_tile(&wrap_params, &enc, &mut dec)
                .unwrap(),
            raw.len()
        );
        assert_eq!(dec, raw);
    }

    #[test]
    fn lzw_clone_kwkwk_truncation_streaming_chunks_and_internal_edges() {
        // Clone preserves decode_mode and starts with clean encode/decode state.
        let base = LzwCodec::with_decode_mode(LzwDecodeMode::LegacyLsbCompat);
        let mut cloned = base.clone();
        assert_eq!(cloned.decode_mode, LzwDecodeMode::LegacyLsbCompat);
        assert!(!cloned.decode_ready);

        // Non-constant KwKwK (`prev_entry.is_const == 0`, `prev_len >= rem`) truncation (lines 362-364).
        let kw_in = b"ABABABAX";
        let kw_params = CodecParams::for_strip(
            compression::LZW,
            u32::try_from(kw_in.len()).unwrap(),
            1,
            8,
            1,
        )
        .unwrap();
        let mut enc_codec = LzwCodec::new();
        enc_codec.setup_encode(&kw_params).unwrap();
        let mut kw_enc = Vec::new();
        enc_codec
            .encode_strip_or_tile(&kw_params, kw_in, &mut kw_enc)
            .unwrap();
        cloned = LzwCodec::new();
        cloned.setup_decode(&kw_params).unwrap();
        let mut out5 = [0u8; 5];
        assert_eq!(
            cloned
                .decode_strip_or_tile(&kw_params, &kw_enc, &mut out5)
                .unwrap(),
            5
        );
        assert_eq!(&out5, b"ABABA");

        // enc_clear_hash generation wrap from u32::MAX (lines 491-492).
        enc_codec.enc_gen = u32::MAX;
        enc_codec.enc_clear_hash();
        assert_eq!(enc_codec.enc_gen, 1);

        // Multi-chunk streaming via encode_chunk + untracked encode_chunk_with_guard + OOM OutputBudgetGuard.
        let mut stream_params = CodecParams::for_strip(compression::LZW, 32, 1, 8, 1).unwrap();
        enc_codec.setup_encode(&stream_params).unwrap();
        let mut chunk_out = Vec::new();
        enc_codec.encode_chunk(b"ABCDABCD", &mut chunk_out).unwrap();
        enc_codec.encode_chunk(b"ABCDABCD", &mut chunk_out).unwrap();
        enc_codec
            .post_encode(&stream_params, &mut chunk_out)
            .unwrap();
        let mut chunk_dec = [0u8; 16];
        assert_eq!(
            cloned
                .decode_strip_or_tile(&stream_params, &chunk_out, &mut chunk_dec)
                .unwrap(),
            16
        );
        assert_eq!(&chunk_dec, b"ABCDABCDABCDABCD");

        // Unguarded encode_chunk_with_guard + MsbBitWriter::flush(bits_in_buf==0) + flush budget error.
        enc_codec.setup_encode(&stream_params).unwrap();
        let mut raw_out = Vec::new();
        enc_codec
            .encode_chunk_with_guard(b"HELLO", &mut raw_out, None)
            .unwrap();
        enc_codec.post_encode(&stream_params, &mut raw_out).unwrap();
        let mut empty_flush_out = Vec::new();
        let mut writer_no_guard = MsbBitWriter {
            out: &mut empty_flush_out,
            guard: None,
            bit_buf: 0,
            bits_in_buf: 0,
        };
        writer_no_guard.write_code(0x100, 9).unwrap();
        writer_no_guard.flush().unwrap();
        writer_no_guard.flush().unwrap();

        let tight_tracker = Arc::new(AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(4),
            ..Default::default()
        }));
        let mut tiny_out = Vec::new();
        let mut tight_guard = OutputBudgetGuard::new(tight_tracker, false, &tiny_out).unwrap();
        let mut writer_tight = MsbBitWriter {
            out: &mut tiny_out,
            guard: Some(&mut tight_guard),
            bit_buf: 0xAA00_0000_0000_0000,
            bits_in_buf: 40,
        };
        crate::codecs::test_asserts::assert_alloc_limit(writer_tight.flush());

        // encode_chunk rejects pre-sized output exceeding max_single_mem_alloc (line 647).
        stream_params.open_options.max_single_mem_alloc = Some(HSIZE as u64 * 8 + 1024);
        enc_codec.setup_encode(&stream_params).unwrap();
        stream_params.open_options.max_single_mem_alloc = Some(8);
        enc_codec.enc_tracker = Some((stream_params.resolved_tracker().unwrap(), false));
        let mut too_big = Vec::with_capacity(64);
        crate::codecs::test_asserts::assert_alloc_limit(
            enc_codec.encode_chunk(b"ABC", &mut too_big),
        );

        // Uninitialized enc_hash guard (lines 563-565).
        enc_codec.enc_phase = EncodePhase::Ready;
        enc_codec.enc_hash.clear();
        crate::codecs::test_asserts::assert_codec_err(enc_codec.encode_chunk_with_guard(
            b"A",
            &mut Vec::new(),
            None,
        ));

        // Long non-constant pattern builds >16-byte backref entries (lines 268-269).
        let long_pat: Vec<u8> = b"AB".iter().copied().cycle().take(600).collect();
        let long_params = CodecParams::for_strip(compression::LZW, 600, 1, 8, 1).unwrap();
        let mut long_codec = LzwCodec::new();
        long_codec.setup_encode(&long_params).unwrap();
        let mut long_enc = Vec::new();
        long_codec
            .encode_strip_or_tile(&long_params, &long_pat, &mut long_enc)
            .unwrap();
        long_codec.setup_decode(&long_params).unwrap();
        let mut long_dec = vec![0u8; long_pat.len()];
        assert_eq!(
            long_codec
                .decode_strip_or_tile(&long_params, &long_enc, &mut long_dec)
                .unwrap(),
            long_pat.len()
        );
        assert_eq!(long_dec, long_pat);

        // Exactly 254 distinct-pair bytes leaves enc_free_ent == 511 before post_encode,
        // exercising virtual-entry width bump before EOI (lines 818-819).
        let bump_in: Vec<u8> = (0u8..=253).collect();
        let bump_params = CodecParams::for_strip(compression::LZW, 254, 1, 8, 1).unwrap();
        long_codec.setup_encode(&bump_params).unwrap();
        let mut bump_enc = Vec::new();
        long_codec
            .encode_strip_or_tile(&bump_params, &bump_in, &mut bump_enc)
            .unwrap();
        let mut bump_dec = vec![0u8; bump_in.len()];
        assert_eq!(
            long_codec
                .decode_strip_or_tile(&bump_params, &bump_enc, &mut bump_dec)
                .unwrap(),
            bump_in.len()
        );
        assert_eq!(bump_dec, bump_in);
    }

    #[test]
    fn lzw_budget_error_paths_and_legacy_decode_coverage() {
        use crate::codecs::test_asserts::{
            assert_alloc_limit, assert_codec_err, assert_invalid_param,
        };

        // 1. Invalid open_options fail `resolved_tracker()` across lifecycle methods.
        let mut invalid = CodecParams::for_strip(compression::LZW, 16, 1, 8, 1).unwrap();
        invalid.open_options.max_compression_ratio = Some(f64::NAN);
        let mut codec = LzwCodec::new();
        assert_invalid_param(codec.pre_decode(&invalid, 0));
        assert_invalid_param(codec.setup_decode(&invalid));
        assert_invalid_param(codec.setup_encode(&invalid));
        assert_invalid_param(codec.pre_encode(&invalid, 0));
        assert_invalid_param(codec.encode_strip_or_tile(&invalid, b"ABCD", &mut Vec::new()));
        assert_invalid_param(codec.post_encode(&invalid, &mut Vec::new()));
        assert_invalid_param(codec.encode_chunk(b"A", &mut Vec::new()));

        let mut uninit_post = LzwCodec::new();
        let uncapped = CodecParams::for_strip(compression::LZW, 16, 1, 8, 1).unwrap();
        assert_invalid_param(uninit_post.post_encode(&uncapped, &mut Vec::new()));
        let mut bad_rows = uncapped.clone();
        bad_rows.row_bytes = 0;
        bad_rows.bits_per_sample = 0;
        assert!(codec.setup_decode(&bad_rows).is_err());
        assert!(codec.setup_encode(&bad_rows).is_err());

        // 2. Tracker switch failures on tables / enc_hash + OutputBudgetGuard::new failures.
        codec.setup_decode(&uncapped).unwrap();
        codec.setup_encode(&uncapped).unwrap();
        assert_invalid_param(codec.pre_encode(&invalid, 0));

        let mut cap16k = uncapped.clone();
        cap16k.open_options.max_single_mem_alloc = Some(16 * 1024);
        let mut out_buf = [0u8; 16];
        assert_alloc_limit(codec.decode_strip_or_tile(&cap16k, &[0x80, 0x04, 0x00], &mut out_buf));
        let mut cap32k = uncapped.clone();
        cap32k.open_options.max_single_mem_alloc = Some(32 * 1024);
        assert_alloc_limit(codec.pre_encode(&cap32k, 0));
        assert_alloc_limit(codec.encode_strip_or_tile(&cap32k, b"ABCD", &mut Vec::new()));

        let mut cap16 = uncapped.clone();
        cap16.open_options.max_single_mem_alloc = Some(16);
        codec.cleanup();
        let mut pre_big = Vec::with_capacity(64);
        assert_alloc_limit(codec.encode_strip_or_tile(&cap16, b"ABCD", &mut pre_big));
        assert_alloc_limit(codec.post_encode(&cap16, &mut pre_big));

        // 3. encode_chunk_with_guard uncapped-tracker branch (`enc_tracker = None` with capped guard).
        codec.setup_encode(&uncapped).unwrap();
        codec.enc_tracker = None;
        let t16 = cap16.resolved_tracker().unwrap();
        let mut g16_out = Vec::new();
        let mut g16 = OutputBudgetGuard::new(t16, false, &g16_out).unwrap();
        assert_alloc_limit(codec.encode_chunk_with_guard(b"ABCD", &mut g16_out, Some(&mut g16)));

        // 4. CODE_CLEAR at dictionary full (free_ent == 4094) hitting output budget.
        let mut dict_pairs = Vec::new();
        for step in 1u8..=40 {
            for b in 0u8..=255 {
                dict_pairs.push(b);
                dict_pairs.push(b.wrapping_add(step));
            }
        }
        codec.setup_encode(&uncapped).unwrap();
        let mut pre_clear_out = Vec::new();
        let mut consumed = 0usize;
        let max_csize = u16::try_from(CSIZE).unwrap();
        while consumed < dict_pairs.len() && codec.enc_free_ent < max_csize - 4 {
            let next = (consumed + 16).min(dict_pairs.len());
            codec
                .encode_chunk(&dict_pairs[consumed..next], &mut pre_clear_out)
                .unwrap();
            consumed = next;
        }
        assert!(codec.enc_free_ent >= max_csize - 16);
        let cap_exact = pre_clear_out.len().max(16);
        pre_clear_out.resize(cap_exact, 0);
        pre_clear_out.shrink_to_fit();
        let mut tight_clear = uncapped.clone();
        tight_clear.open_options.max_single_mem_alloc = Some(pre_clear_out.capacity() as u64);
        let t_clear = tight_clear.resolved_tracker().unwrap();
        let mut g_clear = OutputBudgetGuard::new(t_clear, false, &pre_clear_out).unwrap();
        assert_alloc_limit(codec.encode_chunk_with_guard(
            &dict_pairs[consumed..],
            &mut pre_clear_out,
            Some(&mut g_clear),
        ));
        // Deterministic CODE_CLEAR flush failure at free_ent == 4094 (`L615`).
        codec.setup_encode(&uncapped).unwrap();
        codec.enc_phase = EncodePhase::Streaming;
        codec.enc_free_ent = u16::try_from(CSIZE).unwrap() - 3;
        codec.enc_nbits = BITS_MAX;
        codec.enc_pending = 65;
        codec.enc_bits_in_buf = 48;
        let mut full16_clear = vec![0u8; 16];
        full16_clear.shrink_to_fit();
        let t_c16 = cap16.resolved_tracker().unwrap();
        codec.enc_tracker = Some((t_c16.clone(), false));
        let mut g_c16 = OutputBudgetGuard::new(t_c16, false, &full16_clear).unwrap();
        assert_alloc_limit(codec.encode_chunk_with_guard(
            &[66u8],
            &mut full16_clear,
            Some(&mut g_c16),
        ));

        // 5. post_encode_with_guard budget failures at Streaming pending, EOI, and flush, plus Finished repeat.
        let mut finish_out = Vec::new();
        codec.setup_encode(&uncapped).unwrap();
        codec.post_encode(&uncapped, &mut finish_out).unwrap();
        codec.post_encode(&uncapped, &mut finish_out).unwrap();
        let _dbg = format!("{codec:?}");
        let _cloned = codec.clone();
        let mut post_params = uncapped.clone();
        post_params.open_options.max_single_mem_alloc = Some(16);
        // 5a: Streaming enc_pending flushes 8 bytes (> cap 16).
        codec.setup_encode(&uncapped).unwrap();
        codec.enc_phase = EncodePhase::Streaming;
        codec.enc_pending = 65;
        codec.enc_bits_in_buf = 60;
        let mut full16 = vec![0u8; 16];
        full16.shrink_to_fit();
        assert_alloc_limit(codec.post_encode(&post_params, &mut full16));

        // 5b: Streaming enc_pending stays < 64 bits, then CODE_EOI flushes 8 bytes (> cap 16).
        codec.enc_phase = EncodePhase::Streaming;
        codec.enc_pending = 65;
        codec.enc_bits_in_buf = 50;
        codec.enc_nbits = BITS_MIN;
        assert_alloc_limit(codec.post_encode(&post_params, &mut full16));

        // 5c: Ready writes CLEAR+EOI in bit_buf (< 64 bits), then flush() needs 3 bytes (> cap 16).
        codec.setup_encode(&uncapped).unwrap();
        let mut almost16 = vec![0u8; 15];
        almost16.shrink_to_fit();
        assert_alloc_limit(codec.post_encode(&post_params, &mut almost16));

        // 6. LegacyMsbNoEarlyChange and LegacyLsbCompat decode paths & errors.
        // Valid LegacyMsbNoEarlyChange & LegacyLsbCompat decode + CLEAR + KwKwK + table hit + EOI error.
        let mut legacy_msb_codes: Vec<(u16, u8)> = vec![(256, 9)];
        for v in 0u16..=254 {
            legacy_msb_codes.push((v, 9));
        }
        // Without early change, `free_ent` reaches `maxcode + 1 = 512` on literal 254,
        // bumping width to 10 before literal 255.
        legacy_msb_codes.push((255, 10));
        legacy_msb_codes.push((65, 10));
        legacy_msb_codes.push((514, 10)); // KwKwK on free_ent=514!
        legacy_msb_codes.push((258, 10)); // Table entry hit
        legacy_msb_codes.push((256, 10)); // Mid-stream CLEAR
        legacy_msb_codes.push((66, 9));
        legacy_msb_codes.push((257, 9)); // Premature EOI after short output

        // Byte-aligned 8-code inputs hit `bits == 0` in pack_codes_msb and pack_codes_lsb.
        let aligned_codes: Vec<(u16, u8)> = vec![(256, 9); 8];
        assert_eq!(pack_codes_msb(&aligned_codes).len(), 9);
        assert_eq!(pack_codes_lsb(&aligned_codes).len(), 9);

        let msb_stream = pack_codes_msb(&legacy_msb_codes);
        let lsb_stream = pack_codes_lsb(&legacy_msb_codes);

        for (mode, stream) in [
            (LzwDecodeMode::LegacyMsbNoEarlyChange, msb_stream),
            (LzwDecodeMode::LegacyLsbCompat, lsb_stream),
        ] {
            let p = CodecParams::for_strip(compression::LZW, 260, 1, 8, 1).unwrap();
            let mut dec = LzwCodec::with_decode_mode(mode);
            dec.setup_decode(&p).unwrap();
            let mut out = vec![0u8; 260];
            assert_eq!(
                dec.decode_strip_or_tile(&p, &stream, &mut out).unwrap(),
                260
            );
            assert_eq!(out[256..260], [65, 65, 65, 0]);
            // EOF reading initial CLEAR, premature EOI, non-literal after CLEAR, out-of-range code.
            assert_codec_err(dec.decode_strip_or_tile(&p, &[0x80], &mut out));
            let short_out_len = 263usize;
            let p2 = CodecParams::for_strip(
                compression::LZW,
                u32::try_from(short_out_len).unwrap(),
                1,
                8,
                1,
            )
            .unwrap();
            assert_codec_err(dec.decode_strip_or_tile(&p2, &stream, &mut vec![0u8; short_out_len]));

            let (bad_after_clear, bad_oob) = if mode == LzwDecodeMode::LegacyLsbCompat {
                (
                    pack_codes_lsb(&[(256, 9), (260, 9)]),
                    pack_codes_lsb(&[(256, 9), (65, 9), (300, 9)]),
                )
            } else {
                (
                    pack_codes_msb(&[(256, 9), (260, 9)]),
                    pack_codes_msb(&[(256, 9), (65, 9), (300, 9)]),
                )
            };
            assert_codec_err(dec.decode_strip_or_tile(&p, &bad_after_clear, &mut out));
            assert_codec_err(dec.decode_strip_or_tile(&p, &bad_oob, &mut out));

            // Non-const KwKwK truncated exactly at `prev_len >= rem` hits `emit_backref_copy(..., rem)`.
            let kw_codes = [(256, 9), (65, 9), (66, 9), (258, 9), (260, 9)];
            let kw_stream = if mode == LzwDecodeMode::LegacyLsbCompat {
                pack_codes_lsb(&kw_codes)
            } else {
                pack_codes_msb(&kw_codes)
            };
            let p_kw = CodecParams::for_strip(compression::LZW, 5, 1, 8, 1).unwrap();
            let mut kw_out = [0u8; 5];
            assert_eq!(
                dec.decode_strip_or_tile(&p_kw, &kw_stream, &mut kw_out)
                    .unwrap(),
                5
            );
            assert_eq!(kw_out, *b"ABABA");
        }
    }

    #[test]
    fn lzw_streaming_budget_decode_budget_and_edge_branches() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_codec_err};

        // SAFE-S1T16-W3R-001: persisted OutputBudgetGuard across encode_chunk* -> post_encode.
        let mut params = CodecParams::for_strip(compression::LZW, 4096, 128, 8, 1).unwrap();
        params.open_options.max_cumulated_mem_alloc = Some((HSIZE * 8) as u64 + 16 * 1024);
        let tracker = params.resolved_tracker().unwrap();
        params.alloc_tracker = Some(Arc::clone(&tracker));
        let mut codec = LzwCodec::new();
        codec.setup_encode(&params).unwrap();
        let mut noisy_chunk = vec![0u8; 4096];
        let mut rng = 0x9E37_79B9_u32;
        for slot in &mut noisy_chunk {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            *slot = (rng & 0xFF) as u8;
        }
        let mut stream_out = Vec::new();
        let mut hit_err = false;
        for _ in 0..32 {
            if let Err(err) = codec.encode_chunk(&noisy_chunk, &mut stream_out) {
                assert_alloc_limit(Err::<(), _>(err));
                hit_err = true;
                break;
            }
        }
        assert!(hit_err);
        assert!(tracker.used_bytes() <= (HSIZE * 8) as u64 + 16 * 1024);
        codec.cleanup();
        assert_eq!(tracker.used_bytes(), 0);

        // Also test successful `encode_chunk` -> `post_encode` persistence and table-not-ready guard.
        let mut ok_params = CodecParams::for_strip(compression::LZW, 512, 1, 8, 1).unwrap();
        ok_params.open_options.max_cumulated_mem_alloc = Some((HSIZE * 8) as u64 + 64 * 1024);
        let ok_tracker = ok_params.resolved_tracker().unwrap();
        ok_params.alloc_tracker = Some(Arc::clone(&ok_tracker));
        codec.setup_encode(&ok_params).unwrap();
        let mut ok_stream_out = Vec::new();
        codec
            .encode_chunk(&noisy_chunk[..512], &mut ok_stream_out)
            .unwrap();
        codec.post_encode(&ok_params, &mut ok_stream_out).unwrap();
        codec.cleanup();
        assert_eq!(ok_tracker.used_bytes(), 0);

        let mut empty_tables = DecodeTables::new();
        assert_codec_err(decode_lzw_impl::<MsbBitOrder, 0>(
            &[0x80, 0x00],
            &mut [0u8; 4],
            &mut empty_tables,
        ));
        assert_eq!(pack_codes_msb(&[(256, 9), (257, 9)]).len(), 3);

        // SAFE-S1T16-W3R-002: direct decode with alloc_tracker=None checks output + tables cumulatively.
        // DecodeTables = 32 KiB fits cap=48 KiB in setup_decode, then output=32 KiB pushes total to 64 KiB > 48 KiB.
        let mut dec_params = CodecParams::for_strip(compression::LZW, 32 * 1024, 1, 8, 1).unwrap();
        dec_params.open_options.max_cumulated_mem_alloc = Some(48 * 1024);
        let mut dec = LzwCodec::new();
        dec.setup_decode(&dec_params).unwrap();
        assert_alloc_limit(dec.decode_strip_or_tile(
            &dec_params,
            &[0x80, 0x04, 0x00],
            &mut vec![0u8; 32 * 1024],
        ));

        // Fast uncapped repeated decode (alloc_tracker=None and Some(uncapped)).
        let enc_params = CodecParams::for_strip(compression::LZW, 128, 1, 8, 1).unwrap();
        let long_const = vec![b'Z'; 128];
        let mut enc_codec = LzwCodec::new();
        enc_codec.setup_encode(&enc_params).unwrap();
        let mut const_enc = Vec::new();
        enc_codec
            .encode_strip_or_tile(&enc_params, &long_const, &mut const_enc)
            .unwrap();

        dec.setup_decode(&enc_params).unwrap();
        let mut out_a = vec![0u8; 128];
        assert_eq!(
            dec.decode_strip_or_tile(&enc_params, &const_enc, &mut out_a)
                .unwrap(),
            128
        );
        assert_eq!(
            dec.decode_strip_or_tile(&enc_params, &const_enc, &mut out_a)
                .unwrap(),
            128
        );
        assert_eq!(out_a, long_const);
        dec.tables.clear();
        assert_eq!(
            dec.decode_strip_or_tile(&enc_params, &const_enc, &mut out_a)
                .unwrap(),
            128
        );

        let mut ext_uncapped = enc_params.clone();
        ext_uncapped.alloc_tracker = Some(ext_uncapped.resolved_tracker().unwrap());
        dec.setup_decode(&ext_uncapped).unwrap();
        assert_eq!(
            dec.decode_strip_or_tile(&ext_uncapped, &const_enc, &mut out_a)
                .unwrap(),
            128
        );
        assert_eq!(
            dec.decode_strip_or_tile(&ext_uncapped, &const_enc, &mut out_a)
                .unwrap(),
            128
        );

        // need_first_after_clear edges: consecutive CLEARs, CLEAR->EOI, CLEAR->EOF.
        let double_clear = pack_codes_msb(&[(256, 9), (256, 9), (65, 9), (66, 9), (257, 9)]);
        let p2 = CodecParams::for_strip(compression::LZW, 2, 1, 8, 1).unwrap();
        let mut out2 = [0u8; 2];
        assert_eq!(
            dec.decode_strip_or_tile(&p2, &double_clear, &mut out2)
                .unwrap(),
            2
        );
        assert_eq!(out2, *b"AB");

        let clear_eoi = pack_codes_msb(&[(256, 9), (257, 9)]);
        assert_codec_err(dec.decode_strip_or_tile(&p2, &clear_eoi, &mut out2));
        let clear_eof = pack_codes_msb(&[(256, 9)]);
        assert_codec_err(dec.decode_strip_or_tile(&p2, &clear_eof, &mut out2));

        // Cover copy_backref_small(len=1), emit_backref_gt16 near end (9<=len<=16 and >16),
        // emit_kwkwk_gt16 (plen>=16 full and truncated), and fast uncapped encode growing > initial_reserve.
        let abab = pack_codes_msb(&[(256, 9), (65, 9), (66, 9), (258, 9), (257, 9)]);
        let p3 = CodecParams::for_strip(compression::LZW, 3, 1, 8, 1).unwrap();
        let mut out3 = [0u8; 3];
        assert_eq!(dec.decode_strip_or_tile(&p3, &abab, &mut out3).unwrap(), 3);
        assert_eq!(out3, *b"ABA");

        let long_kw = vec![b'Z'; 200];
        let p200 = CodecParams::for_strip(compression::LZW, 200, 1, 8, 1).unwrap();
        let mut long_kw_enc = Vec::new();
        enc_codec.pre_encode(&p200, 0).unwrap();
        enc_codec
            .encode_strip_or_tile(&p200, &long_kw, &mut long_kw_enc)
            .unwrap();
        let mut out200 = vec![0u8; 200];
        assert_eq!(
            dec.decode_strip_or_tile(&p200, &long_kw_enc, &mut out200)
                .unwrap(),
            200
        );
        assert_eq!(out200, long_kw);
        // Truncate at 142 bytes: hits KwKwK plen >= 16 truncation and near-end slice path.
        let p142 = CodecParams::for_strip(compression::LZW, 142, 1, 8, 1).unwrap();
        let mut out142 = vec![0u8; 142];
        assert_eq!(
            dec.decode_strip_or_tile(&p142, &long_kw_enc, &mut out142)
                .unwrap(),
            142
        );
        assert_eq!(out142, vec![b'Z'; 142]);

        // Uncapped >65 KiB noisy strip forces `MsbBitWriter::ensure_bytes_cold` with `guard == None`.
        let mut big_noisy = vec![0u8; 70_000];
        let mut rng2 = 0x1357_2468_u32;
        for slot in &mut big_noisy {
            rng2 ^= rng2 << 13;
            rng2 ^= rng2 >> 17;
            rng2 ^= rng2 << 5;
            *slot = (rng2 & 0xFF) as u8;
        }
        let p_big = CodecParams::for_strip(compression::LZW, 70_000, 1, 8, 1).unwrap();
        let mut big_enc = Vec::new();
        enc_codec.pre_encode(&p_big, 0).unwrap();
        enc_codec
            .encode_strip_or_tile(&p_big, &big_noisy, &mut big_enc)
            .unwrap();
        assert!(big_enc.len() > 65_552);
        let mut big_dec = vec![0u8; 70_000];
        assert_eq!(
            dec.decode_strip_or_tile(&p_big, &big_enc, &mut big_dec)
                .unwrap(),
            70_000
        );
        assert_eq!(big_dec, big_noisy);
    }

    #[test]
    fn lzw_trait_methods_budget_auto_lsb_and_mode_edge_branches() {
        use crate::codecs::test_asserts::{assert_alloc_limit, assert_codec_err};
        use crate::common::OpenOptions;
        use std::sync::Arc;

        // Trait methods, Default, Clone, pre_decode, pre_encode, not-ready, empty output/input.
        let mut codec = LzwCodec::default();
        assert_eq!(codec.name(), "LZW");
        assert_eq!(codec.scheme(), compression::LZW);
        assert!(codec.supports_predictor());
        let mut cloned = codec.clone();

        let p8 = CodecParams::for_strip(compression::LZW, 8, 1, 8, 1).unwrap();
        assert!(
            codec
                .decode_strip_or_tile(&p8, &[0x80, 0x00], &mut [0u8; 8])
                .is_err()
        );
        codec.pre_decode(&p8, 0).unwrap();
        codec.pre_decode(&p8, 0).unwrap();
        assert_eq!(codec.decode_strip_or_tile(&p8, &[], &mut []).unwrap(), 0);
        assert_codec_err(codec.decode_strip_or_tile(&p8, &[], &mut [0u8; 8]));

        // `Auto` mode auto-detecting LegacyLsbCompat (`0x00`, odd byte1) and fast uncapped ratio err.
        let lsb_small = pack_codes_lsb(&[(256, 9), (65, 9), (66, 9), (258, 9), (257, 9)]);
        let mut out4 = [0u8; 4];
        let p4 = CodecParams::for_strip(compression::LZW, 4, 1, 8, 1).unwrap();
        assert_eq!(
            codec
                .decode_strip_or_tile(&p4, &lsb_small, &mut out4)
                .unwrap(),
            4
        );
        assert_eq!(out4, *b"ABAB");

        let ratio_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_compression_ratio: Some(1.0),
            ..OpenOptions::default()
        }));
        let mut p_ratio = CodecParams::for_strip(compression::LZW, 64, 1, 8, 1).unwrap();
        p_ratio.alloc_tracker = Some(Arc::clone(&ratio_tracker));
        codec.setup_decode(&p_ratio).unwrap();
        assert!(
            codec
                .decode_strip_or_tile(&p_ratio, &[0x80, 0x00], &mut [0u8; 64])
                .is_err()
        );

        // `pre_encode` uninitialized & capped, empty input, Finished-encode error, uncapped vs capped.
        cloned.pre_encode(&p8, 0).unwrap();
        let mut uncapped_out = Vec::new();
        cloned.encode_chunk(b"", &mut uncapped_out).unwrap();
        cloned
            .encode_strip_or_tile(&p8, b"ABCDEFGH", &mut uncapped_out)
            .unwrap();
        assert!(
            cloned
                .encode_strip_or_tile(&p8, b"ABC", &mut uncapped_out)
                .is_err()
        );
        let mut capped_p = CodecParams::for_strip(compression::LZW, 8, 1, 8, 1).unwrap();
        capped_p.open_options.max_cumulated_mem_alloc = Some((HSIZE * 8) as u64 + 128);
        let cap_t = capped_p.resolved_tracker().unwrap();
        capped_p.alloc_tracker = Some(Arc::clone(&cap_t));
        cloned.pre_encode(&capped_p, 0).unwrap();
        let mut capped_out = Vec::new();
        cloned
            .encode_strip_or_tile(&capped_p, b"ABCDEFGH", &mut capped_out)
            .unwrap();
        cloned.cleanup();
        assert_eq!(cap_t.used_bytes(), 0);

        // External output growth exceeding `max_cumulated_mem_alloc` between `encode_chunk` / `post_encode`.
        let mut chunk_enc = LzwCodec::new();
        chunk_enc.setup_encode(&capped_p).unwrap();
        let mut ext_out = Vec::new();
        chunk_enc.encode_chunk(b"ABCD", &mut ext_out).unwrap();
        ext_out.reserve_exact(512);
        assert_alloc_limit(chunk_enc.encode_chunk(b"EFGH", &mut ext_out));
        chunk_enc.cleanup();

        let mut post_enc = LzwCodec::new();
        post_enc.setup_encode(&capped_p).unwrap();
        let mut post_out = Vec::new();
        post_enc.encode_chunk(b"ABCD", &mut post_out).unwrap();
        post_out.reserve_exact(512);
        assert_alloc_limit(post_enc.post_encode(&capped_p, &mut post_out));
        post_enc.cleanup();

        // Cover all remaining edge paths across `LsbBitOrder` & `MsbBitOrder, 1` (`empty_tables`,
        // consecutive CLEAR, CLEAR->EOI, CLEAR->EOF, loop EOF, `2..=8`/`9..=16`/`>16` backref, KwKwK).
        let mut empty_tbl = DecodeTables::new();
        assert_codec_err(decode_lzw_impl::<LsbBitOrder, 1>(
            &[0x00, 0x01],
            &mut [0u8; 4],
            &mut empty_tbl,
        ));
        assert_codec_err(decode_lzw_impl::<MsbBitOrder, 1>(
            &[0x80, 0x00],
            &mut [0u8; 4],
            &mut empty_tbl,
        ));

        for (mode, is_lsb) in [
            (LzwDecodeMode::LegacyLsbCompat, true),
            (LzwDecodeMode::LegacyMsbNoEarlyChange, false),
        ] {
            let pack = if is_lsb {
                pack_codes_lsb
            } else {
                pack_codes_msb
            };
            let mut dc = LzwCodec::with_decode_mode(mode);
            dc.setup_decode(&p4).unwrap();
            let dbl_clear = pack(&[(256, 9), (256, 9), (65, 9), (66, 9), (258, 9), (257, 9)]);
            let mut out_dbl = [0u8; 4];
            assert_eq!(
                dc.decode_strip_or_tile(&p4, &dbl_clear, &mut out_dbl)
                    .unwrap(),
                4
            );
            assert_eq!(out_dbl, *b"ABAB");

            // Near-end `2..=8` backref clamp.
            let p3 = CodecParams::for_strip(compression::LZW, 3, 1, 8, 1).unwrap();
            let mut out3 = [0u8; 3];
            assert_eq!(
                dc.decode_strip_or_tile(&p3, &dbl_clear, &mut out3).unwrap(),
                3
            );
            assert_eq!(out3, *b"ABA");

            // `>16` backref (`274`, len=18) and KwKwK (`276`, plen=18 -> 19) in both modes,
            // plus truncation mid `9..=16` backref (`out_len = 60`).
            let mut codes_gt16: Vec<(u16, u8)> = vec![(256, 9), (u16::from(b'Z'), 9)];
            for c in 258u16..=274u16 {
                codes_gt16.push((c, 9));
            }
            codes_gt16.push((274, 9));
            codes_gt16.push((276, 9));
            codes_gt16.push((257, 9));
            let s_gt16 = pack(&codes_gt16);
            let p_big_out = CodecParams::for_strip(compression::LZW, 208, 1, 8, 1).unwrap();
            let mut out_gt16 = vec![0u8; 208];
            assert_eq!(
                dc.decode_strip_or_tile(&p_big_out, &s_gt16, &mut out_gt16)
                    .unwrap(),
                208
            );
            assert!(out_gt16.iter().all(|&b| b == b'Z'));

            let p60 = CodecParams::for_strip(compression::LZW, 60, 1, 8, 1).unwrap();
            let mut out60 = vec![0u8; 60];
            assert_eq!(
                dc.decode_strip_or_tile(&p60, &s_gt16, &mut out60).unwrap(),
                60
            );

            // EOF first code, non-CLEAR start, CLEAR->EOI, CLEAR->EOF, loop EOF.
            assert_codec_err(dc.decode_strip_or_tile(&p4, &[0x01], &mut out_dbl));
            let no_clear = pack(&[(65, 9), (66, 9), (257, 9)]);
            assert_codec_err(dc.decode_strip_or_tile(&p4, &no_clear, &mut out_dbl));
            let ceoi = pack(&[(256, 9), (257, 9)]);
            let ceof = pack(&[(256, 9)]);
            let loop_eof = pack(&[(256, 9), (65, 9)]);
            assert_codec_err(dc.decode_strip_or_tile(&p4, &ceoi, &mut out_dbl));
            assert_codec_err(dc.decode_strip_or_tile(&p4, &ceof, &mut out_dbl));
            assert_codec_err(dc.decode_strip_or_tile(&p4, &loop_eof, &mut out_dbl));
        }
    }

    #[test]
    fn safe_s1t16_w3r3_001_enc_gen_max_wrap_on_dict_reset_and_error() {
        use crate::codecs::test_asserts::assert_alloc_limit;

        // 1) Dictionary-full reset when enc_gen == u32::MAX zeros `enc_hash` and wraps to 1.
        let mut codec = LzwCodec::new();
        let params_full = CodecParams::for_strip(compression::LZW, 16_384, 1, 8, 1).unwrap();
        codec.setup_encode(&params_full).unwrap();
        codec.pre_encode(&params_full, 0).unwrap();
        codec.enc_gen = u32::MAX;

        let mut high_ent = Vec::with_capacity(16_384);
        let mut state = 0x1234_5678u32;
        for _ in 0..16_384 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[allow(clippy::cast_possible_truncation)]
            high_ent.push((state >> 24) as u8);
        }
        let mut enc_out = Vec::new();
        codec
            .encode_strip_or_tile(&params_full, &high_ent, &mut enc_out)
            .unwrap();
        assert!(
            codec.enc_gen >= 1 && codec.enc_gen < 32,
            "expected enc_gen wrap from u32::MAX, got {}",
            codec.enc_gen
        );
        codec.setup_decode(&params_full).unwrap();
        codec.pre_decode(&params_full, 0).unwrap();
        let mut dec_out = vec![0u8; high_ent.len()];
        assert_eq!(
            codec
                .decode_strip_or_tile(&params_full, &enc_out, &mut dec_out)
                .unwrap(),
            high_ent.len()
        );
        assert_eq!(dec_out, high_ent);

        // 1b) Capped (`UNCAPPED = false`) dictionary-full reset with `enc_gen == u32::MAX`
        //     plus tight OOM sweep covering `emit_clear_and_reset_dict::<false>` error exit.
        let mut p_full_capped = params_full.clone();
        p_full_capped.open_options.max_cumulated_mem_alloc = Some(1_000_000);
        codec.setup_encode(&p_full_capped).unwrap();
        codec.pre_encode(&p_full_capped, 0).unwrap();
        codec.enc_gen = u32::MAX;
        let mut capped_enc_out = Vec::new();
        codec
            .encode_strip_or_tile(&p_full_capped, &high_ent, &mut capped_enc_out)
            .unwrap();
        assert_eq!(capped_enc_out, enc_out);
        assert!(codec.enc_gen >= 1 && codec.enc_gen < 32);

        let mut saw_clear_oom = false;
        let mut saw_clear_ok = false;
        for cap in (65_536 + 4096..=65_536 + 16_384).step_by(2048) {
            let mut p_clear_oom = params_full.clone();
            p_clear_oom.open_options.max_cumulated_mem_alloc = Some(cap);
            let mut c = LzwCodec::new();
            c.setup_encode(&p_clear_oom).unwrap();
            c.pre_encode(&p_clear_oom, 0).unwrap();
            let mut tmp = Vec::new();
            match c.encode_strip_or_tile(&p_clear_oom, &high_ent[..5200], &mut tmp) {
                Ok(()) => saw_clear_ok = true,
                Err(err) => {
                    assert_eq!(c.enc_phase, EncodePhase::Uninitialized);
                    assert_alloc_limit::<()>(Err(err));
                    saw_clear_oom = true;
                }
            }
        }
        assert!(saw_clear_oom && saw_clear_ok);

        // 2) `encode_chunk` OOM with `enc_gen == u32::MAX` wraps and resets state.
        let mut p_oom = CodecParams::for_strip(compression::LZW, 8192, 1, 8, 1).unwrap();
        p_oom.open_options.max_cumulated_mem_alloc = Some(66_000);
        let mut codec2 = LzwCodec::new();
        codec2.setup_encode(&p_oom).unwrap();
        codec2.pre_encode(&p_oom, 0).unwrap();
        codec2.enc_gen = u32::MAX;
        let mut oom_out = Vec::new();
        assert_alloc_limit(codec2.encode_chunk(&high_ent[..8192], &mut oom_out));
        assert_eq!(codec2.enc_phase, EncodePhase::Uninitialized);
        assert_eq!(codec2.enc_gen, 1);
        assert_eq!(codec2.enc_pending, NO_CODE);
        assert_eq!(codec2.enc_bit_buf, 0);
        assert_eq!(codec2.enc_bits_in_buf, 0);
        assert!(codec2.enc_hash.iter().all(|&entry| entry == 0));

        // 3) `post_encode` OOM with `enc_gen == u32::MAX` wraps and resets state.
        let mut p_post = CodecParams::for_strip(compression::LZW, 256, 1, 8, 1).unwrap();
        p_post.open_options.max_cumulated_mem_alloc = Some(65_536 + 64);
        let mut codec3 = LzwCodec::new();
        codec3.setup_encode(&p_post).unwrap();
        codec3.pre_encode(&p_post, 0).unwrap();
        let mut out_post = Vec::with_capacity(64);
        let mut step = 0usize;
        while out_post.len() < 62 {
            codec3
                .encode_chunk(&high_ent[step..=step], &mut out_post)
                .unwrap();
            step += 1;
        }
        assert_eq!(out_post.capacity(), 64);
        codec3.enc_gen = u32::MAX;
        assert_alloc_limit(codec3.post_encode(&p_post, &mut out_post));
        assert_eq!(codec3.enc_phase, EncodePhase::Uninitialized);
        assert_eq!(codec3.enc_gen, 1);
        assert_eq!(codec3.enc_pending, NO_CODE);
        assert_eq!(codec3.enc_bit_buf, 0);
        assert_eq!(codec3.enc_bits_in_buf, 0);
        assert!(codec3.enc_hash.iter().all(|&entry| entry == 0));
    }
}
