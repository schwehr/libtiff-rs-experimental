// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! CCITT Fax (`RLE`, `RLEW`, `Group 3`, `Group 4`) decoder with strict bounds guards,
//! `BADFAXLINES`/`CLEANFAXDATA`/`CONSECUTIVEBADFAXLINES` tracking, and `FaxFillFunc` support.

use std::sync::Arc;

use crate::codec_bridge::TrackedSlot;
use crate::common::{AllocTracker, FillOrder, OpenOptions, Result, TiffError};

use super::tables::{
    BLACK_LUT, MODE_2D_LUT, Mode2D, RunKind, UNCOMP_ESCAPE_1D_12, WHITE_LUT, decode_uncompressed_12,
};
use super::{CcittOptions, CcittScheme, CleanFaxData, FaxMode, Group3Options, Group4Options};

/// Summary metrics reported by [`CcittDecoder::decode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CcittDecodeReport {
    /// Total number of corrupted / bad scanlines encountered (`TIFFTAG_BADFAXLINES`).
    pub bad_fax_lines: u32,
    /// Maximum run of consecutive bad scanlines (`TIFFTAG_CONSECUTIVEBADFAXLINES`).
    pub consecutive_bad_fax_lines: u32,
    /// Classification of the decoded strip/tile (`TIFFTAG_CLEANFAXDATA`).
    pub clean_fax_data: CleanFaxData,
}

/// Default TIFF 1-bit MSB-first run filler (`_TIFFFax3fillruns` equivalent).
///
/// Fills `dst` (`width_pixels.div_ceil(8)` bytes) with alternating white (`0`) and
/// black (`1`) runs from `runs`. Runs exceeding `width_pixels` are safely clamped.
pub fn default_fill_runs(dst: &mut [u8], runs: &[u32], width_pixels: u32) {
    let row_bytes = (width_pixels as usize).div_ceil(8);
    let out_len = row_bytes.min(dst.len());
    let out = &mut dst[..out_len];
    out.fill(0);
    let mut x = 0usize;
    let max_x = (width_pixels as usize).min(out.len().saturating_mul(8));
    let mut black = false;
    for &run in runs {
        let end = x.saturating_add(run as usize).min(max_x);
        if black && end > x {
            fill_black_span(out, x, end);
        }
        x = end;
        if x >= max_x {
            break;
        }
        black = !black;
    }
}

struct WordBitmapPainter<'a> {
    out: &'a mut [u8],
    word_idx: usize,
    word_acc: u64,
}

impl<'a> WordBitmapPainter<'a> {
    #[inline]
    fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            word_idx: 0,
            word_acc: 0,
        }
    }

    #[inline]
    fn flush_cur_word(&mut self) {
        let base = self.word_idx * 8;
        if base + 8 <= self.out.len() {
            self.out[base..base + 8].copy_from_slice(&self.word_acc.to_be_bytes());
        } else if base < self.out.len() {
            let rem = self.out.len() - base;
            self.out[base..].copy_from_slice(&self.word_acc.to_be_bytes()[..rem]);
        }
    }

    #[inline]
    fn advance_white_to(&mut self, end: usize) {
        let w_end = end >> 6;
        if w_end > self.word_idx {
            self.flush_cur_word();
            if w_end > self.word_idx + 1 {
                let zero_start = (self.word_idx + 1) * 8;
                let zero_end = (w_end * 8).min(self.out.len());
                if zero_end > zero_start {
                    self.out[zero_start..zero_end].fill(0);
                }
            }
            self.word_idx = w_end;
            self.word_acc = 0;
        }
    }

    #[inline]
    fn paint_black(&mut self, start: usize, end: usize) {
        let w_start = start >> 6;
        let w_end = end >> 6;
        let start_mask = !0u64 >> (start & 63);
        if w_start == w_end {
            let end_mask = !0u64 << (64 - (end & 63));
            self.word_acc |= start_mask & end_mask;
            return;
        }
        self.word_acc |= start_mask;
        self.flush_cur_word();
        if w_end > w_start + 1 {
            let fill_start = (w_start + 1) * 8;
            let fill_end = (w_end * 8).min(self.out.len());
            if fill_end > fill_start {
                self.out[fill_start..fill_end].fill(0xFF);
            }
        }
        self.word_idx = w_end;
        let end_rem = end & 63;
        self.word_acc = if end_rem == 0 {
            0
        } else {
            !0u64 << (64 - end_rem)
        };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn paint_to(&mut self, black: bool, start: u32, end: u32) {
        if end > start {
            if black {
                self.paint_black(start as usize, end as usize);
            } else {
                self.advance_white_to(end as usize);
            }
        }
    }

    #[inline]
    fn finish(&mut self, zero_tail: bool) {
        self.flush_cur_word();
        if zero_tail {
            let tail_start = (self.word_idx + 1) * 8;
            if tail_start < self.out.len() {
                self.out[tail_start..].fill(0);
            }
        }
    }
}

#[inline]
fn fill_black_span(out: &mut [u8], start: usize, end: usize) {
    let start_byte = start >> 3;
    let end_byte = (end - 1) >> 3;
    let first_mask = 0xFFu8 >> (start & 7);
    let last_mask = 0xFFu8 << (7 - ((end - 1) & 7));
    if start_byte == end_byte {
        out[start_byte] |= first_mask & last_mask;
    } else {
        out[start_byte] |= first_mask;
        if end_byte > start_byte + 1 {
            out[start_byte + 1..end_byte].fill(0xFF);
        }
        out[end_byte] |= last_mask;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn refill_cursor<const LSB_FIRST: bool>(
    data: &[u8],
    byte_pos: &mut usize,
    bit_buf: &mut u64,
    bits_in_buf: &mut u8,
) {
    if *bits_in_buf <= 56 {
        if *byte_pos + 8 <= data.len() {
            let mut w = u64::from_be_bytes([
                data[*byte_pos],
                data[*byte_pos + 1],
                data[*byte_pos + 2],
                data[*byte_pos + 3],
                data[*byte_pos + 4],
                data[*byte_pos + 5],
                data[*byte_pos + 6],
                data[*byte_pos + 7],
            ]);
            if LSB_FIRST {
                w = w.reverse_bits().swap_bytes();
            }
            let rem = 64u8 - *bits_in_buf;
            let take_bytes = rem >> 3;
            let discard_bits = u32::from(rem & 7);
            *bit_buf |= (w >> u32::from(*bits_in_buf)) & (!0u64 << discard_bits);
            *byte_pos += usize::from(take_bytes);
            *bits_in_buf += take_bytes << 3;
            return;
        }
        while *bits_in_buf <= 56 && *byte_pos < data.len() {
            let mut b = data[*byte_pos];
            if LSB_FIRST {
                b = b.reverse_bits();
            }
            *bit_buf |= u64::from(b) << (56 - *bits_in_buf);
            *byte_pos += 1;
            *bits_in_buf += 8;
        }
    }
}

#[derive(Clone, Copy)]
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
    lsb_first: bool,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8], fill_order: FillOrder) -> Self {
        let mut reader = Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
            lsb_first: fill_order == FillOrder::Lsb2Msb,
        };
        reader.refill();
        reader
    }

    #[inline]
    fn remaining(&self) -> usize {
        usize::from(self.bits_in_buf)
            .saturating_add((self.data.len() - self.byte_pos).saturating_mul(8))
    }

    #[inline]
    fn remaining_is_all_zero(&self) -> bool {
        self.bit_buf == 0 && self.data[self.byte_pos..].iter().all(|&b| b == 0)
    }

    #[inline]
    fn refill(&mut self) {
        if self.lsb_first {
            refill_cursor::<true>(
                self.data,
                &mut self.byte_pos,
                &mut self.bit_buf,
                &mut self.bits_in_buf,
            );
        } else {
            refill_cursor::<false>(
                self.data,
                &mut self.byte_pos,
                &mut self.bit_buf,
                &mut self.bits_in_buf,
            );
        }
    }

    /// Reads up to `n` (`1..=16`) bits MSB-aligned into a `u16`, returning `(val, avail)`.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn peek_up_to(&mut self, n: u8) -> (u16, u8) {
        if self.bits_in_buf < n {
            self.refill();
        }
        let avail = self.bits_in_buf.min(n);
        if avail == 0 {
            return (0, 0);
        }
        let raw = (self.bit_buf >> (64 - n)) as u16;
        (raw, avail)
    }

    #[inline]
    fn advance(&mut self, bits: u8) {
        let drop = bits.min(self.bits_in_buf);
        self.bit_buf = self.bit_buf.checked_shl(u32::from(drop)).unwrap_or(0);
        self.bits_in_buf -= drop;
    }

    #[inline]
    fn leading_ones(&mut self, max_ones: usize) -> usize {
        if self.bits_in_buf == 0 {
            self.refill();
            if self.bits_in_buf == 0 {
                return 0;
            }
        }
        let cnt = (self.bit_buf.leading_ones() as usize)
            .min(usize::from(self.bits_in_buf))
            .min(max_ones);
        if cnt > 0 {
            #[allow(clippy::cast_possible_truncation)]
            self.advance(cnt as u8);
        }
        cnt
    }

    #[inline]
    fn read_bit(&mut self) -> Option<bool> {
        if self.bits_in_buf == 0 {
            self.refill();
            if self.bits_in_buf == 0 {
                return None;
            }
        }
        let bit = (self.bit_buf >> 63) != 0;
        self.bit_buf <<= 1;
        self.bits_in_buf -= 1;
        Some(bit)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bits_in_buf & 7;
        if rem != 0 {
            self.bit_buf = self.bit_buf.checked_shl(u32::from(rem)).unwrap_or(0);
            self.bits_in_buf -= rem;
        }
    }

    #[inline]
    fn align_word(&mut self) {
        self.align_byte();
        let consumed_bytes = self.byte_pos - usize::from(self.bits_in_buf >> 3);
        if (consumed_bytes & 1) != 0 {
            if self.bits_in_buf >= 8 {
                self.bit_buf <<= 8;
                self.bits_in_buf -= 8;
            } else if self.byte_pos < self.data.len() {
                self.byte_pos += 1;
            }
        }
    }

    /// Advances past the current byte when `self` sits at bit 0 of an unconsumed byte
    /// (used for byte/word recovery on bit-0 `BadLine` in RLE/RLEW/NOEOL).
    #[inline]
    fn advance_past_byte_if_aligned(&mut self) {
        if self.bits_in_buf == 0 {
            self.refill();
        }
        if self.bits_in_buf >= 8 && self.bits_in_buf.trailing_zeros() >= 3 {
            self.advance(8);
        }
    }

    /// Consumes optional zero fill bits and a 12-bit EOL (`000000000001`).
    fn consume_eol(&mut self) -> bool {
        let saved = *self;
        let mut zeros = 0u32;
        while let Some(bit) = self.read_bit() {
            if !bit {
                zeros = zeros.saturating_add(1);
            } else if zeros >= 11 {
                return true;
            } else {
                *self = saved;
                return false;
            }
        }
        *self = saved;
        false
    }

    #[inline]
    fn peek_is_eol(&mut self) -> bool {
        let saved = *self;
        let ok = self.consume_eol();
        *self = saved;
        ok
    }

    /// Scans forward from current position until the next EOL (`>= 11` zeros + `1`).
    fn sync_to_eol(&mut self) -> bool {
        let mut zeros = 0u32;
        while let Some(bit) = self.read_bit() {
            if !bit {
                zeros = zeros.saturating_add(1);
            } else if zeros >= 11 {
                return true;
            } else {
                zeros = 0;
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineOutcome {
    Ok,
    BadLine,
    BadLineHoriz,
    Eof1d,
    Eof2d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunErr {
    Eof,
    BadLine { advanced: bool },
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_1d_run_regs<const LSB_FIRST: bool>(
    data: &[u8],
    byte_pos: &mut usize,
    bit_buf: &mut u64,
    bits_in_buf: &mut u8,
    black: bool,
    remaining_width: u32,
    advance_eol_on_bad: bool,
) -> core::result::Result<u32, RunErr> {
    let mut total = 0u32;
    loop {
        if *bits_in_buf < 13 {
            refill_cursor::<LSB_FIRST>(data, byte_pos, bit_buf, bits_in_buf);
        }
        let avail = *bits_in_buf;
        let entry = if black {
            BLACK_LUT[(*bit_buf >> 51) as usize]
        } else {
            WHITE_LUT[(*bit_buf >> 52) as usize]
        };
        let bit_len = entry.bit_len();
        if avail < bit_len {
            return Err(RunErr::Eof);
        }

        match entry.kind() {
            RunKind::Terminating => {
                let run = entry.run();
                *bit_buf <<= bit_len;
                *bits_in_buf -= bit_len;
                if u64::from(total) + u64::from(run) > u64::from(remaining_width) {
                    return Err(RunErr::BadLine { advanced: true });
                }
                return Ok(total + run);
            }
            RunKind::Makeup => {
                let run = entry.run();
                *bit_buf <<= bit_len;
                *bits_in_buf -= bit_len;
                if u64::from(total) + u64::from(run) > u64::from(remaining_width) {
                    return Err(RunErr::BadLine { advanced: true });
                }
                total += run;
            }
            RunKind::EolOrPad => {
                if advance_eol_on_bad {
                    *bit_buf <<= bit_len;
                    *bits_in_buf -= bit_len;
                }
                return Err(RunErr::BadLine {
                    advanced: advance_eol_on_bad,
                });
            }
            RunKind::Invalid => {
                return Err(if avail < 12 {
                    RunErr::Eof
                } else {
                    RunErr::BadLine { advanced: false }
                });
            }
        }
    }
}

#[inline]
fn decode_1d_run(
    reader: &mut BitReader<'_>,
    black: bool,
    remaining_width: u32,
    advance_eol_on_bad: bool,
) -> core::result::Result<u32, RunErr> {
    if reader.lsb_first {
        decode_1d_run_regs::<true>(
            reader.data,
            &mut reader.byte_pos,
            &mut reader.bit_buf,
            &mut reader.bits_in_buf,
            black,
            remaining_width,
            advance_eol_on_bad,
        )
    } else {
        decode_1d_run_regs::<false>(
            reader.data,
            &mut reader.byte_pos,
            &mut reader.bit_buf,
            &mut reader.bits_in_buf,
            black,
            remaining_width,
            advance_eol_on_bad,
        )
    }
}

struct TrackedU32Vec<'a> {
    buf: &'a mut Vec<u32>,
    slot: &'a mut TrackedSlot,
    cap_limit: usize,
    tracker: &'a Arc<AllocTracker>,
}

impl<'a> TrackedU32Vec<'a> {
    fn init(
        buf: &'a mut Vec<u32>,
        slot: &'a mut TrackedSlot,
        initial_cap: usize,
        cap_limit: usize,
        tracker: &'a Arc<AllocTracker>,
    ) -> Result<Self> {
        buf.clear();
        let min_need = if buf.capacity() > 0 {
            buf.capacity().max(initial_cap.min(cap_limit))
        } else {
            initial_cap.min(cap_limit)
        };
        if min_need > 0 {
            slot.reserve_vec_for_len(tracker, buf, min_need)?;
        }
        Ok(Self {
            buf,
            slot,
            cap_limit,
            tracker,
        })
    }

    #[cold]
    fn grow(&mut self, needed: usize) -> Result<()> {
        if needed > self.cap_limit {
            return Err(TiffError::CodecError(String::from(
                "CCITT run buffer limit exceeded",
            )));
        }
        let doubled = self
            .buf
            .capacity()
            .saturating_mul(2)
            .max(needed)
            .max(64)
            .min(self.cap_limit);
        let doubled_bytes = (doubled as u64).saturating_mul(4);
        let cur_bytes = (self.buf.capacity() as u64).saturating_mul(4);
        let target = if !self.tracker.is_capped()
            || (self.tracker.check_single(doubled_bytes).is_ok()
                && self
                    .tracker
                    .remaining_cumulated()
                    .is_none_or(|rem| doubled_bytes <= cur_bytes.saturating_add(rem)))
        {
            doubled
        } else {
            needed
        };
        self.slot
            .reserve_vec_for_len(self.tracker, self.buf, target)
    }

    #[inline]
    fn push(&mut self, val: u32) -> Result<()> {
        if self.buf.len() == self.buf.capacity() {
            self.grow(self.buf.len() + 1)?;
        }
        self.buf.push(val);
        Ok(())
    }

    #[inline]
    fn ensure_additional(&mut self, add: usize) -> Result<()> {
        let needed = self.buf.len().saturating_add(add);
        if needed > self.buf.capacity() {
            self.grow(needed)?;
        }
        Ok(())
    }
}

trait ChangeSink {
    fn reset(&mut self);
    fn push_unique(&mut self, x: u32) -> Result<()>;
    fn toggle(&mut self, x: u32, width: u32) -> Result<()>;
    fn is_black_next(&self) -> bool;
    fn finish_sentinels(&mut self, width: u32) -> Result<usize>;
    fn finish_partial(&mut self, cur_x: u32, width: u32) -> Result<usize>;
}

struct NoopChangeSink;

impl ChangeSink for NoopChangeSink {
    #[inline]
    fn reset(&mut self) {}
    #[inline]
    fn push_unique(&mut self, _x: u32) -> Result<()> {
        Ok(())
    }
    #[inline]
    fn toggle(&mut self, _x: u32, _width: u32) -> Result<()> {
        Ok(())
    }
    #[inline]
    fn is_black_next(&self) -> bool {
        false
    }
    #[inline]
    fn finish_sentinels(&mut self, _width: u32) -> Result<usize> {
        Ok(0)
    }
    #[inline]
    fn finish_partial(&mut self, _cur_x: u32, _width: u32) -> Result<usize> {
        Ok(0)
    }
}

struct SliceChangeSink<'a> {
    slice: &'a mut [u32],
    len: usize,
}

impl<'a> SliceChangeSink<'a> {
    #[inline]
    fn new(slice: &'a mut [u32]) -> Self {
        Self { slice, len: 0 }
    }

    #[inline]
    fn toggle_infallible(&mut self, x: u32, width: u32) {
        if x < width {
            if self.len > 0 && self.slice[self.len - 1] == x {
                self.len -= 1;
            } else if let Some(slot) = self.slice.get_mut(self.len) {
                *slot = x;
                self.len += 1;
            }
        }
    }

    #[inline]
    fn finish_sentinels_infallible(&mut self, width: u32) -> usize {
        if self.len + 3 <= self.slice.len() {
            self.slice[self.len] = width;
            self.slice[self.len + 1] = width;
            self.slice[self.len + 2] = width;
            self.len += 3;
        }
        self.len
    }
}

impl ChangeSink for SliceChangeSink<'_> {
    #[inline]
    fn reset(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn push_unique(&mut self, x: u32) -> Result<()> {
        if let Some(slot) = self.slice.get_mut(self.len) {
            *slot = x;
            self.len += 1;
        }
        Ok(())
    }

    #[inline]
    fn toggle(&mut self, x: u32, width: u32) -> Result<()> {
        self.toggle_infallible(x, width);
        Ok(())
    }

    #[inline]
    fn is_black_next(&self) -> bool {
        (self.len & 1) != 0
    }

    #[inline]
    fn finish_sentinels(&mut self, width: u32) -> Result<usize> {
        Ok(self.finish_sentinels_infallible(width))
    }

    #[inline]
    fn finish_partial(&mut self, cur_x: u32, width: u32) -> Result<usize> {
        if self.is_black_next() {
            self.toggle_infallible(cur_x, width);
        }
        Ok(self.finish_sentinels_infallible(width))
    }
}

struct TrackedChangeSink<'a, 't> {
    vec: &'a mut TrackedU32Vec<'t>,
}

impl ChangeSink for TrackedChangeSink<'_, '_> {
    #[inline]
    fn reset(&mut self) {
        self.vec.buf.clear();
    }

    #[inline]
    fn push_unique(&mut self, x: u32) -> Result<()> {
        self.vec.push(x)
    }

    #[inline]
    fn toggle(&mut self, x: u32, width: u32) -> Result<()> {
        if x < width {
            if self.vec.buf.last() == Some(&x) {
                self.vec.buf.pop();
            } else {
                self.vec.push(x)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn is_black_next(&self) -> bool {
        (self.vec.buf.len() & 1) != 0
    }

    #[inline]
    fn finish_sentinels(&mut self, width: u32) -> Result<usize> {
        self.vec.ensure_additional(3)?;
        self.vec.buf.push(width);
        self.vec.buf.push(width);
        self.vec.buf.push(width);
        Ok(self.vec.buf.len())
    }

    #[inline]
    fn finish_partial(&mut self, cur_x: u32, width: u32) -> Result<usize> {
        if self.is_black_next() {
            self.toggle(cur_x, width)?;
        }
        self.finish_sentinels(width)
    }
}

fn decode_uncompressed_segment(
    reader: &mut BitReader<'_>,
    runs: &mut TrackedU32Vec<'_>,
    cur_x: &mut u32,
    width: u32,
    cur_color: &mut bool,
    eof_outcome: LineOutcome,
) -> Result<LineOutcome> {
    let max_runs = (width as usize).saturating_add(2);
    loop {
        let (peek12, avail) = reader.peek_up_to(12);
        if avail == 0 {
            return Ok(eof_outcome);
        }
        let sym = decode_uncompressed_12(peek12);
        if sym.bits == 0 {
            return Ok(if avail < 12 {
                eof_outcome
            } else {
                LineOutcome::BadLine
            });
        }
        if sym.bits > avail {
            return Ok(eof_outcome);
        }
        reader.advance(sym.bits);
        let wht = u32::from(sym.white_pixels);
        let blk = u32::from(sym.trailing_black);
        if u64::from(*cur_x) + u64::from(wht) + u64::from(blk) > u64::from(width) {
            return Ok(LineOutcome::BadLine);
        }
        if wht > 0 && !push_run_preserving_parity(runs, false, wht, max_runs)? {
            return Ok(LineOutcome::BadLine);
        }
        if blk > 0 && !push_run_preserving_parity(runs, true, blk, max_runs)? {
            return Ok(LineOutcome::BadLine);
        }
        *cur_x += wht + blk;

        if sym.exit {
            *cur_color = sym.exit_next_black;
            return Ok(LineOutcome::Ok);
        }
    }
}

fn decode_uncompressed_into(
    reader: &mut BitReader<'_>,
    sink: &mut dyn ChangeSink,
    cur_x: &mut u32,
    width: u32,
    cur_color: &mut bool,
    painter: &mut WordBitmapPainter<'_>,
    eof_outcome: LineOutcome,
) -> Result<LineOutcome> {
    loop {
        let (peek12, avail) = reader.peek_up_to(12);
        if avail == 0 {
            return Ok(eof_outcome);
        }
        let sym = decode_uncompressed_12(peek12);
        if sym.bits == 0 {
            return Ok(if avail < 12 {
                eof_outcome
            } else {
                LineOutcome::BadLine
            });
        }
        if sym.bits > avail {
            return Ok(eof_outcome);
        }
        reader.advance(sym.bits);
        let wht = u32::from(sym.white_pixels);
        let blk = u32::from(sym.trailing_black);
        if u64::from(*cur_x) + u64::from(wht) + u64::from(blk) > u64::from(width) {
            return Ok(LineOutcome::BadLine);
        }
        if wht > 0 {
            if sink.is_black_next() {
                sink.toggle(*cur_x, width)?;
            }
            let next_x = *cur_x + wht;
            painter.advance_white_to(next_x as usize);
            *cur_x = next_x;
        }
        if blk > 0 {
            if !sink.is_black_next() {
                sink.toggle(*cur_x, width)?;
            }
            let next_x = *cur_x + blk;
            painter.paint_black(*cur_x as usize, next_x as usize);
            *cur_x = next_x;
        }
        if sym.exit {
            *cur_color = sym.exit_next_black;
            if sink.is_black_next() != sym.exit_next_black {
                sink.toggle(*cur_x, width)?;
            }
            return Ok(LineOutcome::Ok);
        }
    }
}

fn push_run_preserving_parity(
    runs: &mut TrackedU32Vec<'_>,
    cur_color: bool,
    len: u32,
    max_runs: usize,
) -> Result<bool> {
    // `runs.len() % 2 == 0` expects white (`false`), `== 1` expects black (`true`).
    if (runs.buf.len() & 1) != usize::from(cur_color) {
        if let Some(last) = runs.buf.last_mut() {
            *last += len;
            return Ok(true);
        }
        debug_assert!(max_runs > 0 && runs.buf.capacity() > 0);
        runs.buf.push(0);
    }
    if runs.buf.len() >= max_runs {
        return Ok(false);
    }
    runs.push(len)?;
    Ok(true)
}

fn build_ref_changes(prev_runs: &[u32], width: u32, out: &mut TrackedU32Vec<'_>) -> Result<()> {
    out.buf.clear();
    let mut pos = 0u32;
    let mut prev_emitted_black = false;
    for (idx, &run) in prev_runs.iter().enumerate() {
        let is_black = (idx & 1) != 0;
        if run > 0 && is_black != prev_emitted_black {
            out.push(pos)?;
            prev_emitted_black = is_black;
        }
        pos = pos.saturating_add(run).min(width);
    }
    if prev_emitted_black && pos < width {
        out.push(pos)?;
    }
    out.ensure_additional(3)?;
    out.buf.push(width);
    out.buf.push(width);
    out.buf.push(width);
    Ok(())
}

#[inline]
fn find_b1_b2(
    ref_changes: &[u32],
    ref_cursor: &mut usize,
    a0: u32,
    a0_neg1: bool,
    cur_color: bool,
) -> (u32, u32) {
    while *ref_cursor > 0 && (a0_neg1 || ref_changes[*ref_cursor - 1] > a0) {
        *ref_cursor -= 1;
    }
    while *ref_cursor < ref_changes.len() - 2 {
        let pos = ref_changes[*ref_cursor];
        let right_of_a0 = a0_neg1 || pos > a0;
        let matches_target_color = (*ref_cursor & 1) == usize::from(cur_color);
        if right_of_a0 && matches_target_color {
            break;
        }
        *ref_cursor += 1;
    }
    let b1 = ref_changes[*ref_cursor];
    let b2 = ref_changes[*ref_cursor + 1];
    (b1, b2)
}

fn decode_1d_line(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncompressed: bool,
    advance_eol_on_bad: bool,
    runs: &mut TrackedU32Vec<'_>,
) -> Result<(LineOutcome, bool)> {
    runs.buf.clear();
    let max_runs = (width as usize).saturating_add(2);
    let mut cur_x = 0u32;
    let mut black = false;
    while cur_x < width {
        if allow_uncompressed {
            let (peek12, avail) = reader.peek_up_to(12);
            if avail == 12 && peek12 == UNCOMP_ESCAPE_1D_12 {
                reader.advance(12);
                match decode_uncompressed_segment(
                    reader,
                    runs,
                    &mut cur_x,
                    width,
                    &mut black,
                    LineOutcome::Eof1d,
                )? {
                    LineOutcome::Ok => continue,
                    other => return Ok((other, true)),
                }
            }
        }
        let res = decode_1d_run(reader, black, width - cur_x, advance_eol_on_bad);
        match res {
            Ok(run) => {
                if !push_run_preserving_parity(runs, black, run, max_runs)? {
                    return Ok((LineOutcome::BadLine, false));
                }
                cur_x += run;
                black = !black;
            }
            Err(RunErr::Eof) => return Ok((LineOutcome::Eof1d, false)),
            Err(RunErr::BadLine { advanced }) => return Ok((LineOutcome::BadLine, advanced)),
        }
    }
    Ok((LineOutcome::Ok, false))
}

#[cold]
fn finish_1d_err(
    painter: &mut WordBitmapPainter<'_>,
    sink: &mut dyn ChangeSink,
    cur_x: u32,
    width: u32,
    outcome: LineOutcome,
    bad_advanced: bool,
) -> Result<(LineOutcome, u32, bool, usize)> {
    painter.finish(true);
    let len = sink.finish_partial(cur_x, width)?;
    Ok((outcome, cur_x, bad_advanced, len))
}

#[cold]
fn finish_1d_run_err(
    painter: &mut WordBitmapPainter<'_>,
    sink: &mut dyn ChangeSink,
    cur_x: u32,
    width: u32,
    err: RunErr,
) -> Result<(LineOutcome, u32, bool, usize)> {
    match err {
        RunErr::Eof => finish_1d_err(painter, sink, cur_x, width, LineOutcome::Eof1d, false),
        RunErr::BadLine { advanced } => {
            finish_1d_err(painter, sink, cur_x, width, LineOutcome::BadLine, advanced)
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_1d_paint_fast_regs<const LSB_FIRST: bool, S: ChangeSink>(
    data: &[u8],
    byte_pos: &mut usize,
    bit_buf: &mut u64,
    bits_in_buf: &mut u8,
    width: u32,
    advance_eol_on_bad: bool,
    sink: &mut S,
    row_out: &mut [u8],
) -> Result<(LineOutcome, u32, bool, usize)> {
    sink.reset();
    let max_runs = width.saturating_add(2);

    let first_run = match decode_1d_run_regs::<LSB_FIRST>(
        data,
        byte_pos,
        bit_buf,
        bits_in_buf,
        false,
        width,
        advance_eol_on_bad,
    ) {
        Ok(run) if run == width => {
            row_out.fill(0);
            let len = sink.finish_sentinels(width)?;
            return Ok((LineOutcome::Ok, width, false, len));
        }
        Ok(run) => run,
        Err(err) => {
            row_out.fill(0);
            let len = sink.finish_partial(0, width)?;
            return Ok(match err {
                RunErr::Eof => (LineOutcome::Eof1d, 0, false, len),
                RunErr::BadLine { advanced } => (LineOutcome::BadLine, 0, advanced, len),
            });
        }
    };

    let mut cur_x = first_run;
    let mut run_count = 1u32;
    let mut painter = WordBitmapPainter::new(row_out);
    if cur_x > 0 {
        painter.advance_white_to(cur_x as usize);
    }

    while cur_x < width {
        let b_run = match decode_1d_run_regs::<LSB_FIRST>(
            data,
            byte_pos,
            bit_buf,
            bits_in_buf,
            true,
            width - cur_x,
            advance_eol_on_bad,
        ) {
            Ok(run) => run,
            Err(err) => {
                return finish_1d_run_err(&mut painter, sink, cur_x, width, err);
            }
        };
        if run_count >= max_runs {
            return finish_1d_err(
                &mut painter,
                sink,
                cur_x,
                width,
                LineOutcome::BadLine,
                false,
            );
        }
        run_count += 1;
        if b_run > 0 {
            if !sink.is_black_next() {
                sink.push_unique(cur_x)?;
            }
            let next_x = cur_x + b_run;
            painter.paint_black(cur_x as usize, next_x as usize);
            cur_x = next_x;
            if cur_x >= width {
                break;
            }
        }

        let w_run = match decode_1d_run_regs::<LSB_FIRST>(
            data,
            byte_pos,
            bit_buf,
            bits_in_buf,
            false,
            width - cur_x,
            advance_eol_on_bad,
        ) {
            Ok(run) => run,
            Err(err) => {
                return finish_1d_run_err(&mut painter, sink, cur_x, width, err);
            }
        };
        if run_count >= max_runs {
            return finish_1d_err(
                &mut painter,
                sink,
                cur_x,
                width,
                LineOutcome::BadLine,
                false,
            );
        }
        run_count += 1;
        if w_run > 0 {
            if sink.is_black_next() {
                sink.push_unique(cur_x)?;
            }
            cur_x += w_run;
            painter.advance_white_to(cur_x as usize);
        }
    }

    painter.finish(false);
    let len = sink.finish_sentinels(width)?;
    Ok((LineOutcome::Ok, cur_x, false, len))
}

#[cold]
fn decode_1d_paint_uncomp(
    reader: &mut BitReader<'_>,
    width: u32,
    advance_eol_on_bad: bool,
    sink: &mut dyn ChangeSink,
    row_out: &mut [u8],
) -> Result<(LineOutcome, u32, bool, usize)> {
    sink.reset();
    let mut cur_x = 0u32;
    let max_runs = width.saturating_add(2);
    let mut run_count = 0u32;
    let mut black = false;
    let mut painter = WordBitmapPainter::new(row_out);

    while cur_x < width {
        let (peek12, avail) = reader.peek_up_to(12);
        if avail == 12 && peek12 == UNCOMP_ESCAPE_1D_12 {
            reader.advance(12);
            match decode_uncompressed_into(
                reader,
                sink,
                &mut cur_x,
                width,
                &mut black,
                &mut painter,
                LineOutcome::Eof1d,
            )? {
                LineOutcome::Ok => continue,
                other => {
                    return finish_1d_err(&mut painter, sink, cur_x, width, other, true);
                }
            }
        }

        match decode_1d_run(reader, black, width - cur_x, advance_eol_on_bad) {
            Ok(run) => {
                if run_count >= max_runs {
                    return finish_1d_err(
                        &mut painter,
                        sink,
                        cur_x,
                        width,
                        LineOutcome::BadLine,
                        false,
                    );
                }
                run_count += 1;
                let next_x = cur_x + run;
                if run > 0 {
                    if sink.is_black_next() != black {
                        sink.toggle(cur_x, width)?;
                    }
                    painter.paint_to(black, cur_x, next_x);
                }
                cur_x = next_x;
                black = !black;
            }
            Err(err) => {
                return finish_1d_run_err(&mut painter, sink, cur_x, width, err);
            }
        }
    }

    painter.finish(false);
    let len = sink.finish_sentinels(width)?;
    Ok((LineOutcome::Ok, cur_x, false, len))
}

#[allow(clippy::too_many_arguments)]
fn decode_1d_paint_dispatch<S: ChangeSink>(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncomp: bool,
    advance_eol_on_bad: bool,
    sink: &mut S,
    row_out: &mut [u8],
) -> Result<(LineOutcome, u32, bool, usize)> {
    if allow_uncomp {
        return decode_1d_paint_uncomp(reader, width, advance_eol_on_bad, sink, row_out);
    }
    let data = reader.data;
    let mut byte_pos = reader.byte_pos;
    let mut bit_buf = reader.bit_buf;
    let mut bits_in_buf = reader.bits_in_buf;
    let res = if reader.lsb_first {
        decode_1d_paint_fast_regs::<true, S>(
            data,
            &mut byte_pos,
            &mut bit_buf,
            &mut bits_in_buf,
            width,
            advance_eol_on_bad,
            sink,
            row_out,
        )
    } else {
        decode_1d_paint_fast_regs::<false, S>(
            data,
            &mut byte_pos,
            &mut bit_buf,
            &mut bits_in_buf,
            width,
            advance_eol_on_bad,
            sink,
            row_out,
        )
    };
    reader.byte_pos = byte_pos;
    reader.bit_buf = bit_buf;
    reader.bits_in_buf = bits_in_buf;
    res
}

#[inline]
fn flush_accum_run(
    runs: &mut TrackedU32Vec<'_>,
    cur_color: bool,
    accum_run: u32,
    max_runs: usize,
) -> Result<bool> {
    if accum_run > 0 {
        return push_run_preserving_parity(runs, cur_color, accum_run, max_runs);
    }
    Ok(true)
}

#[allow(clippy::cast_possible_truncation)]
fn decode_2d_line(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncompressed: bool,
    ref_changes: &[u32],
    runs: &mut TrackedU32Vec<'_>,
) -> Result<LineOutcome> {
    runs.buf.clear();
    let max_runs = (width as usize).saturating_add(2);
    let mut a0 = 0u32;
    let mut a0_neg1 = true;
    let mut cur_color = false;
    let mut ref_cursor = 0usize;
    let mut accum_run = 0u32;

    loop {
        let cur_x = if a0_neg1 { 0 } else { a0 };
        if cur_x >= width {
            if !flush_accum_run(runs, cur_color, accum_run, max_runs)? {
                return Ok(LineOutcome::BadLine);
            }
            return Ok(LineOutcome::Ok);
        }
        let (peek10, avail) = reader.peek_up_to(10);
        if avail == 0 {
            let _ok = flush_accum_run(runs, cur_color, accum_run, max_runs)?;
            return Ok(LineOutcome::Eof2d);
        }
        let (mode, bits) = MODE_2D_LUT[usize::from(peek10)];
        if bits > avail {
            let _ok = flush_accum_run(runs, cur_color, accum_run, max_runs)?;
            return Ok(LineOutcome::Eof2d);
        }
        match mode {
            Mode2D::V0
            | Mode2D::Vr1
            | Mode2D::Vr2
            | Mode2D::Vr3
            | Mode2D::Vl1
            | Mode2D::Vl2
            | Mode2D::Vl3 => {
                let offset: i32 = match mode {
                    Mode2D::V0 => 0,
                    Mode2D::Vr1 => 1,
                    Mode2D::Vr2 => 2,
                    Mode2D::Vr3 => 3,
                    Mode2D::Vl1 => -1,
                    Mode2D::Vl2 => -2,
                    _ => -3,
                };
                reader.advance(bits);
                let (b1, _) = find_b1_b2(ref_changes, &mut ref_cursor, a0, a0_neg1, cur_color);
                let a1_i64 = i64::from(b1) + i64::from(offset);
                if a1_i64 < i64::from(cur_x) || a1_i64 > i64::from(width) {
                    let _ok = flush_accum_run(runs, cur_color, accum_run, max_runs)?;
                    return Ok(LineOutcome::BadLine);
                }
                let a1 = a1_i64.cast_unsigned() as u32;
                let step = a1 - cur_x;
                if !push_run_preserving_parity(runs, cur_color, accum_run + step, max_runs)? {
                    return Ok(LineOutcome::BadLine);
                }
                accum_run = 0;
                a0 = a1;
                a0_neg1 = false;
                cur_color = !cur_color;
            }
            Mode2D::Pass => {
                reader.advance(bits);
                let (_, b2) = find_b1_b2(ref_changes, &mut ref_cursor, a0, a0_neg1, cur_color);
                accum_run += b2 - cur_x;
                a0 = b2;
                a0_neg1 = false;
            }
            Mode2D::Horizontal => {
                reader.advance(bits);
                let r1 = match decode_1d_run(reader, cur_color, width - cur_x, false) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ok = flush_accum_run(runs, cur_color, accum_run, max_runs)?;
                        return Ok(match e {
                            RunErr::Eof => LineOutcome::Eof1d,
                            RunErr::BadLine { .. } => LineOutcome::BadLineHoriz,
                        });
                    }
                };
                let after_r1 = cur_x + r1;
                let r2 = match decode_1d_run(reader, !cur_color, width - after_r1, false) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ok = flush_accum_run(runs, cur_color, accum_run + r1, max_runs)?;
                        return Ok(match e {
                            RunErr::Eof => LineOutcome::Eof1d,
                            RunErr::BadLine { .. } => LineOutcome::BadLineHoriz,
                        });
                    }
                };
                if !push_run_preserving_parity(runs, cur_color, accum_run + r1, max_runs)?
                    || !push_run_preserving_parity(runs, !cur_color, r2, max_runs)?
                {
                    return Ok(LineOutcome::BadLine);
                }
                accum_run = 0;
                a0 = after_r1 + r2;
                a0_neg1 = false;
            }
            Mode2D::UncompressedExt if allow_uncompressed => {
                reader.advance(bits);
                if !flush_accum_run(runs, cur_color, accum_run, max_runs)? {
                    return Ok(LineOutcome::BadLine);
                }
                accum_run = 0;
                let mut uncomp_x = cur_x;
                match decode_uncompressed_segment(
                    reader,
                    runs,
                    &mut uncomp_x,
                    width,
                    &mut cur_color,
                    LineOutcome::Eof2d,
                )? {
                    LineOutcome::Ok => {
                        a0 = uncomp_x;
                        a0_neg1 = false;
                    }
                    other => return Ok(other),
                }
            }
            Mode2D::UncompressedExt | Mode2D::Extension | Mode2D::EolPrefix | Mode2D::Invalid => {
                let _ok = flush_accum_run(runs, cur_color, accum_run, max_runs)?;
                return Ok(LineOutcome::BadLine);
            }
        }
    }
}

#[cold]
fn finish_2d_err(
    mut painter: WordBitmapPainter<'_>,
    sink: &mut dyn ChangeSink,
    cur_x: u32,
    width: u32,
    outcome: LineOutcome,
) -> Result<(LineOutcome, u32, usize)> {
    painter.finish(true);
    let len = sink.finish_partial(cur_x, width)?;
    Ok((outcome, cur_x, len))
}

#[cold]
fn finish_2d_run_err(
    painter: WordBitmapPainter<'_>,
    sink: &mut dyn ChangeSink,
    cur_x: u32,
    width: u32,
    err: RunErr,
) -> Result<(LineOutcome, u32, usize)> {
    let outcome = match err {
        RunErr::Eof => LineOutcome::Eof1d,
        RunErr::BadLine { .. } => LineOutcome::BadLineHoriz,
    };
    finish_2d_err(painter, sink, cur_x, width, outcome)
}

struct Uncomp2dState<'a> {
    painter: WordBitmapPainter<'a>,
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
    cur_x: u32,
    cur_color: bool,
    ref_cursor: usize,
}

enum Uncomp2dStep<'a> {
    Continue(Uncomp2dState<'a>),
    Done((LineOutcome, u32, usize)),
}

#[cold]
fn decode_2d_uncomp_ext<'a>(
    data: &[u8],
    lsb_first: bool,
    width: u32,
    sink: &mut dyn ChangeSink,
    ref_changes: &[u32],
    mut st: Uncomp2dState<'a>,
) -> Result<(Uncomp2dStep<'a>, usize, u64, u8)> {
    st.bit_buf <<= 10;
    st.bits_in_buf -= 10;
    let mut reader = BitReader {
        data,
        byte_pos: st.byte_pos,
        bit_buf: st.bit_buf,
        bits_in_buf: st.bits_in_buf,
        lsb_first,
    };
    let mut uncomp_x = st.cur_x;
    let outcome = decode_uncompressed_into(
        &mut reader,
        sink,
        &mut uncomp_x,
        width,
        &mut st.cur_color,
        &mut st.painter,
        LineOutcome::Eof2d,
    );
    st.byte_pos = reader.byte_pos;
    st.bit_buf = reader.bit_buf;
    st.bits_in_buf = reader.bits_in_buf;
    match outcome? {
        LineOutcome::Ok => {
            if uncomp_x >= width {
                st.painter.finish(false);
                let len = sink.finish_sentinels(width)?;
                return Ok((
                    Uncomp2dStep::Done((LineOutcome::Ok, width, len)),
                    st.byte_pos,
                    st.bit_buf,
                    st.bits_in_buf,
                ));
            }
            let (_b1, _b2) = find_b1_b2(
                ref_changes,
                &mut st.ref_cursor,
                uncomp_x,
                false,
                st.cur_color,
            );
            st.cur_x = uncomp_x;
            let (bp, bb, bib) = (st.byte_pos, st.bit_buf, st.bits_in_buf);
            Ok((Uncomp2dStep::Continue(st), bp, bb, bib))
        }
        other => {
            let err_res = finish_2d_err(st.painter, sink, uncomp_x, width, other)?;
            Ok((
                Uncomp2dStep::Done(err_res),
                st.byte_pos,
                st.bit_buf,
                st.bits_in_buf,
            ))
        }
    }
}

#[inline(never)]
#[allow(clippy::cast_possible_truncation)]
#[allow(clippy::cast_possible_wrap)]
fn decode_2d_changes_and_paint_regs<const LSB_FIRST: bool, S: ChangeSink>(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncomp: bool,
    ref_changes: &[u32],
    sink: &mut S,
    row_out: &mut [u8],
) -> Result<(LineOutcome, u32, usize)> {
    sink.reset();
    let data = reader.data;
    let mut byte_pos = reader.byte_pos;
    let mut bit_buf = reader.bit_buf;
    let mut bits_in_buf = reader.bits_in_buf;
    let mut painter = WordBitmapPainter::new(row_out);
    let mut cur_x = 0u32;
    let mut cur_color = false;
    let mut ref_cursor = 0usize;

    let res = loop {
        if bits_in_buf < 10 {
            refill_cursor::<LSB_FIRST>(data, &mut byte_pos, &mut bit_buf, &mut bits_in_buf);
            if bits_in_buf == 0 {
                break finish_2d_err(painter, sink, cur_x, width, LineOutcome::Eof2d);
            }
        }
        if (bit_buf as i64) < 0 {
            // Fast V0 path (`1` bit): consumes 1 bit and advances `ref_cursor` directly by 1.
            bit_buf <<= 1;
            bits_in_buf -= 1;
            let b1 = ref_changes[ref_cursor];
            painter.paint_to(cur_color, cur_x, b1);
            if b1 >= width {
                painter.finish(false);
                let len = sink.finish_sentinels(width)?;
                break Ok((LineOutcome::Ok, width, len));
            }
            sink.push_unique(b1)?;
            ref_cursor += 1;
            cur_x = b1;
            cur_color = !cur_color;
            continue;
        }

        let avail = bits_in_buf.min(10);
        let (mode, bits) = MODE_2D_LUT[(bit_buf >> 54) as usize];
        if bits > avail {
            break finish_2d_err(painter, sink, cur_x, width, LineOutcome::Eof2d);
        }

        match mode {
            Mode2D::Vr1 | Mode2D::Vr2 | Mode2D::Vr3 | Mode2D::Vl1 | Mode2D::Vl2 | Mode2D::Vl3 => {
                let offset: i32 = match mode {
                    Mode2D::Vr1 => 1,
                    Mode2D::Vr2 => 2,
                    Mode2D::Vr3 => 3,
                    Mode2D::Vl1 => -1,
                    Mode2D::Vl2 => -2,
                    _ => -3,
                };
                bit_buf <<= bits;
                bits_in_buf -= bits;
                let b1 = ref_changes[ref_cursor];
                let a1_i64 = i64::from(b1) + i64::from(offset);
                if a1_i64 < i64::from(cur_x) || a1_i64 > i64::from(width) {
                    break finish_2d_err(painter, sink, cur_x, width, LineOutcome::BadLine);
                }
                let a1 = a1_i64.cast_unsigned() as u32;
                painter.paint_to(cur_color, cur_x, a1);
                if a1 >= width {
                    painter.finish(false);
                    let len = sink.finish_sentinels(width)?;
                    break Ok((LineOutcome::Ok, width, len));
                }
                if offset > 0 {
                    sink.push_unique(a1)?;
                    ref_cursor += 1;
                    while ref_cursor + 2 < ref_changes.len() && ref_changes[ref_cursor] <= a1 {
                        ref_cursor += 2;
                    }
                } else {
                    sink.toggle(a1, width)?;
                    ref_cursor += 1;
                    while ref_cursor >= 2 && ref_changes[ref_cursor - 2] > a1 {
                        ref_cursor -= 2;
                    }
                }
                cur_x = a1;
                cur_color = !cur_color;
            }
            Mode2D::Pass => {
                bit_buf <<= 4;
                bits_in_buf -= 4;
                let b2 = ref_changes[ref_cursor + 1];
                painter.paint_to(cur_color, cur_x, b2);
                if b2 >= width {
                    painter.finish(false);
                    let len = sink.finish_sentinels(width)?;
                    break Ok((LineOutcome::Ok, width, len));
                }
                ref_cursor += 2;
                cur_x = b2;
            }
            Mode2D::Horizontal => {
                bit_buf <<= 3;
                bits_in_buf -= 3;
                let r1 = match decode_1d_run_regs::<LSB_FIRST>(
                    data,
                    &mut byte_pos,
                    &mut bit_buf,
                    &mut bits_in_buf,
                    cur_color,
                    width - cur_x,
                    false,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        break finish_2d_run_err(painter, sink, cur_x, width, e);
                    }
                };
                let after_r1 = cur_x + r1;
                painter.paint_to(cur_color, cur_x, after_r1);
                sink.toggle(after_r1, width)?;
                let r2 = match decode_1d_run_regs::<LSB_FIRST>(
                    data,
                    &mut byte_pos,
                    &mut bit_buf,
                    &mut bits_in_buf,
                    !cur_color,
                    width - after_r1,
                    false,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        break finish_2d_run_err(painter, sink, after_r1, width, e);
                    }
                };
                let after_r2 = after_r1 + r2;
                painter.paint_to(!cur_color, after_r1, after_r2);
                if after_r2 >= width {
                    painter.finish(false);
                    let len = sink.finish_sentinels(width)?;
                    break Ok((LineOutcome::Ok, width, len));
                }
                sink.toggle(after_r2, width)?;
                while ref_cursor + 2 < ref_changes.len() && ref_changes[ref_cursor] <= after_r2 {
                    ref_cursor += 2;
                }
                cur_x = after_r2;
            }
            Mode2D::UncompressedExt if allow_uncomp => {
                let (step, next_bp, next_bb, next_bib) = decode_2d_uncomp_ext(
                    data,
                    LSB_FIRST,
                    width,
                    sink,
                    ref_changes,
                    Uncomp2dState {
                        painter,
                        byte_pos,
                        bit_buf,
                        bits_in_buf,
                        cur_x,
                        cur_color,
                        ref_cursor,
                    },
                )?;
                byte_pos = next_bp;
                bit_buf = next_bb;
                bits_in_buf = next_bib;
                match step {
                    Uncomp2dStep::Continue(st) => {
                        painter = st.painter;
                        cur_x = st.cur_x;
                        cur_color = st.cur_color;
                        ref_cursor = st.ref_cursor;
                    }
                    Uncomp2dStep::Done(done_res) => break Ok(done_res),
                }
            }
            Mode2D::V0
            | Mode2D::UncompressedExt
            | Mode2D::Extension
            | Mode2D::EolPrefix
            | Mode2D::Invalid => {
                break finish_2d_err(painter, sink, cur_x, width, LineOutcome::BadLine);
            }
        }
    };
    reader.byte_pos = byte_pos;
    reader.bit_buf = bit_buf;
    reader.bits_in_buf = bits_in_buf;
    res
}

fn decode_2d_changes_and_paint_dispatch<S: ChangeSink>(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncompressed: bool,
    ref_changes: &[u32],
    sink: &mut S,
    row_out: &mut [u8],
) -> Result<(LineOutcome, u32, usize)> {
    if reader.lsb_first {
        decode_2d_changes_and_paint_regs::<true, S>(
            reader,
            width,
            allow_uncompressed,
            ref_changes,
            sink,
            row_out,
        )
    } else {
        decode_2d_changes_and_paint_regs::<false, S>(
            reader,
            width,
            allow_uncompressed,
            ref_changes,
            sink,
            row_out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn init_fast_changes<'a>(
    ref_changes: &'a mut Vec<u32>,
    cur_changes: &'a mut Vec<u32>,
    ref_res: &'a mut TrackedSlot,
    cur_res: &'a mut TrackedSlot,
    tracker: &'a Arc<AllocTracker>,
    width_u32: u32,
    rows_usize: usize,
    max_changes_cap: usize,
) -> Result<FastChanges<'a>> {
    if rows_usize == 1 {
        return Ok(FastChanges::Noop([width_u32; 3]));
    }
    if !tracker.is_capped() {
        ref_res.reserve_vec_for_len(tracker, ref_changes, max_changes_cap)?;
        ref_changes.resize(max_changes_cap, 0);
        ref_changes[..3].copy_from_slice(&[width_u32, width_u32, width_u32]);
        cur_res.reserve_vec_for_len(tracker, cur_changes, max_changes_cap)?;
        cur_changes.resize(max_changes_cap, 0);
        return Ok(FastChanges::Slice {
            ref_buf: ref_changes,
            cur_buf: cur_changes,
            ref_slot: ref_res,
            cur_slot: cur_res,
            ref_len: 3,
        });
    }
    let ref_vec = TrackedU32Vec::init(ref_changes, ref_res, 3, max_changes_cap, tracker)?;
    ref_vec
        .buf
        .extend_from_slice(&[width_u32, width_u32, width_u32]);
    let cur_vec = TrackedU32Vec::init(cur_changes, cur_res, 0, max_changes_cap, tracker)?;
    Ok(FastChanges::Tracked { ref_vec, cur_vec })
}

type RowFiller<'a> = dyn FnMut(&mut [u8], &[u32], u32) + 'a;

/// Reusable scratch buffers for [`CcittDecoder`] across strips/tiles.
#[derive(Debug, Default)]
pub(crate) struct CcittDecodeState {
    runs: Vec<u32>,
    prev_runs: Vec<u32>,
    ref_changes: Vec<u32>,
    cur_changes: Vec<u32>,
    prev_good_row: Vec<u8>,
    runs_res: TrackedSlot,
    prev_runs_res: TrackedSlot,
    ref_changes_res: TrackedSlot,
    cur_changes_res: TrackedSlot,
    prev_good_res: TrackedSlot,
}

impl Clone for CcittDecodeState {
    fn clone(&self) -> Self {
        Self {
            runs: self.runs.clone(),
            prev_runs: self.prev_runs.clone(),
            ref_changes: self.ref_changes.clone(),
            cur_changes: self.cur_changes.clone(),
            prev_good_row: self.prev_good_row.clone(),
            runs_res: TrackedSlot::new(),
            prev_runs_res: TrackedSlot::new(),
            ref_changes_res: TrackedSlot::new(),
            cur_changes_res: TrackedSlot::new(),
            prev_good_res: TrackedSlot::new(),
        }
    }
}

impl CcittDecodeState {
    /// Creates empty reusable decoder scratch buffers.
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            runs: Vec::new(),
            prev_runs: Vec::new(),
            ref_changes: Vec::new(),
            cur_changes: Vec::new(),
            prev_good_row: Vec::new(),
            runs_res: TrackedSlot::new(),
            prev_runs_res: TrackedSlot::new(),
            ref_changes_res: TrackedSlot::new(),
            cur_changes_res: TrackedSlot::new(),
            prev_good_res: TrackedSlot::new(),
        }
    }

    /// Clears and releases decoder scratch buffers.
    pub(crate) fn clear(&mut self) {
        self.runs = Vec::new();
        self.prev_runs = Vec::new();
        self.ref_changes = Vec::new();
        self.cur_changes = Vec::new();
        self.prev_good_row = Vec::new();
        self.runs_res.release();
        self.prev_runs_res.release();
        self.ref_changes_res.release();
        self.cur_changes_res.release();
        self.prev_good_res.release();
    }
}

enum FastChanges<'a> {
    Noop([u32; 3]),
    Slice {
        ref_buf: &'a mut Vec<u32>,
        cur_buf: &'a mut Vec<u32>,
        ref_slot: &'a mut TrackedSlot,
        cur_slot: &'a mut TrackedSlot,
        ref_len: usize,
    },
    Tracked {
        ref_vec: TrackedU32Vec<'a>,
        cur_vec: TrackedU32Vec<'a>,
    },
}

enum Fax3Scratch<'a> {
    Fast(Option<FastChanges<'a>>),
    Custom {
        runs: TrackedU32Vec<'a>,
        prev_runs: TrackedU32Vec<'a>,
        ref_changes: TrackedU32Vec<'a>,
    },
}

impl FastChanges<'_> {
    #[inline]
    fn ref_is_all_white(&self, width: u32) -> bool {
        match self {
            Self::Noop(arr) => arr[0] == width,
            Self::Slice { ref_buf, .. } => ref_buf[0] == width,
            Self::Tracked { ref_vec, .. } => ref_vec.buf[0] == width,
        }
    }

    #[inline]
    fn decode_1d_row(
        &mut self,
        reader: &mut BitReader<'_>,
        width: u32,
        allow_uncomp: bool,
        advance_eol_on_bad: bool,
        row_out: &mut [u8],
    ) -> Result<(LineOutcome, bool, usize)> {
        let (outcome, _cx, bad_adv, len) = match self {
            Self::Noop(_) => {
                let mut sink = NoopChangeSink;
                decode_1d_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    advance_eol_on_bad,
                    &mut sink,
                    row_out,
                )
            }
            Self::Slice { cur_buf, .. } => {
                let mut sink = SliceChangeSink::new(cur_buf);
                decode_1d_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    advance_eol_on_bad,
                    &mut sink,
                    row_out,
                )
            }
            Self::Tracked { cur_vec, .. } => {
                let mut sink = TrackedChangeSink { vec: cur_vec };
                decode_1d_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    advance_eol_on_bad,
                    &mut sink,
                    row_out,
                )
            }
        }?;
        Ok((outcome, bad_adv, len))
    }

    #[inline]
    fn decode_2d_row(
        &mut self,
        reader: &mut BitReader<'_>,
        width: u32,
        allow_uncomp: bool,
        row_out: &mut [u8],
    ) -> Result<(LineOutcome, usize)> {
        let (outcome, _cx, len) = match self {
            Self::Noop(arr) => {
                let mut sink = SliceChangeSink::new(&mut []);
                decode_2d_changes_and_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    arr,
                    &mut sink,
                    row_out,
                )
            }
            Self::Slice {
                ref_buf,
                cur_buf,
                ref_len,
                ..
            } => {
                let mut sink = SliceChangeSink::new(cur_buf);
                decode_2d_changes_and_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    &ref_buf[..*ref_len],
                    &mut sink,
                    row_out,
                )
            }
            Self::Tracked {
                ref_vec, cur_vec, ..
            } => {
                let mut sink = TrackedChangeSink { vec: cur_vec };
                decode_2d_changes_and_paint_dispatch(
                    reader,
                    width,
                    allow_uncomp,
                    ref_vec.buf,
                    &mut sink,
                    row_out,
                )
            }
        }?;
        Ok((outcome, len))
    }

    #[inline]
    fn commit_cur(&mut self, cur_len: usize) {
        match self {
            Self::Noop(_) => {}
            Self::Slice {
                ref_buf,
                cur_buf,
                ref_slot,
                cur_slot,
                ref_len,
            } => {
                core::mem::swap(ref_buf, cur_buf);
                core::mem::swap(ref_slot, cur_slot);
                *ref_len = cur_len;
            }
            Self::Tracked { ref_vec, cur_vec } => {
                core::mem::swap(ref_vec, cur_vec);
            }
        }
    }
}

/// Stateful CCITT Fax (`RLE`, `RLEW`, `Group 3`, `Group 4`) decoder.
#[derive(Debug, Clone)]
pub struct CcittDecoder {
    options: CcittOptions,
}

impl CcittDecoder {
    /// Creates a decoder configured with [`CcittOptions`].
    #[must_use]
    pub const fn new(options: CcittOptions) -> Self {
        Self { options }
    }

    /// Decodes a CCITT compressed strip or tile into `output` using the configured filler
    /// (`options.fill_func` or [`default_fill_runs`]).
    pub fn decode(&self, input: &[u8], output: &mut [u8]) -> Result<CcittDecodeReport> {
        self.decode_tracked(input, output, None)
    }

    /// Decodes a CCITT compressed strip or tile into `output`, charging scratch allocations to `tracker`.
    pub(crate) fn decode_tracked(
        &self,
        input: &[u8],
        output: &mut [u8],
        tracker: Option<&Arc<AllocTracker>>,
    ) -> Result<CcittDecodeReport> {
        let mut state = CcittDecodeState::new();
        self.decode_tracked_with_state(input, output, tracker, &mut state)
    }

    pub(crate) fn decode_tracked_with_state(
        &self,
        input: &[u8],
        output: &mut [u8],
        tracker: Option<&Arc<AllocTracker>>,
        state: &mut CcittDecodeState,
    ) -> Result<CcittDecodeReport> {
        let res = if let Some(func) = self.options.fill_func {
            let mut f = func;
            self.decode_inner(input, output, false, tracker, state, &mut f)
        } else {
            let mut f = default_fill_runs as super::FaxFillFunc;
            self.decode_inner(input, output, true, tracker, state, &mut f)
        };
        if res.is_err() {
            state.clear();
        }
        res
    }

    /// Decodes a CCITT compressed strip or tile into `output`, invoking `filler` per scanline.
    pub fn decode_with_filler<F>(
        &self,
        input: &[u8],
        output: &mut [u8],
        mut filler: F,
    ) -> Result<CcittDecodeReport>
    where
        F: FnMut(&mut [u8], &[u32], u32),
    {
        let mut state = CcittDecodeState::new();
        self.decode_inner(input, output, false, None, &mut state, &mut filler)
    }

    fn decode_inner(
        &self,
        input: &[u8],
        output: &mut [u8],
        use_default_filler: bool,
        external_tracker: Option<&Arc<AllocTracker>>,
        state: &mut CcittDecodeState,
        filler: &mut RowFiller<'_>,
    ) -> Result<CcittDecodeReport> {
        static UNCAPPED_TRACKER: std::sync::LazyLock<Arc<AllocTracker>> =
            std::sync::LazyLock::new(|| Arc::new(AllocTracker::new(&OpenOptions::default())));

        let (width_usize, rows_usize, total_bytes) = self.options.validate()?;
        if output.len() < total_bytes {
            return Err(TiffError::InvalidParameter(format!(
                "CCITT output buffer too small: need {total_bytes} bytes, got {}",
                output.len()
            )));
        }
        let row_bytes = width_usize.div_ceil(8);
        let width_u32 = self.options.width;
        let mode = self.options.effective_fax_mode();
        let mut reader = BitReader::new(input, self.options.fill_order);

        let owned_tracker = (external_tracker.is_none()
            && (self.options.max_single_mem_alloc.is_some()
                || self.options.max_cumulated_mem_alloc.is_some()))
        .then(|| {
            let open_opts = OpenOptions {
                max_single_mem_alloc: self.options.max_single_mem_alloc,
                max_cumulated_mem_alloc: self.options.max_cumulated_mem_alloc,
                ..OpenOptions::default()
            };
            Arc::new(AllocTracker::new(&open_opts))
        });
        let tracker: &Arc<AllocTracker> =
            external_tracker.unwrap_or_else(|| owned_tracker.as_ref().unwrap_or(&UNCAPPED_TRACKER));

        let max_runs_cap = width_usize.saturating_add(2);
        let max_changes_cap = width_usize.saturating_add(5);
        let is_fax3_2d = self.options.scheme == CcittScheme::Fax3
            && self
                .options
                .group3_options
                .contains(Group3Options::ENCODING_2D);
        let needs_prev_good =
            self.options.scheme == CcittScheme::Fax3 && self.options.regenerate_bad_lines;

        if needs_prev_good {
            state.prev_good_res.reserve_vec_for_len(
                tracker,
                &mut state.prev_good_row,
                row_bytes,
            )?;
            state.prev_good_row.clear();
            state.prev_good_row.resize(row_bytes, 0);
        }

        let mut report = CcittDecodeReport::default();
        let mut cur_consecutive = 0u32;

        match self.options.scheme {
            CcittScheme::Rle | CcittScheme::Rlew => {
                let word_align =
                    self.options.scheme == CcittScheme::Rlew || mode.contains(FaxMode::WORDALIGN);
                if use_default_filler {
                    let mut sink = NoopChangeSink;
                    for row_idx in 0..rows_usize {
                        let bits_before_row = reader.remaining();
                        let row_slice = &mut output[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        let (outcome, _cx, bad_advanced, _len) = decode_1d_paint_dispatch(
                            &mut reader,
                            width_u32,
                            false,
                            true,
                            &mut sink,
                            row_slice,
                        )?;
                        if outcome == LineOutcome::Ok {
                            cur_consecutive = 0;
                        } else if outcome == LineOutcome::Eof1d
                            && self.options.tolerant_recovery
                            && row_idx + 1 == rows_usize
                            && (row_idx > 0 || bits_before_row > 0)
                        {
                            break;
                        } else if outcome == LineOutcome::BadLine && self.options.tolerant_recovery
                        {
                            report.bad_fax_lines += 1;
                            cur_consecutive += 1;
                            report.consecutive_bad_fax_lines =
                                report.consecutive_bad_fax_lines.max(cur_consecutive);
                            report.clean_fax_data = CleanFaxData::Unclean;
                            if !bad_advanced {
                                reader.advance_past_byte_if_aligned();
                            }
                        } else {
                            return Err(TiffError::CodecError(format!(
                                "CCITT RLE/RLEW decode failed at line {row_idx}"
                            )));
                        }
                        if word_align {
                            reader.align_word();
                        } else {
                            reader.align_byte();
                        }
                    }
                } else {
                    let mut runs = TrackedU32Vec::init(
                        &mut state.runs,
                        &mut state.runs_res,
                        max_runs_cap.min(256),
                        max_runs_cap,
                        tracker,
                    )?;
                    for row_idx in 0..rows_usize {
                        let bits_before_row = reader.remaining();
                        let (outcome, bad_advanced) =
                            decode_1d_line(&mut reader, width_u32, false, true, &mut runs)?;
                        let row_slice = &mut output[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        if outcome == LineOutcome::Ok {
                            filler(row_slice, runs.buf, width_u32);
                            cur_consecutive = 0;
                        } else if outcome == LineOutcome::Eof1d
                            && self.options.tolerant_recovery
                            && row_idx + 1 == rows_usize
                            && (row_idx > 0 || bits_before_row > 0)
                        {
                            filler(row_slice, runs.buf, width_u32);
                            break;
                        } else if outcome == LineOutcome::BadLine && self.options.tolerant_recovery
                        {
                            filler(row_slice, runs.buf, width_u32);
                            report.bad_fax_lines += 1;
                            cur_consecutive += 1;
                            report.consecutive_bad_fax_lines =
                                report.consecutive_bad_fax_lines.max(cur_consecutive);
                            report.clean_fax_data = CleanFaxData::Unclean;
                            if !bad_advanced {
                                reader.advance_past_byte_if_aligned();
                            }
                        } else {
                            return Err(TiffError::CodecError(format!(
                                "CCITT RLE/RLEW decode failed at line {row_idx}"
                            )));
                        }
                        if word_align {
                            reader.align_word();
                        } else {
                            reader.align_byte();
                        }
                    }
                }
            }
            CcittScheme::Fax3 => {
                let is_2d = is_fax3_2d;
                let allow_uncomp = self
                    .options
                    .group3_options
                    .contains(Group3Options::UNCOMPRESSED);
                let mut expect_eol = !mode.contains(FaxMode::NOEOL);
                let byte_align = mode.contains(FaxMode::BYTEALIGN);
                let word_align = mode.contains(FaxMode::WORDALIGN);

                let mut scratch = if use_default_filler {
                    Fax3Scratch::Fast(if is_2d {
                        Some(init_fast_changes(
                            &mut state.ref_changes,
                            &mut state.cur_changes,
                            &mut state.ref_changes_res,
                            &mut state.cur_changes_res,
                            tracker,
                            width_u32,
                            rows_usize,
                            max_changes_cap,
                        )?)
                    } else {
                        None
                    })
                } else {
                    let runs = TrackedU32Vec::init(
                        &mut state.runs,
                        &mut state.runs_res,
                        max_runs_cap.min(256),
                        max_runs_cap,
                        tracker,
                    )?;
                    let prev_runs = TrackedU32Vec::init(
                        &mut state.prev_runs,
                        &mut state.prev_runs_res,
                        if is_2d { max_runs_cap.min(256) } else { 0 },
                        max_runs_cap,
                        tracker,
                    )?;
                    let ref_changes = TrackedU32Vec::init(
                        &mut state.ref_changes,
                        &mut state.ref_changes_res,
                        if is_2d { max_changes_cap.min(256) } else { 0 },
                        max_changes_cap,
                        tracker,
                    )?;
                    if is_2d {
                        prev_runs.buf.push(width_u32);
                    }
                    Fax3Scratch::Custom {
                        runs,
                        prev_runs,
                        ref_changes,
                    }
                };

                for row_idx in 0..rows_usize {
                    let bits_before_row = reader.remaining();
                    let mut line_is_1d = !is_2d;
                    if expect_eol {
                        if !reader.consume_eol() {
                            if row_idx == 0 {
                                if bits_before_row == 0 {
                                    return Err(TiffError::CodecError(
                                        "CCITT Fax3 missing initial EOL".to_owned(),
                                    ));
                                }
                                let saved = reader;
                                if !reader.sync_to_eol() {
                                    if is_2d {
                                        return Err(TiffError::CodecError(
                                            "CCITT Fax3 missing initial EOL".to_owned(),
                                        ));
                                    }
                                    // Match C Fax3Decode1D: rewinds to bit 0 and decodes without EOLs
                                    // when a 1D strip has no EOL markers at all.
                                    reader = saved;
                                    expect_eol = false;
                                }
                            } else if !reader.sync_to_eol() {
                                if self.options.tolerant_recovery {
                                    if use_default_filler {
                                        output[row_idx * row_bytes..rows_usize * row_bytes].fill(0);
                                    } else {
                                        for rem_idx in row_idx..rows_usize {
                                            let row_slice = &mut output
                                                [rem_idx * row_bytes..(rem_idx + 1) * row_bytes];
                                            filler(row_slice, &[width_u32], width_u32);
                                        }
                                    }
                                    break;
                                }
                                return Err(TiffError::CodecError(format!(
                                    "CCITT Fax3 premature EOF waiting for EOL at line {row_idx}"
                                )));
                            }
                        }
                        if expect_eol {
                            if is_2d {
                                let Some(tag_1d) = reader.read_bit() else {
                                    return Err(TiffError::CodecError(format!(
                                        "CCITT Fax3 missing 2D tag bit at line {row_idx}"
                                    )));
                                };
                                line_is_1d = tag_1d;
                            }
                            // ITU-T T.4 RTC requires >=6 consecutive empty EOLs followed only by
                            // EOF or all-zero padding (avoid miscounting trailing scanlines after 5 empty EOLs).
                            if row_idx > 0 && reader.peek_is_eol() {
                                let saved = reader;
                                let mut eol_count = 1u32;
                                while eol_count < 6 && reader.consume_eol() {
                                    if is_2d && reader.read_bit().is_none() {
                                        break;
                                    }
                                    eol_count += 1;
                                }
                                if eol_count >= 6 {
                                    while reader.consume_eol() {
                                        if is_2d && reader.read_bit().is_none() {
                                            break;
                                        }
                                    }
                                    if reader.remaining_is_all_zero() {
                                        if use_default_filler {
                                            output[row_idx * row_bytes..rows_usize * row_bytes]
                                                .fill(0);
                                        } else {
                                            for rem_idx in row_idx..rows_usize {
                                                let row_slice = &mut output[rem_idx * row_bytes
                                                    ..(rem_idx + 1) * row_bytes];
                                                filler(row_slice, &[width_u32], width_u32);
                                            }
                                        }
                                        break;
                                    }
                                }
                                reader = saved;
                            }
                        }
                    }

                    let row_slice = &mut output[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    match &mut scratch {
                        Fax3Scratch::Fast(fast_changes) => {
                            let (outcome, bad_advanced, cur_len) =
                                if let Some(fc) = fast_changes.as_mut() {
                                    if line_is_1d {
                                        fc.decode_1d_row(
                                            &mut reader,
                                            width_u32,
                                            allow_uncomp,
                                            !expect_eol,
                                            row_slice,
                                        )?
                                    } else {
                                        let (out_2d, len) = fc.decode_2d_row(
                                            &mut reader,
                                            width_u32,
                                            allow_uncomp,
                                            row_slice,
                                        )?;
                                        (out_2d, false, len)
                                    }
                                } else {
                                    let mut sink = NoopChangeSink;
                                    let (out_1d, _cx, bad_adv, _len) = decode_1d_paint_dispatch(
                                        &mut reader,
                                        width_u32,
                                        allow_uncomp,
                                        !expect_eol,
                                        &mut sink,
                                        row_slice,
                                    )?;
                                    (out_1d, bad_adv, 0)
                                };

                            if outcome == LineOutcome::Ok {
                                if needs_prev_good {
                                    state.prev_good_row.copy_from_slice(row_slice);
                                }
                                if let Some(fc) = fast_changes.as_mut() {
                                    fc.commit_cur(cur_len);
                                }
                                cur_consecutive = 0;
                                if !expect_eol {
                                    if word_align {
                                        reader.align_word();
                                    } else if byte_align {
                                        reader.align_byte();
                                    }
                                }
                            } else if matches!(outcome, LineOutcome::Eof1d | LineOutcome::Eof2d) {
                                if self.options.tolerant_recovery
                                    && bits_before_row > 0
                                    && (!is_2d || (row_idx > 0 && outcome == LineOutcome::Eof1d))
                                {
                                    output[(row_idx + 1) * row_bytes..rows_usize * row_bytes]
                                        .fill(0);
                                    break;
                                }
                                return Err(TiffError::CodecError(format!(
                                    "CCITT Fax3 premature EOF at line {row_idx}"
                                )));
                            } else if !expect_eol && !self.options.tolerant_recovery {
                                return Err(TiffError::CodecError(format!(
                                    "CCITT Fax3 NOEOL decode failed at line {row_idx}"
                                )));
                            } else {
                                report.bad_fax_lines += 1;
                                cur_consecutive += 1;
                                if cur_consecutive > report.consecutive_bad_fax_lines {
                                    report.consecutive_bad_fax_lines = cur_consecutive;
                                }
                                if self.options.regenerate_bad_lines {
                                    row_slice.copy_from_slice(&state.prev_good_row);
                                    report.clean_fax_data = CleanFaxData::Regenerated;
                                } else {
                                    if let Some(fc) = fast_changes.as_mut() {
                                        fc.commit_cur(cur_len);
                                    }
                                    report.clean_fax_data = CleanFaxData::Unclean;
                                }
                                if !expect_eol {
                                    if word_align {
                                        if !bad_advanced {
                                            reader.advance_past_byte_if_aligned();
                                        }
                                        reader.align_word();
                                    } else if byte_align {
                                        if !bad_advanced {
                                            reader.advance_past_byte_if_aligned();
                                        }
                                        reader.align_byte();
                                    } else if !reader.sync_to_eol() {
                                        output[(row_idx + 1) * row_bytes..rows_usize * row_bytes]
                                            .fill(0);
                                        break;
                                    }
                                }
                            }
                        }
                        Fax3Scratch::Custom {
                            runs,
                            prev_runs,
                            ref_changes,
                        } => {
                            let (outcome, bad_advanced) = if line_is_1d {
                                decode_1d_line(
                                    &mut reader,
                                    width_u32,
                                    allow_uncomp,
                                    !expect_eol,
                                    runs,
                                )?
                            } else {
                                build_ref_changes(prev_runs.buf, width_u32, ref_changes)?;
                                let out_2d = decode_2d_line(
                                    &mut reader,
                                    width_u32,
                                    allow_uncomp,
                                    ref_changes.buf,
                                    runs,
                                )?;
                                (out_2d, false)
                            };

                            if outcome == LineOutcome::Ok {
                                filler(row_slice, runs.buf, width_u32);
                                if needs_prev_good {
                                    state.prev_good_row.copy_from_slice(row_slice);
                                }
                                if is_2d {
                                    core::mem::swap(prev_runs, runs);
                                }
                                cur_consecutive = 0;
                                if !expect_eol {
                                    if word_align {
                                        reader.align_word();
                                    } else if byte_align {
                                        reader.align_byte();
                                    }
                                }
                            } else if matches!(outcome, LineOutcome::Eof1d | LineOutcome::Eof2d) {
                                if self.options.tolerant_recovery
                                    && bits_before_row > 0
                                    && (!is_2d || (row_idx > 0 && outcome == LineOutcome::Eof1d))
                                {
                                    filler(row_slice, runs.buf, width_u32);
                                    for rem_idx in (row_idx + 1)..rows_usize {
                                        let rem_slice = &mut output
                                            [rem_idx * row_bytes..(rem_idx + 1) * row_bytes];
                                        filler(rem_slice, &[width_u32], width_u32);
                                    }
                                    break;
                                }
                                return Err(TiffError::CodecError(format!(
                                    "CCITT Fax3 premature EOF at line {row_idx}"
                                )));
                            } else if !expect_eol && !self.options.tolerant_recovery {
                                return Err(TiffError::CodecError(format!(
                                    "CCITT Fax3 NOEOL decode failed at line {row_idx}"
                                )));
                            } else {
                                report.bad_fax_lines += 1;
                                cur_consecutive += 1;
                                if cur_consecutive > report.consecutive_bad_fax_lines {
                                    report.consecutive_bad_fax_lines = cur_consecutive;
                                }
                                if self.options.regenerate_bad_lines {
                                    row_slice.copy_from_slice(&state.prev_good_row);
                                    report.clean_fax_data = CleanFaxData::Regenerated;
                                } else {
                                    filler(row_slice, runs.buf, width_u32);
                                    if is_2d {
                                        core::mem::swap(prev_runs, runs);
                                    }
                                    report.clean_fax_data = CleanFaxData::Unclean;
                                }
                                if !expect_eol {
                                    if word_align {
                                        if !bad_advanced {
                                            reader.advance_past_byte_if_aligned();
                                        }
                                        reader.align_word();
                                    } else if byte_align {
                                        if !bad_advanced {
                                            reader.advance_past_byte_if_aligned();
                                        }
                                        reader.align_byte();
                                    } else if !reader.sync_to_eol() {
                                        for rem_idx in (row_idx + 1)..rows_usize {
                                            let rem_slice = &mut output
                                                [rem_idx * row_bytes..(rem_idx + 1) * row_bytes];
                                            filler(rem_slice, &[width_u32], width_u32);
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CcittScheme::Fax4 => {
                let allow_uncomp = self
                    .options
                    .group4_options
                    .contains(Group4Options::UNCOMPRESSED);
                let mut row_idx = 0usize;

                if use_default_filler {
                    let mut fast_changes = init_fast_changes(
                        &mut state.ref_changes,
                        &mut state.cur_changes,
                        &mut state.ref_changes_res,
                        &mut state.cur_changes_res,
                        tracker,
                        width_u32,
                        rows_usize,
                        max_changes_cap,
                    )?;

                    while row_idx < rows_usize {
                        if fast_changes.ref_is_all_white(width_u32) {
                            let ones = reader.leading_ones(rows_usize - row_idx);
                            if ones > 0 {
                                output[row_idx * row_bytes..(row_idx + ones) * row_bytes].fill(0);
                                row_idx += ones;
                                continue;
                            }
                        }
                        if row_idx > 0 && reader.consume_eol() {
                            let _second_eol = reader.consume_eol();
                            output[row_idx * row_bytes..rows_usize * row_bytes].fill(0);
                            break;
                        }
                        let row_slice = &mut output[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        let (outcome, cur_len) = fast_changes.decode_2d_row(
                            &mut reader,
                            width_u32,
                            allow_uncomp,
                            row_slice,
                        )?;
                        if outcome != LineOutcome::Ok {
                            if self.options.tolerant_recovery
                                && (row_idx > 0
                                    || matches!(
                                        outcome,
                                        LineOutcome::Eof1d | LineOutcome::BadLineHoriz
                                    ))
                            {
                                output[(row_idx + 1) * row_bytes..rows_usize * row_bytes].fill(0);
                                if matches!(
                                    outcome,
                                    LineOutcome::BadLine | LineOutcome::BadLineHoriz
                                ) {
                                    report.bad_fax_lines += 1;
                                    cur_consecutive += 1;
                                    report.consecutive_bad_fax_lines =
                                        report.consecutive_bad_fax_lines.max(cur_consecutive);
                                    report.clean_fax_data = CleanFaxData::Unclean;
                                }
                                break;
                            }
                            return Err(TiffError::CodecError(format!(
                                "CCITT Fax4 decode failed at line {row_idx}"
                            )));
                        }
                        fast_changes.commit_cur(cur_len);
                        row_idx += 1;
                    }
                } else {
                    let mut runs = TrackedU32Vec::init(
                        &mut state.runs,
                        &mut state.runs_res,
                        max_runs_cap.min(256),
                        max_runs_cap,
                        tracker,
                    )?;
                    let mut prev_runs = TrackedU32Vec::init(
                        &mut state.prev_runs,
                        &mut state.prev_runs_res,
                        max_runs_cap.min(256),
                        max_runs_cap,
                        tracker,
                    )?;
                    let mut ref_changes = TrackedU32Vec::init(
                        &mut state.ref_changes,
                        &mut state.ref_changes_res,
                        max_changes_cap.min(256),
                        max_changes_cap,
                        tracker,
                    )?;
                    prev_runs.buf.push(width_u32);

                    while row_idx < rows_usize {
                        if row_idx > 0 && reader.consume_eol() {
                            let _second_eol = reader.consume_eol();
                            for rem_idx in row_idx..rows_usize {
                                let row_slice =
                                    &mut output[rem_idx * row_bytes..(rem_idx + 1) * row_bytes];
                                filler(row_slice, &[width_u32], width_u32);
                            }
                            break;
                        }
                        let row_slice = &mut output[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                        build_ref_changes(prev_runs.buf, width_u32, &mut ref_changes)?;
                        let outcome = decode_2d_line(
                            &mut reader,
                            width_u32,
                            allow_uncomp,
                            ref_changes.buf,
                            &mut runs,
                        )?;
                        if outcome != LineOutcome::Ok {
                            if self.options.tolerant_recovery
                                && (row_idx > 0
                                    || matches!(
                                        outcome,
                                        LineOutcome::Eof1d | LineOutcome::BadLineHoriz
                                    ))
                            {
                                filler(row_slice, runs.buf, width_u32);
                                for rem_idx in (row_idx + 1)..rows_usize {
                                    let rem_slice =
                                        &mut output[rem_idx * row_bytes..(rem_idx + 1) * row_bytes];
                                    filler(rem_slice, &[width_u32], width_u32);
                                }
                                if matches!(
                                    outcome,
                                    LineOutcome::BadLine | LineOutcome::BadLineHoriz
                                ) {
                                    report.bad_fax_lines += 1;
                                    cur_consecutive += 1;
                                    report.consecutive_bad_fax_lines =
                                        report.consecutive_bad_fax_lines.max(cur_consecutive);
                                    report.clean_fax_data = CleanFaxData::Unclean;
                                }
                                break;
                            }
                            return Err(TiffError::CodecError(format!(
                                "CCITT Fax4 decode failed at line {row_idx}"
                            )));
                        }
                        filler(row_slice, runs.buf, width_u32);
                        core::mem::swap(&mut prev_runs, &mut runs);
                        row_idx += 1;
                    }
                }
            }
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::ccitt::CcittEncoder;

    #[test]
    fn ccitt_rtc_prefix_retention_recovery_and_wide_budget() {
        // Fax3 RTC (6*EOL) terminates cleanly after row 0 without erroring or flagging BadFaxLines.
        let mut enc_opts = CcittOptions::new(CcittScheme::Fax3, 16, 1);
        enc_opts.fax_mode = FaxMode(0); // emit RTC on 1-row strip
        let row0_with_rtc = CcittEncoder::new(enc_opts).encode(&[0xFF, 0x00]).unwrap();
        let mut out = [0xAAu8; 8]; // 16x4
        let rep = CcittDecoder::new(CcittOptions::new(CcittScheme::Fax3, 16, 4))
            .decode(&row0_with_rtc, &mut out)
            .unwrap();
        assert_eq!(rep.bad_fax_lines, 0);
        assert_eq!(out, [0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

        // Tolerant recovery: Fax4 V0 + Extension + EOFB returns white-filled rows.
        let mut tol_f4 = CcittOptions::new(CcittScheme::Fax4, 16, 3);
        tol_f4.tolerant_recovery = true;
        // 1 (V0 row 0), 0000001 (Extension on row 1), EOFB
        let f4_ext = [0b1000_0001_u8, 0b0000_0000, 0b0001_0000, 0b0000_0001, 0x00];
        let mut f4_out = [0x55u8; 6];
        let rep_ext = CcittDecoder::new(tol_f4)
            .decode(&f4_ext, &mut f4_out)
            .unwrap();
        assert_eq!(rep_ext.bad_fax_lines, 1);
        assert_eq!(f4_out, [0u8; 6]);

        // Wide Fax3 1D sparse strip does not over-allocate scratch under tight budget.
        let mut sparse_opts = CcittOptions::new(CcittScheme::Fax3, 4096, 1);
        sparse_opts.max_single_mem_alloc = Some(1024);
        sparse_opts.max_cumulated_mem_alloc = Some(2048);
        let white_4096 = CcittEncoder::new(sparse_opts).encode(&[0u8; 512]).unwrap();
        let mut sparse_out = vec![0xFFu8; 512];
        assert!(
            CcittDecoder::new(sparse_opts)
                .decode(&white_4096, &mut sparse_out)
                .is_ok()
        );
        assert_eq!(sparse_out, vec![0u8; 512]);
    }

    #[test]
    fn ccitt_decode_with_filler_recovery_and_edge_branches() {
        // Helper encoding 3 rows Fax4 + explicit double EOL without trailing ones.
        fn f4_enc_prefix_with_eofb() -> Vec<u8> {
            let mut opts = CcittOptions::new(CcittScheme::Fax4, 16, 3);
            opts.fax_mode = FaxMode(0);
            CcittEncoder::new(opts)
                .encode(&[0xAAu8, 0x55, 0x0F, 0xF0, 0x00, 0xFF])
                .unwrap()
        }

        // 1. Fax4 via decode_with_filler (multi-row valid, early EOFB, tolerant recovery & strict err)
        //    using default_fill_runs directly (avoids duplicate closure monomorphization of decode_inner).
        let mut f4_opts = CcittOptions::new(CcittScheme::Fax4, 16, 3);
        let f4_pixels = [0xAAu8, 0x55, 0x0F, 0xF0, 0x00, 0xFF];
        let f4_enc = CcittEncoder::new(f4_opts).encode(&f4_pixels).unwrap();
        let mut f4_out = [0u8; 6];
        let rep = CcittDecoder::new(f4_opts)
            .decode_with_filler(&f4_enc, &mut f4_out, default_fill_runs)
            .unwrap();
        assert_eq!(rep.bad_fax_lines, 0);
        assert_eq!(f4_out, f4_pixels);

        // Fax4 early EOFB + decode_with_filler.
        let mut f4_early = f4_enc.clone();
        f4_early.extend_from_slice(&[0x00, 0x10, 0x01, 0x00, 0x10, 0x01]);
        let f4_4rows = CcittOptions::new(CcittScheme::Fax4, 16, 5);
        let mut f4_eof_out = [0xFFu8; 10];
        let rep_eof = CcittDecoder::new(f4_4rows)
            .decode_with_filler(
                &f4_enc_prefix_with_eofb(),
                &mut f4_eof_out,
                default_fill_runs,
            )
            .unwrap();
        assert_eq!(rep_eof.bad_fax_lines, 0);
        assert_eq!(&f4_eof_out[6..], &[0u8; 4]);

        f4_opts.tolerant_recovery = true;
        let mut f4_bad_out = [0xFFu8; 6];
        let f4_ext = [0b1000_0001_u8, 0b0000_0000, 0b0001_0000, 0x00];
        let bad_rep = CcittDecoder::new(f4_opts)
            .decode_with_filler(&f4_ext, &mut f4_bad_out, default_fill_runs)
            .unwrap();
        assert_eq!(bad_rep.bad_fax_lines, 1);
        assert_eq!(bad_rep.clean_fax_data, CleanFaxData::Unclean);

        f4_opts.tolerant_recovery = false;
        assert!(
            CcittDecoder::new(f4_opts)
                .decode_with_filler(&f4_ext, &mut f4_bad_out, default_fill_runs)
                .is_err()
        );

        // 2. Rle / Rlew with tolerant recovery, custom filler, and odd consumed bytes align_word.
        let mut rle_opts = CcittOptions::new(CcittScheme::Rlew, 8, 2);
        let rle_good = CcittEncoder::new(rle_opts).encode(&[0x00, 0xFF]).unwrap();
        let mut rle_out = [0u8; 2];
        CcittDecoder::new(rle_opts)
            .decode_with_filler(&rle_good, &mut rle_out, default_fill_runs)
            .unwrap();
        assert_eq!(rle_out, [0x00, 0xFF]);

        rle_opts.tolerant_recovery = true;
        // Row 0 = valid white run 8 (0x35), followed by invalid all-zero words triggering BadLine + align_word L212.
        let bad_rle = [0b0011_0101_u8, 0x00, 0x00, 0x00];
        let mut rle_bad_out = [0xFFu8; 2];
        let rle_bad_rep = CcittDecoder::new(rle_opts)
            .decode_with_filler(&bad_rle, &mut rle_bad_out, default_fill_runs)
            .unwrap();
        assert!(rle_bad_rep.bad_fax_lines >= 1);

        // 3. Fax3 1D/2D premature EOL, missing 2D tag bit, 2D RTC, and premature EOF tolerant recovery.
        let mut f3_2d = CcittOptions::new(CcittScheme::Fax3, 16, 4);
        f3_2d.group3_options = Group3Options::ENCODING_2D;
        f3_2d.tolerant_recovery = true;
        // Row 0 EOL + 1D tag bit '1' + 16 white bits followed by row 1 EOL with missing 2D tag bit -> Err matching C.
        let f3_partial = [0x00u8, 0x1B, 0x40, 0x00, 0x10];
        let mut f3_out = [0xAAu8; 8];
        assert!(
            CcittDecoder::new(f3_2d)
                .decode_with_filler(&f3_partial, &mut f3_out, default_fill_runs)
                .is_err()
        );

        // 1-row encoded with CLASSIC RTC (decoded as 3 rows), then truncated right after row 0 (`sync_to_eol` EOF).
        let mut f3_2d_raw = CcittEncoder::new(CcittOptions {
            scheme: CcittScheme::Fax3,
            width: 16,
            rows: 1,
            group3_options: Group3Options::ENCODING_2D,
            fax_mode: FaxMode::CLASSIC,
            ..CcittOptions::new(CcittScheme::Fax3, 16, 1)
        })
        .encode(&[0u8; 2])
        .unwrap();
        let mut f3_rtc_out = [0xAAu8; 6];
        let rep_rtc = CcittDecoder::new(CcittOptions { rows: 3, ..f3_2d })
            .decode_with_filler(&f3_2d_raw, &mut f3_rtc_out, default_fill_runs)
            .unwrap();
        assert_eq!(rep_rtc.bad_fax_lines, 0);
        assert_eq!(f3_rtc_out, [0u8; 6]);
        f3_2d_raw.truncate(3);
        let rep_r0_only = CcittDecoder::new(f3_2d)
            .decode_with_filler(&f3_2d_raw, &mut f3_out, default_fill_runs)
            .unwrap();
        assert_eq!(rep_r0_only.bad_fax_lines, 0);

        // Fax3 1D row0 good + row1 truncated LineOutcome::Eof + tolerant_recovery.
        let f3_1d_enc = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax3, 16, 1))
            .encode(&[0xFF, 0x00])
            .unwrap();
        // Append only EOL (000000000001) after row 0 bytes without RTC to trigger Eof at row 1.
        let mut f3_1d_trunc = f3_1d_enc[..3].to_vec();
        f3_1d_trunc.extend_from_slice(&[0x00, 0x10]);
        let rep_1d_tr = CcittDecoder::new(CcittOptions {
            rows: 3,
            tolerant_recovery: true,
            ..CcittOptions::new(CcittScheme::Fax3, 16, 3)
        })
        .decode_with_filler(&f3_1d_trunc, &mut f3_rtc_out, default_fill_runs)
        .unwrap();
        assert_eq!(rep_1d_tr.bad_fax_lines, 1);
        assert_eq!(&f3_rtc_out[2..], &[0x00, 0x00, 0x00, 0x00]);

        // 4. BitReader::leading_ones empty, TrackedU32Vec cap_limit, and align_word.
        let mut empty_br = BitReader::new(&[], FillOrder::Msb2Lsb);
        assert_eq!(empty_br.leading_ones(4), 0);
        let mut aw_br = BitReader::new(&[0xFF, 0x00], FillOrder::Msb2Lsb);
        assert_eq!(aw_br.read_bit(), Some(true));
        aw_br.align_word();

        // Advance past 9 bytes (odd) leaving bits_in_buf < 8 so align_word exercises odd byte alignment.
        let mut aw_odd = BitReader::new(&[0u8; 10], FillOrder::Msb2Lsb);
        for _ in 0..56 {
            assert_eq!(aw_odd.read_bit(), Some(false));
        }
        assert_eq!(aw_odd.peek_up_to(12), (0, 12));
        for _ in 0..9 {
            assert_eq!(aw_odd.read_bit(), Some(false));
        }
        aw_odd.align_word();
        assert_eq!(aw_odd.byte_pos, 10);

        let tr = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut bv_buf = Vec::new();
        let mut bv_slot = TrackedSlot::new();
        let mut bv = TrackedU32Vec::init(&mut bv_buf, &mut bv_slot, 0, 2, &tr).unwrap();
        assert!(bv.ensure_additional(4).is_err());

        // Tight max_single_mem_alloc OOM paths in TrackedU32Vec & CcittDecoder::decode.
        let oom_tr = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1),
            ..OpenOptions::default()
        }));
        let mut oom_buf = Vec::new();
        let mut oom_slot = TrackedSlot::new();
        assert!(TrackedU32Vec::init(&mut oom_buf, &mut oom_slot, 8, 8, &oom_tr).is_err());
        let tr4 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            ..OpenOptions::default()
        }));
        let mut grow_buf = Vec::new();
        let mut grow_slot = TrackedSlot::new();
        let mut bv_grow = TrackedU32Vec::init(&mut grow_buf, &mut grow_slot, 1, 8, &tr4).unwrap();
        bv_grow.push(1).unwrap();
        assert!(bv_grow.push(2).is_err());
        let mut f4_oom = f4_opts;
        f4_oom.max_single_mem_alloc = Some(1);
        assert!(
            CcittDecoder::new(f4_oom)
                .decode(&f4_enc, &mut [0u8; 6])
                .is_err()
        );

        // 2D/Fax4 uncompressed mode extension disabled (BadLine on row 0 -> Err), invalid 2D code, and Pass/VL out-of-bounds.
        let mut f4_ext_tol = CcittOptions::new(CcittScheme::Fax4, 16, 2);
        f4_ext_tol.tolerant_recovery = true;
        // 00000011 11_000000 10_000000 -> 0x03, 0xC0, 0x80 (`UncompressedExt` at row 0 without UNCOMPRESSED flag -> Err)
        assert!(
            CcittDecoder::new(f4_ext_tol)
                .decode(&[0x03, 0xC0, 0x80], &mut [0u8; 4])
                .is_err()
        );
        // Pass codes (`0001`) cleanly completing both rows on white reference (`bad_fax_lines == 0`).
        let rep_pass = CcittDecoder::new(f4_ext_tol)
            .decode(&[0x11, 0x11, 0x03, 0x03, 0x00], &mut [0u8; 4])
            .unwrap();
        assert_eq!(rep_pass.bad_fax_lines, 0);
        // Direct decode() paths: multi-row Fax4 row-0 EOFB (Err), Fax3 2D RTC (Ok), Rlew odd word align (Ok).
        let mut out_eof = [0u8; 10];
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 5))
                .decode(&[0x00, 0x10, 0x01, 0x00, 0x10, 0x01], &mut out_eof)
                .is_err()
        );
        let mut f3_2d_rtc_opts = CcittOptions::new(CcittScheme::Fax3, 16, 1);
        f3_2d_rtc_opts.group3_options = Group3Options::ENCODING_2D;
        f3_2d_rtc_opts.fax_mode = FaxMode::CLASSIC;
        let f3_2d_rtc = CcittEncoder::new(f3_2d_rtc_opts).encode(&[0u8; 2]).unwrap();
        let mut f3_dec_out = [0u8; 6];
        let rep_rtc2 = CcittDecoder::new(CcittOptions {
            rows: 3,
            ..f3_2d_rtc_opts
        })
        .decode(&f3_2d_rtc, &mut f3_dec_out)
        .unwrap();
        assert_eq!(rep_rtc2.bad_fax_lines, 0);
        assert_eq!(f3_dec_out, [0u8; 6]);
        let mut rle_tol = CcittOptions::new(CcittScheme::Rlew, 8, 2);
        rle_tol.tolerant_recovery = true;
        let rep_rlew_ok = CcittDecoder::new(rle_tol)
            .decode(&[0b0011_0101, 0x00, 0x00, 0x00], &mut [0u8; 2])
            .unwrap();
        assert_eq!(rep_rlew_ok.bad_fax_lines, 1);
        // Tolerant=false vs true on short/corrupt 1D bitstreams.
        for (idx, bad) in [
            &[][..],
            &[0x00][..],
            &[0xFF][..],
            &[0x80][..],
            &[0x00, 0x00][..],
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                CcittDecoder::new(CcittOptions::new(CcittScheme::Rle, 8, 1))
                    .decode(bad, &mut [0u8; 1])
                    .is_err()
            );
            assert!(
                CcittDecoder::new(CcittOptions::new(CcittScheme::Fax3, 16, 1))
                    .decode(bad, &mut [0u8; 2])
                    .is_err()
            );
            let res_tol = CcittDecoder::new(CcittOptions {
                tolerant_recovery: true,
                ..CcittOptions::new(CcittScheme::Rle, 8, 1)
            })
            .decode(bad, &mut [0u8; 1]);
            if idx == 0 {
                assert!(res_tol.is_err());
            } else {
                let expected_bad = u32::from(idx == 2 || idx == 4);
                assert_eq!(res_tol.unwrap().bad_fax_lines, expected_bad);
            }
        }
    }

    #[test]
    fn cov_s1t17_remediation_and_remaining_decode_branches() {
        use super::super::CcittEncoder;

        fn push_bits(buf: &mut Vec<u8>, acc: &mut u8, n: &mut u8, val: u16, len: u8) {
            for i in (0..len).rev() {
                *acc = (*acc << 1) | (((val >> i) & 1) as u8);
                *n += 1;
                if *n == 8 {
                    buf.push(*acc);
                    *acc = 0;
                    *n = 0;
                }
            }
        }
        fn finish_bits(mut buf: Vec<u8>, acc: u8, n: u8) -> Vec<u8> {
            if n > 0 {
                buf.push(acc << (8 - n));
            }
            buf
        }

        // 1. leading_ones when reader is exhausted mid-stream (bits_in_buf == 0, refill yields 0).
        let mut br_exhausted = BitReader::new(&[0xFF], FillOrder::Msb2Lsb);
        assert_eq!(br_exhausted.leading_ones(8), 8);
        assert_eq!(br_exhausted.leading_ones(4), 0);
        br_exhausted.advance_past_byte_if_aligned();
        let mut br_aligned = BitReader::new(&[0xFF, 0x00], FillOrder::Msb2Lsb);
        br_aligned.advance_past_byte_if_aligned();
        assert_eq!(br_aligned.remaining(), 8);

        // 2. S1-T17-CONF-W3A-001: Fax3 2..5 empty EOLs must NOT trigger RTC; subsequent rows still decode.
        // Row 0 = 8B, then 3 empty EOLs, then Row 4 = 8B (8x5).
        let mut f3_3eol = Vec::new();
        let (mut a, mut nb) = (0u8, 0u8);
        // Row 0: EOL + 0W + 8B
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0b0011_0101, 8);
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0b00_0101, 6);
        // 3 empty EOLs (only rows 1..3), NOT 6!
        for _ in 0..3 {
            push_bits(&mut f3_3eol, &mut a, &mut nb, 0x001, 12);
        }
        // Row 4: 0W + 8B (note: the 3rd empty EOL consumed above starts row 3 as bad line, row 4 follows 4th EOL!)
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0b0011_0101, 8);
        push_bits(&mut f3_3eol, &mut a, &mut nb, 0b00_0101, 6);
        let f3_3eol_bytes = finish_bits(f3_3eol, a, nb);
        let mut f3_opts_5 = CcittOptions::new(CcittScheme::Fax3, 8, 5);
        f3_opts_5.tolerant_recovery = true;
        let mut out_5 = [0u8; 5];
        let rep_5 = CcittDecoder::new(f3_opts_5)
            .decode(&f3_3eol_bytes, &mut out_5)
            .unwrap();
        assert_eq!(out_5[0], 0xFF);
        assert_eq!(out_5[4], 0xFF);
        assert!(rep_5.bad_fax_lines >= 2);

        // Also 2D Fax3 with 2 empty EOL+1 tag bits then a valid 1D row.
        let mut f3_2d_not_rtc = Vec::new();
        (a, nb) = (0, 0);
        // Row 0: EOL + 1 (1D) + 8W (`10011`)
        push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 1, 1);
        push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 0b10011, 5);
        // 2 empty EOL+1 (row 1 bad), then EOL + 1 + 0W + 8B (row 2!)
        for _ in 0..2 {
            push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 0x001, 12);
            push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 1, 1);
        }
        push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 0b0011_0101, 8);
        push_bits(&mut f3_2d_not_rtc, &mut a, &mut nb, 0b00_0101, 6);
        let f3_2d_not_rtc_bytes = finish_bits(f3_2d_not_rtc, a, nb);
        let mut f3_2d_opts = CcittOptions::new(CcittScheme::Fax3, 8, 3);
        f3_2d_opts.group3_options = Group3Options::ENCODING_2D;
        let mut out_2d_not_rtc = [0u8; 3];
        let rep_2d_nr = CcittDecoder::new(f3_2d_opts)
            .decode(&f3_2d_not_rtc_bytes, &mut out_2d_not_rtc)
            .unwrap();
        assert_eq!(out_2d_not_rtc[2], 0xFF);
        assert_eq!(rep_2d_nr.bad_fax_lines, 1);

        // 3. S1-T17-CONF-W3A-002: build_ref_changes when prev_runs ends in black with pos < width.
        let tr = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let mut changes_buf = Vec::new();
        let mut changes_slot = TrackedSlot::new();
        let mut changes_bv =
            TrackedU32Vec::init(&mut changes_buf, &mut changes_slot, 8, 16, &tr).unwrap();
        // 4 white + 4 black (pos=8 < width=16) -> must emit [4, 8, 16, 16, 16]
        build_ref_changes(&[4, 4], 16, &mut changes_bv).unwrap();
        assert_eq!(changes_buf, &[4, 8, 16, 16, 16]);

        // 4. S1-T17-CONF-W3A2-003: RLE/RLEW bit-0 BadLine advance + earlier-row Eof Err vs final-row Eof Ok.
        let mut rle_tol = CcittOptions::new(CcittScheme::Rle, 8, 2);
        rle_tol.tolerant_recovery = true;
        // Row 0 = 0xFF (bit-0 BadLine), Row 1 = 0W+8B (0x35, 0x14)
        let mut rle_out = [0u8; 2];
        let rle_rep = CcittDecoder::new(rle_tol)
            .decode(&[0xFF, 0x35, 0x14], &mut rle_out)
            .unwrap();
        assert_eq!(rle_out[1], 0xFF);
        assert_eq!(rle_rep.bad_fax_lines, 1);

        // RLEW partial run Eof on row 0 (16x2 -> Err matching C), whereas final-row Eof (16x1 -> Ok [0xFF, 0x00]).
        let mut rlew_tol = CcittOptions::new(CcittScheme::Rlew, 16, 2);
        rlew_tol.tolerant_recovery = true;
        let mut rlew_out = [0xAAu8; 4];
        assert!(
            CcittDecoder::new(rlew_tol)
                .decode(&[0x35, 0x14], &mut rlew_out)
                .is_err()
        );
        let mut rlew_1row = rlew_tol;
        rlew_1row.rows = 1;
        let mut rlew_out2 = [0xAAu8; 2];
        CcittDecoder::new(rlew_1row)
            .decode(&[0x35, 0x14], &mut rlew_out2)
            .unwrap();
        assert_eq!(rlew_out2, [0xFF, 0x00]);
        // Empty input (&[]) with 0 bits right at row 0 -> Err even under tolerant_recovery.
        assert!(
            CcittDecoder::new(rlew_tol)
                .decode(&[], &mut rlew_out)
                .is_err()
        );

        // 5. SPEC-S1T17-W3-001: 1D Fax3 strip without leading EOL + NOEOL bad lines under tolerant_recovery.
        let mut f3_no_lead = CcittOptions::new(CcittScheme::Fax3, 16, 1);
        f3_no_lead.tolerant_recovery = true;
        let mut out_16b = [0u8; 2];
        CcittDecoder::new(f3_no_lead)
            .decode(&[0x35, 0x05, 0xC0], &mut out_16b)
            .unwrap();
        assert_eq!(out_16b, [0xFF, 0xFF]);

        for fm in [
            FaxMode::NOEOL,
            FaxMode::NOEOL.union(FaxMode::BYTEALIGN),
            FaxMode::NOEOL.union(FaxMode::WORDALIGN),
        ] {
            let mut no_eol_tol = CcittOptions::new(CcittScheme::Fax3, 16, 2);
            no_eol_tol.fax_mode = fm;
            no_eol_tol.tolerant_recovery = true;
            let mut out_ne = [0u8; 4];
            let rep_ne = CcittDecoder::new(no_eol_tol)
                .decode(&[0x00, 0x00, 0x35, 0x05, 0xC0], &mut out_ne)
                .unwrap();
            assert!(rep_ne.bad_fax_lines >= 1);
        }

        // 6. S1-T17-CONF-W3A-006: Pass preceding Horizontal failure / Eof / Extension flushes accum_run.
        let mut f3_pass_flush = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut f3_pass_flush, &mut a, &mut nb, 0b0001, 4); // Pass
        push_bits(&mut f3_pass_flush, &mut a, &mut nb, 0b00_0000_1000, 10); // Extension BadLine
        let f3_pass_bytes = finish_bits(f3_pass_flush, a, nb);
        let ref_prev = [0u32, 8, 16, 16, 16];
        let mut runs_buf = Vec::new();
        let mut runs_slot = TrackedSlot::new();
        let mut runs_bv = TrackedU32Vec::init(&mut runs_buf, &mut runs_slot, 8, 20, &tr).unwrap();
        let mut br_pf = BitReader::new(&f3_pass_bytes, FillOrder::Msb2Lsb);
        let outcome_pf = decode_2d_line(&mut br_pf, 16, true, &ref_prev, &mut runs_bv).unwrap();
        assert_eq!(outcome_pf, LineOutcome::BadLine);
        assert_eq!(runs_bv.buf, &[8]);

        // Pass + Horizontal r1 valid then r2 Eof flushes accum_run + r1!
        let mut f_h_eof = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut f_h_eof, &mut a, &mut nb, 0b0001, 4); // Pass (accum=8W)
        push_bits(&mut f_h_eof, &mut a, &mut nb, 0b001, 3); // Horizontal
        push_bits(&mut f_h_eof, &mut a, &mut nb, 0b1011, 4); // r1=4W (total 12W)
        let h_eof_bytes = finish_bits(f_h_eof, a, nb);
        let mut br_he = BitReader::new(&h_eof_bytes, FillOrder::Msb2Lsb);
        let outcome_he = decode_2d_line(&mut br_he, 16, false, &ref_prev, &mut runs_bv).unwrap();
        assert_eq!(outcome_he, LineOutcome::Eof1d);
        assert_eq!(runs_bv.buf, &[12]);

        // Pass + UncompressedExt (avail == 0 and bits > avail) via Fax4 decode_with_filler & decode.
        let mut f4_unc_opts = CcittOptions::new(CcittScheme::Fax4, 16, 2);
        f4_unc_opts.group4_options = Group4Options::UNCOMPRESSED;
        f4_unc_opts.tolerant_recovery = true;
        // Row 0 = `1` (V0), Row 1 = `0000001111` + `00000` (5 trailing zeros -> Eof at row_idx == 1 -> Ok under tol!)
        let mut out_unc = [0xAAu8; 4];
        let rep_unc_tol = CcittDecoder::new(f4_unc_opts)
            .decode_with_filler(&[0x81, 0xE0], &mut out_unc, default_fill_runs)
            .unwrap();
        assert_eq!(rep_unc_tol.bad_fax_lines, 0);
        assert_eq!(out_unc, [0u8; 4]);
        // Row 6 hits avail == 0 after UncompressedExt under tolerant_recovery=false -> Err.
        let mut f4_u7 = CcittOptions::new(CcittScheme::Fax4, 16, 7);
        f4_u7.group4_options = Group4Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(f4_u7)
                .decode_with_filler(&[0xFC, 0x0F], &mut [0u8; 14], default_fill_runs)
                .is_err()
        );
        assert!(
            CcittDecoder::new(f4_u7)
                .decode(&[0xFC, 0x0F], &mut [0u8; 14])
                .is_err()
        );

        // 7. S1-T17-CONF-W3A-007 & W3A2-005: Fax4 returns Err on row-0 failure/EOFB/zeros,
        // and recovers partial+white-fill on row_idx > 0 Eof under tolerant_recovery=true.
        let mut f4_strict_tol = CcittOptions::new(CcittScheme::Fax4, 16, 4);
        f4_strict_tol.tolerant_recovery = true;
        let mut out_f4_err = [0u8; 8];
        // Immediate row-0 EOFB
        assert!(
            CcittDecoder::new(f4_strict_tol)
                .decode(&[0x00, 0x10, 0x01, 0x00, 0x10, 0x01], &mut out_f4_err)
                .is_err()
        );
        // All-zero garbage
        assert!(
            CcittDecoder::new(f4_strict_tol)
                .decode(&[0u8; 4], &mut out_f4_err)
                .is_err()
        );
        // Row-0 BadLine / incomplete row 0
        assert!(
            CcittDecoder::new(f4_strict_tol)
                .decode(&[0x00, 0x01], &mut out_f4_err)
                .is_err()
        );
        // `[0x93, 0x50]`: Row 0 V0 completes white, Row 1 hits H + Eof (`row_idx == 1 > 0`) -> Ok matching C!
        out_f4_err.fill(0xAA);
        let rep_9350 = CcittDecoder::new(f4_strict_tol)
            .decode(&[0x93, 0x50], &mut out_f4_err)
            .unwrap();
        assert_eq!(rep_9350.bad_fax_lines, 0);
        assert_eq!(out_f4_err, [0u8; 8]);
        out_f4_err.fill(0xAA);
        let rep_9350_fill = CcittDecoder::new(f4_strict_tol)
            .decode_with_filler(&[0x93, 0x50], &mut out_f4_err, default_fill_runs)
            .unwrap();
        assert_eq!(rep_9350_fill.bad_fax_lines, 0);
        assert_eq!(out_f4_err, [0u8; 8]);

        // 8. PERF-S1T17-W3-001: wide (>128px) black/white spans + partial recovery in WordBitmapPainter.
        let f4_wide = CcittOptions::new(CcittScheme::Fax4, 200, 3);
        let mut wide_img = vec![0u8; 25 * 3];
        for x in 67..197 {
            wide_img[x >> 3] |= 0x80 >> (x & 7);
        }
        wide_img[25 + 7] = 0x55;
        wide_img[25 + 8] = 0xAA;
        wide_img[25 + 16] = 0xFF;
        let wide_enc = CcittEncoder::new(f4_wide).encode(&wide_img).unwrap();
        let mut wide_dec = vec![0xAAu8; wide_img.len()];
        CcittDecoder::new(f4_wide)
            .decode(&wide_enc, &mut wide_dec)
            .unwrap();
        assert_eq!(wide_dec, wide_img);

        // 9. decode_tracked: tight budget error inside multi-row 2D Fax3 & external tracker.
        let mut f3_2d_dense = CcittOptions::new(CcittScheme::Fax3, 1200, 2);
        f3_2d_dense.group3_options = Group3Options::ENCODING_2D;
        let mut dense_px = vec![0u8; 150 * 2];
        for i in 0..150 {
            dense_px[i] = 0xAA;
            dense_px[150 + i] = 0x55;
        }
        let enc_dense = CcittEncoder::new(f3_2d_dense).encode(&dense_px).unwrap();
        f3_2d_dense.max_cumulated_mem_alloc = Some(4000);
        let mut out_dense = vec![0u8; 300];
        assert!(
            CcittDecoder::new(f3_2d_dense)
                .decode(&enc_dense, &mut out_dense)
                .is_err()
        );

        // 10. COV-S1T17-W3-001: Remaining non-OOM branch coverage across WordBitmapPainter,
        // BitReader, Uncompressed 1D/2D, max_runs/OOB 2D, and Fax3 2D/NOEOL edge paths.
        let f4_200_2 = CcittOptions {
            tolerant_recovery: true,
            ..CcittOptions::new(CcittScheme::Fax4, 200, 2)
        };
        let mut w_img = [0u8; 50];
        w_img[0] = 0x80; // pixel 0 black, pixels 1..199 white (> 128px white span)
        let mut w_enc = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 200, 1))
            .encode(&w_img[..25])
            .unwrap();
        w_enc.truncate(w_enc.len().saturating_sub(3)); // drop EOFB
        assert!(!w_enc.is_empty());
        // Append Extension `0000001000` on row 1 for row-1 BadLine tail zero.
        w_enc.extend_from_slice(&[0x02, 0x00]);
        let mut w_dec = vec![0xFFu8; 50];
        let rep_w200 = CcittDecoder::new(f4_200_2)
            .decode(&w_enc, &mut w_dec)
            .unwrap();
        assert_eq!(rep_w200.bad_fax_lines, 1);
        assert_eq!(w_dec[0], 0x80);
        assert_eq!(&w_dec[25..], &[0u8; 25]);

        // BitReader Lsb2Msb tail refill (< 4 bytes remaining) + decode_2d_changes avail==0 / bits>avail.
        let mut lsb_br = BitReader::new(&[0x55, 0xAA, 0xFF], FillOrder::Lsb2Msb);
        while lsb_br.read_bit().is_some() {}
        // `0xFF` completes 8 rows of V0 then Eof at row_idx=8>0; `0x81` completes 1 row V0 then Eof at row_idx=1>0.
        let mut f4_avail0 = CcittOptions::new(CcittScheme::Fax4, 16, 10);
        f4_avail0.tolerant_recovery = true;
        let rep_ff = CcittDecoder::new(f4_avail0)
            .decode(&[0xFF], &mut [0u8; 20])
            .unwrap();
        assert_eq!(rep_ff.bad_fax_lines, 0);
        let rep_81 = CcittDecoder::new(f4_avail0)
            .decode(&[0x81], &mut [0u8; 20])
            .unwrap();
        assert_eq!(rep_81.bad_fax_lines, 0);
        // With tolerant_recovery = false, row-1 Eof still fails strictly.
        f4_avail0.tolerant_recovery = false;
        assert!(
            CcittDecoder::new(f4_avail0)
                .decode(&[0xFF], &mut [0u8; 20])
                .is_err()
        );

        // 10b. decode_uncompressed_segment (1D Fax3 UNCOMPRESSED + Fax4 decode_with_filler UNCOMPRESSED):
        let mut bb_u1d = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0x00F, 12); // UNCOMP_ESCAPE_1D_12
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0b01, 2); // 1W + 1B (x=2)
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0b00_0001, 6); // 5W (x=7)
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0b0000_0011, 8); // exit next_black=true (x=7)
        push_bits(&mut bb_u1d, &mut a, &mut nb, 0b010, 3); // 1B (x=8)
        let u1d_bytes = finish_bits(bb_u1d, a, nb);
        let mut f3_u_opts = CcittOptions::new(CcittScheme::Fax3, 8, 1);
        f3_u_opts.group3_options = Group3Options::UNCOMPRESSED;
        let mut out_u1d = [0u8; 1];
        CcittDecoder::new(f3_u_opts)
            .decode(&u1d_bytes, &mut out_u1d)
            .unwrap();
        assert_eq!(out_u1d, [0b0100_0001]);

        // 1D Uncompressed invalid code (`12 zeros`), OOB (`wht+blk > width`), exit `avail==0` / `bits>avail`.
        for (idx, bad_u1d) in [
            &[0x00u8, 0x10, 0x0F, 0x00, 0x00][..],
            &[0x00, 0x10, 0x0F, 0b0101_0000][..],
            &[0x00, 0x10, 0x0F, 0x00][..],
            &[0x00, 0x10, 0x00][..],
        ]
        .into_iter()
        .enumerate()
        {
            let mut o = CcittOptions::new(CcittScheme::Fax3, 2, 1);
            o.group3_options = Group3Options::UNCOMPRESSED;
            o.tolerant_recovery = true;
            let rep_u = CcittDecoder::new(o).decode(bad_u1d, &mut [0u8; 1]).unwrap();
            assert_eq!(rep_u.bad_fax_lines, u32::from(idx != 2));
        }

        // Exact UNCOMP_ESCAPE byte-aligned (`avail == 0` in decode_uncompressed_regs -> Eof on !is_2d && tol -> Ok).
        f3_u_opts.tolerant_recovery = true;
        let rep_u_eof = CcittDecoder::new(f3_u_opts)
            .decode(&[0x00, 0x10, 0x0F], &mut [0u8; 1])
            .unwrap();
        assert_eq!(rep_u_eof.bad_fax_lines, 0);

        // 10c. H(0,0) toggles + max_runs overflow in `decode_2d_line` & `decode_uncompressed_segment`
        let mut h00_max = Vec::new();
        (a, nb) = (0, 0);
        for _ in 0..3 {
            push_bits(&mut h00_max, &mut a, &mut nb, 0b001, 3);
            push_bits(&mut h00_max, &mut a, &mut nb, 0b0011_0101, 8);
            push_bits(&mut h00_max, &mut a, &mut nb, 0b00_0011_0111, 10);
        }
        let h00_bytes = finish_bits(h00_max, a, nb);
        let mut f4_w2 = CcittOptions::new(CcittScheme::Fax4, 2, 1);
        f4_w2.group4_options = Group4Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(f4_w2)
                .decode(&h00_bytes, &mut [0u8; 1])
                .is_err()
        );
        assert!(
            CcittDecoder::new(f4_w2)
                .decode_with_filler(&h00_bytes, &mut [0u8; 1], default_fill_runs)
                .is_err()
        );

        for (t_idx, tail_bits) in [
            vec![(0b1u16, 1u8)],
            vec![(0b0001u16, 4u8)],
            vec![(0b00_0000_1111u16, 10u8), (0b01u16, 2u8)],
            vec![(0b00_0000_1111u16, 10u8), (0b0000_0011u16, 8u8)],
        ]
        .into_iter()
        .enumerate()
        {
            let mut b = Vec::new();
            (a, nb) = (0, 0);
            for _ in 0..2 {
                push_bits(&mut b, &mut a, &mut nb, 0b001, 3);
                push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8);
                push_bits(&mut b, &mut a, &mut nb, 0b00_0011_0111, 10);
            }
            for (v, l) in tail_bits {
                push_bits(&mut b, &mut a, &mut nb, v, l);
            }
            let bytes = finish_bits(b, a, nb);
            let res_fast = CcittDecoder::new(f4_w2).decode(&bytes, &mut [0u8; 1]);
            if t_idx < 2 {
                assert_eq!(res_fast.unwrap().bad_fax_lines, 0);
            } else {
                assert!(res_fast.is_err());
            }
            assert!(
                CcittDecoder::new(f4_w2)
                    .decode_with_filler(&bytes, &mut [0u8; 1], default_fill_runs)
                    .is_err()
            );
        }

        // Width=3 H(0,0)x2 + Uncomp `01` (`blk` exceeds max_runs or Eof before x=3 -> Err)
        let mut b3 = Vec::new();
        (a, nb) = (0, 0);
        for _ in 0..2 {
            push_bits(&mut b3, &mut a, &mut nb, 0b001, 3);
            push_bits(&mut b3, &mut a, &mut nb, 0b0011_0101, 8);
            push_bits(&mut b3, &mut a, &mut nb, 0b00_0011_0111, 10);
        }
        push_bits(&mut b3, &mut a, &mut nb, 0b00_0000_1111, 10);
        push_bits(&mut b3, &mut a, &mut nb, 0b01, 2);
        let b3_bytes = finish_bits(b3, a, nb);
        let f4_w3 = CcittOptions {
            width: 3,
            group4_options: Group4Options::UNCOMPRESSED,
            ..CcittOptions::new(CcittScheme::Fax4, 3, 1)
        };
        assert!(
            CcittDecoder::new(f4_w3)
                .decode_with_filler(&b3_bytes, &mut [0u8; 1], default_fill_runs)
                .is_err()
        );

        let mut runs_e_buf = Vec::new();
        let mut runs_e_slot = TrackedSlot::new();
        let mut runs_empty =
            TrackedU32Vec::init(&mut runs_e_buf, &mut runs_e_slot, 4, 8, &tr).unwrap();
        assert!(push_run_preserving_parity(&mut runs_empty, true, 3, 8).unwrap());
        assert_eq!(runs_e_buf, &[0, 3]);

        // Byte-exact Pass (`0001` x 2 = 8 bits) hitting avail == 0 in decode_2d_line.
        let mut runs_p_buf = Vec::new();
        let mut runs_p_slot = TrackedSlot::new();
        let mut runs_p =
            TrackedU32Vec::init(&mut runs_p_buf, &mut runs_p_slot, 4, 20, &tr).unwrap();
        let ref_multi = [2u32, 4, 6, 8, 16, 16, 16];
        let mut br_p = BitReader::new(&[0b0001_0001], FillOrder::Msb2Lsb);
        assert_eq!(
            decode_2d_line(&mut br_p, 16, false, &ref_multi, &mut runs_p).unwrap(),
            LineOutcome::Eof2d
        );
        assert_eq!(runs_p.buf, &[8]);

        // Pass (`0001`, cur_x=4) + Vl3 (`0000010`, b1=6 -> a1=3 < cur_x=4 -> BadLine)
        let mut br_oob = BitReader::new(&[0b0001_0000, 0b0100_0000], FillOrder::Msb2Lsb);
        assert_eq!(
            decode_2d_line(&mut br_oob, 16, false, &ref_multi, &mut runs_p).unwrap(),
            LineOutcome::BadLine
        );
        // Pass (`0001`) + Horizontal + invalid r1 (`000000000001` -> BadLineHoriz)
        let mut br_hr1 = BitReader::new(&[0b0001_0010, 0x00, 0x10], FillOrder::Msb2Lsb);
        assert_eq!(
            decode_2d_line(&mut br_hr1, 16, false, &ref_multi, &mut runs_p).unwrap(),
            LineOutcome::BadLineHoriz
        );

        // 10d. Fax3 2D missing initial EOL (always Err matching C), Fax3 missing row-1 EOL,
        // Fax3 2D missing row-1 tag bit (always Err matching C), NOEOL row-0 BadLine unaligned white-fill.
        let mut f3_2d_miss = CcittOptions::new(CcittScheme::Fax3, 16, 2);
        f3_2d_miss.group3_options = Group3Options::ENCODING_2D;
        assert!(
            CcittDecoder::new(f3_2d_miss)
                .decode(&[0xFF], &mut [0u8; 4])
                .is_err()
        );
        f3_2d_miss.tolerant_recovery = true;
        assert!(
            CcittDecoder::new(f3_2d_miss)
                .decode(&[0xFF], &mut [0u8; 4])
                .is_err()
        );

        // Fax3 1D row 0 good + row 1 missing EOL -> Ok under tolerant_recovery.
        let f3_row0 = [0x00u8, 0x19, 0x80];
        let mut f3_r1_miss = CcittOptions::new(CcittScheme::Fax3, 8, 3);
        f3_r1_miss.tolerant_recovery = true;
        let rep_r1_m = CcittDecoder::new(f3_r1_miss)
            .decode(&f3_row0, &mut [0u8; 3])
            .unwrap();
        assert_eq!(rep_r1_m.bad_fax_lines, 0);
        // Fax3 2D row 0 good + row 1 EOL ending at exact byte boundary (`None` on tag_1d -> Err matching C).
        let mut b_tag = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut b_tag, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut b_tag, &mut a, &mut nb, 1, 1); // 1D tag
        push_bits(&mut b_tag, &mut a, &mut nb, 0b10011, 5); // 8W
        push_bits(&mut b_tag, &mut a, &mut nb, 0, 2); // pad zeros
        push_bits(&mut b_tag, &mut a, &mut nb, 0x001, 12);
        let b_tag_bytes = finish_bits(b_tag, a, nb);
        let mut f3_2d_tag = CcittOptions::new(CcittScheme::Fax3, 8, 2);
        f3_2d_tag.group3_options = Group3Options::ENCODING_2D;
        f3_2d_tag.tolerant_recovery = true;
        assert!(
            CcittDecoder::new(f3_2d_tag)
                .decode(&b_tag_bytes, &mut [0u8; 2])
                .is_err()
        );

        // NOEOL unaligned row-0 BadLine with no EOL in strip (`[0x00, 0x00]`, 2 rows -> hits L1372-1377)
        let mut noeol_zero = CcittOptions::new(CcittScheme::Fax3, 16, 3);
        noeol_zero.fax_mode = FaxMode::NOEOL;
        noeol_zero.tolerant_recovery = true;
        let mut out_nz = [0xAAu8; 6];
        let rep_nz = CcittDecoder::new(noeol_zero)
            .decode(&[0x00, 0x00], &mut out_nz)
            .unwrap();
        assert_eq!(rep_nz.bad_fax_lines, 1);
        assert_eq!(&out_nz[2..], &[0u8; 4]);

        // BudgetVec grow limit failure inside `decode_2d_changes_and_paint` (`L1418`) & `build_ref_changes` (`L1445`) + `decode_tracked` (`L1075`).
        let tr_ext = Arc::new(AllocTracker::new(&OpenOptions::default()));
        let enc_16w = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
            .encode(&[0u8; 2])
            .unwrap();
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
            .decode_tracked(&enc_16w, &mut [0u8; 2], Some(&tr_ext))
            .unwrap();
        let mut f4_tight_2d = CcittOptions::new(CcittScheme::Fax4, 1200, 2);
        let enc_f4_dense = CcittEncoder::new(f4_tight_2d).encode(&dense_px).unwrap();
        f4_tight_2d.max_cumulated_mem_alloc = Some(4000);
        assert!(
            CcittDecoder::new(f4_tight_2d)
                .decode(&enc_f4_dense, &mut out_dense)
                .is_err()
        );
        let mut f4_tight_custom = CcittOptions::new(CcittScheme::Fax4, 1200, 2);
        f4_tight_custom.fill_func = Some(default_fill_runs);
        f4_tight_custom.max_cumulated_mem_alloc = Some(4000);
        assert!(
            CcittDecoder::new(f4_tight_custom)
                .decode(&enc_f4_dense, &mut out_dense)
                .is_err()
        );
        // Check decode_1d_line error propagation under tight cumulated mem.
        let mut f3_tight_1d = CcittOptions::new(CcittScheme::Fax3, 1200, 2);
        let enc_1d_dense = CcittEncoder::new(f3_tight_1d).encode(&dense_px).unwrap();
        f3_tight_1d.max_cumulated_mem_alloc = Some(1200);
        f3_tight_1d.fill_func = Some(default_fill_runs);
        assert!(
            CcittDecoder::new(f3_tight_1d)
                .decode(&enc_1d_dense, &mut out_dense)
                .is_err()
        );

        // 11. Close all remaining non-OOM uncovered lines in decode.rs:
        // - output too small (L1056-1059) & Fax3 2D/1D uncapped dense BudgetVec::grow (L457-465)
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
                .decode(&[0x80], &mut [0u8; 1])
                .is_err()
        );
        let mut dense_full = vec![0u8; 300];
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 1200, 2))
            .decode(&enc_f4_dense, &mut dense_full)
            .unwrap();
        assert_eq!(dense_full, dense_px);

        // - WordBitmapPainter exact 64px black boundary (`L114`) & fill_black_span >=24px (`L155`)
        let f4_128 = CcittOptions::new(CcittScheme::Fax4, 128, 1);
        let mut img_128 = [0u8; 16];
        img_128[..8].fill(0xFF);
        let enc_128 = CcittEncoder::new(f4_128).encode(&img_128).unwrap();
        let mut dec_128 = [0u8; 16];
        CcittDecoder::new(f4_128)
            .decode(&enc_128, &mut dec_128)
            .unwrap();
        assert_eq!(dec_128, img_128);
        default_fill_runs(&mut dec_128, &[0, 64, 64], 128);

        // - decode_1d_run `bit_len == 0 && avail < 12` (`L371`: `2*V0 + H + 0x008` in 11 bits -> `[0b1100_1000, 0b0000_1000]`?
        // Actually `0b11_001_000_00001_000`: avail after `V0,V0,H` = 11 bits (`000_0000_1000` -> `WHITE_LUT[0x08] = Invalid`!))
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 3))
                .decode(&[0b1100_1000, 0b0000_1000], &mut [0u8; 6])
                .is_err()
        );

        // - decode_uncompressed_segment `sym.bits > avail` (`L509`: 7*V0 + UncompExt + 7 bits `0000001`),
        // `sym.exit` parity push (`L530-531`), merge `push_run_preserving_parity` (`L615-616`),
        // `decode_2d_line` `UncompressedExt` Ok (`L844-848`) + Vr2/Vr3 (`L774-775`),
        // `decode_2d_changes_and_paint` `Vr1/Vr2/Vr3/Vl2/Vl3` + OOB `BadLine` + `H r1` fail (`L909-943`)!
        let mut f4_u_cov = CcittOptions::new(CcittScheme::Fax4, 16, 8);
        f4_u_cov.group4_options = Group4Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(f4_u_cov)
                .decode_with_filler(&[0xFE, 0x07, 0x81], &mut [0u8; 16], default_fill_runs)
                .is_err()
        );
        // Valid Fax4 Uncompressed via decode_with_filler (width=8: `UNCOMP` + `5W` (`000001`) + `1W+1B` (`01`, merges 5+1!) + `exit next_black=true` (`00000011`, pushes parity 0!) + `V0` (`1`)).
        let mut u_cov = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut u_cov, &mut a, &mut nb, 0b00_0000_1111, 10); // UncompExt
        push_bits(&mut u_cov, &mut a, &mut nb, 0b00_0001, 6); // 5W
        push_bits(&mut u_cov, &mut a, &mut nb, 0b01, 2); // 1W + 1B -> merges 5+1=6 (`L615`), runs=[6,1]
        push_bits(&mut u_cov, &mut a, &mut nb, 0b0000_0011, 8); // exit next_black=true (`cur_x=7`, `(2&1)=0 != 1`, pushes 0!)
        push_bits(&mut u_cov, &mut a, &mut nb, 0b1, 1); // V0 to 8 -> x=8!
        let u_cov_bytes = finish_bits(u_cov, a, nb);
        let mut f4_u8 = CcittOptions::new(CcittScheme::Fax4, 8, 1);
        f4_u8.group4_options = Group4Options::UNCOMPRESSED;
        let mut out_uc = [0u8; 1];
        CcittDecoder::new(f4_u8)
            .decode_with_filler(&u_cov_bytes, &mut out_uc, default_fill_runs)
            .unwrap();
        assert_eq!(out_uc, [0x03]);
        // Same uncompressed invalid/OOB/Eof inside Fax4 decode() (`L568-600`, `L972`):
        for (idx, bad_u2d) in [
            &[0x03u8, 0xC0, 0x00, 0x00][..],
            &[0x03, 0xC1, 0x00][..],
            &[0xFE, 0x07, 0x81][..],
            &[0x03, 0xD5, 0x40][..],
            &[0x03, 0xC0 | 0b01_01_00, 0x00][..],
        ]
        .into_iter()
        .enumerate()
        {
            let rows = if idx == 2 { 8 } else { 2 };
            let mut o = CcittOptions::new(CcittScheme::Fax4, 2, rows);
            o.group4_options = Group4Options::UNCOMPRESSED;
            assert!(CcittDecoder::new(o).decode(bad_u2d, &mut [0u8; 8]).is_err());
        }
        // Fax4 decode() valid Uncompressed toggling wht/blk/exit:
        let mut uc2 = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut uc2, &mut a, &mut nb, 0b00_0000_1111, 10);
        push_bits(&mut uc2, &mut a, &mut nb, 0b1, 1); // 0W+1B
        push_bits(&mut uc2, &mut a, &mut nb, 0b01, 2); // 1W+1B
        push_bits(&mut uc2, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0 after `blk`
        push_bits(&mut uc2, &mut a, &mut nb, 0b1, 1); // V0 to 8
        let uc2_bytes = finish_bits(uc2, a, nb);
        CcittDecoder::new(f4_u8)
            .decode(&uc2_bytes, &mut out_uc)
            .unwrap();

        // 1D max_runs overflow (`decode_1d_line`) + decode_2d_line UncompExt max_runs overflow
        let mut f3_1d_mr = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut f3_1d_mr, &mut a, &mut nb, 0x001, 12);
        for _ in 0..3 {
            push_bits(&mut f3_1d_mr, &mut a, &mut nb, 0b0011_0101, 8); // 0W
            push_bits(&mut f3_1d_mr, &mut a, &mut nb, 0b00_0011_0111, 10); // 0B
        }
        let mr_bytes = finish_bits(f3_1d_mr, a, nb);
        let rep_mr = CcittDecoder::new(CcittOptions::new(CcittScheme::Fax3, 2, 1))
            .decode_with_filler(&mr_bytes, &mut [0u8; 1], default_fill_runs)
            .unwrap();
        assert_eq!(rep_mr.bad_fax_lines, 1);
        // 2D `H(0,0)x3` -> `runs=6=max_runs` on width=4, then Pass + UncompExt -> `!flush_accum_run`
        let mut f4_3h = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b001, 3);
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b00_0111, 6); // 1W
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b010, 3); // 1B
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b1, 1); // V0 (x=4)
        for _ in 0..3 {
            push_bits(&mut f4_3h, &mut a, &mut nb, 0b001, 3);
            push_bits(&mut f4_3h, &mut a, &mut nb, 0b0011_0101, 8);
            push_bits(&mut f4_3h, &mut a, &mut nb, 0b00_0011_0111, 10);
        }
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b0001, 4); // Pass -> accum=2
        push_bits(&mut f4_3h, &mut a, &mut nb, 0b00_0000_1111, 10); // UncompExt
        let f4_3h_bytes = finish_bits(f4_3h, a, nb);
        let mut o_3h = CcittOptions::new(CcittScheme::Fax4, 4, 2);
        o_3h.group4_options = Group4Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(o_3h)
                .decode_with_filler(&f4_3h_bytes, &mut [0u8; 2], default_fill_runs)
                .is_err()
        );

        // `Vr1/Vr2/Vr3/Vl1/Vl2/Vl3` in both `decode()` and `decode_with_filler()`, plus `a1_i64` OOB & H-r1 fail in `decode()`.
        let f4_vmodes = CcittOptions::new(CcittScheme::Fax4, 32, 3);
        let mut vm_img = [0u8; 12];
        vm_img[0] = 0b0001_1111;
        vm_img[4] = 0b0000_1100;
        vm_img[8] = 0b0000_0001;
        vm_img[9] = 0b1000_0000;
        let enc_vm = CcittEncoder::new(f4_vmodes).encode(&vm_img).unwrap();
        let mut dec_vm = [0u8; 12];
        CcittDecoder::new(f4_vmodes)
            .decode(&enc_vm, &mut dec_vm)
            .unwrap();
        assert_eq!(dec_vm, vm_img);
        CcittDecoder::new(f4_vmodes)
            .decode_with_filler(&enc_vm, &mut dec_vm, default_fill_runs)
            .unwrap();
        assert_eq!(dec_vm, vm_img);
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
                .decode(&[0b0110_0000], &mut [0u8; 2])
                .is_err()
        );
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
                .decode(&[0b0010_0000, 0x08], &mut [0u8; 2])
                .is_err()
        );

        // Strict Fax3 waiting for line 1 EOL, strict Fax3 2D missing tag,
        // Fax3 2D RTC interrupted by `0` tag bit + V0, regenerate_bad_lines=true, and BYTEALIGN NOEOL Ok.
        assert!(
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax3, 8, 2))
                .decode(&f3_row0, &mut [0u8; 2])
                .is_err()
        );
        let mut f3_2d_strict = CcittOptions::new(CcittScheme::Fax3, 8, 2);
        f3_2d_strict.group3_options = Group3Options::ENCODING_2D;
        assert!(
            CcittDecoder::new(f3_2d_strict)
                .decode(&b_tag_bytes, &mut [0u8; 2])
                .is_err()
        );

        let mut b_tag0 = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut b_tag0, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut b_tag0, &mut a, &mut nb, 1, 1);
        push_bits(&mut b_tag0, &mut a, &mut nb, 0b10011, 5); // row 0: 8W
        push_bits(&mut b_tag0, &mut a, &mut nb, 0x001, 12); // EOL 1
        push_bits(&mut b_tag0, &mut a, &mut nb, 1, 1); // 1D tag
        push_bits(&mut b_tag0, &mut a, &mut nb, 0x001, 12); // EOL 2
        push_bits(&mut b_tag0, &mut a, &mut nb, 0, 1); // 2D tag `0`
        push_bits(&mut b_tag0, &mut a, &mut nb, 0b1, 1); // V0
        let b_tag0_bytes = finish_bits(b_tag0, a, nb);
        let mut f3_t0 = f3_2d_strict;
        f3_t0.rows = 3;
        f3_t0.tolerant_recovery = true;
        let mut out_tag0 = [0xAAu8; 3];
        let rep_tag0 = CcittDecoder::new(f3_t0)
            .decode(&b_tag0_bytes, &mut out_tag0)
            .unwrap();
        assert_eq!(rep_tag0.bad_fax_lines, 1);
        assert_eq!(out_tag0, [0x00, 0x00, 0x00]);

        // Fax3 regenerate_bad_lines: Row 0 = 8B, Row 1 = bad, Row 2 = 8W
        let mut b_reg = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut b_reg, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut b_reg, &mut a, &mut nb, 0b0011_0101, 8);
        push_bits(&mut b_reg, &mut a, &mut nb, 0b00_0101, 6);
        push_bits(&mut b_reg, &mut a, &mut nb, 0x001, 12); // row 1 empty -> bad line
        push_bits(&mut b_reg, &mut a, &mut nb, 0x001, 12); // row 2: 8W
        push_bits(&mut b_reg, &mut a, &mut nb, 0b10011, 5);
        let b_reg_bytes = finish_bits(b_reg, a, nb);
        let mut f3_reg = CcittOptions::new(CcittScheme::Fax3, 8, 3);
        f3_reg.regenerate_bad_lines = true;
        let mut out_reg = [0u8; 3];
        let rep_reg = CcittDecoder::new(f3_reg)
            .decode(&b_reg_bytes, &mut out_reg)
            .unwrap();
        assert_eq!(rep_reg.clean_fax_data, CleanFaxData::Regenerated);
        assert_eq!(out_reg, [0xFF, 0xFF, 0x00]);

        // BYTEALIGN + NOEOL valid Ok
        let mut f3_ba = CcittOptions::new(CcittScheme::Fax3, 8, 2);
        f3_ba.fax_mode = FaxMode::NOEOL.union(FaxMode::BYTEALIGN);
        let enc_ba = CcittEncoder::new(f3_ba).encode(&[0x00, 0xFF]).unwrap();
        let mut dec_ba = [0u8; 2];
        CcittDecoder::new(f3_ba)
            .decode(&enc_ba, &mut dec_ba)
            .unwrap();
        assert_eq!(dec_ba, [0x00, 0xFF]);

        // Tracked AllocTracker error propagation on `prev_runs`, `cur_changes`,
        // `decode_2d_line`, `decode_uncompressed_segment`, and `decode_uncompressed_regs`.
        let mk_tracker = |single, cum| {
            std::sync::Arc::new(
                AllocTracker::try_new(&OpenOptions {
                    max_single_mem_alloc: Some(single),
                    max_cumulated_mem_alloc: Some(cum),
                    ..OpenOptions::default()
                })
                .unwrap(),
            )
        };
        // Custom filler path enforces `prev_runs` reservation on width=32.
        let tracker_for_prev_runs = mk_tracker(180, 200);
        let mut f3_prev = f3_2d_strict;
        f3_prev.width = 32;
        f3_prev.rows = 1;
        f3_prev.fill_func = Some(default_fill_runs);
        expect_alloc_limit_dec(&CcittDecoder::new(f3_prev).decode_tracked(
            &[0u8; 4],
            &mut [0u8; 4],
            Some(&tracker_for_prev_runs),
        ));

        // 1-row Fax4 fast path needs 0 heap allocs (`NoopChangeSink`), succeeding even under tiny cap,
        // while 2-row Fax4 enforces `cur_changes` budget on dense rows.
        let tracker_noop_1row = mk_tracker(200, 200);
        let f4_1w = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 1))
            .encode(&[0u8; 4])
            .unwrap();
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 1))
            .decode_tracked(&f4_1w, &mut [0u8; 4], Some(&tracker_noop_1row))
            .unwrap();

        // 300px alternating 2-row pattern triggers TrackedU32Vec::grow AllocationLimitExceeded in 2D/uncomp decoders.
        let mut alt_2d = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut alt_2d, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut alt_2d, &mut a, &mut nb, 0, 1); // Fax3 2D tag
        for _ in 0..140 {
            push_bits(&mut alt_2d, &mut a, &mut nb, 0b001, 3); // Horizontal mode
            push_bits(&mut alt_2d, &mut a, &mut nb, 0b00_0111, 6); // 1W
            push_bits(&mut alt_2d, &mut a, &mut nb, 0b010, 3); // 1B
        }
        let alt_2d_bytes = finish_bits(alt_2d, a, nb);
        let tracker_grow_2d = mk_tracker(1100, 3600);
        let mut f3_300 = f3_2d_strict;
        f3_300.width = 300;
        f3_300.rows = 2;
        expect_alloc_limit_dec(&CcittDecoder::new(f3_300).decode_tracked(
            &alt_2d_bytes,
            &mut [0u8; 76],
            Some(&tracker_grow_2d),
        ));

        let mut alt_unc = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut alt_unc, &mut a, &mut nb, 0x001, 12);
        push_bits(&mut alt_unc, &mut a, &mut nb, 0, 1); // Fax3 2D tag
        push_bits(&mut alt_unc, &mut a, &mut nb, 0b00_0000_1111, 10); // UncompressedExt
        for _ in 0..140 {
            push_bits(&mut alt_unc, &mut a, &mut nb, 0b01, 2); // 1W + 1B
        }
        let alt_unc_bytes = finish_bits(alt_unc, a, nb);
        let mut f3_unc_300 = f3_300;
        f3_unc_300.group3_options = f3_unc_300.group3_options.union(Group3Options::UNCOMPRESSED);
        let tracker_unc_3 = mk_tracker(1100, 3600);
        expect_alloc_limit_dec(&CcittDecoder::new(f3_unc_300).decode_tracked(
            &alt_unc_bytes,
            &mut [0u8; 76],
            Some(&tracker_unc_3),
        ));

        let mut f4_unc_vec = Vec::new();
        (a, nb) = (0, 0);
        push_bits(&mut f4_unc_vec, &mut a, &mut nb, 0b00_0000_1111, 10); // UncompressedExt
        for _ in 0..140 {
            push_bits(&mut f4_unc_vec, &mut a, &mut nb, 0b01, 2); // 1W + 1B
        }
        let f4_unc_bytes = finish_bits(f4_unc_vec, a, nb);
        let mut f4_unc_300 = CcittOptions::new(CcittScheme::Fax4, 300, 2);
        f4_unc_300.group4_options = Group4Options::UNCOMPRESSED;
        let tracker_unc_4 = mk_tracker(1100, 2500);
        expect_alloc_limit_dec(&CcittDecoder::new(f4_unc_300).decode_tracked(
            &f4_unc_bytes,
            &mut [0u8; 76],
            Some(&tracker_unc_4),
        ));

        // 12. S1-T17-CONF-W3A2-001: Fax3 1D/2D 5 empty EOLs + EOL + row6 (0xFFFF) must preserve row 6.
        for is_2d in [false, true] {
            let mut f3_5eol = Vec::new();
            (a, nb) = (0, 0);
            // Row 0: 0xFFFF
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0x001, 12);
            if is_2d {
                push_bits(&mut f3_5eol, &mut a, &mut nb, 1, 1);
            }
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0b0011_0101, 8); // 0W
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0b00_0001_0111, 10); // 16B
            // Rows 1..=5: 5 empty EOLs (5 < 6 RTC, AND row 6 follows!).
            for _ in 0..5 {
                push_bits(&mut f3_5eol, &mut a, &mut nb, 0x001, 12);
                if is_2d {
                    push_bits(&mut f3_5eol, &mut a, &mut nb, 1, 1);
                }
            }
            // Row 6: leading EOL + 0xFFFF
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0x001, 12);
            if is_2d {
                push_bits(&mut f3_5eol, &mut a, &mut nb, 1, 1);
            }
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0b0011_0101, 8); // 0W
            push_bits(&mut f3_5eol, &mut a, &mut nb, 0b00_0001_0111, 10); // 16B
            let bytes = finish_bits(f3_5eol, a, nb);
            let mut opts = CcittOptions::new(CcittScheme::Fax3, 16, 7);
            if is_2d {
                opts.group3_options = Group3Options::ENCODING_2D;
            }
            let mut out = [0xAAu8; 14];
            let rep5 = CcittDecoder::new(opts).decode(&bytes, &mut out).unwrap();
            assert_eq!(rep5.bad_fax_lines, 5);
            assert_eq!(
                out,
                [
                    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF,
                    0xFF
                ]
            );
        }

        // 13. CcittDecodeState reuse across strips (without clear under capped tracker -> hits `TrackedU32Vec::init` cap>0).
        let mut st_dec = CcittDecodeState::new();
        let tr_cap = mk_tracker(4096, 4096);
        let f4_2r = CcittOptions::new(CcittScheme::Fax4, 16, 2);
        let enc_2r = CcittEncoder::new(f4_2r)
            .encode(&[0xFF, 0x00, 0xAA, 0x55])
            .unwrap();
        let mut out_2r = [0u8; 4];
        CcittDecoder::new(f4_2r)
            .decode_tracked_with_state(&enc_2r, &mut out_2r, Some(&tr_cap), &mut st_dec)
            .unwrap();
        assert_eq!(out_2r, [0xFF, 0x00, 0xAA, 0x55]);
        CcittDecoder::new(f4_2r)
            .decode_tracked_with_state(&enc_2r, &mut out_2r, Some(&tr_cap), &mut st_dec)
            .unwrap();
        st_dec.clear();
    }

    #[test]
    fn ccitt_decode_cov_remaining_paths() {
        let mut collected: Vec<Vec<u32>> = Vec::new();
        let mut rec_fill = |dst: &mut [u8], runs: &[u32], width: u32| {
            collected.push(runs.to_vec());
            default_fill_runs(dst, runs, width);
        };
        let push_bits = |buf: &mut Vec<u8>, acc: &mut u8, nb: &mut u8, val: u16, len: u8| {
            for i in (0..len).rev() {
                *acc = (*acc << 1) | u8::try_from((val >> i) & 1).unwrap();
                *nb += 1;
                if *nb == 8 {
                    buf.push(*acc);
                    *acc = 0;
                    *nb = 0;
                }
            }
        };
        let finish_bits = |mut buf: Vec<u8>, acc: u8, nb: u8| {
            if nb > 0 {
                buf.push(acc << (8 - nb));
            }
            buf
        };
        let to_lsb = |bytes: &[u8]| -> Vec<u8> { bytes.iter().map(|b| b.reverse_bits()).collect() };

        // 1. Lsb2Msb + UNCOMPRESSED on Fax3 (EOL + NOEOL) and Fax4 (dispatches `(true, true, ...)`).
        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b, &mut a, &mut nb, 0x001, 12); // EOL
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0000_1111, 12); // 1D uncomp escape
        push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W + 1B
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0
        let f3_uncomp_eol_lsb = to_lsb(&finish_bits(b, a, nb));
        let mut o_f3u = CcittOptions::new(CcittScheme::Fax3, 2, 1);
        o_f3u.fill_order = FillOrder::Lsb2Msb;
        o_f3u.group3_options = Group3Options::UNCOMPRESSED;
        let mut out1 = [0u8; 1];
        CcittDecoder::new(o_f3u)
            .decode(&f3_uncomp_eol_lsb, &mut out1)
            .unwrap();
        assert_eq!(out1[0], 0b0100_0000);

        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0000_1111, 12); // 1D uncomp escape
        push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W + 1B
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0
        let f3_uncomp_noeol_lsb = to_lsb(&finish_bits(b, a, nb));
        o_f3u.fax_mode = FaxMode::NOEOL;
        CcittDecoder::new(o_f3u)
            .decode(&f3_uncomp_noeol_lsb, &mut out1)
            .unwrap();
        assert_eq!(out1[0], 0b0100_0000);
        // Custom filler with Fax3 UNCOMPRESSED (valid + truncated escape error `L922`).
        CcittDecoder::new(o_f3u)
            .decode_with_filler(&f3_uncomp_noeol_lsb, &mut out1, &mut rec_fill)
            .unwrap();
        let (mut b_ue, mut a_ue, mut nb_ue) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b_ue, &mut a_ue, &mut nb_ue, 0b0000_0000_1111, 12);
        let f3_ue_trunc = finish_bits(b_ue, a_ue, nb_ue);
        let mut o_ue_strict = CcittOptions::new(CcittScheme::Fax3, 4, 1);
        o_ue_strict.fax_mode = FaxMode::NOEOL;
        o_ue_strict.group3_options = Group3Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(o_ue_strict)
                .decode_with_filler(&f3_ue_trunc, &mut out1, &mut rec_fill)
                .is_err()
        );

        // Fax4 UNCOMPRESSED + Lsb2Msb + UncompressedExt -> 2D ref_cursor skip (`L1721`).
        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        // Row 0 (w=4): 1W, 1B, 1W, 1B
        push_bits(&mut b, &mut a, &mut nb, 0b00_0000_1111, 10);
        push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W+1B (2px)
        push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W+1B (4px)
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0
        // Row 1 (w=4): UncompressedExt 1W+1B then exit T=0, then V0 + V0
        push_bits(&mut b, &mut a, &mut nb, 0b00_0000_1111, 10);
        push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W+1B (2px)
        push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0
        push_bits(&mut b, &mut a, &mut nb, 0b1, 1); // V0 -> 3
        push_bits(&mut b, &mut a, &mut nb, 0b1, 1); // V0 -> 4
        let f4_uncomp_lsb = to_lsb(&finish_bits(b, a, nb));
        let mut o_f4u = CcittOptions::new(CcittScheme::Fax4, 4, 2);
        o_f4u.fill_order = FillOrder::Lsb2Msb;
        o_f4u.group4_options = Group4Options::UNCOMPRESSED;
        let mut out2 = [0u8; 2];
        CcittDecoder::new(o_f4u)
            .decode(&f4_uncomp_lsb, &mut out2)
            .unwrap();
        assert_eq!(out2, [0x50, 0x50]);

        // 2. Fax3 2D 1-row (`FastChanges::Noop::decode_1d_row`) + 2-row k=1 + UNCOMPRESSED (`L1862`, `L1142`).
        let mut o_f3_2d_1r = CcittOptions::new(CcittScheme::Fax3, 16, 1);
        o_f3_2d_1r.group3_options = Group3Options::ENCODING_2D;
        let enc_f3_2d_1r = CcittEncoder::new(o_f3_2d_1r).encode(&[0xF0, 0x0F]).unwrap();
        let mut dec_f3_2d_1r = [0u8; 2];
        CcittDecoder::new(o_f3_2d_1r)
            .decode(&enc_f3_2d_1r, &mut dec_f3_2d_1r)
            .unwrap();
        assert_eq!(dec_f3_2d_1r, [0xF0, 0x0F]);
        let mut o_f3_2d_k1 = CcittOptions::new(CcittScheme::Fax3, 16, 2);
        o_f3_2d_k1.group3_options = Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED);
        o_f3_2d_k1.k_factor = 1;
        let enc_k1 = CcittEncoder::new(o_f3_2d_k1)
            .encode(&[0x55, 0xAA, 0xF0, 0x0F])
            .unwrap();
        let mut dec_k1 = [0u8; 4];
        CcittDecoder::new(o_f3_2d_k1)
            .decode(&enc_k1, &mut dec_k1)
            .unwrap();
        assert_eq!(dec_k1, [0x55, 0xAA, 0xF0, 0x0F]);

        // 3. Fax3 custom filler NOEOL / BYTEALIGN / WORDALIGN / !bad_advanced / !sync_to_eol / Eof.
        for fm in [FaxMode::NOEOL, FaxMode::BYTEALIGN, FaxMode::WORDALIGN] {
            let mut o_m = CcittOptions::new(CcittScheme::Fax3, 8, 2);
            o_m.fax_mode = fm.union(FaxMode::NOEOL);
            let raw_m = CcittEncoder::new(o_m).encode(&[0xFF, 0x00]).unwrap();
            let mut dec_m = [0u8; 2];
            CcittDecoder::new(o_m)
                .decode_with_filler(&raw_m, &mut dec_m, &mut rec_fill)
                .unwrap();
            assert_eq!(dec_m, [0xFF, 0x00]);
            // EOF at row 1 under strict & tolerant
            assert!(
                CcittDecoder::new(o_m)
                    .decode_with_filler(&raw_m[..1], &mut dec_m, &mut rec_fill)
                    .is_err()
            );
            // Bit-0 invalid codeword (`0b0000_0000_0100` = `0x00, 0x40` -> `!bad_advanced`).
            assert!(
                CcittDecoder::new(o_m)
                    .decode_with_filler(&[0x00, 0x40, 0x00, 0x00], &mut dec_m, &mut rec_fill)
                    .is_err()
            );
            let mut o_tol = o_m;
            o_tol.tolerant_recovery = true;
            let rep_bad = CcittDecoder::new(o_tol)
                .decode_with_filler(&[0x00, 0x40, 0x00, 0x00], &mut dec_m, &mut rec_fill)
                .unwrap();
            assert!(rep_bad.bad_fax_lines > 0);
        }
        // Fax3 custom filler expect_eol=true `!sync_to_eol()` + trailing NOEOL partial EOF (`!is_2d && tol`).
        let mut o_eol_custom = CcittOptions::new(CcittScheme::Fax3, 16, 3);
        o_eol_custom.tolerant_recovery = true;
        let enc_1d_3r = CcittEncoder::new(o_eol_custom)
            .encode(&[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00])
            .unwrap();
        let mut out6 = [0u8; 6];
        let rep_eol_c = CcittDecoder::new(o_eol_custom)
            .decode_with_filler(&[0x00, 0x10, 0xFF, 0xFF], &mut out6, &mut rec_fill)
            .unwrap();
        assert!(rep_eol_c.bad_fax_lines > 0);
        let mut o_noeol_custom = o_eol_custom;
        o_noeol_custom.fax_mode = FaxMode::NOEOL;
        let enc_noeol_c = CcittEncoder::new(o_noeol_custom)
            .encode(&[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00])
            .unwrap();
        let rep_noeol_c = CcittDecoder::new(o_noeol_custom)
            .decode_with_filler(&enc_noeol_c[..2], &mut out6, &mut rec_fill)
            .unwrap();
        assert_eq!(rep_noeol_c.bad_fax_lines, 0);
        let _ = enc_1d_3r;

        // 4. RLE/RLEW bit-0 invalid code (`!bad_advanced` -> `advance_past_byte_if_aligned`).
        for scheme in [CcittScheme::Rle, CcittScheme::Rlew] {
            let mut o_r = CcittOptions::new(scheme, 8, 2);
            o_r.tolerant_recovery = true;
            let mut out_r = [0u8; 2];
            let rep_r = CcittDecoder::new(o_r)
                .decode(&[0x00, 0x40, 0x00, 0x00], &mut out_r)
                .unwrap();
            assert!(rep_r.bad_fax_lines > 0);
        }

        // 5. Fax3 2D empty EOLs (<6 and >=6) where final EOL ends immediately at EOF without tag bit.
        for n_eols in [2usize, 7] {
            let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
            push_bits(&mut b, &mut a, &mut nb, 1, 1);
            push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8);
            push_bits(&mut b, &mut a, &mut nb, 0b00_0001_0111, 10);
            for k in 0..n_eols {
                push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
                if k + 1 < n_eols {
                    push_bits(&mut b, &mut a, &mut nb, 1, 1);
                }
            }
            let f3_2d_notag = finish_bits(b, a, nb);
            let mut o_2d_nt =
                CcittOptions::new(CcittScheme::Fax3, 16, u32::try_from(n_eols + 1).unwrap());
            o_2d_nt.group3_options = Group3Options::ENCODING_2D;
            let mut out_nt = vec![0u8; (n_eols + 1) * 2];
            let res_nt = CcittDecoder::new(o_2d_nt).decode(&f3_2d_notag, &mut out_nt);
            if n_eols < 6 {
                assert!(res_nt.is_err());
            } else {
                res_nt.unwrap();
                assert_eq!(&out_nt[..2], &[0xFF, 0xFF]);
            }
        }

        // 6. max_runs on `!ALLOW_UNCOMP` (`b_run` `L1045` & `w_run` `L1072`) & `ALLOW_UNCOMP`.
        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8); // W0 (run 1)
        push_bits(&mut b, &mut a, &mut nb, 0b00_0011_0111, 10); // B0 (run 2)
        push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8); // W0 (run 3)
        push_bits(&mut b, &mut a, &mut nb, 0b00_0011_0111, 10); // B0 (run 4)
        push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8); // W0 (run 5)
        let max_runs_noeol = finish_bits(b, a, nb);
        let o_mr1 = CcittOptions::new(CcittScheme::Rle, 1, 1);
        assert!(
            CcittDecoder::new(o_mr1)
                .decode(&max_runs_noeol, &mut [0u8; 1])
                .is_err()
        );
        let mut o_mr = CcittOptions::new(CcittScheme::Rle, 2, 1);
        assert!(
            CcittDecoder::new(o_mr)
                .decode(&max_runs_noeol, &mut [0u8; 1])
                .is_err()
        );
        o_mr.scheme = CcittScheme::Fax3;
        o_mr.fax_mode = FaxMode::NOEOL;
        o_mr.group3_options = Group3Options::UNCOMPRESSED;
        assert!(
            CcittDecoder::new(o_mr)
                .decode(&max_runs_noeol, &mut [0u8; 1])
                .is_err()
        );

        // TrackedChangeSink toggle pop (`L687`) + partial black EOF (`L712`).
        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b, &mut a, &mut nb, 0b001, 3); // Row 0 (w=8): H(0W, 8B)
        push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8); // 0W
        push_bits(&mut b, &mut a, &mut nb, 0b00_0101, 6); // 8B
        // Row 1: H(1W -> toggle(1) pushes 1, then EOF on r2 -> finish_partial pops 1!)
        push_bits(&mut b, &mut a, &mut nb, 0b001, 3);
        push_bits(&mut b, &mut a, &mut nb, 0b00_0111, 6); // 1W
        let f4_tpart = finish_bits(b, a, nb);
        let mut o_tp = CcittOptions::new(CcittScheme::Fax4, 8, 2);
        o_tp.tolerant_recovery = true;
        o_tp.max_cumulated_mem_alloc = Some(4096);
        let mut out_tp = [0u8; 2];
        CcittDecoder::new(o_tp)
            .decode(&f4_tpart, &mut out_tp)
            .unwrap();
        assert_eq!(out_tp[0], 0xFF);
    }

    fn is_alloc_limit_err(err: &TiffError) -> bool {
        core::mem::discriminant(err)
            == core::mem::discriminant(&TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            })
    }

    fn expect_alloc_limit_dec<T: core::fmt::Debug>(res: &Result<T>) {
        let err = res.as_ref().expect_err("expected AllocationLimitExceeded");
        assert!(is_alloc_limit_err(err));
    }

    fn expect_alloc_or_codec(res: &Result<CcittDecodeReport>, saw_oom: &mut bool) {
        if let Err(err) = res {
            if is_alloc_limit_err(err) {
                *saw_oom = true;
            } else {
                assert_eq!(
                    core::mem::discriminant(err),
                    core::mem::discriminant(&TiffError::CodecError(String::new()))
                );
            }
        }
    }

    #[test]
    fn ccitt_decoder_cov_r1_complete() {
        let mut rec_fill = |row: &mut [u8], runs: &[u32], width: u32| {
            default_fill_runs(row, runs, width);
        };
        let push_bits = |buf: &mut Vec<u8>, acc: &mut u8, nbits: &mut u8, code: u32, len: u8| {
            for i in (0..len).rev() {
                *acc = (*acc << 1) | (((code >> i) & 1) as u8);
                *nbits += 1;
                if *nbits == 8 {
                    buf.push(*acc);
                    *acc = 0;
                    *nbits = 0;
                }
            }
        };
        let finish_bits = |mut buf: Vec<u8>, acc: u8, nbits: u8| -> Vec<u8> {
            if nbits > 0 {
                buf.push(acc << (8 - nbits));
            }
            buf
        };
        let to_lsb = |bytes: &[u8]| -> Vec<u8> { bytes.iter().map(|b| b.reverse_bits()).collect() };

        // 1. BitReader::refill when bits_in_buf > 56 + CcittDecodeState::clone/clear.
        let mut r_full = BitReader::new(&[0u8; 10], FillOrder::Msb2Lsb);
        assert!(r_full.bits_in_buf > 56);
        r_full.refill();
        let mut dec_state = CcittDecodeState::new();
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 2))
            .decode_tracked_with_state(&[0xC0], &mut [0u8; 4], None, &mut dec_state)
            .unwrap();
        let dec_clone = dec_state.clone();
        assert_eq!(dec_clone.ref_changes.len(), dec_state.ref_changes.len());
        dec_state.clear();

        // 2. BitReader::remaining_is_all_zero closure with trailing [0x00; 4] vs [0x00, 0x80, 0x00, 0x00]
        // aligned at bit 126 (2 zero bits in bit_buf, byte_pos == 16) in both Fax3 1D and Fax3 2D.
        for is_2d in [false, true] {
            let mut b = Vec::new();
            let (mut a, mut nb) = (0u8, 0u8);
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
            if is_2d {
                push_bits(&mut b, &mut a, &mut nb, 1, 1);
                push_bits(&mut b, &mut a, &mut nb, 0b00_0111, 6); // 1W
                push_bits(&mut b, &mut a, &mut nb, 0b010, 3); // 1B -> 22 bits (w=2)
            } else {
                push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8); // 0W
                push_bits(&mut b, &mut a, &mut nb, 0b00_0001_0111, 10); // 16B -> 30 bits (w=16)
            }
            for _ in 0..8 {
                push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
                if is_2d {
                    push_bits(&mut b, &mut a, &mut nb, 1, 1);
                }
            }
            let mut rtc_zero_tail = finish_bits(b, a, nb);
            assert_eq!(rtc_zero_tail.len(), 16); // 126 bits -> 2 zero pad bits in byte 15
            rtc_zero_tail.extend_from_slice(&[0u8; 4]);
            let mut o = CcittOptions::new(CcittScheme::Fax3, if is_2d { 2 } else { 16 }, 3);
            if is_2d {
                o.group3_options = Group3Options::ENCODING_2D;
            }
            let mut out6 = [0x55u8; 6];
            let rep_ok = CcittDecoder::new(o)
                .decode(&rtc_zero_tail, &mut out6)
                .unwrap();
            assert_eq!(rep_ok.bad_fax_lines, 0);
            assert_eq!(
                &out6[..2],
                if is_2d {
                    &[0x40, 0x00][..]
                } else {
                    &[0xFF, 0xFF][..]
                }
            );

            let mut rtc_nonzero_tail = rtc_zero_tail;
            rtc_nonzero_tail[17] = 0x80;
            let rep_bad = CcittDecoder::new(o)
                .decode(&rtc_nonzero_tail, &mut out6)
                .unwrap();
            assert!(rep_bad.bad_fax_lines > 0);
        }

        // 3. Fax3 2D 7th empty EOL byte-exact EOF without tag bit (112 bits = 14 bytes exact).
        {
            let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
            push_bits(&mut b, &mut a, &mut nb, 1, 1);
            push_bits(&mut b, &mut a, &mut nb, 0b00_0111, 6); // 1W
            push_bits(&mut b, &mut a, &mut nb, 0b010, 3); // 1B
            for _ in 0..6 {
                push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
                push_bits(&mut b, &mut a, &mut nb, 1, 1);
            }
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12); // 7th EOL at bit 100..112
            let exact14 = finish_bits(b, a, nb);
            assert_eq!(exact14.len(), 14);
            let mut o = CcittOptions::new(CcittScheme::Fax3, 2, 8);
            o.group3_options = Group3Options::ENCODING_2D;
            let mut out8 = [0xAAu8; 8];
            CcittDecoder::new(o).decode(&exact14, &mut out8).unwrap();
            assert_eq!(out8[0], 0b0100_0000);
            assert_eq!(&out8[1..], &[0u8; 7]);
        }

        // 4. NOEOL sync_to_eol() == true recovery (both default filler & custom filler) +
        // default-filler NOEOL BYTEALIGN/WORDALIGN bit-0 recovery (`!bad_advanced`).
        {
            let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b, &mut a, &mut nb, 0b0000_0000_0100, 12); // bad code at bit 0
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12); // EOL for sync_to_eol() == true
            push_bits(&mut b, &mut a, &mut nb, 0b10011, 5); // valid row 1 (8W)
            let sync_bytes = finish_bits(b, a, nb);
            let mut o_sync = CcittOptions::new(CcittScheme::Fax3, 8, 2);
            o_sync.fax_mode = FaxMode::NOEOL;
            o_sync.tolerant_recovery = true;
            let mut out2 = [0u8; 2];
            let rep_def = CcittDecoder::new(o_sync)
                .decode(&sync_bytes, &mut out2)
                .unwrap();
            assert_eq!(rep_def.bad_fax_lines, 1);
            let rep_cust = CcittDecoder::new(o_sync)
                .decode_with_filler(&sync_bytes, &mut out2, &mut rec_fill)
                .unwrap();
            assert_eq!(rep_cust.bad_fax_lines, 1);

            for fm in [FaxMode::BYTEALIGN, FaxMode::WORDALIGN] {
                let mut o_fa = CcittOptions::new(CcittScheme::Fax3, 8, 2);
                o_fa.fax_mode = fm.union(FaxMode::NOEOL);
                o_fa.tolerant_recovery = true;
                let rep = CcittDecoder::new(o_fa)
                    .decode(&[0x00, 0x40, 0x00, 0x00], &mut out2)
                    .unwrap();
                assert!(rep.bad_fax_lines > 0);
            }
        }

        // 5. Fax4 rows=1 (SliceChangeSink(&mut [])) across Msb2Lsb/Lsb2Msb, UNCOMPRESSED, Ok/Eof/BadLine.
        for &fo in &[FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
            let mut o1 = CcittOptions::new(CcittScheme::Fax4, 4, 1);
            o1.fill_order = fo;
            o1.group4_options = Group4Options::UNCOMPRESSED;
            let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b, &mut a, &mut nb, 0b00_0000_1111, 10);
            push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W+1B
            push_bits(&mut b, &mut a, &mut nb, 0b01, 2); // 1W+1B
            push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // exit T=0
            let raw = finish_bits(b, a, nb);
            let bits = if fo == FillOrder::Lsb2Msb {
                to_lsb(&raw)
            } else {
                raw
            };
            let mut out1 = [0u8; 1];
            CcittDecoder::new(o1).decode(&bits, &mut out1).unwrap();
            assert_eq!(out1[0], 0b0101_0000);
            let bad = if fo == FillOrder::Lsb2Msb {
                to_lsb(&[0x01, 0x80])
            } else {
                vec![0x01, 0x80]
            };
            assert!(CcittDecoder::new(o1).decode(&bad, &mut out1).is_err());
        }

        // 6. Capped AllocTracker (TrackedChangeSink) Lsb2Msb Fax3 2D & Fax4 + decode_1d_paint_uncomp
        // all edge paths + OOM at push_unique/toggle/finish_partial/finish_sentinels/decode_uncompressed_segment.
        {
            // Fax3 2D Lsb2Msb capped tracker WITHOUT UNCOMPRESSED (`decode_1d_paint_fast_regs::<true, TrackedChangeSink>`)
            // including all-white key row, bad key row, mixed key row + 2D V0/Vr/Vl/Pass/H rows.
            for key_px in [
                [0x00, 0x00, 0x7E, 0x18],
                [0xFF, 0x00, 0x7E, 0x18],
                [0x55, 0xAA, 0x00, 0xFF],
            ] {
                let mut o_f3_lsbt = CcittOptions::new(CcittScheme::Fax3, 16, 2);
                o_f3_lsbt.fill_order = FillOrder::Lsb2Msb;
                o_f3_lsbt.group3_options = Group3Options::ENCODING_2D;
                o_f3_lsbt.k_factor = 4;
                o_f3_lsbt.max_cumulated_mem_alloc = Some(16_384);
                let enc = CcittEncoder::new(o_f3_lsbt).encode(&key_px).unwrap();
                let mut out4 = [0u8; 4];
                CcittDecoder::new(o_f3_lsbt)
                    .decode(&enc, &mut out4)
                    .unwrap();
                assert_eq!(out4, key_px);
            }
            let mut o_f3_lsbt_bad = CcittOptions::new(CcittScheme::Fax3, 16, 2);
            o_f3_lsbt_bad.fill_order = FillOrder::Lsb2Msb;
            o_f3_lsbt_bad.group3_options = Group3Options::ENCODING_2D;
            o_f3_lsbt_bad.max_cumulated_mem_alloc = Some(16_384);
            assert!(
                CcittDecoder::new(o_f3_lsbt_bad)
                    .decode(&[0x00, 0x08], &mut [0u8; 4])
                    .is_err()
            );

            // Fax3 2D Lsb2Msb WITH UNCOMPRESSED + capped tracker (`decode_1d_paint_uncomp` + `decode_2d_uncomp_ext`).
            let mut o_f3_lsbu = CcittOptions::new(CcittScheme::Fax3, 16, 4);
            o_f3_lsbu.fill_order = FillOrder::Lsb2Msb;
            o_f3_lsbu.group3_options =
                Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED);
            o_f3_lsbu.k_factor = 4;
            o_f3_lsbu.max_cumulated_mem_alloc = Some(16_384);
            let enc = CcittEncoder::new(o_f3_lsbu)
                .encode(&[0xFF, 0x00, 0x7E, 0x18, 0x00, 0x00, 0xAA, 0x55])
                .unwrap();
            let mut out = [0u8; 8];
            CcittDecoder::new(o_f3_lsbu).decode(&enc, &mut out).unwrap();
            assert_eq!(out, [0xFF, 0x00, 0x7E, 0x18, 0x00, 0x00, 0xAA, 0x55]);

            // Fax4 Lsb2Msb capped tracker with all modes (Vr1..3, Vl1..3, Pass, H, Uncomp).
            let mut o_f4_lsbt = CcittOptions::new(CcittScheme::Fax4, 32, 3);
            o_f4_lsbt.fill_order = FillOrder::Lsb2Msb;
            o_f4_lsbt.max_cumulated_mem_alloc = Some(16_384);
            let px_f4 = [
                0xFF, 0x00, 0xFF, 0x00, 0xFE, 0x0F, 0xE0, 0x18, 0x80, 0x3F, 0x00, 0x7E,
            ];
            let enc_f4 = CcittEncoder::new(o_f4_lsbt).encode(&px_f4).unwrap();
            let mut out_f4 = [0u8; 12];
            CcittDecoder::new(o_f4_lsbt)
                .decode(&enc_f4, &mut out_f4)
                .unwrap();
            assert_eq!(out_f4, px_f4);

            // decode_1d_paint_uncomp & decode_uncompressed_into thorough coverage:
            // exit T=1 after white & exit T=0 after black, normal black/white 1D runs after exit,
            // max_runs on black & white, overflow width, invalid 12 zeroes, Eof variants.
            let mut o_1du = CcittOptions::new(CcittScheme::Fax3, 16, 1);
            o_1du.fax_mode = FaxMode::NOEOL;
            o_1du.group3_options = Group3Options::UNCOMPRESSED;
            let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
            // Escape -> 5W+0B -> exit 1W+T=1 (black next, sink white -> toggle!) -> 1B(`010`) ->
            // Escape -> 0W+1B(`1`) -> exit 0W+T=0 (white next, sink black -> toggle!) -> remaining 8W (`10011`)
            push_bits(&mut b, &mut a, &mut nb, 0b0000_0000_1111, 12); // uncomp escape
            push_bits(&mut b, &mut a, &mut nb, 0b00_0001, 6); // 5W + 0B
            push_bits(&mut b, &mut a, &mut nb, 0b0_0000_0011, 9); // 1W + exit(T=1) -> cur_x=6, black
            push_bits(&mut b, &mut a, &mut nb, 0b010, 3); // 1B -> cur_x=7, white
            push_bits(&mut b, &mut a, &mut nb, 0b0000_0000_1111, 12); // uncomp escape
            push_bits(&mut b, &mut a, &mut nb, 0b1, 1); // 0W+1B -> cur_x=8
            push_bits(&mut b, &mut a, &mut nb, 0b0000_0010, 8); // 0W + exit(T=0 -> white)
            push_bits(&mut b, &mut a, &mut nb, 0b10011, 5); // 8W -> cur_x=16
            let u16_ok = finish_bits(b, a, nb);
            let mut out2 = [0u8; 2];
            CcittDecoder::new(o_1du).decode(&u16_ok, &mut out2).unwrap();
            assert_eq!(out2, [0b0000_0011, 0]);
            CcittDecoder::new(o_1du)
                .decode_with_filler(&u16_ok, &mut out2, &mut rec_fill)
                .unwrap();
            assert_eq!(out2, [0b0000_0011, 0]);

            // Uncompressed Eof / BadLine variants inside 1D uncomp (`[0xB0, 0x0F]` = 4W + 12b escape):
            for bad_u in [
                &[0xB0, 0x0F][..],             // empty after escape (avail == 0 -> Eof)
                &[0xB0, 0x0F, 0x00][..],       // sym.bits == 0 && avail < 12 -> Eof
                &[0xB0, 0x0F, 0x00, 0x00][..], // sym.bits == 0 && avail == 12 -> BadLine
                &[0xB0, 0x0F, 0x02][..],       // exit(T=0) at x=4 < 5 followed by EOF
                &[0xB0, 0x0F, 0x01][..],       // sym.bits (9) > avail (8) -> Eof
                &[0xB0, 0x0F, 0x55, 0x00][..], // overflow cur_x + wht + blk > 5
                &[0x00, 0x40, 0x00][..],       // BadLine on normal 1D run inside uncomp loop
            ] {
                let mut o_b = o_1du;
                o_b.width = 5;
                assert!(
                    CcittDecoder::new(o_b)
                        .decode(bad_u, &mut out2[..1])
                        .is_err()
                );
            }

            // Budget OOM sweeps: 1D TrackedChangeSink (`b_run`, `w_run`, `finish_sentinels`, `finish_partial`),
            // 2D TrackedChangeSink (`V0`, `Vr`, `Vl`, `H`), `decode_uncompressed_into`, `decode_uncompressed_segment`.
            let width = 300u32;
            let row_px_bytes = 38usize; // width=300 -> 38B/row
            let mut alt_row = vec![0xAAu8; row_px_bytes];
            alt_row[37] = 0xAA & 0xF0;
            let mut two_alt = alt_row.clone();
            two_alt.extend_from_slice(&alt_row);
            let mut f3_enc_opts = CcittOptions::new(CcittScheme::Fax3, width, 2);
            f3_enc_opts.group3_options = Group3Options::ENCODING_2D;
            f3_enc_opts.k_factor = 4;
            let f3_alt_enc = CcittEncoder::new(f3_enc_opts).encode(&two_alt).unwrap();
            let f4_alt_enc = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, width, 2))
                .encode(&two_alt)
                .unwrap();
            let mut out_300 = vec![0u8; row_px_bytes * 2];

            // Sweep tight cumulated budgets for Fax3 2D (hits key-row push_unique/finish_partial) & Fax4 (H/V0/Vr/Vl).
            for cap in [20u64, 32, 64, 128, 256, 512] {
                let mut o3 = f3_enc_opts;
                o3.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_limit_dec(&CcittDecoder::new(o3).decode(&f3_alt_enc, &mut out_300));
                let mut o4 = CcittOptions::new(CcittScheme::Fax4, width, 2);
                o4.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_limit_dec(&CcittDecoder::new(o4).decode(&f4_alt_enc, &mut out_300));
            }
            // Fax3 2D all-white key row finish_sentinels OOM & immediate EOF finish_partial OOM:
            let mut o_aw_oom = f3_enc_opts;
            o_aw_oom.max_cumulated_mem_alloc = Some(16);
            let enc_aw = CcittEncoder::new(f3_enc_opts)
                .encode(&vec![0u8; row_px_bytes * 2])
                .unwrap();
            expect_alloc_limit_dec(&CcittDecoder::new(o_aw_oom).decode(&enc_aw, &mut out_300));
            let mut bad_eol_only = Vec::new();
            let (mut ba, mut bacc, mut bnb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut ba, &mut bacc, &mut bnb, 0x001, 12);
            push_bits(&mut ba, &mut bacc, &mut bnb, 1, 1);
            bad_eol_only.extend(finish_bits(ba, bacc, bnb));
            expect_alloc_limit_dec(
                &CcittDecoder::new(o_aw_oom).decode(&bad_eol_only, &mut out_300),
            );

            // Fax4 custom filler `decode_uncompressed_segment` OOM on 1W+1B & `runs.push(0)` exit.
            let mut u_custom = Vec::new();
            (a, nb) = (0, 0);
            push_bits(&mut u_custom, &mut a, &mut nb, 0b00_0000_1111, 10);
            for _ in 0..140 {
                push_bits(&mut u_custom, &mut a, &mut nb, 0b01, 2); // 1W+1B -> 280 runs (>256 initial cap)
            }
            let u_custom_bytes = finish_bits(u_custom, a, nb);
            let mut o_cu = CcittOptions::new(CcittScheme::Fax4, width, 2);
            o_cu.group4_options = Group4Options::UNCOMPRESSED;
            o_cu.max_single_mem_alloc = Some(1100);
            o_cu.max_cumulated_mem_alloc = Some(2500);
            expect_alloc_limit_dec(&CcittDecoder::new(o_cu).decode_with_filler(
                &u_custom_bytes,
                &mut out_300,
                &mut rec_fill,
            ));
            // Uncompressed OOM on exit `runs.push(0)` at exact run boundary 256 (128x (1W+1B) + 0W+exit(T=1)):
            let mut u_exit_oom = Vec::new();
            (a, nb) = (0, 0);
            push_bits(&mut u_exit_oom, &mut a, &mut nb, 0b00_0000_1111, 10);
            for _ in 0..128 {
                push_bits(&mut u_exit_oom, &mut a, &mut nb, 0b01, 2);
            }
            push_bits(&mut u_exit_oom, &mut a, &mut nb, 0b0_0000_0011, 9); // 1W exit T=1 (run #257)
            let u_exit_bytes = finish_bits(u_exit_oom, a, nb);
            let mut o_ce = o_cu;
            o_ce.max_cumulated_mem_alloc = Some(3072);
            expect_alloc_limit_dec(&CcittDecoder::new(o_ce).decode_with_filler(
                &u_exit_bytes,
                &mut out_300,
                &mut rec_fill,
            ));
            // Fax4 decode_uncompressed_into OOM on wht/blk toggle (`decode` without custom filler):
            for cap in [20u64, 48, 128] {
                let mut o_du = o_cu;
                o_du.max_single_mem_alloc = Some(1100);
                o_du.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_limit_dec(
                    &CcittDecoder::new(o_du).decode(&u_custom_bytes, &mut out_300),
                );
            }

            // Rle + Fax3 1D Lsb2Msb (`decode_1d_paint_fast_regs::<true, NoopChangeSink>` in --lib).
            for scheme in [CcittScheme::Rle, CcittScheme::Fax3] {
                let mut o_lsb = CcittOptions::new(scheme, 16, 2);
                o_lsb.fill_order = FillOrder::Lsb2Msb;
                let px_lsb = [0xFF, 0x00, 0xAA, 0x55];
                let enc_lsb = CcittEncoder::new(o_lsb).encode(&px_lsb).unwrap();
                let mut dec_lsb = [0u8; 4];
                CcittDecoder::new(o_lsb)
                    .decode(&enc_lsb, &mut dec_lsb)
                    .unwrap();
                assert_eq!(dec_lsb, px_lsb);
            }

            // Custom-filler `decode_with_filler` edge paths & OOM sweep (`build_ref_changes`,
            // `decode_2d_line` Pass/H/Uncomp/Eof/BadLine, `decode_1d_line` uncomp).
            let mut o_2dc = CcittOptions::new(CcittScheme::Fax4, width, 2);
            o_2dc.group4_options = Group4Options::UNCOMPRESSED;
            o_2dc.max_single_mem_alloc = Some(1100);
            for cap in [3072u64, 3076, 3088, 3200, 3500] {
                o_2dc.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_limit_dec(&CcittDecoder::new(o_2dc).decode_with_filler(
                    &f4_alt_enc,
                    &mut out_300,
                    &mut rec_fill,
                ));
            }
            // Custom-filler `decode_uncompressed_segment` BadLine/Eof/overflow in Fax3 1D & Fax4 2D:
            for bad_1d_c in [
                &[0xB0, 0x0F][..],
                &[0xB0, 0x0F, 0x00][..],
                &[0xB0, 0x0F, 0x00, 0x00][..],
                &[0xB0, 0x0F, 0x01][..],
                &[0xB0, 0x0F, 0x55, 0x00][..],
            ] {
                let mut o_bc1 = CcittOptions::new(CcittScheme::Fax3, 5, 1);
                o_bc1.fax_mode = FaxMode::NOEOL;
                o_bc1.group3_options = Group3Options::UNCOMPRESSED;
                assert!(
                    CcittDecoder::new(o_bc1)
                        .decode_with_filler(bad_1d_c, &mut [0u8; 1], &mut rec_fill)
                        .is_err()
                );
            }
            for bad_2d_c in [
                &[0x00, 0x00][..],
                &[0x03, 0xC0][..],
                &[0x03, 0xC0, 0x00][..],
                &[0x03, 0xD5, 0x40][..], // UncompressedExt (10b) + 1W+1B x3 (overflow > 5)
                &[0x01, 0xC0][..],
            ] {
                let mut o_bc = CcittOptions::new(CcittScheme::Fax4, 5, 1);
                o_bc.group4_options = Group4Options::UNCOMPRESSED;
                assert!(
                    CcittDecoder::new(o_bc)
                        .decode_with_filler(bad_2d_c, &mut [0u8; 1], &mut rec_fill)
                        .is_err()
                );
            }
            // Custom-filler `decode_2d_line` H(r1,r2) OOM across `decode_2d_line` & `build_ref_changes`:
            let mut p2_enc = Vec::new();
            (a, nb) = (0, 0);
            for _ in 0..140 {
                push_bits(&mut p2_enc, &mut a, &mut nb, 0b001, 3);
                push_bits(&mut p2_enc, &mut a, &mut nb, 0b00_0111, 6);
                push_bits(&mut p2_enc, &mut a, &mut nb, 0b010, 3);
            }
            let p2_bytes = finish_bits(p2_enc, a, nb);
            for cap in [3072u64, 3080, 3150, 3300, 3600] {
                let mut oc = CcittOptions::new(CcittScheme::Fax4, width, 2);
                oc.max_single_mem_alloc = Some(1100);
                oc.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_limit_dec(&CcittDecoder::new(oc).decode_with_filler(
                    &p2_bytes,
                    &mut out_300,
                    &mut rec_fill,
                ));
            }

            // 7. Width=32 Fax4 2-row OOM sweep hitting Row 1 TrackedChangeSink (`V0`, `Vr`, `Vl`, `H`,
            // `toggle`, `finish_sentinels`, `finish_partial`, `decode_uncompressed_into`).
            let px32_2r = [
                0xAA, 0x55, 0x00, 0xFF, // row 0: transitions ~18 + 3 = 21 u32s
                0xA8, 0x57, 0x3C, 0xFF, // row 1: Vr/Vl/Pass/H/V0
            ];
            let enc32_f4 = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 2))
                .encode(&px32_2r)
                .unwrap();
            let enc32_ok = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 2))
                .encode(&[0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55])
                .unwrap();
            let mut out32 = [0u8; 8];
            for cap in (16u64..=300).step_by(4) {
                let mut oc = CcittOptions::new(CcittScheme::Fax4, 32, 2);
                oc.max_cumulated_mem_alloc = Some(cap);
                if let Err(err) = CcittDecoder::new(oc).decode(&enc32_f4, &mut out32) {
                    expect_alloc_limit_dec(&Err::<(), _>(err));
                }
                if let Err(err) = CcittDecoder::new(oc).decode(&enc32_ok, &mut out32) {
                    expect_alloc_limit_dec(&Err::<(), _>(err));
                }
            }

            // 8. Custom-filler `decode_with_filler`: `build_ref_changes` OOM (`L870,876,878,2400,2579`),
            // RLE `decode_1d_line` OOM (`L2110`) + RLE custom-filler EOF/BadLine (`L2118, 2130`).
            let mut rle_alt = Vec::with_capacity(row_px_bytes);
            rle_alt.resize(row_px_bytes, 0xAA);
            rle_alt[37] = 0xAA & 0xF0;
            let enc_rle_300 = CcittEncoder::new(CcittOptions::new(CcittScheme::Rle, width, 1))
                .encode(&rle_alt)
                .unwrap();
            let mut o_rle_oom = CcittOptions::new(CcittScheme::Rle, width, 1);
            o_rle_oom.max_cumulated_mem_alloc = Some(1024);
            expect_alloc_limit_dec(&CcittDecoder::new(o_rle_oom).decode_with_filler(
                &enc_rle_300,
                &mut out_300[..row_px_bytes],
                &mut rec_fill,
            ));
            // 2-row Fax3 2D & Fax4 where row 0 has 260 runs (fits? grow `runs` during row 1 `build_ref_changes`):
            let mut f3_250 = vec![0xAAu8; 32]; // 256 pixels = 256 transitions
            f3_250.extend_from_slice(&[0u8; 6]); // + 48W
            let mut two_250 = f3_250.clone();
            two_250.extend_from_slice(&f3_250);
            for scheme in [CcittScheme::Fax3, CcittScheme::Fax4] {
                let mut o_brc = CcittOptions::new(scheme, width, 2);
                if scheme == CcittScheme::Fax3 {
                    o_brc.group3_options = Group3Options::ENCODING_2D;
                    o_brc.k_factor = 4;
                }
                let enc_b = CcittEncoder::new(o_brc).encode(&two_250).unwrap();
                for cap in [3072u64, 3076, 3080, 3088, 3100, 3200] {
                    o_brc.max_cumulated_mem_alloc = Some(cap);
                    if let Err(err) = CcittDecoder::new(o_brc).decode_with_filler(
                        &enc_b,
                        &mut out_300,
                        &mut rec_fill,
                    ) {
                        expect_alloc_limit_dec(&Err::<(), _>(err));
                    }
                }
            }
            // Rle custom filler Eof (`bits_before_row > 0` vs `== 0`) and `bad_advanced == true/false`:
            let mut o_r_cust = CcittOptions::new(CcittScheme::Rle, 8, 1);
            o_r_cust.tolerant_recovery = true;
            assert!(
                CcittDecoder::new(o_r_cust)
                    .decode_with_filler(&[0x00], &mut [0u8; 1], &mut rec_fill)
                    .is_ok()
            );
            assert!(
                CcittDecoder::new(o_r_cust)
                    .decode_with_filler(&[], &mut [0u8; 1], &mut rec_fill)
                    .is_err()
            );
            o_r_cust.rows = 2;
            let rep_ba_false = CcittDecoder::new(o_r_cust)
                .decode_with_filler(&[0x00, 0x40, 0x00, 0x00], &mut [0u8; 2], &mut rec_fill)
                .unwrap();
            assert!(rep_ba_false.bad_fax_lines > 0);
            let rep_ba_true = CcittDecoder::new(o_r_cust)
                .decode_with_filler(&[0b0011_0100, 0x00], &mut [0u8; 2], &mut rec_fill) // 11W > width 8 -> bad_advanced=true
                .unwrap();
            assert!(rep_ba_true.bad_fax_lines > 0);

            // 9. Close remaining OOM lines in `decode_1d_paint_fast_regs`, `decode_1d_paint_uncomp`,
            // `decode_2d_changes_and_paint_regs` (`V0`, `Vr`, `Pass`, `H`, `UncompExt`), `decode_1d_line`, `decode_2d_line`,
            // `decode_uncompressed_segment` (`blk` #258, `runs.push(0)` parity), and `L2449` consecutive bad lines.
            // (a) `decode_with_filler` Fax3 5-row consecutive bad lines `[bad, bad, good, bad, good]` (`L2449` false branch):
            let (mut b, mut acc, mut nbb) = (Vec::new(), 0u8, 0u8);
            for is_good in [false, false, true, false, true] {
                push_bits(&mut b, &mut acc, &mut nbb, 0x001, 12);
                if is_good {
                    push_bits(&mut b, &mut acc, &mut nbb, 0b10011, 5); // 8W
                } else {
                    push_bits(&mut b, &mut acc, &mut nbb, 0b0000_0000_0100, 12); // bad code
                }
            }
            let f3_5r = finish_bits(b, acc, nbb);
            let o_f3_5 = CcittOptions::new(CcittScheme::Fax3, 8, 5);
            let rep_5 = CcittDecoder::new(o_f3_5)
                .decode_with_filler(&f3_5r, &mut [0u8; 5], &mut rec_fill)
                .unwrap();
            assert_eq!(rep_5.bad_fax_lines, 3);
            assert_eq!(rep_5.consecutive_bad_fax_lines, 2);

            // (b) `decode_1d_paint_fast_regs` & `decode_1d_paint_uncomp` OOM sweep (`L958, 1054, 1098, 1128, 1152, 1166`):
            let mut o_u1d = CcittOptions::new(CcittScheme::Fax3, 32, 2);
            o_u1d.group3_options = Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED);
            let (mut bu, mut au, mut nbu) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut bu, &mut au, &mut nbu, 0x001, 12);
            push_bits(&mut bu, &mut au, &mut nbu, 1, 1);
            push_bits(&mut bu, &mut au, &mut nbu, 0b0000_0000_1111, 12);
            for _ in 0..7 {
                push_bits(&mut bu, &mut au, &mut nbu, 0b01, 2); // 14px (13 transitions)
            }
            push_bits(&mut bu, &mut au, &mut nbu, 0b0000_0011, 8); // exit T=1 -> black
            push_bits(&mut bu, &mut au, &mut nbu, 0b00_0101, 6); // 8B -> cur_x=22
            push_bits(&mut bu, &mut au, &mut nbu, 0b0_0111, 5); // 10W -> cur_x=32 (14 transitions)
            push_bits(&mut bu, &mut au, &mut nbu, 0x001, 12); // Row 1 EOL
            push_bits(&mut bu, &mut au, &mut nbu, 0, 1); // 2D tag
            push_bits(&mut bu, &mut au, &mut nbu, 0x7FFF, 15); // 15 x V0 (`1`) -> matches Row 0!
            let f3_u_key = finish_bits(bu, au, nbu);
            CcittDecoder::new(o_u1d)
                .decode(&f3_u_key, &mut [0u8; 8])
                .unwrap();
            // Also encode a 1D-fast key row `[0xF0, 0x00, 0x00, 0x00]` and partial EOF key row:
            let mut o_fast32 = CcittOptions::new(CcittScheme::Fax3, 32, 2);
            o_fast32.group3_options = Group3Options::ENCODING_2D;
            let enc_f32 = CcittEncoder::new(o_fast32)
                .encode(&[0xF0, 0x00, 0x00, 0x00, 0xF0, 0x00, 0x00, 0x00])
                .unwrap();
            let enc_f32_trunc = &enc_f32[..3];
            let mut saw_trunc_oom = false;
            for cap in (16u64..=200).step_by(4) {
                o_u1d.max_cumulated_mem_alloc = Some(cap);
                if let Err(err) = CcittDecoder::new(o_u1d).decode(&f3_u_key, &mut [0u8; 8]) {
                    expect_alloc_limit_dec(&Err::<(), _>(err));
                }
                o_fast32.max_cumulated_mem_alloc = Some(cap);
                if let Err(err) = CcittDecoder::new(o_fast32).decode(&enc_f32, &mut [0u8; 8]) {
                    expect_alloc_limit_dec(&Err::<(), _>(err));
                }
                expect_alloc_or_codec(
                    &CcittDecoder::new(o_fast32).decode(enc_f32_trunc, &mut [0u8; 8]),
                    &mut saw_trunc_oom,
                );
            }
            assert!(saw_trunc_oom);
            // `decode_1d_paint_fast_regs` `b_run` / `w_run` zero-run skip branch (`2W+2B+0W+2B+2W` = 8px):
            let (mut b08, mut a08, mut n08) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b08, &mut a08, &mut n08, 0x001, 12);
            push_bits(&mut b08, &mut a08, &mut n08, 1, 1);
            push_bits(&mut b08, &mut a08, &mut n08, 0b0111, 4); // 2W
            push_bits(&mut b08, &mut a08, &mut n08, 0b11, 2); // 2B
            push_bits(&mut b08, &mut a08, &mut n08, 0b0011_0101, 8); // 0W
            push_bits(&mut b08, &mut a08, &mut n08, 0b11, 2); // 2B (b_run skips push_unique!)
            push_bits(&mut b08, &mut a08, &mut n08, 0b0111, 4); // 2W (sum=8)
            push_bits(&mut b08, &mut a08, &mut n08, 0x001, 12);
            push_bits(&mut b08, &mut a08, &mut n08, 0, 1);
            push_bits(&mut b08, &mut a08, &mut n08, 0b1111, 4); // 4x V0 -> Row 1 = Row 0!
            let f3_0w_bytes = finish_bits(b08, a08, n08);
            let mut o_0w = CcittOptions::new(CcittScheme::Fax3, 8, 2);
            o_0w.group3_options = Group3Options::ENCODING_2D;
            o_0w.max_cumulated_mem_alloc = Some(4096);
            let mut out_0w = [0u8; 2];
            CcittDecoder::new(o_0w)
                .decode(&f3_0w_bytes, &mut out_0w)
                .unwrap();
            assert_eq!(out_0w, [0x3C, 0x3C]);

            // `init_fast_changes` Tracked `ref_vec` & `cur_vec` reuse OOM (`L1692`, `L1696`) & `prev_good_res` OOM (`L2069`):
            let mut st_big = CcittDecodeState::new();
            let px1024 = vec![0xAAu8; (1024 / 8) * 2];
            let enc1024 = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 1024, 2))
                .encode(&px1024)
                .unwrap();
            CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 1024, 2))
                .decode_tracked_with_state(&enc1024, &mut vec![0u8; 256], None, &mut st_big)
                .unwrap();
            let mut o_re_oom = CcittOptions::new(CcittScheme::Fax4, 16, 2);
            o_re_oom.max_single_mem_alloc = Some(16);
            expect_alloc_limit_dec(&CcittDecoder::new(o_re_oom).decode_tracked_with_state(
                &[0xC0],
                &mut [0u8; 4],
                None,
                &mut st_big,
            ));
            // Decode capped 2-row `width=256` where Row 0 grows `cur` (`64`), Row 1 stays `<= cap(ref)` (`3..8`),
            // leaving `state.ref_changes.cap < 16` (`<= 64B`) and `state.cur_changes.cap == 64` (`256B`) -> OOMs at `L1696`!
            let mut st_cur = CcittDecodeState::new();
            let mut px256_2 = [0u8; 64];
            px256_2[0] = 0x0F;
            let enc256_2 = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 256, 2))
                .encode(&px256_2)
                .unwrap();
            let mut o_seed = CcittOptions::new(CcittScheme::Fax4, 256, 2);
            o_seed.max_cumulated_mem_alloc = Some(100_000);
            CcittDecoder::new(o_seed)
                .decode_tracked_with_state(&enc256_2, &mut [0u8; 64], None, &mut st_cur)
                .unwrap();
            let mut o_cur_oom = CcittOptions::new(CcittScheme::Fax4, 256, 2);
            o_cur_oom.max_single_mem_alloc = Some(128);
            expect_alloc_limit_dec(&CcittDecoder::new(o_cur_oom).decode_tracked_with_state(
                &[0xC0],
                &mut [0u8; 64],
                None,
                &mut st_cur,
            ));
            let mut o_pg_oom = CcittOptions::new(CcittScheme::Fax3, 1024, 1);
            o_pg_oom.regenerate_bad_lines = true;
            o_pg_oom.max_single_mem_alloc = Some(16);
            expect_alloc_limit_dec(
                &CcittDecoder::new(o_pg_oom).decode(&[0x00, 0x10], &mut [0u8; 128]),
            );
            // Custom-filler `decode_1d_line` UNCOMPRESSED (`L926`):
            o_u1d.width = 300;
            o_u1d.max_cumulated_mem_alloc = Some(3072);
            let mut c_u1d = Vec::new();
            let (mut cu, mut cau, mut cnb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut cu, &mut cau, &mut cnb, 0x001, 12);
            push_bits(&mut cu, &mut cau, &mut cnb, 1, 1);
            push_bits(&mut cu, &mut cau, &mut cnb, 0b0000_0000_1111, 12);
            for _ in 0..140 {
                push_bits(&mut cu, &mut cau, &mut cnb, 0b01, 2);
            }
            c_u1d.extend(finish_bits(cu, cau, cnb));
            expect_alloc_limit_dec(&CcittDecoder::new(o_u1d).decode_with_filler(
                &c_u1d,
                &mut out_300,
                &mut rec_fill,
            ));

            // (c) Width=256 Fax4 2-row deterministic OOM at element #65 (`65 * 4 = 260B > 256`):
            // covers `Vr push_unique` (`L1517`), `Vr finish_sentinels` (`L1513`), `Pass finish_sentinels` (`L1539`),
            // `decode_uncompressed_into` exit `toggle` (`L834`), plus consecutive-black uncompressed (`L826`).
            let mut out256 = [0u8; 64];
            // Build raw Row 0 (`H(128W,1B) + V0(256)`), then Row 1 = 32*H(1W,1B) (64 changes) + Vr1 (`011` at b1=128 -> a1=129)
            let (mut b256, mut a256, mut nb256) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b256, &mut a256, &mut nb256, 0b001, 3);
            push_bits(&mut b256, &mut a256, &mut nb256, 0b1_0010, 5); // 128W
            push_bits(&mut b256, &mut a256, &mut nb256, 0b0011_0101, 8); // 0W
            push_bits(&mut b256, &mut a256, &mut nb256, 0b010, 3); // 1B
            push_bits(&mut b256, &mut a256, &mut nb256, 0b1, 1); // V0 (x=256)
            for _ in 0..32 {
                push_bits(&mut b256, &mut a256, &mut nb256, 0b001, 3);
                push_bits(&mut b256, &mut a256, &mut nb256, 0b00_0111, 6);
                push_bits(&mut b256, &mut a256, &mut nb256, 0b010, 3);
            }
            push_bits(&mut b256, &mut a256, &mut nb256, 0b011, 3); // Vr1 (65th change -> L1517 OOM)
            let f4_vr_push = finish_bits(b256, a256, nb256);

            let (mut b256_e, mut a256_e, mut nb256_e) = (Vec::new(), 0u8, 0u8);
            // Row 0: H(255W = 192+63, 1B) => ref=[255, 256, 256, 256]
            push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b001, 3);
            push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b01_0111, 6); // 192W
            push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b0011_0100, 8); // 63W
            push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b010, 3); // 1B -> 256
            for _ in 0..31 {
                push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b001, 3);
                push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b00_0111, 6);
                push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b010, 3); // 62 changes, x=62
            }
            let (mut b256_vr_end, mut a_ve, mut nb_ve) = (b256_e.clone(), a256_e, nb256_e);
            push_bits(&mut b256_vr_end, &mut a_ve, &mut nb_ve, 0b011, 3); // Vr1 -> a1=256 (L1513 OOM)
            let f4_vr_end = finish_bits(b256_vr_end, a_ve, nb_ve);
            push_bits(&mut b256_e, &mut a256_e, &mut nb256_e, 0b0001, 4); // Pass -> b2=256 (L1539 OOM)
            let f4_pass_end = finish_bits(b256_e, a256_e, nb256_e);

            let (mut b256_u, mut a256_u, mut nb256_u) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b1, 1); // Row 0 all-white
            let (mut b256_u_ok, mut a_uo, mut nb_uo) = (b256_u.clone(), a256_u, nb256_u);
            for _ in 0..32 {
                push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b001, 3);
                push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b00_0111, 6);
                push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b010, 3); // 64 changes
            }
            push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b00_0000_1111, 10);
            push_bits(&mut b256_u, &mut a256_u, &mut nb256_u, 0b0000_0011, 8); // exit T=1 -> L834 OOM
            let f4_u_toggle = finish_bits(b256_u, a256_u, nb256_u);

            push_bits(&mut b256_u_ok, &mut a_uo, &mut nb_uo, 0b00_0000_1111, 10);
            push_bits(&mut b256_u_ok, &mut a_uo, &mut nb_uo, 0b1, 1); // 0W+1B -> black next
            push_bits(&mut b256_u_ok, &mut a_uo, &mut nb_uo, 0b1, 1); // 0W+1B while black (`L826`)!
            push_bits(&mut b256_u_ok, &mut a_uo, &mut nb_uo, 0b0000_0010, 8); // exit T=0
            push_bits(&mut b256_u_ok, &mut a_uo, &mut nb_uo, 0b1, 1); // V0 to 256
            let f4_u_consec_blk = finish_bits(b256_u_ok, a_uo, nb_uo);

            let mut o256_ok = CcittOptions::new(CcittScheme::Fax4, 256, 2);
            o256_ok.group4_options = Group4Options::UNCOMPRESSED;
            CcittDecoder::new(o256_ok)
                .decode(&f4_u_consec_blk, &mut out256)
                .unwrap();
            assert_eq!(out256[32], 0xC0);

            for bytes in [
                &f4_vr_push[..],
                &f4_vr_end[..],
                &f4_pass_end[..],
                &f4_u_toggle[..],
            ] {
                let mut o256 = CcittOptions::new(CcittScheme::Fax4, 256, 2);
                o256.group4_options = Group4Options::UNCOMPRESSED;
                o256.max_single_mem_alloc = Some(256);
                expect_alloc_limit_dec(&CcittDecoder::new(o256).decode(bytes, &mut out256));
            }
            // Keep truncated uncomp OOM coverage (`L1436`):
            let (mut b4u, mut a4u, mut nb4u) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut b4u, &mut a4u, &mut nb4u, 0b1, 1);
            push_bits(&mut b4u, &mut a4u, &mut nb4u, 0b00_0000_1111, 10);
            push_bits(&mut b4u, &mut a4u, &mut nb4u, 0b0101, 4);
            let f4u_2r_eof = finish_bits(b4u, a4u, nb4u);
            let mut saw_f4u_eof_oom = false;
            for cap in (16u64..=200).step_by(4) {
                let mut o4 = CcittOptions::new(CcittScheme::Fax4, 32, 2);
                o4.group4_options = Group4Options::UNCOMPRESSED;
                o4.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_or_codec(
                    &CcittDecoder::new(o4).decode(&f4u_2r_eof, &mut out32),
                    &mut saw_f4u_eof_oom,
                );
            }
            assert!(saw_f4u_eof_oom);

            // (d) `decode_2d_line` `flush_accum_run` OOM across ALL `Pass` exit paths (`L1247..1357`)
            // + `build_ref_changes` (`L870, 876`). Row 0 has EXACTLY 256 runs (0 grows in Row 0)!
            let (mut r_base, mut rb_a, mut rb_nb) = (Vec::new(), 0u8, 0u8);
            for _ in 0..124 {
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b00_0111, 6);
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b010, 3); // 248px (248 runs)
            }
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b1000, 4); // 3W
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b10, 2); // 3B -> 254 (250 runs)
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b1000, 4); // 3W
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b010, 3); // 1B -> 258 (252 runs)
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b00_0111, 6); // 1W
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b010, 3); // 1B -> 260 (254 runs)
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b00_0111, 6); // 1W -> 261
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b0000_1101_0111, 12); // 39B -> 300 (256 runs!)
            // Row 1 starts with 128 x H(1W, 1B) (256 runs, x=256!) + Pass (`b1=257, b2=258`, accum_run=2, runs.len()==256):
            for _ in 0..128 {
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b001, 3);
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b00_0111, 6);
                push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b010, 3); // 256 runs
            }
            push_bits(&mut r_base, &mut rb_a, &mut rb_nb, 0b0001, 4); // Pass (`b2=258`, accum_run=2, runs.len()==256)
            for (suffix_bits, suffix_len) in [
                (0u32, 0u8),          // L1254 Eof (`avail == 0`)
                (0b00, 2),            // L1259 truncated bits > avail
                (0b1, 1),             // L1288 V0 push_run_preserving_parity
                (0x1004, 15),         // L1308 H r1 err
                (0x08_E004, 21),      // L1319 H r2 err
                (0b00_0000_1111, 10), // L1337 UncompressedExt
                (0b0_0000_0100, 9),   // L1357 Extension Invalid
                (0b000_0010, 7),      // L1283 Vl3 -> a1 = 259-3 = 256 < 258 (BadLine!)
            ] {
                let (mut sb, mut sa, mut snb) = (r_base.clone(), rb_a, rb_nb);
                if suffix_len > 0 {
                    push_bits(&mut sb, &mut sa, &mut snb, suffix_bits, suffix_len);
                }
                let sbytes = finish_bits(sb, sa, snb);
                let mut o2d = CcittOptions::new(CcittScheme::Fax4, width, 2);
                o2d.group4_options = Group4Options::UNCOMPRESSED;
                o2d.max_single_mem_alloc = Some(1300);
                let mut saw_sbytes_oom = false;
                for cap in (3256u64..=3500).step_by(12) {
                    o2d.max_cumulated_mem_alloc = Some(cap);
                    expect_alloc_or_codec(
                        &CcittDecoder::new(o2d).decode_with_filler(
                            &sbytes,
                            &mut out_300,
                            &mut rec_fill,
                        ),
                        &mut saw_sbytes_oom,
                    );
                }
                assert!(saw_sbytes_oom);
            }
            // Pass reaching `cur_x >= width` (`L1247`): Pass*2 from `a0=258` reaches `300`:
            let (mut sb, mut sa, mut snb) = (r_base, rb_a, rb_nb);
            for _ in 0..2 {
                push_bits(&mut sb, &mut sa, &mut snb, 0b0001, 4);
            }
            let sbytes_end = finish_bits(sb, sa, snb);
            let mut o2d_end = CcittOptions::new(CcittScheme::Fax4, width, 2);
            o2d_end.max_single_mem_alloc = Some(1300);
            let mut saw_end_oom = false;
            for cap in (3256u64..=3500).step_by(12) {
                o2d_end.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_or_codec(
                    &CcittDecoder::new(o2d_end).decode_with_filler(
                        &sbytes_end,
                        &mut out_300,
                        &mut rec_fill,
                    ),
                    &mut saw_end_oom,
                );
            }
            assert!(saw_end_oom);
            // `build_ref_changes` `L870`: Row 0 has 257 runs (`128*(1W+1B)` + `V0` `44W`), Row 1 = `V0`:
            let (mut br0, mut ba0, mut bnb0) = (Vec::new(), 0u8, 0u8);
            for _ in 0..128 {
                push_bits(&mut br0, &mut ba0, &mut bnb0, 0b001, 3);
                push_bits(&mut br0, &mut ba0, &mut bnb0, 0b00_0111, 6);
                push_bits(&mut br0, &mut ba0, &mut bnb0, 0b010, 3); // 256px
            }
            push_bits(&mut br0, &mut ba0, &mut bnb0, 0b1, 1); // 44W -> 300 (257 runs!)
            push_bits(&mut br0, &mut ba0, &mut bnb0, 0b1, 1); // Row 1 V0
            let br0_bytes = finish_bits(br0, ba0, bnb0);
            let mut saw_brc_870 = false;
            for cap in (3256u64..=3500).step_by(12) {
                let mut o_brc = CcittOptions::new(CcittScheme::Fax4, width, 2);
                o_brc.max_single_mem_alloc = Some(1300);
                o_brc.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_or_codec(
                    &CcittDecoder::new(o_brc).decode_with_filler(
                        &br0_bytes,
                        &mut out_300,
                        &mut rec_fill,
                    ),
                    &mut saw_brc_870,
                );
            }
            assert!(saw_brc_870);
            // `build_ref_changes` `L876`: Fax3 2D Row 0 BadLine with 256 runs ending black (`pos=256 < 300`), Row 1 2D:
            let (mut br3, mut ba3, mut bnb3) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut br3, &mut ba3, &mut bnb3, 0x001, 12);
            push_bits(&mut br3, &mut ba3, &mut bnb3, 1, 1); // Row 0 tag=1D
            for _ in 0..128 {
                push_bits(&mut br3, &mut ba3, &mut bnb3, 0b00_0111, 6);
                push_bits(&mut br3, &mut ba3, &mut bnb3, 0b010, 3);
            }
            push_bits(&mut br3, &mut ba3, &mut bnb3, 0x001, 12); // EOL triggers BadLine at x=256
            push_bits(&mut br3, &mut ba3, &mut bnb3, 0, 1); // Row 1 tag=2D
            push_bits(&mut br3, &mut ba3, &mut bnb3, 1, 1); // V0
            let br3_bytes = finish_bits(br3, ba3, bnb3);
            let mut saw_brc_876 = false;
            for cap in (3072u64..=3320).step_by(8) {
                let mut o_b3 = CcittOptions::new(CcittScheme::Fax3, width, 2);
                o_b3.group3_options = Group3Options::ENCODING_2D;
                o_b3.tolerant_recovery = true;
                o_b3.max_single_mem_alloc = Some(1300);
                o_b3.max_cumulated_mem_alloc = Some(cap);
                expect_alloc_or_codec(
                    &CcittDecoder::new(o_b3).decode_with_filler(
                        &br3_bytes,
                        &mut out_300,
                        &mut rec_fill,
                    ),
                    &mut saw_brc_876,
                );
            }
            assert!(saw_brc_876);
            // `decode_uncompressed_segment` `blk` #258 (`L767`) & `runs.push(0)` parity on exit (`L778`):
            let (mut ub, mut ua, mut unb) = (Vec::new(), 0u8, 0u8);
            push_bits(&mut ub, &mut ua, &mut unb, 0b00_0000_1111, 10);
            for _ in 0..128 {
                push_bits(&mut ub, &mut ua, &mut unb, 0b01, 2); // 256 runs
            }
            let (mut ub_ex, mut uex_a, mut uex_nb) = (ub.clone(), ua, unb);
            push_bits(&mut ub_ex, &mut uex_a, &mut uex_nb, 0b0000_0011, 8); // 0W exit T=1 at run boundary 256
            let ub_ex_bytes = finish_bits(ub_ex, uex_a, uex_nb);
            push_bits(&mut ub, &mut ua, &mut unb, 0b00_0001, 6); // 5W+0B -> run #257 (white)
            push_bits(&mut ub, &mut ua, &mut unb, 0b1, 1); // 0W+1B -> run #258 (black, L767!)
            let ub_bytes = finish_bits(ub, ua, unb);
            let mut saw_ub_oom = false;
            for bytes in [&ub_bytes[..], &ub_ex_bytes[..]] {
                for cap in [3072u64, 3076, 3080, 3084] {
                    let mut o_u = CcittOptions::new(CcittScheme::Fax4, width, 2);
                    o_u.group4_options = Group4Options::UNCOMPRESSED;
                    o_u.max_single_mem_alloc = Some(1100);
                    o_u.max_cumulated_mem_alloc = Some(cap);
                    expect_alloc_or_codec(
                        &CcittDecoder::new(o_u).decode_with_filler(
                            bytes,
                            &mut out_300,
                            &mut rec_fill,
                        ),
                        &mut saw_ub_oom,
                    );
                }
            }
            assert!(saw_ub_oom);
        }
    }
}
