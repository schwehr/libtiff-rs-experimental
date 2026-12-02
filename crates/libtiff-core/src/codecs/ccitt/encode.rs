// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! CCITT Fax (`RLE`, `RLEW`, `Group 3`, `Group 4`) encoder.

use std::sync::Arc;

use crate::codec_bridge::{OutputBudgetGuard, TrackedSlot};
use crate::common::{AllocTracker, FillOrder, OpenOptions, Result, TiffError};

use super::tables::{
    BLACK_MAKEUP, BLACK_TERM, EOL_CODE, EXT_MAKEUP, HuffCode, WHITE_MAKEUP, WHITE_TERM,
};
use super::{CcittOptions, CcittScheme, FaxMode, Group3Options};

struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    guard: OutputBudgetGuard,
    bit_buf: u64,
    bits_in_buf: u8,
    total_bits: usize,
    lsb_first: bool,
}

impl<'a> BitWriter<'a> {
    fn new(
        out: &'a mut Vec<u8>,
        guard: OutputBudgetGuard,
        capacity_hint: usize,
        fill_order: FillOrder,
    ) -> Result<Self> {
        let mut bw = Self {
            out,
            guard,
            bit_buf: 0,
            bits_in_buf: 0,
            total_bits: 0,
            lsb_first: fill_order == FillOrder::Lsb2Msb,
        };
        if capacity_hint > 0 {
            bw.ensure_out_room(capacity_hint)?;
        }
        Ok(bw)
    }

    #[inline]
    fn ensure_out_room(&mut self, additional: usize) -> Result<()> {
        if self.out.capacity() - self.out.len() >= additional {
            return Ok(());
        }
        self.grow_out(additional)
    }

    #[cold]
    fn grow_out(&mut self, additional: usize) -> Result<()> {
        self.guard.ensure_capacity(self.out, additional)
    }

    #[inline]
    fn flush_full_bytes(&mut self) -> Result<()> {
        let needed_bytes = usize::from(self.bits_in_buf >> 3);
        if needed_bytes == 0 {
            return Ok(());
        }
        self.ensure_out_room(needed_bytes)?;
        if self.bits_in_buf >= 32 {
            let mut w = (self.bit_buf >> 32) as u32;
            if self.lsb_first {
                w = w.reverse_bits().swap_bytes();
            }
            self.out.extend_from_slice(&w.to_be_bytes());
            self.bit_buf <<= 32;
            self.bits_in_buf -= 32;
        }
        while self.bits_in_buf >= 8 {
            let mut b = (self.bit_buf >> 56) as u8;
            if self.lsb_first {
                b = b.reverse_bits();
            }
            self.out.push(b);
            self.bit_buf <<= 8;
            self.bits_in_buf -= 8;
        }
        Ok(())
    }

    #[inline]
    fn push_bits_no_flush(&mut self, code: u16, len: u8) {
        debug_assert!(len <= 16 && self.bits_in_buf + len <= 64);
        let masked = u64::from(code) & ((1u64 << len) - 1);
        self.bit_buf |= masked << (64 - self.bits_in_buf - len);
        self.bits_in_buf += len;
        self.total_bits += usize::from(len);
    }

    #[inline]
    fn write_bits(&mut self, code: u16, len: u8) -> Result<()> {
        self.push_bits_no_flush(code, len);
        if self.bits_in_buf >= 32 {
            self.flush_full_bytes()?;
        }
        Ok(())
    }

    #[inline]
    fn write_code(&mut self, hc: HuffCode) -> Result<()> {
        self.write_bits(hc.code, hc.len)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn write_all_ones(&mut self, mut count: usize) -> Result<()> {
        self.flush_full_bytes()?;
        if self.bits_in_buf > 0 {
            let fill = usize::from(8 - self.bits_in_buf);
            if count < fill {
                self.push_bits_no_flush((1u16 << count) - 1, count as u8);
                return Ok(());
            }
            self.push_bits_no_flush((1u16 << fill) - 1, fill as u8);
            self.flush_full_bytes()?;
            count -= fill;
        }
        let full_bytes = count / 8;
        if full_bytes > 0 {
            self.ensure_out_room(full_bytes)?;
            while count >= 64 {
                self.out.extend_from_slice(&[0xFF; 8]);
                self.total_bits += 64;
                count -= 64;
            }
            while count >= 8 {
                self.out.push(0xFF);
                self.total_bits += 8;
                count -= 8;
            }
        }
        if count > 0 {
            self.push_bits_no_flush((1u16 << count) - 1, count as u8);
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn write_eol(&mut self, fill_bits: bool) -> Result<()> {
        if fill_bits {
            // Pad with 0s so that the 12-bit EOL ends exactly on an 8-bit byte boundary.
            let pad = (8 - ((self.total_bits + 12) & 7)) & 7;
            if pad > 0 {
                self.write_bits(0, pad as u8)?;
            }
        }
        self.write_code(EOL_CODE)
    }

    #[inline]
    fn flush_one_byte_pad(&mut self) -> Result<()> {
        // Mirrors C libtiff `Fax3FlushBits`, flushing the partial (or `0x00`) byte accumulator.
        self.ensure_out_room(1)?;
        let mut b = (self.bit_buf >> 56) as u8;
        if self.lsb_first {
            b = b.reverse_bits();
        }
        self.out.push(b);
        self.total_bits += usize::from(8 - self.bits_in_buf);
        self.bit_buf = 0;
        self.bits_in_buf = 0;
        Ok(())
    }

    #[inline]
    fn align_byte(&mut self) -> Result<()> {
        self.flush_full_bytes()?;
        if self.bits_in_buf > 0 {
            self.flush_one_byte_pad()?;
        }
        Ok(())
    }

    #[inline]
    fn flush_partial_or_zero_byte(&mut self) -> Result<()> {
        self.flush_full_bytes()?;
        self.flush_one_byte_pad()
    }

    #[inline]
    fn align_word(&mut self) -> Result<()> {
        self.align_byte()?;
        if (self.out.len() & 1) != 0 {
            self.ensure_out_room(1)?;
            self.out.push(0);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.align_byte()
    }
}

#[inline]
fn encode_run(bw: &mut BitWriter<'_>, black: bool, mut run: u32) -> Result<()> {
    while run >= 2560 {
        bw.write_code(EXT_MAKEUP[12])?;
        run -= 2560;
    }
    if run >= 1792 {
        let idx = ((run - 1792) / 64) as usize;
        bw.write_code(EXT_MAKEUP[idx])?;
        run &= 63;
    } else if run >= 64 {
        let idx = ((run / 64) - 1) as usize;
        let table = if black { &BLACK_MAKEUP } else { &WHITE_MAKEUP };
        bw.write_code(table[idx])?;
        run &= 63;
    }
    let term = if black { &BLACK_TERM } else { &WHITE_TERM };
    bw.write_code(term[run as usize])
}

#[inline]
fn ensure_u32_room(
    buf: &mut Vec<u32>,
    slot: &mut TrackedSlot,
    tracker: &Arc<AllocTracker>,
    extra: usize,
) -> Result<()> {
    if buf.capacity() - buf.len() >= extra {
        return Ok(());
    }
    grow_u32_buf(buf, slot, tracker, extra)
}

#[cold]
fn grow_u32_buf(
    buf: &mut Vec<u32>,
    slot: &mut TrackedSlot,
    tracker: &Arc<AllocTracker>,
    extra: usize,
) -> Result<()> {
    let needed_len = buf
        .len()
        .checked_add(extra)
        .ok_or(TiffError::Overflow("CCITT change buffer overflow"))?;
    let doubled = buf.capacity().saturating_mul(2).max(needed_len).max(64);
    let doubled_bytes = (doubled as u64).saturating_mul(size_of::<u32>() as u64);
    let cur_bytes = (buf.capacity() as u64).saturating_mul(size_of::<u32>() as u64);
    let target_len = if !tracker.is_capped()
        || (tracker.check_single(doubled_bytes).is_ok()
            && tracker
                .remaining_cumulated()
                .is_none_or(|rem| doubled_bytes <= cur_bytes.saturating_add(rem)))
    {
        doubled
    } else {
        needed_len
    };
    slot.reserve_vec_for_len(tracker, buf, target_len)
}

/// Streams alternating `[white, black, ...]` run lengths directly into `bw`
/// with zero intermediate heap allocations.
#[allow(clippy::cast_possible_truncation)]
fn encode_1d_row_streaming(bw: &mut BitWriter<'_>, row: &[u8], width: u32) -> Result<()> {
    let mut x = 0u32;
    let mut black = false;
    let mut cur_run = 0u32;
    let width_usize = width as usize;
    let mut byte_idx = 0usize;

    while byte_idx + 8 <= row.len() && width_usize.saturating_sub(x as usize) >= 64 {
        let mut word = u64::from_be_bytes([
            row[byte_idx],
            row[byte_idx + 1],
            row[byte_idx + 2],
            row[byte_idx + 3],
            row[byte_idx + 4],
            row[byte_idx + 5],
            row[byte_idx + 6],
            row[byte_idx + 7],
        ]);
        let fast_val = if black { u64::MAX } else { 0 };
        if word == fast_val {
            cur_run += 64;
            x += 64;
            byte_idx += 8;
            continue;
        }
        let mut rem_bits = 64u32;
        while rem_bits > 0 {
            let span = if black {
                word.leading_ones().min(rem_bits)
            } else {
                word.leading_zeros().min(rem_bits)
            };
            cur_run += span;
            x += span;
            rem_bits -= span;
            if rem_bits > 0 {
                word <<= span;
                encode_run(bw, black, cur_run)?;
                cur_run = 0;
                black = !black;
            }
        }
        byte_idx += 8;
    }

    while (x as usize) < width_usize {
        let mut b = row[byte_idx];
        let mut rem_bits = (width_usize - (x as usize)).min(8) as u32;
        while rem_bits > 0 {
            let span = if black {
                b.leading_ones().min(rem_bits)
            } else {
                b.leading_zeros().min(rem_bits)
            };
            cur_run += span;
            x += span;
            rem_bits -= span;
            if rem_bits > 0 {
                b <<= span;
                encode_run(bw, black, cur_run)?;
                cur_run = 0;
                black = !black;
            }
        }
        byte_idx += 1;
    }

    encode_run(bw, black, cur_run)
}

/// Extracts transition positions `[x0, ..., width, width, width]` from an MSB-first
/// 1-bit scanline under `tracker` bounds.
#[allow(clippy::cast_possible_truncation)]
fn extract_row_changes_tracked(
    row: &[u8],
    width: u32,
    changes: &mut Vec<u32>,
    slot: &mut TrackedSlot,
    tracker: &Arc<AllocTracker>,
) -> Result<()> {
    changes.clear();
    let mut x = 0u32;
    let mut black = false;
    let width_usize = width as usize;
    let mut byte_idx = 0usize;

    // Fast 64-bit word scan over full 8-byte blocks.
    while byte_idx + 8 <= row.len() && width_usize.saturating_sub(x as usize) >= 64 {
        let mut word = u64::from_be_bytes([
            row[byte_idx],
            row[byte_idx + 1],
            row[byte_idx + 2],
            row[byte_idx + 3],
            row[byte_idx + 4],
            row[byte_idx + 5],
            row[byte_idx + 6],
            row[byte_idx + 7],
        ]);
        let fast_val = if black { u64::MAX } else { 0 };
        if word == fast_val {
            x += 64;
            byte_idx += 8;
            continue;
        }
        ensure_u32_room(changes, slot, tracker, 64)?;
        let mut rem_bits = 64u32;
        while rem_bits > 0 {
            let span = if black {
                word.leading_ones().min(rem_bits)
            } else {
                word.leading_zeros().min(rem_bits)
            };
            x += span;
            rem_bits -= span;
            if rem_bits > 0 {
                word <<= span;
                changes.push(x);
                black = !black;
            }
        }
        byte_idx += 8;
    }

    // Remaining whole and partial tail bytes up to `width`.
    while (x as usize) < width_usize {
        ensure_u32_room(changes, slot, tracker, 11)?;
        let mut b = row[byte_idx];
        let mut rem_bits = (width_usize - (x as usize)).min(8) as u32;
        while rem_bits > 0 {
            let span = if black {
                b.leading_ones().min(rem_bits)
            } else {
                b.leading_zeros().min(rem_bits)
            };
            x += span;
            rem_bits -= span;
            if rem_bits > 0 {
                b <<= span;
                changes.push(x);
                black = !black;
            }
        }
        byte_idx += 1;
    }

    ensure_u32_room(changes, slot, tracker, 3)?;
    changes.push(width);
    changes.push(width);
    changes.push(width);
    Ok(())
}

#[inline]
fn find_next_ref_b1_b2(
    ref_changes: &[u32],
    cursor: &mut usize,
    a0: u32,
    a0_neg1: bool,
    cur_color: bool,
) -> (u32, u32) {
    // Rewind if a prior negative-offset Vertical code (`VL(-1..-3)`) left
    // `ref_cursor` past elements that are still to the right of `a0`.
    while *cursor > 0 && (a0_neg1 || ref_changes[*cursor - 1] > a0) {
        *cursor -= 1;
    }
    while *cursor < ref_changes.len() - 2 {
        let pos = ref_changes[*cursor];
        let right = a0_neg1 || pos > a0;
        let color_match = (*cursor & 1) == usize::from(cur_color);
        if right && color_match {
            break;
        }
        *cursor += 1;
    }
    (ref_changes[*cursor], ref_changes[*cursor + 1])
}

#[inline]
fn find_next_cur_a1_a2(
    cur_changes: &[u32],
    cursor: &mut usize,
    a0: u32,
    a0_neg1: bool,
    cur_color: bool,
) -> (u32, u32) {
    while *cursor < cur_changes.len() - 2 {
        let pos = cur_changes[*cursor];
        let right = a0_neg1 || pos > a0;
        let color_match = (*cursor & 1) == usize::from(cur_color);
        if right && color_match {
            break;
        }
        *cursor += 1;
    }
    (cur_changes[*cursor], cur_changes[*cursor + 1])
}

fn encode_2d_row(
    bw: &mut BitWriter<'_>,
    width: u32,
    ref_changes: &[u32],
    cur_changes: &[u32],
) -> Result<()> {
    let mut a0 = 0u32;
    let mut a0_neg1 = true;
    let mut cur_color = false;
    let mut ref_cursor = 0usize;
    let mut cur_cursor = 0usize;

    loop {
        let start_x = if a0_neg1 { 0 } else { a0 };
        if start_x >= width {
            break;
        }
        let (a1, a2) = find_next_cur_a1_a2(cur_changes, &mut cur_cursor, a0, a0_neg1, cur_color);
        let (b1, b2) = find_next_ref_b1_b2(ref_changes, &mut ref_cursor, a0, a0_neg1, cur_color);

        if b2 < a1 {
            // Pass mode: `0001`
            bw.write_bits(0b0001, 4)?;
            a0 = b2;
            a0_neg1 = false;
        } else {
            let diff = i64::from(a1) - i64::from(b1);
            if (-3..=3).contains(&diff) {
                let (code, len) = match diff {
                    0 => (0b1, 1),
                    1 => (0b011, 3),
                    2 => (0b00_0011, 6),
                    3 => (0b000_0011, 7),
                    -1 => (0b010, 3),
                    -2 => (0b00_0010, 6),
                    _ => (0b000_0010, 7),
                };
                bw.write_bits(code, len)?;
                a0 = a1;
                a0_neg1 = false;
                cur_color = !cur_color;
            } else {
                // Horizontal mode: `001` + M(a0a1) + M(a1a2)
                bw.write_bits(0b001, 3)?;
                encode_run(bw, cur_color, a1 - start_x)?;
                encode_run(bw, !cur_color, a2 - a1)?;
                a0 = a2;
                a0_neg1 = false;
            }
        }
    }
    Ok(())
}

#[inline]
fn set_all_white_changes(
    cur_changes: &mut Vec<u32>,
    cur_res: &mut TrackedSlot,
    tracker: &Arc<AllocTracker>,
    width_u32: u32,
) -> Result<()> {
    cur_changes.clear();
    ensure_u32_room(cur_changes, cur_res, tracker, 3)?;
    cur_changes.extend_from_slice(&[width_u32, width_u32, width_u32]);
    Ok(())
}

#[inline]
fn all_bytes_zero(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        if u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&b| b == 0)
}

#[inline]
fn row_is_all_white(row: &[u8], width: u32) -> bool {
    let rem = width & 7;
    if rem == 0 {
        all_bytes_zero(row)
    } else {
        let last = row.len() - 1;
        let mask = 0xFFu8 << (8 - rem);
        (row[last] & mask) == 0 && all_bytes_zero(&row[..last])
    }
}

/// Reusable scratch buffers for [`CcittEncoder`] across strips/tiles.
#[derive(Debug, Default)]
pub struct CcittEncodeState {
    cur_changes: Vec<u32>,
    ref_changes: Vec<u32>,
    cur_changes_res: TrackedSlot,
    ref_changes_res: TrackedSlot,
}

impl Clone for CcittEncodeState {
    fn clone(&self) -> Self {
        Self {
            cur_changes: self.cur_changes.clone(),
            ref_changes: self.ref_changes.clone(),
            cur_changes_res: TrackedSlot::new(),
            ref_changes_res: TrackedSlot::new(),
        }
    }
}

impl CcittEncodeState {
    /// Creates empty reusable encoder scratch buffers.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cur_changes: Vec::new(),
            ref_changes: Vec::new(),
            cur_changes_res: TrackedSlot::new(),
            ref_changes_res: TrackedSlot::new(),
        }
    }

    /// Clears and releases encoder scratch buffers.
    pub fn clear(&mut self) {
        self.cur_changes = Vec::new();
        self.ref_changes = Vec::new();
        self.cur_changes_res.release();
        self.ref_changes_res.release();
    }
}

/// Stateful CCITT Fax (`RLE`, `RLEW`, `Group 3`, `Group 4`) encoder.
#[derive(Debug, Clone)]
pub struct CcittEncoder {
    options: CcittOptions,
}

impl CcittEncoder {
    /// Creates an encoder configured with [`CcittOptions`].
    #[must_use]
    pub const fn new(options: CcittOptions) -> Self {
        Self { options }
    }

    /// Encodes a strip or tile of packed 1-bit MSB-first scanlines directly into `output`.
    pub fn encode_into(&self, input: &[u8], output: &mut Vec<u8>) -> Result<()> {
        let mut state = CcittEncodeState::new();
        self.encode_into_with_state(input, output, &mut state)
    }

    /// Encodes a strip or tile into `output`, reusing `state` scratch buffers.
    pub fn encode_into_with_state(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut CcittEncodeState,
    ) -> Result<()> {
        self.encode_into_with_state_tracked(input, output, state, None)
    }

    pub(crate) fn encode_into_with_state_tracked(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut CcittEncodeState,
        external_tracker: Option<(&Arc<AllocTracker>, bool)>,
    ) -> Result<()> {
        static UNCAPPED_TRACKER: std::sync::LazyLock<Arc<AllocTracker>> =
            std::sync::LazyLock::new(|| Arc::new(AllocTracker::new(&OpenOptions::default())));

        let (width_usize, rows_usize, total_bytes) = self.options.validate()?;
        if input.len() < total_bytes {
            return Err(TiffError::InvalidParameter(format!(
                "CCITT input buffer too small: need {total_bytes} bytes, got {}",
                input.len()
            )));
        }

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
        let (tracker, has_external) = match external_tracker {
            Some((t, ext)) => (t, ext),
            None => (owned_tracker.as_ref().unwrap_or(&UNCAPPED_TRACKER), false),
        };
        if let Err(err) = self.encode_inner(
            input,
            output,
            state,
            tracker,
            has_external,
            width_usize,
            rows_usize,
            total_bytes,
        ) {
            state.clear();
            return Err(err);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        state: &mut CcittEncodeState,
        tracker: &Arc<AllocTracker>,
        has_external: bool,
        width_usize: usize,
        rows_usize: usize,
        total_bytes: usize,
    ) -> Result<()> {
        let row_bytes = width_usize.div_ceil(8);
        let width_u32 = self.options.width;
        let mode = self.options.effective_fax_mode();
        let output_guard = OutputBudgetGuard::new(Arc::clone(tracker), has_external, output)?;
        let cap_hint = if tracker.is_capped() {
            0
        } else {
            (total_bytes / 16).clamp(256, 65_536)
        };
        let mut bw = BitWriter::new(output, output_guard, cap_hint, self.options.fill_order)?;

        let is_2d_stream = self.options.scheme == CcittScheme::Fax4
            || (self.options.scheme == CcittScheme::Fax3
                && self
                    .options
                    .group3_options
                    .contains(Group3Options::ENCODING_2D));
        if is_2d_stream {
            let cur_cap = state.cur_changes.capacity();
            if cur_cap > 0 {
                state.cur_changes_res.reserve_vec_for_len(
                    tracker,
                    &mut state.cur_changes,
                    cur_cap,
                )?;
            }
            state.ref_changes.clear();
            let ref_need = state.ref_changes.capacity().max(3);
            state
                .ref_changes_res
                .reserve_vec_for_len(tracker, &mut state.ref_changes, ref_need)?;
            state
                .ref_changes
                .extend_from_slice(&[width_u32, width_u32, width_u32]);
        }

        match self.options.scheme {
            CcittScheme::Rle | CcittScheme::Rlew => {
                let word_align =
                    self.options.scheme == CcittScheme::Rlew || mode.contains(FaxMode::WORDALIGN);
                for row_idx in 0..rows_usize {
                    let row = &input[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    if row_is_all_white(row, width_u32) {
                        encode_run(&mut bw, false, width_u32)?;
                    } else {
                        encode_1d_row_streaming(&mut bw, row, width_u32)?;
                    }
                    if word_align {
                        bw.align_word()?;
                    } else {
                        bw.align_byte()?;
                    }
                }
            }
            CcittScheme::Fax3 => {
                let is_2d = self
                    .options
                    .group3_options
                    .contains(Group3Options::ENCODING_2D);
                let fill_bits = self
                    .options
                    .group3_options
                    .contains(Group3Options::FILLBITS);
                let emit_eol = !mode.contains(FaxMode::NOEOL);
                let emit_rtc = self
                    .options
                    .emit_rtc
                    .unwrap_or_else(|| !mode.contains(FaxMode::NORTC));
                let byte_align = mode.contains(FaxMode::BYTEALIGN);
                let word_align = mode.contains(FaxMode::WORDALIGN);
                let k = self.options.k_factor.max(1) as usize;
                let mut rows_until_1d = 0usize;

                for row_idx in 0..rows_usize {
                    let row = &input[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    let encode_as_1d = !is_2d || rows_until_1d == 0;

                    if emit_eol {
                        bw.write_eol(fill_bits)?;
                        if is_2d {
                            bw.write_bits(u16::from(encode_as_1d), 1)?;
                        }
                    }
                    let all_white = row_is_all_white(row, width_u32);
                    if all_white && !encode_as_1d && state.ref_changes[0] == width_u32 {
                        bw.write_bits(1, 1)?;
                        rows_until_1d -= 1;
                    } else if encode_as_1d {
                        if all_white {
                            encode_run(&mut bw, false, width_u32)?;
                            if is_2d {
                                set_all_white_changes(
                                    &mut state.cur_changes,
                                    &mut state.cur_changes_res,
                                    tracker,
                                    width_u32,
                                )?;
                            }
                        } else if is_2d {
                            extract_row_changes_tracked(
                                row,
                                width_u32,
                                &mut state.cur_changes,
                                &mut state.cur_changes_res,
                                tracker,
                            )?;
                            let mut prev_x = 0u32;
                            for (idx, &chg) in state.cur_changes.iter().enumerate() {
                                encode_run(&mut bw, (idx & 1) != 0, chg - prev_x)?;
                                if chg == width_u32 {
                                    break;
                                }
                                prev_x = chg;
                            }
                        } else {
                            encode_1d_row_streaming(&mut bw, row, width_u32)?;
                        }
                        if word_align {
                            bw.align_word()?;
                        } else if byte_align {
                            bw.align_byte()?;
                        }
                        rows_until_1d = k.saturating_sub(1);
                        if is_2d {
                            core::mem::swap(&mut state.ref_changes, &mut state.cur_changes);
                            core::mem::swap(&mut state.ref_changes_res, &mut state.cur_changes_res);
                        }
                    } else {
                        if all_white {
                            set_all_white_changes(
                                &mut state.cur_changes,
                                &mut state.cur_changes_res,
                                tracker,
                                width_u32,
                            )?;
                        } else {
                            extract_row_changes_tracked(
                                row,
                                width_u32,
                                &mut state.cur_changes,
                                &mut state.cur_changes_res,
                                tracker,
                            )?;
                        }
                        encode_2d_row(&mut bw, width_u32, &state.ref_changes, &state.cur_changes)?;
                        rows_until_1d -= 1;
                        core::mem::swap(&mut state.ref_changes, &mut state.cur_changes);
                        core::mem::swap(&mut state.ref_changes_res, &mut state.cur_changes_res);
                    }
                }

                if emit_rtc {
                    bw.align_byte()?;
                    for _ in 0..6 {
                        bw.write_eol(false)?;
                        if is_2d {
                            bw.write_bits(1, 1)?;
                        }
                    }
                    bw.flush_partial_or_zero_byte()?;
                }
            }
            CcittScheme::Fax4 => {
                let mut row_idx = 0usize;
                while row_idx < rows_usize {
                    if state.ref_changes[0] == width_u32 {
                        let mut white_count = 0usize;
                        while row_idx + white_count < rows_usize {
                            let r = &input[(row_idx + white_count) * row_bytes
                                ..(row_idx + white_count + 1) * row_bytes];
                            if !row_is_all_white(r, width_u32) {
                                break;
                            }
                            white_count += 1;
                        }
                        if white_count > 0 {
                            bw.write_all_ones(white_count)?;
                            row_idx += white_count;
                            continue;
                        }
                    }
                    let row = &input[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    let all_white = row_is_all_white(row, width_u32);
                    if all_white {
                        set_all_white_changes(
                            &mut state.cur_changes,
                            &mut state.cur_changes_res,
                            tracker,
                            width_u32,
                        )?;
                    } else {
                        extract_row_changes_tracked(
                            row,
                            width_u32,
                            &mut state.cur_changes,
                            &mut state.cur_changes_res,
                            tracker,
                        )?;
                    }
                    encode_2d_row(&mut bw, width_u32, &state.ref_changes, &state.cur_changes)?;
                    core::mem::swap(&mut state.ref_changes, &mut state.cur_changes);
                    core::mem::swap(&mut state.ref_changes_res, &mut state.cur_changes_res);
                    row_idx += 1;
                }
                // EOFB: two consecutive EOLs
                bw.write_eol(false)?;
                bw.write_eol(false)?;
            }
        }

        bw.finish()
    }

    /// Encodes a strip or tile of packed 1-bit MSB-first scanlines into CCITT compressed bytes.
    pub fn encode(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(input, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::ccitt::CcittDecoder;
    use crate::common::FillOrder;

    #[test]
    fn ccitt_encode_classic_rtc_byte_align_and_fax4_batch_white_rows() {
        // Non-byte-aligned 1D row (e.g. 8W = 5 bits) + FaxMode::CLASSIC without FILLBITS
        // must byte-align before emitting the 6-EOL RTC plus trailing flush byte (`Fax3FlushBits`).
        let mut f3 = CcittOptions::new(CcittScheme::Fax3, 8, 1);
        f3.fax_mode = FaxMode::CLASSIC;
        let enc_no_pad = CcittEncoder::new(f3).encode(&[0x00]).unwrap();
        // EOL (12b) + 8W (5b) + align (7b -> 3 bytes) + 6*EOL (9 bytes) + Fax3FlushBits (0x00) = 13 bytes.
        assert_eq!(enc_no_pad.len(), 13);
        // Byte 3 must start cleanly with 8 zero bits of the first RTC EOL; byte 12 is trailing 0x00.
        assert_eq!(enc_no_pad[3], 0x00);
        assert_eq!(enc_no_pad[12], 0x00);
        assert_eq!(
            enc_no_pad,
            vec![
                0x00, 0x19, 0x80, 0x00, 0x10, 0x01, 0x00, 0x10, 0x01, 0x00, 0x10, 0x01, 0x00
            ]
        );

        // Classic + FILLBITS must NOT apply FILLBITS inside the 6-EOL RTC and must still emit trailing 0x00.
        let mut f3_fill = f3;
        f3_fill.group3_options = Group3Options::FILLBITS;
        let enc_fill = CcittEncoder::new(f3_fill).encode(&[0x00]).unwrap();
        assert_eq!(
            enc_fill,
            vec![
                0x00, 0x01, 0x98, 0x00, 0x10, 0x01, 0x00, 0x10, 0x01, 0x00, 0x10, 0x01, 0x00
            ]
        );

        // Fax4 batching > 64 consecutive all-white rows in both Msb2Lsb and Lsb2Msb,
        // plus non-multiple-of-8 width row_is_all_white trailing-bit masking.
        for fill_order in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
            let mut f4 = CcittOptions::new(CcittScheme::Fax4, 19, 140);
            f4.fill_order = fill_order;
            let row_bytes = 3usize;
            let mut img = vec![0u8; 140 * row_bytes];
            // Unmasked unused low 5 bits of byte 2 must still be treated as all-white.
            for r in 0..140 {
                img[r * row_bytes + 2] = 0x1F;
            }
            // Row 1 has a single black pixel; rows 2..139 are all-white (> 64 consecutive).
            img[row_bytes] = 0x80;
            let enc = CcittEncoder::new(f4).encode(&img).unwrap();
            let mut dec = vec![0u8; img.len()];
            CcittDecoder::new(f4).decode(&enc, &mut dec).unwrap();
            for r in 0..140 {
                assert_eq!(dec[r * row_bytes + 2] & 0xE0, 0);
            }
            assert_eq!(dec[row_bytes], 0x80);
        }

        // Cover bits_in_buf > 0 with count < fill (`L79-80`), 8 <= count < 64 (`L91-94`) + tail (`L98`).
        // Row 0 = [0xFF, 0xFF] (16 bits wide): 0W (8b) + 16B (10b) = 18 bits -> bits_in_buf == 2 (fill == 6).
        for total_rows in [4usize, 20usize] {
            let mut f4_short_white =
                CcittOptions::new(CcittScheme::Fax4, 16, u32::try_from(total_rows).unwrap());
            let mut img4 = vec![0u8; total_rows * 2];
            img4[0] = 0xFF;
            img4[1] = 0xFF;
            let enc4 = CcittEncoder::new(f4_short_white).encode(&img4).unwrap();
            let mut dec4 = vec![0u8; total_rows * 2];
            CcittDecoder::new(f4_short_white)
                .decode(&enc4, &mut dec4)
                .unwrap();
            assert_eq!(dec4, img4);
            f4_short_white.fill_order = FillOrder::Lsb2Msb;
            let enc4_lsb = CcittEncoder::new(f4_short_white).encode(&img4).unwrap();
            assert!(!enc4_lsb.is_empty());
        }

        let mut f3_2d_white = CcittOptions::new(CcittScheme::Fax3, 16, 4);
        f3_2d_white.group3_options = Group3Options::ENCODING_2D;
        f3_2d_white.k_factor = 4;
        let mut st = CcittEncodeState::new();
        let mut out_w = Vec::new();
        CcittEncoder::new(f3_2d_white)
            .encode_into_with_state(&[0u8; 8], &mut out_w, &mut st)
            .unwrap();
        st.clear();
        let mut dec_w = [0xFFu8; 8];
        CcittDecoder::new(f3_2d_white)
            .decode(&out_w, &mut dec_w)
            .unwrap();
        assert_eq!(dec_w, [0u8; 8]);
    }

    #[test]
    fn ccitt_encode_alloc_limits_and_rtc_coverage() {
        // 1. SAFE-S1T17-W3R-001: sparse wide/tall strips succeed under tight limits while dense strips
        // fail cleanly with AllocationLimitExceeded without unbounded BitWriter / change-buffer expansion.
        let wide_white = vec![0u8; 262_144usize.div_ceil(8) * 2];
        let mut wide_dense = wide_white.clone();
        wide_dense.fill(0xAA);
        for scheme in [CcittScheme::Rle, CcittScheme::Fax3, CcittScheme::Fax4] {
            let mut opts_white = CcittOptions::new(scheme, 262_144, 2);
            opts_white.max_single_mem_alloc = Some(1024);
            opts_white.max_cumulated_mem_alloc = Some(4096);
            let enc = CcittEncoder::new(opts_white).encode(&wide_white).unwrap();
            assert!(!enc.is_empty());

            // `262144x2` `0xAA` encodes to ~295 KiB (streaming 1D needs zero change buffers,
            // while 2D also allocates `cur_changes`/`ref_changes` exceeding 512 KiB).
            let mut opts_dense = CcittOptions::new(scheme, 262_144, 2);
            opts_dense.max_single_mem_alloc = Some(if scheme == CcittScheme::Fax4 {
                524_288
            } else {
                262_144
            });
            expect_alloc_limit(&CcittEncoder::new(opts_dense).encode(&wide_dense));
        }

        // 65536x1 all-white Ok vs 0xAA Err under max_single_mem_alloc = 1024.
        let r65_white = vec![0u8; 65_536 / 8];
        let r65_dense = vec![0xAAu8; 65_536 / 8];
        for scheme in [CcittScheme::Rle, CcittScheme::Fax3, CcittScheme::Fax4] {
            let mut o = CcittOptions::new(scheme, 65_536, 1);
            o.max_single_mem_alloc = Some(1024);
            assert!(CcittEncoder::new(o).encode(&r65_white).is_ok());
            expect_alloc_limit(&CcittEncoder::new(o).encode(&r65_dense));
        }

        // 64x4096 all-white Ok vs 0xAA Err under tight max_single & max_cumulated.
        let tall_white = vec![0u8; 8 * 4096];
        let tall_dense = vec![0xAAu8; 8 * 4096];
        let mut o_tall = CcittOptions::new(CcittScheme::Fax4, 64, 4096);
        o_tall.max_single_mem_alloc = Some(1024);
        o_tall.max_cumulated_mem_alloc = Some(4096);
        assert!(CcittEncoder::new(o_tall).encode(&tall_white).is_ok());
        expect_alloc_limit(&CcittEncoder::new(o_tall).encode(&tall_dense));
        // Tighter write_all_ones limit (64x4096 Fax4 emits 4096 ones = 512 bytes) fails cleanly when cap < 512.
        o_tall.max_single_mem_alloc = Some(256);
        expect_alloc_limit(&CcittEncoder::new(o_tall).encode(&tall_white));

        // 2. State reuse + Clone + clear-on-error + Fax3 2D CLASSIC non-white key-row + Lsb2Msb + align_word.
        let mut st = CcittEncodeState::new();
        let mut f3_2d_key = CcittOptions::new(CcittScheme::Fax3, 16, 2);
        f3_2d_key.group3_options = Group3Options::ENCODING_2D.union(Group3Options::FILLBITS);
        f3_2d_key.fax_mode = FaxMode::CLASSIC;
        f3_2d_key.k_factor = 1;
        f3_2d_key.fill_order = FillOrder::Lsb2Msb;
        let mut out = Vec::new();
        CcittEncoder::new(f3_2d_key)
            .encode_into_with_state(&[0xFF, 0x00, 0x0F, 0xF0], &mut out, &mut st)
            .unwrap();
        let st_clone = st.clone();
        assert_eq!(st_clone.cur_changes.len(), st.cur_changes.len());
        let mut dec_back = [0u8; 4];
        CcittDecoder::new(f3_2d_key)
            .decode(&out, &mut dec_back)
            .unwrap();
        assert_eq!(dec_back, [0xFF, 0x00, 0x0F, 0xF0]);

        // Reusing `st` on an OOM call clears stale reservations/buffers cleanly.
        let mut o_fail = CcittOptions::new(CcittScheme::Fax4, 65_536, 1);
        o_fail.max_single_mem_alloc = Some(512);
        let mut out_fail = Vec::new();
        expect_alloc_limit(&CcittEncoder::new(o_fail).encode_into_with_state(
            &r65_dense,
            &mut out_fail,
            &mut st,
        ));
        assert!(st.cur_changes.is_empty());
        assert!(st.ref_changes.is_empty());
    }

    fn expect_alloc_limit<T: core::fmt::Debug>(res: &Result<T>) {
        let err = res.as_ref().expect_err("expected AllocationLimitExceeded");
        assert_eq!(
            core::mem::discriminant(err),
            core::mem::discriminant(&TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            })
        );
    }

    #[test]
    fn ccitt_encoder_cov_r1_complete() {
        // 1. write_all_ones `count < fill` (`[0x0F, 0x00, 0x00]` w=8: row0=10b + row1=18b = 28b -> bits_in_buf=4 -> fill=4; row2 count=1 < 4).
        let o_lt_fill = CcittOptions::new(CcittScheme::Fax4, 8, 3);
        let enc_lt = CcittEncoder::new(o_lt_fill)
            .encode(&[0x0F, 0x00, 0x00])
            .unwrap();
        let mut dec_lt = [0u8; 3];
        CcittDecoder::new(o_lt_fill)
            .decode(&enc_lt, &mut dec_lt)
            .unwrap();
        assert_eq!(dec_lt, [0x0F, 0x00, 0x00]);

        // write_all_ones OOM on flush_full_bytes (bits_in_buf > 0, count >= fill):
        let mut o_wao = CcittOptions::new(CcittScheme::Fax4, 16, 12);
        o_wao.max_cumulated_mem_alloc = Some(2);
        let mut in12 = vec![0u8; 24];
        in12[0] = 0xFF;
        in12[1] = 0xFF;
        expect_alloc_limit(&CcittEncoder::new(o_wao).encode(&in12));

        // 2. Non-key all-white Fax3 2D row + Vr2/Vr3/Vl2/Vl3/Pass/H round-trip.
        let mut o_f3_2d = CcittOptions::new(CcittScheme::Fax3, 16, 4);
        o_f3_2d.group3_options = Group3Options::ENCODING_2D;
        o_f3_2d.k_factor = 4;
        let px_2d = [0xFF, 0x00, 0x00, 0x00, 0x18, 0x00, 0xE7, 0x00];
        let enc_f3_2d = CcittEncoder::new(o_f3_2d).encode(&px_2d).unwrap();
        let mut dec_2d = [0u8; 8];
        CcittDecoder::new(o_f3_2d)
            .decode(&enc_f3_2d, &mut dec_2d)
            .unwrap();
        assert_eq!(dec_2d, px_2d);

        // 3. Very wide runs (>= 1792 and >= 2560) + encode_1d_row_streaming 64-bit word skips.
        let width_w = 3072u32;
        let rb_w = (width_w / 8) as usize; // 384 bytes
        let mut wide_runs = vec![0u8; rb_w * 2];
        wide_runs[0..224].fill(0x00); // 1792W
        wide_runs[224..rb_w].fill(0xFF); // 1280B
        wide_runs[rb_w..rb_w + 330].fill(0xFF); // 2640B (> 2560!)
        for scheme in [CcittScheme::Rle, CcittScheme::Fax3, CcittScheme::Fax4] {
            let ow = CcittOptions::new(scheme, width_w, 2);
            let ew = CcittEncoder::new(ow).encode(&wide_runs).unwrap();
            let mut dw = vec![0u8; wide_runs.len()];
            CcittDecoder::new(ow).decode(&ew, &mut dw).unwrap();
            assert_eq!(dw, wide_runs);
        }

        // 4. Input too short error + OutputBudgetGuard::new pre-allocated cap OOM (`L686`) + reused state OOM.
        let o_short = CcittOptions::new(CcittScheme::Fax4, 16, 2);
        assert!(CcittEncoder::new(o_short).encode(&[0u8; 2]).is_err());
        let mut o_pre = CcittOptions::new(CcittScheme::Fax4, 8, 1);
        o_pre.max_single_mem_alloc = Some(16);
        let mut out_pre = Vec::with_capacity(64);
        expect_alloc_limit(&CcittEncoder::new(o_pre).encode_into(&[0u8], &mut out_pre));

        let mut st_reuse = CcittEncodeState::new();
        let big_w = 1024u32;
        let mut alt_px = vec![0xAAu8; ((big_w / 8) as usize) * 2];
        CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, big_w, 2))
            .encode_into_with_state(&alt_px, &mut Vec::new(), &mut st_reuse)
            .unwrap();
        let mut o_cap_cur = CcittOptions::new(CcittScheme::Fax4, 16, 2);
        o_cap_cur.max_single_mem_alloc = Some(16);
        alt_px.resize(4, 0);
        expect_alloc_limit(&CcittEncoder::new(o_cap_cur).encode_into_with_state(
            &alt_px[..4],
            &mut Vec::new(),
            &mut st_reuse,
        ));

        // 5. Byte-exact pre-allocated `Vec::with_capacity(cap)` + `max_single_mem_alloc = Some(cap)` OOM sweeps
        // using >260B outputs so `cur_changes`/`ref_changes` (<=256B for width=16) succeed while EVERY BitWriter `?`
        // (including `write_all_ones`, `encode_run` >=1792/2560, `encode_2d_row`, `align_word`, `EOFB`, `RTC`) is hit.
        let mut f4_big_px = Vec::with_capacity(160);
        for r in 0..80u8 {
            if (10..30).contains(&r) {
                f4_big_px.extend_from_slice(&[0x00, 0x00]);
            } else if r % 3 == 0 {
                f4_big_px.extend_from_slice(&[0xAA, 0x55]);
            } else {
                f4_big_px.extend_from_slice(&[0x7E, 0x18]);
            }
        }
        let f4_big_opts = CcittOptions::new(CcittScheme::Fax4, 16, 80);
        let f4_big_len = CcittEncoder::new(f4_big_opts)
            .encode(&f4_big_px)
            .unwrap()
            .len();
        for cap in (f4_big_len.saturating_sub(240))..f4_big_len {
            let mut o = f4_big_opts;
            o.max_single_mem_alloc = Some(cap as u64);
            let mut out_cap = Vec::with_capacity(cap);
            expect_alloc_limit(&CcittEncoder::new(o).encode_into(&f4_big_px, &mut out_cap));
        }
        let mut wao_pad = vec![0xAAu8; 400];
        wao_pad.extend_from_slice(&[0x00; 200]);
        let f4_wao_opts = CcittOptions::new(CcittScheme::Fax4, 16, 300);
        let f4_wao_len = CcittEncoder::new(f4_wao_opts)
            .encode(&wao_pad)
            .unwrap()
            .len();
        for cap in (f4_wao_len.saturating_sub(40))..f4_wao_len {
            let mut o = f4_wao_opts;
            o.max_single_mem_alloc = Some(cap as u64);
            let mut out_cap = Vec::with_capacity(cap);
            expect_alloc_limit(&CcittEncoder::new(o).encode_into(&wao_pad, &mut out_cap));
        }

        // Wide runs (`width=3072` in Rle/Fax3 1D, zero change-buf alloc!) OOM across >=2560, >=1792, table[idx]:
        let mut wide_many = Vec::with_capacity(rb_w * 40);
        for _ in 0..20 {
            wide_many.extend_from_slice(&wide_runs);
        }
        let mut f3_w_base = CcittOptions::new(CcittScheme::Fax3, width_w, 40);
        f3_w_base.fax_mode = FaxMode::CLASSIC;
        let f3_w_len = CcittEncoder::new(f3_w_base)
            .encode(&wide_many)
            .unwrap()
            .len();
        for cap in (f3_w_len.saturating_sub(48))..f3_w_len {
            let mut o = f3_w_base;
            o.max_single_mem_alloc = Some(cap as u64);
            let mut out_cap = Vec::with_capacity(cap);
            expect_alloc_limit(&CcittEncoder::new(o).encode_into(&wide_many, &mut out_cap));
        }

        // Large Fax3 2D (`width=16, rows=80` with `k_factor=4`, all-white key + non-key + FILLBITS + RTC + WORDALIGN/BYTEALIGN):
        let mut f3_big_px = f4_big_px.clone();
        f3_big_px[0..4].fill(0x00);
        for (fm, k) in [
            (FaxMode::CLASSIC.union(FaxMode::WORDALIGN), 4),
            (FaxMode::CLASSIC.union(FaxMode::BYTEALIGN), 4),
            (FaxMode::NOEOL.union(FaxMode::BYTEALIGN), 1),
        ] {
            let mut f3_aw_opts = CcittOptions::new(CcittScheme::Fax3, 16, 80);
            f3_aw_opts.group3_options = Group3Options::ENCODING_2D.union(Group3Options::FILLBITS);
            f3_aw_opts.fax_mode = fm;
            f3_aw_opts.k_factor = k;
            let target_len = CcittEncoder::new(f3_aw_opts)
                .encode(&f3_big_px)
                .unwrap()
                .len();
            for cap in (target_len.saturating_sub(48))..target_len {
                let mut oc = f3_aw_opts;
                oc.max_single_mem_alloc = Some(cap as u64);
                let mut out_cap = Vec::with_capacity(cap);
                expect_alloc_limit(&CcittEncoder::new(oc).encode_into(&f3_big_px, &mut out_cap));
            }
        }

        // RLE & RLEW & Fax3 1D (`align_word`, `align_byte`, `encode_run` all-white & streaming):
        let mut f3_1d_big = Vec::with_capacity(160);
        for r in 0..80u8 {
            if r % 4 == 0 {
                f3_1d_big.extend_from_slice(&[0x00, 0x00]);
            } else {
                f3_1d_big.extend_from_slice(&[0xAA, 0x55]);
            }
        }
        for (scheme, fm) in [
            (CcittScheme::Rle, FaxMode::BYTEALIGN),
            (CcittScheme::Rlew, FaxMode::WORDALIGN),
            (CcittScheme::Fax3, FaxMode::CLASSIC),
        ] {
            let base = CcittOptions {
                fax_mode: fm,
                ..CcittOptions::new(scheme, 16, 80)
            };
            let target_len = CcittEncoder::new(base).encode(&f3_1d_big).unwrap().len();
            for cap in 1..40.min(target_len) {
                let mut o = base;
                o.max_single_mem_alloc = Some(cap as u64);
                let mut out_cap = Vec::with_capacity(cap);
                expect_alloc_limit(&CcittEncoder::new(o).encode_into(&f3_1d_big, &mut out_cap));
            }
            for cap in (target_len.saturating_sub(24))..target_len {
                let mut o = base;
                o.max_single_mem_alloc = Some(cap as u64);
                let mut out_cap = Vec::with_capacity(cap);
                expect_alloc_limit(&CcittEncoder::new(o).encode_into(&f3_1d_big, &mut out_cap));
            }
        }

        // (e) Fax3 2D key-row / non-key `set_all_white_changes` & `extract_row_changes_tracked` cumulated OOM
        // (`L779, L817, L825, L872`) + RLE 8192px all-white (`L726`) + Fax4 EOFB bit-phase OOM (`L888, L889`).
        for cap in (12u64..=120).step_by(4).chain(core::iter::once(4096)) {
            let mut o_key = CcittOptions::new(CcittScheme::Fax3, 16, 2);
            o_key.group3_options = Group3Options::ENCODING_2D;
            o_key.k_factor = 4;
            o_key.max_cumulated_mem_alloc = Some(cap);
            if let Err(err) = CcittEncoder::new(o_key).encode(&[0x00, 0x00, 0xFF, 0x00]) {
                expect_alloc_limit(&Err::<(), _>(err));
            }
            if let Err(err) = CcittEncoder::new(o_key).encode(&[0xFF, 0x00, 0x00, 0x00]) {
                expect_alloc_limit(&Err::<(), _>(err));
            }
            if let Err(err) = CcittEncoder::new(o_key).encode(&[0xFF, 0x00, 0xAA, 0x55]) {
                expect_alloc_limit(&Err::<(), _>(err));
            }
            let mut o_f4_aw = CcittOptions::new(CcittScheme::Fax4, 16, 2);
            o_f4_aw.max_cumulated_mem_alloc = Some(cap);
            if let Err(err) = CcittEncoder::new(o_f4_aw).encode(&[0xFF, 0x00, 0x00, 0x00]) {
                expect_alloc_limit(&Err::<(), _>(err));
            }
        }
        // RLE all-white width=8192 (`>32b` per row -> flushes inside `encode_run` `L726`) & Fax4 EOFB phases (`L888, L889`):
        let o_rle_big = CcittOptions::new(CcittScheme::Rle, 8192, 4);
        let rle_big_px = vec![0u8; (8192 / 8) * 4];
        let rle_big_len = CcittEncoder::new(o_rle_big)
            .encode(&rle_big_px)
            .unwrap()
            .len();
        for cap in 1..rle_big_len {
            let mut o = o_rle_big;
            o.max_single_mem_alloc = Some(cap as u64);
            let mut out_cap = Vec::with_capacity(cap);
            expect_alloc_limit(&CcittEncoder::new(o).encode_into(&rle_big_px, &mut out_cap));
        }
        for n_rows in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            let mut px_phase = vec![0xAAu8; 400]; // 16x200 -> >256B before final white/black phase rows
            for r in 0..n_rows {
                px_phase.extend_from_slice(if r % 2 == 0 {
                    &[0x0F, 0x00]
                } else {
                    &[0x00, 0x00]
                });
            }
            let o_ph =
                CcittOptions::new(CcittScheme::Fax4, 16, u32::try_from(200 + n_rows).unwrap());
            let ph_len = CcittEncoder::new(o_ph).encode(&px_phase).unwrap().len();
            for cap in (ph_len.saturating_sub(6))..ph_len {
                let mut o = o_ph;
                o.max_single_mem_alloc = Some(cap as u64);
                let mut out_cap = Vec::with_capacity(cap);
                expect_alloc_limit(&CcittEncoder::new(o).encode_into(&px_phase, &mut out_cap));
            }
        }
    }
}
