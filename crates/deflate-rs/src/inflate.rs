// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 1951 DEFLATE streaming and slice-based decompression engine.

use crate::deflate::MAX_MATCH;
use crate::error::{DeflateError, Result};
use crate::huffman::{
    CL_ORDER, DecodeTable, FAST_TAG_EOB, FAST_TAG_MATCH, FAST_TAG_SUBTABLE, FIXED_DIST_LENS,
    FIXED_DIST_TABLE, FIXED_LITLEN_LENS, FIXED_LITLEN_TABLE, KIND_EOB, KIND_INVALID, KIND_LITERAL,
    KIND_SUBTABLE, NUM_ACTIVE_LITLEN_SYMS, NUM_CL_SYMS, NUM_DIST_SYMS, TableKind, entry_extra,
    entry_kind, entry_len, entry_value,
};

const SMALL_CHUNK_THRESHOLD: usize = 8192;
const FASTLOOP_OUT_MARGIN: usize = 304;

#[inline(always)]
#[allow(clippy::inline_always)]
const fn mask64(n: u32) -> u64 {
    (1u64 << n) - 1
}

/// Fast 16-byte/8-byte overlapping-aware LZ77 match copy when `op + 276 <= buf.len()`
/// and `1 <= dist <= op`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn copy_match_fast(buf: &mut [u8], op: usize, dist: usize, mlen: usize) {
    let mlen = mlen.min(MAX_MATCH);
    assert!(dist >= 1 && dist <= op && op + 276 <= buf.len());
    let src = op - dist;
    if dist >= 16 {
        let chunk: [u8; 16] = buf[src..src + 16].try_into().unwrap();
        buf[op..op + 16].copy_from_slice(&chunk);
        let mut off = 16usize;
        while off < mlen {
            let chunk: [u8; 16] = buf[src + off..src + off + 16].try_into().unwrap();
            buf[op + off..op + off + 16].copy_from_slice(&chunk);
            off += 16;
        }
        return;
    }
    if dist == 1 {
        let pat = [buf[op - 1]; 16];
        buf[op..op + 16].copy_from_slice(&pat);
        let mut off = 16usize;
        while off < mlen {
            buf[op + off..op + off + 16].copy_from_slice(&pat);
            off += 16;
        }
        return;
    }
    if dist >= 8 {
        let chunk: [u8; 8] = buf[src..src + 8].try_into().unwrap();
        buf[op..op + 8].copy_from_slice(&chunk);
        let mut off = 8usize;
        while off < mlen {
            let chunk: [u8; 8] = buf[src + off..src + off + 8].try_into().unwrap();
            buf[op + off..op + off + 8].copy_from_slice(&chunk);
            off += 8;
        }
        return;
    }
    let w0 = u64::from_le_bytes(buf[src..src + 8].try_into().unwrap());
    let shift = ((dist & 7) as u32) << 3;
    let mut p = w0 & ((1u64 << shift) - 1);
    p |= p << shift;
    if dist < 4 {
        p |= p << (shift << 1);
    }
    let p_bytes = p.to_le_bytes();
    buf[op..op + 8].copy_from_slice(&p_bytes);
    if mlen > 8 {
        let step = match dist & 7 {
            2 | 4 => 8usize,
            3 | 6 => 6,
            5 => 5,
            _ => 7,
        };
        buf[op + step..op + step + 8].copy_from_slice(&p_bytes);
        if mlen > step + 8 {
            let mut off = step << 1;
            while off < mlen {
                buf[op + off..op + off + 8].copy_from_slice(&p_bytes);
                off += step;
            }
        }
    }
}

/// Fast overlapping-aware LZ77 match copy within `output[..out_pos + len]`.
#[inline]
pub fn copy_match_in_slice(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    if dist == 1 {
        let b = output[out_pos - 1];
        output[out_pos..out_pos + len].fill(b);
    } else if dist >= len {
        output.copy_within(out_pos - dist..out_pos - dist + len, out_pos);
    } else {
        let mut copied = dist;
        output.copy_within(out_pos - dist..out_pos, out_pos);
        while copied < len {
            let step = copied.min(len - copied);
            output.copy_within(out_pos..out_pos + step, out_pos + copied);
            copied += step;
        }
    }
}

/// Look up and consume one Huffman symbol from `bitbuf`/`input`, returning `None` if more input is needed.
#[inline]
pub fn try_read_huffman(
    entries: &[u32],
    primary_bits: u8,
    bitbuf: &mut u64,
    bits: &mut u8,
    input: &[u8],
    in_pos: &mut usize,
) -> Option<u32> {
    let primary_mask = (1u64 << primary_bits) - 1;
    loop {
        let entry = entries[(*bitbuf & primary_mask) as usize];
        if entry_kind(entry) != KIND_SUBTABLE {
            let len = entry_len(entry);
            if *bits >= len {
                *bitbuf >>= len;
                *bits -= len;
                return Some(entry);
            }
        } else if *bits > primary_bits {
            let sub_off = entry_value(entry);
            let sub_bits = entry_extra(entry);
            let sub_mask = (1u64 << sub_bits) - 1;
            let sub_idx = ((*bitbuf >> primary_bits) & sub_mask) as usize;
            let sub_entry = entries[sub_off + sub_idx];
            let len = entry_len(sub_entry);
            if *bits >= len {
                *bitbuf >>= len;
                *bits -= len;
                return Some(sub_entry);
            }
        }
        if *in_pos >= input.len() {
            return None;
        }
        *bitbuf |= u64::from(input[*in_pos]) << *bits;
        *bits += 8;
        *in_pos += 1;
    }
}

/// Reusable dynamic Huffman decode tables (`11`-bit `LitLen` + `9`-bit `Dist` + `7`-bit `CodeLen`).
pub struct InflateTables {
    pub(crate) fast_litlen: [u32; 2048],
    pub(crate) fast_dist: [u32; 512],
    /// Primary 11-bit + secondary subtable literal/length lookup table.
    pub litlen: DecodeTable<11, 4096>,
    /// Primary 9-bit + secondary subtable distance lookup table.
    pub dist: DecodeTable<9, 2048>,
    /// Single-level 7-bit code-length lookup table.
    pub cl: DecodeTable<7, 128>,
}

impl Default for InflateTables {
    fn default() -> Self {
        Self::new()
    }
}

impl InflateTables {
    /// Allocate zeroed decode tables.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fast_litlen: [0; 2048],
            fast_dist: [0; 512],
            litlen: DecodeTable::new(),
            dist: DecodeTable::new(),
            cl: DecodeTable::new(),
        }
    }

    pub(crate) const fn new_fixed() -> Self {
        let mut t = Self::new();
        let _ = t
            .litlen
            .build_with_fast(&FIXED_LITLEN_LENS, TableKind::LitLen, &mut t.fast_litlen);
        let _ = t
            .dist
            .build_with_fast(&FIXED_DIST_LENS, TableKind::Dist, &mut t.fast_dist);
        t
    }

    /// Build both slow-path (`DecodeTable`) and fast-loop packed primary tables.
    pub fn build_dynamic(&mut self, litlen_lens: &[u8], dist_lens: &[u8]) -> Result<()> {
        self.litlen
            .build_with_fast(litlen_lens, TableKind::LitLen, &mut self.fast_litlen)?;
        self.dist
            .build_with_fast(dist_lens, TableKind::Dist, &mut self.fast_dist)?;
        Ok(())
    }
}

pub(crate) static FIXED_INFLATE_TABLES: InflateTables = InflateTables::new_fixed();

#[derive(Clone, Copy)]
enum SymPhase {
    LitLen,
    PendingLiteral(u8),
    LenExtra {
        base: usize,
        extra_bits: u8,
    },
    Dist {
        match_len: usize,
    },
    DistExtra {
        match_len: usize,
        base: usize,
        extra_bits: u8,
    },
    MatchCopy {
        dist: usize,
        remaining: usize,
    },
}

#[derive(Clone, Copy)]
enum DynTreePhase {
    Symbol,
    RepeatExtra { code: u8, extra_bits: u8 },
}

enum InflateState {
    BlockHeader,
    StoredLen {
        read: usize,
        buf: [u8; 4],
    },
    StoredCopy {
        remaining: usize,
    },
    DynHeader,
    DynCodeLens {
        hlit: usize,
        hdist: usize,
        hclen: usize,
        idx: usize,
    },
    DynTreeLens {
        hlit: usize,
        total: usize,
        idx: usize,
        phase: DynTreePhase,
    },
    DecodeSymbols(SymPhase),
    Done,
}

/// Streaming stateful RFC 1951 DEFLATE decompressor supporting partial I/O slices.
pub struct InflateEngine {
    window_bits: u8,
    window_size: usize,
    window: Vec<u8>,
    window_pos: usize,
    window_filled: usize,
    tables: Box<InflateTables>,
    dyn_cl_lens: [u8; NUM_CL_SYMS],
    dyn_lens: [u8; NUM_ACTIVE_LITLEN_SYMS + NUM_DIST_SYMS],
    use_fixed: bool,
    bfinal: bool,
    state: InflateState,
    bitbuf: u64,
    bits: u8,
    total_out: u64,
    max_output_bytes: Option<u64>,
}

impl InflateEngine {
    /// Create a streaming DEFLATE decompressor with window size `1 << window_bits` (`8..=15`).
    pub fn new(window_bits: u8) -> Result<Self> {
        if !(8..=15).contains(&window_bits) {
            return Err(DeflateError::InvalidWindowBits(i32::from(window_bits)));
        }
        let window_size = 1usize << window_bits;
        let win_cap = window_size * 2 + SMALL_CHUNK_THRESHOLD + 512;
        Ok(Self {
            window_bits,
            window_size,
            window: vec![0u8; win_cap],
            window_pos: 0,
            window_filled: 0,
            tables: Box::new(InflateTables::new()),
            dyn_cl_lens: [0; NUM_CL_SYMS],
            dyn_lens: [0; NUM_ACTIVE_LITLEN_SYMS + NUM_DIST_SYMS],
            use_fixed: false,
            bfinal: false,
            state: InflateState::BlockHeader,
            bitbuf: 0,
            bits: 0,
            total_out: 0,
            max_output_bytes: None,
        })
    }

    /// Current configured cumulative decoded-byte `DoS` limit.
    #[must_use]
    pub const fn max_output_bytes(&self) -> Option<u64> {
        self.max_output_bytes
    }

    /// Configure an optional cumulative decoded-byte `DoS` limit.
    pub fn set_max_output_bytes(&mut self, limit: Option<u64>) {
        self.max_output_bytes = limit;
    }

    /// Configured window bits (`8..=15`).
    #[must_use]
    pub const fn window_bits(&self) -> u8 {
        self.window_bits
    }

    /// Whether the end of the final DEFLATE block has been decoded.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        matches!(self.state, InflateState::Done)
    }

    /// Unused bit count (`0..=7`) remaining in the last consumed input byte.
    #[must_use]
    pub const fn unused_bits(&self) -> u8 {
        self.bits
    }

    /// Reset state while retaining allocated tables and window capacity.
    pub fn reset(&mut self) {
        self.window_pos = 0;
        self.window_filled = 0;
        self.use_fixed = false;
        self.bfinal = false;
        self.state = InflateState::BlockHeader;
        self.bitbuf = 0;
        self.bits = 0;
        self.total_out = 0;
    }

    /// Resize window (valid up to `15`) and reset stream state.
    pub fn reset_window_bits(&mut self, window_bits: u8) -> Result<()> {
        if !(8..=15).contains(&window_bits) {
            return Err(DeflateError::InvalidWindowBits(i32::from(window_bits)));
        }
        let new_size = 1usize << window_bits;
        let req_cap = new_size * 2 + SMALL_CHUNK_THRESHOLD + 512;
        if self.window.len() < req_cap {
            self.window.resize(req_cap, 0);
        }
        self.window_bits = window_bits;
        self.window_size = new_size;
        self.reset();
        Ok(())
    }

    /// Load a preset dictionary into the sliding window without affecting `total_out`.
    pub fn set_dictionary(&mut self, dict: &[u8]) {
        self.push_window_slice(dict);
    }

    #[inline]
    fn ensure_bits(&mut self, needed: u8, input: &[u8], in_pos: &mut usize) -> bool {
        while self.bits < needed {
            if *in_pos >= input.len() {
                return false;
            }
            self.bitbuf |= u64::from(input[*in_pos]) << self.bits;
            self.bits += 8;
            *in_pos += 1;
        }
        true
    }

    #[inline]
    fn take_bits(&mut self, n: u8) -> u32 {
        let mask = (1u64 << n) - 1;
        let val = (self.bitbuf & mask) as u32;
        self.bitbuf >>= n;
        self.bits -= n;
        val
    }

    #[inline]
    fn discard_to_byte(&mut self) {
        let rem = self.bits % 8;
        if rem != 0 {
            self.bitbuf >>= rem;
            self.bits -= rem;
        }
    }

    #[inline]
    fn ensure_window_space(&mut self, needed: usize) {
        if self.window_pos + needed > self.window.len() {
            let keep = self.window_filled;
            if keep > 0 {
                self.window
                    .copy_within(self.window_pos - keep..self.window_pos, 0);
            }
            self.window_pos = keep;
        }
    }

    fn push_window_slice(&mut self, slice: &[u8]) {
        if slice.is_empty() {
            return;
        }
        if slice.len() >= self.window_size {
            let tail = &slice[slice.len() - self.window_size..];
            self.window[..self.window_size].copy_from_slice(tail);
            self.window_pos = self.window_size;
            self.window_filled = self.window_size;
            return;
        }
        self.ensure_window_space(slice.len());
        self.window[self.window_pos..self.window_pos + slice.len()].copy_from_slice(slice);
        self.window_pos += slice.len();
        self.window_filled = (self.window_filled + slice.len()).min(self.window_size);
    }

    fn check_output_budget(&self, out_pos: usize, extra: usize) -> Result<()> {
        if let Some(limit) = self.max_output_bytes {
            let next_total = self.total_out.saturating_add((out_pos + extra) as u64);
            if next_total > limit {
                return Err(DeflateError::OutputLimitExceeded {
                    produced: usize::try_from(next_total).unwrap_or(usize::MAX),
                    limit: usize::try_from(limit).unwrap_or(usize::MAX),
                });
            }
        }
        Ok(())
    }

    fn copy_match_streaming(
        &self,
        output: &mut [u8],
        out_pos: usize,
        local_pos: usize,
        dist: usize,
        len: usize,
    ) {
        if dist <= local_pos {
            copy_match_in_slice(output, out_pos, dist, len);
            return;
        }
        let from_win = dist - local_pos;
        let first = from_win.min(len);
        let win_start = self.window_pos - from_win;
        output[out_pos..out_pos + first]
            .copy_from_slice(&self.window[win_start..win_start + first]);
        if len > first {
            copy_match_in_slice(output, out_pos + first, dist, len - first);
        }
    }

    /// Return unused whole bytes in `bitbuf` back to `in_pos` (used only after fast-loop refill).
    #[inline]
    fn reclaim_fast_bytes(&mut self, in_pos: &mut usize, start_in_pos: usize) {
        let pulled = *in_pos - start_in_pos;
        let back = usize::from(self.bits / 8).min(pulled);
        *in_pos -= back;
        self.bits -= (back * 8) as u8;
        if self.bits == 0 {
            self.bitbuf = 0;
        } else {
            self.bitbuf &= (1u64 << self.bits) - 1;
        }
    }

    /// Decompress from `input` into `output`, returning `(consumed, produced, done)`.
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<(usize, usize, bool)> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut pushed_out = 0usize;

        let res = self.decompress_inner(input, &mut in_pos, output, &mut out_pos, &mut pushed_out);
        if out_pos > pushed_out && !self.is_done() {
            self.push_window_slice(&output[pushed_out..out_pos]);
        }
        if out_pos > 0 {
            self.total_out += out_pos as u64;
        }
        res?;
        Ok((in_pos, out_pos, self.is_done()))
    }

    fn decompress_inner(
        &mut self,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
        pushed_out: &mut usize,
    ) -> Result<()> {
        loop {
            match self.state {
                InflateState::Done => return Ok(()),
                InflateState::BlockHeader => {
                    if !self.ensure_bits(3, input, in_pos) {
                        return Ok(());
                    }
                    let hdr = self.take_bits(3);
                    self.bfinal = (hdr & 1) != 0;
                    match hdr >> 1 {
                        0 => {
                            self.discard_to_byte();
                            self.state = InflateState::StoredLen {
                                read: 0,
                                buf: [0; 4],
                            };
                        }
                        1 => {
                            self.use_fixed = true;
                            self.state = InflateState::DecodeSymbols(SymPhase::LitLen);
                        }
                        2 => {
                            self.use_fixed = false;
                            self.state = InflateState::DynHeader;
                        }
                        _ => return Err(DeflateError::CorruptStream("invalid DEFLATE block type")),
                    }
                }
                InflateState::StoredLen { mut read, mut buf } => {
                    while read < 4 {
                        if *in_pos >= input.len() {
                            self.state = InflateState::StoredLen { read, buf };
                            return Ok(());
                        }
                        buf[read] = input[*in_pos];
                        *in_pos += 1;
                        read += 1;
                    }
                    let len = u16::from_le_bytes([buf[0], buf[1]]);
                    let nlen = u16::from_le_bytes([buf[2], buf[3]]);
                    if (len ^ nlen) != 0xFFFF {
                        return Err(DeflateError::CorruptStream("stored block length mismatch"));
                    }
                    if len == 0 {
                        self.state = if self.bfinal {
                            InflateState::Done
                        } else {
                            InflateState::BlockHeader
                        };
                    } else {
                        self.state = InflateState::StoredCopy {
                            remaining: usize::from(len),
                        };
                    }
                }
                InflateState::StoredCopy { mut remaining } => {
                    if remaining > 0 && *out_pos < output.len() && *in_pos < input.len() {
                        let avail_out = match self.max_output_bytes {
                            Some(lim) => {
                                let cur_total = self.total_out.saturating_add(*out_pos as u64);
                                let rem_budget = usize::try_from(lim.saturating_sub(cur_total))
                                    .unwrap_or(usize::MAX);
                                let want = remaining
                                    .min(input.len() - *in_pos)
                                    .min(output.len() - *out_pos);
                                if want > rem_budget {
                                    return Err(DeflateError::OutputLimitExceeded {
                                        produced: usize::try_from(cur_total)
                                            .unwrap_or(usize::MAX)
                                            .saturating_add(want),
                                        limit: usize::try_from(lim).unwrap_or(usize::MAX),
                                    });
                                }
                                want
                            }
                            None => remaining
                                .min(input.len() - *in_pos)
                                .min(output.len() - *out_pos),
                        };
                        output[*out_pos..*out_pos + avail_out]
                            .copy_from_slice(&input[*in_pos..*in_pos + avail_out]);
                        *in_pos += avail_out;
                        *out_pos += avail_out;
                        remaining -= avail_out;
                    }
                    if remaining == 0 {
                        self.state = if self.bfinal {
                            InflateState::Done
                        } else {
                            InflateState::BlockHeader
                        };
                    } else {
                        self.state = InflateState::StoredCopy { remaining };
                        return Ok(());
                    }
                }
                InflateState::DynHeader => {
                    if !self.ensure_bits(14, input, in_pos) {
                        return Ok(());
                    }
                    let hdr = self.take_bits(14);
                    let hlit = (hdr & 0x1F) as usize + 257;
                    let hdist = ((hdr >> 5) & 0x1F) as usize + 1;
                    let hclen = ((hdr >> 10) & 0x0F) as usize + 4;
                    if hlit > NUM_ACTIVE_LITLEN_SYMS {
                        return Err(DeflateError::CorruptStream("HLIT exceeds 286 codes"));
                    }
                    self.dyn_cl_lens.fill(0);
                    if *in_pos + 32 <= input.len() {
                        let start_ip = *in_pos;
                        let mut ip = start_ip;
                        let mut bitbuf = self.bitbuf;
                        let mut bits = self.bits;
                        let mut cl_i = 0usize;
                        while cl_i < hclen {
                            if bits < 3 && ip + 8 <= input.len() {
                                let w = u64::from_le_bytes(input[ip..ip + 8].try_into().unwrap());
                                bitbuf |= w << bits;
                                ip += usize::from((63 - bits) >> 3);
                                bits |= 0x38;
                            }
                            self.dyn_cl_lens[CL_ORDER[cl_i]] = (bitbuf & 7) as u8;
                            bitbuf >>= 3;
                            bits -= 3;
                            cl_i += 1;
                        }
                        self.tables
                            .cl
                            .build(&self.dyn_cl_lens, TableKind::CodeLen)?;
                        let total = hlit + hdist;
                        let mut idx = 0usize;
                        let mut phase = DynTreePhase::Symbol;
                        while idx < total && ip + 16 <= input.len() {
                            if bits < 16 {
                                let w = u64::from_le_bytes(input[ip..ip + 8].try_into().unwrap());
                                bitbuf |= w << bits;
                                ip += usize::from((63 - bits) >> 3);
                                bits |= 0x38;
                            }
                            let entry = self.tables.cl.entries[(bitbuf & 0x7F) as usize];
                            let clen = entry_len(entry);
                            bitbuf >>= clen;
                            bits -= clen;
                            let sym = entry_value(entry) as u8;
                            if sym < 16 {
                                self.dyn_lens[idx] = sym;
                                idx += 1;
                            } else {
                                if sym == 16 && idx == 0 {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat at index 0",
                                    ));
                                }
                                let (val, base, eb) = match sym {
                                    16 => (self.dyn_lens[idx - 1], 3usize, 2u8),
                                    17 => (0u8, 3usize, 3u8),
                                    _ => (0u8, 11usize, 7u8),
                                };
                                let extra = (bitbuf & ((1u64 << eb) - 1)) as usize;
                                bitbuf >>= eb;
                                bits -= eb;
                                let rep = base + extra;
                                if idx + rep > total {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat overflows table",
                                    ));
                                }
                                self.dyn_lens[idx..idx + rep].fill(val);
                                idx += rep;
                                phase = DynTreePhase::Symbol;
                            }
                        }
                        *in_pos = ip;
                        self.bitbuf = bitbuf;
                        self.bits = bits;
                        self.reclaim_fast_bytes(in_pos, start_ip);
                        if idx >= total {
                            self.tables.build_dynamic(
                                &self.dyn_lens[..hlit],
                                &self.dyn_lens[hlit..total],
                            )?;
                            self.state = InflateState::DecodeSymbols(SymPhase::LitLen);
                        } else {
                            self.dyn_lens[idx..total].fill(0);
                            self.state = InflateState::DynTreeLens {
                                hlit,
                                total,
                                idx,
                                phase,
                            };
                        }
                    } else {
                        self.state = InflateState::DynCodeLens {
                            hlit,
                            hdist,
                            hclen,
                            idx: 0,
                        };
                    }
                }
                InflateState::DynCodeLens {
                    hlit,
                    hdist,
                    hclen,
                    mut idx,
                } => {
                    while idx < hclen {
                        if !self.ensure_bits(3, input, in_pos) {
                            self.state = InflateState::DynCodeLens {
                                hlit,
                                hdist,
                                hclen,
                                idx,
                            };
                            return Ok(());
                        }
                        self.dyn_cl_lens[CL_ORDER[idx]] = self.take_bits(3) as u8;
                        idx += 1;
                    }
                    self.tables
                        .cl
                        .build(&self.dyn_cl_lens, TableKind::CodeLen)?;
                    let total = hlit + hdist;
                    self.dyn_lens[..total].fill(0);
                    self.state = InflateState::DynTreeLens {
                        hlit,
                        total,
                        idx: 0,
                        phase: DynTreePhase::Symbol,
                    };
                }
                InflateState::DynTreeLens {
                    hlit,
                    total,
                    mut idx,
                    mut phase,
                } => {
                    while idx < total {
                        match phase {
                            DynTreePhase::Symbol => {
                                let Some(entry) = try_read_huffman(
                                    &self.tables.cl.entries,
                                    7,
                                    &mut self.bitbuf,
                                    &mut self.bits,
                                    input,
                                    in_pos,
                                ) else {
                                    self.state = InflateState::DynTreeLens {
                                        hlit,
                                        total,
                                        idx,
                                        phase,
                                    };
                                    return Ok(());
                                };
                                let sym = entry_value(entry) as u8;
                                match sym {
                                    0..=15 => {
                                        self.dyn_lens[idx] = sym;
                                        idx += 1;
                                    }
                                    16 => {
                                        if idx == 0 {
                                            return Err(DeflateError::CorruptStream(
                                                "code length repeat at index 0",
                                            ));
                                        }
                                        phase = DynTreePhase::RepeatExtra {
                                            code: 16,
                                            extra_bits: 2,
                                        };
                                    }
                                    17 => {
                                        phase = DynTreePhase::RepeatExtra {
                                            code: 17,
                                            extra_bits: 3,
                                        };
                                    }
                                    _ => {
                                        phase = DynTreePhase::RepeatExtra {
                                            code: 18,
                                            extra_bits: 7,
                                        };
                                    }
                                }
                            }
                            DynTreePhase::RepeatExtra { code, extra_bits } => {
                                if !self.ensure_bits(extra_bits, input, in_pos) {
                                    self.state = InflateState::DynTreeLens {
                                        hlit,
                                        total,
                                        idx,
                                        phase,
                                    };
                                    return Ok(());
                                }
                                let extra = self.take_bits(extra_bits) as usize;
                                let (val, rep) = match code {
                                    16 => (self.dyn_lens[idx - 1], 3 + extra),
                                    17 => (0u8, 3 + extra),
                                    _ => (0u8, 11 + extra),
                                };
                                if idx + rep > total {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat overflows table",
                                    ));
                                }
                                self.dyn_lens[idx..idx + rep].fill(val);
                                idx += rep;
                                phase = DynTreePhase::Symbol;
                            }
                        }
                    }
                    self.tables
                        .build_dynamic(&self.dyn_lens[..hlit], &self.dyn_lens[hlit..total])?;
                    self.state = InflateState::DecodeSymbols(SymPhase::LitLen);
                }
                InflateState::DecodeSymbols(mut sym_phase) => {
                    let mut try_fast = matches!(sym_phase, SymPhase::LitLen);

                    loop {
                        if try_fast {
                            try_fast = false;
                            let fast_limit = match self.max_output_bytes {
                                Some(lim) => usize::try_from(lim.saturating_sub(self.total_out))
                                    .unwrap_or(usize::MAX)
                                    .min(output.len()),
                                None => output.len(),
                            };
                            if *in_pos + 8 <= input.len() && *out_pos + 16 <= fast_limit {
                                let rem_out = fast_limit - *out_pos;
                                if rem_out <= SMALL_CHUNK_THRESHOLD {
                                    if *out_pos > *pushed_out {
                                        self.push_window_slice(&output[*pushed_out..*out_pos]);
                                        *pushed_out = *out_pos;
                                    }
                                    let (finished_block, next_phase) = self.decode_fast_to_window(
                                        input, in_pos, output, out_pos, pushed_out, rem_out,
                                    )?;
                                    if finished_block {
                                        self.state = if self.bfinal {
                                            InflateState::Done
                                        } else {
                                            InflateState::BlockHeader
                                        };
                                        break;
                                    }
                                    if let Some(phase) = next_phase {
                                        sym_phase = phase;
                                    }
                                } else if *out_pos + FASTLOOP_OUT_MARGIN <= fast_limit {
                                    let finished_block = self.decode_fast(
                                        input,
                                        in_pos,
                                        output,
                                        out_pos,
                                        *pushed_out,
                                        fast_limit,
                                    )?;
                                    if finished_block {
                                        self.state = if self.bfinal {
                                            InflateState::Done
                                        } else {
                                            InflateState::BlockHeader
                                        };
                                        break;
                                    }
                                }
                            }
                        }

                        match sym_phase {
                            SymPhase::PendingLiteral(b) => {
                                if *out_pos >= output.len() {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                }
                                self.check_output_budget(*out_pos, 1)?;
                                output[*out_pos] = b;
                                *out_pos += 1;
                                sym_phase = SymPhase::LitLen;
                                try_fast = true;
                            }
                            SymPhase::LitLen => {
                                let table: &[u32] = if self.use_fixed {
                                    &FIXED_LITLEN_TABLE.entries
                                } else {
                                    &self.tables.litlen.entries
                                };
                                let Some(entry) = try_read_huffman(
                                    table,
                                    11,
                                    &mut self.bitbuf,
                                    &mut self.bits,
                                    input,
                                    in_pos,
                                ) else {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                };
                                match entry_kind(entry) {
                                    KIND_LITERAL => {
                                        let b = entry_value(entry) as u8;
                                        if *out_pos >= output.len() {
                                            self.state = InflateState::DecodeSymbols(
                                                SymPhase::PendingLiteral(b),
                                            );
                                            return Ok(());
                                        }
                                        self.check_output_budget(*out_pos, 1)?;
                                        output[*out_pos] = b;
                                        *out_pos += 1;
                                    }
                                    KIND_EOB => {
                                        self.state = if self.bfinal {
                                            InflateState::Done
                                        } else {
                                            InflateState::BlockHeader
                                        };
                                        break;
                                    }
                                    KIND_INVALID => {
                                        return Err(DeflateError::CorruptStream(
                                            "invalid literal/length symbol",
                                        ));
                                    }
                                    _ => {
                                        let base = entry_value(entry);
                                        let extra_bits = entry_extra(entry);
                                        if extra_bits == 0 {
                                            sym_phase = SymPhase::Dist { match_len: base };
                                        } else {
                                            sym_phase = SymPhase::LenExtra { base, extra_bits };
                                        }
                                    }
                                }
                            }
                            SymPhase::LenExtra { base, extra_bits } => {
                                if !self.ensure_bits(extra_bits, input, in_pos) {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                }
                                let extra = self.take_bits(extra_bits) as usize;
                                sym_phase = SymPhase::Dist {
                                    match_len: base + extra,
                                };
                            }
                            SymPhase::Dist { match_len } => {
                                let table: &[u32] = if self.use_fixed {
                                    &FIXED_DIST_TABLE.entries
                                } else {
                                    &self.tables.dist.entries
                                };
                                let Some(entry) = try_read_huffman(
                                    table,
                                    9,
                                    &mut self.bitbuf,
                                    &mut self.bits,
                                    input,
                                    in_pos,
                                ) else {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                };
                                if entry_kind(entry) == KIND_INVALID {
                                    return Err(DeflateError::CorruptStream(
                                        "invalid distance symbol",
                                    ));
                                }
                                let base = entry_value(entry);
                                let extra_bits = entry_extra(entry);
                                if extra_bits == 0 {
                                    sym_phase = SymPhase::MatchCopy {
                                        dist: base,
                                        remaining: match_len,
                                    };
                                } else {
                                    sym_phase = SymPhase::DistExtra {
                                        match_len,
                                        base,
                                        extra_bits,
                                    };
                                }
                            }
                            SymPhase::DistExtra {
                                match_len,
                                base,
                                extra_bits,
                            } => {
                                if !self.ensure_bits(extra_bits, input, in_pos) {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                }
                                let dist = base + self.take_bits(extra_bits) as usize;
                                sym_phase = SymPhase::MatchCopy {
                                    dist,
                                    remaining: match_len,
                                };
                            }
                            SymPhase::MatchCopy { dist, remaining } => {
                                let space = output.len() - *out_pos;
                                if space == 0 {
                                    self.state = InflateState::DecodeSymbols(sym_phase);
                                    return Ok(());
                                }
                                let local_pos = *out_pos - *pushed_out;
                                if dist > self.window_size || dist > self.window_filled + local_pos
                                {
                                    return Err(DeflateError::CorruptStream(
                                        "distance exceeds decoded window",
                                    ));
                                }
                                let take = remaining.min(space);
                                self.check_output_budget(*out_pos, take)?;
                                self.copy_match_streaming(output, *out_pos, local_pos, dist, take);
                                *out_pos += take;
                                if take < remaining {
                                    self.state = InflateState::DecodeSymbols(SymPhase::MatchCopy {
                                        dist,
                                        remaining: remaining - take,
                                    });
                                    return Ok(());
                                }
                                sym_phase = SymPhase::LitLen;
                                try_fast = true;
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn decode_fast(
        &mut self,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
        pushed_out: usize,
        fast_limit: usize,
    ) -> Result<bool> {
        let tables: &InflateTables = if self.use_fixed {
            &FIXED_INFLATE_TABLES
        } else {
            &self.tables
        };
        let win_size = self.window_size;
        let win_filled = self.window_filled;
        let start_in_pos = *in_pos;
        let mut bitbuf = self.bitbuf;
        let mut bits = self.bits;
        let mut ip = *in_pos;
        let mut op = *out_pos;
        let mut hit_eob = false;
        let out_lim = &mut output[..fast_limit];

        'fast: while let Some(in_q) = input.get(ip..ip + 8) {
            let Some(out_win) = out_lim.get_mut(..op + FASTLOOP_OUT_MARGIN) else {
                break;
            };
            let word = u64::from_le_bytes(in_q.try_into().unwrap());
            bitbuf |= word << bits;
            ip += usize::from((63 - bits) >> 3);
            bits |= 0x38;

            let mut e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
            if (e & 0x80) != 0 {
                let l1 = (e & 0x1F) as u8;
                bitbuf >>= l1;
                bits -= l1;
                let lit_base = op;
                let lit_arr: &mut [u8; 16] =
                    (&mut out_win[lit_base..lit_base + 16]).try_into().unwrap();
                lit_arr[0..4].copy_from_slice(&(e >> 8).to_le_bytes());
                let mut loff = ((e & 0x60) >> 5) as usize;

                e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                if (e & 0x80) != 0 {
                    let l2 = (e & 0x1F) as u8;
                    bitbuf >>= l2;
                    bits -= l2;
                    lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                    loff += ((e & 0x60) >> 5) as usize;

                    e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                    if (e & 0x80) != 0 {
                        let l3 = (e & 0x1F) as u8;
                        bitbuf >>= l3;
                        bits -= l3;
                        lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                        loff += ((e & 0x60) >> 5) as usize;

                        e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                        if (e & 0x80) != 0 {
                            let l4 = (e & 0x1F) as u8;
                            bitbuf >>= l4;
                            bits -= l4;
                            lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                            op = lit_base + loff + (((e & 0x60) >> 5) as usize);
                            continue 'fast;
                        }
                    }
                }
                op = lit_base + loff;
                if bits < 48 {
                    let Some(in_q2) = input.get(ip..ip + 8) else {
                        break 'fast;
                    };
                    let w2 = u64::from_le_bytes(in_q2.try_into().unwrap());
                    bitbuf |= w2 << bits;
                    ip += usize::from((63 - bits) >> 3);
                    bits |= 0x38;
                }
            }

            let tag = e & 0xE0;
            let mlen = if tag == FAST_TAG_MATCH {
                let total_len = (e & 0x1F) as u8;
                let code_len = (e >> 8) & 0xF;
                let lextra = (e >> 12) & 0xF;
                let len = (e >> 16) as usize + (((bitbuf >> code_len) & mask64(lextra)) as usize);
                bitbuf >>= total_len;
                bits -= total_len;
                len
            } else if tag == FAST_TAG_SUBTABLE {
                let sub_off = (e >> 16) as usize;
                let sub_bits = (e >> 8) & 0xF;
                let se = tables.litlen.entries
                    [(sub_off + (((bitbuf >> 11) & mask64(sub_bits)) as usize)) & 4095];
                let sl = entry_len(se);
                bitbuf >>= sl;
                bits -= sl;
                match entry_kind(se) {
                    KIND_LITERAL => {
                        out_win[op] = entry_value(se) as u8;
                        op += 1;
                        continue 'fast;
                    }
                    KIND_EOB => {
                        hit_eob = true;
                        break 'fast;
                    }
                    _ => {
                        let lextra = u32::from(entry_extra(se)) & 15;
                        let len = entry_value(se) + ((bitbuf & mask64(lextra)) as usize);
                        bitbuf >>= lextra;
                        bits -= lextra as u8;
                        len
                    }
                }
            } else if tag == FAST_TAG_EOB {
                let l = (e & 0x1F) as u8;
                bitbuf >>= l;
                bits -= l;
                hit_eob = true;
                break 'fast;
            } else {
                *in_pos = ip;
                *out_pos = op;
                self.bits = bits;
                self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
                self.reclaim_fast_bytes(in_pos, start_in_pos);
                return Err(DeflateError::CorruptStream("invalid literal/length symbol"));
            };

            let de = tables.fast_dist[(bitbuf & 0x1FF) as usize];
            let dtag = de & 0xE0;
            let dist = if dtag == FAST_TAG_MATCH {
                let dtotal = (de & 0x1F) as u8;
                let dcode_len = (de >> 8) & 0xF;
                let dextra = (de >> 12) & 0xF;
                let d = (de >> 16) as usize + (((bitbuf >> dcode_len) & mask64(dextra)) as usize);
                bitbuf >>= dtotal;
                bits -= dtotal;
                d
            } else if dtag == FAST_TAG_SUBTABLE {
                let sub_off = (de >> 16) as usize;
                let sub_bits = (de >> 8) & 0xF;
                let sde = tables.dist.entries
                    [(sub_off + (((bitbuf >> 9) & mask64(sub_bits)) as usize)) & 2047];
                let dl = entry_len(sde);
                bitbuf >>= dl;
                bits -= dl;
                if entry_kind(sde) == KIND_INVALID {
                    *in_pos = ip;
                    *out_pos = op;
                    self.bits = bits;
                    self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
                    self.reclaim_fast_bytes(in_pos, start_in_pos);
                    return Err(DeflateError::CorruptStream("invalid distance symbol"));
                }
                let dextra = u32::from(entry_extra(sde)) & 15;
                let d = entry_value(sde) + ((bitbuf & mask64(dextra)) as usize);
                bitbuf >>= dextra;
                bits -= dextra as u8;
                d
            } else {
                *in_pos = ip;
                *out_pos = op;
                self.bits = bits;
                self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
                self.reclaim_fast_bytes(in_pos, start_in_pos);
                return Err(DeflateError::CorruptStream("invalid distance symbol"));
            };

            let local_op = op - pushed_out;
            if dist > win_size || dist > win_filled + local_op {
                *in_pos = ip;
                *out_pos = op;
                self.bits = bits;
                self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
                self.reclaim_fast_bytes(in_pos, start_in_pos);
                return Err(DeflateError::CorruptStream(
                    "distance exceeds decoded window",
                ));
            }
            if dist <= local_op {
                copy_match_fast(out_win, op, dist, mlen);
            } else {
                self.copy_match_streaming(out_win, op, local_pos_alias(local_op), dist, mlen);
            }
            op += mlen.min(MAX_MATCH);
        }

        *in_pos = ip;
        *out_pos = op;
        self.bits = bits;
        self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
        self.reclaim_fast_bytes(in_pos, start_in_pos);
        Ok(hit_eob)
    }

    #[inline(never)]
    fn decode_fast_to_window(
        &mut self,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
        pushed_out: &mut usize,
        max_out: usize,
    ) -> Result<(bool, Option<SymPhase>)> {
        self.ensure_window_space(max_out + FASTLOOP_OUT_MARGIN);
        let start_wpos = self.window_pos;
        let win_limit = start_wpos + max_out;
        let win_size = self.window_size;
        let win_filled = self.window_filled;
        let start_in_pos = *in_pos;
        let mut bitbuf = self.bitbuf;
        let mut bits = self.bits;
        let mut ip = *in_pos;
        let mut wp = start_wpos;
        let mut hit_eob = false;
        let mut next_phase: Option<SymPhase> = None;

        let tables: &InflateTables = if self.use_fixed {
            &FIXED_INFLATE_TABLES
        } else {
            &self.tables
        };

        'fast: while let Some(in_q) = input.get(ip..ip + 8) {
            if wp + 12 > win_limit {
                break;
            }
            let win_slice = &mut self.window[..wp + FASTLOOP_OUT_MARGIN];
            let word = u64::from_le_bytes(in_q.try_into().unwrap());
            bitbuf |= word << bits;
            ip += usize::from((63 - bits) >> 3);
            bits |= 0x38;

            let mut e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
            if (e & 0x80) != 0 {
                let l1 = (e & 0x1F) as u8;
                bitbuf >>= l1;
                bits -= l1;
                let lit_base = wp;
                let lit_arr: &mut [u8; 16] = (&mut win_slice[lit_base..lit_base + 16])
                    .try_into()
                    .unwrap();
                lit_arr[0..4].copy_from_slice(&(e >> 8).to_le_bytes());
                let mut loff = ((e & 0x60) >> 5) as usize;

                e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                if (e & 0x80) != 0 {
                    let l2 = (e & 0x1F) as u8;
                    bitbuf >>= l2;
                    bits -= l2;
                    lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                    loff += ((e & 0x60) >> 5) as usize;

                    e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                    if (e & 0x80) != 0 {
                        let l3 = (e & 0x1F) as u8;
                        bitbuf >>= l3;
                        bits -= l3;
                        lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                        loff += ((e & 0x60) >> 5) as usize;

                        e = tables.fast_litlen[(bitbuf & 0x7FF) as usize];
                        if (e & 0x80) != 0 {
                            let l4 = (e & 0x1F) as u8;
                            bitbuf >>= l4;
                            bits -= l4;
                            lit_arr[loff..loff + 4].copy_from_slice(&(e >> 8).to_le_bytes());
                            wp = lit_base + loff + (((e & 0x60) >> 5) as usize);
                            continue 'fast;
                        }
                    }
                }
                wp = lit_base + loff;
                if bits < 48 {
                    let Some(in_q2) = input.get(ip..ip + 8) else {
                        break 'fast;
                    };
                    let w2 = u64::from_le_bytes(in_q2.try_into().unwrap());
                    bitbuf |= w2 << bits;
                    ip += usize::from((63 - bits) >> 3);
                    bits |= 0x38;
                }
            }

            let tag = e & 0xE0;
            let mlen = if tag == FAST_TAG_MATCH {
                let total_len = (e & 0x1F) as u8;
                let code_len = (e >> 8) & 0xF;
                let lextra = (e >> 12) & 0xF;
                let len = (e >> 16) as usize + (((bitbuf >> code_len) & mask64(lextra)) as usize);
                bitbuf >>= total_len;
                bits -= total_len;
                len
            } else if tag == FAST_TAG_SUBTABLE {
                let sub_off = (e >> 16) as usize;
                let sub_bits = (e >> 8) & 0xF;
                let se = tables.litlen.entries
                    [(sub_off + (((bitbuf >> 11) & mask64(sub_bits)) as usize)) & 4095];
                let sl = entry_len(se);
                bitbuf >>= sl;
                bits -= sl;
                match entry_kind(se) {
                    KIND_LITERAL => {
                        win_slice[wp] = entry_value(se) as u8;
                        wp += 1;
                        continue 'fast;
                    }
                    KIND_EOB => {
                        hit_eob = true;
                        break 'fast;
                    }
                    _ => {
                        let lextra = u32::from(entry_extra(se)) & 15;
                        let len = entry_value(se) + ((bitbuf & mask64(lextra)) as usize);
                        bitbuf >>= lextra;
                        bits -= lextra as u8;
                        len
                    }
                }
            } else if tag == FAST_TAG_EOB {
                let l = (e & 0x1F) as u8;
                bitbuf >>= l;
                bits -= l;
                hit_eob = true;
                break 'fast;
            } else {
                return self.abort_window_fast(
                    ip,
                    start_in_pos,
                    start_wpos,
                    wp,
                    bits,
                    bitbuf,
                    in_pos,
                    out_pos,
                    pushed_out,
                    output,
                    "invalid literal/length symbol",
                );
            };

            let de = tables.fast_dist[(bitbuf & 0x1FF) as usize];
            let dtag = de & 0xE0;
            let dist = if dtag == FAST_TAG_MATCH {
                let dtotal = (de & 0x1F) as u8;
                let dcode_len = (de >> 8) & 0xF;
                let dextra = (de >> 12) & 0xF;
                let d = (de >> 16) as usize + (((bitbuf >> dcode_len) & mask64(dextra)) as usize);
                bitbuf >>= dtotal;
                bits -= dtotal;
                d
            } else if dtag == FAST_TAG_SUBTABLE {
                let sub_off = (de >> 16) as usize;
                let sub_bits = (de >> 8) & 0xF;
                let sde = tables.dist.entries
                    [(sub_off + (((bitbuf >> 9) & mask64(sub_bits)) as usize)) & 2047];
                let dl = entry_len(sde);
                bitbuf >>= dl;
                bits -= dl;
                if entry_kind(sde) == KIND_INVALID {
                    return self.abort_window_fast(
                        ip,
                        start_in_pos,
                        start_wpos,
                        wp,
                        bits,
                        bitbuf,
                        in_pos,
                        out_pos,
                        pushed_out,
                        output,
                        "invalid distance symbol",
                    );
                }
                let dextra = u32::from(entry_extra(sde)) & 15;
                let d = entry_value(sde) + ((bitbuf & mask64(dextra)) as usize);
                bitbuf >>= dextra;
                bits -= dextra as u8;
                d
            } else {
                return self.abort_window_fast(
                    ip,
                    start_in_pos,
                    start_wpos,
                    wp,
                    bits,
                    bitbuf,
                    in_pos,
                    out_pos,
                    pushed_out,
                    output,
                    "invalid distance symbol",
                );
            };

            let written_so_far = wp - start_wpos;
            if dist > win_size || dist > win_filled + written_so_far {
                return self.abort_window_fast(
                    ip,
                    start_in_pos,
                    start_wpos,
                    wp,
                    bits,
                    bitbuf,
                    in_pos,
                    out_pos,
                    pushed_out,
                    output,
                    "distance exceeds decoded window",
                );
            }
            let mlen = mlen.min(MAX_MATCH);
            if wp + mlen <= win_limit {
                copy_match_fast(win_slice, wp, dist, mlen);
                wp += mlen;
            } else {
                let take = win_limit - wp;
                copy_match_fast(win_slice, wp, dist, take);
                wp += take;
                next_phase = Some(SymPhase::MatchCopy {
                    dist,
                    remaining: mlen - take,
                });
                break 'fast;
            }
        }

        let produced = wp - start_wpos;
        if produced > 0 {
            output[*out_pos..*out_pos + produced].copy_from_slice(&self.window[start_wpos..wp]);
            *out_pos += produced;
            *pushed_out = *out_pos;
            self.window_pos = wp;
            self.window_filled = (self.window_filled + produced).min(self.window_size);
        }
        *in_pos = ip;
        self.bits = bits;
        self.bitbuf = bitbuf & mask64(u32::from(bits & 63));
        self.reclaim_fast_bytes(in_pos, start_in_pos);
        Ok((hit_eob, next_phase))
    }

    #[allow(clippy::too_many_arguments)]
    fn abort_window_fast(
        &mut self,
        ip: usize,
        start_in_pos: usize,
        start_wpos: usize,
        wp: usize,
        bits: u8,
        bitbuf: u64,
        in_pos: &mut usize,
        out_pos: &mut usize,
        pushed_out: &mut usize,
        output: &mut [u8],
        msg: &'static str,
    ) -> Result<(bool, Option<SymPhase>)> {
        let produced = wp - start_wpos;
        if produced > 0 {
            output[*out_pos..*out_pos + produced].copy_from_slice(&self.window[start_wpos..wp]);
            *out_pos += produced;
            *pushed_out = *out_pos;
            self.window_pos = wp;
            self.window_filled = (self.window_filled + produced).min(self.window_size);
        }
        *in_pos = ip;
        self.bits = bits;
        self.bitbuf = bitbuf & ((1u64 << bits) - 1);
        self.reclaim_fast_bytes(in_pos, start_in_pos);
        Err(DeflateError::CorruptStream(msg))
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
const fn local_pos_alias(x: usize) -> usize {
    x
}

#[cfg(test)]
mod tests {
    #[test]
    fn fixed_tables_const_build_matches_runtime() {
        let rt = super::InflateTables::new_fixed();
        assert_eq!(
            rt.fast_litlen[0],
            super::FIXED_INFLATE_TABLES.fast_litlen[0]
        );
        assert_eq!(rt.fast_dist[0], super::FIXED_INFLATE_TABLES.fast_dist[0]);
    }
}
