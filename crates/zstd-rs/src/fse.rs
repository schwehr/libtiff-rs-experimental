// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Finite State Entropy (FSE) bitstreams, normalized table coding, and state machines.

use crate::error::Error;

/// Maximum FSE `tableLog` allowed in Zstandard (`9`, table size `512`).
pub const FSE_MAX_TABLELOG: u8 = 9;

/// Minimum FSE `tableLog` allowed in Zstandard (`5`, table size `32`).
pub const FSE_MIN_TABLELOG: u8 = 5;

/// Forward LSB-first bitstream reader for FSE `NCount` headers.
pub struct BitReaderFwd<'a> {
    bytes: &'a [u8],
    bits_consumed: usize,
}

impl<'a> BitReaderFwd<'a> {
    /// Creates a forward bitstream reader over `bytes`.
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            bits_consumed: 0,
        }
    }

    /// Reads `n` bits (`0..=24`) LSB-first, returning an error if fewer than `n` bits remain.
    pub fn read_bits(&mut self, n: u8) -> Result<u32, Error> {
        if n == 0 {
            return Ok(0);
        }
        let total_bits = self.bytes.len() * 8;
        let end_bit = self.bits_consumed + usize::from(n);
        if end_bit > total_bits {
            return Err(Error::UnexpectedEof);
        }
        let byte_idx = self.bits_consumed >> 3;
        let bit_off = (self.bits_consumed & 7) as u32;
        let mut raw: u64 = 0;
        let avail_bytes = (self.bytes.len() - byte_idx).min(4);
        for i in 0..avail_bytes {
            raw |= u64::from(self.bytes[byte_idx + i]) << (i * 8);
        }
        self.bits_consumed = end_bit;
        let mask = (1u64 << n) - 1;
        Ok(((raw >> bit_off) & mask) as u32)
    }

    /// Total number of whole bytes touched by bits consumed so far.
    #[must_use]
    pub fn bytes_consumed(&self) -> usize {
        self.bits_consumed.div_ceil(8)
    }
}

/// Forward LSB-first bitstream writer for FSE `NCount` headers.
pub struct BitWriterFwd {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

impl BitWriterFwd {
    /// Creates an empty forward bit writer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    /// Appends the low `n` bits (`0..=32`) of `val` LSB-first.
    pub fn write_bits(&mut self, val: u32, n: u8) {
        if n == 0 {
            return;
        }
        let masked = u64::from(val) & ((1u64 << n) - 1);
        self.bit_buf |= masked << self.bit_count;
        self.bit_count += n;
        while self.bit_count >= 8 {
            self.buf.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
    }

    /// Flushes any partial byte (zero-padded) and appends all written bytes to `out`.
    pub fn finish_into(mut self, out: &mut Vec<u8>) {
        if self.bit_count > 0 {
            self.buf.push((self.bit_buf & 0xFF) as u8);
        }
        out.extend_from_slice(&self.buf);
    }
}

impl Default for BitWriterFwd {
    fn default() -> Self {
        Self::new()
    }
}

/// Backward bitstream reader used for Zstandard sequence and Huffman streams.
///
/// Uses a 64-bit `u64::from_le_bytes` sliding window matching `libzstd` `BIT_DStream_t`
/// semantics for branch-free fast refills (`reload_fast`) and exact depletion tracking.
pub struct BitReaderRev<'a> {
    bytes: &'a [u8],
    ptr: usize,
    bit_container: u64,
    bits_consumed: u32,
    bits_limit: u32,
}

impl<'a> BitReaderRev<'a> {
    /// Initializes a backward bitstream reader, locating and discarding the sentinel `1` bit
    /// in the final byte of `bytes`.
    #[inline]
    pub fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        let last = bytes[bytes.len() - 1];
        if last == 0 {
            return Err(Error::Corruption("backward bitstream ends with zero byte"));
        }
        let valid_bits = last.ilog2();
        let bits_consumed = 8 - valid_bits;
        if bytes.len() >= 8 {
            let ptr = bytes.len() - 8;
            let chunk: [u8; 8] = bytes[ptr..ptr + 8].try_into().unwrap();
            Ok(Self {
                bytes,
                ptr,
                bit_container: u64::from_le_bytes(chunk),
                bits_consumed,
                bits_limit: 64,
            })
        } else {
            let mut tmp = [0u8; 8];
            let pad = 8 - bytes.len();
            tmp[pad..].copy_from_slice(bytes);
            Ok(Self {
                bytes,
                ptr: 0,
                bit_container: u64::from_le_bytes(tmp),
                bits_consumed,
                bits_limit: (bytes.len() as u32) * 8,
            })
        }
    }

    /// Returns `true` when at least 8 bytes remain before `ptr` (`reload_fast` is valid).
    #[inline]
    #[must_use]
    pub fn ptr_ge_8(&self) -> bool {
        self.ptr >= 8
    }

    /// Returns current byte pointer offset for register-resident fast loops.
    #[inline]
    #[must_use]
    pub fn ptr(&self) -> usize {
        self.ptr
    }

    /// Extracts raw register state `(bit_container, bits_consumed, ptr, bytes)` for tight loops.
    #[inline]
    #[must_use]
    pub fn raw_parts(&self) -> (u64, u32, usize, &'a [u8]) {
        (self.bit_container, self.bits_consumed, self.ptr, self.bytes)
    }

    /// Restores register state `(bit_container, bits_consumed, ptr)` back into `self`.
    #[inline]
    pub fn set_raw_parts(&mut self, bit_container: u64, bits_consumed: u32, ptr: usize) {
        self.bit_container = bit_container;
        self.bits_consumed = bits_consumed;
        self.ptr = ptr;
    }

    /// Performs a single branch-free 64-bit unaligned reload when `self.ptr >= 8`.
    /// After this returns, `self.bits_consumed <= 7`, guaranteeing >= 57 buffered unread bits.
    #[inline]
    pub fn reload_fast(&mut self) {
        let step = (self.bits_consumed >> 3) as usize;
        self.ptr -= step;
        self.bits_consumed &= 7;
        let chunk: [u8; 8] = self.bytes[self.ptr..self.ptr + 8].try_into().unwrap();
        self.bit_container = u64::from_le_bytes(chunk);
    }

    #[inline]
    fn refill_tail(&mut self) {
        if self.ptr > 0 && self.bits_consumed >= 8 {
            let step = self.ptr.min((self.bits_consumed >> 3) as usize);
            self.ptr -= step;
            self.bits_consumed -= (step as u32) * 8;
            let chunk: [u8; 8] = self.bytes[self.ptr..self.ptr + 8].try_into().unwrap();
            self.bit_container = u64::from_le_bytes(chunk);
        }
    }

    /// Ensures at least `n` bits (`<= 56`) are buffered when available in the underlying slice.
    #[inline]
    pub fn ensure(&mut self, n: u8) {
        if self.bits_limit.saturating_sub(self.bits_consumed) < u32::from(n) {
            if self.ptr >= 8 {
                self.reload_fast();
            } else {
                self.refill_tail();
            }
        }
    }

    /// Peeks top 11 bits when caller guarantees >= 11 bits are buffered (`(bit_container << bits_consumed) >> 53`).
    #[inline]
    #[must_use]
    pub fn peek_fast_11(&self) -> usize {
        ((self.bit_container << self.bits_consumed) >> 53) as usize
    }

    /// Reads `n` (`0..=32`) bits when caller guarantees >= `n` bits are currently buffered.
    #[inline]
    pub fn read_bits_unchecked(&mut self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        let val = ((self.bit_container << self.bits_consumed) >> (64 - u32::from(n))) as u32;
        self.bits_consumed += u32::from(n);
        val
    }

    /// Reads `n` bits (`0..=32`) from the backward stream, checking for EOF.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32, Error> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n);
        if self.bits_limit.saturating_sub(self.bits_consumed) < u32::from(n) {
            return Err(Error::UnexpectedEof);
        }
        let val = ((self.bit_container << self.bits_consumed) >> (64 - u32::from(n))) as u32;
        self.bits_consumed += u32::from(n);
        Ok(val)
    }

    /// Peeks `n` bits (`1..=16`), zero-padding on the right if fewer than `n` bits remain,
    /// returning `(padded_bits, available_bits)`.
    #[inline]
    pub fn peek_padded(&mut self, n: u8) -> (u32, u8) {
        self.ensure(n);
        let avail = self.bits_limit.saturating_sub(self.bits_consumed);
        if avail == 0 {
            return (0, 0);
        }
        let val = ((self.bit_container << self.bits_consumed) >> (64 - u32::from(n))) as u32;
        (val, (avail.min(u32::from(n))) as u8)
    }

    /// Consumes `n` bits previously peeked via [`Self::peek_padded`] or [`Self::peek_fast_masked`].
    #[inline]
    pub fn consume(&mut self, n: u8) {
        self.bits_consumed += u32::from(n);
    }

    /// Returns total unread bits remaining in the stream.
    #[inline]
    #[must_use]
    pub fn bits_remaining(&self) -> usize {
        self.ptr * 8 + (self.bits_limit.saturating_sub(self.bits_consumed) as usize)
    }

    /// Returns `true` iff every bit of the backward stream has been consumed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ptr == 0 && self.bits_consumed >= self.bits_limit
    }
}

#[inline]
fn rev_write_bits_core(bit_buf: &mut u64, bit_count: &mut u8, out: &mut Vec<u8>, val: u32, n: u8) {
    if n == 0 {
        return;
    }
    let masked = u64::from(val) & ((1u64 << n) - 1);
    *bit_buf |= masked << *bit_count;
    *bit_count += n;
    if *bit_count >= 32 {
        out.extend_from_slice(&(*bit_buf as u32).to_le_bytes());
        *bit_buf >>= 32;
        *bit_count -= 32;
    }
}

#[inline]
fn rev_finish_core(bit_buf: &mut u64, bit_count: &mut u8, out: &mut Vec<u8>) {
    *bit_buf |= 1u64 << *bit_count;
    *bit_count += 1;
    while *bit_count > 0 {
        out.push((*bit_buf & 0xFF) as u8);
        *bit_buf >>= 8;
        *bit_count = bit_count.saturating_sub(8);
    }
}

/// Backward bitstream writer producing bytes readable by [`BitReaderRev`].
pub struct BitWriterRev {
    buf: Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

impl BitWriterRev {
    /// Creates an empty backward bitstream writer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    /// Appends the low `n` bits (`0..=32`) of `val` into the stream.
    #[inline]
    pub fn write_bits(&mut self, val: u32, n: u8) {
        rev_write_bits_core(
            &mut self.bit_buf,
            &mut self.bit_count,
            &mut self.buf,
            val,
            n,
        );
    }

    /// Writes the sentinel `1` bit, flushes all remaining bytes, and appends to `out`.
    pub fn finish_into(mut self, out: &mut Vec<u8>) {
        rev_finish_core(&mut self.bit_buf, &mut self.bit_count, &mut self.buf);
        out.extend_from_slice(&self.buf);
    }
}

impl Default for BitWriterRev {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-allocation backward bitstream writer appending directly into a caller-owned `Vec<u8>`.
pub struct BitWriterRevTarget<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

impl<'a> BitWriterRevTarget<'a> {
    /// Creates a backward bit writer appending directly into `out`.
    #[inline]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    /// Appends the low `n` bits (`0..=32`) of `val` directly into `out`.
    #[inline]
    pub fn write_bits(&mut self, val: u32, n: u8) {
        rev_write_bits_core(&mut self.bit_buf, &mut self.bit_count, self.out, val, n);
    }

    /// Writes the sentinel `1` bit and flushes all remaining bytes into `out`.
    #[inline]
    pub fn finish(mut self) {
        rev_finish_core(&mut self.bit_buf, &mut self.bit_count, self.out);
    }
}

/// One decoding cell in an FSE `DTable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FseEntry {
    /// Output symbol associated with this state.
    pub symbol: u8,
    /// Number of bits to read for the state transition.
    pub nb_bits: u8,
    /// Base state index added to the read bits.
    pub next_base: u16,
}

/// Decoded FSE probability table and state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FseTable {
    table_log: u8,
    entries: Vec<FseEntry>,
}

#[inline]
fn load_u64_padded(src: &[u8], off: usize) -> u64 {
    if off + 8 <= src.len() {
        u64::from_le_bytes(src[off..off + 8].try_into().unwrap())
    } else {
        let mut raw = 0u64;
        let rem = src.len().saturating_sub(off).min(8);
        for i in 0..rem {
            raw |= u64::from(src[off + i]) << (i * 8);
        }
        raw
    }
}

/// Decodes an RFC 8878 FSE `NCount` header into `norm[..=max_symbol]`,
/// returning `(header_bytes_consumed, norm_len, table_log)`.
pub(crate) fn decode_ncount_into(
    src: &[u8],
    max_symbol: usize,
    max_table_log: u8,
    norm: &mut [i16],
) -> Result<(usize, usize, u8), Error> {
    if max_symbol > 255 || max_symbol >= norm.len() {
        return Err(Error::Corruption("FSE max_symbol exceeds 255"));
    }
    if src.len() < 2 {
        return Err(Error::UnexpectedEof);
    }
    let norm_len = max_symbol + 1;
    norm[..norm_len].fill(0);

    let total_bits = src.len() * 8;
    let mut bit_pos: usize = 0;
    let mut win_byte: usize = 0;
    let mut win: u64 = load_u64_padded(src, 0);

    #[inline(always)]
    fn refill(src: &[u8], bit_pos: usize, win_byte: &mut usize, win: &mut u64) {
        if bit_pos - (*win_byte << 3) > 40 {
            *win_byte = bit_pos >> 3;
            *win = load_u64_padded(src, *win_byte);
        }
    }

    let table_log = ((win as u8) & 0x0F) + FSE_MIN_TABLELOG;
    bit_pos += 4;
    if table_log > max_table_log {
        return Err(Error::Corruption("FSE tableLog exceeds maximum"));
    }

    let mut remaining = (1i32 << table_log) + 1;
    let mut threshold = 1i32 << table_log;
    let mut nb_bits = table_log + 1;
    let mut sym = 0usize;
    let mut previous_zero = false;

    while remaining > 1 {
        if previous_zero {
            loop {
                refill(src, bit_pos, &mut win_byte, &mut win);
                if bit_pos + 2 > total_bits {
                    return Err(Error::UnexpectedEof);
                }
                let repeat = ((win >> (bit_pos - (win_byte << 3))) & 3) as usize;
                bit_pos += 2;
                sym += repeat;
                if sym > max_symbol {
                    return Err(Error::Corruption("FSE NCount symbol exceeds maximum"));
                }
                if repeat < 3 {
                    break;
                }
            }
            previous_zero = false;
            continue;
        }
        if sym > max_symbol {
            return Err(Error::Corruption("FSE NCount symbol exceeds maximum"));
        }

        refill(src, bit_pos, &mut win_byte, &mut win);
        let n_lo = nb_bits - 1;
        if bit_pos + usize::from(n_lo) > total_bits {
            return Err(Error::UnexpectedEof);
        }
        let sh = bit_pos - (win_byte << 3);
        let mask_lo = (1i32 << n_lo) - 1;
        let max_val = (2 * threshold - 1) - remaining;
        let low = ((win >> sh) as i32) & mask_lo;
        bit_pos += usize::from(n_lo);
        let mut count = if low < max_val {
            low
        } else {
            if bit_pos + 1 > total_bits {
                return Err(Error::UnexpectedEof);
            }
            let high = ((win >> (sh + usize::from(n_lo))) as i32) & 1;
            bit_pos += 1;
            let raw = low | (high << n_lo);
            if raw >= threshold {
                raw - max_val
            } else {
                raw
            }
        };
        count -= 1;

        remaining -= count.abs();
        norm[sym] = count as i16;
        previous_zero = count == 0;
        sym += 1;

        while remaining < threshold && nb_bits > 1 {
            nb_bits -= 1;
            threshold >>= 1;
        }
    }

    Ok((bit_pos.div_ceil(8), norm_len, table_log))
}

impl FseTable {
    /// Creates an empty placeholder FSE table for workspace reuse.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            table_log: 0,
            entries: Vec::new(),
        }
    }

    /// Creates a single-symbol RLE FSE table emitting `symbol` on every step.
    #[must_use]
    pub fn rle(symbol: u8) -> Self {
        Self {
            table_log: 0,
            entries: vec![FseEntry {
                symbol,
                nb_bits: 0,
                next_base: 0,
            }],
        }
    }

    /// Overwrites this table in place as a single-symbol RLE table without allocating.
    #[inline]
    pub fn set_rle(&mut self, symbol: u8) {
        self.table_log = 0;
        self.entries.clear();
        self.entries.push(FseEntry {
            symbol,
            nb_bits: 0,
            next_base: 0,
        });
    }

    /// Returns the table accuracy log (`0` for RLE, `5..=9` for FSE).
    #[must_use]
    pub fn table_log(&self) -> u8 {
        self.table_log
    }

    /// Returns the backing slice of decoding cells (`len == 1 << table_log`).
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[FseEntry] {
        &self.entries
    }

    /// Returns the entry for `state`.
    #[inline]
    #[must_use]
    pub fn entry(&self, state: usize) -> FseEntry {
        self.entries[state]
    }

    /// Rebuilds this FSE decoding table in place from `norm` without reallocating if capacity suffices.
    pub fn reset_from_normalized(&mut self, norm: &[i16], table_log: u8) -> Result<(), Error> {
        if !(FSE_MIN_TABLELOG..=FSE_MAX_TABLELOG).contains(&table_log) {
            return Err(Error::Corruption("FSE tableLog out of bounds"));
        }
        if norm.len() > 256 {
            return Err(Error::Corruption("FSE alphabet exceeds 256 symbols"));
        }
        let table_size = 1usize << table_log;
        let mut sum_abs = 0usize;
        for &c in norm {
            if c < -1 {
                return Err(Error::Corruption("invalid negative FSE normalized count"));
            }
            let abs_c = if c == -1 { 1usize } else { c as usize };
            sum_abs = sum_abs.saturating_add(abs_c);
        }
        if sum_abs != table_size {
            return Err(Error::Corruption(
                "FSE normalized counts do not sum to table size",
            ));
        }

        let mut syms_small = [0u8; 64];
        let mut syms_large = [0u8; 512];
        let syms: &mut [u8] = if table_size <= 64 {
            &mut syms_small[..table_size]
        } else {
            &mut syms_large[..table_size]
        };
        let mut next_small = [0u16; 64];
        let mut next_large = [0u16; 256];
        let next_state: &mut [u16] = if norm.len() <= 64 {
            &mut next_small[..norm.len()]
        } else {
            &mut next_large[..norm.len()]
        };
        let mut high_threshold = table_size;

        for (sym_idx, &c) in norm.iter().enumerate() {
            if c == -1 {
                high_threshold -= 1;
                syms[high_threshold] = sym_idx as u8;
                next_state[sym_idx] = 1;
            } else if c > 0 {
                next_state[sym_idx] = c as u16;
            }
        }

        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mask = table_size - 1;
        let mut pos = 0usize;
        if high_threshold == table_size {
            for (sym_idx, &c) in norm.iter().enumerate() {
                if c <= 0 {
                    continue;
                }
                for _ in 0..c {
                    syms[pos] = sym_idx as u8;
                    pos = (pos + step) & mask;
                }
            }
        } else {
            for (sym_idx, &c) in norm.iter().enumerate() {
                if c <= 0 {
                    continue;
                }
                for _ in 0..c {
                    syms[pos] = sym_idx as u8;
                    pos = (pos + step) & mask;
                    while pos >= high_threshold {
                        pos = (pos + step) & mask;
                    }
                }
            }
        }

        self.table_log = table_log;
        self.entries.resize(
            table_size,
            FseEntry {
                symbol: 0,
                nb_bits: 0,
                next_base: 0,
            },
        );
        for (dst, &sym) in self.entries[..table_size]
            .iter_mut()
            .zip(&syms[..table_size])
        {
            let ns = next_state[usize::from(sym)];
            next_state[usize::from(sym)] = ns + 1;
            let high_bit = 15 - (ns.leading_zeros() as u8);
            let nb_bits = table_log - high_bit;
            let next_base = ((usize::from(ns) << nb_bits) - table_size) as u16;
            *dst = FseEntry {
                symbol: sym,
                nb_bits,
                next_base,
            };
        }

        Ok(())
    }

    /// Builds an FSE decoding table from normalized counts (`-1` for low-probability symbols,
    /// `0` for absent, `>0` for proportional frequency) whose absolute sum equals `1 << table_log`.
    pub fn from_normalized(norm: &[i16], table_log: u8) -> Result<Self, Error> {
        let mut table = Self::empty();
        table.reset_from_normalized(norm, table_log)?;
        Ok(table)
    }

    /// Parses an RFC 8878 FSE `NCount` header from `src` in place, returning header bytes consumed.
    pub fn decode_header_into(
        &mut self,
        src: &[u8],
        max_symbol: usize,
        max_table_log: u8,
    ) -> Result<usize, Error> {
        if max_symbol < 64 {
            let mut norm = [0i16; 64];
            let (header_bytes, norm_len, table_log) =
                decode_ncount_into(src, max_symbol, max_table_log, &mut norm)?;
            self.reset_from_normalized(&norm[..norm_len], table_log)?;
            Ok(header_bytes)
        } else {
            let mut norm = [0i16; 256];
            let (header_bytes, norm_len, table_log) =
                decode_ncount_into(src, max_symbol, max_table_log, &mut norm)?;
            self.reset_from_normalized(&norm[..norm_len], table_log)?;
            Ok(header_bytes)
        }
    }

    /// Parses an RFC 8878 FSE `NCount` header from `src`, validating symbol range and `max_table_log`,
    /// returning `(table, header_bytes_consumed)`.
    pub fn decode_header(
        src: &[u8],
        max_symbol: usize,
        max_table_log: u8,
    ) -> Result<(Self, usize), Error> {
        let mut table = Self::empty();
        let header_bytes = table.decode_header_into(src, max_symbol, max_table_log)?;
        Ok((table, header_bytes))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FseCData {
    pub(crate) state_table: [u16; 512],
    pub(crate) sym_delta: [u64; 256],
    cumul: [u16; 257],
}

impl FseCData {
    fn zeroed() -> Self {
        Self {
            state_table: [0u16; 512],
            sym_delta: [0u64; 256],
            cumul: [0u16; 257],
        }
    }

    #[inline]
    pub(crate) fn encode_raw(&self, state: u32, symbol: u8) -> (u32, u32, u8) {
        let info = self.sym_delta[usize::from(symbol)];
        let dnb = info as u32;
        let dfs = (info >> 32) as i32;
        let nb_bits_out = ((state + dnb) >> 16) as u8;
        let sub_state = (state >> nb_bits_out) as i32;
        let idx = ((sub_state + dfs) as usize) & 511;
        (u32::from(self.state_table[idx]), state, nb_bits_out)
    }
}

/// FSE compression table corresponding to a normalized probability distribution.
#[derive(Debug, Clone)]
pub struct FseCTable {
    table_log: u8,
    data: Box<FseCData>,
}

impl FseCTable {
    /// Creates an empty placeholder FSE compression table for workspace reuse.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            table_log: 0,
            data: Box::new(FseCData::zeroed()),
        }
    }

    /// Creates a dummy RLE sequence compression table (`table_log = 0`, 0 bits per transition).
    #[must_use]
    pub(crate) fn dummy_rle() -> Self {
        Self::empty()
    }

    /// Rebuilds this FSE compression table in place from normalized counts (`sum(|norm|) == 1 << table_log`).
    pub fn reset_from_normalized(&mut self, norm: &[i16], table_log: u8) -> Result<(), Error> {
        if !(FSE_MIN_TABLELOG..=FSE_MAX_TABLELOG).contains(&table_log) {
            return Err(Error::Corruption("FSE CTable tableLog out of bounds"));
        }
        if norm.len() > 256 {
            return Err(Error::Corruption("FSE CTable alphabet exceeds 256 symbols"));
        }
        let table_size = 1usize << table_log;
        let max_sym = norm.len();
        let mut total = 0usize;
        for (i, &c) in norm.iter().enumerate() {
            self.data.cumul[i] = total as u16;
            if c == -1 {
                total += 1;
            } else if c > 0 {
                total += c as usize;
            }
        }
        self.data.cumul[max_sym] = total as u16;
        if total != table_size {
            return Err(Error::Corruption("FSE CTable normalized sum mismatch"));
        }

        let mut table_syms = [0u8; 512];
        let mut high_threshold = table_size;
        for (i, &c) in norm.iter().enumerate() {
            if c == -1 {
                high_threshold -= 1;
                table_syms[high_threshold] = i as u8;
            }
        }

        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mask = table_size - 1;
        let mut pos = 0usize;
        for (i, &c) in norm.iter().enumerate() {
            if c <= 0 {
                continue;
            }
            for _ in 0..c {
                table_syms[pos] = i as u8;
                pos = (pos + step) & mask;
                while pos >= high_threshold {
                    pos = (pos + step) & mask;
                }
            }
        }

        let mut next_pos = [0u16; 257];
        next_pos[..=max_sym].copy_from_slice(&self.data.cumul[..=max_sym]);
        for (slot, &sym) in table_syms[..table_size].iter().enumerate() {
            let idx = usize::from(next_pos[usize::from(sym)]);
            next_pos[usize::from(sym)] += 1;
            self.data.state_table[idx & 511] = (table_size + slot) as u16;
        }

        self.data.sym_delta[..max_sym].fill(0);
        for (i, &c) in norm.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let count = if c == -1 { 1usize } else { c as usize };
            let dfs = i32::from(self.data.cumul[i]) - (count as i32);
            let dnb = if count == table_size {
                0u32
            } else {
                let high_bit = usize::BITS - 1 - count.leading_zeros();
                let max_bits_out = u32::from(table_log) - high_bit;
                let min_state_plus = count << max_bits_out;
                (max_bits_out << 16) - (min_state_plus as u32)
            };
            self.data.sym_delta[i] = u64::from(dnb) | (u64::from(dfs as u32) << 32);
        }
        self.table_log = table_log;
        Ok(())
    }

    /// Builds an FSE compression table from normalized counts (`sum(|norm|) == 1 << table_log`).
    pub fn from_normalized(norm: &[i16], table_log: u8) -> Result<Self, Error> {
        let mut ct = Self::empty();
        ct.reset_from_normalized(norm, table_log)?;
        Ok(ct)
    }

    /// Returns the accuracy log of this table.
    #[must_use]
    pub fn table_log(&self) -> u8 {
        self.table_log
    }

    #[inline]
    pub(crate) fn cdata(&self) -> &FseCData {
        &self.data
    }

    /// Initializes an encoder state value for `symbol` (guaranteed `nbBits >= 1` when decoded).
    #[inline]
    #[must_use]
    pub fn init_state(&self, symbol: u8) -> u32 {
        let idx = usize::from(self.data.cumul[usize::from(symbol)]) & 511;
        u32::from(self.data.state_table[idx])
    }

    /// Encodes `symbol` from `state`, writing transition bits to `writer` and returning the new state.
    #[inline]
    #[must_use]
    pub fn encode_symbol(&self, state: u32, symbol: u8, writer: &mut BitWriterRev) -> u32 {
        let info = self.data.sym_delta[usize::from(symbol)];
        let dnb = info as u32;
        let dfs = (info >> 32) as i32;
        let nb_bits_out = ((state + dnb) >> 16) as u8;
        writer.write_bits(state, nb_bits_out);
        let sub_state = (state >> nb_bits_out) as i32;
        let idx = ((sub_state + dfs) as usize) & 511;
        u32::from(self.data.state_table[idx])
    }

    /// Encodes `symbol` from `state` into `writer`, returning the new state without heap allocation.
    #[inline]
    #[must_use]
    pub fn encode_symbol_target(
        &self,
        state: u32,
        symbol: u8,
        writer: &mut BitWriterRevTarget<'_>,
    ) -> u32 {
        let info = self.data.sym_delta[usize::from(symbol)];
        let dnb = info as u32;
        let dfs = (info >> 32) as i32;
        let nb_bits_out = ((state + dnb) >> 16) as u8;
        writer.write_bits(state, nb_bits_out);
        let sub_state = (state >> nb_bits_out) as i32;
        let idx = ((sub_state + dfs) as usize) & 511;
        u32::from(self.data.state_table[idx])
    }

    /// Flushes the final encoder state (`table_log` bits).
    #[inline]
    pub fn flush_state(&self, state: u32, writer: &mut BitWriterRev) {
        let table_size = 1u32 << self.table_log;
        writer.write_bits(state - table_size, self.table_log);
    }

    /// Flushes the final encoder state (`table_log` bits) directly into a target writer.
    #[inline]
    pub fn flush_state_target(&self, state: u32, writer: &mut BitWriterRevTarget<'_>) {
        let table_size = 1u32 << self.table_log;
        writer.write_bits(state - table_size, self.table_log);
    }
}

/// Normalizes observed symbol `counts` into `norm_out[0..counts.len()]` summing in absolute
/// value to `1 << table_log`. Returns `false` if fewer than 2 symbols are non-zero or
/// `nonzero > (1 << table_log)`.
pub fn normalize_counts_into(counts: &[u32], table_log: u8, norm_out: &mut [i16]) -> bool {
    if table_log > FSE_MAX_TABLELOG || norm_out.len() < counts.len() {
        return false;
    }
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let nonzero = counts.iter().filter(|&&c| c > 0).count();
    if total == 0 || nonzero <= 1 {
        return false;
    }
    let table_size = 1usize << table_log;
    if nonzero > table_size {
        return false;
    }

    norm_out[..counts.len()].fill(0);
    let mut low_count = 0usize;
    let mut low_sum = 0u64;
    if total <= (1u64 << 48) {
        let ts64 = table_size as u64;
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 && u64::from(c) * ts64 < total {
                norm_out[i] = -1;
                low_count += 1;
                low_sum += u64::from(c);
            }
        }
    } else {
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 && u128::from(c) * (table_size as u128) < u128::from(total) {
                norm_out[i] = -1;
                low_count += 1;
                low_sum += u64::from(c);
            }
        }
    }

    let rem_table = table_size - low_count;
    let rem_total = total - low_sum;
    let mut distributed = low_count;
    let mut largest_idx = 0usize;
    let mut largest_count = 0u32;

    if rem_total <= (1u64 << 48) {
        let rt64 = rem_table as u64;
        for (i, &c) in counts.iter().enumerate() {
            if c == 0 || norm_out[i] == -1 {
                continue;
            }
            if c > largest_count {
                largest_count = c;
                largest_idx = i;
            }
            let share = ((u64::from(c) * rt64) / rem_total) as i16;
            let clamped = share.max(1);
            norm_out[i] = clamped;
            distributed += clamped as usize;
        }
    } else {
        for (i, &c) in counts.iter().enumerate() {
            if c == 0 || norm_out[i] == -1 {
                continue;
            }
            if c > largest_count {
                largest_count = c;
                largest_idx = i;
            }
            let share = ((u128::from(c) * (rem_table as u128)) / u128::from(rem_total)) as i16;
            let clamped = share.max(1);
            norm_out[i] = clamped;
            distributed += clamped as usize;
        }
    }

    while distributed < table_size {
        norm_out[largest_idx] += 1;
        distributed += 1;
    }
    while distributed > table_size {
        let mut best_idx = 0usize;
        let mut best_val = 1i16;
        for (i, &n) in norm_out[..counts.len()].iter().enumerate() {
            if n > best_val {
                best_val = n;
                best_idx = i;
            }
        }
        norm_out[best_idx] -= 1;
        distributed -= 1;
    }

    true
}

/// Normalizes observed symbol `counts` into `norm[0..counts.len()]` summing in absolute value to
/// `1 << table_log`. Returns `None` if fewer than 2 symbols are non-zero (use RLE instead).
#[must_use]
pub fn normalize_counts(counts: &[u32], table_log: u8) -> Option<Vec<i16>> {
    let mut norm = vec![0i16; counts.len()];
    if normalize_counts_into(counts, table_log, &mut norm) {
        Some(norm)
    } else {
        None
    }
}

/// Writes an FSE `NCount` distribution header to `out`.
pub fn write_ncount_header(norm: &[i16], table_log: u8, out: &mut Vec<u8>) {
    out.reserve(64);
    let mut bit_buf = u64::from(table_log - FSE_MIN_TABLELOG);
    let mut bit_count = 4u32;

    macro_rules! put_bits {
        ($val:expr, $n:expr) => {{
            let n = u32::from($n);
            if n > 0 {
                let masked = u64::from($val) & ((1u64 << n) - 1);
                bit_buf |= masked << bit_count;
                bit_count += n;
                while bit_count >= 8 {
                    out.push((bit_buf & 0xFF) as u8);
                    bit_buf >>= 8;
                    bit_count -= 8;
                }
            }
        }};
    }

    let mut remaining = (1i32 << table_log) + 1;
    let mut threshold = 1i32 << table_log;
    let mut nb_bits = table_log + 1;
    let mut sym = 0usize;
    let mut previous_zero = false;

    while remaining > 1 && sym < norm.len() {
        if previous_zero {
            let mut zeros = 0usize;
            while sym < norm.len() && norm[sym] == 0 {
                zeros += 1;
                sym += 1;
            }
            while zeros >= 3 {
                put_bits!(3u32, 2u8);
                zeros -= 3;
            }
            put_bits!(zeros as u32, 2u8);
            previous_zero = false;
            continue;
        }

        let count = i32::from(norm[sym]);
        let val = count + 1;
        let max_val = (2 * threshold - 1) - remaining;
        if val < max_val {
            put_bits!(val as u32, nb_bits - 1);
        } else {
            let encoded = if val >= threshold { val + max_val } else { val };
            put_bits!(encoded as u32, nb_bits);
        }

        remaining -= count.abs();
        previous_zero = count == 0;
        sym += 1;

        while remaining < threshold && nb_bits > 1 {
            nb_bits -= 1;
            threshold >>= 1;
        }
    }

    if bit_count > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}

/// Decodes a 2-state interleaved FSE stream (used for Huffman weights) up to `max_out` bytes,
/// following RFC 8878 Section 4.2.1.2 and `libzstd` `BIT_reloadDStream` depletion semantics.
pub fn decompress_2state(
    src: &[u8],
    table: &FseTable,
    max_out: usize,
    out: &mut Vec<u8>,
) -> Result<(), Error> {
    out.clear();
    let entries = table.entries();
    if entries.is_empty() {
        return Err(Error::Corruption("empty FSE table"));
    }
    let tlog = table.table_log();
    let mut reader = BitReaderRev::new(src)?;
    let mut state1 = reader.read_bits(tlog)? as usize;
    let mut state2 = reader.read_bits(tlog)? as usize;
    let mask = entries.len() - 1;

    if reader.ptr_ge_8() && max_out >= 2 {
        out.reserve(max_out.min(256));
        let (mut bc, mut bcons, mut ptr, bytes) = reader.raw_parts();
        let mut buf = [0u8; 256];
        while ptr >= 8 && out.len() + 2 <= max_out {
            let chunk_cap = (max_out - out.len()).min(256);
            let mut wp = 0usize;
            while ptr >= 8 && wp + 2 <= chunk_cap {
                if bcons > 45 {
                    let step = (bcons >> 3) as usize;
                    ptr -= step;
                    bcons &= 7;
                    bc = u64::from_le_bytes(bytes[ptr..ptr + 8].try_into().unwrap());
                    if ptr < 8 {
                        break;
                    }
                }
                let e1 = entries[state1 & mask];
                let v1 = ((bc.wrapping_shl(bcons) >> 1) >> (63 - u32::from(e1.nb_bits))) as usize;
                bcons += u32::from(e1.nb_bits);
                state1 = usize::from(e1.next_base) + v1;

                let e2 = entries[state2 & mask];
                let v2 = ((bc.wrapping_shl(bcons) >> 1) >> (63 - u32::from(e2.nb_bits))) as usize;
                bcons += u32::from(e2.nb_bits);
                state2 = usize::from(e2.next_base) + v2;

                buf[wp] = e1.symbol;
                buf[wp + 1] = e2.symbol;
                wp += 2;
            }
            if wp == 0 {
                break;
            }
            out.extend_from_slice(&buf[..wp]);
        }
        reader.set_raw_parts(bc, bcons, ptr);
    }

    loop {
        let e1 = entries[state1 & mask];
        out.push(e1.symbol);
        if out.len() > max_out {
            return Err(Error::Corruption("FSE 2-state output exceeds max length"));
        }
        if reader.bits_remaining() < usize::from(e1.nb_bits) {
            out.push(entries[state2 & mask].symbol);
            break;
        }
        state1 = usize::from(e1.next_base) + (reader.read_bits(e1.nb_bits)? as usize);

        let e2 = entries[state2 & mask];
        out.push(e2.symbol);
        if out.len() > max_out {
            return Err(Error::Corruption("FSE 2-state output exceeds max length"));
        }
        if reader.bits_remaining() < usize::from(e2.nb_bits) {
            out.push(entries[state1 & mask].symbol);
            break;
        }
        state2 = usize::from(e2.next_base) + (reader.read_bits(e2.nb_bits)? as usize);
    }

    if out.len() > max_out {
        return Err(Error::Corruption("FSE 2-state output exceeds max length"));
    }
    Ok(())
}

/// Encodes `src` (`src.len() >= 2`) using 2-state interleaved FSE into `out`.
pub fn compress_2state(src: &[u8], ctable: &FseCTable, out: &mut Vec<u8>) -> Result<(), Error> {
    if src.len() < 2 {
        return Err(Error::Corruption("FSE 2-state requires at least 2 symbols"));
    }
    let mut writer = BitWriterRevTarget::new(out);
    let mut idx = src.len();
    let mut state1: u32;
    let mut state2: u32;

    if (idx & 1) != 0 {
        state1 = ctable.init_state(src[idx - 1]);
        state2 = ctable.init_state(src[idx - 2]);
        state1 = ctable.encode_symbol_target(state1, src[idx - 3], &mut writer);
        idx -= 3;
    } else {
        state2 = ctable.init_state(src[idx - 1]);
        state1 = ctable.init_state(src[idx - 2]);
        idx -= 2;
    }

    while idx >= 2 {
        state2 = ctable.encode_symbol_target(state2, src[idx - 1], &mut writer);
        state1 = ctable.encode_symbol_target(state1, src[idx - 2], &mut writer);
        idx -= 2;
    }

    ctable.flush_state_target(state2, &mut writer);
    ctable.flush_state_target(state1, &mut writer);
    writer.finish();
    Ok(())
}
