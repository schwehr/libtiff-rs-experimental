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
    let mut raw = 0u64;
    let rem = src.len().saturating_sub(off).min(8);
    for i in 0..rem {
        raw |= u64::from(src[off + i]) << (i * 8);
    }
    raw
}

/// Decodes an RFC 8878 FSE `NCount` header into `norm[..=max_symbol]`,
/// Decodes an FSE `NCount` header using `decode_ncount_core_prezeroed`,
/// returning `(header_bytes_consumed, norm_len, table_log)`.
pub(crate) fn decode_ncount_into_prezeroed_at(
    level: tiff_simd::SimdLevel,
    src: &[u8],
    max_symbol: usize,
    max_table_log: u8,
    norm: &mut [i16],
) -> Result<(usize, usize, u8), Error> {
    crate::dispatch_v3!(level, (src, max_symbol, max_table_log, norm), |(
        src,
        max_symbol,
        max_table_log,
        norm,
    )| {
        decode_ncount_core_prezeroed(src, max_symbol, max_table_log, norm)
    })
}

#[inline(never)]
pub(crate) fn decode_ncount_core_prezeroed(
    src: &[u8],
    max_symbol: usize,
    max_table_log: u8,
    norm: &mut [i16],
) -> Result<(usize, usize, u8), Error> {
    let (used, _active_len, norm_len, table_log) =
        decode_ncount_core_impl(src, max_symbol, max_table_log, norm)?;
    Ok((used, norm_len, table_log))
}

#[inline(never)]
pub(crate) fn decode_ncount_core_prezeroed_active(
    src: &[u8],
    max_symbol: usize,
    max_table_log: u8,
    norm: &mut [i16],
) -> Result<(usize, usize, u8), Error> {
    let (used, active_len, _norm_len, table_log) =
        decode_ncount_core_impl(src, max_symbol, max_table_log, norm)?;
    Ok((used, active_len, table_log))
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_ncount_core_impl(
    src: &[u8],
    max_symbol: usize,
    max_table_log: u8,
    norm: &mut [i16],
) -> Result<(usize, usize, usize, u8), Error> {
    #[inline(always)]
    fn fast_u64(src: &[u8], off: usize) -> u64 {
        if off + 8 <= src.len() {
            u64::from_le_bytes(src[off..off + 8].try_into().unwrap())
        } else {
            load_u64_padded(src, off)
        }
    }

    #[inline(always)]
    fn refill(src: &[u8], bit_pos: usize, win_byte: &mut usize, win: &mut u64) -> usize {
        let sh = bit_pos - (*win_byte << 3);
        if sh > 40 {
            let nb = bit_pos >> 3;
            *win_byte = nb;
            *win = fast_u64(src, nb);
            bit_pos & 7
        } else {
            sh
        }
    }

    if max_symbol > 255 || max_symbol >= norm.len() {
        return Err(Error::Corruption("FSE max_symbol exceeds 255"));
    }
    if src.len() < 2 {
        return Err(Error::UnexpectedEof);
    }
    let norm_len = max_symbol + 1;

    let total_bits = src.len() * 8;
    let mut bit_pos: usize = 4;
    let mut win_byte: usize = 0;
    let mut win: u64 = fast_u64(src, 0);

    let table_log = ((win as u8) & 0x0F) + FSE_MIN_TABLELOG;
    if table_log > max_table_log {
        return Err(Error::Corruption("FSE tableLog exceeds maximum"));
    }

    let mut remaining = (1i32 << table_log) + 1;
    let mut threshold = 1i32 << table_log;
    let mut nb_bits = table_log + 1;
    let mut sym = 0usize;
    let mut previous_zero = false;

    if src.len() >= 8 {
        let safe_ip = src.len() - 8;
        let mut ip = 0usize;
        let mut consumed = 4usize;
        let mut bs = u64::from_le_bytes(src[0..8].try_into().unwrap()) >> 4;
        'fast: while remaining > 1 {
            if consumed >= 32 {
                ip += consumed >> 3;
                consumed &= 7;
                if ip > safe_ip {
                    win_byte = ip;
                    win = load_u64_padded(src, ip);
                    bit_pos = ip * 8 + consumed;
                    break 'fast;
                }
                bs = u64::from_le_bytes(src[ip..ip + 8].try_into().unwrap()) >> consumed;
            }
            if previous_zero {
                loop {
                    if consumed >= 32 {
                        ip += consumed >> 3;
                        consumed &= 7;
                        if ip > safe_ip {
                            win_byte = ip;
                            win = load_u64_padded(src, ip);
                            bit_pos = ip * 8 + consumed;
                            break 'fast;
                        }
                        bs = u64::from_le_bytes(src[ip..ip + 8].try_into().unwrap()) >> consumed;
                    }
                    let repeat = (bs & 3) as usize;
                    bs >>= 2;
                    consumed += 2;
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

            let n_lo = nb_bits - 1;
            let mask_lo = (1i32 << n_lo) - 1;
            let max_val = (2 * threshold - 1) - remaining;
            let low = (bs as i32) & mask_lo;
            let mut count = if low < max_val {
                bs >>= n_lo;
                consumed += usize::from(n_lo);
                low
            } else {
                let high = ((bs >> n_lo) as i32) & 1;
                bs >>= n_lo + 1;
                consumed += usize::from(n_lo) + 1;
                let raw = low | (high << n_lo);
                if raw >= threshold { raw - max_val } else { raw }
            };
            count -= 1;

            remaining -= count.abs();
            norm[sym] = count as i16;
            previous_zero = count == 0;
            sym += 1;

            if remaining > 1 && remaining < threshold {
                let shift = (remaining.leading_zeros() - threshold.leading_zeros())
                    .min(u32::from(nb_bits - 1));
                nb_bits -= shift as u8;
                threshold >>= shift;
            }
        }
        if remaining <= 1 {
            let used = ip + consumed.div_ceil(8);
            return Ok((used, sym.min(norm_len), norm_len, table_log));
        }
    }

    while remaining > 1 {
        if previous_zero {
            loop {
                let sh = refill(src, bit_pos, &mut win_byte, &mut win);
                if bit_pos + 2 > total_bits {
                    return Err(Error::UnexpectedEof);
                }
                let repeat = ((win >> sh) & 3) as usize;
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

        let sh = refill(src, bit_pos, &mut win_byte, &mut win);
        let n_lo = nb_bits - 1;
        if bit_pos + usize::from(n_lo) > total_bits {
            return Err(Error::UnexpectedEof);
        }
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
            if raw >= threshold { raw - max_val } else { raw }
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

    Ok((bit_pos.div_ceil(8), sym.min(norm_len), norm_len, table_log))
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
        if table_size <= 64 && norm.len() <= 16 {
            self.reset_from_normalized_buf::<64, 16>(norm, table_log)
        } else {
            self.reset_from_normalized_large(norm, table_log)
        }
    }

    /// Rebuilds this FSE decoding table in place for small Huffman-weight tables (`table_log <= 6`, `norm.len() <= 16`).
    #[cfg(test)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn reset_from_normalized_small(
        &mut self,
        norm: &[i16],
        table_log: u8,
    ) -> Result<(), Error> {
        if !(FSE_MIN_TABLELOG..=6).contains(&table_log) {
            return Err(Error::Corruption("FSE tableLog out of bounds"));
        }
        if norm.len() > 16 {
            return Err(Error::Corruption("FSE alphabet exceeds 256 symbols"));
        }
        self.reset_from_normalized_buf::<64, 16>(norm, table_log)
    }

    #[cold]
    #[inline(never)]
    fn reset_from_normalized_large(&mut self, norm: &[i16], table_log: u8) -> Result<(), Error> {
        self.reset_from_normalized_buf::<512, 256>(norm, table_log)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn build_entries_buf<const TMAX: usize, const NMAX: usize>(
        norm: &[i16],
        table_log: u8,
        entries: &mut [FseEntry],
    ) -> Result<(), Error> {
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

        let mut syms_arr = [0u8; TMAX];
        let syms = &mut syms_arr[..table_size];
        let mut next_arr = [0u16; NMAX];
        let next_state = &mut next_arr[..norm.len()];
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

        for (dst, &sym) in entries[..table_size].iter_mut().zip(&syms[..table_size]) {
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

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn reset_from_normalized_buf<const TMAX: usize, const NMAX: usize>(
        &mut self,
        norm: &[i16],
        table_log: u8,
    ) -> Result<(), Error> {
        let table_size = 1usize << table_log;
        self.table_log = table_log;
        if self.entries.len() != table_size {
            self.entries.resize(
                table_size,
                FseEntry {
                    symbol: 0,
                    nb_bits: 0,
                    next_base: 0,
                },
            );
        }
        Self::build_entries_buf::<TMAX, NMAX>(norm, table_log, &mut self.entries)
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
        if max_symbol < 16 {
            let mut norm = [0i16; 16];
            let (header_bytes, norm_len, table_log) = decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::detect(),
                src,
                max_symbol,
                max_table_log,
                &mut norm,
            )?;
            self.reset_from_normalized(&norm[..norm_len], table_log)?;
            Ok(header_bytes)
        } else {
            self.decode_header_into_wide(src, max_symbol, max_table_log)
        }
    }

    #[inline(never)]
    fn decode_header_into_wide(
        &mut self,
        src: &[u8],
        max_symbol: usize,
        max_table_log: u8,
    ) -> Result<usize, Error> {
        let level = tiff_simd::SimdLevel::detect();
        if max_symbol < 64 {
            let mut norm = [0i16; 64];
            let (header_bytes, norm_len, table_log) =
                decode_ncount_into_prezeroed_at(level, src, max_symbol, max_table_log, &mut norm)?;
            self.reset_from_normalized(&norm[..norm_len], table_log)?;
            Ok(header_bytes)
        } else {
            let mut norm = [0i16; 256];
            let (header_bytes, norm_len, table_log) =
                decode_ncount_into_prezeroed_at(level, src, max_symbol, max_table_log, &mut norm)?;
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

    #[allow(clippy::inline_always)]
    #[inline(always)]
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
    // `table_size <= 32768` and `total <= u32::MAX`, so `u64::from(c) * table_size <= 2^47 < 2^64`.
    let ts64 = table_size as u64;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 && u64::from(c) * ts64 < total {
            norm_out[i] = -1;
            low_count += 1;
            low_sum += u64::from(c);
        }
    }

    let rem_table = table_size - low_count;
    let rem_total = total - low_sum;
    let mut distributed = low_count;
    let mut largest_idx = 0usize;
    let mut largest_count = 0u32;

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
    decompress_2state_at(tiff_simd::SimdLevel::detect(), src, table, max_out, out)
}

pub(crate) fn decompress_2state_at(
    level: tiff_simd::SimdLevel,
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
    let state1 = reader.read_bits(tlog)? as usize;
    let state2 = reader.read_bits(tlog)? as usize;
    let mask = entries.len() - 1;
    out.reserve(max_out.min(256));

    crate::dispatch_v3!(
        level,
        (
            entries,
            tlog,
            mask,
            &mut reader,
            state1,
            state2,
            max_out,
            out
        ),
        |(entries, tlog, mask, reader, state1, state2, max_out, out)| {
            let mut buf = [0u8; 256];
            decompress_2state_core_impl::<VecSink>(
                entries, tlog, mask, reader, state1, state2, max_out, &mut buf, out,
            )?;
            Ok(())
        }
    )
}

#[allow(clippy::inline_always)]
#[inline(always)]
#[cfg(test)]
pub(crate) fn decompress_2state_core_to_array(
    src: &[u8],
    table: &FseTable,
    out: &mut [u8; 256],
) -> Result<usize, Error> {
    let entries = table.entries();
    if entries.is_empty() {
        return Err(Error::Corruption("empty FSE table"));
    }
    let tlog = table.table_log();
    let mut reader = BitReaderRev::new(src)?;
    let state1 = reader.read_bits(tlog)? as usize;
    let state2 = reader.read_bits(tlog)? as usize;
    let mask = entries.len() - 1;
    let mut dummy = Vec::new();
    decompress_2state_core_impl::<ArraySink>(
        entries,
        tlog,
        mask,
        &mut reader,
        state1,
        state2,
        255,
        out,
        &mut dummy,
    )
}

#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn decompress_2state_normalized_small_to_array(
    src: &[u8],
    norm: &[i16],
    table_log: u8,
    out: &mut [u8; 256],
) -> Result<usize, Error> {
    if !(FSE_MIN_TABLELOG..=6).contains(&table_log) {
        return Err(Error::Corruption("FSE tableLog out of bounds"));
    }
    if norm.len() > 16 {
        return Err(Error::Corruption("FSE alphabet exceeds 256 symbols"));
    }
    let mut entries_arr = [FseEntry {
        symbol: 0,
        nb_bits: 0,
        next_base: 0,
    }; 64];
    let table_size = 1usize << table_log;
    FseTable::build_entries_buf::<64, 16>(norm, table_log, &mut entries_arr[..table_size])?;
    let mut reader = BitReaderRev::new(src)?;
    let (state1, state2) = if reader.ptr() >= 8 {
        let s1 = reader.read_bits_unchecked(table_log) as usize;
        let s2 = reader.read_bits_unchecked(table_log) as usize;
        (s1, s2)
    } else {
        let s1 = reader.read_bits(table_log)? as usize;
        let s2 = reader.read_bits(table_log)? as usize;
        (s1, s2)
    };
    let mut dummy = Vec::new();
    decompress_2state_core_impl::<ArraySink>(
        &entries_arr[..table_size],
        table_log,
        table_size - 1,
        &mut reader,
        state1,
        state2,
        255,
        out,
        &mut dummy,
    )
}

trait Fse2StateSink {
    fn flush_fast(buf: &mut [u8; 256], wp: &mut usize, out: &mut Vec<u8>);
    fn flush_tail(buf: &mut [u8; 256], wp: &mut usize, out: &mut Vec<u8>);
    fn flush_end(buf: &[u8; 256], wp: usize, out: &mut Vec<u8>);
}

struct VecSink;
impl Fse2StateSink for VecSink {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_fast(buf: &mut [u8; 256], wp: &mut usize, out: &mut Vec<u8>) {
        if *wp > 254 {
            out.extend_from_slice(&buf[..*wp]);
            *wp = 0;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_tail(buf: &mut [u8; 256], wp: &mut usize, out: &mut Vec<u8>) {
        if *wp == buf.len() {
            out.extend_from_slice(buf);
            *wp = 0;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_end(buf: &[u8; 256], wp: usize, out: &mut Vec<u8>) {
        if wp > 0 {
            out.extend_from_slice(&buf[..wp]);
        }
    }
}

struct ArraySink;
impl Fse2StateSink for ArraySink {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_fast(_buf: &mut [u8; 256], _wp: &mut usize, _out: &mut Vec<u8>) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_tail(_buf: &mut [u8; 256], _wp: &mut usize, _out: &mut Vec<u8>) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn flush_end(_buf: &[u8; 256], _wp: usize, _out: &mut Vec<u8>) {}
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decompress_2state_core_impl<S: Fse2StateSink>(
    entries: &[FseEntry],
    tlog: u8,
    mask: usize,
    reader: &mut BitReaderRev<'_>,
    state1: usize,
    state2: usize,
    max_out: usize,
    buf: &mut [u8; 256],
    out: &mut Vec<u8>,
) -> Result<usize, Error> {
    let mut s1 = state1;
    let mut s2 = state2;
    let mut wp = 0usize;
    let mut total = 0usize;

    let (mut bc, mut bcons, mut ptr, bytes) = reader.raw_parts();
    let bits_limit = if bytes.len() >= 8 {
        64u32
    } else {
        (bytes.len() as u32) * 8
    };
    if max_out >= 2 {
        let lim_bcons = bits_limit.saturating_sub(u32::from(tlog).saturating_mul(2));
        while total + 2 <= max_out {
            if bcons > lim_bcons {
                let step = ptr.min((bcons >> 3) as usize);
                if step == 0 {
                    break;
                }
                ptr -= step;
                bcons -= (step as u32) << 3;
                bc = u64::from_le_bytes(bytes[ptr..ptr + 8].try_into().unwrap());
                if bcons > lim_bcons {
                    break;
                }
            }
            S::flush_fast(buf, &mut wp, out);
            let mut wc = bc << bcons;
            let e1 = entries[s1 & mask];
            let n1 = u32::from(e1.nb_bits);
            let v1 = ((wc >> 1) >> (63 - n1)) as usize;
            wc = wc.wrapping_shl(n1);
            s1 = usize::from(e1.next_base) + v1;

            let e2 = entries[s2 & mask];
            let n2 = u32::from(e2.nb_bits);
            let v2 = ((wc >> 1) >> (63 - n2)) as usize;
            bcons += n1 + n2;
            s2 = usize::from(e2.next_base) + v2;

            buf[wp] = e1.symbol;
            buf[wp + 1] = e2.symbol;
            wp += 2;
            total += 2;
        }
    }

    let mut turn = false;
    loop {
        S::flush_tail(buf, &mut wp, out);
        let cur = if turn { s2 } else { s1 };
        let e = entries[cur & mask];
        if total >= max_out {
            return Err(Error::Corruption("FSE 2-state output exceeds max length"));
        }
        buf[wp] = e.symbol;
        wp += 1;
        total += 1;
        let nb = u32::from(e.nb_bits);
        let mut avail = bits_limit.saturating_sub(bcons);
        if avail < nb && ptr > 0 && bcons >= 8 {
            let step = ptr.min((bcons >> 3) as usize);
            ptr -= step;
            bcons -= (step as u32) << 3;
            bc = u64::from_le_bytes(bytes[ptr..ptr + 8].try_into().unwrap());
            avail = bits_limit.saturating_sub(bcons);
        }
        if avail < nb {
            let other = if turn { s1 } else { s2 };
            S::flush_tail(buf, &mut wp, out);
            buf[wp] = entries[other & mask].symbol;
            wp += 1;
            total += 1;
            break;
        }
        let v = ((bc.wrapping_shl(bcons) >> 1) >> (63 - nb)) as usize;
        bcons += nb;
        let next = usize::from(e.next_base) + v;
        if turn {
            s2 = next;
        } else {
            s1 = next;
        }
        turn = !turn;
    }
    S::flush_end(buf, wp, out);

    if total > max_out {
        return Err(Error::Corruption("FSE 2-state output exceeds max length"));
    }
    Ok(total)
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

#[cfg(test)]
mod scalar_tests {
    use super::*;

    #[test]
    fn fse_scalar_bitreader_ncount_and_2state_coverage() {
        // 1. BitReaderRev helper methods.
        let mut buf = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x80];
        let mut r = BitReaderRev::new(&buf).unwrap();
        let _ = r.bits_remaining();
        let _ = r.peek_fast_11();
        let _ = r.peek_padded(11);
        r.consume(5);
        assert!(r.bits_remaining() > 0);
        // Drain to cover consume/refill and small slice peek_padded.
        for _ in 0..8 {
            let _ = r.peek_padded(8);
            r.consume(8);
        }
        buf[0] = 0x01;
        let mut r_short = BitReaderRev::new(&buf[..1]).unwrap();
        let _ = r_short.peek_padded(4);

        // 2. Large >200-symbol NCount header hitting Scalar refill / load_u64_padded + error paths.
        let mut counts = vec![8u32; 220];
        counts[0] = 400;
        counts[110] = 200;
        counts[219] = 150;
        let mut norm = [0i16; 220];
        let tlog = (8u8..=15)
            .find(|&tl| normalize_counts_into(&counts, tl, &mut norm))
            .expect("220-symbol table should normalize");
        let mut hdr = Vec::new();
        write_ncount_header(&norm, tlog, &mut hdr);

        let mut dec_norm = [0i16; 256];
        let (consumed, got_len, got_tlog) = decode_ncount_into_prezeroed_at(
            tiff_simd::SimdLevel::Scalar,
            &hdr,
            255,
            FSE_MAX_TABLELOG,
            &mut dec_norm,
        )
        .unwrap();
        assert_eq!(consumed, hdr.len());
        assert_eq!(got_tlog, tlog);
        assert_eq!(got_len, 256);
        assert_eq!(&dec_norm[..220], &norm[..]);

        // Truncated / malformed NCount headers under Scalar.
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &[],
                255,
                9,
                &mut dec_norm
            )
            .is_err()
        );
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &hdr,
                256,
                9,
                &mut dec_norm
            )
            .is_err()
        );
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &hdr,
                255,
                6,
                &mut dec_norm
            )
            .is_err()
        );
        // Nibble declaring accuracy_log > max_table_log.
        let mut bad_tlog_hdr = hdr.clone();
        bad_tlog_hdr[0] = 0x0F;
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &bad_tlog_hdr,
                255,
                9,
                &mut dec_norm
            )
            .is_err()
        );
        // Truncations across the whole >200-symbol header.
        for trunc in 1..hdr.len() {
            dec_norm.fill(0);
            let _ = decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &hdr[..trunc],
                255,
                FSE_MAX_TABLELOG,
                &mut dec_norm,
            );
        }
        // Corrupt header where remaining does not go to 0 cleanly or exceeds max_symbol.
        let zero_only = [0x04u8, 0x00, 0x00, 0x00];
        dec_norm.fill(0);
        let _ = decode_ncount_into_prezeroed_at(
            tiff_simd::SimdLevel::Scalar,
            &zero_only,
            2,
            9,
            &mut dec_norm,
        );
        // Zero-run repeat bits overflowing remaining symbols (0x1B = zeros repeat).
        let repeat_ovf = [0x01u8, 0x01, 0xDF, 0xFF, 0xFF, 0xFF];
        dec_norm.fill(0);
        let _ = decode_ncount_into_prezeroed_at(
            tiff_simd::SimdLevel::Scalar,
            &repeat_ovf,
            3,
            9,
            &mut dec_norm,
        );

        // 3. 2-state FSE compress/decompress under Scalar on empty table, short lengths, and >= 300B.
        let empty_tbl = FseTable::empty();
        let mut out = Vec::new();
        assert!(
            decompress_2state_at(
                tiff_simd::SimdLevel::Scalar,
                &[0x01],
                &empty_tbl,
                32,
                &mut out
            )
            .is_err()
        );

        let fwd = BitReaderFwd::new(&buf);
        let _ = fwd.bytes_consumed();
        let _ = FseCTable::dummy_rle();

        let ct = FseCTable::from_normalized(&norm, tlog).unwrap();
        let mut tbl = FseTable::empty();
        tbl.decode_header_into(&hdr, 255, FSE_MAX_TABLELOG).unwrap();

        let mut err_comp = Vec::new();
        assert!(compress_2state(&[0u8], &ct, &mut err_comp).is_err());

        // Exercise both USE_FAST=true (small tlog=6) & false (tlog=11) + tail reload (1408-1412).
        let small_counts = [16u32, 16, 16, 16];
        let mut small_norm = [0i16; 4];
        assert!(normalize_counts_into(&small_counts, 6, &mut small_norm));
        let mut small_hdr = Vec::new();
        write_ncount_header(&small_norm, 6, &mut small_hdr);
        let small_ct = FseCTable::from_normalized(&small_norm, 6).unwrap();
        let mut small_tbl = FseTable::empty();
        small_tbl
            .decode_header_into(&small_hdr, 3, FSE_MAX_TABLELOG)
            .unwrap();

        let big_counts = [100u32; 40];
        let mut big_norm = [0i16; 40];
        let big_tlog = [11u8, 12, 10, 9, 8]
            .into_iter()
            .find(|&tl| normalize_counts_into(&big_counts, tl, &mut big_norm))
            .unwrap();
        let mut big_hdr = Vec::new();
        write_ncount_header(&big_norm, big_tlog, &mut big_hdr);
        let big_ct = FseCTable::from_normalized(&big_norm, big_tlog).unwrap();
        let mut big_tbl = FseTable::empty();
        big_tbl
            .decode_header_into(&big_hdr, 39, FSE_MAX_TABLELOG)
            .unwrap();

        for (ct_cur, tbl_cur, alpha) in [
            (&ct, &tbl, 220usize),
            (&small_ct, &small_tbl, 4usize),
            (&big_ct, &big_tbl, 40usize),
        ] {
            for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
                for n in [
                    2usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257,
                    384, 385,
                ] {
                    let src: Vec<u8> = (0..n).map(|i| ((i * 37) % alpha) as u8).collect();
                    let mut comp = Vec::new();
                    compress_2state(&src, ct_cur, &mut comp).unwrap();
                    out.clear();
                    decompress_2state_at(lvl, &comp, tbl_cur, src.len(), &mut out).unwrap();
                    assert_eq!(out, src);
                    // Dst too small / max_out exceeded + truncated comp.
                    let mut small = Vec::new();
                    let _ = decompress_2state_at(lvl, &comp, tbl_cur, src.len() - 1, &mut small);
                    if comp.len() > 1 {
                        let _ = decompress_2state_at(
                            lvl,
                            &comp[..comp.len() - 1],
                            tbl_cur,
                            src.len(),
                            &mut small,
                        );
                    }
                }
            }
        }
        // Extra corrupt NCount headers, reset_from_normalized_small bounds, empty table, and tail refill under Scalar.
        let mut s_tbl = FseTable::empty();
        assert!(s_tbl.reset_from_normalized_small(&[4; 16], 7).is_err());
        assert!(s_tbl.reset_from_normalized_small(&[1; 17], 5).is_err());
        let mut arr_out = [0u8; 256];
        assert!(
            decompress_2state_core_to_array(&[0x80], &FseTable::empty(), &mut arr_out).is_err()
        );
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &[0x10, 0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
                2,
                FSE_MAX_TABLELOG,
                &mut dec_norm,
            )
            .is_err()
        );
        assert!(
            decode_ncount_into_prezeroed_at(
                tiff_simd::SimdLevel::Scalar,
                &[0x21, 0xFC],
                10,
                9,
                &mut dec_norm,
            )
            .is_err()
        );
        let _ = decode_ncount_into_prezeroed_at(
            tiff_simd::SimdLevel::Scalar,
            &hdr,
            2,
            FSE_MAX_TABLELOG,
            &mut dec_norm,
        );
        let _ = decode_ncount_into_prezeroed_at(
            tiff_simd::SimdLevel::Scalar,
            &[0x24u8, 0xFF, 0xFF, 0xFF],
            10,
            9,
            &mut dec_norm,
        );
        // Trigger avail < nb && ptr > 0 && bcons >= 8 in decompress_2state_core_impl tail loop, plus ArraySink overflow.
        let src9 = vec![0xAAu8; 9];
        let mut br9 = BitReaderRev::new(&src9).unwrap();
        br9.consume(62); // ptr = 1, bcons >= 62 => avail <= 2 < nb
        let high_nb_state = big_tbl
            .entries()
            .iter()
            .position(|e| e.nb_bits >= 5)
            .unwrap_or(0);
        let mut d_buf = [0u8; 256];
        let mut d_out = Vec::new();
        let _ = decompress_2state_core_impl::<VecSink>(
            big_tbl.entries(),
            big_tbl.table_log(),
            big_tbl.entries().len() - 1,
            &mut br9,
            high_nb_state,
            high_nb_state,
            1,
            &mut d_buf,
            &mut d_out,
        );
        let src_over: Vec<u8> = (0..260).map(|i| (i % 4) as u8).collect();
        let mut comp_over = Vec::new();
        compress_2state(&src_over, &small_ct, &mut comp_over).unwrap();
        assert!(decompress_2state_core_to_array(&comp_over, &small_tbl, &mut arr_out).is_err());
        // Bad truncated / empty / oversized comp payloads.
        assert!(
            decompress_2state_at(tiff_simd::SimdLevel::Scalar, &[], &tbl, 32, &mut out).is_err()
        );
        assert!(
            decompress_2state_at(tiff_simd::SimdLevel::Scalar, &[0x00], &tbl, 32, &mut out)
                .is_err()
        );
        assert!(decompress_2state_core_to_array(&[0x01], &small_tbl, &mut arr_out).is_err());
        assert!(decompress_2state_core_to_array(&[0x40], &small_tbl, &mut arr_out).is_err());
        assert!(
            FseTable::empty()
                .decode_header_into(&[0x00, 0x00], 35, 9)
                .is_err()
        );
        assert!(
            FseTable::empty()
                .decode_header_into(&[0x00, 0x00], 255, 9)
                .is_err()
        );
    }
}
