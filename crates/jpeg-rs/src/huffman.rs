// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! JPEG Huffman table construction, Annex K.2 optimal code-length generation, and fast SWAR bit I/O.

#![allow(clippy::inline_always)]

use crate::error::{JpegError, Result};
use crate::markers::{HuffTableSpec, MARKER_RST0, MARKER_RST7, ZIGZAG_TO_NATURAL};

const LUT_BITS: u8 = 11;
const LUT_SIZE: usize = 1 << LUT_BITS;

/// Compute a 64-bit mask where bit `k` is `1` iff `block[k] != 0`.
#[inline(always)]
pub(crate) fn nz_mask_64(block: &[i16; 64]) -> u64 {
    let mut mask = 0u64;
    for g in 0..8 {
        let c = &block[g * 8..g * 8 + 8];
        let m = u64::from(c[0] != 0)
            | (u64::from(c[1] != 0) << 1)
            | (u64::from(c[2] != 0) << 2)
            | (u64::from(c[3] != 0) << 3)
            | (u64::from(c[4] != 0) << 4)
            | (u64::from(c[5] != 0) << 5)
            | (u64::from(c[6] != 0) << 6)
            | (u64::from(c[7] != 0) << 7);
        mask |= m << (g * 8);
    }
    mask
}

/// Compute a 64-bit mask where bit `k` is `1` iff `(block[k].unsigned_abs() >> al) != 0`.
#[inline]
pub(crate) fn nz_mask_thresh_64(block: &[i16; 64], al: u8) -> u64 {
    let thresh = 1u16 << al;
    let mut mask = 0u64;
    for g in 0..8 {
        let c = &block[g * 8..g * 8 + 8];
        let m = u64::from(c[0].unsigned_abs() >= thresh)
            | (u64::from(c[1].unsigned_abs() >= thresh) << 1)
            | (u64::from(c[2].unsigned_abs() >= thresh) << 2)
            | (u64::from(c[3].unsigned_abs() >= thresh) << 3)
            | (u64::from(c[4].unsigned_abs() >= thresh) << 4)
            | (u64::from(c[5].unsigned_abs() >= thresh) << 5)
            | (u64::from(c[6].unsigned_abs() >= thresh) << 6)
            | (u64::from(c[7].unsigned_abs() >= thresh) << 7);
        mask |= m << (g * 8);
    }
    mask
}

/// Compute `(new_mask, refine_mask)` for progressive AC refinement at bit position `al`.
#[inline]
pub(crate) fn refine_masks_64(block: &[i16; 64], al: u8) -> (u64, u64) {
    let t1 = 1u32 << al;
    let t2 = t1 << 1;
    let mut new_m = 0u64;
    let mut ref_m = 0u64;
    for (g, c) in block.chunks_exact(8).enumerate() {
        let a0 = u32::from(c[0].unsigned_abs());
        let a1 = u32::from(c[1].unsigned_abs());
        let a2 = u32::from(c[2].unsigned_abs());
        let a3 = u32::from(c[3].unsigned_abs());
        let a4 = u32::from(c[4].unsigned_abs());
        let a5 = u32::from(c[5].unsigned_abs());
        let a6 = u32::from(c[6].unsigned_abs());
        let a7 = u32::from(c[7].unsigned_abs());
        let rm = u64::from(a0 >= t2)
            | (u64::from(a1 >= t2) << 1)
            | (u64::from(a2 >= t2) << 2)
            | (u64::from(a3 >= t2) << 3)
            | (u64::from(a4 >= t2) << 4)
            | (u64::from(a5 >= t2) << 5)
            | (u64::from(a6 >= t2) << 6)
            | (u64::from(a7 >= t2) << 7);
        let nm = u64::from(a0 >= t1 && a0 < t2)
            | (u64::from(a1 >= t1 && a1 < t2) << 1)
            | (u64::from(a2 >= t1 && a2 < t2) << 2)
            | (u64::from(a3 >= t1 && a3 < t2) << 3)
            | (u64::from(a4 >= t1 && a4 < t2) << 4)
            | (u64::from(a5 >= t1 && a5 < t2) << 5)
            | (u64::from(a6 >= t1 && a6 < t2) << 6)
            | (u64::from(a7 >= t1 && a7 < t2) << 7);
        new_m |= nm << (g * 8);
        ref_m |= rm << (g * 8);
    }
    (new_m, ref_m)
}

#[rustfmt::skip]
const ZIGZAG_NAT_U8: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = ZIGZAG_TO_NATURAL[i] as u8;
        i += 1;
    }
    out
};

const BIT_MASKS: [i32; 17] = [
    0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535,
];

/// Fast LUT for DCT signed magnitudes `-2047..=2047`, packing `(cat << 12) | extra_bits`.
const CAT_EXTRA_DCT_LUT: [u16; 4095] = {
    let mut t = [0u16; 4095];
    let mut i = 0usize;
    while i < 4095 {
        let val = (i as i32) - 2047;
        if val != 0 {
            let mask = val >> 31;
            let abs_val = ((val ^ mask) - mask) as u32;
            let cat = 32 - abs_val.leading_zeros();
            let bits = ((val + mask) & BIT_MASKS[cat as usize]) as u16;
            t[i] = ((cat as u16) << 12) | bits;
        }
        i += 1;
    }
    t
};

#[cold]
#[inline(never)]
const fn err_invalid_huff() -> JpegError {
    JpegError::InvalidHuffmanCode
}

#[cold]
#[inline(never)]
const fn err_corrupt_ac_oob() -> JpegError {
    JpegError::CorruptData("AC run exceeds 64-coefficient block")
}

/// Branchless sign extension for `ssss` (`1..=15`) unsigned bits read from bitstream (`T.81` Table F.2).
#[inline(always)]
const fn huff_extend(raw: i32, ssss: u8) -> i32 {
    let m = (raw - (1i32 << (ssss - 1))) >> 31;
    raw + (m & ((-1i32 << ssss) + 1))
}

/// Fast Huffman decoder table using a primary/merged lookup table plus canonical fallback.
#[derive(Debug, Clone)]
pub(crate) struct HuffDecodeTable {
    /// Entry format: `(symbol as u16) | ((code_len as u16) << 8)`; `0` means fallback needed.
    lut: Box<[u16]>,
    /// Merged fast AC & differential LUT (`1 << fast_bits` entries):
    /// - `(entry & 0x20) != 0`: combined fast nonzero entry (`cbits = entry & 0x1F`,
    ///   `val = entry >> 12`, `run = (entry >> 8) & 0x0F`).
    /// - `(entry & 0x40) != 0`: `EOB` / `cat=0` (`cbits = entry & 0x1F`).
    /// - `entry != 0 && (entry & 0x60) == 0`: normal symbol LUT hit (`len = entry & 0x1F`,
    ///   `sym = (entry >> 8) & 0xFF`).
    /// - `entry == 0`: code length exceeds `fast_bits`, use canonical slow decode.
    fast_lut: Box<[i32]>,
    /// Right shift `64 - fast_bits` applied to `u64` bit buffer when indexing `fast_lut`.
    fast_shift: u8,
    /// Maximum code value for length `len` (`1..=16`), or `-1` if no codes of length `len`.
    maxcode: [i32; 17],
    /// Offset into `values` minus `mincode[len]` for length `len` (`1..=16`).
    valoffset: [i32; 17],
    /// Symbol list.
    values: Vec<u8>,
}

impl HuffDecodeTable {
    /// Construct a decoding table from a validated [`HuffTableSpec`] using full `LUT_BITS`.
    pub(crate) fn from_spec(spec: &HuffTableSpec) -> Result<Self> {
        Self::from_spec_with_fast_bits(spec, LUT_BITS, false)
    }

    /// Construct a compact DC decoding table (`9`-bit `fast_lut`, `2 KB`) to save L1D cache.
    pub(crate) fn from_spec_dc(spec: &HuffTableSpec) -> Result<Self> {
        Self::from_spec_with_fast_bits(spec, 9, true)
    }

    fn from_spec_with_fast_bits(spec: &HuffTableSpec, fast_bits: u8, is_dc: bool) -> Result<Self> {
        spec.validate()?;
        let mut huffsize = Vec::with_capacity(spec.values.len());
        for (len_idx, &count) in spec.bits.iter().enumerate() {
            let len = (len_idx + 1) as u8;
            for _ in 0..count {
                huffsize.push(len);
            }
        }
        let num_syms = huffsize.len();
        let mut huffcode = Vec::with_capacity(num_syms);
        let mut code: u32 = 0;
        let mut si = if num_syms > 0 { huffsize[0] } else { 1 };
        let mut idx = 0usize;
        while idx < num_syms {
            while idx < num_syms && huffsize[idx] == si {
                huffcode.push(code);
                code += 1;
                idx += 1;
            }
            if idx < num_syms {
                let shift = huffsize[idx] - si;
                code <<= shift;
                si = huffsize[idx];
            }
        }

        let mut maxcode = [-1i32; 17];
        let mut valoffset = [0i32; 17];
        let mut p = 0usize;
        for l in 1..=16usize {
            let cnt = usize::from(spec.bits[l - 1]);
            if cnt == 0 {
                maxcode[l] = -1;
            } else {
                valoffset[l] = (p as i32) - (huffcode[p] as i32);
                p += cnt;
                maxcode[l] = huffcode[p - 1] as i32;
            }
        }

        let mut lut = vec![0u16; LUT_SIZE].into_boxed_slice();
        let fast_size = 1usize << fast_bits;
        let mut fast_lut = vec![0i32; fast_size].into_boxed_slice();
        for (i, (&len, &c)) in huffsize.iter().zip(huffcode.iter()).enumerate() {
            let sym = spec.values[i];
            if len <= LUT_BITS {
                let shift = LUT_BITS - len;
                let base = (c as usize) << shift;
                let span = 1usize << shift;
                let entry = u16::from(sym) | (u16::from(len) << 8);
                lut[base..base + span].fill(entry);
            }
            if len <= fast_bits {
                let shift = fast_bits - len;
                let base = (c as usize) << shift;
                let span = 1usize << shift;
                let normal_entry = (i32::from(sym) << 8) | i32::from(len);
                fast_lut[base..base + span].fill(normal_entry);

                let run = sym >> 4;
                let size = sym & 0x0F;
                if sym == 0x00 {
                    let eob_entry = 0x40 | i32::from(len);
                    fast_lut[base..base + span].fill(eob_entry);
                } else if (!is_dc || run == 0) && (1..=9).contains(&size) && len + size <= fast_bits
                {
                    let total_len = len + size;
                    let rem_shift = fast_bits - total_len;
                    let sub_span = 1usize << rem_shift;
                    let count_extra = 1usize << size;
                    for extra in 0..count_extra {
                        let ext_val = huff_extend(extra as i32, size);
                        let prefix = ((c as usize) << size) | extra;
                        let sub_base = prefix << rem_shift;
                        let fast_entry =
                            (ext_val << 12) | (i32::from(run) << 8) | 0x20 | i32::from(total_len);
                        fast_lut[sub_base..sub_base + sub_span].fill(fast_entry);
                    }
                }
            }
        }

        Ok(Self {
            lut,
            fast_lut,
            fast_shift: 64 - fast_bits,
            maxcode,
            valoffset,
            values: spec.values.clone(),
        })
    }
}

/// Register-cacheable snapshot of [`BitReader`]'s 64-bit MSB shift buffer.
#[derive(Clone, Copy)]
pub(crate) struct BitCache {
    pub(crate) buf: u64,
    pub(crate) bits: u8,
}

/// Bitstream reader for JPEG entropy-coded segments handling `0xFF 0x00` byte stuffing.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bits left-aligned at the top of `buf` (MSB is next bit to consume).
    buf: u64,
    /// Number of real buffered bits currently valid in `buf`.
    bits: u8,
    /// Non-stuffed marker encountered at end of entropy segment (`0xFF <marker>`).
    seen_marker: Option<u8>,
    /// When `true` (`!options.strict`), stuff `0` bits on EOF and substitute `0` on bad Huffman codes.
    conceal: bool,
    /// Set once EOF or an unexpected non-RST marker caused zero-bit stuffing.
    hit_eof: bool,
    /// Pending count of malformed Huffman code warnings in lenient mode.
    bad_huff: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) const FAST_LUT_BITS: u8 = LUT_BITS;

    pub(crate) const fn new(data: &'a [u8], start_pos: usize) -> Self {
        Self {
            data,
            pos: start_pos,
            buf: 0,
            bits: 0,
            seen_marker: None,
            conceal: false,
            hit_eof: false,
            bad_huff: 0,
        }
    }

    pub(crate) const fn with_conceal(mut self, conceal: bool) -> Self {
        self.conceal = conceal;
        self
    }

    pub(crate) const fn hit_eof(&self) -> bool {
        self.hit_eof
    }

    pub(crate) const fn take_bad_huff_warnings(&mut self) -> usize {
        let n = self.bad_huff;
        self.bad_huff = 0;
        n
    }

    pub(crate) const fn position(&self) -> usize {
        self.pos
    }

    pub(crate) const fn seen_marker(&self) -> Option<u8> {
        self.seen_marker
    }

    #[inline(always)]
    pub(crate) const fn cache(&self) -> BitCache {
        BitCache {
            buf: self.buf,
            bits: self.bits,
        }
    }

    #[inline(always)]
    pub(crate) const fn commit(&mut self, c: BitCache) {
        self.buf = c.buf;
        self.bits = c.bits;
    }

    #[inline(never)]
    fn refill_regs_slow(&mut self, buf: u64, bits: u8, min_bits: u8) -> (u64, u8, bool) {
        self.buf = buf;
        self.bits = bits;
        self.refill_slow();
        (self.buf, self.bits, self.bits >= min_bits)
    }

    /// Fast SWAR refill into local [`BitCache`], returning `true` iff `c.bits >= min_bits`.
    #[inline(always)]
    pub(crate) fn refill_cache(&mut self, c: &mut BitCache, min_bits: u8) -> bool {
        if c.bits <= 56 && self.seen_marker.is_none() && self.pos + 8 <= self.data.len() {
            let add_bytes = (64 - c.bits) >> 3;
            let added_bits = add_bytes << 3;
            let mask = !0u64 << (64 - added_bits);
            let word = u64::from_be_bytes(
                self.data[self.pos..self.pos + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            );
            let ff_mask =
                ((!word).wrapping_sub(0x0101_0101_0101_0101)) & word & 0x8080_8080_8080_8080;
            if (ff_mask & mask) == 0 {
                c.buf |= (word & mask) >> c.bits;
                c.bits += added_bits;
                self.pos += usize::from(add_bytes);
                return c.bits >= min_bits;
            }
        }
        let (nb, nbits, ok) = self.refill_regs_slow(c.buf, c.bits, min_bits);
        c.buf = nb;
        c.bits = nbits;
        ok
    }

    /// Fast SWAR refill: checks 8 bytes in O(1) for `0xFF`; falls back to byte loop when `0xFF`
    /// is present or `< 8` bytes remain. Leaves `self.bits >= 57` unless at marker or EOF.
    #[inline(always)]
    fn refill(&mut self) {
        if self.bits > 56 {
            return;
        }
        if self.seen_marker.is_none() && self.pos + 8 <= self.data.len() {
            let add_bytes = (64 - self.bits) >> 3;
            let added_bits = add_bytes << 3;
            let mask = !0u64 << (64 - added_bits);
            let word = u64::from_be_bytes(
                self.data[self.pos..self.pos + 8]
                    .try_into()
                    .unwrap_or([0; 8]),
            );
            // Any 0xFF byte satisfies `(!b).wrapping_sub(1) & b & 0x80 != 0`.
            let ff_mask =
                ((!word).wrapping_sub(0x0101_0101_0101_0101)) & word & 0x8080_8080_8080_8080;
            if (ff_mask & mask) == 0 {
                self.buf |= (word & mask) >> self.bits;
                self.bits += added_bits;
                self.pos += usize::from(add_bytes);
                return;
            }
        }
        self.refill_slow();
    }

    #[inline(never)]
    fn refill_slow(&mut self) {
        while self.bits <= 56 {
            if self.seen_marker.is_some() || self.pos >= self.data.len() {
                break;
            }
            if self.seen_marker.is_none() && self.pos + 8 <= self.data.len() {
                let add_bytes = (64 - self.bits) >> 3;
                let added_bits = add_bytes << 3;
                let mask = !0u64 << (64 - added_bits);
                let word = u64::from_be_bytes(
                    self.data[self.pos..self.pos + 8]
                        .try_into()
                        .unwrap_or([0; 8]),
                );
                // Exact per-byte `== 0xFF` predicate (no cross-byte borrow), bit 0 set per matching byte.
                let a = word & ((word >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
                let b = a & (a >> 2);
                let ff_exact = b & (b >> 1) & 0x0101_0101_0101_0101;
                let hit = ff_exact & mask;
                if hit == 0 {
                    self.buf |= (word & mask) >> self.bits;
                    self.bits += added_bits;
                    self.pos += usize::from(add_bytes);
                    break;
                }
                let first_ff = (hit.leading_zeros() >> 3) as usize;
                if first_ff > 0 {
                    let ff_bits = (first_ff as u8) << 3;
                    let pre_mask = !0u64 << (64 - ff_bits);
                    self.buf |= (word & pre_mask) >> self.bits;
                    self.bits += ff_bits;
                    self.pos += first_ff;
                }
                if self.pos + 1 >= self.data.len() {
                    self.pos += 1;
                    break;
                }
                if self.data[self.pos + 1] == 0x00 {
                    self.pos += 2;
                    let shift = 56 - self.bits;
                    self.buf |= 0xFFu64 << shift;
                    self.bits += 8;
                    continue;
                }
            }
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.data.len() {
                    // Trailing lone 0xFF at EOF — treat as truncated marker boundary.
                    self.pos += 1;
                    break;
                }
                let next = self.data[self.pos + 1];
                if next == 0x00 {
                    // Byte-stuffed literal 0xFF.
                    self.pos += 2;
                } else {
                    // Skip any 0xFF fill bytes before the marker byte.
                    let mut mpos = self.pos + 1;
                    while mpos < self.data.len() && self.data[mpos] == 0xFF {
                        mpos += 1;
                    }
                    if mpos < self.data.len() {
                        self.seen_marker = Some(self.data[mpos]);
                        self.pos = mpos + 1;
                    } else {
                        self.pos = mpos;
                    }
                    break;
                }
            } else {
                self.pos += 1;
            }
            let shift = 56 - self.bits;
            self.buf |= u64::from(b) << shift;
            self.bits += 8;
        }
    }

    /// Read `n` (`0..=16`) unsigned bits from the bitstream.
    #[inline(always)]
    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u16> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                if self.conceal {
                    self.hit_eof = true;
                    let val = (self.buf >> (64 - n)) as u16;
                    self.buf = 0;
                    self.bits = 0;
                    return Ok(val);
                }
                return Err(JpegError::UnexpectedEof);
            }
        }
        let val = (self.buf >> (64 - n)) as u16;
        self.buf <<= n;
        self.bits -= n;
        Ok(val)
    }

    /// Read a single bit (`0` or `1`).
    #[inline(always)]
    pub(crate) fn read_bit(&mut self) -> Result<u8> {
        Ok(self.read_bits(1)? as u8)
    }

    /// Decode one JPEG Huffman symbol.
    #[inline(always)]
    pub(crate) fn decode_huff(&mut self, tbl: &HuffDecodeTable) -> Result<u8> {
        if self.bits < LUT_BITS {
            self.refill();
        }
        let valid = self.buf >> (64 - LUT_BITS);
        let peek = if self.bits >= LUT_BITS {
            valid as usize
        } else {
            let missing = LUT_BITS - self.bits;
            let ones = (1u64 << missing) - 1;
            (valid | ones) as usize
        };
        let entry = tbl.lut[peek & (LUT_SIZE - 1)];
        if entry != 0 {
            let len = (entry >> 8) as u8;
            if self.bits >= len {
                self.buf <<= len;
                self.bits -= len;
                return Ok(entry as u8);
            }
            if !self.conceal {
                return Err(JpegError::UnexpectedEof);
            }
        }
        self.decode_huff_slow(tbl)
    }

    #[cold]
    fn decode_huff_slow(&mut self, tbl: &HuffDecodeTable) -> Result<u8> {
        let mut code: i32 = 0;
        for len in 1..=16u8 {
            let bit = i32::from(self.read_bit()?);
            code = (code << 1) | bit;
            let maxc = tbl.maxcode[usize::from(len)];
            if maxc >= 0 && code <= maxc {
                let idx = usize::try_from(code + tbl.valoffset[usize::from(len)]);
                if let Ok(idx) = idx
                    && let Some(&sym) = tbl.values.get(idx)
                {
                    return Ok(sym);
                }
                if self.conceal {
                    self.bad_huff += 1;
                    return Ok(0);
                }
                return Err(JpegError::InvalidHuffmanCode);
            }
        }
        if self.conceal {
            self.bad_huff += 1;
            return Ok(0);
        }
        Err(JpegError::InvalidHuffmanCode)
    }

    /// Read `ssss` bits and extend into a signed JPEG magnitude (`T.81` Table F.2).
    #[inline(always)]
    pub(crate) fn receive_extend(&mut self, ssss: u8) -> Result<i32> {
        if ssss == 0 {
            return Ok(0);
        }
        if ssss == 16 {
            return Ok(-32768);
        }
        let raw = i32::from(self.read_bits(ssss)?);
        Ok(huff_extend(raw, ssss))
    }

    /// Fast combined Huffman category + signed differential decode for `SOF3` / DC (`cat <= 16`).
    #[inline(always)]
    pub(crate) fn decode_diff(&mut self, tbl: &HuffDecodeTable) -> Result<i32> {
        if self.bits < 27 {
            self.refill();
        }
        if self.bits >= 27 {
            let peek = (self.buf >> tbl.fast_shift) as usize;
            let entry = tbl.fast_lut[peek];
            if (entry & 0x60) != 0 {
                let cbits = (entry & 0x1F) as u8;
                self.buf <<= cbits;
                self.bits -= cbits;
                return Ok(entry >> 12);
            }
            if entry != 0 {
                let len = (entry & 0x1F) as u8;
                let cat = ((entry >> 8) & 0xFF) as u8;
                self.buf <<= len;
                self.bits -= len;
                if cat == 16 {
                    return Ok(-32768);
                }
                if cat > 16 {
                    return Err(JpegError::InvalidHuffmanCode);
                }
                let raw = (self.buf >> (64 - cat)) as i32;
                self.buf <<= cat;
                self.bits -= cat;
                return Ok(huff_extend(raw, cat));
            }
        }
        let cat = self.decode_huff(tbl)?;
        if cat > 16 {
            return Err(JpegError::InvalidHuffmanCode);
        }
        self.receive_extend(cat)
    }

    /// Register-cached version of [`Self::read_bit`].
    #[inline(always)]
    pub(crate) fn read_bit_cached(&mut self, c: &mut BitCache) -> Result<u8> {
        if c.bits == 0 && !self.refill_cache(c, 1) {
            if self.conceal {
                self.hit_eof = true;
                c.buf = 0;
                return Ok(0);
            }
            return Err(JpegError::UnexpectedEof);
        }
        let bit = (c.buf >> 63) as u8;
        c.buf <<= 1;
        c.bits -= 1;
        Ok(bit)
    }

    /// Expose `fast_lut` slice for hot progressive AC-first scans.
    #[inline(always)]
    pub(crate) const fn fast_lut_entries(tbl: &HuffDecodeTable) -> &[i32] {
        &tbl.fast_lut
    }

    /// Register-cached version of [`Self::read_bits`] (`n` in `0..=16`).
    #[inline(always)]
    pub(crate) fn read_bits_cached(&mut self, c: &mut BitCache, n: u8) -> Result<u16> {
        if n == 0 {
            return Ok(0);
        }
        if c.bits < n && !self.refill_cache(c, n) {
            if self.conceal {
                self.hit_eof = true;
                let val = (c.buf >> (64 - n)) as u16;
                c.buf = 0;
                c.bits = 0;
                return Ok(val);
            }
            return Err(JpegError::UnexpectedEof);
        }
        let val = (c.buf >> (64 - n)) as u16;
        c.buf <<= n;
        c.bits -= n;
        Ok(val)
    }

    /// Register-cached Huffman symbol decode (`0..=255`).
    #[inline(always)]
    pub(crate) fn decode_huff_cached(
        &mut self,
        c: &mut BitCache,
        tbl: &HuffDecodeTable,
    ) -> Result<u8> {
        if c.bits < LUT_BITS {
            let _ = self.refill_cache(c, LUT_BITS);
        }
        let valid = c.buf >> (64 - LUT_BITS);
        let peek = if c.bits >= LUT_BITS {
            valid as usize
        } else {
            let missing = LUT_BITS - c.bits;
            let ones = (1u64 << missing) - 1;
            (valid | ones) as usize
        };
        let entry = tbl.lut[peek & (LUT_SIZE - 1)];
        if entry != 0 {
            let len = (entry >> 8) as u8;
            if c.bits >= len {
                c.buf <<= len;
                c.bits -= len;
                return Ok(entry as u8);
            }
            if !self.conceal {
                return Err(JpegError::UnexpectedEof);
            }
        }
        self.commit(*c);
        let sym = self.decode_huff_slow(tbl)?;
        *c = self.cache();
        Ok(sym)
    }

    /// Register-cached combined Huffman category + signed differential decode (`SOF3` / DC).
    #[inline(always)]
    pub(crate) fn decode_diff_cached(
        &mut self,
        c: &mut BitCache,
        tbl: &HuffDecodeTable,
    ) -> Result<i32> {
        self.decode_diff_cached_max(c, tbl, 16)
    }

    /// Register-cached combined Huffman category + signed differential decode for DCT (`cat <= 15`).
    #[inline(always)]
    pub(crate) fn decode_dct_diff_cached(
        &mut self,
        c: &mut BitCache,
        tbl: &HuffDecodeTable,
    ) -> Result<i32> {
        self.decode_diff_cached_max(c, tbl, 15)
    }

    #[inline(always)]
    fn decode_diff_cached_max(
        &mut self,
        c: &mut BitCache,
        tbl: &HuffDecodeTable,
        max_cat: u8,
    ) -> Result<i32> {
        if c.bits >= 27 || self.refill_cache(c, 27) {
            let peek = (c.buf >> tbl.fast_shift) as usize;
            let entry = tbl.fast_lut[peek];
            if (entry & 0x60) != 0 {
                let cbits = (entry & 0x1F) as u8;
                c.buf <<= cbits;
                c.bits -= cbits;
                return Ok(entry >> 12);
            }
            if entry != 0 {
                let len = (entry & 0x1F) as u8;
                let cat = ((entry >> 8) & 0xFF) as u8;
                if cat > max_cat {
                    if max_cat < 16 && self.conceal {
                        c.buf <<= len;
                        c.bits -= len;
                        self.bad_huff += 1;
                        return Ok(0);
                    }
                    self.commit(*c);
                    return Err(err_invalid_huff());
                }
                c.buf <<= len;
                c.bits -= len;
                if cat == 16 {
                    return Ok(-32768);
                }
                let raw = (c.buf >> (64 - cat)) as i32;
                c.buf <<= cat;
                c.bits -= cat;
                return Ok(huff_extend(raw, cat));
            }
        }
        self.commit(*c);
        let cat = self.decode_huff(tbl)?;
        if cat > max_cat {
            if max_cat < 16 && self.conceal {
                self.bad_huff += 1;
                *c = self.cache();
                return Ok(0);
            }
            return Err(err_invalid_huff());
        }
        let val = self.receive_extend(cat)?;
        *c = self.cache();
        Ok(val)
    }

    /// Decode one sequential DCT block using a caller-owned [`BitCache`] across blocks/rows,
    /// returning `(dc_diff, last_k, oob_warn)` where `last_k == 0` means DC-only.
    #[inline(always)]
    pub(crate) fn decode_seq_block_natural_cached(
        &mut self,
        c: &mut BitCache,
        dc_tbl: &HuffDecodeTable,
        ac_tbl: &HuffDecodeTable,
        coeffs_nat: &mut [i32; 64],
        strict: bool,
    ) -> Result<(i32, u8, bool)> {
        let mut buf = c.buf;
        let mut bits = c.bits;

        macro_rules! ensure27 {
            () => {{
                if bits < 27 {
                    if bits <= 56 && self.seen_marker.is_none() && self.pos + 8 <= self.data.len() {
                        let add_bytes = (64 - bits) >> 3;
                        let added_bits = add_bytes << 3;
                        let mask = !0u64 << (64 - added_bits);
                        let word = u64::from_be_bytes(
                            self.data[self.pos..self.pos + 8]
                                .try_into()
                                .unwrap_or([0; 8]),
                        );
                        let ff_mask = ((!word).wrapping_sub(0x0101_0101_0101_0101))
                            & word
                            & 0x8080_8080_8080_8080;
                        if (ff_mask & mask) == 0 {
                            buf |= (word & mask) >> bits;
                            bits += added_bits;
                            self.pos += usize::from(add_bytes);
                        } else {
                            let (nb, nbits, _) = self.refill_regs_slow(buf, bits, 27);
                            buf = nb;
                            bits = nbits;
                        }
                    } else {
                        let (nb, nbits, _) = self.refill_regs_slow(buf, bits, 27);
                        buf = nb;
                        bits = nbits;
                    }
                }
                bits >= 27
            }};
        }

        // Step 1: decode DC differential (category 0..=15 in sequential DCT).
        let dc_diff = if ensure27!() {
            let peek = (buf >> dc_tbl.fast_shift) as usize;
            let entry = dc_tbl.fast_lut[peek];
            if (entry & 0x60) != 0 {
                let cbits = (entry & 0x1F) as u8;
                buf <<= cbits;
                bits -= cbits;
                entry >> 12
            } else if entry != 0 {
                let len = (entry & 0x1F) as u8;
                let cat = ((entry >> 8) & 0xFF) as u8;
                buf <<= len;
                bits -= len;
                if cat > 15 {
                    if self.conceal {
                        self.bad_huff += 1;
                        0
                    } else {
                        self.commit(BitCache { buf, bits });
                        return Err(err_invalid_huff());
                    }
                } else {
                    let raw = (buf >> (64 - cat)) as i32;
                    buf <<= cat;
                    bits -= cat;
                    huff_extend(raw, cat)
                }
            } else {
                let (val, nb, nbits) = self.decode_dc_diff_cold(dc_tbl, buf, bits, false)?;
                buf = nb;
                bits = nbits;
                val
            }
        } else {
            let (val, nb, nbits) = self.decode_dc_diff_cold(dc_tbl, buf, bits, true)?;
            buf = nb;
            bits = nbits;
            val
        };

        // Step 2: fast check for DC-only block (first AC symbol is EOB).
        // `ensure27!` in Step 1 leaves >= 37 buffered bits on normal scans.
        if bits >= 27 {
            let peek = (buf >> (64 - LUT_BITS)) as usize;
            let entry = ac_tbl.fast_lut[peek];
            if (entry & 0x40) != 0 {
                let cbits = (entry & 0x1F) as u8;
                buf <<= cbits;
                bits -= cbits;
                *c = BitCache { buf, bits };
                return Ok((dc_diff, 0, false));
            }
        }

        coeffs_nat[1..64].fill(0);
        let mut k = 1usize;
        let mut nat_or = 0u8;
        let mut oob_warn = false;
        while k < 64 {
            if ensure27!() {
                let peek = (buf >> (64 - LUT_BITS)) as usize;
                let entry = ac_tbl.fast_lut[peek];
                if (entry & 0x20) != 0 {
                    let cbits = (entry & 0x1F) as u8;
                    buf <<= cbits;
                    bits -= cbits;
                    k += ((entry >> 8) & 0x0F) as usize;
                    if k >= 64 {
                        if strict {
                            self.commit(BitCache { buf, bits });
                            return Err(err_corrupt_ac_oob());
                        }
                        oob_warn = true;
                        break;
                    }
                    let nat = ZIGZAG_NAT_U8[k];
                    nat_or |= nat;
                    coeffs_nat[usize::from(nat)] = entry >> 12;
                    k += 1;
                    continue;
                }
                if (entry & 0x40) != 0 {
                    let cbits = (entry & 0x1F) as u8;
                    buf <<= cbits;
                    bits -= cbits;
                    break;
                }
                let (sym, len) = if entry != 0 {
                    ((entry >> 8) as u8, (entry & 0x1F) as u8)
                } else if let Some(pair) = Self::decode_huff_long_regs(ac_tbl, buf) {
                    pair
                } else if self.conceal {
                    buf <<= 16;
                    bits -= 16;
                    self.bad_huff += 1;
                    break;
                } else {
                    self.commit(BitCache { buf, bits });
                    return Err(err_invalid_huff());
                };
                buf <<= len;
                bits -= len;
                let size = sym & 0x0F;
                if size == 0 {
                    if sym == 0xF0 {
                        k += 16;
                        continue;
                    }
                    if sym == 0x00 {
                        break;
                    }
                    if self.conceal {
                        self.bad_huff += 1;
                        break;
                    }
                    self.commit(BitCache { buf, bits });
                    return Err(err_invalid_huff());
                }
                k += usize::from(sym >> 4);
                if k >= 64 {
                    if strict {
                        self.commit(BitCache { buf, bits });
                        return Err(err_corrupt_ac_oob());
                    }
                    oob_warn = true;
                    if bits < size {
                        let (nb, nbits, ok) = self.refill_regs_slow(buf, bits, size);
                        buf = nb;
                        bits = nbits;
                        if !ok {
                            if self.conceal {
                                self.hit_eof = true;
                                buf = 0;
                                bits = 0;
                                break;
                            }
                            self.commit(BitCache { buf, bits });
                            return Err(JpegError::UnexpectedEof);
                        }
                    }
                    buf <<= size;
                    bits -= size;
                    break;
                }
                if bits < size {
                    let (nb, nbits, ok) = self.refill_regs_slow(buf, bits, size);
                    buf = nb;
                    bits = nbits;
                    if !ok {
                        if self.conceal {
                            self.hit_eof = true;
                            let raw = (buf >> (64 - size)) as i32;
                            buf = 0;
                            bits = 0;
                            let nat = ZIGZAG_NAT_U8[k];
                            nat_or |= nat;
                            coeffs_nat[usize::from(nat)] = huff_extend(raw, size);
                            k += 1;
                            continue;
                        }
                        self.commit(BitCache { buf, bits });
                        return Err(JpegError::UnexpectedEof);
                    }
                }
                let raw = (buf >> (64 - size)) as i32;
                buf <<= size;
                bits -= size;
                let nat = ZIGZAG_NAT_U8[k];
                nat_or |= nat;
                coeffs_nat[usize::from(nat)] = huff_extend(raw, size);
                k += 1;
                continue;
            }

            // Cold EOF tail (< 27 buffered bits remain near end-of-scan).
            self.commit(BitCache { buf, bits });
            let done = self.decode_seq_ac_tail(
                ac_tbl,
                coeffs_nat,
                &mut k,
                &mut nat_or,
                &mut oob_warn,
                strict,
            )?;
            buf = self.buf;
            bits = self.bits;
            if done {
                break;
            }
        }
        *c = BitCache { buf, bits };
        Ok((dc_diff, nat_or, oob_warn))
    }

    #[cold]
    #[inline(never)]
    fn decode_dc_diff_cold(
        &mut self,
        dc_tbl: &HuffDecodeTable,
        buf: u64,
        bits: u8,
        use_lut: bool,
    ) -> Result<(i32, u64, u8)> {
        self.commit(BitCache { buf, bits });
        let cat = if use_lut {
            self.decode_huff(dc_tbl)?
        } else {
            self.decode_huff_slow(dc_tbl)?
        };
        if cat > 15 {
            if self.conceal {
                self.bad_huff += 1;
                return Ok((0, self.buf, self.bits));
            }
            return Err(err_invalid_huff());
        }
        let val = self.receive_extend(cat)?;
        Ok((val, self.buf, self.bits))
    }

    #[inline(never)]
    fn decode_huff_long_regs(tbl: &HuffDecodeTable, buf: u64) -> Option<(u8, u8)> {
        let mut l = 1usize;
        while l <= 16 {
            let maxc = tbl.maxcode[l];
            if maxc >= 0 {
                let code = (buf >> (64 - l)) as i32;
                if code <= maxc {
                    let idx = usize::try_from(code + tbl.valoffset[l]).ok()?;
                    let sym = *tbl.values.get(idx)?;
                    return Some((sym, l as u8));
                }
            }
            l += 1;
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn decode_seq_ac_tail(
        &mut self,
        ac_tbl: &HuffDecodeTable,
        coeffs_nat: &mut [i32; 64],
        k: &mut usize,
        nat_or: &mut u8,
        oob_warn: &mut bool,
        strict: bool,
    ) -> Result<bool> {
        let sym = self.decode_huff(ac_tbl)?;
        if sym == 0x00 {
            return Ok(true);
        }
        let run = usize::from(sym >> 4);
        let size = sym & 0x0F;
        if size == 0 {
            if sym == 0xF0 {
                *k += 16;
                return Ok(false);
            }
            if self.conceal {
                self.bad_huff += 1;
                return Ok(true);
            }
            return Err(err_invalid_huff());
        }
        *k += run;
        if *k >= 64 {
            if strict {
                return Err(err_corrupt_ac_oob());
            }
            *oob_warn = true;
            let _ = self.read_bits(size)?;
            return Ok(true);
        }
        let nat = ZIGZAG_NAT_U8[*k];
        *nat_or |= nat;
        coeffs_nat[usize::from(nat)] = self.receive_extend(size)?;
        *k += 1;
        Ok(false)
    }

    /// Decode one sequential DCT block's DC delta (`0..=15`) and AC coefficients into natural order
    /// (`coeffs_nat[1..64]`), returning `(dc_diff, nat_or, spectral_oob_warn)`.
    #[inline(always)]
    pub(crate) fn decode_seq_block_natural(
        &mut self,
        dc_tbl: &HuffDecodeTable,
        ac_tbl: &HuffDecodeTable,
        coeffs_nat: &mut [i32; 64],
        strict: bool,
    ) -> Result<(i32, u8, bool)> {
        let mut c = self.cache();
        let res = self.decode_seq_block_natural_cached(&mut c, dc_tbl, ac_tbl, coeffs_nat, strict);
        if res.is_ok() {
            self.commit(c);
        }
        res
    }

    /// Synchronize to the expected restart marker `RSTm` (`expected_rst` in `0..=7`).
    ///
    /// Returns `Ok(resynced)` where `resynced` is `true` if resynchronization had to skip
    /// corrupt data or an out-of-phase marker.
    pub(crate) fn align_and_expect_restart(
        &mut self,
        expected_rst: u8,
        strict: bool,
    ) -> Result<bool> {
        // Discard remaining intra-byte padding bits in the current restart interval.
        let discard = self.bits % 8;
        if discard != 0 {
            self.buf <<= discard;
            self.bits -= discard;
        }
        let target = MARKER_RST0 + (expected_rst & 7);
        if self.seen_marker == Some(target) && self.bits == 0 {
            self.seen_marker = None;
            return Ok(false);
        }

        if strict {
            let found = self.seen_marker.unwrap_or(0);
            return Err(JpegError::InvalidRestartMarker {
                expected: expected_rst & 7,
                found,
            });
        }

        // Permissive resync: discard buffered bits and scan forward for the next RST marker or EOI.
        self.buf = 0;
        self.bits = 0;
        if let Some(m) = self.seen_marker {
            if (MARKER_RST0..=MARKER_RST7).contains(&m) {
                self.seen_marker = None;
                return Ok(true);
            }
            // Leave non-RST markers (like EOI/SOS) in `seen_marker` so scan loop sees them.
            return Ok(true);
        }

        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF {
                let mut mpos = self.pos + 1;
                while mpos < self.data.len() && self.data[mpos] == 0xFF {
                    mpos += 1;
                }
                if mpos >= self.data.len() {
                    self.pos = mpos;
                    break;
                }
                let m = self.data[mpos];
                if m == 0x00 {
                    self.pos = mpos + 1;
                    continue;
                }
                self.pos = mpos + 1;
                if (MARKER_RST0..=MARKER_RST7).contains(&m) {
                    return Ok(true);
                }
                self.seen_marker = Some(m);
                return Ok(true);
            }
            self.pos += 1;
        }
        Err(JpegError::UnexpectedEof)
    }

    /// Byte-align at the end of a scan and return the next marker byte (or scan for it if needed).
    pub(crate) fn finish_scan(&mut self) -> Option<u8> {
        let discard = self.bits % 8;
        if discard != 0 {
            self.buf <<= discard;
            self.bits -= discard;
        }
        if let Some(m) = self.seen_marker.take() {
            return Some(m);
        }
        // Scan until the next non-stuffed marker if any padding bytes remain.
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF {
                let mut mpos = self.pos + 1;
                while mpos < self.data.len() && self.data[mpos] == 0xFF {
                    mpos += 1;
                }
                if mpos >= self.data.len() {
                    self.pos = mpos;
                    return None;
                }
                let m = self.data[mpos];
                if m == 0x00 {
                    self.pos = mpos + 1;
                    continue;
                }
                self.pos = mpos + 1;
                return Some(m);
            }
            self.pos += 1;
        }
        None
    }
}

/// Fast JPEG Huffman encoding table mapping symbol `0..=255` -> `(code, bit_len)`.
#[derive(Debug, Clone)]
pub(crate) struct HuffEncodeTable {
    /// Packed `(code << 8) | len` (`len == 0` means symbol not present).
    packed: [u32; 256],
    /// Pre-shifted packed `((code << (sym & 15)) << 8) | (len + (sym & 15))` (`0` = absent).
    packed64: [u64; 256],
}

impl HuffEncodeTable {
    /// Construct encoding LUT from a validated [`HuffTableSpec`].
    pub(crate) fn from_spec(spec: &HuffTableSpec) -> Result<Self> {
        spec.validate()?;
        let mut packed = [0u32; 256];
        let mut packed64 = [0u64; 256];

        let mut code: u32 = 0;
        let mut val_idx = 0usize;
        for (bit_idx, &count) in spec.bits.iter().enumerate() {
            let len = (bit_idx + 1) as u32;
            for _ in 0..count {
                let sym = usize::from(spec.values[val_idx]);
                packed[sym] = (code << 8) | len;
                let extra_bits = (sym & 15) as u32;
                packed64[sym] =
                    ((u64::from(code) << extra_bits) << 8) | u64::from(len + extra_bits);
                code += 1;
                val_idx += 1;
            }
            code <<= 1;
        }

        Ok(Self { packed, packed64 })
    }

    #[inline(always)]
    pub(crate) const fn lookup(&self, sym: u8) -> (u16, u8) {
        let p = self.packed[sym as usize];
        ((p >> 8) as u16, p as u8)
    }
}

/// Precomputed 1-step LUT for 8-bit `SOF3` lossless predictor differentials (`-510..=510`).
///
/// Each entry packs `(combined_bits << 5) | total_len` (`0` = missing Huffman symbol).
pub(crate) struct LosslessFastLut {
    entries: [u32; 1021],
}

impl LosslessFastLut {
    pub(crate) fn from_table(tbl: &HuffEncodeTable) -> Self {
        let mut entries = [0u32; 1021];
        for diff in -510..=510i32 {
            let (cat, extra) = BitWriter::encode_category_bits(diff);
            let p = tbl.packed[cat as usize];
            let huff_len = p as u8;
            if huff_len != 0 {
                let code = p >> 8;
                let combined = (code << cat) | u32::from(extra);
                let total_len = u32::from(huff_len + cat);
                entries[(diff + 510) as usize] = (combined << 5) | total_len;
            }
        }
        Self { entries }
    }

    #[inline(always)]
    pub(crate) fn lookup_diff(&self, diff: i32) -> u32 {
        self.entries[(diff + 510) as usize]
    }
}

/// Register-cacheable snapshot of [`BitWriter`]'s 64-bit MSB shift buffer.
#[derive(Clone, Copy)]
pub(crate) struct BitWriteCache {
    pub(crate) buf: u64,
    pub(crate) bits: u8,
}

/// Fast 64-bit bitstream writer performing SWAR-accelerated `0xFF -> 0xFF 0x00` byte stuffing
/// into a local staging buffer to eliminate per-word `Vec` length/capacity updates.
pub(crate) struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    buf: u64,
    /// Number of currently pending valid bits in bottom of `buf` (`0..=31` between operations).
    bits: u8,
    stage: [u8; 2064],
    staged: usize,
    raw: [u64; 128],
}

impl<'a> BitWriter<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            buf: 0,
            bits: 0,
            stage: [0u8; 2064],
            staged: 0,
            raw: [0u64; 128],
        }
    }

    #[inline(always)]
    pub(crate) const fn write_cache(&self) -> BitWriteCache {
        BitWriteCache {
            buf: self.buf,
            bits: self.bits,
        }
    }

    #[inline(always)]
    pub(crate) const fn commit_cache(&mut self, c: BitWriteCache) {
        self.buf = c.buf;
        self.bits = c.bits;
    }

    #[cold]
    #[inline(never)]
    fn drain_stage(&mut self) {
        self.out.extend_from_slice(&self.stage[..self.staged]);
        self.staged = 0;
    }

    #[cold]
    #[inline(never)]
    fn drain_stage_to(stage: &mut [u8; 2064], pos: usize, out: &mut Vec<u8>) -> usize {
        out.extend_from_slice(&stage[..pos.min(2048)]);
        0
    }

    #[cold]
    #[inline(never)]
    fn stage_u32_stuffed(stage: &mut [u8; 2064], pos: usize, word: u32) -> usize {
        let mut p = pos & 2047;
        for b in word.to_be_bytes() {
            stage[p & 2047] = b;
            p += 1;
            if b == 0xFF {
                stage[p & 2047] = 0x00;
                p += 1;
            }
        }
        p
    }

    #[cold]
    #[inline(never)]
    fn stage_u64_stuffed(stage: &mut [u8; 2064], pos: usize, word: u64) -> usize {
        debug_assert!(pos <= 2032);
        let mut p = pos & 2047;
        for b in word.to_be_bytes() {
            let q = p & 2047;
            stage[q] = b;
            stage[q + 1] = 0;
            p += 1 + usize::from(b == 0xFF);
        }
        p
    }

    #[inline(never)]
    fn flush_raw_words(&mut self, len: usize) {
        let count = len.min(127);
        if self.staged + count * 16 > 2048 {
            self.drain_stage();
        }
        let c1 = 0x0101_0101_0101_0101u64;
        let mut pos = self.staged;
        for &full in &self.raw[..count] {
            if (((!full).wrapping_sub(c1)) & full & (c1 << 7)) == 0 {
                let s = pos & 2047;
                self.stage[s..s + 8].copy_from_slice(&full.to_be_bytes());
                pos += 8;
            } else {
                pos = Self::stage_u64_stuffed(&mut self.stage, pos, full);
            }
        }
        self.staged = pos;
    }

    #[inline(always)]
    fn flush_u32_regs(&mut self, buf: u64, bits: &mut u8) {
        *bits -= 32;
        let word = (buf >> *bits) as u32;
        if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
            if self.staged + 4 > 2048 {
                self.drain_stage();
            }
            let pos = self.staged & 2047;
            self.stage[pos..pos + 4].copy_from_slice(&word.to_be_bytes());
            self.staged = pos + 4;
        } else {
            self.flush_u32_stuffed(word);
        }
    }

    #[inline(always)]
    fn flush_u32(&mut self) {
        let mut bits = self.bits;
        self.flush_u32_regs(self.buf, &mut bits);
        self.bits = bits;
    }

    #[cold]
    #[inline(never)]
    fn flush_u32_stuffed(&mut self, word: u32) {
        if self.staged + 8 > 2048 {
            self.drain_stage();
        }
        self.staged = Self::stage_u32_stuffed(&mut self.stage, self.staged, word);
    }

    #[inline(always)]
    pub(crate) fn write_raw_bits_u32(&mut self, bits: u32, len: u8) {
        self.buf = (self.buf << len) | u64::from(bits);
        self.bits += len;
        if self.bits >= 32 {
            self.flush_u32();
        }
    }

    #[inline(always)]
    pub(crate) fn write_bits_cached(&mut self, c: &mut BitWriteCache, val: u16, len: u8) {
        debug_assert!(len > 0);
        let mask = BIT_MASKS[len as usize] as u64;
        c.buf = (c.buf << len) | (u64::from(val) & mask);
        c.bits += len;
        if c.bits >= 32 {
            self.flush_u32_regs(c.buf, &mut c.bits);
        }
    }

    /// Encode one 8x8 zigzag DCT block directly with register-local bit buffer and bitmask scan.
    #[inline]
    pub(crate) fn write_dct_block_cached(
        &mut self,
        c: &mut BitWriteCache,
        block: &[i16; 64],
        prev_dc: &mut i32,
        dc_tbl: &HuffEncodeTable,
        ac_tbl: &HuffEncodeTable,
    ) -> Result<()> {
        if self.staged > 1500 {
            self.drain_stage();
        }
        let mut buf = c.buf;
        let mut bits = c.bits;
        let mut pos = self.staged;
        let mut pdc = *prev_dc;

        let res = Self::encode_dct_block_regs(
            &mut self.stage,
            &mut buf,
            &mut bits,
            &mut pos,
            block,
            &mut pdc,
            dc_tbl,
            ac_tbl,
        );
        *prev_dc = pdc;
        c.buf = buf;
        c.bits = bits;
        self.staged = pos;
        res
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn encode_dct_block_regs(
        stage: &mut [u8; 2064],
        buf_io: &mut u64,
        bits_io: &mut u8,
        pos_io: &mut usize,
        block: &[i16; 64],
        prev_dc: &mut i32,
        dc_tbl: &HuffEncodeTable,
        ac_tbl: &HuffEncodeTable,
    ) -> Result<()> {
        let mut buf = *buf_io;
        let mut bits = *bits_io;
        let mut pos = *pos_io;

        macro_rules! flush_word {
            () => {
                if bits >= 32 {
                    bits -= 32;
                    let word = (buf >> bits) as u32;
                    if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
                        stage[pos..pos + 4].copy_from_slice(&word.to_be_bytes());
                        pos += 4;
                    } else {
                        pos = Self::stage_u32_stuffed(stage, pos, word);
                    }
                }
            };
        }

        let dc = i32::from(block[0]);
        let diff = dc - *prev_dc;
        *prev_dc = dc;
        let (dc_cat, dc_extra) = Self::cat_extra_dct_fast(diff);
        let p_dc = dc_tbl.packed[dc_cat as usize];
        let h_dc = p_dc as u8;
        if h_dc == 0 {
            *buf_io = buf;
            *bits_io = bits;
            *pos_io = pos;
            return Err(err_invalid_huff());
        }
        let comb_dc = (u64::from(p_dc >> 8) << dc_cat) | u64::from(dc_extra);
        buf = (buf << (h_dc + dc_cat)) | comb_dc;
        bits += h_dc + dc_cat;
        flush_word!();

        let mut mask = nz_mask_64(block) & !1u64;
        if mask == 0 {
            let p_eob = ac_tbl.packed[0];
            let l_eob = p_eob as u8;
            if l_eob == 0 {
                *buf_io = buf;
                *bits_io = bits;
                *pos_io = pos;
                return Err(err_invalid_huff());
            }
            buf = (buf << l_eob) | u64::from(p_eob >> 8);
            bits += l_eob;
            flush_word!();
            *buf_io = buf;
            *bits_io = bits;
            *pos_io = pos;
            return Ok(());
        }

        let mut prev_k = 1u32;
        let has_eob = (mask & (1u64 << 63)) == 0;
        while mask != 0 {
            let k = mask.trailing_zeros();
            let mut r = k - prev_k;
            prev_k = k + 1;
            mask &= mask - 1;
            while r >= 16 {
                let p_zrl = ac_tbl.packed[0xF0];
                let l_zrl = p_zrl as u8;
                if l_zrl == 0 {
                    *buf_io = buf;
                    *bits_io = bits;
                    *pos_io = pos;
                    return Err(err_invalid_huff());
                }
                buf = (buf << l_zrl) | u64::from(p_zrl >> 8);
                bits += l_zrl;
                flush_word!();
                r -= 16;
            }
            let coef = i32::from(block[k as usize]);
            let (ac_cat, ac_extra) = Self::cat_extra_dct_fast(coef);
            let p_ac = ac_tbl.packed[((r as usize) << 4) | usize::from(ac_cat)];
            let h_ac = p_ac as u8;
            if h_ac == 0 {
                *buf_io = buf;
                *bits_io = bits;
                *pos_io = pos;
                return Err(err_invalid_huff());
            }
            let comb_ac = (u64::from(p_ac >> 8) << ac_cat) | u64::from(ac_extra);
            let tot = h_ac + ac_cat;
            buf = (buf << tot) | comb_ac;
            bits += tot;
            flush_word!();
        }
        if has_eob {
            let p_eob = ac_tbl.packed[0];
            let l_eob = p_eob as u8;
            if l_eob == 0 {
                *buf_io = buf;
                *bits_io = bits;
                *pos_io = pos;
                return Err(err_invalid_huff());
            }
            buf = (buf << l_eob) | u64::from(p_eob >> 8);
            bits += l_eob;
            flush_word!();
        }
        *buf_io = buf;
        *bits_io = bits;
        *pos_io = pos;
        Ok(())
    }
}

macro_rules! encode_row_blk_inline {
    ($stage:expr, $out:expr, $buf:expr, $bits:expr, $pos:expr,
     $row:expr, $b:expr, $nz:expr, $pdc:expr, $dc_t:expr, $ac_t:expr, $bad_huff:expr, $lbl:tt) => {{
        if $pos > 1500 {
            $pos = BitWriter::drain_stage_to(&mut $stage, $pos, $out);
        }
        macro_rules! flush_word {
            () => {
                if $bits >= 32 {
                    $bits -= 32;
                    let word = ($buf >> $bits) as u32;
                    if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
                        let s = $pos & 2047;
                        $stage[s..s + 4].copy_from_slice(&word.to_be_bytes());
                        $pos += 4;
                    } else {
                        $pos = BitWriter::stage_u32_stuffed(&mut $stage, $pos, word);
                    }
                }
            };
        }

        let dc = i32::from($row[0][$b & 7]);
        let diff = dc - *$pdc;
        *$pdc = dc;
        let (dc_cat, dc_extra) = BitWriter::cat_extra_dct_fast(diff);
        let p_dc = $dc_t.packed[(dc_cat as usize) & 15];
        let h_dc = p_dc as u8;
        if h_dc == 0 {
            $bad_huff = true;
            break $lbl;
        }
        let comb_dc = (u64::from(p_dc >> 8) << dc_cat) | u64::from(dc_extra);
        $buf = ($buf << (h_dc + dc_cat)) | comb_dc;
        $bits += h_dc + dc_cat;
        flush_word!();

        let mut mask = $nz & !1u64;
        if mask == 0 {
            let p_eob = $ac_t.packed[0];
            let l_eob = p_eob as u8;
            if l_eob == 0 {
                $bad_huff = true;
                break $lbl;
            }
            $buf = ($buf << l_eob) | u64::from(p_eob >> 8);
            $bits += l_eob;
            flush_word!();
        } else {
            let mut prev_k = 1u32;
            let has_eob = (mask & (1u64 << 63)) == 0;
            while mask != 0 {
                let k = mask.trailing_zeros();
                let mut r = k - prev_k;
                prev_k = k + 1;
                mask &= mask - 1;
                while r >= 16 {
                    let p_zrl = $ac_t.packed[0xF0];
                    let l_zrl = p_zrl as u8;
                    if l_zrl == 0 {
                        $bad_huff = true;
                        break $lbl;
                    }
                    $buf = ($buf << l_zrl) | u64::from(p_zrl >> 8);
                    $bits += l_zrl;
                    flush_word!();
                    r -= 16;
                }
                let coef = i32::from($row[(k as usize) & 63][$b & 7]);
                let (ac_cat, ac_extra) = BitWriter::cat_extra_dct_fast(coef);
                let p_ac = $ac_t.packed[(((r as usize) & 15) << 4) | (usize::from(ac_cat) & 15)];
                let h_ac = p_ac as u8;
                if h_ac == 0 {
                    $bad_huff = true;
                    break $lbl;
                }
                let comb_ac = (u64::from(p_ac >> 8) << ac_cat) | u64::from(ac_extra);
                let tot = h_ac + ac_cat;
                $buf = ($buf << tot) | comb_ac;
                $bits += tot;
                flush_word!();
            }
            if has_eob {
                let p_eob = $ac_t.packed[0];
                let l_eob = p_eob as u8;
                if l_eob == 0 {
                    $bad_huff = true;
                    break $lbl;
                }
                $buf = ($buf << l_eob) | u64::from(p_eob >> 8);
                $bits += l_eob;
                flush_word!();
            }
        }
    }};
}

impl BitWriter<'_> {
    #[inline(always)]
    fn normalize_cache_32(&mut self, c: &mut BitWriteCache) {
        if self.staged > 1500 {
            self.drain_stage();
        }
        let mut rem = self.bits;
        let buf = self.buf;
        while rem >= 32 {
            let sh = 64 - rem;
            let word = ((buf << sh) >> 32) as u32;
            rem -= 32;
            if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
                let s = self.staged & 2047;
                self.stage[s..s + 4].copy_from_slice(&word.to_be_bytes());
                self.staged += 4;
            } else {
                self.staged = Self::stage_u32_stuffed(&mut self.stage, self.staged, word);
            }
        }
        let masked = if rem == 0 {
            0
        } else {
            buf & (!0u64 >> (64 - rem))
        };
        self.buf = masked;
        self.bits = rem;
        c.buf = masked;
        c.bits = rem;
    }

    /// Encode `count` (`1..=8`) single-component blocks from row-major batch8 output.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dct_blocks_1c_row(
        &mut self,
        c: &mut BitWriteCache,
        y: &[[i16; 8]; 64],
        m_y: &[u64; 8],
        count: usize,
        prev_dc: &mut i32,
        dc_tbl: &HuffEncodeTable,
        ac_tbl: &HuffEncodeTable,
    ) -> Result<()> {
        let mut buf = c.buf;
        let mut bits = c.bits;
        let mut pos = self.staged;
        let mut dc0 = *prev_dc;
        let mut bad_huff = false;
        'mcu: for (k, &nz) in m_y.iter().enumerate().take(count) {
            encode_row_blk_inline!(
                self.stage, self.out, buf, bits, pos, y, k, nz, &mut dc0, dc_tbl, ac_tbl,
                bad_huff, 'mcu
            );
        }
        *prev_dc = dc0;
        c.buf = buf;
        c.bits = bits;
        self.staged = pos;
        if bad_huff {
            return Err(err_invalid_huff());
        }
        Ok(())
    }

    /// Shared inner block encoder for row-major batch8 MCU loops (`64`-bit split staging buffer).
    ///
    /// Keeps `buf`, `free`, `pos`, and `dcs` in registers across all blocks in the MCU chunk.
    #[inline(always)]
    fn encode_row_slots_64(
        &mut self,
        c: &mut BitWriteCache,
        slots: &[(&[[i16; 8]; 64], u64, usize, usize)],
        dcs: &mut [i32; 3],
        dc_tbls: [&HuffEncodeTable; 3],
        ac_tbls: [&HuffEncodeTable; 3],
    ) -> Result<()> {
        let mut buf = c.buf;
        let mut free: i32 = 64 - i32::from(c.bits);
        let mut rw = 0usize;
        let mut bad_huff = false;

        macro_rules! emit_64_row {
            ($comb:expr, $tot:expr) => {{
                let comb: u64 = $comb;
                let tot: i32 = i32::from($tot);
                free -= tot;
                if free >= 0 {
                    buf = (buf << tot) | comb;
                } else {
                    let pre = tot + free;
                    let rem = -free;
                    let full = (buf << pre) | (comb >> rem);
                    self.raw[rw & 127] = full;
                    rw += 1;
                    buf = comb;
                    free += 64;
                }
            }};
        }

        'slots: for &(row, nz, b, ci) in slots {
            let dc_tbl = dc_tbls[ci];
            let ac_tbl = ac_tbls[ci];
            let b_idx = b & 7;
            let dc = i32::from(row[0][b_idx]);
            let diff = dc - dcs[ci];
            dcs[ci] = dc;
            let (dc_cat, dc_extra) = Self::cat_extra_dct_fast(diff);
            let p_dc = dc_tbl.packed64.get(dc_cat as usize).copied().unwrap_or(0);
            let tot_dc = p_dc as u8;
            if tot_dc == 0 {
                bad_huff = true;
                break 'slots;
            }
            emit_64_row!((p_dc >> 8) | u64::from(dc_extra), tot_dc);

            let mut mask = nz & !1u64;
            if mask == 0 {
                let p_eob = ac_tbl.packed64[0];
                let l_eob = p_eob as u8;
                if l_eob == 0 {
                    bad_huff = true;
                    break 'slots;
                }
                emit_64_row!(p_eob >> 8, l_eob);
            } else {
                let mut prev_k = 1u32;
                let has_eob = (mask & (1u64 << 63)) == 0;
                while mask != 0 {
                    let k = mask.trailing_zeros();
                    let mut r = k - prev_k;
                    prev_k = k + 1;
                    mask &= mask - 1;
                    while r >= 16 {
                        let p_zrl = ac_tbl.packed64[0xF0];
                        let l_zrl = p_zrl as u8;
                        if l_zrl == 0 {
                            bad_huff = true;
                            break 'slots;
                        }
                        emit_64_row!(p_zrl >> 8, l_zrl);
                        r -= 16;
                    }
                    let coef = i32::from(row[(k as usize) & 63][b_idx]);
                    let (ac_cat, ac_extra) = Self::cat_extra_dct_fast(coef);
                    let p_ac =
                        ac_tbl.packed64[(((r as usize) & 15) << 4) | (usize::from(ac_cat) & 15)];
                    let tot_ac = p_ac as u8;
                    if tot_ac == 0 {
                        bad_huff = true;
                        break 'slots;
                    }
                    emit_64_row!((p_ac >> 8) | u64::from(ac_extra), tot_ac);
                }
                if has_eob {
                    let p_eob = ac_tbl.packed64[0];
                    let l_eob = p_eob as u8;
                    if l_eob == 0 {
                        bad_huff = true;
                        break 'slots;
                    }
                    emit_64_row!(p_eob >> 8, l_eob);
                }
            }
            if rw > 95 {
                self.flush_raw_words(rw);
                rw = 0;
            }
        }

        if rw > 0 {
            self.flush_raw_words(rw);
        }
        self.buf = buf;
        self.bits = (64 - free) as u8;
        self.normalize_cache_32(c);
        if bad_huff {
            return Err(err_invalid_huff());
        }
        Ok(())
    }

    /// Encode `count` (`1..=8`) horizontally adjacent 4:2:0 MCUs directly from row-major batch8 output.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dct_blocks_420_mcu8_row(
        &mut self,
        c: &mut BitWriteCache,
        y_top: (&[[i16; 8]; 64], &[[i16; 8]; 64]),
        y_bot: (&[[i16; 8]; 64], &[[i16; 8]; 64]),
        cb: &[[i16; 8]; 64],
        cr: &[[i16; 8]; 64],
        m_y_top: (&[u64; 8], &[u64; 8]),
        m_y_bot: (&[u64; 8], &[u64; 8]),
        m_cb: &[u64; 8],
        m_cr: &[u64; 8],
        count: usize,
        prev_dc: &mut [i32; 4],
        dc_tbls: [&HuffEncodeTable; 3],
        ac_tbls: [&HuffEncodeTable; 3],
    ) -> Result<()> {
        let mut slots = [(cb, 0u64, 0usize, 0usize); 48];
        let mut n = 0usize;
        for k in 0..count {
            let (yt, yb, mt, mb, bi) = if k < 4 {
                (y_top.0, y_bot.0, m_y_top.0, m_y_bot.0, k * 2)
            } else {
                (y_top.1, y_bot.1, m_y_top.1, m_y_bot.1, (k - 4) * 2)
            };
            slots[n] = (yt, mt[bi], bi, 0);
            slots[n + 1] = (yt, mt[bi + 1], bi + 1, 0);
            slots[n + 2] = (yb, mb[bi], bi, 0);
            slots[n + 3] = (yb, mb[bi + 1], bi + 1, 0);
            slots[n + 4] = (cb, m_cb[k & 7], k, 1);
            slots[n + 5] = (cr, m_cr[k & 7], k, 2);
            n += 6;
        }
        let mut dcs = [prev_dc[0], prev_dc[1], prev_dc[2]];
        let res = self.encode_row_slots_64(c, &slots[..n], &mut dcs, dc_tbls, ac_tbls);
        prev_dc[0] = dcs[0];
        prev_dc[1] = dcs[1];
        prev_dc[2] = dcs[2];
        res
    }

    /// Encode `count` (`1..=8`) horizontally adjacent 4:2:2 MCUs directly from row-major batch8 output.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dct_blocks_422_mcu_row(
        &mut self,
        c: &mut BitWriteCache,
        y0: &[[i16; 8]; 64],
        y1: &[[i16; 8]; 64],
        cb: &[[i16; 8]; 64],
        cr: &[[i16; 8]; 64],
        m_y0: &[u64; 8],
        m_y1: &[u64; 8],
        m_cb: &[u64; 8],
        m_cr: &[u64; 8],
        count: usize,
        prev_dc: &mut [i32; 4],
        dc_tbls: [&HuffEncodeTable; 3],
        ac_tbls: [&HuffEncodeTable; 3],
    ) -> Result<()> {
        let mut slots = [(cb, 0u64, 0usize, 0usize); 32];
        let mut n = 0usize;
        for k in 0..count {
            let (ys, ms, bi) = if k < 4 {
                (y0, m_y0, k * 2)
            } else {
                (y1, m_y1, (k - 4) * 2)
            };
            slots[n] = (ys, ms[bi], bi, 0);
            slots[n + 1] = (ys, ms[bi + 1], bi + 1, 0);
            slots[n + 2] = (cb, m_cb[k & 7], k, 1);
            slots[n + 3] = (cr, m_cr[k & 7], k, 2);
            n += 4;
        }
        let mut dcs = [prev_dc[0], prev_dc[1], prev_dc[2]];
        let res = self.encode_row_slots_64(c, &slots[..n], &mut dcs, dc_tbls, ac_tbls);
        prev_dc[0] = dcs[0];
        prev_dc[1] = dcs[1];
        prev_dc[2] = dcs[2];
        res
    }

    /// Encode `count` (`1..=8`) horizontally adjacent 4:4:0 MCUs directly from row-major batch8 output.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dct_blocks_440_mcu_row(
        &mut self,
        c: &mut BitWriteCache,
        y_top: &[[i16; 8]; 64],
        y_bot: &[[i16; 8]; 64],
        cb: &[[i16; 8]; 64],
        cr: &[[i16; 8]; 64],
        m_yt: &[u64; 8],
        m_yb: &[u64; 8],
        m_cb: &[u64; 8],
        m_cr: &[u64; 8],
        count: usize,
        prev_dc: &mut [i32; 4],
        dc_tbls: [&HuffEncodeTable; 3],
        ac_tbls: [&HuffEncodeTable; 3],
    ) -> Result<()> {
        let mut slots = [(cb, 0u64, 0usize, 0usize); 32];
        let mut n = 0usize;
        for k in 0..count {
            slots[n] = (y_top, m_yt[k & 7], k, 0);
            slots[n + 1] = (y_bot, m_yb[k & 7], k, 0);
            slots[n + 2] = (cb, m_cb[k & 7], k, 1);
            slots[n + 3] = (cr, m_cr[k & 7], k, 2);
            n += 4;
        }
        let mut dcs = [prev_dc[0], prev_dc[1], prev_dc[2]];
        let res = self.encode_row_slots_64(c, &slots[..n], &mut dcs, dc_tbls, ac_tbls);
        prev_dc[0] = dcs[0];
        prev_dc[1] = dcs[1];
        prev_dc[2] = dcs[2];
        res
    }

    /// Encode `count` (`1..=8`) horizontally adjacent 4:4:4 MCUs directly from row-major batch8 output.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_dct_blocks_444_mcu8_row(
        &mut self,
        c: &mut BitWriteCache,
        y: &[[i16; 8]; 64],
        cb: &[[i16; 8]; 64],
        cr: &[[i16; 8]; 64],
        m_y: &[u64; 8],
        m_cb: &[u64; 8],
        m_cr: &[u64; 8],
        count: usize,
        prev_dc: &mut [i32; 4],
        dc_tbls: [&HuffEncodeTable; 3],
        ac_tbls: [&HuffEncodeTable; 3],
    ) -> Result<()> {
        let mut slots = [(cb, 0u64, 0usize, 0usize); 24];
        let mut n = 0usize;
        for k in 0..count {
            slots[n] = (y, m_y[k & 7], k, 0);
            slots[n + 1] = (cb, m_cb[k & 7], k, 1);
            slots[n + 2] = (cr, m_cr[k & 7], k, 2);
            n += 3;
        }
        let mut dcs = [prev_dc[0], prev_dc[1], prev_dc[2]];
        let res = self.encode_row_slots_64(c, &slots[..n], &mut dcs, dc_tbls, ac_tbls);
        prev_dc[0] = dcs[0];
        prev_dc[1] = dcs[1];
        prev_dc[2] = dcs[2];
        res
    }

    /// Encode a complete progressive AC-first scan (`ah == 0`) using register-resident bit staging.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_prog_ac_first_scan(
        &mut self,
        blocks: &[[i16; 64]],
        stride_bw: usize,
        active_bw: usize,
        active_bh: usize,
        ss: usize,
        se: usize,
        al: u8,
        restart_interval: u16,
        max_eob: usize,
        tbl: &HuffEncodeTable,
        cached_masks: Option<&[u64]>,
    ) -> Result<()> {
        let total_mcus = active_bw * active_bh;
        if let Some(masks) = cached_masks.filter(|m| m.len() >= total_mcus) {
            self.write_prog_ac_first_scan_impl::<true>(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                masks,
            )
        } else {
            self.write_prog_ac_first_scan_impl::<false>(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                &[],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_prog_ac_first_scan_impl<const CACHED: bool>(
        &mut self,
        blocks: &[[i16; 64]],
        stride_bw: usize,
        active_bw: usize,
        active_bh: usize,
        ss: usize,
        se: usize,
        al: u8,
        restart_interval: u16,
        max_eob: usize,
        tbl: &HuffEncodeTable,
        cached_masks: &[u64],
    ) -> Result<()> {
        let total_mcus = active_bw * active_bh;
        let ri = usize::from(restart_interval);
        let hi_mask = if se == 63 {
            !0u64
        } else {
            (1u64 << (se + 1)) - 1
        };
        let band_mask = hi_mask ^ ((1u64 << ss) - 1);
        let se_bit = 1u64 << se;

        let mut buf = self.buf;
        let mut bits = self.bits;
        let mut pos = self.staged;
        let mut eobrun = 0usize;
        let mut mcu_idx = 0usize;
        let mut rst_num = 0u8;

        macro_rules! flush_word {
            () => {
                if bits >= 32 {
                    if pos > 1900 {
                        self.staged = pos;
                        self.drain_stage();
                        pos = 0;
                    }
                    bits -= 32;
                    let word = (buf >> bits) as u32;
                    if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
                        self.stage[pos..pos + 4].copy_from_slice(&word.to_be_bytes());
                        pos += 4;
                    } else {
                        pos = Self::stage_u32_stuffed(&mut self.stage, pos, word);
                    }
                }
            };
        }

        macro_rules! emit_huff_extra {
            ($sym:expr, $extra:expr, $elen:expr) => {{
                let p = tbl.packed[usize::from($sym)];
                let hlen = p as u8;
                if hlen == 0 {
                    self.buf = buf;
                    self.bits = bits;
                    self.staged = pos;
                    return Err(err_invalid_huff());
                }
                let comb = (u64::from(p >> 8) << $elen) | u64::from($extra);
                let tot = hlen + $elen;
                buf = (buf << tot) | comb;
                bits += tot;
                flush_word!();
            }};
        }

        macro_rules! flush_eob {
            () => {
                if eobrun > 0 {
                    let n_bits = (usize::BITS - eobrun.leading_zeros() - 1) as u8;
                    let extra = (eobrun - (1usize << n_bits)) as u16;
                    emit_huff_extra!(n_bits << 4, extra, n_bits);
                    eobrun = 0;
                }
            };
        }

        for by in 0..active_bh {
            let blk_row = &blocks[by * stride_bw..by * stride_bw + active_bw];
            let mask_row = if CACHED {
                &cached_masks[by * active_bw..(by + 1) * active_bw]
            } else {
                &[]
            };
            for bx in 0..active_bw {
                let mut mask = if CACHED {
                    mask_row[bx]
                } else {
                    nz_mask_thresh_64(&blk_row[bx], al) & band_mask
                };
                if mask == 0 {
                    eobrun += 1;
                    if eobrun >= max_eob {
                        flush_eob!();
                    }
                } else {
                    let block = &blk_row[bx];
                    flush_eob!();
                    let mut prev_k = ss as u32;
                    let trailing_zero = (mask & se_bit) == 0;
                    while mask != 0 {
                        let k = mask.trailing_zeros();
                        let mut r = k - prev_k;
                        prev_k = k + 1;
                        mask &= mask - 1;
                        while r >= 16 {
                            emit_huff_extra!(0xF0u8, 0u16, 0u8);
                            r -= 16;
                        }
                        let coef = block[k as usize];
                        let mag = i32::from(coef.abs()) >> al;
                        let signed_val = if coef < 0 { -mag } else { mag };
                        let (cat, extra) = Self::cat_extra_dct_fast(signed_val);
                        emit_huff_extra!(((r as u8) << 4) | cat, extra, cat);
                    }
                    if trailing_zero {
                        eobrun += 1;
                        if eobrun >= max_eob {
                            flush_eob!();
                        }
                    }
                }
                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                    flush_eob!();
                    self.buf = buf;
                    self.bits = bits;
                    self.staged = pos;
                    self.emit_restart(rst_num);
                    buf = self.buf;
                    bits = self.bits;
                    pos = self.staged;
                    rst_num = (rst_num + 1) & 7;
                }
            }
        }

        if eobrun > 0 {
            let n_bits = (usize::BITS - eobrun.leading_zeros() - 1) as u8;
            let extra = (eobrun - (1usize << n_bits)) as u16;
            emit_huff_extra!(n_bits << 4, extra, n_bits);
        }
        self.buf = buf;
        self.bits = bits;
        self.staged = pos;
        self.flush_ones();
        Ok(())
    }

    /// Encode a complete progressive AC refinement scan (`ah > 0`) with register-local staging.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_prog_ac_refine_scan(
        &mut self,
        blocks: &[[i16; 64]],
        stride_bw: usize,
        active_bw: usize,
        active_bh: usize,
        ss: usize,
        se: usize,
        al: u8,
        restart_interval: u16,
        max_eob: usize,
        tbl: &HuffEncodeTable,
        cached_masks: Option<&[(u64, u64)]>,
    ) -> Result<()> {
        let total_mcus = active_bw * active_bh;
        if let Some(masks) = cached_masks.filter(|m| m.len() >= total_mcus) {
            self.write_prog_ac_refine_scan_impl::<true>(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                masks,
            )
        } else {
            self.write_prog_ac_refine_scan_impl::<false>(
                blocks,
                stride_bw,
                active_bw,
                active_bh,
                ss,
                se,
                al,
                restart_interval,
                max_eob,
                tbl,
                &[],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_prog_ac_refine_scan_impl<const CACHED: bool>(
        &mut self,
        blocks: &[[i16; 64]],
        stride_bw: usize,
        active_bw: usize,
        active_bh: usize,
        ss: usize,
        se: usize,
        al: u8,
        restart_interval: u16,
        max_eob: usize,
        tbl: &HuffEncodeTable,
        cached_masks: &[(u64, u64)],
    ) -> Result<()> {
        let total_mcus = active_bw * active_bh;
        let ri = usize::from(restart_interval);
        let hi_mask = if se == 63 {
            !0u64
        } else {
            (1u64 << (se + 1)) - 1
        };
        let band_mask = hi_mask ^ ((1u64 << ss) - 1);

        let mut buf = self.buf;
        let mut bits = self.bits;
        let mut pos = self.staged;
        let mut eobrun = 0usize;
        let mut eob_refine_bits: Vec<(u64, u8)> = Vec::with_capacity(256);
        let mut mcu_idx = 0usize;
        let mut rst_num = 0u8;

        macro_rules! flush_word {
            () => {
                if bits >= 32 {
                    if pos > 1900 {
                        self.staged = pos;
                        self.drain_stage();
                        pos = 0;
                    }
                    bits -= 32;
                    let word = (buf >> bits) as u32;
                    if (((!word).wrapping_sub(0x0101_0101)) & word & 0x8080_8080) == 0 {
                        self.stage[pos..pos + 4].copy_from_slice(&word.to_be_bytes());
                        pos += 4;
                    } else {
                        pos = Self::stage_u32_stuffed(&mut self.stage, pos, word);
                    }
                }
            };
        }

        macro_rules! emit_huff_extra {
            ($sym:expr, $extra:expr, $elen:expr) => {{
                let p = tbl.packed[usize::from($sym)];
                let hlen = p as u8;
                if hlen == 0 {
                    self.buf = buf;
                    self.bits = bits;
                    self.staged = pos;
                    return Err(err_invalid_huff());
                }
                let comb = (u64::from(p >> 8) << $elen) | u64::from($extra);
                let tot = hlen + $elen;
                buf = (buf << tot) | comb;
                bits += tot;
                flush_word!();
            }};
        }

        macro_rules! emit_u64_bits {
            ($val:expr, $len:expr) => {{
                let v = $val;
                let mut rem = $len;
                while rem > 16 {
                    rem -= 16;
                    let chunk = (v >> rem) & 0xFFFF;
                    buf = (buf << 16) | chunk;
                    bits += 16;
                    flush_word!();
                }
                if rem > 0 {
                    let mask = (1u64 << rem) - 1;
                    buf = (buf << rem) | (v & mask);
                    bits += rem;
                    flush_word!();
                }
            }};
        }

        macro_rules! flush_eob {
            () => {
                if eobrun > 0 {
                    let n_bits = (usize::BITS - eobrun.leading_zeros() - 1) as u8;
                    let extra = (eobrun - (1usize << n_bits)) as u16;
                    emit_huff_extra!(n_bits << 4, extra, n_bits);
                    for &(eb, el) in &eob_refine_bits {
                        emit_u64_bits!(eb, el);
                    }
                    eobrun = 0;
                    eob_refine_bits.clear();
                }
            };
        }

        for by in 0..active_bh {
            let blk_row = &blocks[by * stride_bw..by * stride_bw + active_bw];
            let mask_row = if CACHED {
                &cached_masks[by * active_bw..(by + 1) * active_bw]
            } else {
                &[]
            };
            for bx in 0..active_bw {
                let (new_m, ref_m) = if CACHED {
                    mask_row[bx]
                } else {
                    let (nm_all, rm_all) = refine_masks_64(&blk_row[bx], al);
                    (nm_all & band_mask, rm_all & band_mask)
                };

                if new_m == 0 {
                    if ref_m != 0 {
                        let block = &blk_row[bx];
                        let mut tr = ref_m;
                        let mut blk_bits = 0u64;
                        let mut blk_len = 0u8;
                        while tr != 0 {
                            let k = tr.trailing_zeros() as usize;
                            tr &= tr - 1;
                            let bit = u64::from(block[k].unsigned_abs() >> al) & 1;
                            blk_bits = (blk_bits << 1) | bit;
                            blk_len += 1;
                        }
                        eob_refine_bits.push((blk_bits, blk_len));
                    }
                    eobrun += 1;
                    if eobrun >= max_eob {
                        flush_eob!();
                    }
                } else {
                    let block = &blk_row[bx];
                    flush_eob!();
                    let eob_pos = new_m.ilog2() as usize;
                    let eob_mask_le = if eob_pos == 63 {
                        !0u64
                    } else {
                        (1u64 << (eob_pos + 1)) - 1
                    };
                    let zeros_before = !(new_m | ref_m) & band_mask & ((1u64 << eob_pos) - 1);

                    let mut blk_bits = 0u64;
                    let mut blk_len = 0u8;
                    if zeros_before.count_ones() < 16 {
                        let mut active = (new_m | ref_m) & eob_mask_le;
                        let mut rem_zeros = zeros_before;
                        while active != 0 {
                            let k = active.trailing_zeros() as usize;
                            let bit_k = 1u64 << k;
                            active &= active - 1;
                            if (ref_m & bit_k) != 0 {
                                let bit = u64::from(block[k].unsigned_abs() >> al) & 1;
                                blk_bits = (blk_bits << 1) | bit;
                                blk_len += 1;
                            } else {
                                let low_mask = bit_k - 1;
                                let r = (rem_zeros & low_mask).count_ones() as u8;
                                rem_zeros &= !low_mask;
                                let sym = (r << 4) | 1;
                                let sign_bit = u16::from(block[k] > 0);
                                emit_huff_extra!(sym, sign_bit, 1u8);
                                emit_u64_bits!(blk_bits, blk_len);
                                blk_bits = 0;
                                blk_len = 0;
                            }
                        }
                    } else {
                        let mut r = 0u8;
                        for (k, &coef) in block.iter().enumerate().take(eob_pos + 1).skip(ss) {
                            let abs_coef = i32::from(coef.abs()) >> al;
                            if abs_coef == 0 {
                                r += 1;
                                if r == 16 && k < eob_pos {
                                    emit_huff_extra!(0xF0u8, 0u16, 0u8);
                                    emit_u64_bits!(blk_bits, blk_len);
                                    blk_bits = 0;
                                    blk_len = 0;
                                    r = 0;
                                }
                            } else if abs_coef == 1 {
                                let sym = (r << 4) | 1;
                                let sign_bit = u16::from(coef > 0);
                                emit_huff_extra!(sym, sign_bit, 1u8);
                                emit_u64_bits!(blk_bits, blk_len);
                                blk_bits = 0;
                                blk_len = 0;
                                r = 0;
                            } else {
                                blk_bits = (blk_bits << 1) | ((abs_coef & 1) as u64);
                                blk_len += 1;
                            }
                        }
                    }

                    if eob_pos < se {
                        let mut tail_ref = ref_m & !eob_mask_le;
                        let mut t_bits = 0u64;
                        let mut t_len = 0u8;
                        while tail_ref != 0 {
                            let k = tail_ref.trailing_zeros() as usize;
                            tail_ref &= tail_ref - 1;
                            let bit = u64::from(block[k].unsigned_abs() >> al) & 1;
                            t_bits = (t_bits << 1) | bit;
                            t_len += 1;
                        }
                        eobrun += 1;
                        if t_len > 0 {
                            eob_refine_bits.push((t_bits, t_len));
                        }
                        if eobrun >= max_eob {
                            flush_eob!();
                        }
                    }
                }

                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                    flush_eob!();
                    self.buf = buf;
                    self.bits = bits;
                    self.staged = pos;
                    self.emit_restart(rst_num);
                    buf = self.buf;
                    bits = self.bits;
                    pos = self.staged;
                    rst_num = (rst_num + 1) & 7;
                }
            }
        }

        if eobrun > 0 {
            let n_bits = (usize::BITS - eobrun.leading_zeros() - 1) as u8;
            let extra = (eobrun - (1usize << n_bits)) as u16;
            emit_huff_extra!(n_bits << 4, extra, n_bits);
            for &(eb, el) in &eob_refine_bits {
                emit_u64_bits!(eb, el);
            }
        }
        self.buf = buf;
        self.bits = bits;
        self.staged = pos;
        self.flush_ones();
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn write_huff_and_bits_cached(
        &mut self,
        c: &mut BitWriteCache,
        tbl: &HuffEncodeTable,
        sym: u8,
        extra: u16,
        extra_len: u8,
    ) -> Result<()> {
        let p = tbl.packed[sym as usize];
        let huff_len = p as u8;
        if huff_len == 0 {
            self.commit_cache(*c);
            return Err(err_invalid_huff());
        }
        let combined = (u64::from(p >> 8) << extra_len) | u64::from(extra);
        let total_len = huff_len + extra_len;
        c.buf = (c.buf << total_len) | combined;
        c.bits += total_len;
        if c.bits >= 32 {
            self.flush_u32_regs(c.buf, &mut c.bits);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn cat_extra_dct_fast(val: i32) -> (u8, u16) {
        if ((val + 2047) as u32) <= 4094 {
            let entry = CAT_EXTRA_DCT_LUT[(val + 2047) as usize];
            return ((entry >> 12) as u8, entry & 0x0FFF);
        }
        Self::encode_category_bits_dct(val)
    }

    /// Checked version of Huffman symbol + extra bits write, returning `InvalidHuffmanCode` if absent.
    #[inline(always)]
    pub(crate) fn write_huff_and_bits(
        &mut self,
        tbl: &HuffEncodeTable,
        sym: u8,
        extra: u16,
        extra_len: u8,
    ) -> Result<()> {
        let p = tbl.packed[sym as usize];
        let huff_len = p as u8;
        if huff_len == 0 {
            return Err(err_invalid_huff());
        }
        let code = p >> 8;
        let combined = (u64::from(code) << extra_len) | u64::from(extra);
        let total_len = huff_len + extra_len;
        self.buf = (self.buf << total_len) | combined;
        self.bits += total_len;
        if self.bits >= 32 {
            self.flush_u32();
        }
        Ok(())
    }

    /// Branchless category + extra bits for DCT values (`|val| <= 65535`).
    #[inline(always)]
    pub(crate) fn encode_category_bits_dct(val: i32) -> (u8, u16) {
        let mask = val >> 31;
        let abs_val = ((val ^ mask) - mask) as u32;
        let cat = (32 - abs_val.leading_zeros()) as u8;
        let bit_mask = ((1u32 << (cat & 31)) - 1) as i32;
        let bits = ((val + mask) & bit_mask) as u16;
        (cat, bits)
    }

    /// Encode signed differential value returning `(category, extra_bits)` per T.81 Table F.2.
    #[inline(always)]
    pub(crate) fn encode_category_bits(val: i32) -> (u8, u16) {
        if val == 0 {
            return (0, 0);
        }
        let abs_val = val.unsigned_abs();
        let cat = (32 - abs_val.leading_zeros()) as u8;
        if cat >= 16 {
            // Lossless 16-bit SSSS=16 (-32768) has 0 extra bits.
            return (16, 0);
        }
        let mask = val >> 31;
        let bits = ((val + mask) & BIT_MASKS[cat as usize]) as u16;
        (cat, bits)
    }

    /// Pad any incomplete trailing byte with `1` bits per T.81 §F.1.2.3.
    pub(crate) fn flush_ones(&mut self) {
        if self.staged > 0 {
            self.drain_stage();
        }
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = (self.buf >> self.bits) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
        if self.bits > 0 {
            let pad = 8 - self.bits;
            let last = (((self.buf << pad) | ((1u64 << pad) - 1)) & 0xFF) as u8;
            self.out.push(last);
            if last == 0xFF {
                self.out.push(0x00);
            }
        }
        self.buf = 0;
        self.bits = 0;
    }

    /// Flush remaining bits with `1`s and emit restart marker `RST(rst_idx & 7)`.
    pub(crate) fn emit_restart(&mut self, rst_idx: u8) {
        self.flush_ones();
        self.out.push(0xFF);
        self.out.push(MARKER_RST0 + (rst_idx & 7));
    }
}

/// Generate a length-limited (<= 16 bits) canonical JPEG Huffman table using ITU-T T.81 Annex K.2.
///
/// `freqs` holds frequencies for symbols `0..=255`; index `256` is reserved internally as the
/// pseudo-symbol preventing any real symbol from receiving the all-1s codeword.
#[must_use]
pub fn optimize_huffman_table(freqs: &[u64; 257]) -> HuffTableSpec {
    let mut f = *freqs;
    f[256] = 1;

    let mut codesize = [0u16; 257];
    let mut others = [-1i16; 257];

    // ITU-T T.81 Figure K.1: repeated merging of two smallest non-zero frequency trees.
    loop {
        let mut v1: Option<usize> = None;
        let mut f1 = u64::MAX;
        let mut v2: Option<usize> = None;
        let mut f2 = u64::MAX;

        for (i, &freq) in f.iter().enumerate() {
            if freq == 0 {
                continue;
            }
            if freq <= f1 {
                f2 = f1;
                v2 = v1;
                f1 = freq;
                v1 = Some(i);
            } else if freq <= f2 {
                f2 = freq;
                v2 = Some(i);
            }
        }

        let (Some(i1), Some(i2)) = (v1, v2) else {
            break;
        };

        f[i1] = f[i1].saturating_add(f[i2]);
        f[i2] = 0;

        let mut cur = i1;
        loop {
            codesize[cur] += 1;
            if others[cur] < 0 {
                break;
            }
            cur = others[cur] as usize;
        }
        others[cur] = i2 as i16;

        let mut cur2 = i2;
        loop {
            codesize[cur2] += 1;
            if others[cur2] < 0 {
                break;
            }
            cur2 = others[cur2] as usize;
        }
    }

    // ITU-T T.81 Figure K.2: Count_BITS (preserving full unconstrained depths up to 256).
    let mut bits_long = [0u16; 258];
    for &cs in &codesize {
        if cs > 0 {
            bits_long[usize::from(cs)] += 1;
        }
    }

    // ITU-T T.81 Figure K.3: Adjust_BITS to limit maximum code length to 16.
    for i in (17..=256).rev() {
        while bits_long[i] > 0 {
            let mut j = i - 2;
            while j >= 1 && bits_long[j] == 0 {
                j -= 1;
            }
            if j == 0 {
                break;
            }
            bits_long[i] -= 2;
            bits_long[i - 1] += 1;
            bits_long[j + 1] += 2;
            bits_long[j] -= 1;
        }
    }

    // Remove the pseudo-symbol 256 from the longest non-empty code length.
    let mut longest = 16usize;
    while longest > 0 && bits_long[longest] == 0 {
        longest -= 1;
    }
    if longest > 0 {
        bits_long[longest] -= 1;
    }

    let mut bits = [0u8; 16];
    for i in 1..=16 {
        bits[i - 1] = bits_long[i] as u8;
    }

    // ITU-T T.81 Figure K.4: Sort_input by ascending code length, breaking ties by symbol value.
    let mut syms: Vec<(u16, u8)> = Vec::new();
    for (sym, &cs) in codesize[..256].iter().enumerate() {
        if cs > 0 {
            syms.push((cs, sym as u8));
        }
    }
    syms.sort_unstable();

    let values: Vec<u8> = syms.into_iter().map(|(_, s)| s).collect();
    HuffTableSpec { bits, values }
}
