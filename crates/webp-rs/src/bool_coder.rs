// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 6386 Section 7 boolean arithmetic entropy coder (`Vp8BitReader` and `Vp8BitWriter`).

use crate::error::{Result, WebpError};

/// Lookup table mapping `prob` (0..=255) to `floor(-256 * log2(prob / 256))` for `bit = 0`,
/// used for rate-distortion cost estimation in the VP8 encoder.
///
/// The cost of `bit = 1` with probability `prob` is `VP8_PROB_COST[256 - prob]` (clamped to `1..=255`).
pub(crate) const VP8_PROB_COST: [u16; 256] = [
    2048, 2048, 1792, 1642, 1536, 1453, 1386, 1329, 1280, 1236, 1197, 1162, 1130, 1100, 1073, 1047,
    1024, 1001, 980, 960, 941, 923, 906, 889, 874, 859, 844, 830, 817, 804, 791, 779, 768, 756,
    745, 734, 724, 714, 704, 694, 685, 676, 667, 658, 650, 642, 633, 626, 618, 610, 603, 595, 588,
    581, 574, 567, 561, 554, 548, 541, 535, 529, 523, 517, 512, 506, 500, 495, 489, 484, 479, 473,
    468, 463, 458, 453, 448, 444, 439, 434, 430, 425, 421, 416, 412, 407, 403, 399, 395, 390, 386,
    382, 378, 374, 370, 366, 362, 358, 355, 351, 347, 343, 340, 336, 332, 329, 325, 322, 318, 315,
    312, 308, 305, 302, 298, 295, 292, 289, 285, 282, 279, 276, 273, 270, 267, 264, 261, 258, 256,
    253, 250, 247, 244, 241, 239, 236, 233, 230, 228, 225, 222, 220, 217, 214, 212, 209, 207, 204,
    202, 199, 197, 194, 192, 189, 187, 184, 182, 180, 177, 175, 172, 170, 168, 165, 163, 161, 159,
    156, 154, 152, 150, 147, 145, 143, 141, 139, 137, 134, 132, 130, 128, 126, 124, 122, 120, 118,
    116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94, 92, 90, 88, 86, 84, 82, 81, 79, 77,
    75, 73, 71, 70, 68, 66, 64, 62, 61, 59, 57, 55, 54, 52, 50, 48, 47, 45, 43, 42, 40, 38, 37, 35,
    33, 32, 30, 28, 27, 25, 23, 22, 20, 19, 17, 15, 14, 12, 11, 9, 8, 6, 4, 3, 1, 0, 0, 0, 0,
];

/// Estimated bit cost in 1/256-bit units for encoding `bit` (`0` or `1`) with probability `prob`.
#[inline]
#[must_use]
pub(crate) fn bit_cost(bit: u8, prob: u8) -> u32 {
    if bit == 0 {
        u32::from(VP8_PROB_COST[usize::from(prob)])
    } else {
        u32::from(VP8_PROB_COST[255 - usize::from(prob)])
    }
}

/// Packed RFC 6386 normalization table: `(new_range_m1 << 8) | shift`, where `shift` is
/// `leading_zeros` on 8-bit `range` and `new_range_m1 = (range << shift) - 1`.
#[rustfmt::skip]
const VP8_NORM_LUT: [u16; 256] = {
    let mut lut = [0u16; 256];
    let mut r = 1usize;
    while r < 256 {
        let shift = (r as u8).leading_zeros();
        let new_r_m1 = (r << shift) - 1;
        lut[r] = ((new_r_m1 as u16) << 8) | (shift as u16);
        r += 1;
    }
    lut
};

/// Byte-backed VP8 boolean arithmetic decoder matching RFC 6386 / `libwebp` `VP8BitReader`.
#[derive(Debug, Clone, Copy)]
pub struct Vp8BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    value: u64,
    range_m1: u32,
    bits: i32,
    eof: bool,
}

impl<'a> Vp8BitReader<'a> {
    /// Construct a new boolean arithmetic decoder over `data`.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        if data.is_empty() {
            return Err(WebpError::InvalidBitstream("empty VP8 boolean partition"));
        }
        let mut reader = Self {
            buf: data,
            pos: 0,
            value: 0,
            range_m1: 254,
            bits: -8,
            eof: false,
        };
        if let Some(&b) = data.first_chunk::<8>() {
            reader.value = u64::from_be_bytes(b) >> 8;
            reader.pos = 7;
            reader.bits = 48;
        } else {
            reader.load_final_bytes();
        }
        Ok(reader)
    }

    #[cold]
    #[inline(never)]
    fn refill_cold(buf: &[u8], pos: usize, value: u64, bits: i32, eof: bool) -> (u64, u64) {
        let pack = |p: usize, b: i32, e: bool| -> u64 {
            (p as u64) | (u64::from((b as i8) as u8) << 48) | (u64::from(e) << 56)
        };
        if let Some(tail) = buf.get(pos..)
            && let Some(&b) = tail.first_chunk::<8>()
        {
            let new_bits = u64::from_be_bytes(b) >> 8;
            return (new_bits | (value << 56), pack(pos + 7, bits + 56, eof));
        }
        if pos < buf.len() {
            (
                u64::from(buf[pos]) | (value << 8),
                pack(pos + 1, bits + 8, eof),
            )
        } else if !eof {
            (value << 8, pack(pos, bits + 8, true))
        } else {
            (value, pack(pos, 0, true))
        }
    }

    #[cold]
    #[inline(never)]
    fn load_final_bytes(&mut self) {
        let (value, packed) =
            Self::refill_cold(self.buf, self.pos, self.value, self.bits, self.eof);
        self.value = value;
        self.pos = (packed & 0x0000_FFFF_FFFF_FFFF) as usize;
        self.bits = i32::from((packed >> 48) as u8 as i8);
        self.eof = (packed >> 56) != 0;
    }

    /// Decode a single boolean bit with `0`-probability `prob` (`0..=255`, representing `prob / 256`).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn read_bit(&mut self, prob: u8) -> u8 {
        if self.bits < 0 {
            let (value, packed) =
                Self::refill_cold(self.buf, self.pos, self.value, self.bits, self.eof);
            self.value = value;
            self.pos = (packed & 0x0000_FFFF_FFFF_FFFF) as usize;
            self.bits = i32::from((packed >> 48) as u8 as i8);
            self.eof = (packed >> 56) != 0;
        }
        let pos = self.bits as u32;
        let split_m1 = (self.range_m1 * u32::from(prob)) >> 8;
        let top = (self.value >> pos) as u32;
        let (bit, r) = if top > split_m1 {
            self.value = self.value.wrapping_sub(u64::from(split_m1 + 1) << pos);
            (1, self.range_m1 - split_m1)
        } else {
            (0, split_m1 + 1)
        };

        let entry = u32::from(VP8_NORM_LUT[usize::from(r as u8)]);
        self.range_m1 = entry >> 8;
        let shift = entry & 0xFF;
        self.bits -= shift as i32;
        bit
    }

    /// Decode an equiprobable boolean flag (`prob = 128`).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn read_flag(&mut self) -> bool {
        if self.bits < 0 {
            let (value, packed) =
                Self::refill_cold(self.buf, self.pos, self.value, self.bits, self.eof);
            self.value = value;
            self.pos = (packed & 0x0000_FFFF_FFFF_FFFF) as usize;
            self.bits = i32::from((packed >> 48) as u8 as i8);
            self.eof = (packed >> 56) != 0;
        }
        let pos = self.bits as u32;
        let split_m1 = self.range_m1 >> 1;
        let top = (self.value >> pos) as u32;
        let is_one = (split_m1.wrapping_sub(top) as i32) < 0;
        let mask = 0u64.wrapping_sub(u64::from(is_one));
        self.value = self
            .value
            .wrapping_sub((u64::from(split_m1 + 1) << pos) & mask);
        let mut r = if is_one {
            self.range_m1 - split_m1
        } else {
            split_m1 + 1
        };
        let norm = u32::from(r < 128);
        r <<= norm;
        self.bits -= norm as i32;
        self.range_m1 = r - 1;
        is_one
    }

    /// Decode an unsigned `bits`-bit MSB-first equiprobable integer (`0..=32`).
    #[inline]
    pub fn read_literal(&mut self, bits: u8) -> u32 {
        let bits = bits.min(32);
        let mut val = 0u32;
        for _ in 0..bits {
            val = (val << 1) | u32::from(self.read_flag());
        }
        val
    }

    /// Decode a `bits`-bit sign-magnitude signed integer (MSB-first magnitude, trailing sign bit).
    #[inline]
    pub fn read_signed(&mut self, bits: u8) -> i32 {
        let mag = self.read_literal(bits.min(31)) as i32;
        if self.read_flag() { -mag } else { mag }
    }

    /// Traverse an RFC 6386 binary probability tree encoded as pairs of signed indices.
    ///
    /// Non-negative entries represent child node indices (`i >> 1` gives the probability index);
    /// negative entries encode leaf symbol `(-entry) as u8`. Returns an error if the tree or
    /// probability table is malformed, out of bounds, overflows `i8::MIN`, or exceeds max depth 16.
    #[inline]
    pub fn read_tree(&mut self, tree: &[i8], probs: &[u8]) -> Result<u8> {
        let mut node: i8 = 0;
        for _ in 0..16 {
            let idx = node as usize;
            let Some(&prob) = probs.get(idx >> 1) else {
                return Err(WebpError::InvalidBitstream(
                    "VP8 tree probability out of bounds",
                ));
            };
            if idx + 1 >= tree.len() {
                return Err(WebpError::InvalidBitstream("VP8 tree node out of bounds"));
            }
            let bit = self.read_bit(prob) as usize;
            node = tree[idx + bit];
            if node == i8::MIN {
                return Err(WebpError::InvalidBitstream("VP8 tree leaf overflow"));
            }
            if node <= 0 {
                return Ok((-node) as u8);
            }
        }
        Err(WebpError::InvalidBitstream("VP8 tree depth exceeded"))
    }

    /// Return `true` if decoding exhausted all actual bytes in the partition slice.
    #[must_use]
    pub const fn is_eof(&self) -> bool {
        self.eof
    }

    /// Return `Err(InvalidBitstream)` if the decoder overran the end of the partition.
    pub const fn check_eof(&self) -> Result<()> {
        if self.is_eof() {
            Err(WebpError::InvalidBitstream("truncated VP8 boolean stream"))
        } else {
            Ok(())
        }
    }
}

/// RFC 6386 Section 7.2 boolean arithmetic encoder.
#[derive(Debug, Clone)]
pub struct Vp8BitWriter {
    output: Vec<u8>,
    lowvalue: u64,
    range: u32,
    count: i32,
}

impl Default for Vp8BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8BitWriter {
    /// Construct an empty boolean arithmetic encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            output: Vec::new(),
            lowvalue: 0,
            range: 255,
            count: -24,
        }
    }

    /// Construct a boolean arithmetic encoder with preallocated output capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            output: Vec::with_capacity(capacity),
            lowvalue: 0,
            range: 255,
            count: -24,
        }
    }

    /// Encode a single boolean `bit` (`0` or `1`) with `0`-probability `prob` (`0..=255`).
    #[inline]
    pub fn write_bit(&mut self, bit: u8, prob: u8) {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        if bit != 0 {
            self.lowvalue += u64::from(split);
            self.range -= split;
        } else {
            self.range = split;
        }

        while self.range < 128 {
            self.range <<= 1;
            self.lowvalue <<= 1;
            self.count += 1;
            if self.count == 0 {
                self.emit_byte_with_carry();
            }
        }
    }

    #[cold]
    fn emit_byte_with_carry(&mut self) {
        let carry = self.lowvalue >> 32;
        if carry != 0 {
            let mut idx = self.output.len();
            while idx > 0 {
                idx -= 1;
                if self.output[idx] == 0xFF {
                    self.output[idx] = 0;
                } else {
                    self.output[idx] += 1;
                    break;
                }
            }
        }
        let byte = ((self.lowvalue >> 24) & 0xFF) as u8;
        self.output.push(byte);
        self.lowvalue &= 0x00FF_FFFF;
        self.count = -8;
    }

    /// Encode an equiprobable boolean flag (`prob = 128`).
    #[inline]
    pub fn write_flag(&mut self, bit: bool) {
        self.write_bit(u8::from(bit), 128);
    }

    /// Encode an unsigned `bits`-bit MSB-first equiprobable integer (`0..=32`).
    #[inline]
    pub fn write_literal(&mut self, value: u32, bits: u8) {
        let bits = bits.min(32);
        for shift in (0..bits).rev() {
            self.write_bit(((value >> shift) & 1) as u8, 128);
        }
    }

    /// Encode a `bits`-bit sign-magnitude signed integer (MSB-first magnitude, trailing sign bit).
    #[inline]
    pub fn write_signed(&mut self, value: i32, bits: u8) {
        let bits = bits.min(31);
        let mag = value.unsigned_abs();
        self.write_literal(mag, bits);
        self.write_bit(u8::from(value < 0), 128);
    }

    /// Encode a symbol using an RFC 6386 binary probability tree.
    ///
    /// Returns an error if the tree or probability table is malformed, exceeds max depth 16,
    /// overflows `i8::MIN`, or does not contain `symbol`.
    #[inline]
    pub fn write_tree(&mut self, tree: &[i8], probs: &[u8], symbol: u8) -> Result<()> {
        let mut path_bits = 0u32;
        let mut path_probs = [0u8; 16];
        let mut depth = 0usize;
        if !find_tree_path(
            tree,
            probs,
            0,
            symbol,
            &mut path_bits,
            &mut path_probs,
            &mut depth,
        )? {
            return Err(WebpError::InvalidInput("symbol missing from VP8 tree"));
        }
        for (d, &prob) in path_probs.iter().enumerate().take(depth) {
            let bit = ((path_bits >> d) & 1) as u8;
            self.write_bit(bit, prob);
        }
        Ok(())
    }

    /// Finalize the arithmetic stream by flushing pending bits and return the encoded bytes.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.write_bit(0, 128);
        }
        // Flush a trailing zero byte so incremental VP8 readers (e.g. libwebp's WebPIAppend)
        // never trip eof_ while refilling final macroblock/header bits.
        self.output.push(0);
        self.output
    }
}

fn find_tree_path(
    tree: &[i8],
    probs: &[u8],
    node: usize,
    target: u8,
    path_bits: &mut u32,
    path_probs: &mut [u8; 16],
    depth: &mut usize,
) -> Result<bool> {
    let d = *depth;
    if d >= path_probs.len() {
        return Err(WebpError::InvalidInput("VP8 tree depth exceeded"));
    }
    if node + 1 >= tree.len() {
        return Err(WebpError::InvalidInput("VP8 tree node out of bounds"));
    }
    let Some(&prob) = probs.get(node >> 1) else {
        return Err(WebpError::InvalidInput(
            "VP8 tree probability out of bounds",
        ));
    };
    for branch in 0..2usize {
        let next = tree[node + branch];
        if next == i8::MIN {
            return Err(WebpError::InvalidInput("VP8 tree leaf overflow"));
        }
        if next <= 0 {
            if (-next) as u8 == target {
                path_probs[d] = prob;
                *path_bits = (*path_bits & !(1u32 << d)) | ((branch as u32) << d);
                *depth = d + 1;
                return Ok(true);
            }
        } else {
            *depth = d + 1;
            if find_tree_path(
                tree,
                probs,
                next as usize,
                target,
                path_bits,
                path_probs,
                depth,
            )? {
                path_probs[d] = prob;
                *path_bits = (*path_bits & !(1u32 << d)) | ((branch as u32) << d);
                return Ok(true);
            }
        }
    }
    *depth = d;
    Ok(false)
}
