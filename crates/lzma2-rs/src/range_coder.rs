// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LZMA1 binary range encoder, range decoder, and bit-price probability estimator.

use crate::error::{LzmaError, Result};

/// Total probability scale (`2048` = `1 << 11`).
pub const K_BIT_MODEL_TOTAL: u32 = 1 << 11;
/// Initial probability (`1024`, i.e., `50%`).
pub const PROB_INIT: u16 = (K_BIT_MODEL_TOTAL / 2) as u16;
/// Normalization threshold (`1 << 24`).
pub(crate) const K_TOP_VALUE: u32 = 1 << 24;
/// Number of probability adaptation shift bits.
pub(crate) const K_NUM_MOVE_BITS: u32 = 5;
/// Fractional bit price scaling (`64` units = `1.0` bit).
pub const K_NUM_BIT_PRICE_SHIFT_BITS: u32 = 6;
const K_NUM_MOVE_REDUCING_BITS: u32 = 2;

/// Number of entries in the quantized bit-price table.
const PROB_PRICES_LEN: usize = (K_BIT_MODEL_TOTAL >> K_NUM_MOVE_REDUCING_BITS) as usize;

/// Compile-time LZMA SDK bit-price table (`-log2(p / 2048) * 64`).
pub const PROB_PRICES: [u32; PROB_PRICES_LEN] = {
    let mut prices = [0u32; PROB_PRICES_LEN];
    // Replicate LZMA SDK ProbPrices[] initialization using exact integer binary log2.
    let k_num_bits: u32 = 9; // 11 - 2
    let mut i = (k_num_bits as isize) - 1;
    while i >= 0 {
        let shift = k_num_bits - (i as u32) - 1;
        let start = 1usize << shift;
        let end = 1usize << (shift + 1);
        let mut j = start;
        while j < end {
            let p = (j * 4 + 2) as u64;
            let mut val = (2048u64 << 24) / p;
            let mut int_part = 0u32;
            while val >= (2u64 << 24) {
                val >>= 1;
                int_part += 1;
            }
            let mut acc = int_part << K_NUM_BIT_PRICE_SHIFT_BITS;
            let mut b = 0u32;
            while b < K_NUM_BIT_PRICE_SHIFT_BITS {
                val = (val * val) >> 24;
                if val >= (2u64 << 24) {
                    val >>= 1;
                    acc |= 1 << (K_NUM_BIT_PRICE_SHIFT_BITS - 1 - b);
                }
                b += 1;
            }
            prices[j] = acc;
            j += 1;
        }
        i -= 1;
    }
    prices[0] = prices[1] + (1 << K_NUM_BIT_PRICE_SHIFT_BITS);
    prices
};

/// Estimate the bit cost (scaled by `64`) of encoding `bit` (`0` or `1`) at `prob`.
#[must_use]
#[inline]
pub fn bit_price(prob: u16, bit: u32) -> u32 {
    let p = u32::from(prob).min(K_BIT_MODEL_TOTAL);
    let idx = if bit == 0 {
        p >> K_NUM_MOVE_REDUCING_BITS
    } else {
        (K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_REDUCING_BITS
    };
    PROB_PRICES[(idx as usize).min(PROB_PRICES_LEN - 1)]
}

/// Estimate the bit cost (scaled by `64`) of encoding bit `0` at `prob`.
#[must_use]
#[inline]
pub fn bit_price0(prob: u16) -> u32 {
    PROB_PRICES[(usize::from(prob) >> K_NUM_MOVE_REDUCING_BITS).min(PROB_PRICES_LEN - 1)]
}

/// Estimate the bit cost (scaled by `64`) of encoding bit `1` at `prob`.
#[must_use]
#[inline]
pub fn bit_price1(prob: u16) -> u32 {
    let p = usize::from(prob).min(K_BIT_MODEL_TOTAL as usize);
    PROB_PRICES
        [((K_BIT_MODEL_TOTAL as usize - p) >> K_NUM_MOVE_REDUCING_BITS).min(PROB_PRICES_LEN - 1)]
}

#[inline]
pub(crate) fn bit_price_fast(prob: u16, bit: u32) -> u32 {
    let p = u32::from(prob) & 0x07FF;
    let mask = 0u32.wrapping_sub(bit & 1);
    PROB_PRICES[(((p ^ mask).wrapping_add(0x0801 & mask) >> K_NUM_MOVE_REDUCING_BITS) as usize)
        & (PROB_PRICES_LEN - 1)]
}

#[inline]
pub(crate) fn bit_price0_fast(prob: u16) -> u32 {
    PROB_PRICES[(usize::from(prob) >> K_NUM_MOVE_REDUCING_BITS) & (PROB_PRICES_LEN - 1)]
}

#[inline]
pub(crate) fn bit_price1_fast(prob: u16) -> u32 {
    PROB_PRICES[((0x0800usize.wrapping_sub(usize::from(prob))) >> K_NUM_MOVE_REDUCING_BITS)
        & (PROB_PRICES_LEN - 1)]
}

/// Estimate the bit cost of encoding `symbol` through a `num_bits`-deep MSB-first probability tree.
#[must_use]
pub fn bit_tree_price(probs: &[u16], num_bits: u32, symbol: u32) -> u32 {
    if num_bits >= 32 || probs.len() < (1usize << num_bits) {
        return 0;
    }
    let mut price = 0u32;
    let mut m = 1usize;
    let mut bit_idx = num_bits;
    while bit_idx > 0 {
        bit_idx -= 1;
        let bit = (symbol >> bit_idx) & 1;
        price += bit_price(probs[m], bit);
        m = (m << 1) | (bit as usize);
    }
    price
}

/// Estimate the bit cost of encoding `symbol` through a `num_bits`-deep LSB-first probability tree.
#[must_use]
pub fn bit_tree_reverse_price(probs: &[u16], num_bits: u32, mut symbol: u32) -> u32 {
    if num_bits >= 32 || probs.len() < (1usize << num_bits) {
        return 0;
    }
    let mut price = 0u32;
    let mut m = 1usize;
    for _ in 0..num_bits {
        let bit = symbol & 1;
        symbol >>= 1;
        price += bit_price(probs[m], bit);
        m = (m << 1) | (bit as usize);
    }
    price
}

/// Bit cost of `num_bits` equiprobable direct bits (scaled by `64`).
#[must_use]
#[inline]
pub const fn direct_bits_price(num_bits: u32) -> u32 {
    num_bits << K_NUM_BIT_PRICE_SHIFT_BITS
}

/// LZMA1 carry-propagating range encoder.
#[derive(Debug, Clone)]
pub struct RangeEncoder {
    buf: Vec<u8>,
    low: u64,
    range: u32,
    cache_size: u64,
    cache: u8,
}

impl Default for RangeEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RangeEncoder {
    /// Construct a fresh range encoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(65536),
            low: 0,
            range: u32::MAX,
            cache_size: 1,
            cache: 0,
        }
    }

    /// Reset encoder state and clear the output buffer while preserving allocated capacity.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.low = 0;
        self.range = u32::MAX;
        self.cache_size = 1;
        self.cache = 0;
    }

    /// Upper bound on encoded output size in bytes if flushed right now.
    #[must_use]
    #[inline]
    pub fn approx_out_size(&self) -> usize {
        self.buf.len() + (self.cache_size as usize) + 4
    }

    #[inline]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u32;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.buf.push(temp.wrapping_add((low_hi & 0xFF) as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = u64::from((self.low as u32) << 8);
    }

    /// Encode one adaptive binary symbol (`bit` in `{0, 1}`) and update `*prob`.
    #[inline]
    pub fn encode_bit(&mut self, prob: &mut u16, bit: u32) {
        let p = u32::from((*prob).min(K_BIT_MODEL_TOTAL as u16));
        let new_bound = (self.range >> 11) * p;
        if bit == 0 {
            self.range = new_bound;
            *prob = (p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS)) as u16;
        } else {
            self.low += u64::from(new_bound);
            self.range -= new_bound;
            *prob = (p - (p >> K_NUM_MOVE_BITS)) as u16;
        }
        if self.range < K_TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Encode `num_bits` equiprobable direct bits MSB-first.
    #[inline]
    pub fn encode_direct_bits(&mut self, value: u32, num_bits: u32) {
        if num_bits >= 32 {
            return;
        }
        let mut i = num_bits;
        while i > 0 {
            i -= 1;
            self.range >>= 1;
            if ((value >> i) & 1) != 0 {
                self.low += u64::from(self.range);
            }
            if self.range < K_TOP_VALUE {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    /// Encode `symbol` through a `num_bits`-deep MSB-first probability tree (`probs` length `1 << num_bits`).
    #[inline]
    pub fn encode_bit_tree(&mut self, probs: &mut [u16], num_bits: u32, symbol: u32) {
        if num_bits >= 32 || probs.len() < (1usize << num_bits) {
            return;
        }
        let mut m = 1usize;
        let mut bit_idx = num_bits;
        while bit_idx > 0 {
            bit_idx -= 1;
            let bit = (symbol >> bit_idx) & 1;
            self.encode_bit(&mut probs[m], bit);
            m = (m << 1) | (bit as usize);
        }
    }

    /// Encode `symbol` through a `num_bits`-deep LSB-first probability tree (`probs` length `1 << num_bits`).
    #[inline]
    pub fn encode_bit_tree_reverse(&mut self, probs: &mut [u16], num_bits: u32, mut symbol: u32) {
        if num_bits >= 32 || probs.len() < (1usize << num_bits) {
            return;
        }
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = symbol & 1;
            symbol >>= 1;
            self.encode_bit(&mut probs[m], bit);
            m = (m << 1) | (bit as usize);
        }
    }

    /// Flush the remaining 5 range coder bytes and return the encoded slice.
    pub fn finish(&mut self) -> &[u8] {
        for _ in 0..5 {
            self.shift_low();
        }
        &self.buf
    }
}

/// Signal indicating the range decoder exhausted the supplied input slice mid-operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeedMoreInput;

/// LZMA1 range decoder operating over caller-supplied byte slices.
#[derive(Debug, Clone)]
pub struct RangeDecoder {
    pub(crate) range: u32,
    pub(crate) code: u32,
}

impl Default for RangeDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RangeDecoder {
    /// Create an uninitialized range decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            range: u32::MAX,
            code: 0,
        }
    }

    /// Reset decoder state before a new chunk.
    pub const fn reset(&mut self) {
        self.range = u32::MAX;
        self.code = 0;
    }

    /// Initialize range and code from the 5-byte LZMA range coder prefix.
    pub fn init_from_bytes(&mut self, prefix: [u8; 5]) -> Result<()> {
        if prefix[0] != 0 {
            return Err(LzmaError::CorruptData(
                "LZMA range coder stream must start with 0x00 byte",
            ));
        }
        self.range = u32::MAX;
        self.code = u32::from_be_bytes([prefix[1], prefix[2], prefix[3], prefix[4]]);
        Ok(())
    }

    /// Return `true` when the range coder finished cleanly (`code == 0`).
    #[must_use]
    #[inline]
    pub const fn is_finished(&self) -> bool {
        self.code == 0
    }

    #[inline]
    fn normalize(
        &mut self,
        src: &[u8],
        pos: &mut usize,
    ) -> core::result::Result<(), NeedMoreInput> {
        if self.range < K_TOP_VALUE {
            let b = *src.get(*pos).ok_or(NeedMoreInput)?;
            *pos += 1;
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(b);
        }
        Ok(())
    }

    #[inline]
    fn decode_bit_raw(&mut self, p: u32) -> (u32, u32) {
        let p = p.min(K_BIT_MODEL_TOTAL);
        let bound = (self.range >> 11) * p;
        if self.code < bound {
            self.range = bound;
            (0, p + ((K_BIT_MODEL_TOTAL - p) >> K_NUM_MOVE_BITS))
        } else {
            self.range -= bound;
            self.code -= bound;
            (1, p - (p >> K_NUM_MOVE_BITS))
        }
    }

    /// Decode one adaptive binary symbol and update `*prob`.
    #[inline]
    pub fn decode_bit(
        &mut self,
        prob: &mut u16,
        src: &[u8],
        pos: &mut usize,
    ) -> core::result::Result<u32, NeedMoreInput> {
        let clamped = (*prob).min(K_BIT_MODEL_TOTAL as u16);
        let (bit, next_p) = self.decode_bit_raw(u32::from(clamped));
        *prob = next_p as u16;
        self.normalize(src, pos)?;
        Ok(bit)
    }

    /// Decode `num_bits` equiprobable direct bits MSB-first.
    #[inline]
    pub fn decode_direct_bits(
        &mut self,
        num_bits: u32,
        src: &[u8],
        pos: &mut usize,
    ) -> core::result::Result<u32, NeedMoreInput> {
        if num_bits >= 32 {
            return Err(NeedMoreInput);
        }
        let mut res = 0u32;
        for _ in 0..num_bits {
            self.range >>= 1;
            let bit = if self.code >= self.range {
                self.code -= self.range;
                1
            } else {
                0
            };
            res = (res << 1) | bit;
            self.normalize(src, pos)?;
        }
        Ok(res)
    }

    /// Decode a `num_bits`-deep MSB-first probability tree (`probs` length `1 << num_bits`).
    #[inline]
    pub fn decode_bit_tree(
        &mut self,
        probs: &mut [u16],
        num_bits: u32,
        src: &[u8],
        pos: &mut usize,
    ) -> core::result::Result<u32, NeedMoreInput> {
        if num_bits >= 32 || probs.len() < (1usize << num_bits) {
            return Err(NeedMoreInput);
        }
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m], src, pos)?;
            m = (m << 1) | (bit as usize);
        }
        Ok((m as u32) - (1u32 << num_bits))
    }

    /// Decode a `num_bits`-deep LSB-first probability tree (`probs` length `1 << num_bits`).
    #[inline]
    pub fn decode_bit_tree_reverse(
        &mut self,
        probs: &mut [u16],
        num_bits: u32,
        src: &[u8],
        pos: &mut usize,
    ) -> core::result::Result<u32, NeedMoreInput> {
        if num_bits >= 32 || probs.len() < (1usize << num_bits) {
            return Err(NeedMoreInput);
        }
        let mut m = 1usize;
        let mut symbol = 0u32;
        for bit_idx in 0..num_bits {
            let bit = self.decode_bit(&mut probs[m], src, pos)?;
            m = (m << 1) | (bit as usize);
            symbol |= bit << bit_idx;
        }
        Ok(symbol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_s1t03_r2_005_prob_clamp_and_bounds() {
        let mut enc = RangeEncoder::new();
        let mut p_over_0 = u16::MAX;
        let mut p_norm = PROB_INIT;
        enc.encode_bit(&mut p_over_0, 0);
        enc.encode_bit(&mut p_norm, 1);
        assert!(p_over_0 <= K_BIT_MODEL_TOTAL as u16);

        let mut enc1 = RangeEncoder::new();
        let mut p_over_1 = (K_BIT_MODEL_TOTAL as u16) + 500;
        enc1.encode_bit(&mut p_over_1, 1);
        assert_eq!(
            p_over_1,
            (K_BIT_MODEL_TOTAL - (K_BIT_MODEL_TOTAL >> K_NUM_MOVE_BITS)) as u16
        );
        let _ = enc1.finish();

        let mut tree = [PROB_INIT; 8];
        enc.encode_bit_tree(&mut tree, 32, 0);
        enc.encode_bit_tree(&mut tree[..4], 3, 0);
        enc.encode_bit_tree_reverse(&mut tree, 32, 0);
        enc.encode_bit_tree_reverse(&mut tree[..4], 3, 0);
        enc.encode_direct_bits(0, 32);

        let bytes = enc.finish();
        let mut dec = RangeDecoder::new();
        let prefix: [u8; 5] = bytes[..5].try_into().unwrap();
        dec.init_from_bytes(prefix).unwrap();
        let mut pos = 5usize;

        let mut dp0 = u16::MAX;
        let mut dp_norm = PROB_INIT;
        assert_eq!(dec.decode_bit(&mut dp0, bytes, &mut pos).unwrap(), 0);
        assert_eq!(dec.decode_bit(&mut dp_norm, bytes, &mut pos).unwrap(), 1);
        assert_eq!(dp0, p_over_0);
        assert_eq!(dp_norm, p_norm);

        let mut dp1_dec = RangeDecoder::new();
        dp1_dec
            .init_from_bytes([0x00, 0xFF, 0xFF, 0xFF, 0xFF])
            .unwrap();
        let mut p1_pos = 5usize;
        let mut dp1 = (K_BIT_MODEL_TOTAL as u16) + 500;
        assert_eq!(
            dp1_dec
                .decode_bit(&mut dp1, &[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], &mut p1_pos)
                .unwrap(),
            1
        );
        assert_eq!(dp1, p_over_1);

        assert!(dec.decode_direct_bits(32, bytes, &mut pos).is_err());
        assert!(dec.decode_bit_tree(&mut tree, 32, bytes, &mut pos).is_err());
        assert!(
            dec.decode_bit_tree(&mut tree[..4], 3, bytes, &mut pos)
                .is_err()
        );
        assert!(
            dec.decode_bit_tree_reverse(&mut tree, 32, bytes, &mut pos)
                .is_err()
        );
        assert!(
            dec.decode_bit_tree_reverse(&mut tree[..4], 3, bytes, &mut pos)
                .is_err()
        );
    }
}
