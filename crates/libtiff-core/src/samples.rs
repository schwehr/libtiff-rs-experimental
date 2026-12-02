// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Sample bit-depth packing/unpacking (`1..=64` bits), `FillOrder` bit reversal,
//! endian byte swapping (`swab`), and `SampleFormat` conversions (including IEEE `f16`
//! and Adobe Tech Note 3 `fp24`).

use crate::common::{ByteOrder, FillOrder, Result, SampleFormat, TiffError};
use tiff_simd::SimdLevel;

const STACK_CHUNK_SAMPLES: usize = 512;
const STACK_REVERSAL_BYTES: usize = 4096;

/// Returns a bitmask with the lowest `bits` set (`1..=64`).
#[inline]
const fn bit_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Validates that `bits_per_sample` is within `1..=max_bits`.
#[inline]
fn validate_bps_range(bits_per_sample: u16, max_bits: u16, ctx: &str) -> Result<()> {
    if bits_per_sample == 0 || bits_per_sample > max_bits {
        return Err(TiffError::InvalidParameter(format!(
            "{ctx}: BitsPerSample {bits_per_sample} out of range 1..={max_bits}"
        )));
    }
    Ok(())
}

/// Computes the byte length of a single packed row containing `samples_per_row` samples
/// at `bits_per_sample` (`1..=64`), rounding up to a byte boundary.
pub fn row_byte_len(samples_per_row: usize, bits_per_sample: u16) -> Result<usize> {
    validate_bps_range(bits_per_sample, 64, "row_byte_len")?;
    let total_bits = samples_per_row
        .checked_mul(usize::from(bits_per_sample))
        .ok_or(TiffError::Overflow("row_byte_len"))?;
    Ok(total_bits.div_ceil(8))
}

/// Validates `(bits_per_sample, sample_format)` and computes the byte length of one packed row.
pub fn row_byte_len_for_format(
    samples_per_row: usize,
    bits_per_sample: u16,
    sample_format: SampleFormat,
) -> Result<usize> {
    match sample_format {
        SampleFormat::Uint | SampleFormat::Int | SampleFormat::Void => {
            validate_bps_range(bits_per_sample, 64, "integer/void sample")?;
        }
        SampleFormat::IeeeFp => {
            if !matches!(bits_per_sample, 16 | 24 | 32 | 64) {
                return Err(TiffError::InvalidParameter(format!(
                    "IeeeFp requires BitsPerSample in {{16, 24, 32, 64}}, got {bits_per_sample}"
                )));
            }
        }
        SampleFormat::ComplexInt => {
            if !(2..=128).contains(&bits_per_sample) || !bits_per_sample.is_multiple_of(2) {
                return Err(TiffError::InvalidParameter(format!(
                    "ComplexInt requires even BitsPerSample in 2..=128, got {bits_per_sample}"
                )));
            }
        }
        SampleFormat::ComplexIeeeFp => {
            if !matches!(bits_per_sample, 32 | 48 | 64 | 128) {
                return Err(TiffError::InvalidParameter(format!(
                    "ComplexIeeeFp requires BitsPerSample in {{32, 48, 64, 128}}, got {bits_per_sample}"
                )));
            }
        }
    }
    let bytes = if bits_per_sample.is_multiple_of(8) {
        samples_per_row.checked_mul(usize::from(bits_per_sample / 8))
    } else {
        samples_per_row
            .checked_mul(usize::from(bits_per_sample))
            .map(|b| b.div_ceil(8))
    }
    .ok_or(TiffError::Overflow("row_byte_len_for_format"))?;
    Ok(bytes)
}

/// Returns the 256-byte bit-reversal lookup table matching `TIFFGetBitRevTable(reversed)`.
#[must_use]
pub const fn bit_rev_table(reversed: bool) -> &'static [u8; 256] {
    tiff_simd::swab::bit_rev_table(reversed)
}

/// Reverses bit order within each byte of `data` in place (`TIFFReverseBits`).
#[inline]
pub fn reverse_bits(data: &mut [u8]) {
    tiff_simd::swab::reverse_bits(data);
}

/// Reverses bit order within each byte of `data` using an explicit [`SimdLevel`].
#[inline]
pub fn reverse_bits_with_level(data: &mut [u8], level: SimdLevel) {
    tiff_simd::swab::reverse_bits_with_level(data, level);
}

/// Applies `fill_order` in place to raw byte data (`Msb2Lsb` is a no-op; `Lsb2Msb` reverses bits).
#[inline]
pub fn apply_fill_order(data: &mut [u8], fill_order: FillOrder) {
    apply_fill_order_with_level(data, fill_order, SimdLevel::detect());
}

/// Applies `fill_order` in place to raw byte data using an explicit [`SimdLevel`].
#[inline]
pub fn apply_fill_order_with_level(data: &mut [u8], fill_order: FillOrder, level: SimdLevel) {
    if fill_order == FillOrder::Lsb2Msb {
        reverse_bits_with_level(data, level);
    }
}

/// Swaps byte order of 16-bit elements in place (`TIFFSwabArrayOfShort`).
#[inline]
pub fn swab_u16(data: &mut [u16]) {
    tiff_simd::swab::swab_u16(data);
}

/// Swaps byte order of 16-bit elements in place using an explicit [`SimdLevel`].
#[inline]
pub fn swab_u16_with_level(data: &mut [u16], level: SimdLevel) {
    tiff_simd::swab::swab_u16_with_level(data, level);
}

/// Swaps byte order of 32-bit elements in place (`TIFFSwabArrayOfLong` / `Float`).
#[inline]
pub fn swab_u32(data: &mut [u32]) {
    tiff_simd::swab::swab_u32(data);
}

/// Swaps byte order of 32-bit elements in place using an explicit [`SimdLevel`].
#[inline]
pub fn swab_u32_with_level(data: &mut [u32], level: SimdLevel) {
    tiff_simd::swab::swab_u32_with_level(data, level);
}

/// Swaps byte order of 64-bit elements in place (`TIFFSwabArrayOfLong8` / `Double`).
#[inline]
pub fn swab_u64(data: &mut [u64]) {
    tiff_simd::swab::swab_u64(data);
}

/// Swaps byte order of 64-bit elements in place using an explicit [`SimdLevel`].
#[inline]
pub fn swab_u64_with_level(data: &mut [u64], level: SimdLevel) {
    tiff_simd::swab::swab_u64_with_level(data, level);
}

/// Swaps byte order of 24-bit triples in place (`TIFFSwabArrayOfTriples`).
#[inline]
pub fn swab_triples(data: &mut [u8]) {
    tiff_simd::swab::swab_triples(data);
}

/// Returns the post-decode endianness swab element width in bytes matching C
/// `TIFFReadEncodedStrip`/`TIFFReadEncodedTile` (`0` means no swap; `2`/`3`/`4`/`8` swaps elements).
#[must_use]
pub const fn c_post_decode_swab_elem_bytes(bps: u16, sample_format: SampleFormat) -> usize {
    match bps {
        16 => 2,
        24 => 3,
        32 => match sample_format {
            SampleFormat::ComplexInt => 2,
            _ => 4,
        },
        64 => match sample_format {
            SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => 4,
            _ => 8,
        },
        128 => 8,
        _ => 0,
    }
}

/// Byte-swaps a tightly packed raw byte buffer in place according to `(bits_per_sample, sample_format)`.
///
/// For `ComplexInt` and `ComplexIeeeFp`, each complex sample consists of two components of
/// `bits_per_sample / 2` bits, so each component is byte-swapped independently.
pub fn swab_sample_bytes(
    data: &mut [u8],
    bits_per_sample: u16,
    sample_format: SampleFormat,
    level: SimdLevel,
) -> Result<()> {
    let comp_bits = match sample_format {
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => {
            if !bits_per_sample.is_multiple_of(2) {
                return Err(TiffError::InvalidParameter(format!(
                    "complex format requires even BitsPerSample, got {bits_per_sample}"
                )));
            }
            bits_per_sample / 2
        }
        SampleFormat::Uint | SampleFormat::Int | SampleFormat::IeeeFp | SampleFormat::Void => {
            bits_per_sample
        }
    };
    if comp_bits == 0 || !comp_bits.is_multiple_of(8) || comp_bits > 64 {
        return Err(TiffError::InvalidParameter(format!(
            "swab_sample_bytes requires byte-aligned component width in {{8..=64}}, got {comp_bits} bits"
        )));
    }
    let elem_bytes = usize::from(comp_bits / 8);
    if !data.len().is_multiple_of(elem_bytes) {
        return Err(TiffError::InvalidParameter(format!(
            "buffer length {} is not a multiple of component width {elem_bytes}",
            data.len()
        )));
    }
    swab_elem_bytes_with_level(data, elem_bytes, level);
    Ok(())
}

pub(crate) fn swab_elem_bytes_with_level(data: &mut [u8], elem_bytes: usize, level: SimdLevel) {
    match elem_bytes {
        0 | 1 => {}
        2 => tiff_simd::swab::swab_u16_bytes_with_level(data, level),
        3 => swab_triples(data),
        4 => tiff_simd::swab::swab_u32_bytes_with_level(data, level),
        8 => tiff_simd::swab::swab_u64_bytes_with_level(data, level),
        _ => {
            for elem in data.chunks_exact_mut(elem_bytes) {
                elem.reverse();
            }
        }
    }
}

pub(crate) fn swab_elem_bytes_unchecked(data: &mut [u8], elem_bytes: usize) {
    swab_elem_bytes_with_level(data, elem_bytes, SimdLevel::detect());
}

/// Reads `k` (`5 | 6 | 7`) bytes into a `u64` according to `byte_order`.
#[inline]
fn read_k_bytes_u64(bytes: &[u8], byte_order: ByteOrder) -> u64 {
    let mut raw = [0u8; 8];
    match byte_order {
        ByteOrder::Little => {
            raw[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(raw)
        }
        ByteOrder::Big => {
            raw[8 - bytes.len()..].copy_from_slice(bytes);
            u64::from_be_bytes(raw)
        }
    }
}

/// Writes `k` (`5 | 6 | 7`) low bytes of `val` into `out` according to `byte_order`.
#[inline]
fn write_k_bytes_u64(val: u64, out: &mut [u8], byte_order: ByteOrder) {
    match byte_order {
        ByteOrder::Little => {
            let le = val.to_le_bytes();
            out.copy_from_slice(&le[..out.len()]);
        }
        ByteOrder::Big => {
            let be = val.to_be_bytes();
            out.copy_from_slice(&be[8 - out.len()..]);
        }
    }
}

/// Unpacks `dst.len()` samples of `bits_per_sample` (`1..=64`) assuming `Msb2Lsb` byte bit order.
#[allow(clippy::cast_possible_truncation)]
fn unpack_msb_core(src: &[u8], dst: &mut [u64], bps: u16, byte_order: ByteOrder) {
    let count = dst.len();
    if count == 0 {
        return;
    }
    match bps {
        1 => {
            let full = count / 8;
            for (byte, out) in src[..full].iter().zip(dst.chunks_exact_mut(8)) {
                let b = *byte;
                out[0] = u64::from((b >> 7) & 1);
                out[1] = u64::from((b >> 6) & 1);
                out[2] = u64::from((b >> 5) & 1);
                out[3] = u64::from((b >> 4) & 1);
                out[4] = u64::from((b >> 3) & 1);
                out[5] = u64::from((b >> 2) & 1);
                out[6] = u64::from((b >> 1) & 1);
                out[7] = u64::from(b & 1);
            }
            let rem = count % 8;
            if rem > 0 {
                let b = src[full];
                for (bit, slot) in dst[full * 8..].iter_mut().enumerate() {
                    *slot = u64::from((b >> (7 - bit)) & 1);
                }
            }
        }
        2 => {
            let full = count / 4;
            for (byte, out) in src[..full].iter().zip(dst.chunks_exact_mut(4)) {
                let b = *byte;
                out[0] = u64::from((b >> 6) & 0x3);
                out[1] = u64::from((b >> 4) & 0x3);
                out[2] = u64::from((b >> 2) & 0x3);
                out[3] = u64::from(b & 0x3);
            }
            let rem = count % 4;
            if rem > 0 {
                let b = src[full];
                for (idx, slot) in dst[full * 4..].iter_mut().enumerate() {
                    *slot = u64::from((b >> (6 - idx * 2)) & 0x3);
                }
            }
        }
        4 => {
            let full = count / 2;
            for (byte, out) in src[..full].iter().zip(dst.chunks_exact_mut(2)) {
                let b = *byte;
                out[0] = u64::from(b >> 4);
                out[1] = u64::from(b & 0x0F);
            }
            if !count.is_multiple_of(2) {
                dst[count - 1] = u64::from(src[full] >> 4);
            }
        }
        8 => {
            for (slot, &b) in dst.iter_mut().zip(src) {
                *slot = u64::from(b);
            }
        }
        12 => {
            let pairs = count / 2;
            for (chunk, out) in src[..pairs * 3]
                .chunks_exact(3)
                .zip(dst.chunks_exact_mut(2))
            {
                out[0] = (u64::from(chunk[0]) << 4) | u64::from(chunk[1] >> 4);
                out[1] = (u64::from(chunk[1] & 0x0F) << 8) | u64::from(chunk[2]);
            }
            if !count.is_multiple_of(2) {
                let tail = &src[pairs * 3..];
                dst[count - 1] = (u64::from(tail[0]) << 4) | u64::from(tail[1] >> 4);
            }
        }
        16 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *slot = u64::from(byte_order.read_u16([c[0], c[1]]));
            }
        }
        24 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(3)) {
                *slot = match byte_order {
                    ByteOrder::Little => u64::from(u32::from_le_bytes([c[0], c[1], c[2], 0])),
                    ByteOrder::Big => u64::from(u32::from_be_bytes([0, c[0], c[1], c[2]])),
                };
            }
        }
        32 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *slot = u64::from(byte_order.read_u32([c[0], c[1], c[2], c[3]]));
            }
        }
        40 | 48 | 56 => {
            let k = usize::from(bps / 8);
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(k)) {
                *slot = read_k_bytes_u64(c, byte_order);
            }
        }
        64 => {
            for (slot, c) in dst.iter_mut().zip(src.chunks_exact(8)) {
                *slot = byte_order.read_u64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            }
        }
        7 => {
            let groups = count / 8;
            for (out, b) in dst[..groups * 8]
                .chunks_exact_mut(8)
                .zip(src[..groups * 7].chunks_exact(7))
            {
                let w = (u64::from(b[0]) << 48)
                    | (u64::from(b[1]) << 40)
                    | (u64::from(b[2]) << 32)
                    | (u64::from(b[3]) << 24)
                    | (u64::from(b[4]) << 16)
                    | (u64::from(b[5]) << 8)
                    | u64::from(b[6]);
                out[0] = (w >> 49) & 0x7F;
                out[1] = (w >> 42) & 0x7F;
                out[2] = (w >> 35) & 0x7F;
                out[3] = (w >> 28) & 0x7F;
                out[4] = (w >> 21) & 0x7F;
                out[5] = (w >> 14) & 0x7F;
                out[6] = (w >> 7) & 0x7F;
                out[7] = w & 0x7F;
            }
            let tail = &mut dst[groups * 8..];
            if !tail.is_empty() {
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut idx = groups * 7;
                for slot in tail {
                    while bits < 7 {
                        acc = (acc << 8) | u64::from(src[idx]);
                        idx += 1;
                        bits += 8;
                    }
                    bits -= 7;
                    *slot = (acc >> bits) & 0x7F;
                }
            }
        }
        10 => {
            let groups = count / 4;
            for (out, b) in dst[..groups * 4]
                .chunks_exact_mut(4)
                .zip(src[..groups * 5].chunks_exact(5))
            {
                let w = (u64::from(b[0]) << 32)
                    | (u64::from(b[1]) << 24)
                    | (u64::from(b[2]) << 16)
                    | (u64::from(b[3]) << 8)
                    | u64::from(b[4]);
                out[0] = (w >> 30) & 0x3FF;
                out[1] = (w >> 20) & 0x3FF;
                out[2] = (w >> 10) & 0x3FF;
                out[3] = w & 0x3FF;
            }
            let tail = &mut dst[groups * 4..];
            if !tail.is_empty() {
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut idx = groups * 5;
                for slot in tail {
                    while bits < 10 {
                        acc = (acc << 8) | u64::from(src[idx]);
                        idx += 1;
                        bits += 8;
                    }
                    bits -= 10;
                    *slot = (acc >> bits) & 0x3FF;
                }
            }
        }
        _ if bps <= 57 => {
            let mask = bit_mask(bps);
            let bps_u32 = u32::from(bps);
            let mut acc: u64 = 0;
            let mut bits: u32 = 0;
            let mut idx = 0usize;
            for slot in dst.iter_mut() {
                while bits < bps_u32 {
                    acc = (acc << 8) | u64::from(src[idx]);
                    idx += 1;
                    bits += 8;
                }
                bits -= bps_u32;
                *slot = (acc >> bits) & mask;
            }
        }
        _ => {
            let mask = bit_mask(bps);
            let bps_u32 = u32::from(bps);
            let mut acc: u128 = 0;
            let mut bits: u32 = 0;
            let mut idx = 0usize;
            for slot in dst.iter_mut() {
                while bits < bps_u32 {
                    acc = (acc << 8) | u128::from(src[idx]);
                    idx += 1;
                    bits += 8;
                }
                bits -= bps_u32;
                *slot = ((acc >> bits) as u64) & mask;
            }
        }
    }
}

/// Packs `src.len()` samples of `bits_per_sample` (`1..=64`) into `dst` in `Msb2Lsb` order.
#[allow(clippy::cast_possible_truncation)]
fn pack_msb_core(src: &[u64], dst: &mut [u8], bps: u16, byte_order: ByteOrder) {
    let count = src.len();
    if count == 0 {
        return;
    }
    match bps {
        1 => {
            let full = count / 8;
            for (out, chunk) in dst[..full].iter_mut().zip(src.chunks_exact(8)) {
                *out = (((chunk[0] & 1) as u8) << 7)
                    | (((chunk[1] & 1) as u8) << 6)
                    | (((chunk[2] & 1) as u8) << 5)
                    | (((chunk[3] & 1) as u8) << 4)
                    | (((chunk[4] & 1) as u8) << 3)
                    | (((chunk[5] & 1) as u8) << 2)
                    | (((chunk[6] & 1) as u8) << 1)
                    | ((chunk[7] & 1) as u8);
            }
            let rem = count % 8;
            if rem > 0 {
                let mut b = 0u8;
                for (bit, &v) in src[full * 8..].iter().enumerate() {
                    b |= ((v & 1) as u8) << (7 - bit);
                }
                dst[full] = b;
            }
        }
        2 => {
            let full = count / 4;
            for (out, chunk) in dst[..full].iter_mut().zip(src.chunks_exact(4)) {
                *out = (((chunk[0] & 0x3) as u8) << 6)
                    | (((chunk[1] & 0x3) as u8) << 4)
                    | (((chunk[2] & 0x3) as u8) << 2)
                    | ((chunk[3] & 0x3) as u8);
            }
            let rem = count % 4;
            if rem > 0 {
                let mut b = 0u8;
                for (idx, &v) in src[full * 4..].iter().enumerate() {
                    b |= ((v & 0x3) as u8) << (6 - idx * 2);
                }
                dst[full] = b;
            }
        }
        4 => {
            let full = count / 2;
            for (out, chunk) in dst[..full].iter_mut().zip(src.chunks_exact(2)) {
                *out = (((chunk[0] & 0x0F) as u8) << 4) | ((chunk[1] & 0x0F) as u8);
            }
            if !count.is_multiple_of(2) {
                dst[full] = ((src[count - 1] & 0x0F) as u8) << 4;
            }
        }
        7 => {
            let groups = count / 8;
            for (out, c) in dst[..groups * 7]
                .chunks_exact_mut(7)
                .zip(src[..groups * 8].chunks_exact(8))
            {
                let w = ((c[0] & 0x7F) << 49)
                    | ((c[1] & 0x7F) << 42)
                    | ((c[2] & 0x7F) << 35)
                    | ((c[3] & 0x7F) << 28)
                    | ((c[4] & 0x7F) << 21)
                    | ((c[5] & 0x7F) << 14)
                    | ((c[6] & 0x7F) << 7)
                    | (c[7] & 0x7F);
                out[0] = (w >> 48) as u8;
                out[1] = (w >> 40) as u8;
                out[2] = (w >> 32) as u8;
                out[3] = (w >> 24) as u8;
                out[4] = (w >> 16) as u8;
                out[5] = (w >> 8) as u8;
                out[6] = w as u8;
            }
            let tail = &src[groups * 8..];
            if !tail.is_empty() {
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut out_idx = groups * 7;
                for &sample in tail {
                    acc = (acc << 7) | (sample & 0x7F);
                    bits += 7;
                    while bits >= 8 {
                        bits -= 8;
                        dst[out_idx] = ((acc >> bits) & 0xFF) as u8;
                        out_idx += 1;
                    }
                }
                if bits > 0 {
                    dst[out_idx] = ((acc << (8 - bits)) & 0xFF) as u8;
                }
            }
        }
        8 => {
            for (out, &v) in dst.iter_mut().zip(src) {
                *out = (v & 0xFF) as u8;
            }
        }
        10 => {
            let groups = count / 4;
            for (out, c) in dst[..groups * 5]
                .chunks_exact_mut(5)
                .zip(src[..groups * 4].chunks_exact(4))
            {
                let w = ((c[0] & 0x3FF) << 30)
                    | ((c[1] & 0x3FF) << 20)
                    | ((c[2] & 0x3FF) << 10)
                    | (c[3] & 0x3FF);
                out[0] = (w >> 32) as u8;
                out[1] = (w >> 24) as u8;
                out[2] = (w >> 16) as u8;
                out[3] = (w >> 8) as u8;
                out[4] = w as u8;
            }
            let tail = &src[groups * 4..];
            if !tail.is_empty() {
                let mut acc = 0u64;
                let mut bits = 0u32;
                let mut out_idx = groups * 5;
                for &sample in tail {
                    acc = (acc << 10) | (sample & 0x3FF);
                    bits += 10;
                    while bits >= 8 {
                        bits -= 8;
                        dst[out_idx] = ((acc >> bits) & 0xFF) as u8;
                        out_idx += 1;
                    }
                }
                if bits > 0 {
                    dst[out_idx] = ((acc << (8 - bits)) & 0xFF) as u8;
                }
            }
        }
        12 => {
            let pairs = count / 2;
            for (out, chunk) in dst[..pairs * 3]
                .chunks_exact_mut(3)
                .zip(src.chunks_exact(2))
            {
                let s0 = chunk[0] & 0x0FFF;
                let s1 = chunk[1] & 0x0FFF;
                out[0] = (s0 >> 4) as u8;
                out[1] = (((s0 & 0x0F) << 4) | (s1 >> 8)) as u8;
                out[2] = (s1 & 0xFF) as u8;
            }
            if !count.is_multiple_of(2) {
                let s = src[count - 1] & 0x0FFF;
                let tail = &mut dst[pairs * 3..];
                tail[0] = (s >> 4) as u8;
                tail[1] = ((s & 0x0F) << 4) as u8;
            }
        }
        16 => {
            for (out, &v) in dst.chunks_exact_mut(2).zip(src) {
                out.copy_from_slice(&byte_order.write_u16((v & 0xFFFF) as u16));
            }
        }
        24 => {
            for (out, &v) in dst.chunks_exact_mut(3).zip(src) {
                let v24 = (v & 0x00FF_FFFF) as u32;
                let bytes = match byte_order {
                    ByteOrder::Little => {
                        let le = v24.to_le_bytes();
                        [le[0], le[1], le[2]]
                    }
                    ByteOrder::Big => {
                        let be = v24.to_be_bytes();
                        [be[1], be[2], be[3]]
                    }
                };
                out.copy_from_slice(&bytes);
            }
        }
        32 => {
            for (out, &v) in dst.chunks_exact_mut(4).zip(src) {
                out.copy_from_slice(&byte_order.write_u32((v & 0xFFFF_FFFF) as u32));
            }
        }
        40 | 48 | 56 => {
            let k = usize::from(bps / 8);
            let masked = bit_mask(bps);
            for (out, &v) in dst.chunks_exact_mut(k).zip(src) {
                write_k_bytes_u64(v & masked, out, byte_order);
            }
        }
        64 => {
            for (out, &v) in dst.chunks_exact_mut(8).zip(src) {
                out.copy_from_slice(&byte_order.write_u64(v));
            }
        }
        _ if bps <= 57 => {
            let mask = bit_mask(bps);
            let bps_u32 = u32::from(bps);
            let mut acc: u64 = 0;
            let mut bits: u32 = 0;
            let mut out_idx = 0usize;
            for &sample in src {
                acc = (acc << bps_u32) | (sample & mask);
                bits += bps_u32;
                while bits >= 8 {
                    bits -= 8;
                    dst[out_idx] = ((acc >> bits) & 0xFF) as u8;
                    out_idx += 1;
                }
            }
            if bits > 0 {
                dst[out_idx] = ((acc << (8 - bits)) & 0xFF) as u8;
            }
        }
        _ => {
            let mask = bit_mask(bps);
            let bps_u32 = u32::from(bps);
            let mut acc: u128 = 0;
            let mut bits: u32 = 0;
            let mut out_idx = 0usize;
            for &sample in src {
                acc = (acc << bps_u32) | u128::from(sample & mask);
                bits += bps_u32;
                while bits >= 8 {
                    bits -= 8;
                    dst[out_idx] = ((acc >> bits) & 0xFF) as u8;
                    out_idx += 1;
                }
            }
            if bits > 0 {
                dst[out_idx] = ((acc << (8 - bits)) & 0xFF) as u8;
            }
        }
    }
}

fn unpack_row_u64_inner(
    src: &[u8],
    dst: &mut [u64],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) {
    if fill_order == FillOrder::Msb2Lsb {
        unpack_msb_core(src, dst, bits_per_sample, byte_order);
        return;
    }
    let mut stack = [0u8; STACK_REVERSAL_BYTES];
    let full_chunk_bytes = (STACK_CHUNK_SAMPLES / 8) * usize::from(bits_per_sample);
    let mut s_off = 0usize;
    for d_chunk in dst.chunks_mut(STACK_CHUNK_SAMPLES) {
        let in_bytes = if d_chunk.len() == STACK_CHUNK_SAMPLES {
            full_chunk_bytes
        } else {
            src.len() - s_off
        };
        let tmp = &mut stack[..in_bytes];
        tmp.copy_from_slice(&src[s_off..s_off + in_bytes]);
        reverse_bits_with_level(tmp, level);
        unpack_msb_core(tmp, d_chunk, bits_per_sample, byte_order);
        s_off += in_bytes;
    }
}

/// Unpacks one byte-aligned row of `dst.len()` samples at `bits_per_sample` (`1..=64`) into `dst`,
/// returning the number of packed input bytes consumed.
pub fn unpack_row_u64(
    src: &[u8],
    dst: &mut [u64],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    let needed = row_byte_len(dst.len(), bits_per_sample)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "unpack_row_u64: need {needed} bytes, got {}",
            src.len()
        )));
    }
    unpack_row_u64_inner(
        &src[..needed],
        dst,
        bits_per_sample,
        byte_order,
        fill_order,
        level,
    );
    Ok(needed)
}

fn pack_row_u64_unchecked(
    src: &[u64],
    dst: &mut [u8],
    needed: usize,
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> usize {
    let out = &mut dst[..needed];
    pack_msb_core(src, out, bits_per_sample, byte_order);
    apply_fill_order_with_level(out, fill_order, level);
    needed
}

/// Packs one row of `src.len()` samples at `bits_per_sample` (`1..=64`) into `dst`,
/// returning the number of packed output bytes written.
pub fn pack_row_u64(
    src: &[u64],
    dst: &mut [u8],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    let needed = row_byte_len(src.len(), bits_per_sample)?;
    if dst.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "pack_row_u64: need {needed} bytes, got {}",
            dst.len()
        )));
    }
    Ok(pack_row_u64_unchecked(
        src,
        dst,
        needed,
        bits_per_sample,
        byte_order,
        fill_order,
        level,
    ))
}

/// Unpacks `rows` consecutive byte-aligned rows (each `samples_per_row` samples), returning
/// total input bytes consumed.
#[allow(clippy::too_many_arguments)]
pub fn unpack_rows_u64(
    src: &[u8],
    dst: &mut [u64],
    samples_per_row: usize,
    rows: usize,
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    let row_bytes = row_byte_len(samples_per_row, bits_per_sample)?;
    let total_samples = samples_per_row
        .checked_mul(rows)
        .ok_or(TiffError::Overflow("unpack_rows_u64 total_samples"))?;
    let total_bytes = row_bytes
        .checked_mul(rows)
        .ok_or(TiffError::Overflow("unpack_rows_u64 total_bytes"))?;
    if src.len() < total_bytes || dst.len() < total_samples {
        return Err(TiffError::OutOfBounds(format!(
            "unpack_rows_u64: need {total_bytes} bytes and {total_samples} samples, got {} bytes and {} samples",
            src.len(),
            dst.len()
        )));
    }
    if samples_per_row == 0 || rows == 0 {
        return Ok(0);
    }
    for (s_row, d_row) in src[..total_bytes]
        .chunks_exact(row_bytes)
        .zip(dst[..total_samples].chunks_exact_mut(samples_per_row))
    {
        unpack_row_u64_inner(s_row, d_row, bits_per_sample, byte_order, fill_order, level);
    }
    Ok(total_bytes)
}

/// Packs `rows` consecutive rows (each `samples_per_row` samples) with per-row byte padding,
/// returning total output bytes written.
#[allow(clippy::too_many_arguments)]
pub fn pack_rows_u64(
    src: &[u64],
    dst: &mut [u8],
    samples_per_row: usize,
    rows: usize,
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    let row_bytes = row_byte_len(samples_per_row, bits_per_sample)?;
    let total_samples = samples_per_row
        .checked_mul(rows)
        .ok_or(TiffError::Overflow("pack_rows_u64 total_samples"))?;
    let total_bytes = row_bytes
        .checked_mul(rows)
        .ok_or(TiffError::Overflow("pack_rows_u64 total_bytes"))?;
    if src.len() < total_samples || dst.len() < total_bytes {
        return Err(TiffError::OutOfBounds(format!(
            "pack_rows_u64: need {total_samples} samples and {total_bytes} bytes, got {} samples and {} bytes",
            src.len(),
            dst.len()
        )));
    }
    if samples_per_row == 0 || rows == 0 {
        return Ok(0);
    }
    let out = &mut dst[..total_bytes];
    for (s_row, d_row) in src[..total_samples]
        .chunks_exact(samples_per_row)
        .zip(out.chunks_exact_mut(row_bytes))
    {
        pack_msb_core(s_row, d_row, bits_per_sample, byte_order);
    }
    apply_fill_order_with_level(out, fill_order, level);
    Ok(total_bytes)
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn unpack_row_u8_unchecked(
    src: &[u8],
    dst: &mut [u8],
    needed: usize,
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> usize {
    if bits_per_sample == 8 {
        dst.copy_from_slice(&src[..needed]);
        if fill_order == FillOrder::Lsb2Msb {
            reverse_bits_with_level(dst, level);
        }
        return needed;
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in dst.chunks_mut(STACK_CHUNK_SAMPLES) {
        let len = chunk.len();
        let consumed = (len * usize::from(bits_per_sample)).div_ceil(8);
        unpack_row_u64_inner(
            &src[byte_off..byte_off + consumed],
            &mut tmp[..len],
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        for (d, &s) in chunk.iter_mut().zip(&tmp[..len]) {
            *d = s as u8;
        }
        byte_off += consumed;
    }
    needed
}

/// Unpacks one row of `1..=8`-bit samples into `dst`, returning input bytes consumed.
pub fn unpack_row_u8(
    src: &[u8],
    dst: &mut [u8],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 8, "unpack_row_u8")?;
    let needed = row_byte_len(dst.len(), bits_per_sample)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "unpack_row_u8: need {needed} bytes, got {}",
            src.len()
        )));
    }
    Ok(unpack_row_u8_unchecked(
        src,
        dst,
        needed,
        bits_per_sample,
        byte_order,
        fill_order,
        level,
    ))
}

pub(crate) fn pack_row_u8_unchecked(
    src: &[u8],
    dst: &mut [u8],
    needed: usize,
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> usize {
    if bits_per_sample == 8 {
        let out = &mut dst[..needed];
        out.copy_from_slice(src);
        if fill_order == FillOrder::Lsb2Msb {
            reverse_bits_with_level(out, level);
        }
        return needed;
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in src.chunks(STACK_CHUNK_SAMPLES) {
        for (d, &s) in tmp[..chunk.len()].iter_mut().zip(chunk) {
            *d = u64::from(s);
        }
        let chunk_bytes = (chunk.len() * usize::from(bits_per_sample)).div_ceil(8);
        let written = pack_row_u64_unchecked(
            &tmp[..chunk.len()],
            &mut dst[byte_off..],
            chunk_bytes,
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        byte_off += written;
    }
    needed
}

/// Packs one row of `1..=8`-bit samples from `src` into `dst`, returning output bytes written.
pub fn pack_row_u8(
    src: &[u8],
    dst: &mut [u8],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 8, "pack_row_u8")?;
    let needed = row_byte_len(src.len(), bits_per_sample)?;
    if dst.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "pack_row_u8: need {needed} bytes, got {}",
            dst.len()
        )));
    }
    Ok(pack_row_u8_unchecked(
        src,
        dst,
        needed,
        bits_per_sample,
        byte_order,
        fill_order,
        level,
    ))
}

/// Unpacks one row of `1..=16`-bit samples into `dst`, returning input bytes consumed.
#[allow(clippy::cast_possible_truncation)]
pub fn unpack_row_u16(
    src: &[u8],
    dst: &mut [u16],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 16, "unpack_row_u16")?;
    let needed = row_byte_len(dst.len(), bits_per_sample)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "unpack_row_u16: need {needed} bytes, got {}",
            src.len()
        )));
    }
    if bits_per_sample == 16 && fill_order == FillOrder::Msb2Lsb {
        for (d, c) in dst.iter_mut().zip(src[..needed].chunks_exact(2)) {
            *d = byte_order.read_u16([c[0], c[1]]);
        }
        return Ok(needed);
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in dst.chunks_mut(STACK_CHUNK_SAMPLES) {
        let len = chunk.len();
        let consumed = (len * usize::from(bits_per_sample)).div_ceil(8);
        unpack_row_u64_inner(
            &src[byte_off..byte_off + consumed],
            &mut tmp[..len],
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        for (d, &s) in chunk.iter_mut().zip(&tmp[..len]) {
            *d = s as u16;
        }
        byte_off += consumed;
    }
    Ok(needed)
}

/// Packs one row of `1..=16`-bit samples from `src` into `dst`, returning output bytes written.
pub fn pack_row_u16(
    src: &[u16],
    dst: &mut [u8],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 16, "pack_row_u16")?;
    let needed = row_byte_len(src.len(), bits_per_sample)?;
    if dst.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "pack_row_u16: need {needed} bytes, got {}",
            dst.len()
        )));
    }
    if bits_per_sample == 16 && fill_order == FillOrder::Msb2Lsb {
        for (out, &v) in dst[..needed].chunks_exact_mut(2).zip(src) {
            out.copy_from_slice(&byte_order.write_u16(v));
        }
        return Ok(needed);
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in src.chunks(STACK_CHUNK_SAMPLES) {
        for (d, &s) in tmp[..chunk.len()].iter_mut().zip(chunk) {
            *d = u64::from(s);
        }
        let chunk_bytes = (chunk.len() * usize::from(bits_per_sample)).div_ceil(8);
        let written = pack_row_u64_unchecked(
            &tmp[..chunk.len()],
            &mut dst[byte_off..],
            chunk_bytes,
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        byte_off += written;
    }
    Ok(needed)
}

/// Unpacks one row of `1..=32`-bit samples into `dst`, returning input bytes consumed.
#[allow(clippy::cast_possible_truncation)]
pub fn unpack_row_u32(
    src: &[u8],
    dst: &mut [u32],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 32, "unpack_row_u32")?;
    let needed = row_byte_len(dst.len(), bits_per_sample)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "unpack_row_u32: need {needed} bytes, got {}",
            src.len()
        )));
    }
    if bits_per_sample == 32 && fill_order == FillOrder::Msb2Lsb {
        for (d, c) in dst.iter_mut().zip(src[..needed].chunks_exact(4)) {
            *d = byte_order.read_u32([c[0], c[1], c[2], c[3]]);
        }
        return Ok(needed);
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in dst.chunks_mut(STACK_CHUNK_SAMPLES) {
        let len = chunk.len();
        let consumed = (len * usize::from(bits_per_sample)).div_ceil(8);
        unpack_row_u64_inner(
            &src[byte_off..byte_off + consumed],
            &mut tmp[..len],
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        for (d, &s) in chunk.iter_mut().zip(&tmp[..len]) {
            *d = s as u32;
        }
        byte_off += consumed;
    }
    Ok(needed)
}

/// Packs one row of `1..=32`-bit samples from `src` into `dst`, returning output bytes written.
pub fn pack_row_u32(
    src: &[u32],
    dst: &mut [u8],
    bits_per_sample: u16,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<usize> {
    validate_bps_range(bits_per_sample, 32, "pack_row_u32")?;
    let needed = row_byte_len(src.len(), bits_per_sample)?;
    if dst.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "pack_row_u32: need {needed} bytes, got {}",
            dst.len()
        )));
    }
    if bits_per_sample == 32 && fill_order == FillOrder::Msb2Lsb {
        for (out, &v) in dst[..needed].chunks_exact_mut(4).zip(src) {
            out.copy_from_slice(&byte_order.write_u32(v));
        }
        return Ok(needed);
    }
    let mut tmp = [0u64; STACK_CHUNK_SAMPLES];
    let mut byte_off = 0usize;
    for chunk in src.chunks(STACK_CHUNK_SAMPLES) {
        for (d, &s) in tmp[..chunk.len()].iter_mut().zip(chunk) {
            *d = u64::from(s);
        }
        let chunk_bytes = (chunk.len() * usize::from(bits_per_sample)).div_ceil(8);
        let written = pack_row_u64_unchecked(
            &tmp[..chunk.len()],
            &mut dst[byte_off..],
            chunk_bytes,
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        byte_off += written;
    }
    Ok(needed)
}

/// Converts an IEEE 754 `binary16` (`[1-5-10]`, bias `15`) bit pattern to `f32`.
#[must_use]
#[inline]
pub const fn f16_to_f32(bits: u16) -> f32 {
    let exp = (bits >> 10) & 0x1F;
    if exp == 0 || exp == 0x1F {
        return f16_to_f32_special(bits, exp);
    }
    let sign = ((bits as u32) & 0x8000) << 16;
    let mant = (bits as u32) & 0x03FF;
    f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13))
}

#[must_use]
#[inline]
const fn f16_to_f32_special(bits: u16, exp: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let mant = bits & 0x03FF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = (mant as u32).leading_zeros() - 21;
            let norm_mant = (((mant as u32) << shift) & 0x03FF) << 13;
            sign | ((113 - shift) << 23) | norm_mant
        }
    } else if mant == 0 {
        sign | 0x7F80_0000
    } else {
        sign | 0x7FC0_0000 | ((mant as u32) << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts an IEEE 754 `binary16` (`[1-5-10]`, bias `15`) bit pattern to `f64`.
#[must_use]
pub const fn f16_to_f64(bits: u16) -> f64 {
    f16_to_f32(bits) as f64
}

/// Converts an `f32` to IEEE 754 `binary16` (`[1-5-10]`, bias `15`) using round-to-nearest-even.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn f32_to_f16(val: f32) -> u16 {
    let x = val.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let abs = x & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00 | (((x >> 13) & 0x03FF) as u16);
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3880_0000 {
        if abs <= 0x3300_0000 {
            return sign;
        }
        let shift = 126 - (abs >> 23);
        let mant32 = (abs & 0x007F_FFFF) | 0x0080_0000;
        let quot = mant32 >> shift;
        let half = 1u32 << (shift - 1);
        let rem = mant32 & ((1u32 << shift) - 1);
        let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
            1u16
        } else {
            0u16
        };
        return sign | ((quot as u16) + round_up);
    }
    let exp16 = ((abs >> 23) - 112) as u16;
    let mant32 = abs & 0x007F_FFFF;
    let quot = mant32 >> 13;
    let rem = mant32 & 0x1FFF;
    let round_up = if rem > 0x1000 || (rem == 0x1000 && (quot & 1) != 0) {
        1u16
    } else {
        0u16
    };
    (sign | (exp16 << 10) | (quot as u16)) + round_up
}

/// Converts an `f64` directly to IEEE 754 `binary16` (`[1-5-10]`, bias `15`) using
/// single-step round-to-nearest-even without double-rounding.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn f64_to_f16(val: f64) -> u16 {
    let x = val.to_bits();
    let sign = ((x >> 48) & 0x8000) as u16;
    let abs = x & 0x7FFF_FFFF_FFFF_FFFF;
    if abs > 0x7FF0_0000_0000_0000 {
        return sign | 0x7E00 | (((x >> 42) & 0x03FF) as u16);
    }
    if abs >= 0x40EF_FE00_0000_0000 {
        return sign | 0x7C00;
    }
    if abs < 0x3F10_0000_0000_0000 {
        if abs <= 0x3E60_0000_0000_0000 {
            return sign;
        }
        let shift = 1051 - (abs >> 52);
        let mant64 = (abs & 0x000F_FFFF_FFFF_FFFF) | 0x0010_0000_0000_0000;
        let quot = mant64 >> shift;
        let half = 1u64 << (shift - 1);
        let rem = mant64 & ((1u64 << shift) - 1);
        let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
            1u16
        } else {
            0u16
        };
        return sign | ((quot as u16) + round_up);
    }
    let exp16 = ((abs >> 52) - 1008) as u16;
    let mant64 = abs & 0x000F_FFFF_FFFF_FFFF;
    let quot = mant64 >> 42;
    let half = 1u64 << 41;
    let rem = mant64 & ((1u64 << 42) - 1);
    let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
        1u16
    } else {
        0u16
    };
    (sign | (exp16 << 10) | (quot as u16)) + round_up
}

/// Converts an Adobe TIFF Tech Note 3 24-bit floating-point value (`[1-7-16]`, bias `63`)
/// stored in the lower 24 bits of `bits` to `f32`.
#[must_use]
pub const fn fp24_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x0080_0000) << 8;
    let exp = (bits >> 16) & 0x7F;
    let mant = bits & 0xFFFF;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 15;
            let norm_mant = ((mant << shift) & 0xFFFF) << 7;
            sign | ((65 - shift) << 23) | norm_mant
        }
    } else if exp == 0x7F {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 7)
        }
    } else {
        sign | ((exp + 64) << 23) | (mant << 7)
    };
    f32::from_bits(f32_bits)
}

/// Converts an Adobe TIFF Tech Note 3 24-bit floating-point value (`[1-7-16]`, bias `63`) to `f64`.
#[must_use]
pub const fn fp24_to_f64(bits: u32) -> f64 {
    fp24_to_f32(bits) as f64
}

/// Converts an `f32` to Adobe TIFF Tech Note 3 24-bit float (`[1-7-16]`, bias `63`)
/// using round-to-nearest-even, returned in the lower 24 bits of a `u32`.
#[must_use]
pub const fn f32_to_fp24(val: f32) -> u32 {
    let x = val.to_bits();
    let sign = (x >> 8) & 0x0080_0000;
    let abs = x & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x007F_8000 | ((x >> 7) & 0xFFFF);
    }
    if abs >= 0x5F7F_FFC0 {
        return sign | 0x007F_0000;
    }
    if abs < 0x2080_0000 {
        if abs <= 0x1800_0000 {
            return sign;
        }
        let shift = 72 - (abs >> 23);
        let mant32 = (abs & 0x007F_FFFF) | 0x0080_0000;
        let quot = mant32 >> shift;
        let half = 1u32 << (shift - 1);
        let rem = mant32 & ((1u32 << shift) - 1);
        let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
            1u32
        } else {
            0u32
        };
        return sign | (quot + round_up);
    }
    let exp24 = (abs >> 23) - 64;
    let mant32 = abs & 0x007F_FFFF;
    let quot = mant32 >> 7;
    let rem = mant32 & 0x7F;
    let round_up = if rem > 0x40 || (rem == 0x40 && (quot & 1) != 0) {
        1u32
    } else {
        0u32
    };
    (sign | (exp24 << 16) | quot) + round_up
}

/// Converts an `f64` directly to Adobe TIFF Tech Note 3 24-bit float (`[1-7-16]`, bias `63`)
/// using single-step round-to-nearest-even without double-rounding.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn f64_to_fp24(val: f64) -> u32 {
    let x = val.to_bits();
    let sign = ((x >> 40) & 0x0080_0000) as u32;
    let abs = x & 0x7FFF_FFFF_FFFF_FFFF;
    if abs > 0x7FF0_0000_0000_0000 {
        return sign | 0x007F_8000 | (((x >> 36) & 0xFFFF) as u32);
    }
    if abs >= 0x43EF_FFF8_0000_0000 {
        return sign | 0x007F_0000;
    }
    if abs < 0x3C10_0000_0000_0000 {
        if abs <= 0x3B00_0000_0000_0000 {
            return sign;
        }
        let shift = 997 - (abs >> 52);
        let mant64 = (abs & 0x000F_FFFF_FFFF_FFFF) | 0x0010_0000_0000_0000;
        let quot = (mant64 >> shift) as u32;
        let half = 1u64 << (shift - 1);
        let rem = mant64 & ((1u64 << shift) - 1);
        let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
            1u32
        } else {
            0u32
        };
        return sign | (quot + round_up);
    }
    let exp24 = ((abs >> 52) - 960) as u32;
    let mant64 = abs & 0x000F_FFFF_FFFF_FFFF;
    let quot = (mant64 >> 36) as u32;
    let half = 1u64 << 35;
    let rem = mant64 & ((1u64 << 36) - 1);
    let round_up = if rem > half || (rem == half && (quot & 1) != 0) {
        1u32
    } else {
        0u32
    };
    (sign | (exp24 << 16) | quot) + round_up
}

#[inline]
const fn sign_extend_unchecked(raw: u64, bits_per_sample: u16) -> i64 {
    if bits_per_sample == 64 {
        return raw.cast_signed();
    }
    let shift = 64 - bits_per_sample;
    (raw << shift).cast_signed() >> shift
}

#[inline]
const fn mask_i64_unchecked(val: i64, bits_per_sample: u16) -> u64 {
    val.cast_unsigned() & bit_mask(bits_per_sample)
}

/// Sign-extends an unsigned `bits_per_sample`-wide (`1..=64`) raw value into an `i64`.
pub fn sign_extend_u64(raw: u64, bits_per_sample: u16) -> Result<i64> {
    if bits_per_sample == 0 || bits_per_sample > 64 {
        return Err(TiffError::InvalidParameter(
            "BitsPerSample must be in 1..=64".to_owned(),
        ));
    }
    Ok(sign_extend_unchecked(raw, bits_per_sample))
}

/// Truncates/masks a signed `i64` to the low `bits_per_sample` (`1..=64`) two's-complement bits.
pub fn mask_i64_to_u64(val: i64, bits_per_sample: u16) -> Result<u64> {
    if bits_per_sample == 0 || bits_per_sample > 64 {
        return Err(TiffError::InvalidParameter(
            "BitsPerSample must be in 1..=64".to_owned(),
        ));
    }
    Ok(mask_i64_unchecked(val, bits_per_sample))
}

/// Decoded typed TIFF sample value matching `SampleFormat` (`339`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleValue {
    /// Unsigned integer (`SampleFormat = 1`).
    Uint(u64),
    /// Signed two's-complement integer (`SampleFormat = 2`).
    Int(i64),
    /// IEEE floating-point (`SampleFormat = 3`: `f16`, `fp24`, `f32`, or `f64`).
    Float(f64),
    /// Untyped raw bit pattern (`SampleFormat = 4`).
    Void(u64),
    /// Complex signed integer pair `(re, im)` (`SampleFormat = 5`).
    ComplexInt {
        /// Real component.
        re: i64,
        /// Imaginary component.
        im: i64,
    },
    /// Complex IEEE floating-point pair `(re, im)` (`SampleFormat = 6`).
    ComplexFloat {
        /// Real component.
        re: f64,
        /// Imaginary component.
        im: f64,
    },
}

/// Decodes a validated floating-point bit pattern of width `16 | 24 | 32 | 64` into `f64`.
#[allow(clippy::cast_possible_truncation)]
#[inline]
fn decode_ieee_fp_bits(bits: u64, bps: u16) -> f64 {
    match bps {
        16 => f16_to_f64((bits & 0xFFFF) as u16),
        24 => fp24_to_f64((bits & 0x00FF_FFFF) as u32),
        32 => f64::from(f32::from_bits((bits & 0xFFFF_FFFF) as u32)),
        _ => f64::from_bits(bits),
    }
}

/// Encodes an `f64` into validated IEEE floating-point bit representation of width `16 | 24 | 32 | 64`.
#[allow(clippy::cast_possible_truncation)]
#[inline]
fn encode_ieee_fp_bits(val: f64, bps: u16) -> u64 {
    match bps {
        16 => u64::from(f64_to_f16(val)),
        24 => u64::from(f64_to_fp24(val)),
        32 => u64::from((val as f32).to_bits()),
        _ => val.to_bits(),
    }
}

/// Decodes `count` packed samples from one byte-aligned row into typed [`SampleValue`]s.
pub fn decode_row_to_values(
    src: &[u8],
    bits_per_sample: u16,
    sample_format: SampleFormat,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    count: usize,
    level: SimdLevel,
) -> Result<Vec<SampleValue>> {
    let needed = row_byte_len_for_format(count, bits_per_sample, sample_format)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "decode_row_to_values: need {needed} bytes, got {}",
            src.len()
        )));
    }
    let slice = &src[..needed];
    match sample_format {
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => {
            let comp_bits = bits_per_sample / 2;
            let mut out = Vec::with_capacity(count);
            let mut raw = [0u64; STACK_CHUNK_SAMPLES];
            let chunk_samples = STACK_CHUNK_SAMPLES / 2;
            let mut done_samples = 0usize;
            while done_samples < count {
                let n_samples = (count - done_samples).min(chunk_samples);
                let n_comps = n_samples * 2;
                let byte_off = (done_samples * 2 * usize::from(comp_bits)) / 8;
                let byte_end =
                    ((done_samples + n_samples) * 2 * usize::from(comp_bits)).div_ceil(8);
                unpack_row_u64_inner(
                    &slice[byte_off..byte_end],
                    &mut raw[..n_comps],
                    comp_bits,
                    byte_order,
                    fill_order,
                    level,
                );
                if sample_format == SampleFormat::ComplexInt {
                    for pair in raw[..n_comps].chunks_exact(2) {
                        out.push(SampleValue::ComplexInt {
                            re: sign_extend_unchecked(pair[0], comp_bits),
                            im: sign_extend_unchecked(pair[1], comp_bits),
                        });
                    }
                } else {
                    for pair in raw[..n_comps].chunks_exact(2) {
                        out.push(SampleValue::ComplexFloat {
                            re: decode_ieee_fp_bits(pair[0], comp_bits),
                            im: decode_ieee_fp_bits(pair[1], comp_bits),
                        });
                    }
                }
                done_samples += n_samples;
            }
            Ok(out)
        }
        SampleFormat::Uint | SampleFormat::Int | SampleFormat::IeeeFp | SampleFormat::Void => {
            let mut out = Vec::with_capacity(count);
            let mut raw = [0u64; STACK_CHUNK_SAMPLES];
            let mut done_samples = 0usize;
            while done_samples < count {
                let n_samples = (count - done_samples).min(STACK_CHUNK_SAMPLES);
                let byte_off = (done_samples * usize::from(bits_per_sample)) / 8;
                let byte_end =
                    ((done_samples + n_samples) * usize::from(bits_per_sample)).div_ceil(8);
                unpack_row_u64_inner(
                    &slice[byte_off..byte_end],
                    &mut raw[..n_samples],
                    bits_per_sample,
                    byte_order,
                    fill_order,
                    level,
                );
                match sample_format {
                    SampleFormat::Uint => {
                        for &v in &raw[..n_samples] {
                            out.push(SampleValue::Uint(v));
                        }
                    }
                    SampleFormat::Int => {
                        for &v in &raw[..n_samples] {
                            out.push(SampleValue::Int(sign_extend_unchecked(v, bits_per_sample)));
                        }
                    }
                    SampleFormat::IeeeFp => {
                        for &v in &raw[..n_samples] {
                            out.push(SampleValue::Float(decode_ieee_fp_bits(v, bits_per_sample)));
                        }
                    }
                    _ => {
                        for &v in &raw[..n_samples] {
                            out.push(SampleValue::Void(v));
                        }
                    }
                }
                done_samples += n_samples;
            }
            Ok(out)
        }
    }
}

/// Encodes typed [`SampleValue`]s into a packed byte-aligned row.
pub fn encode_values_to_row(
    values: &[SampleValue],
    bits_per_sample: u16,
    sample_format: SampleFormat,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    level: SimdLevel,
) -> Result<Vec<u8>> {
    let out_bytes = row_byte_len_for_format(values.len(), bits_per_sample, sample_format)?;
    let mut dst = vec![0u8; out_bytes];
    match sample_format {
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => {
            let comp_bits = bits_per_sample / 2;
            let mut raw = Vec::with_capacity(values.len() * 2);
            for &v in values {
                match (sample_format, v) {
                    (SampleFormat::ComplexInt, SampleValue::ComplexInt { re, im }) => {
                        raw.push(mask_i64_unchecked(re, comp_bits));
                        raw.push(mask_i64_unchecked(im, comp_bits));
                    }
                    (SampleFormat::ComplexIeeeFp, SampleValue::ComplexFloat { re, im }) => {
                        raw.push(encode_ieee_fp_bits(re, comp_bits));
                        raw.push(encode_ieee_fp_bits(im, comp_bits));
                    }
                    _ => {
                        return Err(TiffError::InvalidParameter(format!(
                            "SampleValue variant does not match {sample_format:?}"
                        )));
                    }
                }
            }
            pack_msb_core(&raw, &mut dst, comp_bits, byte_order);
            apply_fill_order_with_level(&mut dst, fill_order, level);
        }
        SampleFormat::Uint | SampleFormat::Int | SampleFormat::IeeeFp | SampleFormat::Void => {
            let mask = bit_mask(bits_per_sample);
            let mut raw = Vec::with_capacity(values.len());
            for &v in values {
                let bits = match (sample_format, v) {
                    (SampleFormat::Uint, SampleValue::Uint(x))
                    | (SampleFormat::Void, SampleValue::Void(x)) => x & mask,
                    (SampleFormat::Int, SampleValue::Int(x)) => {
                        mask_i64_unchecked(x, bits_per_sample)
                    }
                    (SampleFormat::IeeeFp, SampleValue::Float(x)) => {
                        encode_ieee_fp_bits(x, bits_per_sample)
                    }
                    _ => {
                        return Err(TiffError::InvalidParameter(format!(
                            "SampleValue variant does not match {sample_format:?}"
                        )));
                    }
                };
                raw.push(bits);
            }
            pack_msb_core(&raw, &mut dst, bits_per_sample, byte_order);
            apply_fill_order_with_level(&mut dst, fill_order, level);
        }
    }
    Ok(dst)
}

/// Decodes a row of scalar samples (`Uint`, `Int`, `IeeeFp`, `Void`) directly into `f64` values.
#[allow(clippy::cast_precision_loss)]
pub fn decode_row_to_f64(
    src: &[u8],
    bits_per_sample: u16,
    sample_format: SampleFormat,
    byte_order: ByteOrder,
    fill_order: FillOrder,
    count: usize,
    level: SimdLevel,
) -> Result<Vec<f64>> {
    if matches!(
        sample_format,
        SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp
    ) {
        return Err(TiffError::InvalidParameter(
            "decode_row_to_f64 does not accept complex SampleFormat".to_owned(),
        ));
    }
    let needed = row_byte_len_for_format(count, bits_per_sample, sample_format)?;
    if src.len() < needed {
        return Err(TiffError::OutOfBounds(format!(
            "decode_row_to_f64: need {needed} bytes, got {}",
            src.len()
        )));
    }
    let slice = &src[..needed];
    let mut out = Vec::with_capacity(count);
    let mut raw = [0u64; STACK_CHUNK_SAMPLES];
    let mut done_samples = 0usize;
    while done_samples < count {
        let n_samples = (count - done_samples).min(STACK_CHUNK_SAMPLES);
        let byte_off = (done_samples * usize::from(bits_per_sample)) / 8;
        let byte_end = ((done_samples + n_samples) * usize::from(bits_per_sample)).div_ceil(8);
        unpack_row_u64_inner(
            &slice[byte_off..byte_end],
            &mut raw[..n_samples],
            bits_per_sample,
            byte_order,
            fill_order,
            level,
        );
        match sample_format {
            SampleFormat::Uint | SampleFormat::Void => {
                for &v in &raw[..n_samples] {
                    out.push(v as f64);
                }
            }
            SampleFormat::Int => {
                for &v in &raw[..n_samples] {
                    out.push(sign_extend_unchecked(v, bits_per_sample) as f64);
                }
            }
            SampleFormat::IeeeFp => {
                for &v in &raw[..n_samples] {
                    out.push(decode_ieee_fp_bits(v, bits_per_sample));
                }
            }
            SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp => unreachable!(),
        }
        done_samples += n_samples;
    }
    Ok(out)
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
const fn uint_to_u8_normalized_unchecked(v: u64, bits_per_sample: u16) -> u8 {
    match bits_per_sample {
        1 => ((v & 1) * 255) as u8,
        2 => ((v & 0x3) * 85) as u8,
        4 => ((v & 0xF) * 17) as u8,
        8 => (v & 0xFF) as u8,
        16 => ((v >> 8) & 0xFF) as u8,
        32 => ((v >> 24) & 0xFF) as u8,
        64 => (v >> 56) as u8,
        bps if bps > 8 => {
            let shift = bps - 8;
            let mask = bit_mask(bps);
            ((v & mask) >> shift) as u8
        }
        bps => {
            let max_val = bit_mask(bps);
            let masked = v & max_val;
            ((masked * 255 + (max_val / 2)) / max_val) as u8
        }
    }
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
const fn uint_to_u16_normalized_unchecked(v: u64, bits_per_sample: u16) -> u16 {
    match bits_per_sample {
        1 => ((v & 1) * 65535) as u16,
        2 => ((v & 0x3) * 21845) as u16,
        4 => ((v & 0xF) * 4369) as u16,
        8 => ((v & 0xFF) * 257) as u16,
        16 => (v & 0xFFFF) as u16,
        32 => ((v >> 16) & 0xFFFF) as u16,
        64 => (v >> 48) as u16,
        bps if bps > 16 => {
            let shift = bps - 16;
            let mask = bit_mask(bps);
            ((v & mask) >> shift) as u16
        }
        bps => {
            let max_val = bit_mask(bps);
            let masked = v & max_val;
            ((masked * 65535 + (max_val / 2)) / max_val) as u16
        }
    }
}

/// Normalizes a scalar [`SampleValue`] into an 8-bit unsigned intensity (`0..=255`).
///
/// - `Uint` / `Void`: linearly maps `[0, 2^bps - 1]` onto `[0, 255]`.
/// - `Int`: linearly maps `[-2^(bps-1), 2^(bps-1) - 1]` onto `[0, 255]`.
/// - `Float`: clamps `[0.0, 1.0]` and scales by `255.0` (NaN maps to `0`).
#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn sample_to_u8_normalized(value: SampleValue, bits_per_sample: u16) -> Result<u8> {
    if bits_per_sample == 0 || bits_per_sample > 64 {
        return Err(invalid_bps_range_err(
            bits_per_sample,
            64,
            "sample_to_u8_normalized",
        ));
    }
    match value {
        SampleValue::Uint(v) | SampleValue::Void(v) => {
            Ok(uint_to_u8_normalized_unchecked(v, bits_per_sample))
        }
        SampleValue::Int(v) => {
            let sign_bit = 1u64 << (bits_per_sample - 1);
            let shifted = (v.cast_unsigned() ^ sign_bit) & bit_mask(bits_per_sample);
            Ok(uint_to_u8_normalized_unchecked(shifted, bits_per_sample))
        }
        SampleValue::Float(f) => {
            if f >= 1.0 {
                Ok(255)
            } else if f > 0.0 {
                Ok((f * 255.0 + 0.5) as u8)
            } else {
                Ok(0)
            }
        }
        SampleValue::ComplexInt { .. } | SampleValue::ComplexFloat { .. } => Err(
            TiffError::InvalidParameter("cannot normalize complex sample to u8".to_owned()),
        ),
    }
}

/// Normalizes a scalar [`SampleValue`] into a 16-bit unsigned intensity (`0..=65535`).
#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn sample_to_u16_normalized(value: SampleValue, bits_per_sample: u16) -> Result<u16> {
    if bits_per_sample == 0 || bits_per_sample > 64 {
        return Err(invalid_bps_range_err(
            bits_per_sample,
            64,
            "sample_to_u16_normalized",
        ));
    }
    match value {
        SampleValue::Uint(v) | SampleValue::Void(v) => {
            Ok(uint_to_u16_normalized_unchecked(v, bits_per_sample))
        }
        SampleValue::Int(v) => {
            let sign_bit = 1u64 << (bits_per_sample - 1);
            let shifted = (v.cast_unsigned() ^ sign_bit) & bit_mask(bits_per_sample);
            Ok(uint_to_u16_normalized_unchecked(shifted, bits_per_sample))
        }
        SampleValue::Float(f) => {
            if f >= 1.0 {
                Ok(65535)
            } else if f > 0.0 {
                Ok((f * 65535.0 + 0.5) as u16)
            } else {
                Ok(0)
            }
        }
        SampleValue::ComplexInt { .. } | SampleValue::ComplexFloat { .. } => Err(
            TiffError::InvalidParameter("cannot normalize complex sample to u16".to_owned()),
        ),
    }
}

/// Normalizes a slice of `u16` samples into `u8` (`v >> 8`) using `level`.
#[inline]
pub fn normalize_u16_to_u8_slice(src: &[u16], dst: &mut [u8], level: SimdLevel) {
    tiff_simd::normalize_u16_to_u8_slice(src, dst, level);
}

/// Normalizes a slice of `u32` samples into `u8` (`v >> 24`) using `level`.
#[inline]
pub fn normalize_u32_to_u8_slice(src: &[u32], dst: &mut [u8], level: SimdLevel) {
    tiff_simd::normalize_u32_to_u8_slice(src, dst, level);
}

#[cold]
fn invalid_bps_range_err(bits_per_sample: u16, max_bits: u16, ctx: &str) -> TiffError {
    TiffError::InvalidParameter(format!(
        "{ctx}: BitsPerSample {bits_per_sample} out of range 1..={max_bits}"
    ))
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]
mod tests {
    use super::*;

    const ALL_LEVELS: [SimdLevel; 4] = [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ];

    #[test]
    fn row_byte_len_and_validation() {
        assert_eq!(row_byte_len(0, 1).unwrap(), 0);
        assert_eq!(row_byte_len(1, 1).unwrap(), 1);
        assert_eq!(row_byte_len(8, 1).unwrap(), 1);
        assert_eq!(row_byte_len(9, 1).unwrap(), 2);
        assert_eq!(row_byte_len(3, 12).unwrap(), 5);
        assert_eq!(row_byte_len(2, 12).unwrap(), 3);
        assert_eq!(row_byte_len(5, 64).unwrap(), 40);
        assert!(row_byte_len(1, 0).is_err());
        assert!(row_byte_len(1, 65).is_err());
        assert!(row_byte_len(usize::MAX, 2).is_err());

        assert_eq!(
            row_byte_len_for_format(4, 16, SampleFormat::IeeeFp).unwrap(),
            8
        );
        assert_eq!(
            row_byte_len_for_format(4, 24, SampleFormat::IeeeFp).unwrap(),
            12
        );
        assert_eq!(
            row_byte_len_for_format(4, 32, SampleFormat::IeeeFp).unwrap(),
            16
        );
        assert_eq!(
            row_byte_len_for_format(4, 64, SampleFormat::IeeeFp).unwrap(),
            32
        );
        assert!(row_byte_len_for_format(4, 8, SampleFormat::IeeeFp).is_err());
        assert!(row_byte_len_for_format(4, 12, SampleFormat::IeeeFp).is_err());

        assert_eq!(
            row_byte_len_for_format(3, 2, SampleFormat::ComplexInt).unwrap(),
            1
        );
        assert_eq!(
            row_byte_len_for_format(3, 128, SampleFormat::ComplexInt).unwrap(),
            48
        );
        assert!(row_byte_len_for_format(3, 0, SampleFormat::ComplexInt).is_err());
        assert!(row_byte_len_for_format(3, 3, SampleFormat::ComplexInt).is_err());
        assert!(row_byte_len_for_format(3, 130, SampleFormat::ComplexInt).is_err());
        assert!(row_byte_len_for_format(1, 0, SampleFormat::Uint).is_err());
        assert!(row_byte_len_for_format(1, 65, SampleFormat::Void).is_err());
        assert!(row_byte_len_for_format(usize::MAX, 16, SampleFormat::ComplexInt).is_err());
        assert!(row_byte_len_for_format(usize::MAX, 12, SampleFormat::Uint).is_err());

        assert_eq!(
            row_byte_len_for_format(2, 32, SampleFormat::ComplexIeeeFp).unwrap(),
            8
        );
        assert_eq!(
            row_byte_len_for_format(2, 48, SampleFormat::ComplexIeeeFp).unwrap(),
            12
        );
        assert_eq!(
            row_byte_len_for_format(2, 64, SampleFormat::ComplexIeeeFp).unwrap(),
            16
        );
        assert_eq!(
            row_byte_len_for_format(2, 128, SampleFormat::ComplexIeeeFp).unwrap(),
            32
        );
        assert!(row_byte_len_for_format(2, 16, SampleFormat::ComplexIeeeFp).is_err());
        assert!(row_byte_len_for_format(2, 96, SampleFormat::ComplexIeeeFp).is_err());
    }

    #[test]
    fn fill_order_and_swab_all_widths_and_levels() {
        assert_eq!(bit_rev_table(true)[0x80], 0x01);
        assert_eq!(bit_rev_table(false)[0x80], 0x80);

        let orig = [0x81u8, 0x29, 0xE5, 0x5D, 0x00, 0xFF, 0xA5, 0x12];
        let mut no_op = orig;
        apply_fill_order(&mut no_op, FillOrder::Msb2Lsb);
        assert_eq!(no_op, orig);

        let mut rev = orig;
        reverse_bits(&mut rev);
        let mut via_apply = orig;
        apply_fill_order(&mut via_apply, FillOrder::Lsb2Msb);
        assert_eq!(rev, via_apply);
        for level in ALL_LEVELS {
            let mut b = orig;
            reverse_bits_with_level(&mut b, level);
            assert_eq!(b, rev);
            apply_fill_order_with_level(&mut b, FillOrder::Lsb2Msb, level);
            assert_eq!(b, orig);
        }

        let mut u16s = [0x1234u16, 0xABCD, 0x00FF];
        swab_u16(&mut u16s);
        assert_eq!(u16s, [0x3412, 0xCDAB, 0xFF00]);
        swab_u16_with_level(&mut u16s, SimdLevel::Scalar);
        assert_eq!(u16s, [0x1234, 0xABCD, 0x00FF]);

        let mut u32s = [0x1234_5678u32, 0x89AB_CDEF];
        swab_u32(&mut u32s);
        assert_eq!(u32s, [0x7856_3412, 0xEFCD_AB89]);
        swab_u32_with_level(&mut u32s, SimdLevel::Scalar);
        assert_eq!(u32s, [0x1234_5678, 0x89AB_CDEF]);

        let mut u64s = [0x0102_0304_0506_0708u64, 0xFEDC_BA98_7654_3210];
        swab_u64(&mut u64s);
        assert_eq!(u64s, [0x0807_0605_0403_0201, 0x1032_5476_98BA_DCFE]);
        swab_u64_with_level(&mut u64s, SimdLevel::Scalar);
        assert_eq!(u64s, [0x0102_0304_0506_0708, 0xFEDC_BA98_7654_3210]);

        let mut triples = [1u8, 2, 3, 4, 5, 6];
        swab_triples(&mut triples);
        assert_eq!(triples, [3, 2, 1, 6, 5, 4]);

        // swab_sample_bytes across all widths (including >512 chunks) and complex formats
        for level in ALL_LEVELS {
            for &bps in &[8u16, 16, 24, 32, 40, 48, 56, 64] {
                let elem_bytes = usize::from(bps / 8);
                let len = elem_bytes * 600;
                let orig_bytes: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
                let mut buf = orig_bytes.clone();
                swab_sample_bytes(&mut buf, bps, SampleFormat::Uint, level).unwrap();
                if elem_bytes > 1 {
                    for (a, b) in buf
                        .chunks_exact(elem_bytes)
                        .zip(orig_bytes.chunks_exact(elem_bytes))
                    {
                        let mut rev_a = a.to_vec();
                        rev_a.reverse();
                        assert_eq!(rev_a, b);
                    }
                } else {
                    assert_eq!(buf, orig_bytes);
                }
                swab_sample_bytes(&mut buf, bps, SampleFormat::Uint, level).unwrap();
                assert_eq!(buf, orig_bytes);
            }
        }

        // Complex swabbing checks component width
        let mut c32 = vec![0x01u8, 0x02, 0x03, 0x04];
        swab_sample_bytes(&mut c32, 32, SampleFormat::ComplexInt, SimdLevel::Scalar).unwrap();
        assert_eq!(c32, [0x02, 0x01, 0x04, 0x03]);
        let mut c64 = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        swab_sample_bytes(&mut c64, 64, SampleFormat::ComplexIeeeFp, SimdLevel::Scalar).unwrap();
        assert_eq!(c64, [4, 3, 2, 1, 8, 7, 6, 5]);

        // Errors
        assert!(
            swab_sample_bytes(&mut [0; 4], 3, SampleFormat::ComplexInt, SimdLevel::Scalar).is_err()
        );
        assert!(swab_sample_bytes(&mut [0; 4], 12, SampleFormat::Uint, SimdLevel::Scalar).is_err());
        assert!(swab_sample_bytes(&mut [0; 4], 0, SampleFormat::Uint, SimdLevel::Scalar).is_err());
        assert!(
            swab_sample_bytes(
                &mut [0; 8],
                160,
                SampleFormat::ComplexInt,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(swab_sample_bytes(&mut [0; 3], 16, SampleFormat::Uint, SimdLevel::Scalar).is_err());
    }

    #[test]
    fn pack_unpack_every_bit_depth_1_to_64() {
        for bps in 1..=64u16 {
            let mask = bit_mask(bps);
            for count in [0usize, 1, 2, 3, 5, 7, 8, 9, 15, 17, 63] {
                let samples: Vec<u64> = (0..count)
                    .map(|i| {
                        ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678)
                            & mask
                    })
                    .collect();
                let byte_len = row_byte_len(count, bps).unwrap();
                for order in [ByteOrder::Little, ByteOrder::Big] {
                    for fill in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
                        let mut packed = vec![0xAAu8; byte_len + 2];
                        let written = pack_row_u64(
                            &samples,
                            &mut packed,
                            bps,
                            order,
                            fill,
                            SimdLevel::Scalar,
                        )
                        .unwrap();
                        assert_eq!(written, byte_len);
                        let mut unpacked = vec![0u64; count];
                        let consumed = unpack_row_u64(
                            &packed[..written],
                            &mut unpacked,
                            bps,
                            order,
                            fill,
                            SimdLevel::Scalar,
                        )
                        .unwrap();
                        assert_eq!(consumed, byte_len);
                        assert_eq!(
                            unpacked, samples,
                            "bps={bps} count={count} {order:?} {fill:?}"
                        );
                    }
                }
            }
        }

        // Large Lsb2Msb row (> STACK_REVERSAL_BYTES = 4096) exercises heap reversal fallback
        let large: Vec<u64> = (0..5000).map(|i| (i * 13 + 5) & 0xFF).collect();
        let mut buf = vec![0u8; 5000];
        pack_row_u64(
            &large,
            &mut buf,
            8,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        let mut out = vec![0u64; 5000];
        unpack_row_u64(
            &buf,
            &mut out,
            8,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        assert_eq!(out, large);

        // Multi-row pack/unpack with non-byte-aligned row ends
        let multi: Vec<u64> = (0..15).map(|i| (i * 31 + 3) & 0x0FFF).collect();
        let row_b = row_byte_len(5, 12).unwrap();
        assert_eq!(row_b, 8);
        let mut multi_bytes = vec![0u8; row_b * 3];
        let w = pack_rows_u64(
            &multi,
            &mut multi_bytes,
            5,
            3,
            12,
            ByteOrder::Big,
            FillOrder::Msb2Lsb,
            SimdLevel::Scalar,
        )
        .unwrap();
        assert_eq!(w, 24);
        let mut multi_out = vec![0u64; 15];
        let c = unpack_rows_u64(
            &multi_bytes,
            &mut multi_out,
            5,
            3,
            12,
            ByteOrder::Big,
            FillOrder::Msb2Lsb,
            SimdLevel::Scalar,
        )
        .unwrap();
        assert_eq!(c, 24);
        assert_eq!(multi_out, multi);

        // Zero-row / zero-sample multi-row edge cases
        assert_eq!(
            pack_rows_u64(
                &[],
                &mut [],
                0,
                3,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .unwrap(),
            0
        );
        assert_eq!(
            unpack_rows_u64(
                &[],
                &mut [],
                5,
                0,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .unwrap(),
            0
        );

        // Short buffer and overflow errors
        assert!(
            unpack_row_u64(
                &[0; 1],
                &mut [0; 2],
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u64(
                &[0; 2],
                &mut [0; 1],
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_rows_u64(
                &[0; 2],
                &mut [0; 4],
                2,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_rows_u64(
                &[0; 4],
                &mut [0; 3],
                2,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_rows_u64(
                &[0; 3],
                &mut [0; 4],
                2,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_rows_u64(
                &[0; 4],
                &mut [0; 2],
                2,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_rows_u64(
                &[],
                &mut [],
                usize::MAX,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_rows_u64(
                &[],
                &mut [],
                usize::MAX,
                2,
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_row_u64(
                &[0; 1],
                &mut [0; 2],
                0,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u64(
                &[0; 2],
                &mut [0; 1],
                65,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_rows_u64(
                &[],
                &mut [],
                usize::MAX / 2 + 1,
                2,
                1,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_rows_u64(
                &[],
                &mut [],
                usize::MAX / 2 + 1,
                2,
                1,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_rows_u64(
                &[],
                &mut [],
                usize::MAX / 16,
                9,
                16,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_rows_u64(
                &[],
                &mut [],
                usize::MAX / 16,
                9,
                16,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
    }

    #[test]
    fn typed_pack_unpack_u8_u16_u32_and_chunking() {
        // u8 fast path + >512 sub-byte chunking
        for bps in [1u16, 2, 4, 6, 8] {
            let mask = (1u16 << bps) - 1;
            let src: Vec<u8> = (0..600)
                .map(|i| ((i * 19 + 3) as u16 & mask) as u8)
                .collect();
            for fill in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
                let mut bytes = vec![0u8; row_byte_len(src.len(), bps).unwrap()];
                pack_row_u8(
                    &src,
                    &mut bytes,
                    bps,
                    ByteOrder::Little,
                    fill,
                    SimdLevel::Scalar,
                )
                .unwrap();
                let mut out = vec![0u8; src.len()];
                unpack_row_u8(
                    &bytes,
                    &mut out,
                    bps,
                    ByteOrder::Little,
                    fill,
                    SimdLevel::Scalar,
                )
                .unwrap();
                assert_eq!(out, src);
            }
        }
        assert!(
            unpack_row_u8(
                &[],
                &mut [0; 1],
                9,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u8(
                &[0; 1],
                &mut [],
                9,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_row_u8(
                &[],
                &mut [0; 1],
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u8(
                &[0; 1],
                &mut [],
                8,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );

        // u16 fast path + >512 odd-depth chunking
        for bps in [10u16, 12, 14, 16] {
            let mask = bit_mask(bps);
            let src: Vec<u16> = (0..600)
                .map(|i| (((i as u64) * 521 + 11) & mask) as u16)
                .collect();
            for order in [ByteOrder::Little, ByteOrder::Big] {
                for fill in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
                    let mut bytes = vec![0u8; row_byte_len(src.len(), bps).unwrap()];
                    pack_row_u16(&src, &mut bytes, bps, order, fill, SimdLevel::Scalar).unwrap();
                    let mut out = vec![0u16; src.len()];
                    unpack_row_u16(&bytes, &mut out, bps, order, fill, SimdLevel::Scalar).unwrap();
                    assert_eq!(out, src);
                }
            }
        }
        assert!(
            unpack_row_u16(
                &[],
                &mut [0; 1],
                17,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u16(
                &[0; 1],
                &mut [],
                17,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_row_u16(
                &[0],
                &mut [0; 1],
                16,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u16(
                &[0; 1],
                &mut [0],
                16,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );

        // u32 fast path + >512 24-bit chunking
        for bps in [18u16, 24, 32] {
            let mask = bit_mask(bps);
            let src: Vec<u32> = (0..600)
                .map(|i| (((i as u64) * 0x0102_0305 + 17) & mask) as u32)
                .collect();
            for order in [ByteOrder::Little, ByteOrder::Big] {
                for fill in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
                    let mut bytes = vec![0u8; row_byte_len(src.len(), bps).unwrap()];
                    pack_row_u32(&src, &mut bytes, bps, order, fill, SimdLevel::Scalar).unwrap();
                    let mut out = vec![0u32; src.len()];
                    unpack_row_u32(&bytes, &mut out, bps, order, fill, SimdLevel::Scalar).unwrap();
                    assert_eq!(out, src);
                }
            }
        }
        assert!(
            unpack_row_u32(
                &[],
                &mut [0; 1],
                33,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u32(
                &[0; 1],
                &mut [],
                33,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            unpack_row_u32(
                &[0; 3],
                &mut [0; 1],
                32,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            pack_row_u32(
                &[0; 1],
                &mut [0; 3],
                32,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
    }

    #[test]
    fn f16_and_fp24_exhaustive_and_special_values() {
        // Exhaustive round-trip over ALL 65536 f16 patterns
        for bits in 0u32..=0xFFFF {
            let b = bits as u16;
            let f = f16_to_f32(b);
            let rt = f32_to_f16(f);
            let f64_v = f16_to_f64(b);
            let rt64 = f64_to_f16(f64_v);
            if (b & 0x7FFF) > 0x7C00 {
                assert!(f.is_nan());
                assert!(f64_v.is_nan());
                assert_ne!(rt & 0x03FF, 0);
                assert_ne!(rt64 & 0x03FF, 0);
            } else {
                assert_eq!(rt, b, "f32 round-trip failed for 0x{b:04x}");
                assert_eq!(rt64, b, "f64 round-trip failed for 0x{b:04x}");
            }
        }

        // Known f16 vectors + tie-to-even + underflow/overflow + double-rounding check
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1e-10), 0x0000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(f32::from_bits(0x7F80_0001)) & 0x7C00, 0x7C00);
        assert_ne!(f32_to_f16(f32::from_bits(0x7F80_0001)) & 0x03FF, 0);
        // Tie-to-even normal & subnormal (f32 and f64)
        assert_eq!(f32_to_f16(1.0 + 0.5 * 2.0f32.powi(-10)), 0x3C00); // even tie stays 0x3C00
        assert_eq!(f32_to_f16(1.0 + 1.5 * 2.0f32.powi(-10)), 0x3C02); // odd tie rounds up
        assert_eq!(f32_to_f16(1.5 * 2.0f32.powi(-24)), 0x0002); // odd subnormal tie rounds up
        assert_eq!(f64_to_f16(1.0 + 0.5 * 2.0f64.powi(-10) + 1e-12), 0x3C01);
        assert_eq!(f64_to_f16(1.0 + 0.5 * 2.0f64.powi(-10)), 0x3C00);
        assert_eq!(f64_to_f16(1.5 * 2.0f64.powi(-24)), 0x0002);
        assert_eq!(f64_to_f16(0.5 * 2.0f64.powi(-24)), 0x0000);
        assert_eq!(f64_to_f16(65520.0), 0x7C00);
        assert_eq!(f64_to_f16(f64::NAN) & 0x7E00, 0x7E00);

        // fp24 [1-7-16, bias=63] checks
        let fp24_cases = [
            0x00_0000u32, // +0
            0x80_0000,    // -0
            0x00_0001,    // min subnormal 2^-78
            0x00_8000,    // 2^-63
            0x00_FFFF,    // max subnormal
            0x01_0000,    // min normal 2^-62
            0x3F_0000,    // 1.0 (exp=63, mant=0)
            0xBF_8000,    // -1.5 (sign=1, exp=63, mant=0x8000)
            0x40_490F,    // ~pi (exp=64 -> 2^1 * ...)
            0x7E_FFFF,    // max finite
            0xFE_FFFF,    // -max finite
            0x7F_0000,    // +Inf
            0xFF_0000,    // -Inf
        ];
        for &bits in &fp24_cases {
            let f = fp24_to_f32(bits);
            assert_eq!(f32_to_fp24(f), bits, "fp24 f32 round-trip 0x{bits:06x}");
            let d = fp24_to_f64(bits);
            assert_eq!(f64_to_fp24(d), bits, "fp24 f64 round-trip 0x{bits:06x}");
        }
        assert_eq!(fp24_to_f32(0x3F_0000), 1.0);
        assert_eq!(fp24_to_f32(0xBF_8000), -1.5);
        assert_eq!(fp24_to_f32(0x7F_0000), f32::INFINITY);
        assert_eq!(fp24_to_f32(0xFF_0000), f32::NEG_INFINITY);
        assert!(fp24_to_f32(0x7F_0001).is_nan());
        assert_eq!(
            f32_to_fp24(f32::from_bits(0x7F80_0001)) & 0x7F_8000,
            0x7F_8000
        );
        assert_eq!(f64_to_fp24(f64::NAN) & 0x7F_8000, 0x7F_8000);
        assert_eq!(f32_to_fp24(2.0f32.powi(80)), 0x7F_0000);
        assert_eq!(f64_to_fp24(2.0f64.powi(80)), 0x7F_0000);
        assert_eq!(f32_to_fp24(2.0f32.powi(-80)), 0);
        assert_eq!(f64_to_fp24(2.0f64.powi(-80)), 0);
        assert_eq!(f32_to_fp24(1.0 + 0.5 * 2.0f32.powi(-16)), 0x3F_0000);
        assert_eq!(f32_to_fp24(1.0 + 1.5 * 2.0f32.powi(-16)), 0x3F_0002);
        assert_eq!(f32_to_fp24(1.5 * 2.0f32.powi(-78)), 0x00_0002);
        assert_eq!(f64_to_fp24(1.0 + 0.5 * 2.0f64.powi(-16)), 0x3F_0000);
        assert_eq!(f64_to_fp24(1.0 + 1.5 * 2.0f64.powi(-16)), 0x3F_0002);
        assert_eq!(f64_to_fp24(1.5 * 2.0f64.powi(-78)), 0x00_0002);
        assert_eq!(f64_to_fp24(0.5 * 2.0f64.powi(-78)), 0x00_0000);
    }

    #[test]
    fn sample_format_conversions_and_normalization() {
        assert_eq!(sign_extend_u64(0x800, 12).unwrap(), -2048);
        assert_eq!(sign_extend_u64(u64::MAX, 64).unwrap(), -1);
        assert!(sign_extend_u64(0, 0).is_err());
        assert!(sign_extend_u64(0, 65).is_err());
        assert_eq!(mask_i64_to_u64(-1, 12).unwrap(), 0x0FFF);
        assert!(mask_i64_to_u64(0, 0).is_err());
        assert!(mask_i64_to_u64(0, 65).is_err());

        // Exercise SampleValue derived Debug/Clone/PartialEq
        let sv = SampleValue::Uint(42);
        assert_eq!(sv.clone(), sv);
        assert!(!format!("{sv:?}").is_empty());

        let cases = [
            (
                SampleFormat::Uint,
                12u16,
                vec![
                    SampleValue::Uint(0),
                    SampleValue::Uint(4095),
                    SampleValue::Uint(1234),
                ],
            ),
            (
                SampleFormat::Int,
                12u16,
                vec![
                    SampleValue::Int(-2048),
                    SampleValue::Int(0),
                    SampleValue::Int(2047),
                ],
            ),
            (
                SampleFormat::Void,
                16u16,
                vec![SampleValue::Void(0x1234), SampleValue::Void(0xABCD)],
            ),
            (
                SampleFormat::IeeeFp,
                16u16,
                vec![SampleValue::Float(-1.5), SampleValue::Float(0.25)],
            ),
            (
                SampleFormat::IeeeFp,
                24u16,
                vec![SampleValue::Float(-3.5), SampleValue::Float(1024.0)],
            ),
            (
                SampleFormat::IeeeFp,
                32u16,
                vec![SampleValue::Float(-12.25), SampleValue::Float(0.125)],
            ),
            (
                SampleFormat::IeeeFp,
                64u16,
                vec![SampleValue::Float(-1e12), SampleValue::Float(3.5)],
            ),
            (
                SampleFormat::ComplexInt,
                32u16,
                vec![SampleValue::ComplexInt {
                    re: -1000,
                    im: 2000,
                }],
            ),
            (
                SampleFormat::ComplexIeeeFp,
                48u16,
                vec![SampleValue::ComplexFloat { re: 1.5, im: -2.25 }],
            ),
            (
                SampleFormat::ComplexIeeeFp,
                128u16,
                vec![SampleValue::ComplexFloat {
                    re: 1e20,
                    im: -1e-20,
                }],
            ),
        ];

        for (fmt, bps, vals) in cases {
            for order in [ByteOrder::Little, ByteOrder::Big] {
                let encoded = encode_values_to_row(
                    &vals,
                    bps,
                    fmt,
                    order,
                    FillOrder::Msb2Lsb,
                    SimdLevel::Scalar,
                )
                .unwrap();
                let decoded = decode_row_to_values(
                    &encoded,
                    bps,
                    fmt,
                    order,
                    FillOrder::Msb2Lsb,
                    vals.len(),
                    SimdLevel::Scalar,
                )
                .unwrap();
                assert_eq!(decoded, vals, "fmt={fmt:?} bps={bps} {order:?}");
                if !matches!(fmt, SampleFormat::ComplexInt | SampleFormat::ComplexIeeeFp) {
                    let f64s = decode_row_to_f64(
                        &encoded,
                        bps,
                        fmt,
                        order,
                        FillOrder::Msb2Lsb,
                        vals.len(),
                        SimdLevel::Scalar,
                    )
                    .unwrap();
                    assert_eq!(f64s.len(), vals.len());
                }
            }
        }

        // Errors in decode_row_to_values / encode_values_to_row / decode_row_to_f64
        assert!(
            decode_row_to_values(
                &[0; 1],
                8,
                SampleFormat::IeeeFp,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                1,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            encode_values_to_row(
                &[SampleValue::Float(1.0)],
                8,
                SampleFormat::IeeeFp,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            decode_row_to_values(
                &[0],
                16,
                SampleFormat::Uint,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                1,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            encode_values_to_row(
                &[SampleValue::Int(1)],
                8,
                SampleFormat::Uint,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            encode_values_to_row(
                &[SampleValue::Uint(1)],
                32,
                SampleFormat::ComplexInt,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            decode_row_to_f64(
                &[0; 4],
                32,
                SampleFormat::ComplexInt,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                1,
                SimdLevel::Scalar
            )
            .is_err()
        );
        assert!(
            decode_row_to_f64(
                &[0; 8],
                64,
                SampleFormat::ComplexIeeeFp,
                ByteOrder::Little,
                FillOrder::Msb2Lsb,
                1,
                SimdLevel::Scalar
            )
            .is_err()
        );

        // Normalization u8 / u16 across all SampleValue forms and bit widths
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Void(200), 8).unwrap(),
            200
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Void(0xABCD), 16).unwrap(),
            0xABCD
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Uint(1), 1).unwrap(),
            255
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Uint(42), 8).unwrap(),
            42
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Uint(0xFF00), 16).unwrap(),
            255
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Int(i64::MIN), 64).unwrap(),
            0
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Int(i64::MAX), 64).unwrap(),
            255
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Int(-128), 8).unwrap(),
            0
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Int(127), 8).unwrap(),
            255
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Float(0.5), 32).unwrap(),
            128
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Float(f64::NAN), 32).unwrap(),
            0
        );
        assert_eq!(
            sample_to_u8_normalized(SampleValue::Float(5.0), 32).unwrap(),
            255
        );
        assert!(sample_to_u8_normalized(SampleValue::ComplexInt { re: 0, im: 0 }, 32).is_err());
        assert!(sample_to_u8_normalized(SampleValue::Uint(0), 0).is_err());

        assert_eq!(
            sample_to_u16_normalized(SampleValue::Uint(1), 1).unwrap(),
            65535
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Uint(0x1234), 16).unwrap(),
            0x1234
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Uint(0xFFFF_0000), 32).unwrap(),
            0xFFFF
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Int(i64::MIN), 64).unwrap(),
            0
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Int(i64::MAX), 64).unwrap(),
            65535
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Int(-128), 8).unwrap(),
            0
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Float(1.0), 32).unwrap(),
            65535
        );
        assert_eq!(
            sample_to_u16_normalized(SampleValue::Float(f64::NAN), 32).unwrap(),
            0
        );
        assert!(
            sample_to_u16_normalized(SampleValue::ComplexFloat { re: 0.0, im: 0.0 }, 64).is_err()
        );
        assert!(sample_to_u16_normalized(SampleValue::Uint(0), 65).is_err());
    }

    #[test]
    fn c_post_decode_swab_large_lsb2msb_and_bps8_fast_paths() {
        assert_eq!(
            c_post_decode_swab_elem_bytes(16, SampleFormat::ComplexInt),
            2
        );
        assert_eq!(c_post_decode_swab_elem_bytes(24, SampleFormat::Uint), 3);
        assert_eq!(
            c_post_decode_swab_elem_bytes(32, SampleFormat::ComplexInt),
            2
        );
        assert_eq!(
            c_post_decode_swab_elem_bytes(32, SampleFormat::ComplexIeeeFp),
            4
        );
        assert_eq!(c_post_decode_swab_elem_bytes(48, SampleFormat::Uint), 0);
        assert_eq!(
            c_post_decode_swab_elem_bytes(48, SampleFormat::ComplexInt),
            0
        );
        assert_eq!(
            c_post_decode_swab_elem_bytes(64, SampleFormat::ComplexInt),
            4
        );
        assert_eq!(
            c_post_decode_swab_elem_bytes(64, SampleFormat::ComplexIeeeFp),
            4
        );
        assert_eq!(c_post_decode_swab_elem_bytes(64, SampleFormat::IeeeFp), 8);
        for fmt in [
            SampleFormat::Uint,
            SampleFormat::Int,
            SampleFormat::IeeeFp,
            SampleFormat::Void,
            SampleFormat::ComplexInt,
            SampleFormat::ComplexIeeeFp,
        ] {
            assert_eq!(c_post_decode_swab_elem_bytes(128, fmt), 8);
        }
        let u16_src: Vec<u16> = (0..67).map(|i| (i * 977) as u16).collect();
        let u32_src: Vec<u32> = (0..67).map(|i| (i as u32) * 0x0103_070B).collect();
        for level in ALL_LEVELS {
            let mut dst16 = vec![0u8; u16_src.len()];
            normalize_u16_to_u8_slice(&u16_src, &mut dst16, level);
            for (i, &v) in u16_src.iter().enumerate() {
                assert_eq!(dst16[i], (v >> 8) as u8);
            }
            let mut dst32 = vec![0u8; u32_src.len()];
            normalize_u32_to_u8_slice(&u32_src, &mut dst32, level);
            for (i, &v) in u32_src.iter().enumerate() {
                assert_eq!(dst32[i], (v >> 24) as u8);
            }
        }
        swab_elem_bytes_unchecked(&mut [], 0);
        let mut s16 = [0x12u8, 0x34, 0x56, 0x78];
        swab_elem_bytes_unchecked(&mut s16, 2);
        assert_eq!(s16, [0x34, 0x12, 0x78, 0x56]);

        // > 4096-byte row with Lsb2Msb uses stack chunking (0 heap allocs) across odd depths.
        for &bps in &[1u16, 7, 11, 17, 64] {
            let count = 6000usize;
            let mask = bit_mask(bps);
            let samples: Vec<u64> = (0..count)
                .map(|i| ((i as u64).wrapping_mul(131_542_391) ^ 0x5A3C) & mask)
                .collect();
            let mut packed = vec![0u8; row_byte_len(count, bps).unwrap()];
            pack_row_u64(
                &samples,
                &mut packed,
                bps,
                ByteOrder::Little,
                FillOrder::Lsb2Msb,
                SimdLevel::Avx2,
            )
            .unwrap();
            let mut unpacked = vec![0u64; count];
            unpack_row_u64(
                &packed,
                &mut unpacked,
                bps,
                ByteOrder::Little,
                FillOrder::Lsb2Msb,
                SimdLevel::Avx2,
            )
            .unwrap();
            assert_eq!(unpacked, samples, "bps={bps}");
        }

        // bps == 8 with Lsb2Msb u8 fast path + multi-row pack_rows_u64/unpack_rows_u64.
        let u8_src: Vec<u8> = (0..1100usize)
            .map(|i| ((i * 29 + 3) & 0xFF) as u8)
            .collect();
        let mut u8_packed = vec![0u8; u8_src.len()];
        pack_row_u8(
            &u8_src,
            &mut u8_packed,
            8,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        let mut u8_out = vec![0u8; u8_src.len()];
        unpack_row_u8(
            &u8_packed,
            &mut u8_out,
            8,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        assert_eq!(u8_out, u8_src);

        let multi: Vec<u64> = (0..64u64).map(|i| i & 0x1F).collect();
        let mut multi_packed = vec![0u8; row_byte_len(16, 5).unwrap() * 4];
        pack_rows_u64(
            &multi,
            &mut multi_packed,
            16,
            4,
            5,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        let mut multi_out = vec![0u64; 64];
        unpack_rows_u64(
            &multi_packed,
            &mut multi_out,
            16,
            4,
            5,
            ByteOrder::Little,
            FillOrder::Lsb2Msb,
            SimdLevel::Avx2,
        )
        .unwrap();
        assert_eq!(multi_out, multi);
    }
}
