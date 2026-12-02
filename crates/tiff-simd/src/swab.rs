// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Endian byte-swapping (`TIFFSwab*`) and bit-reversal (`TIFFReverseBits`, `TIFFGetBitRevTable`).

use crate::SimdLevel;

/// Compile-time lookup table reversing bit order within each byte (`MSB <-> LSB`).
pub const BIT_REV_TABLE: [u8; 256] = {
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        tbl[i] = (i as u8).reverse_bits();
        i += 1;
    }
    tbl
};

/// Identity byte table (`0..=255`), matching `TIFFGetBitRevTable(0)`.
pub const BIT_IDENT_TABLE: [u8; 256] = {
    let mut tbl = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        tbl[i] = i as u8;
        i += 1;
    }
    tbl
};

/// Return the 256-byte bit-reversal lookup table matching `TIFFGetBitRevTable(reversed)`.
#[must_use]
pub const fn bit_rev_table(reversed: bool) -> &'static [u8; 256] {
    if reversed {
        &BIT_REV_TABLE
    } else {
        &BIT_IDENT_TABLE
    }
}

/// Reverse bit order in each byte of `data` in-place using the highest detected SIMD tier.
#[inline]
pub fn reverse_bits(data: &mut [u8]) {
    reverse_bits_with_level(data, SimdLevel::detect());
}

/// Reverse bit order in each byte of `data` using an explicit [`SimdLevel`].
pub fn reverse_bits_with_level(data: &mut [u8], level: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && data.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
            unsafe { avx2_reverse_bits(data) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && data.len() >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
            unsafe { ssse3_reverse_bits(data) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && data.len() >= 16
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
        unsafe { neon_reverse_bits(data) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_reverse_bits(data);
}

#[inline]
fn scalar_reverse_bits(data: &mut [u8]) {
    let mut chunks = data.chunks_exact_mut(8);
    for c in &mut chunks {
        c[0] = BIT_REV_TABLE[c[0] as usize];
        c[1] = BIT_REV_TABLE[c[1] as usize];
        c[2] = BIT_REV_TABLE[c[2] as usize];
        c[3] = BIT_REV_TABLE[c[3] as usize];
        c[4] = BIT_REV_TABLE[c[4] as usize];
        c[5] = BIT_REV_TABLE[c[5] as usize];
        c[6] = BIT_REV_TABLE[c[6] as usize];
        c[7] = BIT_REV_TABLE[c[7] as usize];
    }
    for b in chunks.into_remainder() {
        *b = BIT_REV_TABLE[*b as usize];
    }
}

/// Reverse bit order of each byte in `data` using `x86_64` AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_reverse_bits(data: &mut [u8]) {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi8,
        _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
    };

    let low_lut = _mm256_setr_epi8(
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf, 0x0, 0x8,
        0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    );
    let hi_lut = _mm256_setr_epi8(
        0x00,
        0x80u8 as i8,
        0x40,
        0xc0u8 as i8,
        0x20,
        0xa0u8 as i8,
        0x60,
        0xe0u8 as i8,
        0x10,
        0x90u8 as i8,
        0x50,
        0xd0u8 as i8,
        0x30,
        0xb0u8 as i8,
        0x70,
        0xf0u8 as i8,
        0x00,
        0x80u8 as i8,
        0x40,
        0xc0u8 as i8,
        0x20,
        0xa0u8 as i8,
        0x60,
        0xe0u8 as i8,
        0x10,
        0x90u8 as i8,
        0x50,
        0xd0u8 as i8,
        0x30,
        0xb0u8 as i8,
        0x70,
        0xf0u8 as i8,
    );
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut chunks = data.chunks_exact_mut(32);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(32)` guarantees `chunk.len() == 32`; unaligned 32-byte load is in bounds.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        let lo = _mm256_and_si256(v, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let res = _mm256_or_si256(
            _mm256_shuffle_epi8(hi_lut, lo),
            _mm256_shuffle_epi8(low_lut, hi),
        );
        // SAFETY: `chunk` is a uniquely borrowed 32-byte mutable slice; unaligned 32-byte store is in bounds.
        unsafe { _mm256_storeu_si256(chunk.as_mut_ptr().cast::<__m256i>(), res) };
    }
    scalar_reverse_bits(chunks.into_remainder());
}

/// Reverse bit order of each byte in `data` using `x86_64` SSSE3/SSE4.1 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn ssse3_reverse_bits(data: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi8, _mm_setr_epi8,
        _mm_shuffle_epi8, _mm_srli_epi16, _mm_storeu_si128,
    };

    let low_lut = _mm_setr_epi8(
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    );
    let hi_lut = _mm_setr_epi8(
        0x00,
        0x80u8 as i8,
        0x40,
        0xc0u8 as i8,
        0x20,
        0xa0u8 as i8,
        0x60,
        0xe0u8 as i8,
        0x10,
        0x90u8 as i8,
        0x50,
        0xd0u8 as i8,
        0x30,
        0xb0u8 as i8,
        0x70,
        0xf0u8 as i8,
    );
    let mask_0f = _mm_set1_epi8(0x0f);
    let mut chunks = data.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; unaligned 16-byte load is in bounds.
        let v = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        let lo = _mm_and_si128(v, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let res = _mm_or_si128(_mm_shuffle_epi8(hi_lut, lo), _mm_shuffle_epi8(low_lut, hi));
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), res) };
    }
    scalar_reverse_bits(chunks.into_remainder());
}

/// Reverse bit order of each byte in `data` using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_reverse_bits(data: &mut [u8]) {
    use core::arch::aarch64::{
        vandq_u8, vdupq_n_u8, vld1q_u8, vorrq_u8, vqtbl1q_u8, vshrq_n_u8, vst1q_u8,
    };

    const LOW: [u8; 16] = [
        0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf,
    ];
    const HI: [u8; 16] = [
        0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70,
        0xf0,
    ];
    // SAFETY: `LOW` is a 16-byte constant array; `vld1q_u8` reads 16 bytes in bounds.
    let low_lut = unsafe { vld1q_u8(LOW.as_ptr()) };
    // SAFETY: `HI` is a 16-byte constant array; `vld1q_u8` reads 16 bytes in bounds.
    let hi_lut = unsafe { vld1q_u8(HI.as_ptr()) };
    let mask_0f = vdupq_n_u8(0x0f);
    let mut chunks = data.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; `vld1q_u8` reads 16 unaligned bytes in bounds.
        let v = unsafe { vld1q_u8(chunk.as_ptr()) };
        let lo = vandq_u8(v, mask_0f);
        let hi = vshrq_n_u8::<4>(v);
        let res = vorrq_u8(vqtbl1q_u8(hi_lut, lo), vqtbl1q_u8(low_lut, hi));
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; `vst1q_u8` stores 16 unaligned bytes in bounds.
        unsafe { vst1q_u8(chunk.as_mut_ptr(), res) };
    }
    scalar_reverse_bits(chunks.into_remainder());
}

/// Swap byte order of 16-bit elements in place (`TIFFSwabArrayOfShort`).
#[inline]
pub fn swab_u16(data: &mut [u16]) {
    swab_u16_with_level(data, SimdLevel::detect());
}

/// Swap byte order of 16-bit elements using an explicit [`SimdLevel`].
pub fn swab_u16_with_level(data: &mut [u16], level: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && data.len() >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `data` uniquely owns `data.len() * 2` bytes (`<= isize::MAX`).
            unsafe { avx2_swab_bytes(data.len() * 2, data.as_mut_ptr().cast::<u8>(), 2) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && data.len() >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `data` uniquely owns `data.len() * 2` bytes.
            unsafe { ssse3_swab_bytes(data.len() * 2, data.as_mut_ptr().cast::<u8>(), 2) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && data.len() >= 8
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
        unsafe { neon_swab_u16(data) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for v in data.iter_mut() {
        *v = v.swap_bytes();
    }
}

/// Swap byte order of 32-bit elements in place (`TIFFSwabArrayOfLong` / `Float`).
#[inline]
pub fn swab_u32(data: &mut [u32]) {
    swab_u32_with_level(data, SimdLevel::detect());
}

/// Swap byte order of 32-bit elements using an explicit [`SimdLevel`].
pub fn swab_u32_with_level(data: &mut [u32], level: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && data.len() >= 8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `data` uniquely owns `data.len() * 4` bytes (`<= isize::MAX`).
            unsafe { avx2_swab_bytes(data.len() * 4, data.as_mut_ptr().cast::<u8>(), 4) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && data.len() >= 4
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `data` uniquely owns `data.len() * 4` bytes.
            unsafe { ssse3_swab_bytes(data.len() * 4, data.as_mut_ptr().cast::<u8>(), 4) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && data.len() >= 4
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
        unsafe { neon_swab_u32(data) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for v in data.iter_mut() {
        *v = v.swap_bytes();
    }
}

/// Swap byte order of 64-bit elements in place (`TIFFSwabArrayOfLong8` / `Double`).
#[inline]
pub fn swab_u64(data: &mut [u64]) {
    swab_u64_with_level(data, SimdLevel::detect());
}

/// Swap byte order of 64-bit elements using an explicit [`SimdLevel`].
pub fn swab_u64_with_level(data: &mut [u64], level: SimdLevel) {
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && data.len() >= 4 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `data` uniquely owns `data.len() * 8` bytes (`<= isize::MAX`).
            unsafe { avx2_swab_bytes(data.len() * 8, data.as_mut_ptr().cast::<u8>(), 8) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && data.len() >= 2
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `data` uniquely owns `data.len() * 8` bytes.
            unsafe { ssse3_swab_bytes(data.len() * 8, data.as_mut_ptr().cast::<u8>(), 8) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && data.len() >= 2
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support checked immediately above; `data` is a uniquely borrowed mutable slice.
        unsafe { neon_swab_u64(data) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for v in data.iter_mut() {
        *v = v.swap_bytes();
    }
}

/// Swap byte order of 24-bit RGB/YUV triples in place (`TIFFSwabArrayOfTriples`).
pub fn swab_triples(data: &mut [u8]) {
    for triple in data.chunks_exact_mut(3) {
        triple.swap(0, 2);
    }
}

/// Swap byte order of unaligned 16-bit elements in a byte slice using the detected [`SimdLevel`].
#[inline]
pub fn swab_u16_bytes(data: &mut [u8]) {
    swab_u16_bytes_with_level(data, SimdLevel::detect());
}

/// Swap byte order of unaligned 16-bit elements in a byte slice using an explicit [`SimdLevel`].
pub fn swab_u16_bytes_with_level(data: &mut [u8], level: SimdLevel) {
    let n = data.len() & !1;
    if n == 0 {
        return;
    }
    let slice = &mut data[..n];
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `slice` uniquely owns `n` bytes (`n <= isize::MAX`, even).
            unsafe { avx2_swab_bytes(n, slice.as_mut_ptr(), 2) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `slice` uniquely owns `n` bytes.
            unsafe { ssse3_swab_bytes(n, slice.as_mut_ptr(), 2) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support checked immediately above; `slice` is uniquely borrowed.
        unsafe { neon_swab_u16_bytes(slice) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    let mut chunks8 = slice.chunks_exact_mut(8);
    for chunk in &mut chunks8 {
        let v = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let swapped = ((v & 0x00FF_00FF_00FF_00FF) << 8) | ((v & 0xFF00_FF00_FF00_FF00) >> 8);
        chunk.copy_from_slice(&swapped.to_ne_bytes());
    }
    for c in chunks8.into_remainder().chunks_exact_mut(2) {
        c.swap(0, 1);
    }
}

/// Swap byte order of unaligned 32-bit elements in a byte slice using the detected [`SimdLevel`].
#[inline]
pub fn swab_u32_bytes(data: &mut [u8]) {
    swab_u32_bytes_with_level(data, SimdLevel::detect());
}

/// Swap byte order of unaligned 32-bit elements in a byte slice using an explicit [`SimdLevel`].
pub fn swab_u32_bytes_with_level(data: &mut [u8], level: SimdLevel) {
    let n = data.len() & !3;
    if n == 0 {
        return;
    }
    let slice = &mut data[..n];
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `slice` uniquely owns `n` bytes (`n % 4 == 0`).
            unsafe { avx2_swab_bytes(n, slice.as_mut_ptr(), 4) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `slice` uniquely owns `n` bytes.
            unsafe { ssse3_swab_bytes(n, slice.as_mut_ptr(), 4) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support checked immediately above; `slice` is uniquely borrowed.
        unsafe { neon_swab_u32_bytes(slice) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for c in slice.chunks_exact_mut(4) {
        let v = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]).swap_bytes();
        c.copy_from_slice(&v.to_ne_bytes());
    }
}

/// Swap byte order of unaligned 64-bit elements in a byte slice using the detected [`SimdLevel`].
#[inline]
pub fn swab_u64_bytes(data: &mut [u8]) {
    swab_u64_bytes_with_level(data, SimdLevel::detect());
}

/// Swap byte order of unaligned 64-bit elements in a byte slice using an explicit [`SimdLevel`].
pub fn swab_u64_bytes_with_level(data: &mut [u8], level: SimdLevel) {
    let n = data.len() & !7;
    if n == 0 {
        return;
    }
    let slice = &mut data[..n];
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support checked above; `slice` uniquely owns `n` bytes (`n % 8 == 0`).
            unsafe { avx2_swab_bytes(n, slice.as_mut_ptr(), 8) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support checked above; `slice` uniquely owns `n` bytes.
            unsafe { ssse3_swab_bytes(n, slice.as_mut_ptr(), 8) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support checked immediately above; `slice` is uniquely borrowed.
        unsafe { neon_swab_u64_bytes(slice) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for c in slice.chunks_exact_mut(8) {
        let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).swap_bytes();
        c.copy_from_slice(&v.to_ne_bytes());
    }
}

/// Byte-swap `total_bytes` elements of width `elem_size` (2, 4, or 8) in place using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `ptr` must be valid for unaligned reads and non-aliased writes of `total_bytes` bytes (`<= isize::MAX`).
/// - `elem_size` must be `2`, `4`, or `8` and divide `total_bytes`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_swab_bytes(total_bytes: usize, ptr: *mut u8, elem_size: usize) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
    };

    let shuf = match elem_size {
        2 => _mm256_setr_epi8(
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11,
            10, 13, 12, 15, 14,
        ),
        4 => _mm256_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10,
            9, 8, 15, 14, 13, 12,
        ),
        _ => _mm256_setr_epi8(
            7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14,
            13, 12, 11, 10, 9, 8,
        ),
    };

    let mut off = 0usize;
    while off + 32 <= total_bytes {
        // SAFETY: `off + 32 <= total_bytes`, so `ptr.add(off)` stays within the caller-owned buffer.
        let p = unsafe { ptr.add(off) };
        // SAFETY: `p..p+32` is within `total_bytes`; unaligned 32-byte load is valid.
        let v = unsafe { _mm256_loadu_si256(p.cast::<__m256i>()) };
        // SAFETY: `p..p+32` is within `total_bytes` and non-aliased; unaligned 32-byte store is valid.
        unsafe { _mm256_storeu_si256(p.cast::<__m256i>(), _mm256_shuffle_epi8(v, shuf)) };
        off += 32;
    }
    if off + 16 <= total_bytes {
        use core::arch::x86_64::{
            __m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128, _mm256_castsi256_si128,
        };
        // SAFETY: `off + 16 <= total_bytes`, so `ptr.add(off)..ptr.add(off + 16)` is in bounds.
        let p = unsafe { ptr.add(off) };
        // SAFETY: `p..p+16` is within `total_bytes`; unaligned 16-byte load is valid.
        let v = unsafe { _mm_loadu_si128(p.cast::<__m128i>()) };
        let shuf128 = _mm256_castsi256_si128(shuf);
        // SAFETY: `p..p+16` is within `total_bytes` and non-aliased; unaligned 16-byte store is valid.
        unsafe { _mm_storeu_si128(p.cast::<__m128i>(), _mm_shuffle_epi8(v, shuf128)) };
        off += 16;
    }
    while off + elem_size <= total_bytes {
        // SAFETY: `off + elem_size <= total_bytes`, so `ptr.add(off)..ptr.add(off + elem_size)` is a valid non-aliased sub-slice.
        let slice = unsafe { core::slice::from_raw_parts_mut(ptr.add(off), elem_size) };
        slice.reverse();
        off += elem_size;
    }
}

/// Byte-swap `total_bytes` elements of width `elem_size` (2, 4, or 8) in place using SSSE3/SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` and `ssse3` target features.
/// - `ptr` must be valid for unaligned reads and non-aliased writes of `total_bytes` bytes (`<= isize::MAX`).
/// - `elem_size` must be `2`, `4`, or `8` and divide `total_bytes`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn ssse3_swab_bytes(total_bytes: usize, ptr: *mut u8, elem_size: usize) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
    };

    let shuf = match elem_size {
        2 => _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
        4 => _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12),
        _ => _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8),
    };

    let mut off = 0usize;
    while off + 16 <= total_bytes {
        // SAFETY: `off + 16 <= total_bytes`, so `ptr.add(off)` stays within the caller-owned buffer.
        let p = unsafe { ptr.add(off) };
        // SAFETY: `p..p+16` is within `total_bytes`; unaligned 16-byte load is valid.
        let v = unsafe { _mm_loadu_si128(p.cast::<__m128i>()) };
        // SAFETY: `p..p+16` is within `total_bytes` and non-aliased; unaligned 16-byte store is valid.
        unsafe { _mm_storeu_si128(p.cast::<__m128i>(), _mm_shuffle_epi8(v, shuf)) };
        off += 16;
    }
    while off + elem_size <= total_bytes {
        // SAFETY: `off + elem_size <= total_bytes`, so `ptr.add(off)..ptr.add(off + elem_size)` is a valid non-aliased sub-slice.
        let slice = unsafe { core::slice::from_raw_parts_mut(ptr.add(off), elem_size) };
        slice.reverse();
        off += elem_size;
    }
}

/// Byte-swap 16-bit elements of `data` in place using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u16(data: &mut [u16]) {
    use core::arch::aarch64::{
        vld1q_u16, vreinterpretq_u8_u16, vreinterpretq_u16_u8, vrev16q_u8, vst1q_u16,
    };
    let mut chunks = data.chunks_exact_mut(8);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `c.len() == 8` `u16`s (16 bytes); `vld1q_u16` reads in bounds.
        let v_u16 = unsafe { vld1q_u16(c.as_ptr()) };
        let v = vreinterpretq_u8_u16(v_u16);
        // SAFETY: `c` is a uniquely borrowed 8-`u16` mutable slice; `vst1q_u16` stores 16 bytes in bounds.
        unsafe { vst1q_u16(c.as_mut_ptr(), vreinterpretq_u16_u8(vrev16q_u8(v))) };
    }
    for v in chunks.into_remainder() {
        *v = v.swap_bytes();
    }
}

/// Byte-swap unaligned 16-bit elements in `data` using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u16_bytes(data: &mut [u8]) {
    use core::arch::aarch64::{vld1q_u8, vrev16q_u8, vst1q_u8};
    let mut chunks = data.chunks_exact_mut(16);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `c.len() == 16`; `vld1q_u8` reads 16 unaligned bytes in bounds.
        let v = unsafe { vld1q_u8(c.as_ptr()) };
        // SAFETY: `c` is uniquely borrowed; `vst1q_u8` stores 16 unaligned bytes in bounds.
        unsafe { vst1q_u8(c.as_mut_ptr(), vrev16q_u8(v)) };
    }
    for c in chunks.into_remainder().chunks_exact_mut(2) {
        c.swap(0, 1);
    }
}

/// Byte-swap unaligned 32-bit elements in `data` using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u32_bytes(data: &mut [u8]) {
    use core::arch::aarch64::{vld1q_u8, vrev32q_u8, vst1q_u8};
    let mut chunks = data.chunks_exact_mut(16);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `c.len() == 16`; `vld1q_u8` reads 16 unaligned bytes in bounds.
        let v = unsafe { vld1q_u8(c.as_ptr()) };
        // SAFETY: `c` is uniquely borrowed; `vst1q_u8` stores 16 unaligned bytes in bounds.
        unsafe { vst1q_u8(c.as_mut_ptr(), vrev32q_u8(v)) };
    }
    for c in chunks.into_remainder().chunks_exact_mut(4) {
        c.reverse();
    }
}

/// Byte-swap unaligned 64-bit elements in `data` using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u64_bytes(data: &mut [u8]) {
    use core::arch::aarch64::{vld1q_u8, vrev64q_u8, vst1q_u8};
    let mut chunks = data.chunks_exact_mut(16);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `c.len() == 16`; `vld1q_u8` reads 16 unaligned bytes in bounds.
        let v = unsafe { vld1q_u8(c.as_ptr()) };
        // SAFETY: `c` is uniquely borrowed; `vst1q_u8` stores 16 unaligned bytes in bounds.
        unsafe { vst1q_u8(c.as_mut_ptr(), vrev64q_u8(v)) };
    }
    for c in chunks.into_remainder().chunks_exact_mut(8) {
        c.reverse();
    }
}

/// Byte-swap 32-bit elements of `data` in place using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u32(data: &mut [u32]) {
    use core::arch::aarch64::{
        vld1q_u32, vreinterpretq_u8_u32, vreinterpretq_u32_u8, vrev32q_u8, vst1q_u32,
    };
    let mut chunks = data.chunks_exact_mut(4);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `c.len() == 4` `u32`s (16 bytes); `vld1q_u32` reads in bounds.
        let v_u32 = unsafe { vld1q_u32(c.as_ptr()) };
        let v = vreinterpretq_u8_u32(v_u32);
        // SAFETY: `c` is a uniquely borrowed 4-`u32` mutable slice; `vst1q_u32` stores 16 bytes in bounds.
        unsafe { vst1q_u32(c.as_mut_ptr(), vreinterpretq_u32_u8(vrev32q_u8(v))) };
    }
    for v in chunks.into_remainder() {
        *v = v.swap_bytes();
    }
}

/// Byte-swap 64-bit elements of `data` in place using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_swab_u64(data: &mut [u64]) {
    use core::arch::aarch64::{
        vld1q_u64, vreinterpretq_u8_u64, vreinterpretq_u64_u8, vrev64q_u8, vst1q_u64,
    };
    let mut chunks = data.chunks_exact_mut(2);
    for c in &mut chunks {
        // SAFETY: `chunks_exact_mut(2)` guarantees `c.len() == 2` `u64`s (16 bytes); `vld1q_u64` reads in bounds.
        let v_u64 = unsafe { vld1q_u64(c.as_ptr()) };
        let v = vreinterpretq_u8_u64(v_u64);
        // SAFETY: `c` is a uniquely borrowed 2-`u64` mutable slice; `vst1q_u64` stores 16 bytes in bounds.
        unsafe { vst1q_u64(c.as_mut_ptr(), vreinterpretq_u64_u8(vrev64q_u8(v))) };
    }
    for v in chunks.into_remainder() {
        *v = v.swap_bytes();
    }
}
