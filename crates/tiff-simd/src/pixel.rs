// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pixel format normalization, `1`-bit bitmap expansion, and `RGB24 -> ABGR` kernels.

use crate::SimdLevel;

/// Normalizes an array of `u16` samples into `u8` (`v >> 8`) using `level`.
#[inline]
pub fn normalize_u16_to_u8_slice(src: &[u16], dst: &mut [u8], level: SimdLevel) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified immediately above; `src[..n]` and `dst[..n]` are valid slices of length `n`.
            unsafe { avx2_normalize_u16_to_u8(&src[..n], &mut dst[..n]) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse2")
        {
            // SAFETY: `sse2` CPU support verified immediately above; `src[..n]` and `dst[..n]` are valid slices of length `n`.
            unsafe { sse2_normalize_u16_to_u8(&src[..n], &mut dst[..n]) };
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    scalar_normalize_u16_to_u8(&src[..n], &mut dst[..n]);
}

#[inline]
fn scalar_normalize_u16_to_u8(src: &[u16], dst: &mut [u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (s >> 8) as u8;
    }
}

/// Normalizes `src.len()` `u16` samples into `dst` (`v >> 8`) using `x86_64` AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2` and `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_normalize_u16_to_u8(src: &[u16], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm_packus_epi16, _mm_srli_epi16, _mm_storeu_si128,
        _mm256_loadu_si256, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_srli_epi16,
        _mm256_storeu_si256,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees two 16-`u16` (32-byte) loads and one 32-byte store are in bounds.
        unsafe {
            let v0 = _mm256_loadu_si256(s_ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(s_ptr.add(i + 16).cast::<__m256i>());
            let s0 = _mm256_srli_epi16(v0, 8);
            let s1 = _mm256_srli_epi16(v1, 8);
            let packed = _mm256_packus_epi16(s0, s1);
            let ordered = _mm256_permute4x64_epi64(packed, 0b11_01_10_00);
            _mm256_storeu_si256(d_ptr.add(i).cast::<__m256i>(), ordered);
        }
        i += 32;
    }
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees two 8-`u16` (16-byte) loads and one 16-byte store are in bounds.
        unsafe {
            let v0 = _mm_loadu_si128(s_ptr.add(i).cast::<__m128i>());
            let v1 = _mm_loadu_si128(s_ptr.add(i + 8).cast::<__m128i>());
            let s0 = _mm_srli_epi16(v0, 8);
            let s1 = _mm_srli_epi16(v1, 8);
            let packed = _mm_packus_epi16(s0, s1);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), packed);
        }
        i += 16;
    }
    scalar_normalize_u16_to_u8(&src[i..], &mut dst[i..]);
}

/// Normalizes `src.len()` `u16` samples into `dst` (`v >> 8`) using `x86_64` SSE2 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `sse2` and `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn sse2_normalize_u16_to_u8(src: &[u16], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_packus_epi16, _mm_srli_epi16, _mm_storeu_si128,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees two 8-`u16` (16-byte) loads and one 16-byte store are in bounds.
        unsafe {
            let v0 = _mm_loadu_si128(s_ptr.add(i).cast::<__m128i>());
            let v1 = _mm_loadu_si128(s_ptr.add(i + 8).cast::<__m128i>());
            let s0 = _mm_srli_epi16(v0, 8);
            let s1 = _mm_srli_epi16(v1, 8);
            let packed = _mm_packus_epi16(s0, s1);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), packed);
        }
        i += 16;
    }
    scalar_normalize_u16_to_u8(&src[i..], &mut dst[i..]);
}

/// Normalizes an array of `u32` samples into `u8` (`v >> 24`) using `level`.
#[inline]
pub fn normalize_u32_to_u8_slice(src: &[u32], dst: &mut [u8], level: SimdLevel) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified immediately above; `src[..n]` and `dst[..n]` are valid slices of length `n`.
            unsafe { avx2_normalize_u32_to_u8(&src[..n], &mut dst[..n]) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 4
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified immediately above; `src[..n]` and `dst[..n]` are valid slices of length `n`.
            unsafe { sse41_normalize_u32_to_u8(&src[..n], &mut dst[..n]) };
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    scalar_normalize_u32_to_u8(&src[..n], &mut dst[..n]);
}

#[inline]
fn scalar_normalize_u32_to_u8(src: &[u32], dst: &mut [u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (s >> 24) as u8;
    }
}

/// Normalizes `src.len()` `u32` samples into `dst` (`v >> 24`) using `x86_64` AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2` and `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_normalize_u32_to_u8(src: &[u32], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm_packus_epi16, _mm_packus_epi32, _mm_srli_epi32,
        _mm_storeu_si128, _mm256_loadu_si256, _mm256_packus_epi16, _mm256_packus_epi32,
        _mm256_permutevar8x32_epi32, _mm256_setr_epi32, _mm256_srli_epi32, _mm256_storeu_si256,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees four 8-`u32` (32-byte) loads and one 32-byte store are in bounds.
        unsafe {
            let s0 = _mm256_srli_epi32(_mm256_loadu_si256(s_ptr.add(i).cast::<__m256i>()), 24);
            let s1 = _mm256_srli_epi32(_mm256_loadu_si256(s_ptr.add(i + 8).cast::<__m256i>()), 24);
            let s2 = _mm256_srli_epi32(_mm256_loadu_si256(s_ptr.add(i + 16).cast::<__m256i>()), 24);
            let s3 = _mm256_srli_epi32(_mm256_loadu_si256(s_ptr.add(i + 24).cast::<__m256i>()), 24);
            let p01 = _mm256_packus_epi32(s0, s1);
            let p23 = _mm256_packus_epi32(s2, s3);
            let bytes = _mm256_packus_epi16(p01, p23);
            let ordered = _mm256_permutevar8x32_epi32(bytes, perm);
            _mm256_storeu_si256(d_ptr.add(i).cast::<__m256i>(), ordered);
        }
        i += 32;
    }
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees four 4-`u32` (16-byte) loads and one 16-byte store are in bounds.
        unsafe {
            let s0 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i).cast::<__m128i>()), 24);
            let s1 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 4).cast::<__m128i>()), 24);
            let s2 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 8).cast::<__m128i>()), 24);
            let s3 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 12).cast::<__m128i>()), 24);
            let p01 = _mm_packus_epi32(s0, s1);
            let p23 = _mm_packus_epi32(s2, s3);
            let bytes = _mm_packus_epi16(p01, p23);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), bytes);
        }
        i += 16;
    }
    scalar_normalize_u32_to_u8(&src[i..], &mut dst[i..]);
}

/// Normalizes `src.len()` `u32` samples into `dst` (`v >> 24`) using `x86_64` SSE4.1/SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `sse4.1` and `ssse3`, and `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_normalize_u32_to_u8(src: &[u32], dst: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_packus_epi16, _mm_packus_epi32,
        _mm_setr_epi8, _mm_shuffle_epi8, _mm_srli_epi32, _mm_storeu_si128,
    };
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees four 4-`u32` (16-byte) loads and one 16-byte store are in bounds.
        unsafe {
            let s0 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i).cast::<__m128i>()), 24);
            let s1 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 4).cast::<__m128i>()), 24);
            let s2 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 8).cast::<__m128i>()), 24);
            let s3 = _mm_srli_epi32(_mm_loadu_si128(s_ptr.add(i + 12).cast::<__m128i>()), 24);
            let p01 = _mm_packus_epi32(s0, s1);
            let p23 = _mm_packus_epi32(s2, s3);
            let bytes = _mm_packus_epi16(p01, p23);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), bytes);
        }
        i += 16;
    }
    let shuf_top_byte = _mm_setr_epi8(3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees one 4-`u32` (16-byte) load and one 4-byte unaligned store are in bounds.
        unsafe {
            let v = _mm_loadu_si128(s_ptr.add(i).cast::<__m128i>());
            let packed = _mm_shuffle_epi8(v, shuf_top_byte);
            d_ptr
                .add(i)
                .cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(packed) as u32);
        }
        i += 4;
    }
    scalar_normalize_u32_to_u8(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
static CACHED_AVX2_PIXEL: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_cached() -> bool {
    use core::sync::atomic::Ordering;
    let cached = CACHED_AVX2_PIXEL.load(Ordering::Relaxed);
    if cached != 0 {
        return cached == 2;
    }
    detect_avx2_slow()
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn detect_avx2_slow() -> bool {
    use core::sync::atomic::Ordering;
    let ok = std::is_x86_feature_detected!("avx2");
    CACHED_AVX2_PIXEL.store(u8::from(ok) + 1, Ordering::Relaxed);
    ok
}

#[repr(C, align(64))]
struct Gray1AbgrLut([[u32; 8]; 256]);

const GRAY1_TO_ABGR_LUT: Gray1AbgrLut = {
    let mut table = [[0u32; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            let on = ((b >> (7 - bit)) & 1) != 0;
            table[b][bit] = if on { 0xFFFF_FFFF } else { 0xFF00_0000 };
            bit += 1;
        }
        b += 1;
    }
    Gray1AbgrLut(table)
};

/// Expands `width` packed MSB-first `1`-bit samples from `src` into packed `ABGR` `u32` pixels.
///
/// When `invert == false` (`MinIsBlack`), bit `0 -> 0xFF00_0000` and bit `1 -> 0xFFFF_FFFF`.
/// When `invert == true` (`MinIsWhite`), bit `0 -> 0xFFFF_FFFF` and bit `1 -> 0xFF00_0000`.
#[inline]
pub fn expand_gray1_to_abgr_row(
    src: &[u8],
    dst: &mut [u32],
    width: usize,
    invert: bool,
    level: SimdLevel,
) {
    let count = width.min(dst.len()).min(src.len().saturating_mul(8));
    if count == 0 {
        return;
    }
    let full_bytes = count / 8;
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && full_bytes >= 4 && has_avx2_cached() {
            // SAFETY: `avx2` CPU support verified via `has_avx2_cached()`, `full_bytes == count / 8`,
            // `src` covers `count.div_ceil(8)` bytes, and `dst` covers `count` `u32`s.
            unsafe { avx2_expand_gray1_to_abgr(src, dst, count, full_bytes, invert) };
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    lut_expand_gray1_to_abgr(src, dst, count, full_bytes, invert);
}

#[inline]
fn lut_expand_gray1_to_abgr(
    src: &[u8],
    dst: &mut [u32],
    count: usize,
    full_bytes: usize,
    invert: bool,
) {
    let inv_mask = if invert { 0xFFu8 } else { 0x00u8 };
    let lut = &GRAY1_TO_ABGR_LUT.0;
    let (dst_chunks, _) = dst[..full_bytes * 8].as_chunks_mut::<8>();
    for (dst_chunk, &b) in dst_chunks.iter_mut().zip(&src[..full_bytes]) {
        *dst_chunk = lut[usize::from(b ^ inv_mask)];
    }
    let rem = count - full_bytes * 8;
    if rem > 0 {
        let b = src[full_bytes] ^ inv_mask;
        dst[full_bytes * 8..count].copy_from_slice(&lut[usize::from(b)][..rem]);
    }
}

/// Expands packed `1`-bit pixels into packed `ABGR` `u32` using `x86_64` AVX2 bitmask expansion
/// (8 packed bytes / 64 pixels per iteration) with LUT fallback for `< 4`-byte tails.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2`, `full_bytes == count / 8`,
/// `src.len() >= count.div_ceil(8)`, and `dst.len() >= count`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_expand_gray1_to_abgr(
    src: &[u8],
    dst: &mut [u32],
    count: usize,
    full_bytes: usize,
    invert: bool,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi32, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_storeu_si256,
    };
    let inv_u64 = if invert { u64::MAX } else { 0u64 };
    let alpha = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let mask0 = _mm256_setr_epi32(0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01);
    let mask1 = _mm256_setr_epi32(
        0x8000, 0x4000, 0x2000, 0x1000, 0x0800, 0x0400, 0x0200, 0x0100,
    );
    let mask2 = _mm256_setr_epi32(
        0x0080_0000,
        0x0040_0000,
        0x0020_0000,
        0x0010_0000,
        0x0008_0000,
        0x0004_0000,
        0x0002_0000,
        0x0001_0000,
    );
    let mask3 = _mm256_setr_epi32(
        0x8000_0000u32 as i32,
        0x4000_0000,
        0x2000_0000,
        0x1000_0000,
        0x0800_0000,
        0x0400_0000,
        0x0200_0000,
        0x0100_0000,
    );
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut bi = 0usize;
    while bi + 8 <= full_bytes {
        // SAFETY: `bi + 8 <= full_bytes` guarantees 8 `src` bytes and 64 `dst` `u32`s (`8 * 32` bytes) are in bounds.
        let q = unsafe { s_ptr.add(bi).cast::<u64>().read_unaligned() } ^ inv_u64;
        let vw0 = _mm256_set1_epi32((q as u32) as i32);
        let vw1 = _mm256_set1_epi32(((q >> 32) as u32) as i32);
        let o0 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw0, mask0), mask0),
            alpha,
        );
        let o1 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw0, mask1), mask1),
            alpha,
        );
        let o2 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw0, mask2), mask2),
            alpha,
        );
        let o3 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw0, mask3), mask3),
            alpha,
        );
        let o4 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw1, mask0), mask0),
            alpha,
        );
        let o5 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw1, mask1), mask1),
            alpha,
        );
        let o6 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw1, mask2), mask2),
            alpha,
        );
        let o7 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw1, mask3), mask3),
            alpha,
        );
        // SAFETY: `bi * 8 + 64 <= full_bytes * 8 <= dst.len()`; all eight unaligned 32-byte stores are in bounds.
        unsafe {
            let base = d_ptr.add(bi * 8);
            _mm256_storeu_si256(base.cast::<__m256i>(), o0);
            _mm256_storeu_si256(base.add(8).cast::<__m256i>(), o1);
            _mm256_storeu_si256(base.add(16).cast::<__m256i>(), o2);
            _mm256_storeu_si256(base.add(24).cast::<__m256i>(), o3);
            _mm256_storeu_si256(base.add(32).cast::<__m256i>(), o4);
            _mm256_storeu_si256(base.add(40).cast::<__m256i>(), o5);
            _mm256_storeu_si256(base.add(48).cast::<__m256i>(), o6);
            _mm256_storeu_si256(base.add(56).cast::<__m256i>(), o7);
        }
        bi += 8;
    }
    let inv_u32 = inv_u64 as u32;
    while bi + 4 <= full_bytes {
        // SAFETY: `bi + 4 <= full_bytes` guarantees 4 `src` bytes and 32 `dst` `u32`s (`4 * 32` bytes) are in bounds.
        let raw = unsafe { s_ptr.add(bi).cast::<u32>().read_unaligned() } ^ inv_u32;
        let vw = _mm256_set1_epi32(raw as i32);
        let o0 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw, mask0), mask0),
            alpha,
        );
        let o1 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw, mask1), mask1),
            alpha,
        );
        let o2 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw, mask2), mask2),
            alpha,
        );
        let o3 = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_and_si256(vw, mask3), mask3),
            alpha,
        );
        // SAFETY: `bi * 8 + 32 <= full_bytes * 8 <= dst.len()`; all four unaligned 32-byte stores are in bounds.
        unsafe {
            let base = d_ptr.add(bi * 8);
            _mm256_storeu_si256(base.cast::<__m256i>(), o0);
            _mm256_storeu_si256(base.add(8).cast::<__m256i>(), o1);
            _mm256_storeu_si256(base.add(16).cast::<__m256i>(), o2);
            _mm256_storeu_si256(base.add(24).cast::<__m256i>(), o3);
        }
        bi += 4;
    }
    lut_expand_gray1_to_abgr(
        &src[bi..],
        &mut dst[bi * 8..],
        count - bi * 8,
        full_bytes - bi,
        invert,
    );
}

/// Packs `width` `RGB24` (`[r, g, b]`) pixels from `src` into packed `ABGR` `u32` (`0xFF000000 | (b << 16) | (g << 8) | r`).
#[inline]
pub fn pack_rgb24_to_abgr_row(src: &[u8], dst: &mut [u32], width: usize, level: SimdLevel) {
    let count = width.min(dst.len()).min(src.len() / 3);
    if count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified immediately above; `src` has at least `count * 3` bytes and `dst` has at least `count` `u32`s.
            unsafe { avx2_pack_rgb24_to_abgr(&src[..count * 3], &mut dst[..count]) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 6
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified immediately above; `src` has at least `count * 3` bytes and `dst` has at least `count` `u32`s.
            unsafe { ssse3_pack_rgb24_to_abgr(&src[..count * 3], &mut dst[..count]) };
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    scalar_pack_rgb24_to_abgr(&src[..count * 3], &mut dst[..count]);
}

#[inline]
fn scalar_pack_rgb24_to_abgr(src: &[u8], dst: &mut [u32]) {
    for (out, chunk) in dst.iter_mut().zip(src.chunks_exact(3)) {
        *out = 0xFF00_0000u32
            | (u32::from(chunk[2]) << 16)
            | (u32::from(chunk[1]) << 8)
            | u32::from(chunk[0]);
    }
}

/// Packs `RGB24` pixels into packed `ABGR` `u32` using `x86_64` AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `avx2` and `src.len() == dst.len() * 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_pack_rgb24_to_abgr(src: &[u8], dst: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8,
        _mm_shuffle_epi8, _mm_storeu_si128, _mm256_castsi128_si256, _mm256_inserti128_si256,
        _mm256_or_si256, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_storeu_si256,
    };
    let count = dst.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let shuf0 = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8,
        -1, 9, 10, 11, -1,
    );
    let shuf_0_and_4 = _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12,
        -1, 13, 14, 15, -1,
    );
    let alpha256 = _mm256_set1_epi32(0xFF00_0000u32 as i32);
    let mut i = 0usize;
    while i + 16 <= count {
        // SAFETY: `i + 16 <= count` guarantees `i * 3 + 48 <= src.len()` and `i + 16 <= dst.len()`;
        // the loads at `+0`, `+12`, `+24`, `+32` stay strictly within `0..48` bytes.
        unsafe {
            let p = s_ptr.add(i * 3);
            let lo0 = _mm_loadu_si128(p.cast::<__m128i>());
            let hi0 = _mm_loadu_si128(p.add(12).cast::<__m128i>());
            let v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0), hi0, 1);
            let out0 = _mm256_or_si256(_mm256_shuffle_epi8(v0, shuf0), alpha256);

            let lo1 = _mm_loadu_si128(p.add(24).cast::<__m128i>());
            let hi1 = _mm_loadu_si128(p.add(32).cast::<__m128i>());
            let v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
            let out1 = _mm256_or_si256(_mm256_shuffle_epi8(v1, shuf_0_and_4), alpha256);

            _mm256_storeu_si256(d_ptr.add(i).cast::<__m256i>(), out0);
            _mm256_storeu_si256(d_ptr.add(i + 8).cast::<__m256i>(), out1);
        }
        i += 16;
    }
    let shuf128 = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let alpha128 = _mm_set1_epi32(0xFF00_0000u32 as i32);
    while i + 6 <= count {
        // SAFETY: `i + 6 <= count` ensures `i * 3 + 16 <= (i + 6) * 3 <= src.len()` and `i + 4 <= dst.len()`.
        unsafe {
            let c = _mm_loadu_si128(s_ptr.add(i * 3).cast::<__m128i>());
            let out = _mm_or_si128(_mm_shuffle_epi8(c, shuf128), alpha128);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), out);
        }
        i += 4;
    }
    scalar_pack_rgb24_to_abgr(&src[i * 3..], &mut dst[i..]);
}

/// Packs `RGB24` pixels into packed `ABGR` `u32` using `x86_64` SSE4.1/SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the current CPU supports `sse4.1` and `ssse3`, and `src.len() == dst.len() * 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn ssse3_pack_rgb24_to_abgr(src: &[u8], dst: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, _mm_alignr_epi8, _mm_loadu_si128, _mm_or_si128, _mm_set1_epi32, _mm_setr_epi8,
        _mm_shuffle_epi8, _mm_storeu_si128,
    };
    let count = dst.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let shuf0 = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let shuf3 = _mm_setr_epi8(4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1);
    let alpha = _mm_set1_epi32(0xFF00_0000u32 as i32);
    let mut i = 0usize;
    while i + 16 <= count {
        // SAFETY: `i + 16 <= count` guarantees `i * 3 + 48 <= src.len()` (three exact 16-byte loads)
        // and `i + 16 <= dst.len()` (four 16-byte stores).
        unsafe {
            let p = s_ptr.add(i * 3);
            let c0 = _mm_loadu_si128(p.cast::<__m128i>());
            let c1 = _mm_loadu_si128(p.add(16).cast::<__m128i>());
            let c2 = _mm_loadu_si128(p.add(32).cast::<__m128i>());

            let p0 = _mm_or_si128(_mm_shuffle_epi8(c0, shuf0), alpha);
            let t1 = _mm_alignr_epi8::<12>(c1, c0);
            let p1 = _mm_or_si128(_mm_shuffle_epi8(t1, shuf0), alpha);
            let t2 = _mm_alignr_epi8::<8>(c2, c1);
            let p2 = _mm_or_si128(_mm_shuffle_epi8(t2, shuf0), alpha);
            let p3 = _mm_or_si128(_mm_shuffle_epi8(c2, shuf3), alpha);

            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), p0);
            _mm_storeu_si128(d_ptr.add(i + 4).cast::<__m128i>(), p1);
            _mm_storeu_si128(d_ptr.add(i + 8).cast::<__m128i>(), p2);
            _mm_storeu_si128(d_ptr.add(i + 12).cast::<__m128i>(), p3);
        }
        i += 16;
    }
    while i + 6 <= count {
        // SAFETY: `i + 6 <= count` ensures `i * 3 + 16 <= (i + 6) * 3 <= src.len()` and `i + 4 <= dst.len()`.
        unsafe {
            let c = _mm_loadu_si128(s_ptr.add(i * 3).cast::<__m128i>());
            let out = _mm_or_si128(_mm_shuffle_epi8(c, shuf0), alpha);
            _mm_storeu_si128(d_ptr.add(i).cast::<__m128i>(), out);
        }
        i += 4;
    }
    scalar_pack_rgb24_to_abgr(&src[i * 3..], &mut dst[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVELS: [SimdLevel; 4] = [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ];

    #[test]
    fn normalize_u16_to_u8_matches_scalar_across_levels_and_lengths() {
        for &len in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 131] {
            let src: Vec<u16> = (0..len)
                .map(|i| ((i * 1031 + 0x5A3C) & 0xFFFF) as u16)
                .collect();
            let mut expected = vec![0xAAu8; len];
            normalize_u16_to_u8_slice(&src, &mut expected, SimdLevel::Scalar);
            for (i, &v) in src.iter().enumerate() {
                assert_eq!(expected[i], (v >> 8) as u8);
            }
            for level in LEVELS {
                let mut dst = vec![0x55u8; len + 3];
                let out_len = len.min(dst.len());
                normalize_u16_to_u8_slice(&src, &mut dst[..len], level);
                assert_eq!(
                    &dst[..out_len],
                    &expected[..out_len],
                    "len={len} level={level:?}"
                );
                assert_eq!(&dst[len..], &[0x55, 0x55, 0x55]);
            }
        }
        // Unequal src/dst lengths clamp to min(src.len(), dst.len()).
        let mut short_dst = [0u8; 3];
        normalize_u16_to_u8_slice(
            &[0x1200, 0x3400, 0x5600, 0x7800, 0x9A00],
            &mut short_dst,
            SimdLevel::Avx2,
        );
        assert_eq!(short_dst, [0x12, 0x34, 0x56]);
    }

    #[test]
    fn normalize_u32_to_u8_matches_scalar_across_levels_and_lengths() {
        for &len in &[0usize, 1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 48, 51, 64, 99] {
            let src: Vec<u32> = (0..len)
                .map(|i| {
                    (i as u32)
                        .wrapping_mul(0x0103_070B)
                        .wrapping_add(0x8040_2010)
                })
                .collect();
            let mut expected = vec![0xAAu8; len];
            normalize_u32_to_u8_slice(&src, &mut expected, SimdLevel::Scalar);
            for (i, &v) in src.iter().enumerate() {
                assert_eq!(expected[i], (v >> 24) as u8);
            }
            for level in LEVELS {
                let mut dst = vec![0x77u8; len + 2];
                normalize_u32_to_u8_slice(&src, &mut dst[..len], level);
                assert_eq!(&dst[..len], &expected[..], "len={len} level={level:?}");
                assert_eq!(&dst[len..], &[0x77, 0x77]);
            }
        }
        let mut short_dst = [0u8; 2];
        normalize_u32_to_u8_slice(
            &[0x1100_0000, 0x2200_0000, 0x3300_0000],
            &mut short_dst,
            SimdLevel::Avx2,
        );
        assert_eq!(short_dst, [0x11, 0x22]);
    }

    #[test]
    fn expand_gray1_to_abgr_matches_scalar_across_levels_and_inverts() {
        for &width in &[
            0usize, 1, 5, 7, 8, 9, 15, 16, 24, 31, 32, 33, 39, 64, 71, 103, 115, 133,
        ] {
            let src_len = width.div_ceil(8).max(1);
            let src: Vec<u8> = (0..src_len)
                .map(|i| ((i * 97 + 0x5A) & 0xFF) as u8)
                .collect();
            for &invert in &[false, true] {
                let mut expected = vec![0u32; width];
                expand_gray1_to_abgr_row(&src, &mut expected, width, invert, SimdLevel::Scalar);
                for level in LEVELS {
                    let mut dst = vec![0xDEAD_BEEFu32; width + 2];
                    expand_gray1_to_abgr_row(&src, &mut dst[..width], width, invert, level);
                    assert_eq!(
                        &dst[..width],
                        &expected[..],
                        "width={width} invert={invert} level={level:?}"
                    );
                    assert_eq!(&dst[width..], &[0xDEAD_BEEF, 0xDEAD_BEEF]);
                }
            }
        }
        // Short src / dst clamping.
        let mut out = [0u32; 4];
        expand_gray1_to_abgr_row(&[0xA5, 0xFF], &mut out, 100, false, SimdLevel::Avx2);
        assert_eq!(out, [0xFFFF_FFFF, 0xFF00_0000, 0xFFFF_FFFF, 0xFF00_0000]);
        let mut big_out = [0u32; 16];
        expand_gray1_to_abgr_row(&[0x81], &mut big_out, 16, true, SimdLevel::Avx2);
        assert_eq!(big_out[0], 0xFF00_0000);
        assert_eq!(big_out[1], 0xFFFF_FFFF);
        assert_eq!(big_out[7], 0xFF00_0000);
        assert_eq!(big_out[8], 0);
    }

    #[test]
    fn pack_rgb24_to_abgr_matches_scalar_across_levels_and_lengths() {
        for &width in &[
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 21, 31, 32, 33, 64, 79,
        ] {
            let src: Vec<u8> = (0..width * 3)
                .map(|i| ((i * 53 + 17) & 0xFF) as u8)
                .collect();
            let mut expected = vec![0u32; width];
            pack_rgb24_to_abgr_row(&src, &mut expected, width, SimdLevel::Scalar);
            for (i, px) in expected.iter().enumerate() {
                assert_eq!(
                    *px,
                    0xFF00_0000u32
                        | (u32::from(src[i * 3 + 2]) << 16)
                        | (u32::from(src[i * 3 + 1]) << 8)
                        | u32::from(src[i * 3])
                );
            }
            for level in LEVELS {
                let mut dst = vec![0xCAFE_BABEu32; width + 2];
                pack_rgb24_to_abgr_row(&src, &mut dst[..width], width, level);
                assert_eq!(
                    &dst[..width],
                    &expected[..],
                    "width={width} level={level:?}"
                );
                assert_eq!(&dst[width..], &[0xCAFE_BABE, 0xCAFE_BABE]);
            }
        }
        // Short src clamping (e.g. 5 bytes -> 1 pixel).
        let mut out = [0u32; 4];
        pack_rgb24_to_abgr_row(&[10, 20, 30, 40, 50], &mut out, 4, SimdLevel::Avx2);
        assert_eq!(out[0], 0xFF1E_140A);
        assert_eq!(out[1], 0);
    }
}
