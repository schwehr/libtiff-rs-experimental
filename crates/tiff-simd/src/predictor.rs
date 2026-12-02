// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Horizontal differencing (`Predictor = 2`) and Adobe Tech Note 3 floating-point
//! byte-plane transposition + differencing (`Predictor = 3`) kernels.

use crate::SimdLevel;

/// Apply horizontal differencing encode (`Predictor = 2`) to an 8-bit sample row.
#[inline]
pub fn encode_horizontal_u8(row: &mut [u8], stride: usize) {
    encode_horizontal_u8_with_level(row, stride, SimdLevel::detect());
}

/// Apply horizontal differencing encode (`Predictor = 2`) using an explicit [`SimdLevel`].
pub fn encode_horizontal_u8_with_level(row: &mut [u8], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && row.len() - stride >= 32
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: `avx2` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { avx2_encode_horizontal_u8(row, stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && row.len() - stride >= 16
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { sse41_encode_horizontal_u8(row, stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && row.len() - stride >= 16
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support verified above; `stride > 0` and `row.len() > stride`.
        unsafe { neon_encode_horizontal_u8(row, stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 8-bit samples using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_encode_horizontal_u8(row: &mut [u8], stride: usize) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi8};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 32 {
        let start = end - 32;
        // Load both `row[start..]` and `row[start - stride..]` before storing `start..`
        // so strictly left-shifted reads never observe overwritten values.
        // SAFETY: `start + 32 == end <= row.len()`; unaligned 32-byte load is in bounds.
        let cur = unsafe { _mm256_loadu_si256(ptr.add(start).cast::<__m256i>()) };
        // SAFETY: `end >= stride + 32` ensures `start >= stride`, so `start - stride..start - stride + 32` is in bounds of `row`.
        let prev = unsafe { _mm256_loadu_si256(ptr.add(start - stride).cast::<__m256i>()) };
        // SAFETY: `row[start..start + 32]` is uniquely borrowed and in bounds; both inputs were already loaded into registers.
        unsafe {
            _mm256_storeu_si256(ptr.add(start).cast::<__m256i>(), _mm256_sub_epi8(cur, prev));
        };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 8-bit samples using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_encode_horizontal_u8(row: &mut [u8], stride: usize) {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_sub_epi8};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 16 {
        let start = end - 16;
        // SAFETY: `start + 16 == end <= row.len()`; unaligned 16-byte load is in bounds.
        let cur = unsafe { _mm_loadu_si128(ptr.add(start).cast::<__m128i>()) };
        // SAFETY: `end >= stride + 16` ensures `start >= stride`, so `start - stride..start - stride + 16` is in bounds of `row`.
        let prev = unsafe { _mm_loadu_si128(ptr.add(start - stride).cast::<__m128i>()) };
        // SAFETY: `row[start..start + 16]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { _mm_storeu_si128(ptr.add(start).cast::<__m128i>(), _mm_sub_epi8(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 8-bit samples using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_encode_horizontal_u8(row: &mut [u8], stride: usize) {
    use core::arch::aarch64::{vld1q_u8, vst1q_u8, vsubq_u8};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 16 {
        let start = end - 16;
        // SAFETY: `start + 16 == end <= row.len()`; unaligned 16-byte NEON load is in bounds.
        let cur = unsafe { vld1q_u8(ptr.add(start)) };
        // SAFETY: `end >= stride + 16` ensures `start >= stride`, so `start - stride..start - stride + 16` is in bounds of `row`.
        let prev = unsafe { vld1q_u8(ptr.add(start - stride)) };
        // SAFETY: `row[start..start + 16]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { vst1q_u8(ptr.add(start), vsubq_u8(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Undo horizontal differencing decode (`Predictor = 2`) on an 8-bit sample row.
#[inline]
pub fn decode_horizontal_u8(row: &mut [u8], stride: usize) {
    decode_horizontal_u8_with_level(row, stride, SimdLevel::detect());
}

/// Undo horizontal differencing decode (`Predictor = 2`) using an explicit [`SimdLevel`].
pub fn decode_horizontal_u8_with_level(row: &mut [u8], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        match stride {
            1 if row.len() >= 16 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 16` holds.
                unsafe { sse_prefix_sum_u8_s1(row) };
                return;
            }
            2 if row.len() >= 16 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 16` holds.
                unsafe { sse_prefix_sum_u8_s2(row) };
                return;
            }
            3 if row.len() >= 16 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 16` holds.
                unsafe { sse_prefix_sum_u8_s3(row) };
                return;
            }
            4 if row.len() >= 16 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 16` holds.
                unsafe { sse_prefix_sum_u8_s4(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && row.len() >= 16
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        match stride {
            1 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 16` holds.
                unsafe { neon_prefix_sum_u8_s1(row) };
                return;
            }
            2 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 16` holds.
                unsafe { neon_prefix_sum_u8_s2(row) };
                return;
            }
            4 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 16` holds.
                unsafe { neon_prefix_sum_u8_s4(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    match stride {
        2 => {
            let (head, rest) = row.split_at_mut(2);
            let [mut a0, mut a1] = [head[0], head[1]];
            let mut chunks = rest.chunks_exact_mut(2);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                p[0] = a0;
                p[1] = a1;
            }
            let rem = chunks.into_remainder();
            if let Some(last) = rem.first_mut() {
                *last = a0.wrapping_add(*last);
            }
        }
        3 => {
            let (head, rest) = row.split_at_mut(3);
            let [mut a0, mut a1, mut a2] = [head[0], head[1], head[2]];
            let mut chunks = rest.chunks_exact_mut(3);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
            }
            let acc = [a0, a1, a2];
            for (k, b) in chunks.into_remainder().iter_mut().enumerate() {
                *b = acc[k].wrapping_add(*b);
            }
        }
        4 => {
            let (head, rest) = row.split_at_mut(4);
            let [mut a0, mut a1, mut a2, mut a3] = [head[0], head[1], head[2], head[3]];
            let mut chunks = rest.chunks_exact_mut(4);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                a3 = a3.wrapping_add(p[3]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
                p[3] = a3;
            }
            let acc = [a0, a1, a2, a3];
            for (k, b) in chunks.into_remainder().iter_mut().enumerate() {
                *b = acc[k].wrapping_add(*b);
            }
        }
        _ => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
        }
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `1` using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u8_s1(row: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi8, _mm_extract_epi8, _mm_loadu_si128, _mm_set1_epi8, _mm_setzero_si128,
        _mm_shuffle_epi8, _mm_slli_si128, _mm_storeu_si128,
    };

    let mut carry = _mm_setzero_si128();
    let idx15 = _mm_set1_epi8(15);
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi8(x, _mm_slli_si128(x, 1));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 2));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi8(x, idx15);
    }
    let mut prev = _mm_extract_epi8(carry, 0) as u8;
    for b in chunks.into_remainder() {
        *b = b.wrapping_add(prev);
        prev = *b;
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `2` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `row.len() >= 16` (or at least `2` if no 16-byte chunks run) so the remainder loop's `i - 2` index never underflows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u8_s2(row: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi8, _mm_loadu_si128, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8,
        _mm_slli_si128, _mm_storeu_si128,
    };

    let mut carry = _mm_setzero_si128();
    let bcast = _mm_setr_epi8(
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    );
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi8(x, _mm_slli_si128(x, 2));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi8(x, bcast);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `3` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `row.len() >= 16` so at least one 12-byte chunk executes and `i - 3` never underflows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u8_s3(row: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi8, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_si128,
        _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_si128,
    };

    let mut carry = _mm_setzero_si128();
    let bcast = _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 9);
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut off = 0usize;
    while off + 16 <= len {
        // SAFETY: `off + 16 <= len`, so `ptr.add(off)..ptr.add(off + 16)` is in bounds.
        let mut x = unsafe { _mm_loadu_si128(ptr.add(off).cast::<__m128i>()) };
        x = _mm_add_epi8(x, _mm_slli_si128(x, 3));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 6));
        x = _mm_add_epi8(x, carry);
        let lo = _mm_cvtsi128_si64(x) as u64;
        let hi = _mm_extract_epi32(x, 2) as u32;
        // SAFETY: `off + 12 <= len` and `row` is uniquely borrowed; unaligned 8+4 byte stores are in bounds.
        unsafe {
            ptr.add(off).cast::<u64>().write_unaligned(lo);
            ptr.add(off + 8).cast::<u32>().write_unaligned(hi);
        }
        carry = _mm_shuffle_epi8(x, bcast);
        off += 12;
    }
    for i in off..len {
        row[i] = row[i].wrapping_add(row[i - 3]);
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `4` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `row.len() >= 16` so `rem_start >= 16` and the remainder loop's `i - 4` index never underflows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u8_s4(row: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi8, _mm_loadu_si128, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_slli_si128, _mm_storeu_si128,
    };

    let mut carry = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi32(x, 0xFF);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start..total_len {
        row[i] = row[i].wrapping_add(row[i - 4]);
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `1` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u8_s1(row: &mut [u8]) {
    use core::arch::aarch64::{
        vaddq_u8, vdupq_laneq_u8, vdupq_n_u8, vextq_u8, vgetq_lane_u8, vld1q_u8, vst1q_u8,
    };

    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; `vld1q_u8` reads 16 bytes in bounds.
        let mut x = unsafe { vld1q_u8(chunk.as_ptr()) };
        x = vaddq_u8(x, vextq_u8::<15>(zero, x));
        x = vaddq_u8(x, vextq_u8::<14>(zero, x));
        x = vaddq_u8(x, vextq_u8::<12>(zero, x));
        x = vaddq_u8(x, vextq_u8::<8>(zero, x));
        x = vaddq_u8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; `vst1q_u8` stores 16 bytes in bounds.
        unsafe { vst1q_u8(chunk.as_mut_ptr(), x) };
        carry = vdupq_laneq_u8::<15>(x);
    }
    let mut prev = vgetq_lane_u8::<0>(carry);
    for b in chunks.into_remainder() {
        *b = b.wrapping_add(prev);
        prev = *b;
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to a 16-bit sample row.
#[inline]
pub fn encode_horizontal_u16(row: &mut [u16], stride: usize) {
    encode_horizontal_u16_with_level(row, stride, SimdLevel::detect());
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 16-bit samples with explicit [`SimdLevel`].
pub fn encode_horizontal_u16_with_level(row: &mut [u16], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && row.len() - stride >= 16
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: `avx2` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { avx2_encode_horizontal_u16(row, stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && row.len() - stride >= 8
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { sse41_encode_horizontal_u16(row, stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && row.len() - stride >= 8
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support verified above; `stride > 0` and `row.len() > stride`.
        unsafe { neon_encode_horizontal_u16(row, stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 16-bit samples using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_encode_horizontal_u16(row: &mut [u16], stride: usize) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi16};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 16 {
        let start = end - 16;
        // SAFETY: `start + 16 == end <= row.len()`; unaligned 32-byte (16-`u16`) load is in bounds.
        let cur = unsafe { _mm256_loadu_si256(ptr.add(start).cast::<__m256i>()) };
        // SAFETY: `end >= stride + 16` ensures `start >= stride`, so `start - stride..start - stride + 16` is in bounds.
        let prev = unsafe { _mm256_loadu_si256(ptr.add(start - stride).cast::<__m256i>()) };
        // SAFETY: `row[start..start + 16]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe {
            _mm256_storeu_si256(
                ptr.add(start).cast::<__m256i>(),
                _mm256_sub_epi16(cur, prev),
            );
        }
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 16-bit samples using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_encode_horizontal_u16(row: &mut [u16], stride: usize) {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_sub_epi16};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 8 {
        let start = end - 8;
        // SAFETY: `start + 8 == end <= row.len()`; unaligned 16-byte (8-`u16`) load is in bounds.
        let cur = unsafe { _mm_loadu_si128(ptr.add(start).cast::<__m128i>()) };
        // SAFETY: `end >= stride + 8` ensures `start >= stride`, so `start - stride..start - stride + 8` is in bounds.
        let prev = unsafe { _mm_loadu_si128(ptr.add(start - stride).cast::<__m128i>()) };
        // SAFETY: `row[start..start + 8]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { _mm_storeu_si128(ptr.add(start).cast::<__m128i>(), _mm_sub_epi16(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 16-bit samples using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_encode_horizontal_u16(row: &mut [u16], stride: usize) {
    use core::arch::aarch64::{vld1q_u16, vst1q_u16, vsubq_u16};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 8 {
        let start = end - 8;
        // SAFETY: `start + 8 == end <= row.len()`; `vld1q_u16` reads 8 `u16`s in bounds.
        let cur = unsafe { vld1q_u16(ptr.add(start)) };
        // SAFETY: `end >= stride + 8` ensures `start >= stride`, so `start - stride..start - stride + 8` is in bounds.
        let prev = unsafe { vld1q_u16(ptr.add(start - stride)) };
        // SAFETY: `row[start..start + 8]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { vst1q_u16(ptr.add(start), vsubq_u16(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Undo horizontal differencing decode (`Predictor = 2`) on a 16-bit sample row.
#[inline]
pub fn decode_horizontal_u16(row: &mut [u16], stride: usize) {
    decode_horizontal_u16_with_level(row, stride, SimdLevel::detect());
}

/// Undo horizontal differencing decode (`Predictor = 2`) on 16-bit samples with explicit [`SimdLevel`].
pub fn decode_horizontal_u16_with_level(row: &mut [u16], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && row.len() >= 8
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        match stride {
            1 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 8` holds.
                unsafe { sse_prefix_sum_u16_s1(row) };
                return;
            }
            2 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 8` holds.
                unsafe { sse_prefix_sum_u16_s2(row) };
                return;
            }
            3 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 8` holds.
                unsafe { sse_prefix_sum_u16_s3(row) };
                return;
            }
            4 => {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `row.len() >= 8` holds.
                unsafe { sse_prefix_sum_u16_s4(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && row.len() >= 8 && std::arch::is_aarch64_feature_detected!("neon")
    {
        match stride {
            1 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 8` holds.
                unsafe { neon_prefix_sum_u16_s1(row) };
                return;
            }
            2 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 8` holds.
                unsafe { neon_prefix_sum_u16_s2(row) };
                return;
            }
            4 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 8` holds.
                unsafe { neon_prefix_sum_u16_s4(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    match stride {
        1 => {
            let (head, rest) = row.split_at_mut(1);
            let mut acc = head[0];
            for v in rest {
                acc = acc.wrapping_add(*v);
                *v = acc;
            }
        }
        2 => {
            let (head, rest) = row.split_at_mut(2);
            let [mut a0, mut a1] = [head[0], head[1]];
            let mut chunks = rest.chunks_exact_mut(2);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                p[0] = a0;
                p[1] = a1;
            }
            if let Some(last) = chunks.into_remainder().first_mut() {
                *last = a0.wrapping_add(*last);
            }
        }
        3 => {
            let (head, rest) = row.split_at_mut(3);
            let [mut a0, mut a1, mut a2] = [head[0], head[1], head[2]];
            let mut chunks = rest.chunks_exact_mut(3);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
            }
            let acc = [a0, a1, a2];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        4 => {
            let (head, rest) = row.split_at_mut(4);
            let [mut a0, mut a1, mut a2, mut a3] = [head[0], head[1], head[2], head[3]];
            let mut chunks = rest.chunks_exact_mut(4);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                a3 = a3.wrapping_add(p[3]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
                p[3] = a3;
            }
            let acc = [a0, a1, a2, a3];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        _ => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
        }
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `2` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u8_s2(row: &mut [u8]) {
    use core::arch::aarch64::{
        vaddq_u8, vdupq_laneq_u16, vdupq_n_u8, vextq_u8, vld1q_u8, vreinterpretq_u8_u16,
        vreinterpretq_u16_u8, vst1q_u8,
    };
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; `vld1q_u8` reads 16 bytes in bounds.
        let mut x = unsafe { vld1q_u8(chunk.as_ptr()) };
        x = vaddq_u8(x, vextq_u8::<14>(zero, x));
        x = vaddq_u8(x, vextq_u8::<12>(zero, x));
        x = vaddq_u8(x, vextq_u8::<8>(zero, x));
        x = vaddq_u8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; `vst1q_u8` stores 16 bytes in bounds.
        unsafe { vst1q_u8(chunk.as_mut_ptr(), x) };
        carry = vreinterpretq_u8_u16(vdupq_laneq_u16::<7>(vreinterpretq_u16_u8(x)));
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(2)..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Undo horizontal differencing on 8-bit samples with stride `4` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u8_s4(row: &mut [u8]) {
    use core::arch::aarch64::{
        vaddq_u8, vdupq_laneq_u32, vdupq_n_u8, vextq_u8, vld1q_u8, vreinterpretq_u8_u32,
        vreinterpretq_u32_u8, vst1q_u8,
    };
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(16)` guarantees `chunk.len() == 16`; `vld1q_u8` reads 16 bytes in bounds.
        let mut x = unsafe { vld1q_u8(chunk.as_ptr()) };
        x = vaddq_u8(x, vextq_u8::<12>(zero, x));
        x = vaddq_u8(x, vextq_u8::<8>(zero, x));
        x = vaddq_u8(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 16-byte mutable slice; `vst1q_u8` stores 16 bytes in bounds.
        unsafe { vst1q_u8(chunk.as_mut_ptr(), x) };
        carry = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(x)));
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(4)..total_len {
        row[i] = row[i].wrapping_add(row[i - 4]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `1` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u16_s1(row: &mut [u16]) {
    use core::arch::aarch64::{
        vaddq_u16, vdupq_laneq_u16, vdupq_n_u16, vextq_u16, vld1q_u16, vst1q_u16,
    };
    let zero = vdupq_n_u16(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); `vld1q_u16` reads in bounds.
        let mut x = unsafe { vld1q_u16(chunk.as_ptr()) };
        x = vaddq_u16(x, vextq_u16::<7>(zero, x));
        x = vaddq_u16(x, vextq_u16::<6>(zero, x));
        x = vaddq_u16(x, vextq_u16::<4>(zero, x));
        x = vaddq_u16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; `vst1q_u16` stores 16 bytes in bounds.
        unsafe { vst1q_u16(chunk.as_mut_ptr(), x) };
        carry = vdupq_laneq_u16::<7>(x);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(1)..total_len {
        row[i] = row[i].wrapping_add(row[i - 1]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `2` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u16_s2(row: &mut [u16]) {
    use core::arch::aarch64::{
        vaddq_u16, vdupq_laneq_u32, vdupq_n_u16, vextq_u16, vld1q_u16, vreinterpretq_u16_u32,
        vreinterpretq_u32_u16, vst1q_u16,
    };
    let zero = vdupq_n_u16(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); `vld1q_u16` reads in bounds.
        let mut x = unsafe { vld1q_u16(chunk.as_ptr()) };
        x = vaddq_u16(x, vextq_u16::<6>(zero, x));
        x = vaddq_u16(x, vextq_u16::<4>(zero, x));
        x = vaddq_u16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; `vst1q_u16` stores 16 bytes in bounds.
        unsafe { vst1q_u16(chunk.as_mut_ptr(), x) };
        carry = vreinterpretq_u16_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u16(x)));
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(2)..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `3` using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `row.len() >= 4` so at least one 3-element pixel runs and `i - 3` never underflows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u32_s3(row: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_si128,
        _mm_setzero_si128,
    };
    let mut acc = _mm_setzero_si128();
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut off = 0usize;
    while off + 4 <= len {
        // SAFETY: `off + 4 <= len`, so 4 `u32`s (16 bytes) from `ptr.add(off)` are in bounds.
        let x = unsafe { _mm_loadu_si128(ptr.add(off).cast::<__m128i>()) };
        acc = _mm_add_epi32(acc, x);
        let lo = _mm_cvtsi128_si64(acc) as u64;
        let hi = _mm_extract_epi32(acc, 2) as u32;
        // SAFETY: `off + 3 <= len` and `row` is uniquely borrowed; unaligned 12-byte store is in bounds.
        unsafe {
            ptr.add(off).cast::<u64>().write_unaligned(lo);
            ptr.add(off + 2).cast::<u32>().write_unaligned(hi);
        }
        off += 3;
    }
    for i in off..len {
        row[i] = row[i].wrapping_add(row[i - 3]);
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `4` using SSE4.1.
///
/// # Safety
/// The CPU must support the `sse4.1` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u32_s4(row: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_setzero_si128, _mm_storeu_si128,
    };
    let mut acc = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `chunk.len() == 4` `u32`s (16 bytes); unaligned 16-byte load is in bounds.
        let x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        acc = _mm_add_epi32(acc, x);
        // SAFETY: `chunk` is uniquely borrowed; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), acc) };
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(4)..total_len {
        row[i] = row[i].wrapping_add(row[i - 4]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `3` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `row.len() >= 8` so at least one 6-sample chunk runs and `i - 3` never underflows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u16_s3(row: &mut [u16]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_si128,
        _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_si128,
    };
    let mut carry = _mm_setzero_si128();
    let bcast = _mm_setr_epi8(6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 6, 7, 8, 9);
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let mut off = 0usize;
    while off + 8 <= len {
        // SAFETY: `off + 8 <= len`, so 8 `u16`s (16 bytes) from `ptr.add(off)` are in bounds.
        let mut x = unsafe { _mm_loadu_si128(ptr.add(off).cast::<__m128i>()) };
        x = _mm_add_epi16(x, _mm_slli_si128(x, 6));
        x = _mm_add_epi16(x, carry);
        let lo = _mm_cvtsi128_si64(x) as u64;
        let hi = _mm_extract_epi32(x, 2) as u32;
        // SAFETY: `off + 6 <= len` and `row` is uniquely borrowed; unaligned 12-byte store is in bounds.
        unsafe {
            ptr.add(off).cast::<u64>().write_unaligned(lo);
            ptr.add(off)
                .cast::<u8>()
                .add(8)
                .cast::<u32>()
                .write_unaligned(hi);
        }
        carry = _mm_shuffle_epi8(x, bcast);
        off += 6;
    }
    for i in off..len {
        row[i] = row[i].wrapping_add(row[i - 3]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `4` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u16_s4(row: &mut [u16]) {
    use core::arch::aarch64::{
        vaddq_u16, vdupq_laneq_u64, vdupq_n_u16, vextq_u16, vld1q_u16, vreinterpretq_u16_u64,
        vreinterpretq_u64_u16, vst1q_u16,
    };
    let zero = vdupq_n_u16(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); `vld1q_u16` reads in bounds.
        let mut x = unsafe { vld1q_u16(chunk.as_ptr()) };
        x = vaddq_u16(x, vextq_u16::<4>(zero, x));
        x = vaddq_u16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; `vst1q_u16` stores 16 bytes in bounds.
        unsafe { vst1q_u16(chunk.as_mut_ptr(), x) };
        carry = vreinterpretq_u16_u64(vdupq_laneq_u64::<1>(vreinterpretq_u64_u16(x)));
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(4)..total_len {
        row[i] = row[i].wrapping_add(row[i - 4]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `1` using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_prefix_sum_u16_s1(row: &mut [u16]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_setr_epi8, _mm_setzero_si128,
        _mm_shuffle_epi8, _mm_slli_si128, _mm_storeu_si128,
    };

    let mut carry = _mm_setzero_si128();
    let bcast = _mm_setr_epi8(
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    );
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi16(x, _mm_slli_si128(x, 2));
        x = _mm_add_epi16(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi8(x, bcast);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(1)..total_len {
        row[i] = row[i].wrapping_add(row[i - 1]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `2` using SSE4.1.
///
/// # Safety
/// The caller must ensure the CPU supports the `sse4.1` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u16_s2(row: &mut [u16]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_slli_si128, _mm_storeu_si128,
    };
    let mut carry = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi16(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi32(x, 0xFF);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(2)..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Undo horizontal differencing on 16-bit samples with stride `4` using SSE4.1.
///
/// # Safety
/// The caller must ensure the CPU supports the `sse4.1` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u16_s4(row: &mut [u16]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_setzero_si128, _mm_slli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi64,
    };
    let mut carry = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(8);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(8)` guarantees `chunk.len() == 8` `u16`s (16 bytes); unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi16(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 8-`u16` mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_unpackhi_epi64(x, x);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(4)..total_len {
        row[i] = row[i].wrapping_add(row[i - 4]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to a 32-bit sample row.
#[inline]
pub fn encode_horizontal_u32(row: &mut [u32], stride: usize) {
    encode_horizontal_u32_with_level(row, stride, SimdLevel::detect());
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 32-bit samples with explicit [`SimdLevel`].
pub fn encode_horizontal_u32_with_level(row: &mut [u32], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && row.len() - stride >= 8
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: `avx2` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { avx2_encode_horizontal_u32(row, stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && row.len() - stride >= 4
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { sse41_encode_horizontal_u32(row, stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && row.len() - stride >= 4
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support verified above; `stride > 0` and `row.len() > stride`.
        unsafe { neon_encode_horizontal_u32(row, stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 32-bit samples using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_encode_horizontal_u32(row: &mut [u32], stride: usize) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi32};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 8 {
        let start = end - 8;
        // SAFETY: `start + 8 == end <= row.len()`; unaligned 32-byte (8-`u32`) load is in bounds.
        let cur = unsafe { _mm256_loadu_si256(ptr.add(start).cast::<__m256i>()) };
        // SAFETY: `end >= stride + 8` ensures `start >= stride`, so `start - stride..start - stride + 8` is in bounds.
        let prev = unsafe { _mm256_loadu_si256(ptr.add(start - stride).cast::<__m256i>()) };
        // SAFETY: `row[start..start + 8]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe {
            _mm256_storeu_si256(
                ptr.add(start).cast::<__m256i>(),
                _mm256_sub_epi32(cur, prev),
            );
        }
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 32-bit samples using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_encode_horizontal_u32(row: &mut [u32], stride: usize) {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_sub_epi32};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 4 {
        let start = end - 4;
        // SAFETY: `start + 4 == end <= row.len()`; unaligned 16-byte (4-`u32`) load is in bounds.
        let cur = unsafe { _mm_loadu_si128(ptr.add(start).cast::<__m128i>()) };
        // SAFETY: `end >= stride + 4` ensures `start >= stride`, so `start - stride..start - stride + 4` is in bounds.
        let prev = unsafe { _mm_loadu_si128(ptr.add(start - stride).cast::<__m128i>()) };
        // SAFETY: `row[start..start + 4]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { _mm_storeu_si128(ptr.add(start).cast::<__m128i>(), _mm_sub_epi32(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 32-bit samples using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_encode_horizontal_u32(row: &mut [u32], stride: usize) {
    use core::arch::aarch64::{vld1q_u32, vst1q_u32, vsubq_u32};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 4 {
        let start = end - 4;
        // SAFETY: `start + 4 == end <= row.len()`; `vld1q_u32` reads 4 `u32`s in bounds.
        let cur = unsafe { vld1q_u32(ptr.add(start)) };
        // SAFETY: `end >= stride + 4` ensures `start >= stride`, so `start - stride..start - stride + 4` is in bounds.
        let prev = unsafe { vld1q_u32(ptr.add(start - stride)) };
        // SAFETY: `row[start..start + 4]` is uniquely borrowed and in bounds; both inputs are already in registers.
        unsafe { vst1q_u32(ptr.add(start), vsubq_u32(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Undo horizontal differencing decode (`Predictor = 2`) on a 32-bit sample row.
#[inline]
pub fn decode_horizontal_u32(row: &mut [u32], stride: usize) {
    decode_horizontal_u32_with_level(row, stride, SimdLevel::detect());
}

/// Undo horizontal differencing decode (`Predictor = 2`) on 32-bit samples with explicit [`SimdLevel`].
pub fn decode_horizontal_u32_with_level(row: &mut [u32], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && row.len() >= 4
        && std::is_x86_feature_detected!("sse4.1")
    {
        match stride {
            1 => {
                // SAFETY: `sse4.1` CPU support verified above; `row.len() >= 4` holds.
                unsafe { sse_prefix_sum_u32_s1(row) };
                return;
            }
            2 => {
                // SAFETY: `sse4.1` CPU support verified above; `row.len() >= 4` holds.
                unsafe { sse_prefix_sum_u32_s2(row) };
                return;
            }
            3 => {
                // SAFETY: `sse4.1` CPU support verified above; `row.len() >= 4` holds.
                unsafe { sse_prefix_sum_u32_s3(row) };
                return;
            }
            4 => {
                // SAFETY: `sse4.1` CPU support verified above; `row.len() >= 4` holds.
                unsafe { sse_prefix_sum_u32_s4(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && row.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon")
    {
        match stride {
            1 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 4` holds.
                unsafe { neon_prefix_sum_u32_s1(row) };
                return;
            }
            2 => {
                // SAFETY: `neon` CPU support verified above; `row.len() >= 4` holds.
                unsafe { neon_prefix_sum_u32_s2(row) };
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    match stride {
        1 => {
            let (head, rest) = row.split_at_mut(1);
            let mut acc = head[0];
            for v in rest {
                acc = acc.wrapping_add(*v);
                *v = acc;
            }
        }
        2 => {
            let (head, rest) = row.split_at_mut(2);
            let [mut a0, mut a1] = [head[0], head[1]];
            let mut chunks = rest.chunks_exact_mut(2);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                p[0] = a0;
                p[1] = a1;
            }
            if let Some(last) = chunks.into_remainder().first_mut() {
                *last = a0.wrapping_add(*last);
            }
        }
        3 => {
            let (head, rest) = row.split_at_mut(3);
            let [mut a0, mut a1, mut a2] = [head[0], head[1], head[2]];
            let mut chunks = rest.chunks_exact_mut(3);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
            }
            let acc = [a0, a1, a2];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        4 => {
            let (head, rest) = row.split_at_mut(4);
            let [mut a0, mut a1, mut a2, mut a3] = [head[0], head[1], head[2], head[3]];
            let mut chunks = rest.chunks_exact_mut(4);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                a3 = a3.wrapping_add(p[3]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
                p[3] = a3;
            }
            let acc = [a0, a1, a2, a3];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        _ => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
        }
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `1` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u32_s1(row: &mut [u32]) {
    use core::arch::aarch64::{
        vaddq_u32, vdupq_laneq_u32, vdupq_n_u32, vextq_u32, vld1q_u32, vst1q_u32,
    };
    let zero = vdupq_n_u32(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `chunk.len() == 4` `u32`s (16 bytes); `vld1q_u32` reads in bounds.
        let mut x = unsafe { vld1q_u32(chunk.as_ptr()) };
        x = vaddq_u32(x, vextq_u32::<3>(zero, x));
        x = vaddq_u32(x, vextq_u32::<2>(zero, x));
        x = vaddq_u32(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 4-`u32` mutable slice; `vst1q_u32` stores 16 bytes in bounds.
        unsafe { vst1q_u32(chunk.as_mut_ptr(), x) };
        carry = vdupq_laneq_u32::<3>(x);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(1)..total_len {
        row[i] = row[i].wrapping_add(row[i - 1]);
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `2` using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_prefix_sum_u32_s2(row: &mut [u32]) {
    use core::arch::aarch64::{
        vaddq_u32, vdupq_laneq_u64, vdupq_n_u32, vextq_u32, vld1q_u32, vreinterpretq_u32_u64,
        vreinterpretq_u64_u32, vst1q_u32,
    };
    let zero = vdupq_n_u32(0);
    let mut carry = zero;
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `chunk.len() == 4` `u32`s (16 bytes); `vld1q_u32` reads in bounds.
        let mut x = unsafe { vld1q_u32(chunk.as_ptr()) };
        x = vaddq_u32(x, vextq_u32::<2>(zero, x));
        x = vaddq_u32(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 4-`u32` mutable slice; `vst1q_u32` stores 16 bytes in bounds.
        unsafe { vst1q_u32(chunk.as_mut_ptr(), x) };
        carry = vreinterpretq_u32_u64(vdupq_laneq_u64::<1>(vreinterpretq_u64_u32(x)));
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(2)..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `1` using SSE4.1.
///
/// # Safety
/// The caller must ensure the CPU supports the `sse4.1` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u32_s1(row: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_setzero_si128, _mm_shuffle_epi32,
        _mm_slli_si128, _mm_storeu_si128,
    };
    let mut carry = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `chunk.len() == 4` `u32`s (16 bytes); unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi32(x, _mm_slli_si128(x, 4));
        x = _mm_add_epi32(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi32(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 4-`u32` mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_shuffle_epi32(x, 0xFF);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(1)..total_len {
        row[i] = row[i].wrapping_add(row[i - 1]);
    }
}

/// Undo horizontal differencing on 32-bit samples with stride `2` using SSE4.1.
///
/// # Safety
/// The caller must ensure the CPU supports the `sse4.1` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse_prefix_sum_u32_s2(row: &mut [u32]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_setzero_si128, _mm_slli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi64,
    };
    let mut carry = _mm_setzero_si128();
    let total_len = row.len();
    let mut chunks = row.chunks_exact_mut(4);
    for chunk in &mut chunks {
        // SAFETY: `chunks_exact_mut(4)` guarantees `chunk.len() == 4` `u32`s (16 bytes); unaligned 16-byte load is in bounds.
        let mut x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        x = _mm_add_epi32(x, _mm_slli_si128(x, 8));
        x = _mm_add_epi32(x, carry);
        // SAFETY: `chunk` is a uniquely borrowed 4-`u32` mutable slice; unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), x) };
        carry = _mm_unpackhi_epi64(x, x);
    }
    let rem_start = total_len - chunks.into_remainder().len();
    for i in rem_start.max(2)..total_len {
        row[i] = row[i].wrapping_add(row[i - 2]);
    }
}

/// Transpose packed `f32` bytes from `src` into four byte planes `p0..p3` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `p1.len() >= p0.len()`, `p2.len() >= p0.len()`, `p3.len() >= p0.len()`, and `src.len() >= p0.len() * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn ssse3_transpose_f32_planes(
    src: &[u8],
    p0: &mut [u8],
    p1: &mut [u8],
    p2: &mut [u8],
    p3: &mut [u8],
    host_le: bool,
) -> usize {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
        _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };

    let shuf = if host_le {
        _mm_setr_epi8(3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12)
    } else {
        _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
    };
    let count = p0.len();
    let vec_samples = (count / 16) * 16;
    let mut s_idx = 0usize;
    while s_idx < vec_samples {
        let base = src.as_ptr().wrapping_add(s_idx * 4);
        // SAFETY: `s_idx + 16 <= count` and `src.len() >= count * 4`, so `s_idx * 4 + 64 <= src.len()`; all four unaligned 16-byte loads stay in bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm_loadu_si128(base.cast::<__m128i>()),
                _mm_loadu_si128(base.add(16).cast::<__m128i>()),
                _mm_loadu_si128(base.add(32).cast::<__m128i>()),
                _mm_loadu_si128(base.add(48).cast::<__m128i>()),
            )
        };
        let r0 = _mm_shuffle_epi8(v0, shuf);
        let r1 = _mm_shuffle_epi8(v1, shuf);
        let r2 = _mm_shuffle_epi8(v2, shuf);
        let r3 = _mm_shuffle_epi8(v3, shuf);

        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpacklo_epi32(r2, r3);
        let t2 = _mm_unpackhi_epi32(r0, r1);
        let t3 = _mm_unpackhi_epi32(r2, r3);

        // SAFETY: `s_idx + 16 <= count <= p{0..3}.len()` and `p0..p3` are disjoint mutable slices; unaligned 16-byte stores are in bounds.
        unsafe {
            _mm_storeu_si128(
                p0.as_mut_ptr().add(s_idx).cast::<__m128i>(),
                _mm_unpacklo_epi64(t0, t1),
            );
            _mm_storeu_si128(
                p1.as_mut_ptr().add(s_idx).cast::<__m128i>(),
                _mm_unpackhi_epi64(t0, t1),
            );
            _mm_storeu_si128(
                p2.as_mut_ptr().add(s_idx).cast::<__m128i>(),
                _mm_unpacklo_epi64(t2, t3),
            );
            _mm_storeu_si128(
                p3.as_mut_ptr().add(s_idx).cast::<__m128i>(),
                _mm_unpackhi_epi64(t2, t3),
            );
        }
        s_idx += 16;
    }
    vec_samples
}

/// Untranspose four byte planes `p0..p3` back into packed `f32` bytes in `dst` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `p1.len() >= p0.len()`, `p2.len() >= p0.len()`, `p3.len() >= p0.len()`, and `dst.len() >= p0.len() * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn ssse3_untranspose_f32_planes(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    dst: &mut [u8],
    host_le: bool,
) -> usize {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi16,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16,
    };

    let count = p0.len();
    let vec_samples = (count / 16) * 16;
    let mut s_idx = 0usize;
    while s_idx < vec_samples {
        // SAFETY: `s_idx + 16 <= count <= p{0..3}.len()`; unaligned 16-byte loads from each plane are in bounds.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm_loadu_si128(p0.as_ptr().add(s_idx).cast::<__m128i>()),
                _mm_loadu_si128(p1.as_ptr().add(s_idx).cast::<__m128i>()),
                _mm_loadu_si128(p2.as_ptr().add(s_idx).cast::<__m128i>()),
                _mm_loadu_si128(p3.as_ptr().add(s_idx).cast::<__m128i>()),
            )
        };
        let (b_lo0, b_hi0, b_lo1, b_hi1) = if host_le {
            (
                _mm_unpacklo_epi8(v3, v2),
                _mm_unpackhi_epi8(v3, v2),
                _mm_unpacklo_epi8(v1, v0),
                _mm_unpackhi_epi8(v1, v0),
            )
        } else {
            (
                _mm_unpacklo_epi8(v0, v1),
                _mm_unpackhi_epi8(v0, v1),
                _mm_unpacklo_epi8(v2, v3),
                _mm_unpackhi_epi8(v2, v3),
            )
        };
        // SAFETY: `s_idx + 16 <= count` and `dst.len() >= count * 4`, so `s_idx * 4 + 64 <= dst.len()`.
        let out_ptr = unsafe { dst.as_mut_ptr().add(s_idx * 4) };
        // SAFETY: `out_ptr..out_ptr + 64` is uniquely borrowed and in bounds of `dst`; unaligned 16-byte stores are valid.
        unsafe {
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm_unpacklo_epi16(b_lo0, b_lo1));
            _mm_storeu_si128(
                out_ptr.add(16).cast::<__m128i>(),
                _mm_unpackhi_epi16(b_lo0, b_lo1),
            );
            _mm_storeu_si128(
                out_ptr.add(32).cast::<__m128i>(),
                _mm_unpacklo_epi16(b_hi0, b_hi1),
            );
            _mm_storeu_si128(
                out_ptr.add(48).cast::<__m128i>(),
                _mm_unpackhi_epi16(b_hi0, b_hi1),
            );
        }
        s_idx += 16;
    }
    vec_samples
}

/// Encode a row using Adobe TIFF Tech Note 3 floating-point predictor (`Predictor = 3`).
#[inline]
pub fn encode_fp_predictor(
    src_native: &[u8],
    dst: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
) -> Result<(), &'static str> {
    encode_fp_predictor_with_level(
        src_native,
        dst,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        SimdLevel::detect(),
    )
}

/// Encode floating-point predictor row with an explicit [`SimdLevel`].
pub fn encode_fp_predictor_with_level(
    src_native: &[u8],
    dst: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
    level: SimdLevel,
) -> Result<(), &'static str> {
    if !(2..=8).contains(&bytes_per_sample) || samples_per_pixel == 0 {
        return Err("invalid floating-point predictor parameters");
    }
    if src_native.len() != dst.len() || !src_native.len().is_multiple_of(bytes_per_sample) {
        return Err("mismatched floating-point row buffer length");
    }
    let count = src_native.len() / bytes_per_sample;
    if bytes_per_sample == 4 {
        let (p0, rest) = dst.split_at_mut(count);
        let (p1, rest) = rest.split_at_mut(count);
        let (p2, p3) = rest.split_at_mut(count);
        #[allow(unused_mut)]
        let mut done = 0usize;
        #[cfg(target_arch = "x86_64")]
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `p0..p3` each have `count` disjoint bytes and `src_native.len() == count * 4`.
            done = unsafe {
                ssse3_transpose_f32_planes(src_native, p0, p1, p2, p3, host_little_endian)
            };
        }
        let (a, b, c, d) = if host_little_endian {
            (3, 2, 1, 0)
        } else {
            (0, 1, 2, 3)
        };
        for ((idx, chunk), (((o0, o1), o2), o3)) in
            src_native[done * 4..].chunks_exact(4).enumerate().zip(
                p0[done..]
                    .iter_mut()
                    .zip(&mut p1[done..])
                    .zip(&mut p2[done..])
                    .zip(&mut p3[done..]),
            )
        {
            let _ = idx;
            *o0 = chunk[a];
            *o1 = chunk[b];
            *o2 = chunk[c];
            *o3 = chunk[d];
        }
    } else if bytes_per_sample == 2 {
        let (p0, p1) = dst.split_at_mut(count);
        let (a, b) = if host_little_endian { (1, 0) } else { (0, 1) };
        for ((o0, o1), s) in p0
            .iter_mut()
            .zip(p1.iter_mut())
            .zip(src_native.chunks_exact(2))
        {
            *o0 = s[a];
            *o1 = s[b];
        }
    } else if bytes_per_sample == 3 {
        let (p0, rest) = dst.split_at_mut(count);
        let (p1, p2) = rest.split_at_mut(count);
        let (a, b, c) = if host_little_endian {
            (2, 1, 0)
        } else {
            (0, 1, 2)
        };
        for (((o0, o1), o2), s) in p0
            .iter_mut()
            .zip(p1.iter_mut())
            .zip(p2.iter_mut())
            .zip(src_native.chunks_exact(3))
        {
            *o0 = s[a];
            *o1 = s[b];
            *o2 = s[c];
        }
    } else if bytes_per_sample == 8 {
        let (p0, rest) = dst.split_at_mut(count);
        let (p1, rest) = rest.split_at_mut(count);
        let (p2, rest) = rest.split_at_mut(count);
        let (p3, rest) = rest.split_at_mut(count);
        let (p4, rest) = rest.split_at_mut(count);
        let (p5, rest) = rest.split_at_mut(count);
        let (p6, p7) = rest.split_at_mut(count);
        let idx = if host_little_endian {
            [7, 6, 5, 4, 3, 2, 1, 0]
        } else {
            [0, 1, 2, 3, 4, 5, 6, 7]
        };
        for (i, s) in src_native.chunks_exact(8).enumerate() {
            p0[i] = s[idx[0]];
            p1[i] = s[idx[1]];
            p2[i] = s[idx[2]];
            p3[i] = s[idx[3]];
            p4[i] = s[idx[4]];
            p5[i] = s[idx[5]];
            p6[i] = s[idx[6]];
            p7[i] = s[idx[7]];
        }
    } else {
        for plane in 0..bytes_per_sample {
            let src_byte_idx = if host_little_endian {
                bytes_per_sample - 1 - plane
            } else {
                plane
            };
            let plane_slice = &mut dst[plane * count..(plane + 1) * count];
            for (out_b, sample) in plane_slice
                .iter_mut()
                .zip(src_native.chunks_exact(bytes_per_sample))
            {
                *out_b = sample[src_byte_idx];
            }
        }
    }
    encode_horizontal_u8_with_level(dst, samples_per_pixel, level);
    Ok(())
}

/// Decode a row compressed with Adobe TIFF Tech Note 3 floating-point predictor (`Predictor = 3`).
#[inline]
pub fn decode_fp_predictor(
    src: &mut [u8],
    dst_native: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
) -> Result<(), &'static str> {
    decode_fp_predictor_with_level(
        src,
        dst_native,
        bytes_per_sample,
        samples_per_pixel,
        host_little_endian,
        SimdLevel::detect(),
    )
}

/// Decode floating-point predictor row with an explicit [`SimdLevel`].
pub fn decode_fp_predictor_with_level(
    src: &mut [u8],
    dst_native: &mut [u8],
    bytes_per_sample: usize,
    samples_per_pixel: usize,
    host_little_endian: bool,
    level: SimdLevel,
) -> Result<(), &'static str> {
    if !(2..=8).contains(&bytes_per_sample) || samples_per_pixel == 0 {
        return Err("invalid floating-point predictor parameters");
    }
    if src.len() != dst_native.len() || !src.len().is_multiple_of(bytes_per_sample) {
        return Err("mismatched floating-point row buffer length");
    }
    decode_horizontal_u8_with_level(src, samples_per_pixel, level);

    let count = src.len() / bytes_per_sample;
    if bytes_per_sample == 4 {
        let p0 = &src[0..count];
        let p1 = &src[count..2 * count];
        let p2 = &src[2 * count..3 * count];
        let p3 = &src[3 * count..4 * count];
        #[allow(unused_mut)]
        let mut done = 0usize;
        #[cfg(target_arch = "x86_64")]
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `p0..p3` each have `count` bytes and `dst_native.len() == count * 4`.
            done = unsafe {
                ssse3_untranspose_f32_planes(p0, p1, p2, p3, dst_native, host_little_endian)
            };
        }
        let (a, b, c, d) = if host_little_endian {
            (3, 2, 1, 0)
        } else {
            (0, 1, 2, 3)
        };
        for (out_s, (((&i0, &i1), &i2), &i3)) in dst_native[done * 4..].chunks_exact_mut(4).zip(
            p0[done..]
                .iter()
                .zip(&p1[done..])
                .zip(&p2[done..])
                .zip(&p3[done..]),
        ) {
            out_s[a] = i0;
            out_s[b] = i1;
            out_s[c] = i2;
            out_s[d] = i3;
        }
    } else if bytes_per_sample == 2 {
        let p0 = &src[0..count];
        let p1 = &src[count..2 * count];
        let (a, b) = if host_little_endian { (1, 0) } else { (0, 1) };
        for (out_s, (&i0, &i1)) in dst_native.chunks_exact_mut(2).zip(p0.iter().zip(p1.iter())) {
            out_s[a] = i0;
            out_s[b] = i1;
        }
    } else if bytes_per_sample == 3 {
        let p0 = &src[0..count];
        let p1 = &src[count..2 * count];
        let p2 = &src[2 * count..3 * count];
        let (a, b, c) = if host_little_endian {
            (2, 1, 0)
        } else {
            (0, 1, 2)
        };
        for (out_s, ((&i0, &i1), &i2)) in dst_native
            .chunks_exact_mut(3)
            .zip(p0.iter().zip(p1.iter()).zip(p2.iter()))
        {
            out_s[a] = i0;
            out_s[b] = i1;
            out_s[c] = i2;
        }
    } else if bytes_per_sample == 8 {
        let p0 = &src[0..count];
        let p1 = &src[count..2 * count];
        let p2 = &src[2 * count..3 * count];
        let p3 = &src[3 * count..4 * count];
        let p4 = &src[4 * count..5 * count];
        let p5 = &src[5 * count..6 * count];
        let p6 = &src[6 * count..7 * count];
        let p7 = &src[7 * count..8 * count];
        let idx = if host_little_endian {
            [7, 6, 5, 4, 3, 2, 1, 0]
        } else {
            [0, 1, 2, 3, 4, 5, 6, 7]
        };
        for (i, out_s) in dst_native.chunks_exact_mut(8).enumerate() {
            out_s[idx[0]] = p0[i];
            out_s[idx[1]] = p1[i];
            out_s[idx[2]] = p2[i];
            out_s[idx[3]] = p3[i];
            out_s[idx[4]] = p4[i];
            out_s[idx[5]] = p5[i];
            out_s[idx[6]] = p6[i];
            out_s[idx[7]] = p7[i];
        }
    } else {
        for plane in 0..bytes_per_sample {
            let dst_byte_idx = if host_little_endian {
                bytes_per_sample - 1 - plane
            } else {
                plane
            };
            let plane_slice = &src[plane * count..(plane + 1) * count];
            for (&in_b, out_sample) in plane_slice
                .iter()
                .zip(dst_native.chunks_exact_mut(bytes_per_sample))
            {
                out_sample[dst_byte_idx] = in_b;
            }
        }
    }
    Ok(())
}

/// Apply horizontal differencing encode (`Predictor = 2`) to a 64-bit sample row.
#[inline]
pub fn encode_horizontal_u64(row: &mut [u64], stride: usize) {
    encode_horizontal_u64_with_level(row, stride, SimdLevel::detect());
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 64-bit samples with explicit [`SimdLevel`].
pub fn encode_horizontal_u64_with_level(row: &mut [u64], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && row.len() - stride >= 4
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: `avx2` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { avx2_encode_horizontal_u64(row, stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && row.len() - stride >= 2
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `stride > 0` and `row.len() > stride`.
            unsafe { sse41_encode_horizontal_u64(row, stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && row.len() - stride >= 2
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU support verified above; `stride > 0` and `row.len() > stride`.
        unsafe { neon_encode_horizontal_u64(row, stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    for i in (stride..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 64-bit samples using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_encode_horizontal_u64(row: &mut [u64], stride: usize) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_sub_epi64};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 4 {
        let start = end - 4;
        // SAFETY: `start + 4 == end <= row.len()`; unaligned 32-byte (4-`u64`) load is in bounds.
        let cur = unsafe { _mm256_loadu_si256(ptr.add(start).cast::<__m256i>()) };
        // SAFETY: `end >= stride + 4` ensures `start >= stride`, so `start - stride..start - stride + 4` is in bounds.
        let prev = unsafe { _mm256_loadu_si256(ptr.add(start - stride).cast::<__m256i>()) };
        // SAFETY: `row[start..start + 4]` is uniquely borrowed and in bounds; both inputs are in registers.
        unsafe {
            _mm256_storeu_si256(
                ptr.add(start).cast::<__m256i>(),
                _mm256_sub_epi64(cur, prev),
            );
        }
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 64-bit samples using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_encode_horizontal_u64(row: &mut [u64], stride: usize) {
    use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_sub_epi64};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 2 {
        let start = end - 2;
        // SAFETY: `start + 2 == end <= row.len()`; unaligned 16-byte (2-`u64`) load is in bounds.
        let cur = unsafe { _mm_loadu_si128(ptr.add(start).cast::<__m128i>()) };
        // SAFETY: `end >= stride + 2` ensures `start >= stride`, so `start - stride..start - stride + 2` is in bounds.
        let prev = unsafe { _mm_loadu_si128(ptr.add(start - stride).cast::<__m128i>()) };
        // SAFETY: `row[start..start + 2]` is uniquely borrowed and in bounds; both inputs are in registers.
        unsafe { _mm_storeu_si128(ptr.add(start).cast::<__m128i>(), _mm_sub_epi64(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Apply horizontal differencing encode (`Predictor = 2`) to 64-bit samples using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `stride > 0` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_encode_horizontal_u64(row: &mut [u64], stride: usize) {
    use core::arch::aarch64::{vld1q_u64, vst1q_u64, vsubq_u64};
    let mut end = row.len();
    let ptr = row.as_mut_ptr();
    while end >= stride + 2 {
        let start = end - 2;
        // SAFETY: `start + 2 == end <= row.len()`; `vld1q_u64` reads 2 `u64`s in bounds.
        let cur = unsafe { vld1q_u64(ptr.add(start)) };
        // SAFETY: `end >= stride + 2` ensures `start >= stride`, so `start - stride..start - stride + 2` is in bounds.
        let prev = unsafe { vld1q_u64(ptr.add(start - stride)) };
        // SAFETY: `row[start..start + 2]` is uniquely borrowed and in bounds; both inputs are in registers.
        unsafe { vst1q_u64(ptr.add(start), vsubq_u64(cur, prev)) };
        end = start;
    }
    for i in (stride..end).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride]);
    }
}

/// Undo horizontal differencing decode (`Predictor = 2`) on a 64-bit sample row.
#[inline]
pub fn decode_horizontal_u64(row: &mut [u64], stride: usize) {
    decode_horizontal_u64_with_level(row, stride, SimdLevel::detect());
}

/// Undo horizontal differencing decode (`Predictor = 2`) on 64-bit samples with explicit [`SimdLevel`].
pub fn decode_horizontal_u64_with_level(row: &mut [u64], stride: usize, level: SimdLevel) {
    if stride == 0 || row.len() <= stride {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && row.len() >= 2
        && (1..=4).contains(&stride)
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        let ptr = row.as_mut_ptr().cast::<u8>();
        // SAFETY: `sse4.1` and `ssse3` CPU support verified above, `ptr` uniquely owns `row.len() * 8` bytes, and `stride` is `1..=4` (with `row.len() >= 2`; `row.len() > stride` guarantees `>= 4` for strides `3..=4`).
        unsafe { sse_decode_horiz_u64_bytes(ptr, ptr, row.len(), stride, false, false) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    match stride {
        1 => {
            let (head, rest) = row.split_at_mut(1);
            let mut acc = head[0];
            for v in rest {
                acc = acc.wrapping_add(*v);
                *v = acc;
            }
        }
        2 => {
            let (head, rest) = row.split_at_mut(2);
            let [mut a0, mut a1] = [head[0], head[1]];
            let mut chunks = rest.chunks_exact_mut(2);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                p[0] = a0;
                p[1] = a1;
            }
            if let Some(last) = chunks.into_remainder().first_mut() {
                *last = a0.wrapping_add(*last);
            }
        }
        3 => {
            let (head, rest) = row.split_at_mut(3);
            let [mut a0, mut a1, mut a2] = [head[0], head[1], head[2]];
            let mut chunks = rest.chunks_exact_mut(3);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
            }
            let acc = [a0, a1, a2];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        4 => {
            let (head, rest) = row.split_at_mut(4);
            let [mut a0, mut a1, mut a2, mut a3] = [head[0], head[1], head[2], head[3]];
            let mut chunks = rest.chunks_exact_mut(4);
            for p in &mut chunks {
                a0 = a0.wrapping_add(p[0]);
                a1 = a1.wrapping_add(p[1]);
                a2 = a2.wrapping_add(p[2]);
                a3 = a3.wrapping_add(p[3]);
                p[0] = a0;
                p[1] = a1;
                p[2] = a2;
                p[3] = a3;
            }
            let acc = [a0, a1, a2, a3];
            for (k, v) in chunks.into_remainder().iter_mut().enumerate() {
                *v = acc[k].wrapping_add(*v);
            }
        }
        _ => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
        }
    }
}

/// Encode byte-slice 16-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn encode_horizontal_u16_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    encode_horiz_bytes::<2>(src, dst, swap_src, swap_dst, stride, level);
}

/// Encode byte-slice 32-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn encode_horizontal_u32_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    encode_horiz_bytes::<4>(src, dst, swap_src, swap_dst, stride, level);
}

/// Encode byte-slice 64-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn encode_horizontal_u64_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    encode_horiz_bytes::<8>(src, dst, swap_src, swap_dst, stride, level);
}

/// Decode byte-slice 16-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn decode_horizontal_u16_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = src.len().min(dst.len()) / 2;
    if stride == 0 || count == 0 {
        return;
    }
    decode_horiz_u16_bytes_ptr(
        src.as_ptr(),
        dst.as_mut_ptr(),
        count,
        swap_src,
        swap_dst,
        stride,
        level,
    );
}

/// Decode byte-slice 16-bit horizontal differencing in place with optional byte swapping.
pub fn decode_horizontal_u16_bytes_inplace_with_level(
    buf: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = buf.len() / 2;
    if stride == 0 || count == 0 {
        return;
    }
    let ptr = buf.as_mut_ptr();
    decode_horiz_u16_bytes_ptr(ptr, ptr, count, swap_src, swap_dst, stride, level);
}

/// Decode byte-slice 32-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn decode_horizontal_u32_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = src.len().min(dst.len()) / 4;
    if stride == 0 || count == 0 {
        return;
    }
    decode_horiz_u32_bytes_ptr(
        src.as_ptr(),
        dst.as_mut_ptr(),
        count,
        swap_src,
        swap_dst,
        stride,
        level,
    );
}

/// Decode byte-slice 32-bit horizontal differencing in place with optional byte swapping.
pub fn decode_horizontal_u32_bytes_inplace_with_level(
    buf: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = buf.len() / 4;
    if stride == 0 || count == 0 {
        return;
    }
    let ptr = buf.as_mut_ptr();
    decode_horiz_u32_bytes_ptr(ptr, ptr, count, swap_src, swap_dst, stride, level);
}

/// Decode byte-slice 64-bit horizontal differencing (`src -> dst`) with optional byte swapping.
pub fn decode_horizontal_u64_bytes_with_level(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = src.len().min(dst.len()) / 8;
    if stride == 0 || count == 0 {
        return;
    }
    decode_horiz_u64_bytes_ptr(
        src.as_ptr(),
        dst.as_mut_ptr(),
        count,
        swap_src,
        swap_dst,
        stride,
        level,
    );
}

/// Decode byte-slice 64-bit horizontal differencing in place with optional byte swapping.
pub fn decode_horizontal_u64_bytes_inplace_with_level(
    buf: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = buf.len() / 8;
    if stride == 0 || count == 0 {
        return;
    }
    let ptr = buf.as_mut_ptr();
    decode_horiz_u64_bytes_ptr(ptr, ptr, count, swap_src, swap_dst, stride, level);
}

#[inline]
fn read_elem_u64<const W: usize>(ptr: *const u8, idx: usize, swap: bool) -> u64 {
    // SAFETY: callers guarantee `idx` is within `count` elements of `W` bytes from `ptr`.
    let p = unsafe { ptr.add(idx * W) };
    match W {
        2 => {
            // SAFETY: `p..p+2` is in bounds.
            let v = unsafe { p.cast::<u16>().read_unaligned() };
            u64::from(if swap { v.swap_bytes() } else { v })
        }
        4 => {
            // SAFETY: `p..p+4` is in bounds.
            let v = unsafe { p.cast::<u32>().read_unaligned() };
            u64::from(if swap { v.swap_bytes() } else { v })
        }
        _ => {
            // SAFETY: `p..p+8` is in bounds.
            let v = unsafe { p.cast::<u64>().read_unaligned() };
            if swap { v.swap_bytes() } else { v }
        }
    }
}

#[inline]
fn write_elem_u64<const W: usize>(ptr: *mut u8, idx: usize, val: u64, swap: bool) {
    // SAFETY: callers guarantee `idx` is within `count` elements of `W` bytes from `ptr`.
    let p = unsafe { ptr.add(idx * W) };
    match W {
        2 => {
            let v = if swap {
                (val as u16).swap_bytes()
            } else {
                val as u16
            };
            // SAFETY: `p..p+2` is in bounds and uniquely owned.
            unsafe { p.cast::<u16>().write_unaligned(v) };
        }
        4 => {
            let v = if swap {
                (val as u32).swap_bytes()
            } else {
                val as u32
            };
            // SAFETY: `p..p+4` is in bounds and uniquely owned.
            unsafe { p.cast::<u32>().write_unaligned(v) };
        }
        _ => {
            let v = if swap { val.swap_bytes() } else { val };
            // SAFETY: `p..p+8` is in bounds and uniquely owned.
            unsafe { p.cast::<u64>().write_unaligned(v) };
        }
    }
}

fn encode_horiz_bytes<const W: usize>(
    src: &[u8],
    dst: &mut [u8],
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    let count = src.len().min(dst.len()) / W;
    if stride == 0 || count == 0 {
        return;
    }
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let head = stride.min(count);
    for i in 0..head {
        let v = read_elem_u64::<W>(src_ptr, i, swap_src);
        write_elem_u64::<W>(dst_ptr, i, v, swap_dst);
    }
    if count <= stride {
        return;
    }
    let lanes_256 = 32 / W;
    let lanes_128 = 16 / W;
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && count - stride >= lanes_256
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: `avx2` verified above; `src` and `dst` are disjoint slices with `count * W` bytes.
            unsafe {
                avx2_encode_horiz_bytes::<W>(src_ptr, dst_ptr, count, stride, swap_src, swap_dst);
            }
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count - stride >= lanes_128
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` verified above; `src` and `dst` are disjoint slices with `count * W` bytes.
            unsafe {
                sse_encode_horiz_bytes::<W>(src_ptr, dst_ptr, count, stride, swap_src, swap_dst);
            }
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (level, lanes_256, lanes_128);
    for i in stride..count {
        let c = read_elem_u64::<W>(src_ptr, i, swap_src);
        let p = read_elem_u64::<W>(src_ptr, i - stride, swap_src);
        write_elem_u64::<W>(dst_ptr, i, c.wrapping_sub(p), swap_dst);
    }
}

/// Encode horizontal byte-slice differencing (`W in {2, 4, 8}`) using AVX2.
///
/// # Safety
/// - CPU must support `avx2`.
/// - `src_ptr` and `dst_ptr` must be disjoint buffers of at least `count * W` bytes, with `0 < stride < count`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_encode_horiz_bytes<const W: usize>(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256,
        _mm256_sub_epi16, _mm256_sub_epi32, _mm256_sub_epi64,
    };
    let shuf = match W {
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
    let step = 32 / W;
    let mut i = stride;
    while i + step <= count {
        // SAFETY: `i >= stride` and `i + step <= count`, so both 32-byte loads and the store are in bounds.
        let mut cur = unsafe { _mm256_loadu_si256(src_ptr.add(i * W).cast::<__m256i>()) };
        // SAFETY: `(i - stride) + step <= count`, so 32-byte load is in bounds.
        let mut prev =
            unsafe { _mm256_loadu_si256(src_ptr.add((i - stride) * W).cast::<__m256i>()) };
        if swap_src {
            cur = _mm256_shuffle_epi8(cur, shuf);
            prev = _mm256_shuffle_epi8(prev, shuf);
        }
        let mut diff = match W {
            2 => _mm256_sub_epi16(cur, prev),
            4 => _mm256_sub_epi32(cur, prev),
            _ => _mm256_sub_epi64(cur, prev),
        };
        if swap_dst {
            diff = _mm256_shuffle_epi8(diff, shuf);
        }
        // SAFETY: `dst_ptr` is disjoint from `src_ptr` and `(i + step) * W <= count * W`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i * W).cast::<__m256i>(), diff) };
        i += step;
    }
    while i < count {
        let c = read_elem_u64::<W>(src_ptr, i, swap_src);
        let p = read_elem_u64::<W>(src_ptr, i - stride, swap_src);
        write_elem_u64::<W>(dst_ptr, i, c.wrapping_sub(p), swap_dst);
        i += 1;
    }
}

/// Encode horizontal byte-slice differencing (`W in {2, 4, 8}`) using SSE4.1/SSSE3.
///
/// # Safety
/// - CPU must support `sse4.1` and `ssse3`.
/// - `src_ptr` and `dst_ptr` must be disjoint buffers of at least `count * W` bytes, with `0 < stride < count`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_encode_horiz_bytes<const W: usize>(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128, _mm_sub_epi16,
        _mm_sub_epi32, _mm_sub_epi64,
    };
    let shuf = match W {
        2 => _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
        4 => _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12),
        _ => _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8),
    };
    let step = 16 / W;
    let mut i = stride;
    while i + step <= count {
        // SAFETY: `i >= stride` and `i + step <= count`, so both 16-byte loads and the store are in bounds.
        let mut cur = unsafe { _mm_loadu_si128(src_ptr.add(i * W).cast::<__m128i>()) };
        // SAFETY: `(i - stride) + step <= count`, so 16-byte load is in bounds.
        let mut prev = unsafe { _mm_loadu_si128(src_ptr.add((i - stride) * W).cast::<__m128i>()) };
        if swap_src {
            cur = _mm_shuffle_epi8(cur, shuf);
            prev = _mm_shuffle_epi8(prev, shuf);
        }
        let mut diff = match W {
            2 => _mm_sub_epi16(cur, prev),
            4 => _mm_sub_epi32(cur, prev),
            _ => _mm_sub_epi64(cur, prev),
        };
        if swap_dst {
            diff = _mm_shuffle_epi8(diff, shuf);
        }
        // SAFETY: `dst_ptr` is disjoint from `src_ptr` and `(i + step) * W <= count * W`.
        unsafe { _mm_storeu_si128(dst_ptr.add(i * W).cast::<__m128i>(), diff) };
        i += step;
    }
    while i < count {
        let c = read_elem_u64::<W>(src_ptr, i, swap_src);
        let p = read_elem_u64::<W>(src_ptr, i - stride, swap_src);
        write_elem_u64::<W>(dst_ptr, i, c.wrapping_sub(p), swap_dst);
        i += 1;
    }
}

fn decode_horiz_bytes_scalar<const W: usize>(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    let head = stride.min(count);
    for i in 0..head {
        let v = read_elem_u64::<W>(src_ptr, i, swap_src);
        write_elem_u64::<W>(dst_ptr, i, v, swap_dst);
    }
    for i in stride..count {
        let s = read_elem_u64::<W>(src_ptr, i, swap_src);
        let p = read_elem_u64::<W>(dst_ptr, i - stride, swap_dst);
        write_elem_u64::<W>(dst_ptr, i, s.wrapping_add(p), swap_dst);
    }
}

fn decode_horiz_u16_bytes_ptr(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && count >= 8
        && stride <= 4
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        // SAFETY: `sse4.1` and `ssse3` verified; `src_ptr`/`dst_ptr` cover `count * 2` bytes (`count >= 8`, `1 <= stride <= 4`).
        unsafe { sse_decode_horiz_u16_bytes(src_ptr, dst_ptr, count, stride, swap_src, swap_dst) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    decode_horiz_bytes_scalar::<2>(src_ptr, dst_ptr, count, stride, swap_src, swap_dst);
}

fn decode_horiz_u32_bytes_ptr(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && count >= 4
        && stride <= 4
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        // SAFETY: `sse4.1` and `ssse3` verified; `src_ptr`/`dst_ptr` cover `count * 4` bytes (`count >= 4`, `1 <= stride <= 4`).
        unsafe { sse_decode_horiz_u32_bytes(src_ptr, dst_ptr, count, stride, swap_src, swap_dst) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    decode_horiz_bytes_scalar::<4>(src_ptr, dst_ptr, count, stride, swap_src, swap_dst);
}

fn decode_horiz_u64_bytes_ptr(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    swap_src: bool,
    swap_dst: bool,
    stride: usize,
    level: SimdLevel,
) {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && count >= 4
        && stride <= 4
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("ssse3")
    {
        // SAFETY: `sse4.1` and `ssse3` verified; `src_ptr`/`dst_ptr` cover `count * 8` bytes (`count >= 4`, `1 <= stride <= 4`).
        unsafe { sse_decode_horiz_u64_bytes(src_ptr, dst_ptr, count, stride, swap_src, swap_dst) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    decode_horiz_bytes_scalar::<8>(src_ptr, dst_ptr, count, stride, swap_src, swap_dst);
}

/// Undo 16-bit byte-slice horizontal differencing for `stride in 1..=4` using SSE4.1/SSSE3.
///
/// # Safety
/// - CPU must support `sse4.1` and `ssse3`.
/// - `src_ptr` and `dst_ptr` must be valid for `count * 2` bytes (`src_ptr == dst_ptr` or disjoint), with `count >= 8` and `1 <= stride <= 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_decode_horiz_u16_bytes(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_si128,
        _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_slli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi64,
    };
    let shuf16 = _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    let mut carry = _mm_setzero_si128();
    let mut off = 0usize;
    match stride {
        1 => {
            let bcast = _mm_setr_epi8(
                14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
            );
            while off + 8 <= count {
                // SAFETY: `off + 8 <= count`, so 16-byte load and store are in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 2).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf16);
                }
                x = _mm_add_epi16(x, _mm_slli_si128(x, 2));
                x = _mm_add_epi16(x, _mm_slli_si128(x, 4));
                x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi16(x, carry);
                carry = _mm_shuffle_epi8(x, bcast);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf16)
                } else {
                    x
                };
                // SAFETY: `off + 8 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 2).cast::<__m128i>(), out) };
                off += 8;
            }
        }
        2 => {
            while off + 8 <= count {
                // SAFETY: `off + 8 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 2).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf16);
                }
                x = _mm_add_epi16(x, _mm_slli_si128(x, 4));
                x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi16(x, carry);
                carry = _mm_shuffle_epi32(x, 0xFF);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf16)
                } else {
                    x
                };
                // SAFETY: `off + 8 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 2).cast::<__m128i>(), out) };
                off += 8;
            }
        }
        3 => {
            let bcast = _mm_setr_epi8(6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11, 6, 7, 8, 9);
            while off + 8 <= count {
                // SAFETY: `off + 8 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 2).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf16);
                }
                x = _mm_add_epi16(x, _mm_slli_si128(x, 6));
                x = _mm_add_epi16(x, carry);
                carry = _mm_shuffle_epi8(x, bcast);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf16)
                } else {
                    x
                };
                let lo = _mm_cvtsi128_si64(out) as u64;
                let hi = _mm_extract_epi32(out, 2) as u32;
                // SAFETY: `off + 6 <= count`; unaligned 12-byte store is in bounds.
                unsafe {
                    dst_ptr.add(off * 2).cast::<u64>().write_unaligned(lo);
                    dst_ptr.add(off * 2 + 8).cast::<u32>().write_unaligned(hi);
                }
                off += 6;
            }
        }
        _ => {
            while off + 8 <= count {
                // SAFETY: `off + 8 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 2).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf16);
                }
                x = _mm_add_epi16(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi16(x, carry);
                carry = _mm_unpackhi_epi64(x, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf16)
                } else {
                    x
                };
                // SAFETY: `off + 8 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 2).cast::<__m128i>(), out) };
                off += 8;
            }
        }
    }
    for i in off..count {
        let s = read_elem_u64::<2>(src_ptr, i, swap_src);
        let p = read_elem_u64::<2>(dst_ptr, i - stride, swap_dst);
        write_elem_u64::<2>(dst_ptr, i, s.wrapping_add(p), swap_dst);
    }
}

/// Undo 32-bit byte-slice horizontal differencing for `stride in 1..=4` using SSE4.1/SSSE3.
///
/// # Safety
/// - CPU must support `sse4.1` and `ssse3`.
/// - `src_ptr` and `dst_ptr` must be valid for `count * 4` bytes (`src_ptr == dst_ptr` or disjoint), with `count >= 4` and `1 <= stride <= 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_decode_horiz_u32_bytes(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si64, _mm_extract_epi32, _mm_loadu_si128,
        _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_slli_si128,
        _mm_storeu_si128, _mm_unpackhi_epi64,
    };
    let shuf32 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    let mut carry = _mm_setzero_si128();
    let mut off = 0usize;
    match stride {
        1 => {
            while off + 4 <= count {
                // SAFETY: `off + 4 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 4).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf32);
                }
                x = _mm_add_epi32(x, _mm_slli_si128(x, 4));
                x = _mm_add_epi32(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi32(x, carry);
                carry = _mm_shuffle_epi32(x, 0xFF);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf32)
                } else {
                    x
                };
                // SAFETY: `off + 4 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 4).cast::<__m128i>(), out) };
                off += 4;
            }
        }
        2 => {
            while off + 4 <= count {
                // SAFETY: `off + 4 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 4).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf32);
                }
                x = _mm_add_epi32(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi32(x, carry);
                carry = _mm_unpackhi_epi64(x, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf32)
                } else {
                    x
                };
                // SAFETY: `off + 4 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 4).cast::<__m128i>(), out) };
                off += 4;
            }
        }
        3 => {
            while off + 4 <= count {
                // SAFETY: `off + 4 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 4).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf32);
                }
                carry = _mm_add_epi32(carry, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(carry, shuf32)
                } else {
                    carry
                };
                let lo = _mm_cvtsi128_si64(out) as u64;
                let hi = _mm_extract_epi32(out, 2) as u32;
                // SAFETY: `off + 3 <= count`; unaligned 12-byte store is in bounds.
                unsafe {
                    dst_ptr.add(off * 4).cast::<u64>().write_unaligned(lo);
                    dst_ptr.add(off * 4 + 8).cast::<u32>().write_unaligned(hi);
                }
                off += 3;
            }
        }
        _ => {
            while off + 4 <= count {
                // SAFETY: `off + 4 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 4).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf32);
                }
                carry = _mm_add_epi32(carry, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(carry, shuf32)
                } else {
                    carry
                };
                // SAFETY: `off + 4 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 4).cast::<__m128i>(), out) };
                off += 4;
            }
        }
    }
    for i in off..count {
        let s = read_elem_u64::<4>(src_ptr, i, swap_src);
        let p = read_elem_u64::<4>(dst_ptr, i - stride, swap_dst);
        write_elem_u64::<4>(dst_ptr, i, s.wrapping_add(p), swap_dst);
    }
}

/// Undo 64-bit byte-slice horizontal differencing for `stride in 1..=4` using SSE4.1/SSSE3.
///
/// # Safety
/// - CPU must support `sse4.1` and `ssse3`.
/// - `src_ptr` and `dst_ptr` must be valid for `count * 8` bytes (`src_ptr == dst_ptr` or disjoint), with `count >= 2` (`>= 4` for stride 3/4) and `1 <= stride <= 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse_decode_horiz_u64_bytes(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    count: usize,
    stride: usize,
    swap_src: bool,
    swap_dst: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi64, _mm_loadu_si128, _mm_setr_epi8, _mm_setzero_si128,
        _mm_shuffle_epi8, _mm_slli_si128, _mm_storeu_si128, _mm_unpackhi_epi64,
    };
    let shuf64 = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    let mut carry = _mm_setzero_si128();
    let mut off = 0usize;
    match stride {
        1 => {
            while off + 2 <= count {
                // SAFETY: `off + 2 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 8).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf64);
                }
                x = _mm_add_epi64(x, _mm_slli_si128(x, 8));
                x = _mm_add_epi64(x, carry);
                carry = _mm_unpackhi_epi64(x, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(x, shuf64)
                } else {
                    x
                };
                // SAFETY: `off + 2 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 8).cast::<__m128i>(), out) };
                off += 2;
            }
        }
        2 => {
            while off + 2 <= count {
                // SAFETY: `off + 2 <= count`, so 16-byte load is in bounds.
                let mut x = unsafe { _mm_loadu_si128(src_ptr.add(off * 8).cast::<__m128i>()) };
                if swap_src {
                    x = _mm_shuffle_epi8(x, shuf64);
                }
                carry = _mm_add_epi64(carry, x);
                let out = if swap_dst {
                    _mm_shuffle_epi8(carry, shuf64)
                } else {
                    carry
                };
                // SAFETY: `off + 2 <= count`, unaligned 16-byte store is in bounds.
                unsafe { _mm_storeu_si128(dst_ptr.add(off * 8).cast::<__m128i>(), out) };
                off += 2;
            }
        }
        3 => {
            let mut acc2 = 0u64;
            while off + 3 <= count {
                // SAFETY: `off + 3 <= count`, so 24 bytes from `src_ptr.add(off * 8)` are in bounds.
                let mut v01 = unsafe { _mm_loadu_si128(src_ptr.add(off * 8).cast::<__m128i>()) };
                // SAFETY: `off * 8 + 16 + 8 <= count * 8`, so unaligned 8-byte load is in bounds.
                let mut v2 = unsafe { src_ptr.add(off * 8 + 16).cast::<u64>().read_unaligned() };
                if swap_src {
                    v01 = _mm_shuffle_epi8(v01, shuf64);
                    v2 = v2.swap_bytes();
                }
                carry = _mm_add_epi64(carry, v01);
                acc2 = acc2.wrapping_add(v2);
                let out01 = if swap_dst {
                    _mm_shuffle_epi8(carry, shuf64)
                } else {
                    carry
                };
                let out2 = if swap_dst { acc2.swap_bytes() } else { acc2 };
                // SAFETY: `off + 3 <= count`, unaligned 16+8 byte stores are in bounds.
                unsafe {
                    dst_ptr
                        .add(off * 8)
                        .cast::<__m128i>()
                        .write_unaligned(out01);
                    dst_ptr
                        .add(off * 8 + 16)
                        .cast::<u64>()
                        .write_unaligned(out2);
                }
                off += 3;
            }
        }
        _ => {
            let mut carry2 = _mm_setzero_si128();
            while off + 4 <= count {
                // SAFETY: `off + 4 <= count`, so 32 bytes from `src_ptr.add(off * 8)` are in bounds.
                let mut x0 = unsafe { _mm_loadu_si128(src_ptr.add(off * 8).cast::<__m128i>()) };
                // SAFETY: `off + 4 <= count`, second 16-byte load is in bounds.
                let mut x1 =
                    unsafe { _mm_loadu_si128(src_ptr.add(off * 8 + 16).cast::<__m128i>()) };
                if swap_src {
                    x0 = _mm_shuffle_epi8(x0, shuf64);
                    x1 = _mm_shuffle_epi8(x1, shuf64);
                }
                carry = _mm_add_epi64(carry, x0);
                carry2 = _mm_add_epi64(carry2, x1);
                let (o0, o1) = if swap_dst {
                    (
                        _mm_shuffle_epi8(carry, shuf64),
                        _mm_shuffle_epi8(carry2, shuf64),
                    )
                } else {
                    (carry, carry2)
                };
                // SAFETY: `off + 4 <= count`, both unaligned 16-byte stores are in bounds.
                unsafe {
                    _mm_storeu_si128(dst_ptr.add(off * 8).cast::<__m128i>(), o0);
                    _mm_storeu_si128(dst_ptr.add(off * 8 + 16).cast::<__m128i>(), o1);
                }
                off += 4;
            }
        }
    }
    for i in off..count {
        let s = read_elem_u64::<8>(src_ptr, i, swap_src);
        let p = read_elem_u64::<8>(dst_ptr, i - stride, swap_dst);
        write_elem_u64::<8>(dst_ptr, i, s.wrapping_add(p), swap_dst);
    }
}
