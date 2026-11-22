// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Runtime-dispatched WebP (`VP8`) SIMD kernels (`Avx2`, `Sse41`, `Neon`, `Scalar`):
//! - RFC 6386 §14.3 4x4 integer IDCT + add (`vp8_idct4x4_add`) with overflow-free `i64` intermediates
//! - 4x4 forward DCT (`vp8_fdct4x4`) and 4x4 / 16x16 distortion (`vp8_sse4x4`, `vp8_sad4x4`, `vp8_sse16x16`, `vp8_sad16x16`)
//! - `libwebp`-exact `VP8YuvToRgb` (`MultHi` + `>> 6`) planar YUV -> RGB/RGBA and 4:2:0 bilinear upsampling
//! - RFC 6386 §15.2 macroblock, subblock, and simple loop filters (`mbv`, `mbh`, `subv`, `subh`, `simple_v`, `simple_h`)

use crate::SimdLevel;

const COSPI8SQRT2MINUS1: i64 = 20091;
const SINPI8SQRT2: i64 = 35468;

#[inline]
const fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

#[inline]
const fn clamp_s8(v: i32) -> i32 {
    if v < -128 {
        -128
    } else if v > 127 {
        127
    } else {
        v
    }
}

#[inline]
fn check_rect_bounds(len: usize, stride: usize, width: usize, height: usize) -> bool {
    height > 0
        && width > 0
        && stride >= width
        && (height - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(width))
            .is_some_and(|req| len >= req)
}

/// Arithmetic right shift by `SHIFT` across 4 packed `i64` lanes using AVX2.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature and `0 <= SHIFT < 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_srai_epi64<const SHIFT: i32>(
    v: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_set1_epi64x, _mm256_srli_epi64, _mm256_sub_epi64, _mm256_xor_si256,
    };
    let sign = _mm256_set1_epi64x(i64::MIN);
    let sign_shifted = _mm256_set1_epi64x(((i64::MIN as u64) >> (SHIFT as u32)) as i64);
    _mm256_sub_epi64(
        _mm256_srli_epi64::<SHIFT>(_mm256_xor_si256(v, sign)),
        sign_shifted,
    )
}

/// Arithmetic right shift by `SHIFT` across 2 packed `i64` lanes using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and `0 <= SHIFT < 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_srai_epi64<const SHIFT: i32>(
    v: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::{_mm_set1_epi64x, _mm_srli_epi64, _mm_sub_epi64, _mm_xor_si128};
    let sign = _mm_set1_epi64x(i64::MIN);
    let sign_shifted = _mm_set1_epi64x(((i64::MIN as u64) >> (SHIFT as u32)) as i64);
    _mm_sub_epi64(
        _mm_srli_epi64::<SHIFT>(_mm_xor_si128(v, sign)),
        sign_shifted,
    )
}

// ============================================================================
// VP8 4x4 Inverse DCT + Add (RFC 6386 Section 14.3)
// ============================================================================

/// Run RFC 6386 §14.3 4x4 IDCT on `i16`-truncated dequantized coefficients and add clamped
/// residuals into `dst[r * stride .. r * stride + 4]` using the highest detected [`SimdLevel`].
#[inline]
pub fn vp8_idct4x4_add(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    vp8_idct4x4_add_with_level(coeffs, dst, stride, SimdLevel::detect());
}

/// Run RFC 6386 §14.3 4x4 IDCT + add using an explicit [`SimdLevel`].
pub fn vp8_idct4x4_add_with_level(
    coeffs: &[i16; 16],
    dst: &mut [u8],
    stride: usize,
    level: SimdLevel,
) {
    if !check_rect_bounds(dst.len(), stride, 4, 4) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU feature verified above and `check_rect_bounds(dst.len(), stride, 4, 4)` holds.
            unsafe { avx2_vp8_idct4x4_add(coeffs, dst, stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU features verified above and `check_rect_bounds(dst.len(), stride, 4, 4)` holds.
            unsafe { sse41_vp8_idct4x4_add(coeffs, dst, stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU feature verified above and `check_rect_bounds(dst.len(), stride, 4, 4)` holds.
        unsafe { neon_vp8_idct4x4_add(coeffs, dst, stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_vp8_idct4x4_add(coeffs, dst, stride);
}

#[inline]
fn vp8_idct_1d_i64(c0: i64, c1: i64, c2: i64, c3: i64) -> [i64; 4] {
    let a1 = c0 + c2;
    let b1 = c0 - c2;
    let t1 = (c1 * SINPI8SQRT2) >> 16;
    let t2 = c3 + ((c3 * COSPI8SQRT2MINUS1) >> 16);
    let d_c1 = t1 - t2;
    let t1b = c1 + ((c1 * COSPI8SQRT2MINUS1) >> 16);
    let t2b = (c3 * SINPI8SQRT2) >> 16;
    let d_d1 = t1b + t2b;
    [a1 + d_d1, b1 + d_c1, b1 - d_c1, a1 - d_d1]
}

fn scalar_vp8_idct4x4_add(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let col = vp8_idct_1d_i64(
            i64::from(coeffs[i]),
            i64::from(coeffs[4 + i]),
            i64::from(coeffs[8 + i]),
            i64::from(coeffs[12 + i]),
        );
        tmp[i * 4..i * 4 + 4].copy_from_slice(&col);
    }
    for r in 0..4 {
        let row_res = vp8_idct_1d_i64(tmp[r], tmp[4 + r], tmp[8 + r], tmp[12 + r]);
        let row = &mut dst[r * stride..r * stride + 4];
        for c in 0..4 {
            let delta = ((row_res[c] + 4) >> 3) as i32;
            row[c] = clamp_u8(i32::from(row[c]) + delta);
        }
    }
}

/// Perform 1-D VP8 4-point inverse DCT across 4 `i64` lanes using AVX2.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_vp8_idct_1d_i64(
    x: [core::arch::x86_64::__m256i; 4],
) -> [core::arch::x86_64::__m256i; 4] {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_mul_epi32, _mm256_set1_epi64x, _mm256_sub_epi64,
    };
    let c_cos = _mm256_set1_epi64x(COSPI8SQRT2MINUS1);
    let c_sin = _mm256_set1_epi64x(SINPI8SQRT2);

    let a1 = _mm256_add_epi64(x[0], x[2]);
    let b1 = _mm256_sub_epi64(x[0], x[2]);
    // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates only on registers.
    let t1 = unsafe { avx2_srai_epi64::<16>(_mm256_mul_epi32(x[1], c_sin)) };
    // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates only on registers.
    let t2_mul = unsafe { avx2_srai_epi64::<16>(_mm256_mul_epi32(x[3], c_cos)) };
    let t2 = _mm256_add_epi64(x[3], t2_mul);
    let c1 = _mm256_sub_epi64(t1, t2);
    // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates only on registers.
    let t1b_mul = unsafe { avx2_srai_epi64::<16>(_mm256_mul_epi32(x[1], c_cos)) };
    let t1b = _mm256_add_epi64(x[1], t1b_mul);
    // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates only on registers.
    let t2b = unsafe { avx2_srai_epi64::<16>(_mm256_mul_epi32(x[3], c_sin)) };
    let d1 = _mm256_add_epi64(t1b, t2b);
    [
        _mm256_add_epi64(a1, d1),
        _mm256_add_epi64(b1, c1),
        _mm256_sub_epi64(b1, c1),
        _mm256_sub_epi64(a1, d1),
    ]
}

/// Run 4x4 VP8 IDCT + residual add into `dst` using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `check_rect_bounds(dst.len(), stride, 4, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_idct4x4_add(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadl_epi64, _mm256_add_epi64, _mm256_cvtepi16_epi64,
        _mm256_permute2x128_si256, _mm256_set1_epi64x, _mm256_storeu_si256, _mm256_unpackhi_epi64,
        _mm256_unpacklo_epi64,
    };

    let mut rows = [_mm256_set1_epi64x(0); 4];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `r < 4` ensures `r * 4 + 4 <= 16 == coeffs.len()`; `_mm_loadl_epi64` loads 8 unaligned bytes (`4 * i16`).
        let row_i16 = unsafe { _mm_loadl_epi64(coeffs.as_ptr().add(r * 4).cast::<__m128i>()) };
        *slot = _mm256_cvtepi16_epi64(row_i16);
    }
    // SAFETY: Caller guarantees `avx2`; `avx2_vp8_idct_1d_i64` operates only on registers.
    let tmp = unsafe { avx2_vp8_idct_1d_i64(rows) };
    // Transpose 4x4 i64 so Pass 2 operates on the 4 intermediate columns in parallel:
    let u0 = _mm256_unpacklo_epi64(tmp[0], tmp[1]);
    let u1 = _mm256_unpackhi_epi64(tmp[0], tmp[1]);
    let u2 = _mm256_unpacklo_epi64(tmp[2], tmp[3]);
    let u3 = _mm256_unpackhi_epi64(tmp[2], tmp[3]);
    let t = [
        _mm256_permute2x128_si256::<0x20>(u0, u2),
        _mm256_permute2x128_si256::<0x20>(u1, u3),
        _mm256_permute2x128_si256::<0x31>(u0, u2),
        _mm256_permute2x128_si256::<0x31>(u1, u3),
    ];

    // SAFETY: Caller guarantees `avx2`; `avx2_vp8_idct_1d_i64` operates only on registers.
    let out_cols = unsafe { avx2_vp8_idct_1d_i64(t) };
    let b4 = _mm256_set1_epi64x(4);
    let mut vals = [[0i64; 4]; 4];
    for c in 0..4 {
        // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates only on registers.
        let d = unsafe { avx2_srai_epi64::<3>(_mm256_add_epi64(out_cols[c], b4)) };
        // SAFETY: `vals[c]` is a local `[i64; 4]` (32-byte) buffer; unaligned 32-byte store is in bounds.
        unsafe { _mm256_storeu_si256(vals[c].as_mut_ptr().cast::<__m256i>(), d) };
    }
    for r in 0..4 {
        let row = &mut dst[r * stride..r * stride + 4];
        for c in 0..4 {
            row[c] = clamp_u8(i32::from(row[c]) + vals[c][r] as i32);
        }
    }
}

/// Perform 1-D VP8 4-point inverse DCT across 2 `i64` lanes using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_vp8_idct_1d_i64(
    x: [core::arch::x86_64::__m128i; 4],
) -> [core::arch::x86_64::__m128i; 4] {
    use core::arch::x86_64::{_mm_add_epi64, _mm_mul_epi32, _mm_set1_epi64x, _mm_sub_epi64};
    let c_cos = _mm_set1_epi64x(COSPI8SQRT2MINUS1);
    let c_sin = _mm_set1_epi64x(SINPI8SQRT2);

    let a1 = _mm_add_epi64(x[0], x[2]);
    let b1 = _mm_sub_epi64(x[0], x[2]);
    // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_srai_epi64` operates only on registers.
    let t1 = unsafe { sse41_srai_epi64::<16>(_mm_mul_epi32(x[1], c_sin)) };
    // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_srai_epi64` operates only on registers.
    let t2_mul = unsafe { sse41_srai_epi64::<16>(_mm_mul_epi32(x[3], c_cos)) };
    let t2 = _mm_add_epi64(x[3], t2_mul);
    let c1 = _mm_sub_epi64(t1, t2);
    // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_srai_epi64` operates only on registers.
    let t1b_mul = unsafe { sse41_srai_epi64::<16>(_mm_mul_epi32(x[1], c_cos)) };
    let t1b = _mm_add_epi64(x[1], t1b_mul);
    // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_srai_epi64` operates only on registers.
    let t2b = unsafe { sse41_srai_epi64::<16>(_mm_mul_epi32(x[3], c_sin)) };
    let d1 = _mm_add_epi64(t1b, t2b);
    [
        _mm_add_epi64(a1, d1),
        _mm_add_epi64(b1, c1),
        _mm_sub_epi64(b1, c1),
        _mm_sub_epi64(a1, d1),
    ]
}

/// Run 4x4 VP8 IDCT + residual add into `dst` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_rect_bounds(dst.len(), stride, 4, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_vp8_idct4x4_add(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi64, _mm_cvtepi16_epi64, _mm_loadl_epi64, _mm_set1_epi64x,
        _mm_srli_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
    };

    let mut pass1_cols = [[_mm_set1_epi64x(0); 4]; 2];
    for (h, slot_group) in pass1_cols.iter_mut().enumerate() {
        let mut x = [_mm_set1_epi64x(0); 4];
        for (r, slot) in x.iter_mut().enumerate() {
            // SAFETY: `r < 4` ensures `r * 4 + 4 <= 16 == coeffs.len()`; `_mm_loadl_epi64` loads 8 unaligned bytes (`4 * i16`).
            let raw = unsafe { _mm_loadl_epi64(coeffs.as_ptr().add(r * 4).cast::<__m128i>()) };
            let shifted = if h == 0 {
                raw
            } else {
                _mm_srli_si128::<4>(raw)
            };
            *slot = _mm_cvtepi16_epi64(shifted);
        }
        // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_vp8_idct_1d_i64` operates only on registers.
        *slot_group = unsafe { sse41_vp8_idct_1d_i64(x) };
    }

    let b4 = _mm_set1_epi64x(4);
    for h in 0..2 {
        let r0_idx = h * 2;
        let r1_idx = r0_idx + 1;
        let x = [
            _mm_unpacklo_epi64(pass1_cols[0][r0_idx], pass1_cols[0][r1_idx]),
            _mm_unpackhi_epi64(pass1_cols[0][r0_idx], pass1_cols[0][r1_idx]),
            _mm_unpacklo_epi64(pass1_cols[1][r0_idx], pass1_cols[1][r1_idx]),
            _mm_unpackhi_epi64(pass1_cols[1][r0_idx], pass1_cols[1][r1_idx]),
        ];
        // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_vp8_idct_1d_i64` operates only on registers.
        let res = unsafe { sse41_vp8_idct_1d_i64(x) };
        for (c, &res_c) in res.iter().enumerate() {
            // SAFETY: Caller guarantees `sse4.1` and `ssse3`; `sse41_srai_epi64` operates only on registers.
            let d = unsafe { sse41_srai_epi64::<3>(_mm_add_epi64(res_c, b4)) };
            let d0 = core::arch::x86_64::_mm_cvtsi128_si64(d) as i32;
            let d1 = core::arch::x86_64::_mm_extract_epi64::<1>(d) as i32;
            let p0 = &mut dst[r0_idx * stride + c];
            *p0 = clamp_u8(i32::from(*p0) + d0);
            let p1 = &mut dst[r1_idx * stride + c];
            *p1 = clamp_u8(i32::from(*p1) + d1);
        }
    }
}

/// Run 4x4 VP8 IDCT + residual add into `dst` using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_rect_bounds(dst.len(), stride, 4, 4)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_idct4x4_add(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    use core::arch::aarch64::{
        vaddq_s64, vdupq_n_s64, vget_lane_s64, vld1_s16, vmlal_n_s32, vmovl_s16, vmovn_s64,
        vmull_n_s32, vshrq_n_s64, vst1q_s64, vsubq_s64,
    };
    let mut tmp = [0i64; 16];
    for h in 0..2 {
        let mut col_i64 = [0i64; 8];
        for r in 0..4 {
            // SAFETY: `r < 4` ensures `r * 4 + 4 <= 16 == coeffs.len()`; `vld1_s16` reads 8 bytes (`4 * i16`).
            let v16 = unsafe { vld1_s16(coeffs.as_ptr().add(r * 4)) };
            let v32 = vmovl_s16(v16);
            let half = if h == 0 {
                core::arch::aarch64::vget_low_s32(v32)
            } else {
                core::arch::aarch64::vget_high_s32(v32)
            };
            let v64 = core::arch::aarch64::vmovl_s32(half);
            // SAFETY: `r < 4` ensures `r * 2 + 2 <= 8 == col_i64.len()`; `vst1q_s64` writes 16 bytes (`2 * i64`).
            unsafe { vst1q_s64(col_i64.as_mut_ptr().add(r * 2), v64) };
        }
        // SAFETY: `col_i64` has length 8 (`8 * i64`); offset `0` reads 2 `i64`s in bounds.
        let x0 = unsafe { core::arch::aarch64::vld1q_s64(col_i64.as_ptr()) };
        // SAFETY: `col_i64` has length 8; offset `2` reads 2 `i64`s in bounds.
        let x1 = unsafe { core::arch::aarch64::vld1q_s64(col_i64.as_ptr().add(2)) };
        // SAFETY: `col_i64` has length 8; offset `4` reads 2 `i64`s in bounds.
        let x2 = unsafe { core::arch::aarch64::vld1q_s64(col_i64.as_ptr().add(4)) };
        // SAFETY: `col_i64` has length 8; offset `6` reads 2 `i64`s in bounds.
        let x3 = unsafe { core::arch::aarch64::vld1q_s64(col_i64.as_ptr().add(6)) };
        let a1 = vaddq_s64(x0, x2);
        let b1 = vsubq_s64(x0, x2);
        let x1_32 = vmovn_s64(x1);
        let x3_32 = vmovn_s64(x3);
        let t1 = vshrq_n_s64::<16>(vmull_n_s32(x1_32, SINPI8SQRT2 as i32));
        let t2 = vaddq_s64(
            x3,
            vshrq_n_s64::<16>(vmull_n_s32(x3_32, COSPI8SQRT2MINUS1 as i32)),
        );
        let c1 = vsubq_s64(t1, t2);
        let t1b = vaddq_s64(
            x1,
            vshrq_n_s64::<16>(vmull_n_s32(x1_32, COSPI8SQRT2MINUS1 as i32)),
        );
        let t2b = vshrq_n_s64::<16>(vmull_n_s32(x3_32, SINPI8SQRT2 as i32));
        let d1 = vaddq_s64(t1b, t2b);
        let outs = [
            vaddq_s64(a1, d1),
            vaddq_s64(b1, c1),
            vsubq_s64(b1, c1),
            vsubq_s64(a1, d1),
        ];
        let _ = vmlal_n_s32;
        for (i, v) in outs.iter().enumerate() {
            tmp[i * 4 + h * 2] = vget_lane_s64::<0>(*v);
            tmp[i * 4 + h * 2 + 1] = vget_lane_s64::<1>(*v);
        }
    }
    let b4 = vdupq_n_s64(4);
    for h in 0..2 {
        let r_base = h * 2;
        let load_t = |i: usize| {
            core::arch::aarch64::vcombine_s64(
                core::arch::aarch64::vcreate_s64(tmp[i * 4 + r_base] as u64),
                core::arch::aarch64::vcreate_s64(tmp[i * 4 + r_base + 1] as u64),
            )
        };
        let (x0, x1, x2, x3) = (load_t(0), load_t(1), load_t(2), load_t(3));
        let a1 = vaddq_s64(x0, x2);
        let b1 = vsubq_s64(x0, x2);
        let x1_32 = vmovn_s64(x1);
        let x3_32 = vmovn_s64(x3);
        let t1 = vshrq_n_s64::<16>(vmull_n_s32(x1_32, SINPI8SQRT2 as i32));
        let t2 = vaddq_s64(
            x3,
            vshrq_n_s64::<16>(vmull_n_s32(x3_32, COSPI8SQRT2MINUS1 as i32)),
        );
        let c1 = vsubq_s64(t1, t2);
        let t1b = vaddq_s64(
            x1,
            vshrq_n_s64::<16>(vmull_n_s32(x1_32, COSPI8SQRT2MINUS1 as i32)),
        );
        let t2b = vshrq_n_s64::<16>(vmull_n_s32(x3_32, SINPI8SQRT2 as i32));
        let d1 = vaddq_s64(t1b, t2b);
        let outs = [
            vaddq_s64(a1, d1),
            vaddq_s64(b1, c1),
            vsubq_s64(b1, c1),
            vsubq_s64(a1, d1),
        ];
        for (c, v) in outs.iter().enumerate() {
            let d = vshrq_n_s64::<3>(vaddq_s64(*v, b4));
            let d0 = vget_lane_s64::<0>(d) as i32;
            let d1 = vget_lane_s64::<1>(d) as i32;
            dst[r_base * stride + c] = clamp_u8(i32::from(dst[r_base * stride + c]) + d0);
            dst[(r_base + 1) * stride + c] =
                clamp_u8(i32::from(dst[(r_base + 1) * stride + c]) + d1);
        }
    }
}

// ============================================================================
// VP8 4x4 Forward DCT & Distortion Helpers (SSE / SAD)
// ============================================================================

/// Compute RFC 6386 / `libwebp`-exact 4x4 integer forward DCT on residual block `res`
/// using the highest detected [`SimdLevel`].
#[inline]
pub fn vp8_fdct4x4(res: &[i32; 16], out: &mut [i32; 16]) {
    vp8_fdct4x4_with_level(res, out, SimdLevel::detect());
}

/// Compute 4x4 integer forward DCT using an explicit [`SimdLevel`].
pub fn vp8_fdct4x4_with_level(res: &[i32; 16], out: &mut [i32; 16], level: SimdLevel) {
    let small = res.iter().all(|&v| (-2047..=2047).contains(&v));
    if small {
        #[cfg(target_arch = "x86_64")]
        {
            if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` CPU support verified above; `res` and `out` are fixed `[i32; 16]` arrays.
                unsafe { avx2_vp8_fdct4x4(res, out) };
                return;
            }
            if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
                && std::is_x86_feature_detected!("sse4.1")
                && std::is_x86_feature_detected!("ssse3")
            {
                // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `res` and `out` are fixed `[i32; 16]` arrays.
                unsafe { sse41_vp8_fdct4x4(res, out) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: `neon` CPU support verified above; `res` and `out` are fixed `[i32; 16]` arrays.
            unsafe { neon_vp8_fdct4x4(res, out) };
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = level;
    }
    scalar_vp8_fdct4x4(res, out);
}

fn scalar_vp8_fdct4x4(res: &[i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let r = &res[i * 4..i * 4 + 4];
        let a1 = (i64::from(r[0]) + i64::from(r[3])) * 8;
        let d1 = (i64::from(r[0]) - i64::from(r[3])) * 8;
        let b1 = (i64::from(r[1]) + i64::from(r[2])) * 8;
        let c1 = (i64::from(r[1]) - i64::from(r[2])) * 8;
        tmp[i * 4] = a1 + b1;
        tmp[i * 4 + 2] = a1 - b1;
        tmp[i * 4 + 1] = (c1 * 2217 + d1 * 5352 + 14500) >> 12;
        tmp[i * 4 + 3] = (d1 * 2217 - c1 * 5352 + 7500) >> 12;
    }
    for i in 0..4 {
        let a1 = tmp[i] + tmp[12 + i];
        let d1 = tmp[i] - tmp[12 + i];
        let b1 = tmp[4 + i] + tmp[8 + i];
        let c1 = tmp[4 + i] - tmp[8 + i];
        out[i] = ((a1 + b1 + 7) >> 4) as i32;
        out[8 + i] = ((a1 - b1 + 7) >> 4) as i32;
        out[4 + i] = (((c1 * 2217 + d1 * 5352 + 12000) >> 16) + i64::from(d1 != 0)) as i32;
        out[12 + i] = ((d1 * 2217 - c1 * 5352 + 51000) >> 16) as i32;
    }
}

/// Compute 4x4 VP8 forward integer DCT using AVX2.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_fdct4x4(res: &[i32; 16], out: &mut [i32; 16]) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_add_epi32, _mm_cmpeq_epi32, _mm_mullo_epi32, _mm_set1_epi32,
        _mm_slli_epi32, _mm_srai_epi32, _mm_storeu_si128, _mm_sub_epi32, _mm_unpackhi_epi32,
        _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_add_epi32,
        _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_mullo_epi32, _mm256_permute2x128_si256,
        _mm256_set1_epi32, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_sub_epi32,
        _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    };

    // Transpose 4x4 i32 in a single pair of AVX2 loads (each row is 4 i32s, put rows 0..1 in lo/hi of r01, rows 2..3 in r23).
    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 32-byte load at offset `0` (`0..8`) is in bounds.
    let r01 = unsafe { _mm256_loadu_si256(res.as_ptr().cast::<__m256i>()) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 32-byte load at offset `8` (`8..16`) is in bounds.
    let r23 = unsafe { _mm256_loadu_si256(res.as_ptr().add(8).cast::<__m256i>()) };
    let r0 = core::arch::x86_64::_mm256_castsi256_si128(r01);
    let r1 = core::arch::x86_64::_mm256_extracti128_si256::<1>(r01);
    let r2 = core::arch::x86_64::_mm256_castsi256_si128(r23);
    let r3 = core::arch::x86_64::_mm256_extracti128_si256::<1>(r23);
    let _ = (
        _mm256_unpacklo_epi32,
        _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi64,
        _mm256_unpackhi_epi64,
        _mm256_permute2x128_si256::<0x20>,
    );

    let t0 = _mm_unpacklo_epi32(r0, r1);
    let t1 = _mm_unpackhi_epi32(r0, r1);
    let t2 = _mm_unpacklo_epi32(r2, r3);
    let t3 = _mm_unpackhi_epi32(r2, r3);
    let c0 = _mm_unpacklo_epi64(t0, t2);
    let c1 = _mm_unpackhi_epi64(t0, t2);
    let c2 = _mm_unpacklo_epi64(t1, t3);
    let c3 = _mm_unpackhi_epi64(t1, t3);

    // Pack [c0|c2] and [c1|c3]? Better: compute Pass 1 on [c0,c1,c2,c3] -> 4 rows, transpose, Pass 2!
    // Use `_mm256_set1_epi32` / `_mm256_mullo_epi32` by pairing [a1, d1] and [b1, c1] in 256-bit registers:
    let _ = (
        _mm256_add_epi32,
        _mm256_sub_epi32,
        _mm256_mullo_epi32,
        _mm256_set1_epi32,
        _mm256_slli_epi32::<3>,
        _mm256_srai_epi32::<12>,
        _mm256_cmpeq_epi32,
    );
    let a1 = _mm_slli_epi32::<3>(_mm_add_epi32(c0, c3));
    let d1 = _mm_slli_epi32::<3>(_mm_sub_epi32(c0, c3));
    let b1 = _mm_slli_epi32::<3>(_mm_add_epi32(c1, c2));
    let c1v = _mm_slli_epi32::<3>(_mm_sub_epi32(c1, c2));

    let k2217 = _mm_set1_epi32(2217);
    let k5352 = _mm_set1_epi32(5352);
    let p0 = _mm_add_epi32(a1, b1);
    let p2 = _mm_sub_epi32(a1, b1);
    let p1 = _mm_srai_epi32::<12>(_mm_add_epi32(
        _mm_add_epi32(_mm_mullo_epi32(c1v, k2217), _mm_mullo_epi32(d1, k5352)),
        _mm_set1_epi32(14500),
    ));
    let p3 = _mm_srai_epi32::<12>(_mm_add_epi32(
        _mm_sub_epi32(_mm_mullo_epi32(d1, k2217), _mm_mullo_epi32(c1v, k5352)),
        _mm_set1_epi32(7500),
    ));

    // Transpose Pass-1 cols -> rows:
    let s0 = _mm_unpacklo_epi32(p0, p1);
    let s1 = _mm_unpackhi_epi32(p0, p1);
    let s2 = _mm_unpacklo_epi32(p2, p3);
    let s3 = _mm_unpackhi_epi32(p2, p3);
    let m0 = _mm_unpacklo_epi64(s0, s2);
    let m1 = _mm_unpackhi_epi64(s0, s2);
    let m2 = _mm_unpacklo_epi64(s1, s3);
    let m3 = _mm_unpackhi_epi64(s1, s3);

    // Pass 2:
    let a2 = _mm_add_epi32(m0, m3);
    let d2 = _mm_sub_epi32(m0, m3);
    let b2 = _mm_add_epi32(m1, m2);
    let c2v = _mm_sub_epi32(m1, m2);
    let o0 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_add_epi32(a2, b2), _mm_set1_epi32(7)));
    let o2 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_sub_epi32(a2, b2), _mm_set1_epi32(7)));
    let d2_nz = _mm_add_epi32(_mm_set1_epi32(1), _mm_cmpeq_epi32(d2, _mm_set1_epi32(0)));
    let o1 = _mm_add_epi32(
        _mm_srai_epi32::<16>(_mm_add_epi32(
            _mm_add_epi32(_mm_mullo_epi32(c2v, k2217), _mm_mullo_epi32(d2, k5352)),
            _mm_set1_epi32(12000),
        )),
        d2_nz,
    );
    let o3 = _mm_srai_epi32::<16>(_mm_add_epi32(
        _mm_sub_epi32(_mm_mullo_epi32(d2, k2217), _mm_mullo_epi32(c2v, k5352)),
        _mm_set1_epi32(51000),
    ));
    // SAFETY: `out` is a uniquely borrowed `[i32; 16]` (64-byte) array; offsets `0, 4, 8, 12` write 16 bytes each in bounds.
    unsafe {
        _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), o0);
        _mm_storeu_si128(out.as_mut_ptr().add(4).cast::<__m128i>(), o1);
        _mm_storeu_si128(out.as_mut_ptr().add(8).cast::<__m128i>(), o2);
        _mm_storeu_si128(out.as_mut_ptr().add(12).cast::<__m128i>(), o3);
    }
}

/// Compute 4x4 VP8 forward integer DCT using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_vp8_fdct4x4(res: &[i32; 16], out: &mut [i32; 16]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_mullo_epi32, _mm_set1_epi32,
        _mm_slli_epi32, _mm_srai_epi32, _mm_storeu_si128, _mm_sub_epi32, _mm_unpackhi_epi32,
        _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };

    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 16-byte load at offset `0` is in bounds.
    let r0 = unsafe { _mm_loadu_si128(res.as_ptr().cast::<__m128i>()) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 16-byte load at offset `4` is in bounds.
    let r1 = unsafe { _mm_loadu_si128(res.as_ptr().add(4).cast::<__m128i>()) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 16-byte load at offset `8` is in bounds.
    let r2 = unsafe { _mm_loadu_si128(res.as_ptr().add(8).cast::<__m128i>()) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); unaligned 16-byte load at offset `12` is in bounds.
    let r3 = unsafe { _mm_loadu_si128(res.as_ptr().add(12).cast::<__m128i>()) };

    let t0 = _mm_unpacklo_epi32(r0, r1);
    let t1 = _mm_unpackhi_epi32(r0, r1);
    let t2 = _mm_unpacklo_epi32(r2, r3);
    let t3 = _mm_unpackhi_epi32(r2, r3);
    let c0 = _mm_unpacklo_epi64(t0, t2);
    let c1 = _mm_unpackhi_epi64(t0, t2);
    let c2 = _mm_unpacklo_epi64(t1, t3);
    let c3 = _mm_unpackhi_epi64(t1, t3);

    let a1 = _mm_slli_epi32::<3>(_mm_add_epi32(c0, c3));
    let d1 = _mm_slli_epi32::<3>(_mm_sub_epi32(c0, c3));
    let b1 = _mm_slli_epi32::<3>(_mm_add_epi32(c1, c2));
    let c1v = _mm_slli_epi32::<3>(_mm_sub_epi32(c1, c2));

    let k2217 = _mm_set1_epi32(2217);
    let k5352 = _mm_set1_epi32(5352);
    let p0 = _mm_add_epi32(a1, b1);
    let p2 = _mm_sub_epi32(a1, b1);
    let p1 = _mm_srai_epi32::<12>(_mm_add_epi32(
        _mm_add_epi32(_mm_mullo_epi32(c1v, k2217), _mm_mullo_epi32(d1, k5352)),
        _mm_set1_epi32(14500),
    ));
    let p3 = _mm_srai_epi32::<12>(_mm_add_epi32(
        _mm_sub_epi32(_mm_mullo_epi32(d1, k2217), _mm_mullo_epi32(c1v, k5352)),
        _mm_set1_epi32(7500),
    ));

    let s0 = _mm_unpacklo_epi32(p0, p1);
    let s1 = _mm_unpackhi_epi32(p0, p1);
    let s2 = _mm_unpacklo_epi32(p2, p3);
    let s3 = _mm_unpackhi_epi32(p2, p3);
    let m0 = _mm_unpacklo_epi64(s0, s2);
    let m1 = _mm_unpackhi_epi64(s0, s2);
    let m2 = _mm_unpacklo_epi64(s1, s3);
    let m3 = _mm_unpackhi_epi64(s1, s3);

    let a2 = _mm_add_epi32(m0, m3);
    let d2 = _mm_sub_epi32(m0, m3);
    let b2 = _mm_add_epi32(m1, m2);
    let c2v = _mm_sub_epi32(m1, m2);
    let o0 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_add_epi32(a2, b2), _mm_set1_epi32(7)));
    let o2 = _mm_srai_epi32::<4>(_mm_add_epi32(_mm_sub_epi32(a2, b2), _mm_set1_epi32(7)));
    let d2_nz = _mm_add_epi32(_mm_set1_epi32(1), _mm_cmpeq_epi32(d2, _mm_set1_epi32(0)));
    let o1 = _mm_add_epi32(
        _mm_srai_epi32::<16>(_mm_add_epi32(
            _mm_add_epi32(_mm_mullo_epi32(c2v, k2217), _mm_mullo_epi32(d2, k5352)),
            _mm_set1_epi32(12000),
        )),
        d2_nz,
    );
    let o3 = _mm_srai_epi32::<16>(_mm_add_epi32(
        _mm_sub_epi32(_mm_mullo_epi32(d2, k2217), _mm_mullo_epi32(c2v, k5352)),
        _mm_set1_epi32(51000),
    ));
    // SAFETY: `out` is a uniquely borrowed `[i32; 16]` (64-byte) array; offsets `0, 4, 8, 12` write 16 bytes each in bounds.
    unsafe {
        _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), o0);
        _mm_storeu_si128(out.as_mut_ptr().add(4).cast::<__m128i>(), o1);
        _mm_storeu_si128(out.as_mut_ptr().add(8).cast::<__m128i>(), o2);
        _mm_storeu_si128(out.as_mut_ptr().add(12).cast::<__m128i>(), o3);
    }
}

/// Compute 4x4 VP8 forward integer DCT using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_fdct4x4(res: &[i32; 16], out: &mut [i32; 16]) {
    use core::arch::aarch64::{
        vaddq_s32, vceqzq_s32, vdupq_n_s32, vld1q_s32, vmlaq_n_s32, vmulq_n_s32, vshlq_n_s32,
        vshrq_n_s32, vst1q_s32, vsubq_s32, vtrn1q_s32, vtrn2q_s32, vuzp1q_s64, vuzp2q_s64,
    };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); `vld1q_s32` reads 4 `i32`s at offset `0` in bounds.
    let r0 = unsafe { vld1q_s32(res.as_ptr()) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); `vld1q_s32` reads 4 `i32`s at offset `4` in bounds.
    let r1 = unsafe { vld1q_s32(res.as_ptr().add(4)) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); `vld1q_s32` reads 4 `i32`s at offset `8` in bounds.
    let r2 = unsafe { vld1q_s32(res.as_ptr().add(8)) };
    // SAFETY: `res` is `[i32; 16]` (64 bytes); `vld1q_s32` reads 4 `i32`s at offset `12` in bounds.
    let r3 = unsafe { vld1q_s32(res.as_ptr().add(12)) };
    let transpose = |a, b, c, d| {
        let ab0 = vtrn1q_s32(a, b);
        let ab1 = vtrn2q_s32(a, b);
        let cd0 = vtrn1q_s32(c, d);
        let cd1 = vtrn2q_s32(c, d);
        (
            core::arch::aarch64::vreinterpretq_s32_s64(vuzp1q_s64(
                core::arch::aarch64::vreinterpretq_s64_s32(ab0),
                core::arch::aarch64::vreinterpretq_s64_s32(cd0),
            )),
            core::arch::aarch64::vreinterpretq_s32_s64(vuzp1q_s64(
                core::arch::aarch64::vreinterpretq_s64_s32(ab1),
                core::arch::aarch64::vreinterpretq_s64_s32(cd1),
            )),
            core::arch::aarch64::vreinterpretq_s32_s64(vuzp2q_s64(
                core::arch::aarch64::vreinterpretq_s64_s32(ab0),
                core::arch::aarch64::vreinterpretq_s64_s32(cd0),
            )),
            core::arch::aarch64::vreinterpretq_s32_s64(vuzp2q_s64(
                core::arch::aarch64::vreinterpretq_s64_s32(ab1),
                core::arch::aarch64::vreinterpretq_s64_s32(cd1),
            )),
        )
    };
    let (c0, c1, c2, c3) = transpose(r0, r1, r2, r3);
    let a1 = vshlq_n_s32::<3>(vaddq_s32(c0, c3));
    let d1 = vshlq_n_s32::<3>(vsubq_s32(c0, c3));
    let b1 = vshlq_n_s32::<3>(vaddq_s32(c1, c2));
    let c1v = vshlq_n_s32::<3>(vsubq_s32(c1, c2));
    let p0 = vaddq_s32(a1, b1);
    let p2 = vsubq_s32(a1, b1);
    let p1 = vshrq_n_s32::<12>(vaddq_s32(
        vmlaq_n_s32(vmulq_n_s32(c1v, 2217), d1, 5352),
        vdupq_n_s32(14500),
    ));
    let p3 = vshrq_n_s32::<12>(vaddq_s32(
        vmlaq_n_s32(vmulq_n_s32(d1, 2217), c1v, -5352),
        vdupq_n_s32(7500),
    ));
    let (m0, m1, m2, m3) = transpose(p0, p1, p2, p3);
    let a2 = vaddq_s32(m0, m3);
    let d2 = vsubq_s32(m0, m3);
    let b2 = vaddq_s32(m1, m2);
    let c2v = vsubq_s32(m1, m2);
    let o0 = vshrq_n_s32::<4>(vaddq_s32(vaddq_s32(a2, b2), vdupq_n_s32(7)));
    let o2 = vshrq_n_s32::<4>(vaddq_s32(vsubq_s32(a2, b2), vdupq_n_s32(7)));
    let d2_nz = vaddq_s32(
        vdupq_n_s32(1),
        core::arch::aarch64::vreinterpretq_s32_u32(vceqzq_s32(d2)),
    );
    let o1 = vaddq_s32(
        vshrq_n_s32::<16>(vaddq_s32(
            vmlaq_n_s32(vmulq_n_s32(c2v, 2217), d2, 5352),
            vdupq_n_s32(12000),
        )),
        d2_nz,
    );
    let o3 = vshrq_n_s32::<16>(vaddq_s32(
        vmlaq_n_s32(vmulq_n_s32(d2, 2217), c2v, -5352),
        vdupq_n_s32(51000),
    ));
    // SAFETY: `out` is a uniquely borrowed `[i32; 16]` (64-byte) array; offsets `0, 4, 8, 12` store 16 bytes each in bounds.
    unsafe {
        vst1q_s32(out.as_mut_ptr(), o0);
        vst1q_s32(out.as_mut_ptr().add(4), o1);
        vst1q_s32(out.as_mut_ptr().add(8), o2);
        vst1q_s32(out.as_mut_ptr().add(12), o3);
    }
}

/// Compute Sum of Squared Errors (`SSE`) between two 4x4 8-bit blocks using the highest detected [`SimdLevel`].
#[must_use]
#[inline]
pub fn vp8_sse4x4(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    vp8_sse4x4_with_level(a, a_stride, b, b_stride, SimdLevel::detect())
}

/// Compute 4x4 `SSE` using an explicit [`SimdLevel`].
#[must_use]
pub fn vp8_sse4x4_with_level(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    level: SimdLevel,
) -> u32 {
    if !check_rect_bounds(a.len(), a_stride, 4, 4) || !check_rect_bounds(b.len(), b_stride, 4, 4) {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && std::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: `sse4.1` CPU support verified above; `check_rect_bounds(..., 4, 4)` holds for `a` and `b`.
        return unsafe { sse41_vp8_sse4x4(a, a_stride, b, b_stride) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `N == 4` and `check_rect_bounds(..., 4, 4)` holds for `a` and `b`.
        return unsafe { neon_vp8_sse_nxn::<4>(a, a_stride, b, b_stride) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    scalar_vp8_sse_nxn::<4>(a, a_stride, b, b_stride)
}

/// Compute Sum of Absolute Differences (`SAD`) between two 4x4 8-bit blocks using [`SimdLevel::detect`].
#[must_use]
#[inline]
pub fn vp8_sad4x4(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    vp8_sad4x4_with_level(a, a_stride, b, b_stride, SimdLevel::detect())
}

/// Compute 4x4 `SAD` using an explicit [`SimdLevel`].
#[must_use]
pub fn vp8_sad4x4_with_level(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    level: SimdLevel,
) -> u32 {
    if !check_rect_bounds(a.len(), a_stride, 4, 4) || !check_rect_bounds(b.len(), b_stride, 4, 4) {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && std::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: `sse4.1` CPU support verified above; `check_rect_bounds(..., 4, 4)` holds for `a` and `b`.
        return unsafe { sse41_vp8_sad4x4(a, a_stride, b, b_stride) };
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `N == 4` and `check_rect_bounds(..., 4, 4)` holds for `a` and `b`.
        return unsafe { neon_vp8_sad_nxn::<4>(a, a_stride, b, b_stride) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    scalar_vp8_sad_nxn::<4>(a, a_stride, b, b_stride)
}

/// Compute Sum of Squared Errors (`SSE`) between two 16x16 8-bit blocks using [`SimdLevel::detect`].
#[must_use]
#[inline]
pub fn vp8_sse16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    vp8_sse16x16_with_level(a, a_stride, b, b_stride, SimdLevel::detect())
}

/// Compute 16x16 `SSE` using an explicit [`SimdLevel`].
#[must_use]
pub fn vp8_sse16x16_with_level(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    level: SimdLevel,
) -> u32 {
    if !check_rect_bounds(a.len(), a_stride, 16, 16)
        || !check_rect_bounds(b.len(), b_stride, 16, 16)
    {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
            return unsafe { avx2_vp8_sse16x16(a, a_stride, b, b_stride) };
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
            return unsafe { sse41_vp8_sse16x16(a, a_stride, b, b_stride) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `N == 16` and `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
        return unsafe { neon_vp8_sse_nxn::<16>(a, a_stride, b, b_stride) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    scalar_vp8_sse_nxn::<16>(a, a_stride, b, b_stride)
}

/// Compute Sum of Absolute Differences (`SAD`) between two 16x16 8-bit blocks using [`SimdLevel::detect`].
#[must_use]
#[inline]
pub fn vp8_sad16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    vp8_sad16x16_with_level(a, a_stride, b, b_stride, SimdLevel::detect())
}

/// Compute 16x16 `SAD` using an explicit [`SimdLevel`].
#[must_use]
pub fn vp8_sad16x16_with_level(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    level: SimdLevel,
) -> u32 {
    if !check_rect_bounds(a.len(), a_stride, 16, 16)
        || !check_rect_bounds(b.len(), b_stride, 16, 16)
    {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
            return unsafe { avx2_vp8_sad16x16(a, a_stride, b, b_stride) };
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: `sse4.1` CPU support verified above; `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
            return unsafe { sse41_vp8_sad16x16(a, a_stride, b, b_stride) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `N == 16` and `check_rect_bounds(..., 16, 16)` holds for `a` and `b`.
        return unsafe { neon_vp8_sad_nxn::<16>(a, a_stride, b, b_stride) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;
    scalar_vp8_sad_nxn::<16>(a, a_stride, b, b_stride)
}

#[inline]
fn scalar_vp8_sse_nxn<const N: usize>(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..N {
        let ra = &a[r * a_stride..r * a_stride + N];
        let rb = &b[r * b_stride..r * b_stride + N];
        for c in 0..N {
            let d = i32::from(ra[c]) - i32::from(rb[c]);
            sum += (d * d) as u32;
        }
    }
    sum
}

#[inline]
fn scalar_vp8_sad_nxn<const N: usize>(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..N {
        let ra = &a[r * a_stride..r * a_stride + N];
        let rb = &b[r * b_stride..r * b_stride + N];
        for c in 0..N {
            sum += u32::from(ra[c].abs_diff(rb[c]));
        }
    }
    sum
}

/// Compute 4x4 VP8 sum of squared errors using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 4, 4)` and `check_rect_bounds(b.len(), b_stride, 4, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_vp8_sse4x4(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_cvtepu8_epi16, _mm_madd_epi16, _mm_set_epi32, _mm_storeu_si128,
        _mm_sub_epi16, _mm_unpackhi_epi64,
    };
    // SAFETY: Caller guarantees `check_rect_bounds(..., 4, 4)`, so rows `0..4` each have 4 readable bytes at `k * st..k * st + 4`.
    let (va, vb) = unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let va = _mm_set_epi32(
            ap.add(3 * a_stride).cast::<i32>().read_unaligned(),
            ap.add(2 * a_stride).cast::<i32>().read_unaligned(),
            ap.add(a_stride).cast::<i32>().read_unaligned(),
            ap.cast::<i32>().read_unaligned(),
        );
        let vb = _mm_set_epi32(
            bp.add(3 * b_stride).cast::<i32>().read_unaligned(),
            bp.add(2 * b_stride).cast::<i32>().read_unaligned(),
            bp.add(b_stride).cast::<i32>().read_unaligned(),
            bp.cast::<i32>().read_unaligned(),
        );
        (va, vb)
    };
    let d_lo = _mm_sub_epi16(_mm_cvtepu8_epi16(va), _mm_cvtepu8_epi16(vb));
    let d_hi = _mm_sub_epi16(
        _mm_cvtepu8_epi16(_mm_unpackhi_epi64(va, va)),
        _mm_cvtepu8_epi16(_mm_unpackhi_epi64(vb, vb)),
    );
    let sum = _mm_add_epi32(_mm_madd_epi16(d_lo, d_lo), _mm_madd_epi16(d_hi, d_hi));
    let mut lanes = [0u32; 4];
    // SAFETY: `lanes` is a `[u32; 4]` (16-byte) stack buffer; unaligned 16-byte store is in bounds.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), sum) };
    lanes.iter().sum()
}

/// Compute 4x4 VP8 sum of absolute differences using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 4, 4)` and `check_rect_bounds(b.len(), b_stride, 4, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_vp8_sad4x4(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{_mm_extract_epi32, _mm_sad_epu8, _mm_set_epi32};
    // SAFETY: Caller guarantees `check_rect_bounds(..., 4, 4)`, so rows `0..4` each have 4 readable bytes at `k * st..k * st + 4`.
    let (va, vb) = unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let va = _mm_set_epi32(
            ap.add(3 * a_stride).cast::<i32>().read_unaligned(),
            ap.add(2 * a_stride).cast::<i32>().read_unaligned(),
            ap.add(a_stride).cast::<i32>().read_unaligned(),
            ap.cast::<i32>().read_unaligned(),
        );
        let vb = _mm_set_epi32(
            bp.add(3 * b_stride).cast::<i32>().read_unaligned(),
            bp.add(2 * b_stride).cast::<i32>().read_unaligned(),
            bp.add(b_stride).cast::<i32>().read_unaligned(),
            bp.cast::<i32>().read_unaligned(),
        );
        (va, vb)
    };
    let s = _mm_sad_epu8(va, vb);
    (_mm_extract_epi32::<0>(s) + _mm_extract_epi32::<2>(s)) as u32
}

/// Compute 16x16 VP8 sum of squared errors using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 16, 16)` and `check_rect_bounds(b.len(), b_stride, 16, 16)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_sse16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepu8_epi16,
        _mm256_madd_epi16, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi16,
    };
    let mut acc = _mm256_setzero_si256();
    for r in 0..16 {
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * a_stride + 16 <= a.len()`; unaligned 16-byte load is in bounds.
        let va8 = unsafe { _mm_loadu_si128(a.as_ptr().add(r * a_stride).cast::<__m128i>()) };
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * b_stride + 16 <= b.len()`; unaligned 16-byte load is in bounds.
        let vb8 = unsafe { _mm_loadu_si128(b.as_ptr().add(r * b_stride).cast::<__m128i>()) };
        let va = _mm256_cvtepu8_epi16(va8);
        let vb = _mm256_cvtepu8_epi16(vb8);
        let diff = _mm256_sub_epi16(va, vb);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff, diff));
    }
    let mut lanes = [0u32; 8];
    // SAFETY: `lanes` is a `[u32; 8]` (32-byte) stack buffer; unaligned 32-byte store is in bounds.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc) };
    lanes.iter().sum()
}

/// Compute 16x16 VP8 sum of squared errors using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 16, 16)` and `check_rect_bounds(b.len(), b_stride, 16, 16)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_vp8_sse16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtepu8_epi16, _mm_loadu_si128, _mm_madd_epi16,
        _mm_setzero_si128, _mm_storeu_si128, _mm_sub_epi16, _mm_unpackhi_epi64,
    };
    let mut acc = _mm_setzero_si128();
    for r in 0..16 {
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * a_stride + 16 <= a.len()`; unaligned 16-byte load is in bounds.
        let va = unsafe { _mm_loadu_si128(a.as_ptr().add(r * a_stride).cast::<__m128i>()) };
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * b_stride + 16 <= b.len()`; unaligned 16-byte load is in bounds.
        let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(r * b_stride).cast::<__m128i>()) };
        let d_lo = _mm_sub_epi16(_mm_cvtepu8_epi16(va), _mm_cvtepu8_epi16(vb));
        let d_hi = _mm_sub_epi16(
            _mm_cvtepu8_epi16(_mm_unpackhi_epi64(va, va)),
            _mm_cvtepu8_epi16(_mm_unpackhi_epi64(vb, vb)),
        );
        acc = _mm_add_epi32(acc, _mm_madd_epi16(d_lo, d_lo));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(d_hi, d_hi));
    }
    let mut lanes = [0u32; 4];
    // SAFETY: `lanes` is a `[u32; 4]` (16-byte) stack buffer; unaligned 16-byte store is in bounds.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
    lanes.iter().sum()
}

/// Compute 16x16 VP8 sum of absolute differences using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 16, 16)` and `check_rect_bounds(b.len(), b_stride, 16, 16)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_sad16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi64, _mm256_loadu2_m128i, _mm256_sad_epu8,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let mut acc = _mm256_setzero_si256();
    for r in (0..16).step_by(2) {
        // SAFETY: `r + 1 < 16` and `check_rect_bounds(..., 16, 16)` ensures rows `r` and `r + 1` each have 16 readable bytes in `a`.
        let va = unsafe {
            _mm256_loadu2_m128i(
                a.as_ptr().add((r + 1) * a_stride).cast::<__m128i>(),
                a.as_ptr().add(r * a_stride).cast::<__m128i>(),
            )
        };
        // SAFETY: `r + 1 < 16` and `check_rect_bounds(..., 16, 16)` ensures rows `r` and `r + 1` each have 16 readable bytes in `b`.
        let vb = unsafe {
            _mm256_loadu2_m128i(
                b.as_ptr().add((r + 1) * b_stride).cast::<__m128i>(),
                b.as_ptr().add(r * b_stride).cast::<__m128i>(),
            )
        };
        let _ = _mm_loadu_si128;
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
    }
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` is a `[u64; 4]` (32-byte) stack buffer; unaligned 32-byte store is in bounds.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc) };
    lanes.iter().sum::<u64>() as u32
}

/// Compute 16x16 VP8 sum of absolute differences using SSE4.1.
///
/// # Safety
/// - The CPU must support the `sse4.1` target feature.
/// - `check_rect_bounds(a.len(), a_stride, 16, 16)` and `check_rect_bounds(b.len(), b_stride, 16, 16)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_vp8_sad16x16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize) -> u32 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi64, _mm_loadu_si128, _mm_sad_epu8, _mm_setzero_si128, _mm_storeu_si128,
    };
    let mut acc = _mm_setzero_si128();
    for r in 0..16 {
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * a_stride + 16 <= a.len()`; unaligned 16-byte load is in bounds.
        let va = unsafe { _mm_loadu_si128(a.as_ptr().add(r * a_stride).cast::<__m128i>()) };
        // SAFETY: `r < 16` and `check_rect_bounds(..., 16, 16)` ensures `r * b_stride + 16 <= b.len()`; unaligned 16-byte load is in bounds.
        let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(r * b_stride).cast::<__m128i>()) };
        acc = _mm_add_epi64(acc, _mm_sad_epu8(va, vb));
    }
    let mut lanes = [0u64; 2];
    // SAFETY: `lanes` is a `[u64; 2]` (16-byte) stack buffer; unaligned 16-byte store is in bounds.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
    (lanes[0] + lanes[1]) as u32
}

/// Compute `N x N` (`N == 4` or `N == 16`) VP8 sum of squared errors using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `N` must be `4` or `16`.
/// - `check_rect_bounds(a.len(), a_stride, N, N)` and `check_rect_bounds(b.len(), b_stride, N, N)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_sse_nxn<const N: usize>(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
) -> u32 {
    use core::arch::aarch64::{
        vabd_u8, vabdq_u8, vaddq_u32, vaddvq_u32, vdup_n_u64, vdupq_n_u32, vget_high_u8,
        vget_low_u8, vget_low_u16, vld1q_u8, vmovl_u16, vmull_u8, vpaddlq_u16, vreinterpret_u8_u64,
    };
    const {
        assert!(N == 4 || N == 16);
    }
    let mut acc = vdupq_n_u32(0);
    for r in 0..N {
        if N == 16 {
            // SAFETY: `N == 16` and `check_rect_bounds(..., 16, 16)` ensures `r * a_stride + 16 <= a.len()`; `vld1q_u8` reads 16 bytes in bounds.
            let va = unsafe { vld1q_u8(a.as_ptr().add(r * a_stride)) };
            // SAFETY: `N == 16` and `check_rect_bounds(..., 16, 16)` ensures `r * b_stride + 16 <= b.len()`; `vld1q_u8` reads 16 bytes in bounds.
            let vb = unsafe { vld1q_u8(b.as_ptr().add(r * b_stride)) };
            let d = vabdq_u8(va, vb);
            let sq_lo = vmull_u8(vget_low_u8(d), vget_low_u8(d));
            let sq_hi = vmull_u8(vget_high_u8(d), vget_high_u8(d));
            acc = vaddq_u32(acc, vpaddlq_u16(sq_lo));
            acc = vaddq_u32(acc, vpaddlq_u16(sq_hi));
        } else {
            let ra = r * a_stride;
            let rb = r * b_stride;
            // Read strictly 4 bytes per row so row `r = 3` never loads out-of-bounds memory.
            // SAFETY: `N == 4` and `check_rect_bounds(..., 4, 4)` ensures `ra + 4 <= a.len()` and `rb + 4 <= b.len()`.
            let (wa, wb) = unsafe {
                (
                    u32::from_ne_bytes([
                        *a.get_unchecked(ra),
                        *a.get_unchecked(ra + 1),
                        *a.get_unchecked(ra + 2),
                        *a.get_unchecked(ra + 3),
                    ]),
                    u32::from_ne_bytes([
                        *b.get_unchecked(rb),
                        *b.get_unchecked(rb + 1),
                        *b.get_unchecked(rb + 2),
                        *b.get_unchecked(rb + 3),
                    ]),
                )
            };
            let va = vreinterpret_u8_u64(vdup_n_u64(u64::from(wa)));
            let vb = vreinterpret_u8_u64(vdup_n_u64(u64::from(wb)));
            let d = vabd_u8(va, vb);
            let sq = vmull_u8(d, d);
            let lo4 = vget_low_u16(sq);
            acc = vaddq_u32(acc, vmovl_u16(lo4));
        }
    }
    vaddvq_u32(acc)
}

/// Compute `N x N` (`N == 4` or `N == 16`) VP8 sum of absolute differences using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `N` must be `4` or `16`.
/// - `check_rect_bounds(a.len(), a_stride, N, N)` and `check_rect_bounds(b.len(), b_stride, N, N)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_sad_nxn<const N: usize>(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
) -> u32 {
    use core::arch::aarch64::{
        vabd_u8, vabdq_u8, vaddq_u32, vaddvq_u32, vdup_n_u64, vdupq_n_u32, vld1q_u8, vmovl_u16,
        vpaddl_u8, vpaddlq_u8, vpaddlq_u16, vreinterpret_u8_u64,
    };
    const {
        assert!(N == 4 || N == 16);
    }
    let mut acc = vdupq_n_u32(0);
    for r in 0..N {
        if N == 16 {
            // SAFETY: `N == 16` and `check_rect_bounds(..., 16, 16)` ensures `r * a_stride + 16 <= a.len()`; `vld1q_u8` reads 16 bytes in bounds.
            let va = unsafe { vld1q_u8(a.as_ptr().add(r * a_stride)) };
            // SAFETY: `N == 16` and `check_rect_bounds(..., 16, 16)` ensures `r * b_stride + 16 <= b.len()`; `vld1q_u8` reads 16 bytes in bounds.
            let vb = unsafe { vld1q_u8(b.as_ptr().add(r * b_stride)) };
            let d = vabdq_u8(va, vb);
            acc = vaddq_u32(acc, vpaddlq_u16(vpaddlq_u8(d)));
        } else {
            let ra = r * a_stride;
            let rb = r * b_stride;
            // Zero-extending 4 bytes into lanes `0..4` (`4..8 == 0`) avoids OOB reads and corrupted SAD lanes.
            // SAFETY: `N == 4` and `check_rect_bounds(..., 4, 4)` ensures `ra + 4 <= a.len()` and `rb + 4 <= b.len()`.
            let (wa, wb) = unsafe {
                (
                    u32::from_ne_bytes([
                        *a.get_unchecked(ra),
                        *a.get_unchecked(ra + 1),
                        *a.get_unchecked(ra + 2),
                        *a.get_unchecked(ra + 3),
                    ]),
                    u32::from_ne_bytes([
                        *b.get_unchecked(rb),
                        *b.get_unchecked(rb + 1),
                        *b.get_unchecked(rb + 2),
                        *b.get_unchecked(rb + 3),
                    ]),
                )
            };
            let va = vreinterpret_u8_u64(vdup_n_u64(u64::from(wa)));
            let vb = vreinterpret_u8_u64(vdup_n_u64(u64::from(wb)));
            let d = vabd_u8(va, vb);
            let p16 = vpaddl_u8(d);
            acc = vaddq_u32(acc, vmovl_u16(p16));
        }
    }
    vaddvq_u32(acc)
}

// ============================================================================
// VP8 YUV -> RGB / RGBA (libwebp MultHi + 4:2:0 Bilinear Upsampling)
// ============================================================================

/// Convert full-resolution planar `Y`, `U`, `V` slices into packed `RGB` (`3 * n` bytes) matching
/// `libwebp` `VP8YuvToRgb` (`MultHi(v, c) = (v * c) >> 8`, `>> 6`, `VP8Clip8`) using [`SimdLevel::detect`].
#[inline]
pub fn vp8_yuv_to_rgb_planar(y: &[u8], u: &[u8], v: &[u8], rgb: &mut [u8]) {
    vp8_yuv_to_rgb_planar_with_level(y, u, v, rgb, SimdLevel::detect());
}

/// Convert full-resolution planar `Y`, `U`, `V` into packed `RGB` using an explicit [`SimdLevel`].
pub fn vp8_yuv_to_rgb_planar_with_level(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    rgb: &mut [u8],
    level: SimdLevel,
) {
    let n = y.len().min(u.len()).min(v.len()).min(rgb.len() / 3);
    if n == 0 {
        return;
    }
    vp8_yuv_to_packed_dispatch(&y[..n], &u[..n], &v[..n], None, &mut rgb[..n * 3], 3, level);
}

/// Convert full-resolution planar `Y`, `U`, `V` (and optional `alpha` plane, defaulting to `255`)
/// into packed `RGBA` (`4 * n` bytes) matching `libwebp` `VP8YuvToRgba` using [`SimdLevel::detect`].
#[inline]
pub fn vp8_yuv_to_rgba_planar(y: &[u8], u: &[u8], v: &[u8], alpha: Option<&[u8]>, rgba: &mut [u8]) {
    vp8_yuv_to_rgba_planar_with_level(y, u, v, alpha, rgba, SimdLevel::detect());
}

/// Convert full-resolution planar `Y`, `U`, `V` (plus optional `alpha`) into packed `RGBA`
/// using an explicit [`SimdLevel`].
pub fn vp8_yuv_to_rgba_planar_with_level(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    rgba: &mut [u8],
    level: SimdLevel,
) {
    let mut n = y.len().min(u.len()).min(v.len()).min(rgba.len() / 4);
    let alpha_slice = alpha.map(|a| {
        n = n.min(a.len());
        &a[..n]
    });
    if n == 0 {
        return;
    }
    vp8_yuv_to_packed_dispatch(
        &y[..n],
        &u[..n],
        &v[..n],
        alpha_slice,
        &mut rgba[..n * 4],
        4,
        level,
    );
}

fn vp8_yuv_to_packed_dispatch(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
    level: SimdLevel,
) {
    let n = y.len();
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `y, u, v, alpha` (if present) have `n` bytes and `out` has `n * bpp` bytes.
            unsafe { avx2_vp8_yuv_to_packed(y, u, v, alpha, out, bpp) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `y, u, v, alpha` have `n` bytes and `out` has `n * bpp` bytes.
            unsafe { sse41_vp8_yuv_to_packed(y, u, v, alpha, out, bpp) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `y, u, v, alpha` have `n` bytes and `out` has `n * bpp` bytes.
        unsafe { neon_vp8_yuv_to_packed(y, u, v, alpha, out, bpp) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_vp8_yuv_to_packed(y, u, v, alpha, out, bpp);
}

#[inline]
const fn vp8_mult_hi(v: u8, c: i32) -> i32 {
    ((v as i32) * c) >> 8
}

#[inline]
fn scalar_vp8_yuv_to_packed(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
) {
    for idx in 0..y.len() {
        let y_off = vp8_mult_hi(y[idx], 19077);
        let red = (y_off + vp8_mult_hi(v[idx], 26149) - 14234) >> 6;
        let green = (y_off - vp8_mult_hi(u[idx], 6419) - vp8_mult_hi(v[idx], 13320) + 8708) >> 6;
        let blue = (y_off + vp8_mult_hi(u[idx], 33050) - 17685) >> 6;
        let dst = &mut out[idx * bpp..idx * bpp + bpp];
        dst[0] = clamp_u8(red);
        dst[1] = clamp_u8(green);
        dst[2] = clamp_u8(blue);
        if bpp == 4 {
            dst[3] = alpha.map_or(255, |alpha_slice| alpha_slice[idx]);
        }
    }
}

/// Convert planar VP8 `Y, U, V` (and optional `alpha`) into packed `RGB`/`RGBA` using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `u.len() >= y.len()`, `v.len() >= y.len()`, `alpha` (if `Some`) has length `>= y.len()`,
///   `bpp` is `3` or `4`, and `out.len() >= y.len() * bpp`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_yuv_to_packed(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm_storeu_si128, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepu8_epi16, _mm256_mulhi_epu16, _mm256_packs_epi32,
        _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_slli_epi16, _mm256_srai_epi32, _mm256_sub_epi32, _mm256_unpackhi_epi8,
        _mm256_unpackhi_epi16, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16,
    };

    let k_y = _mm256_set1_epi16(19077);
    let k_vr = _mm256_set1_epi16(26149);
    let k_ug = _mm256_set1_epi16(6419);
    let k_vg = _mm256_set1_epi16(13320);
    let k_ub = _mm256_set1_epi16(33050u16 as i16);
    let off_r = _mm256_set1_epi32(-14234);
    let off_g = _mm256_set1_epi32(8708);
    let off_b = _mm256_set1_epi32(-17685);
    let zero = _mm256_set1_epi16(0);

    let len = y.len();
    let mut idx = 0usize;
    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len == y.len()`; unaligned 16-byte load is in bounds.
        let y_raw = unsafe { _mm_loadu_si128(y.as_ptr().add(idx).cast::<__m128i>()) };
        // SAFETY: `idx + 16 <= len <= u.len()`; unaligned 16-byte load is in bounds.
        let u_raw = unsafe { _mm_loadu_si128(u.as_ptr().add(idx).cast::<__m128i>()) };
        // SAFETY: `idx + 16 <= len <= v.len()`; unaligned 16-byte load is in bounds.
        let v_raw = unsafe { _mm_loadu_si128(v.as_ptr().add(idx).cast::<__m128i>()) };
        let y16 = _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(y_raw));
        let u16 = _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(u_raw));
        let v16 = _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(v_raw));

        let y_off = _mm256_mulhi_epu16(y16, k_y);
        let vr = _mm256_mulhi_epu16(v16, k_vr);
        let ug = _mm256_mulhi_epu16(u16, k_ug);
        let vg = _mm256_mulhi_epu16(v16, k_vg);
        let ub = _mm256_mulhi_epu16(u16, k_ub);

        let y_l = _mm256_unpacklo_epi16(y_off, zero);
        let y_h = _mm256_unpackhi_epi16(y_off, zero);
        let vr_l = _mm256_unpacklo_epi16(vr, zero);
        let vr_h = _mm256_unpackhi_epi16(vr, zero);
        let ug_l = _mm256_unpacklo_epi16(ug, zero);
        let ug_h = _mm256_unpackhi_epi16(ug, zero);
        let vg_l = _mm256_unpacklo_epi16(vg, zero);
        let vg_h = _mm256_unpackhi_epi16(vg, zero);
        let ub_l = _mm256_unpacklo_epi16(ub, zero);
        let ub_h = _mm256_unpackhi_epi16(ub, zero);

        let r_l = _mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_add_epi32(y_l, vr_l), off_r));
        let r_h = _mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_add_epi32(y_h, vr_h), off_r));
        let g_l = _mm256_srai_epi32::<6>(_mm256_add_epi32(
            _mm256_sub_epi32(_mm256_sub_epi32(y_l, ug_l), vg_l),
            off_g,
        ));
        let g_h = _mm256_srai_epi32::<6>(_mm256_add_epi32(
            _mm256_sub_epi32(_mm256_sub_epi32(y_h, ug_h), vg_h),
            off_g,
        ));
        let b_l = _mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_add_epi32(y_l, ub_l), off_b));
        let b_h = _mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_add_epi32(y_h, ub_h), off_b));

        // Note: `_mm256_packs_epi32` + `_mm256_packus_epi16` packs [0..7 | 8..15] into lane 0 and lane 1 of `__m256i`!
        let r8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
            _mm256_packs_epi32(r_l, r_h),
            zero,
        ));
        let g8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
            _mm256_packs_epi32(g_l, g_h),
            zero,
        ));
        let b8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
            _mm256_packs_epi32(b_l, b_h),
            zero,
        ));

        let rl = _mm256_castsi256_si128(r8);
        let gl = _mm256_castsi256_si128(g8);
        let bl = _mm256_castsi256_si128(b8);
        if bpp == 3 {
            // SAFETY: `avx2` implies `sse4.1,ssse3`; `idx + 16 <= len` and `out.len() >= len * 3` guarantee 48 writable bytes at `out + idx * 3`.
            unsafe {
                crate::jpeg_simd::sse41_store_planar_rgb_16(
                    rl,
                    gl,
                    bl,
                    out.as_mut_ptr().add(idx * 3),
                );
            }
        } else {
            let a_v = match alpha {
                Some(alpha_slice) => {
                    // SAFETY: `idx + 16 <= len <= alpha_slice.len()`; unaligned 16-byte load is in bounds.
                    unsafe { _mm_loadu_si128(alpha_slice.as_ptr().add(idx).cast::<__m128i>()) }
                }
                None => core::arch::x86_64::_mm_set1_epi8(-1i8),
            };
            let _ = (_mm256_unpacklo_epi8, _mm256_unpackhi_epi8, _mm_storeu_si128);
            // SAFETY: `avx2` implies `sse4.1,ssse3`; `idx + 16 <= len` and `out.len() >= len * 4` guarantee 64 writable bytes at `out + idx * 4`.
            unsafe {
                sse41_store_planar_rgba_16(rl, gl, bl, a_v, out.as_mut_ptr().add(idx * 4));
            }
        }
        let _ = core::mem::size_of::<__m256i>();
        idx += 16;
    }
    scalar_vp8_yuv_to_packed(
        &y[idx..],
        &u[idx..],
        &v[idx..],
        alpha.map(|alpha_slice| &alpha_slice[idx..]),
        &mut out[idx * bpp..],
        bpp,
    );
}

/// Interleave and store 16 `R, G, B, A` pixels (`64` bytes) to `dst` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `dst` must be valid for 64 unaligned writable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_store_planar_rgba_16(
    r: core::arch::x86_64::__m128i,
    g: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    a: core::arch::x86_64::__m128i,
    dst: *mut u8,
) {
    use core::arch::x86_64::{
        __m128i, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpacklo_epi8,
        _mm_unpacklo_epi16,
    };
    let rg_lo = _mm_unpacklo_epi8(r, g);
    let rg_hi = _mm_unpackhi_epi8(r, g);
    let ba_lo = _mm_unpacklo_epi8(b, a);
    let ba_hi = _mm_unpackhi_epi8(b, a);
    // SAFETY: Caller guarantees `dst..dst + 64` is uniquely writable; four unaligned 16-byte stores are in bounds.
    unsafe {
        _mm_storeu_si128(dst.cast::<__m128i>(), _mm_unpacklo_epi16(rg_lo, ba_lo));
        _mm_storeu_si128(
            dst.add(16).cast::<__m128i>(),
            _mm_unpackhi_epi16(rg_lo, ba_lo),
        );
        _mm_storeu_si128(
            dst.add(32).cast::<__m128i>(),
            _mm_unpacklo_epi16(rg_hi, ba_hi),
        );
        _mm_storeu_si128(
            dst.add(48).cast::<__m128i>(),
            _mm_unpackhi_epi16(rg_hi, ba_hi),
        );
    }
}

/// Convert planar VP8 `Y, U, V` (and optional `alpha`) into packed `RGB`/`RGBA` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `u.len() >= y.len()`, `v.len() >= y.len()`, `alpha` (if `Some`) has length `>= y.len()`,
///   `bpp` is `3` or `4`, and `out.len() >= y.len() * bpp`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_vp8_yuv_to_packed(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtepu8_epi16, _mm_loadu_si128, _mm_mulhi_epu16,
        _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32,
        _mm_setzero_si128, _mm_slli_epi16, _mm_srai_epi32, _mm_sub_epi32, _mm_unpackhi_epi16,
        _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    };

    let k_y = _mm_set1_epi16(19077);
    let k_vr = _mm_set1_epi16(26149);
    let k_ug = _mm_set1_epi16(6419);
    let k_vg = _mm_set1_epi16(13320);
    let k_ub = _mm_set1_epi16(33050u16 as i16);
    let off_r = _mm_set1_epi32(-14234);
    let off_g = _mm_set1_epi32(8708);
    let off_b = _mm_set1_epi32(-17685);
    let zero = _mm_setzero_si128();

    let len = y.len();
    let mut idx = 0usize;
    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len == y.len()`; unaligned 16-byte load is in bounds.
        let yr = unsafe { _mm_loadu_si128(y.as_ptr().add(idx).cast::<__m128i>()) };
        // SAFETY: `idx + 16 <= len <= u.len()`; unaligned 16-byte load is in bounds.
        let ur = unsafe { _mm_loadu_si128(u.as_ptr().add(idx).cast::<__m128i>()) };
        // SAFETY: `idx + 16 <= len <= v.len()`; unaligned 16-byte load is in bounds.
        let vr_in = unsafe { _mm_loadu_si128(v.as_ptr().add(idx).cast::<__m128i>()) };

        let conv8 = |yh: __m128i, uh: __m128i, vh: __m128i| -> (__m128i, __m128i, __m128i) {
            let y_off = _mm_mulhi_epu16(_mm_slli_epi16::<8>(_mm_cvtepu8_epi16(yh)), k_y);
            let u_s = _mm_slli_epi16::<8>(_mm_cvtepu8_epi16(uh));
            let v_s = _mm_slli_epi16::<8>(_mm_cvtepu8_epi16(vh));
            let vr = _mm_mulhi_epu16(v_s, k_vr);
            let ug = _mm_mulhi_epu16(u_s, k_ug);
            let vg = _mm_mulhi_epu16(v_s, k_vg);
            let ub = _mm_mulhi_epu16(u_s, k_ub);

            let y_l = _mm_unpacklo_epi16(y_off, zero);
            let y_h = _mm_unpackhi_epi16(y_off, zero);
            let r_l = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_add_epi32(y_l, _mm_unpacklo_epi16(vr, zero)),
                off_r,
            ));
            let r_h = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_add_epi32(y_h, _mm_unpackhi_epi16(vr, zero)),
                off_r,
            ));
            let g_l = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_sub_epi32(
                    _mm_sub_epi32(y_l, _mm_unpacklo_epi16(ug, zero)),
                    _mm_unpacklo_epi16(vg, zero),
                ),
                off_g,
            ));
            let g_h = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_sub_epi32(
                    _mm_sub_epi32(y_h, _mm_unpackhi_epi16(ug, zero)),
                    _mm_unpackhi_epi16(vg, zero),
                ),
                off_g,
            ));
            let b_l = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_add_epi32(y_l, _mm_unpacklo_epi16(ub, zero)),
                off_b,
            ));
            let b_h = _mm_srai_epi32::<6>(_mm_add_epi32(
                _mm_add_epi32(y_h, _mm_unpackhi_epi16(ub, zero)),
                off_b,
            ));
            (
                _mm_packs_epi32(r_l, r_h),
                _mm_packs_epi32(g_l, g_h),
                _mm_packs_epi32(b_l, b_h),
            )
        };

        let (r0, g0, b0) = conv8(yr, ur, vr_in);
        let (r1, g1, b1) = conv8(
            _mm_unpackhi_epi64(yr, yr),
            _mm_unpackhi_epi64(ur, ur),
            _mm_unpackhi_epi64(vr_in, vr_in),
        );
        let r8 = _mm_packus_epi16(r0, r1);
        let g8 = _mm_packus_epi16(g0, g1);
        let b8 = _mm_packus_epi16(b0, b1);
        if bpp == 3 {
            // SAFETY: Caller guarantees `sse4.1,ssse3`; `idx + 16 <= len` and `out.len() >= len * 3` guarantee 48 writable bytes at `out + idx * 3`.
            unsafe {
                crate::jpeg_simd::sse41_store_planar_rgb_16(
                    r8,
                    g8,
                    b8,
                    out.as_mut_ptr().add(idx * 3),
                );
            }
        } else {
            let a8 = match alpha {
                Some(alpha_slice) => {
                    // SAFETY: `idx + 16 <= len <= alpha_slice.len()`; unaligned 16-byte load is in bounds.
                    unsafe { _mm_loadu_si128(alpha_slice.as_ptr().add(idx).cast::<__m128i>()) }
                }
                None => _mm_set1_epi8(-1i8),
            };
            // SAFETY: Caller guarantees `sse4.1,ssse3`; `idx + 16 <= len` and `out.len() >= len * 4` guarantee 64 writable bytes at `out + idx * 4`.
            unsafe { sse41_store_planar_rgba_16(r8, g8, b8, a8, out.as_mut_ptr().add(idx * 4)) };
        }
        idx += 16;
    }
    scalar_vp8_yuv_to_packed(
        &y[idx..],
        &u[idx..],
        &v[idx..],
        alpha.map(|alpha_slice| &alpha_slice[idx..]),
        &mut out[idx * bpp..],
        bpp,
    );
}

/// Convert planar VP8 `Y, U, V` (and optional `alpha`) into packed `RGB`/`RGBA` using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `u.len() >= y.len()`, `v.len() >= y.len()`, `alpha` (if `Some`) has length `>= y.len()`,
///   `bpp` is `3` or `4`, and `out.len() >= y.len() * bpp`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_yuv_to_packed(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
) {
    use core::arch::aarch64::{
        uint8x16x3_t, uint8x16x4_t, vaddq_s32, vcombine_s16, vcombine_u8, vdupq_n_s32, vdupq_n_u8,
        vget_high_u8, vget_low_u8, vld1q_u8, vmovl_u8, vmovl_u16, vmulq_n_s32, vqmovn_s32,
        vqmovun_s16, vreinterpretq_s32_u32, vshrq_n_s32, vst3q_u8, vst4q_u8, vsubq_s32,
    };

    let off_r = vdupq_n_s32(-14234);
    let off_g = vdupq_n_s32(8708);
    let off_b = vdupq_n_s32(-17685);
    let n = y.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == y.len()`; `vld1q_u8` reads 16 bytes in bounds.
        let yv = unsafe { vld1q_u8(y.as_ptr().add(i)) };
        // SAFETY: `i + 16 <= n <= u.len()`; `vld1q_u8` reads 16 bytes in bounds.
        let uv = unsafe { vld1q_u8(u.as_ptr().add(i)) };
        // SAFETY: `i + 16 <= n <= v.len()`; `vld1q_u8` reads 16 bytes in bounds.
        let vv = unsafe { vld1q_u8(v.as_ptr().add(i)) };

        let conv8 = |y8, u8v, v8| {
            let y16 = vmovl_u8(y8);
            let u16 = vmovl_u8(u8v);
            let v16 = vmovl_u8(v8);
            let conv4 = |y32: core::arch::aarch64::int32x4_t,
                         u32v: core::arch::aarch64::int32x4_t,
                         v32: core::arch::aarch64::int32x4_t| {
                let y_off = vshrq_n_s32::<8>(vmulq_n_s32(y32, 19077));
                let vr = vshrq_n_s32::<8>(vmulq_n_s32(v32, 26149));
                let ug = vshrq_n_s32::<8>(vmulq_n_s32(u32v, 6419));
                let vg = vshrq_n_s32::<8>(vmulq_n_s32(v32, 13320));
                let ub = vshrq_n_s32::<8>(vmulq_n_s32(u32v, 33050));
                let r = vshrq_n_s32::<6>(vaddq_s32(vaddq_s32(y_off, vr), off_r));
                let g = vshrq_n_s32::<6>(vaddq_s32(vsubq_s32(vsubq_s32(y_off, ug), vg), off_g));
                let b = vshrq_n_s32::<6>(vaddq_s32(vaddq_s32(y_off, ub), off_b));
                (r, g, b)
            };
            let yl = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_low_u16(y16)));
            let yh = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_high_u16(y16)));
            let ul = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_low_u16(u16)));
            let uh = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_high_u16(u16)));
            let vl = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_low_u16(v16)));
            let vh = vreinterpretq_s32_u32(vmovl_u16(core::arch::aarch64::vget_high_u16(v16)));
            let (rl, gl, bl) = conv4(yl, ul, vl);
            let (rh, gh, bh) = conv4(yh, uh, vh);
            (
                vqmovun_s16(vcombine_s16(vqmovn_s32(rl), vqmovn_s32(rh))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(gl), vqmovn_s32(gh))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(bl), vqmovn_s32(bh))),
            )
        };
        let (rl, gl, bl) = conv8(vget_low_u8(yv), vget_low_u8(uv), vget_low_u8(vv));
        let (rh, gh, bh) = conv8(vget_high_u8(yv), vget_high_u8(uv), vget_high_u8(vv));
        let r8 = vcombine_u8(rl, rh);
        let g8 = vcombine_u8(gl, gh);
        let b8 = vcombine_u8(bl, bh);
        if bpp == 3 {
            // SAFETY: `i + 16 <= n` and `out.len() >= n * 3`; `vst3q_u8` stores 48 interleaved bytes in bounds.
            unsafe { vst3q_u8(out.as_mut_ptr().add(i * 3), uint8x16x3_t(r8, g8, b8)) };
        } else {
            let a8 = match alpha {
                Some(a) => {
                    // SAFETY: `i + 16 <= n <= a.len()`; `vld1q_u8` reads 16 bytes in bounds.
                    unsafe { vld1q_u8(a.as_ptr().add(i)) }
                }
                None => vdupq_n_u8(255),
            };
            // SAFETY: `i + 16 <= n` and `out.len() >= n * 4`; `vst4q_u8` stores 64 interleaved bytes in bounds.
            unsafe { vst4q_u8(out.as_mut_ptr().add(i * 4), uint8x16x4_t(r8, g8, b8, a8)) };
        }
        i += 16;
    }
    scalar_vp8_yuv_to_packed(
        &y[i..],
        &u[i..],
        &v[i..],
        alpha.map(|a| &a[i..]),
        &mut out[i * bpp..],
        bpp,
    );
}

/// Bilinearly upsample a single 4:2:0 chroma row pair `(u_cur, u_near)` / `(v_cur, v_near)` and convert
/// `(y, upsampled u, upsampled v)` to packed `RGB` (`3 * w` bytes) matching `libwebp` `WebPDecodeRGB`
/// bit-for-bit using [`SimdLevel::detect`].
#[inline]
pub fn vp8_upsample_row_420_to_rgb(
    y: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    rgb: &mut [u8],
) {
    vp8_upsample_row_420_to_rgb_with_level(
        y,
        u_cur,
        u_near,
        v_cur,
        v_near,
        rgb,
        SimdLevel::detect(),
    );
}

/// Bilinearly upsample a 4:2:0 row pair and convert to packed `RGB` using an explicit [`SimdLevel`].
pub fn vp8_upsample_row_420_to_rgb_with_level(
    y: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    rgb: &mut [u8],
    level: SimdLevel,
) {
    vp8_upsample_row_420_inner(y, u_cur, u_near, v_cur, v_near, None, rgb, 3, level);
}

/// Bilinearly upsample a single 4:2:0 chroma row pair and convert `(y, upsampled u, upsampled v, alpha)`
/// into packed `RGBA` (`4 * w` bytes) matching `libwebp` `WebPDecodeRGBA` bit-for-bit.
#[inline]
pub fn vp8_upsample_row_420_to_rgba(
    y: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    alpha: Option<&[u8]>,
    rgba: &mut [u8],
) {
    vp8_upsample_row_420_to_rgba_with_level(
        y,
        u_cur,
        u_near,
        v_cur,
        v_near,
        alpha,
        rgba,
        SimdLevel::detect(),
    );
}

/// Bilinearly upsample a 4:2:0 row pair and convert to packed `RGBA` using an explicit [`SimdLevel`].
#[allow(clippy::too_many_arguments)]
pub fn vp8_upsample_row_420_to_rgba_with_level(
    y: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    alpha: Option<&[u8]>,
    rgba: &mut [u8],
    level: SimdLevel,
) {
    vp8_upsample_row_420_inner(y, u_cur, u_near, v_cur, v_near, alpha, rgba, 4, level);
}

#[allow(clippy::too_many_arguments)]
fn vp8_upsample_row_420_inner(
    y: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    alpha: Option<&[u8]>,
    out: &mut [u8],
    bpp: usize,
    level: SimdLevel,
) {
    const CHUNK_UV: usize = 64;
    let uv_w = u_cur
        .len()
        .min(u_near.len())
        .min(v_cur.len())
        .min(v_near.len());
    if uv_w == 0 {
        return;
    }
    let mut w = y.len().min(out.len() / bpp).min(uv_w.saturating_mul(2));
    let alpha_s = alpha.map(|a| {
        w = w.min(a.len());
        &a[..w]
    });
    if w == 0 {
        return;
    }

    let mut u_up = [0u8; CHUNK_UV * 2];
    let mut v_up = [0u8; CHUNK_UV * 2];
    let mut x = 0usize;
    while x < w {
        let px = (w - x).min(CHUNK_UV * 2);
        let cx_start = x >> 1;
        let cx_end = ((x + px - 1) >> 1) + 1;
        let c_len = cx_end - cx_start;
        // Upsample chroma `[cx_start..cx_end]` into `u_up[..px]` and `v_up[..px]` matching WebPUpsampleLinePair (+8 bias).
        for local_c in 0..c_len {
            let cx = cx_start + local_c;
            let uc0 = 3 * u32::from(u_cur[cx]) + u32::from(u_near[cx]);
            let vc0 = 3 * u32::from(v_cur[cx]) + u32::from(v_near[cx]);
            let left_cx = cx.saturating_sub(1);
            let right_cx = (cx + 1).min(uv_w - 1);
            let ul = 3 * u32::from(u_cur[left_cx]) + u32::from(u_near[left_cx]);
            let ur = 3 * u32::from(u_cur[right_cx]) + u32::from(u_near[right_cx]);
            let vl = 3 * u32::from(v_cur[left_cx]) + u32::from(v_near[left_cx]);
            let vr = 3 * u32::from(v_cur[right_cx]) + u32::from(v_near[right_cx]);

            let out_idx = local_c * 2;
            u_up[out_idx] = ((3 * uc0 + ul + 8) >> 4) as u8;
            v_up[out_idx] = ((3 * vc0 + vl + 8) >> 4) as u8;
            if out_idx + 1 < px {
                u_up[out_idx + 1] = ((3 * uc0 + ur + 8) >> 4) as u8;
                v_up[out_idx + 1] = ((3 * vc0 + vr + 8) >> 4) as u8;
            }
        }
        vp8_yuv_to_packed_dispatch(
            &y[x..x + px],
            &u_up[..px],
            &v_up[..px],
            alpha_s.map(|a| &a[x..x + px]),
            &mut out[x * bpp..(x + px) * bpp],
            bpp,
            level,
        );
        x += px;
    }
}

// ============================================================================
// RFC 6386 Section 15.2 Loop Filters (mbv, mbh, subv, subh, simple_v, simple_h)
// ============================================================================

#[inline]
fn common_adjust_scalar(use_outer_taps: bool, p1: &mut u8, p0: &mut u8, q0: &mut u8, q1: &mut u8) {
    let p1i = i32::from(*p1);
    let p0i = i32::from(*p0);
    let q0i = i32::from(*q0);
    let q1i = i32::from(*q1);
    let outer = if use_outer_taps {
        clamp_s8(p1i - q1i)
    } else {
        0
    };
    let a = clamp_s8(outer + 3 * (q0i - p0i));
    let filter1 = clamp_s8(a + 4) >> 3;
    let filter2 = clamp_s8(a + 3) >> 3;
    *p0 = clamp_u8(p0i + filter2);
    *q0 = clamp_u8(q0i - filter1);
    if !use_outer_taps {
        let a2 = (filter1 + 1) >> 1;
        *p1 = clamp_u8(p1i + a2);
        *q1 = clamp_u8(q1i - a2);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_mb_edge_scalar(s: &mut [u8; 8], blimit: i32, ilimit: i32, hev_thresh: i32) {
    let [p3i, p2i, p1i, p0i, q0i, q1i, q2i, q3i] = s.map(i32::from);
    if (p0i - q0i).abs() * 2 + ((p1i - q1i).abs() >> 1) > blimit
        || (p3i - p2i).abs() > ilimit
        || (p2i - p1i).abs() > ilimit
        || (p1i - p0i).abs() > ilimit
        || (q1i - q0i).abs() > ilimit
        || (q2i - q1i).abs() > ilimit
        || (q3i - q2i).abs() > ilimit
    {
        return;
    }
    if (p1i - p0i).abs() > hev_thresh || (q1i - q0i).abs() > hev_thresh {
        let [_, _, p1, p0, q0, q1, _, _] = s;
        common_adjust_scalar(true, p1, p0, q0, q1);
    } else {
        let w = clamp_s8(clamp_s8(p1i - q1i) + 3 * (q0i - p0i));
        let a1 = clamp_s8((27 * w + 63) >> 7);
        let a2 = clamp_s8((18 * w + 63) >> 7);
        let a3 = clamp_s8((9 * w + 63) >> 7);
        s[1] = clamp_u8(p2i + a3);
        s[2] = clamp_u8(p1i + a2);
        s[3] = clamp_u8(p0i + a1);
        s[4] = clamp_u8(q0i - a1);
        s[5] = clamp_u8(q1i - a2);
        s[6] = clamp_u8(q2i - a3);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_sub_edge_scalar(s: &mut [u8; 8], blimit: i32, ilimit: i32, hev_thresh: i32) {
    let [p3i, p2i, p1i, p0i, q0i, q1i, q2i, q3i] = s.map(i32::from);
    if (p0i - q0i).abs() * 2 + ((p1i - q1i).abs() >> 1) > blimit
        || (p3i - p2i).abs() > ilimit
        || (p2i - p1i).abs() > ilimit
        || (p1i - p0i).abs() > ilimit
        || (q1i - q0i).abs() > ilimit
        || (q2i - q1i).abs() > ilimit
        || (q3i - q2i).abs() > ilimit
    {
        return;
    }
    let hev = (p1i - p0i).abs() > hev_thresh || (q1i - q0i).abs() > hev_thresh;
    let [_, _, p1, p0, q0, q1, _, _] = s;
    common_adjust_scalar(hev, p1, p0, q0, q1);
}

#[inline]
fn filter_simple_scalar(s: &mut [u8; 4], blimit: i32) {
    let [p1i, p0i, q0i, q1i] = s.map(i32::from);
    if (p0i - q0i).abs() * 2 + ((p1i - q1i).abs() >> 1) <= blimit {
        let [p1, p0, q0, q1] = s;
        common_adjust_scalar(true, p1, p0, q0, q1);
    }
}

#[inline]
fn check_v_edge_bounds(
    len: usize,
    stride: usize,
    edge_offset: usize,
    count: usize,
    half_w: usize,
) -> bool {
    count > 0
        && stride >= half_w * 2
        && edge_offset >= half_w
        && (count - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(edge_offset))
            .and_then(|s| s.checked_add(half_w))
            .is_some_and(|req| len >= req)
}

#[inline]
fn check_h_edge_bounds(
    len: usize,
    stride: usize,
    edge_offset: usize,
    count: usize,
    half_h: usize,
) -> bool {
    count > 0
        && stride >= count
        && half_h
            .checked_mul(stride)
            .is_some_and(|pre| edge_offset >= pre)
        && (half_h - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(edge_offset))
            .and_then(|s| s.checked_add(count))
            .is_some_and(|req| len >= req)
}

/// Filter a vertical macroblock edge (`count` rows, `[p3..q3]` centered at `edge_offset`)
/// using [`SimdLevel::detect`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_mbv(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
) {
    vp8_lpf_mbv_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        ilimit,
        hev_thresh,
        SimdLevel::detect(),
    );
}

/// Filter a vertical macroblock edge using an explicit [`SimdLevel`].
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_mbv_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    level: SimdLevel,
) {
    if blimit < 0 || ilimit < 0 || !check_v_edge_bounds(plane.len(), stride, edge_offset, count, 4)
    {
        return;
    }
    let bl = blimit.min(1000);
    let il = ilimit.min(255);
    let ht = hev_thresh.clamp(-1, 255);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
            unsafe { avx2_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, false) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
            unsafe { sse41_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, false) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
        unsafe { neon_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, false) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for r in 0..count {
        let idx = edge_offset + r * stride;
        let mut s = [0u8; 8];
        s.copy_from_slice(&plane[idx - 4..idx + 4]);
        filter_mb_edge_scalar(&mut s, bl, il, ht);
        plane[idx - 4..idx + 4].copy_from_slice(&s);
    }
}

/// Filter a horizontal macroblock edge (`count` columns, rows `edge_offset - 4*stride .. +3*stride`)
/// using [`SimdLevel::detect`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_mbh(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
) {
    vp8_lpf_mbh_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        ilimit,
        hev_thresh,
        SimdLevel::detect(),
    );
}

/// Filter a horizontal macroblock edge using an explicit [`SimdLevel`].
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_mbh_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    level: SimdLevel,
) {
    if blimit < 0 || ilimit < 0 || !check_h_edge_bounds(plane.len(), stride, edge_offset, count, 4)
    {
        return;
    }
    let bl = blimit.min(1000);
    let il = ilimit.min(255);
    let ht = hev_thresh.clamp(-1, 255);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
            unsafe { avx2_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, false) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
            unsafe { sse41_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, false) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
        unsafe { neon_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, false) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for c in 0..count {
        let mut s = [
            plane[edge_offset - 4 * stride + c],
            plane[edge_offset - 3 * stride + c],
            plane[edge_offset - 2 * stride + c],
            plane[edge_offset - stride + c],
            plane[edge_offset + c],
            plane[edge_offset + stride + c],
            plane[edge_offset + 2 * stride + c],
            plane[edge_offset + 3 * stride + c],
        ];
        filter_mb_edge_scalar(&mut s, bl, il, ht);
        plane[edge_offset - 3 * stride + c] = s[1];
        plane[edge_offset - 2 * stride + c] = s[2];
        plane[edge_offset - stride + c] = s[3];
        plane[edge_offset + c] = s[4];
        plane[edge_offset + stride + c] = s[5];
        plane[edge_offset + 2 * stride + c] = s[6];
    }
}

/// Filter a vertical subblock edge (`count` rows, modifies `[p1, p0, q0, q1]`) using [`SimdLevel::detect`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_subv(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
) {
    vp8_lpf_subv_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        ilimit,
        hev_thresh,
        SimdLevel::detect(),
    );
}

/// Filter a vertical subblock edge using an explicit [`SimdLevel`].
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_subv_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    level: SimdLevel,
) {
    if blimit < 0 || ilimit < 0 || !check_v_edge_bounds(plane.len(), stride, edge_offset, count, 4)
    {
        return;
    }
    let bl = blimit.min(1000);
    let il = ilimit.min(255);
    let ht = hev_thresh.clamp(-1, 255);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
            unsafe { avx2_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, true) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
            unsafe { sse41_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, true) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_v_edge_bounds(..., 4)` holds.
        unsafe { neon_vp8_lpf_v(plane, stride, edge_offset, count, bl, il, ht, true) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for r in 0..count {
        let idx = edge_offset + r * stride;
        let mut s = [0u8; 8];
        s.copy_from_slice(&plane[idx - 4..idx + 4]);
        filter_sub_edge_scalar(&mut s, bl, il, ht);
        plane[idx - 2..idx + 2].copy_from_slice(&s[2..6]);
    }
}

/// Filter a horizontal subblock edge (`count` columns, modifies `[p1, p0, q0, q1]`) using [`SimdLevel::detect`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_subh(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
) {
    vp8_lpf_subh_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        ilimit,
        hev_thresh,
        SimdLevel::detect(),
    );
}

/// Filter a horizontal subblock edge using an explicit [`SimdLevel`].
#[allow(clippy::too_many_arguments)]
pub fn vp8_lpf_subh_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    level: SimdLevel,
) {
    if blimit < 0 || ilimit < 0 || !check_h_edge_bounds(plane.len(), stride, edge_offset, count, 4)
    {
        return;
    }
    let bl = blimit.min(1000);
    let il = ilimit.min(255);
    let ht = hev_thresh.clamp(-1, 255);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
            unsafe { avx2_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, true) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
            unsafe { sse41_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, true) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_h_edge_bounds(..., 4)` holds.
        unsafe { neon_vp8_lpf_h(plane, stride, edge_offset, count, bl, il, ht, true) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for c in 0..count {
        let mut s = [
            plane[edge_offset - 4 * stride + c],
            plane[edge_offset - 3 * stride + c],
            plane[edge_offset - 2 * stride + c],
            plane[edge_offset - stride + c],
            plane[edge_offset + c],
            plane[edge_offset + stride + c],
            plane[edge_offset + 2 * stride + c],
            plane[edge_offset + 3 * stride + c],
        ];
        filter_sub_edge_scalar(&mut s, bl, il, ht);
        plane[edge_offset - 2 * stride + c] = s[2];
        plane[edge_offset - stride + c] = s[3];
        plane[edge_offset + c] = s[4];
        plane[edge_offset + stride + c] = s[5];
    }
}

/// Filter a vertical edge with the RFC 6386 simple loop filter (`[p1, p0, q0, q1]`)
/// using [`SimdLevel::detect`].
#[inline]
pub fn vp8_lpf_simple_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    vp8_lpf_simple_v_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        SimdLevel::detect(),
    );
}

/// Filter a vertical edge with the RFC 6386 simple loop filter using an explicit [`SimdLevel`].
pub fn vp8_lpf_simple_v_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    level: SimdLevel,
) {
    if blimit < 0 || !check_v_edge_bounds(plane.len(), stride, edge_offset, count, 2) {
        return;
    }
    let bl = blimit.min(1000);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_v_edge_bounds(..., 2)` holds.
            unsafe { avx2_vp8_lpf_simple_v(plane, stride, edge_offset, count, bl) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_v_edge_bounds(..., 2)` holds.
            unsafe { sse41_vp8_lpf_simple_v(plane, stride, edge_offset, count, bl) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_v_edge_bounds(..., 2)` holds.
        unsafe { neon_vp8_lpf_simple_v(plane, stride, edge_offset, count, bl) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for r in 0..count {
        let idx = edge_offset + r * stride;
        let mut s = [0u8; 4];
        s.copy_from_slice(&plane[idx - 2..idx + 2]);
        filter_simple_scalar(&mut s, bl);
        plane[(idx - 1)..=idx].copy_from_slice(&s[1..3]);
    }
}

/// Filter a horizontal edge with the RFC 6386 simple loop filter (`[p1, p0, q0, q1]`)
/// using [`SimdLevel::detect`].
#[inline]
pub fn vp8_lpf_simple_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    vp8_lpf_simple_h_with_level(
        plane,
        stride,
        edge_offset,
        count,
        blimit,
        SimdLevel::detect(),
    );
}

/// Filter a horizontal edge with the RFC 6386 simple loop filter using an explicit [`SimdLevel`].
pub fn vp8_lpf_simple_h_with_level(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    level: SimdLevel,
) {
    if blimit < 0 || !check_h_edge_bounds(plane.len(), stride, edge_offset, count, 2) {
        return;
    }
    let bl = blimit.min(1000);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && count >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above; `check_h_edge_bounds(..., 2)` holds.
            unsafe { avx2_vp8_lpf_simple_h(plane, stride, edge_offset, count, bl) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && count >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above; `check_h_edge_bounds(..., 2)` holds.
            unsafe { sse41_vp8_lpf_simple_h(plane, stride, edge_offset, count, bl) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && count >= 8 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above; `check_h_edge_bounds(..., 2)` holds.
        unsafe { neon_vp8_lpf_simple_h(plane, stride, edge_offset, count, bl) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    for c in 0..count {
        let mut s = [
            plane[edge_offset - 2 * stride + c],
            plane[edge_offset - stride + c],
            plane[edge_offset + c],
            plane[edge_offset + stride + c],
        ];
        filter_simple_scalar(&mut s, bl);
        plane[edge_offset - stride + c] = s[1];
        plane[edge_offset + c] = s[2];
    }
}

/// Filter 16 parallel VP8 loop-filter edges in `s[0..8]` (`p3..q3` in `i16`) using AVX2.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_lpf_core_16(
    s: &mut [core::arch::x86_64::__m256i; 8],
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_abs_epi16, _mm256_add_epi16, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_blendv_epi8, _mm256_cmpgt_epi16, _mm256_max_epi16, _mm256_min_epi16,
        _mm256_mullo_epi16, _mm256_or_si256, _mm256_set1_epi16, _mm256_slli_epi16,
        _mm256_srai_epi16, _mm256_sub_epi16,
    };

    let clamp_s8_v = |v: __m256i| -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_set1_epi16(-128)),
            _mm256_set1_epi16(127),
        )
    };
    let clamp_u8_v = |v: __m256i| -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_set1_epi16(0)),
            _mm256_set1_epi16(255),
        )
    };

    let d_p0q0 = _mm256_abs_epi16(_mm256_sub_epi16(s[3], s[4]));
    let d_p1q1 = _mm256_abs_epi16(_mm256_sub_epi16(s[2], s[5]));
    let b_sum = _mm256_add_epi16(
        _mm256_slli_epi16::<1>(d_p0q0),
        _mm256_srai_epi16::<1>(d_p1q1),
    );

    let d32 = _mm256_abs_epi16(_mm256_sub_epi16(s[0], s[1]));
    let d21 = _mm256_abs_epi16(_mm256_sub_epi16(s[1], s[2]));
    let d10 = _mm256_abs_epi16(_mm256_sub_epi16(s[2], s[3]));
    let e10 = _mm256_abs_epi16(_mm256_sub_epi16(s[5], s[4]));
    let e21 = _mm256_abs_epi16(_mm256_sub_epi16(s[6], s[5]));
    let e32 = _mm256_abs_epi16(_mm256_sub_epi16(s[7], s[6]));

    let il_v = _mm256_set1_epi16(ilimit as i16);
    let max_inner = _mm256_max_epi16(
        _mm256_max_epi16(d32, d21),
        _mm256_max_epi16(_mm256_max_epi16(d10, e10), _mm256_max_epi16(e21, e32)),
    );
    let fail_b = _mm256_cmpgt_epi16(b_sum, _mm256_set1_epi16(blimit as i16));
    let fail_i = _mm256_cmpgt_epi16(max_inner, il_v);
    let mask = _mm256_andnot_si256(_mm256_or_si256(fail_b, fail_i), _mm256_set1_epi16(-1));

    let hev_v = _mm256_set1_epi16(hev_thresh as i16);
    let hev = _mm256_or_si256(
        _mm256_cmpgt_epi16(d10, hev_v),
        _mm256_cmpgt_epi16(e10, hev_v),
    );

    let outer = clamp_s8_v(_mm256_sub_epi16(s[2], s[5]));
    let three_q0p0 = _mm256_mullo_epi16(_mm256_sub_epi16(s[4], s[3]), _mm256_set1_epi16(3));
    let a_hev = clamp_s8_v(_mm256_add_epi16(outer, three_q0p0));
    let a_nohev = clamp_s8_v(three_q0p0);
    let a = if is_sub {
        _mm256_blendv_epi8(a_nohev, a_hev, hev)
    } else {
        a_hev
    };

    let f1 = _mm256_srai_epi16::<3>(clamp_s8_v(_mm256_add_epi16(a, _mm256_set1_epi16(4))));
    let f2 = _mm256_srai_epi16::<3>(clamp_s8_v(_mm256_add_epi16(a, _mm256_set1_epi16(3))));
    let p0_ca = clamp_u8_v(_mm256_add_epi16(s[3], f2));
    let q0_ca = clamp_u8_v(_mm256_sub_epi16(s[4], f1));

    if is_sub {
        let a2 = _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, _mm256_set1_epi16(1)));
        let p1_nh = clamp_u8_v(_mm256_add_epi16(s[2], a2));
        let q1_nh = clamp_u8_v(_mm256_sub_epi16(s[5], a2));
        let p1_new = _mm256_blendv_epi8(p1_nh, s[2], hev);
        let q1_new = _mm256_blendv_epi8(q1_nh, s[5], hev);
        s[2] = _mm256_blendv_epi8(s[2], p1_new, mask);
        s[3] = _mm256_blendv_epi8(s[3], p0_ca, mask);
        s[4] = _mm256_blendv_epi8(s[4], q0_ca, mask);
        s[5] = _mm256_blendv_epi8(s[5], q1_new, mask);
    } else {
        let c63 = _mm256_set1_epi16(63);
        let a1 = clamp_s8_v(_mm256_srai_epi16::<7>(_mm256_add_epi16(
            _mm256_mullo_epi16(a, _mm256_set1_epi16(27)),
            c63,
        )));
        let a2 = clamp_s8_v(_mm256_srai_epi16::<7>(_mm256_add_epi16(
            _mm256_mullo_epi16(a, _mm256_set1_epi16(18)),
            c63,
        )));
        let a3 = clamp_s8_v(_mm256_srai_epi16::<7>(_mm256_add_epi16(
            _mm256_mullo_epi16(a, _mm256_set1_epi16(9)),
            c63,
        )));

        let p2_nh = clamp_u8_v(_mm256_add_epi16(s[1], a3));
        let p1_nh = clamp_u8_v(_mm256_add_epi16(s[2], a2));
        let p0_nh = clamp_u8_v(_mm256_add_epi16(s[3], a1));
        let q0_nh = clamp_u8_v(_mm256_sub_epi16(s[4], a1));
        let q1_nh = clamp_u8_v(_mm256_sub_epi16(s[5], a2));
        let q2_nh = clamp_u8_v(_mm256_sub_epi16(s[6], a3));

        let non_hev = _mm256_andnot_si256(hev, mask);
        s[1] = _mm256_blendv_epi8(s[1], p2_nh, non_hev);
        s[2] = _mm256_blendv_epi8(s[2], p1_nh, non_hev);
        s[3] = _mm256_blendv_epi8(s[3], _mm256_blendv_epi8(p0_nh, p0_ca, hev), mask);
        s[4] = _mm256_blendv_epi8(s[4], _mm256_blendv_epi8(q0_nh, q0_ca, hev), mask);
        s[5] = _mm256_blendv_epi8(s[5], q1_nh, non_hev);
        s[6] = _mm256_blendv_epi8(s[6], q2_nh, non_hev);
    }
    let _ = _mm256_and_si256;
}

/// Filter 8 parallel VP8 loop-filter edges in `s[0..8]` (`p3..q3` in `i16`) using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_lpf_core_8(
    s: &mut [core::arch::x86_64::__m128i; 8],
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_abs_epi16, _mm_add_epi16, _mm_andnot_si128, _mm_blendv_epi8, _mm_cmpgt_epi16,
        _mm_max_epi16, _mm_min_epi16, _mm_mullo_epi16, _mm_or_si128, _mm_set1_epi16,
        _mm_slli_epi16, _mm_srai_epi16, _mm_sub_epi16,
    };

    let clamp_s8_v = |v: __m128i| -> __m128i {
        _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(-128)), _mm_set1_epi16(127))
    };
    let clamp_u8_v = |v: __m128i| -> __m128i {
        _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(0)), _mm_set1_epi16(255))
    };

    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(s[3], s[4]));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(s[2], s[5]));
    let b_sum = _mm_add_epi16(_mm_slli_epi16::<1>(d_p0q0), _mm_srai_epi16::<1>(d_p1q1));

    let d32 = _mm_abs_epi16(_mm_sub_epi16(s[0], s[1]));
    let d21 = _mm_abs_epi16(_mm_sub_epi16(s[1], s[2]));
    let d10 = _mm_abs_epi16(_mm_sub_epi16(s[2], s[3]));
    let e10 = _mm_abs_epi16(_mm_sub_epi16(s[5], s[4]));
    let e21 = _mm_abs_epi16(_mm_sub_epi16(s[6], s[5]));
    let e32 = _mm_abs_epi16(_mm_sub_epi16(s[7], s[6]));

    let il_v = _mm_set1_epi16(ilimit as i16);
    let max_inner = _mm_max_epi16(
        _mm_max_epi16(d32, d21),
        _mm_max_epi16(_mm_max_epi16(d10, e10), _mm_max_epi16(e21, e32)),
    );
    let fail = _mm_or_si128(
        _mm_cmpgt_epi16(b_sum, _mm_set1_epi16(blimit as i16)),
        _mm_cmpgt_epi16(max_inner, il_v),
    );
    let mask = _mm_andnot_si128(fail, _mm_set1_epi16(-1));

    let hev_v = _mm_set1_epi16(hev_thresh as i16);
    let hev = _mm_or_si128(_mm_cmpgt_epi16(d10, hev_v), _mm_cmpgt_epi16(e10, hev_v));

    let outer = clamp_s8_v(_mm_sub_epi16(s[2], s[5]));
    let three_q0p0 = _mm_mullo_epi16(_mm_sub_epi16(s[4], s[3]), _mm_set1_epi16(3));
    let a_hev = clamp_s8_v(_mm_add_epi16(outer, three_q0p0));
    let a_nohev = clamp_s8_v(three_q0p0);
    let a = if is_sub {
        _mm_blendv_epi8(a_nohev, a_hev, hev)
    } else {
        a_hev
    };

    let f1 = _mm_srai_epi16::<3>(clamp_s8_v(_mm_add_epi16(a, _mm_set1_epi16(4))));
    let f2 = _mm_srai_epi16::<3>(clamp_s8_v(_mm_add_epi16(a, _mm_set1_epi16(3))));
    let p0_ca = clamp_u8_v(_mm_add_epi16(s[3], f2));
    let q0_ca = clamp_u8_v(_mm_sub_epi16(s[4], f1));

    if is_sub {
        let a2 = _mm_srai_epi16::<1>(_mm_add_epi16(f1, _mm_set1_epi16(1)));
        let p1_nh = clamp_u8_v(_mm_add_epi16(s[2], a2));
        let q1_nh = clamp_u8_v(_mm_sub_epi16(s[5], a2));
        s[2] = _mm_blendv_epi8(s[2], _mm_blendv_epi8(p1_nh, s[2], hev), mask);
        s[3] = _mm_blendv_epi8(s[3], p0_ca, mask);
        s[4] = _mm_blendv_epi8(s[4], q0_ca, mask);
        s[5] = _mm_blendv_epi8(s[5], _mm_blendv_epi8(q1_nh, s[5], hev), mask);
    } else {
        let c63 = _mm_set1_epi16(63);
        let a1 = clamp_s8_v(_mm_srai_epi16::<7>(_mm_add_epi16(
            _mm_mullo_epi16(a, _mm_set1_epi16(27)),
            c63,
        )));
        let a2 = clamp_s8_v(_mm_srai_epi16::<7>(_mm_add_epi16(
            _mm_mullo_epi16(a, _mm_set1_epi16(18)),
            c63,
        )));
        let a3 = clamp_s8_v(_mm_srai_epi16::<7>(_mm_add_epi16(
            _mm_mullo_epi16(a, _mm_set1_epi16(9)),
            c63,
        )));

        let p2_nh = clamp_u8_v(_mm_add_epi16(s[1], a3));
        let p1_nh = clamp_u8_v(_mm_add_epi16(s[2], a2));
        let p0_nh = clamp_u8_v(_mm_add_epi16(s[3], a1));
        let q0_nh = clamp_u8_v(_mm_sub_epi16(s[4], a1));
        let q1_nh = clamp_u8_v(_mm_sub_epi16(s[5], a2));
        let q2_nh = clamp_u8_v(_mm_sub_epi16(s[6], a3));

        let non_hev = _mm_andnot_si128(hev, mask);
        s[1] = _mm_blendv_epi8(s[1], p2_nh, non_hev);
        s[2] = _mm_blendv_epi8(s[2], p1_nh, non_hev);
        s[3] = _mm_blendv_epi8(s[3], _mm_blendv_epi8(p0_nh, p0_ca, hev), mask);
        s[4] = _mm_blendv_epi8(s[4], _mm_blendv_epi8(q0_nh, q0_ca, hev), mask);
        s[5] = _mm_blendv_epi8(s[5], q1_nh, non_hev);
        s[6] = _mm_blendv_epi8(s[6], q2_nh, non_hev);
    }
}

/// Transpose an `8x8` block of `u8` pixels into 8 `i16x8` vectors using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_transpose_8x8_u8_to_i16(
    rows: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::{
        _mm_cvtepu8_epi16, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpacklo_epi8,
        _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    };
    let t0 = _mm_unpacklo_epi8(rows[0], rows[1]);
    let t1 = _mm_unpacklo_epi8(rows[2], rows[3]);
    let t2 = _mm_unpacklo_epi8(rows[4], rows[5]);
    let t3 = _mm_unpacklo_epi8(rows[6], rows[7]);

    let u0 = _mm_unpacklo_epi16(t0, t1);
    let u1 = _mm_unpackhi_epi16(t0, t1);
    let u2 = _mm_unpacklo_epi16(t2, t3);
    let u3 = _mm_unpackhi_epi16(t2, t3);

    let c01 = _mm_unpacklo_epi32(u0, u2);
    let c23 = _mm_unpackhi_epi32(u0, u2);
    let c45 = _mm_unpacklo_epi32(u1, u3);
    let c67 = _mm_unpackhi_epi32(u1, u3);

    [
        _mm_cvtepu8_epi16(c01),
        _mm_cvtepu8_epi16(core::arch::x86_64::_mm_unpackhi_epi64(c01, c01)),
        _mm_cvtepu8_epi16(c23),
        _mm_cvtepu8_epi16(core::arch::x86_64::_mm_unpackhi_epi64(c23, c23)),
        _mm_cvtepu8_epi16(c45),
        _mm_cvtepu8_epi16(core::arch::x86_64::_mm_unpackhi_epi64(c45, c45)),
        _mm_cvtepu8_epi16(c67),
        _mm_cvtepu8_epi16(core::arch::x86_64::_mm_unpackhi_epi64(c67, c67)),
    ]
}

/// Filter a horizontal VP8 macroblock or subblock edge (`count` columns) using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature (and `sse4.1,ssse3`).
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_vp8_lpf_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_packus_epi16, _mm256_permute4x64_epi64,
        _mm256_setzero_si256,
    };

    let mut c = 0usize;
    while c + 16 <= count {
        let mut s = [_mm256_setzero_si256(); 8];
        for (idx, off) in (-4isize..4).enumerate() {
            // SAFETY: `check_h_edge_bounds(..., 4)` guarantees `edge_offset >= 4 * stride`, `c + 16 <= count <= stride`, and `edge_offset + 3 * stride + count <= plane.len()`, so `addr..addr + 16` is in bounds.
            let row_u8 = unsafe {
                let addr = plane
                    .as_ptr()
                    .offset((edge_offset + c) as isize + off * stride as isize);
                _mm_loadu_si128(addr.cast::<__m128i>())
            };
            s[idx] = _mm256_cvtepu8_epi16(row_u8);
        }
        // SAFETY: Caller guarantees `avx2` and `s` contains 16 `u8` pixels per row zero-extended to `i16`.
        unsafe { avx2_lpf_core_16(&mut s, blimit, ilimit, hev_thresh, is_sub) };
        let range = if is_sub { 2usize..6 } else { 1usize..7 };
        for idx in range {
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s[idx], s[idx]));
            let row_off = (edge_offset + c) as isize + (idx as isize - 4) * stride as isize;
            let _ = _mm256_extracti128_si256::<1>(p);
            // SAFETY: `idx in 1..7`, `c + 16 <= count`, and `check_h_edge_bounds(..., 4)` guarantees `row_off..row_off + 16` is uniquely writable in `plane`.
            unsafe {
                _mm_storeu_si128(
                    plane.as_mut_ptr().offset(row_off).cast::<__m128i>(),
                    _mm256_castsi256_si128(p),
                );
            }
        }
        c += 16;
    }
    if c < count {
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `edge_offset + c >= 4 * stride + c` and `edge_offset + c + 3 * stride + (count - c) <= plane.len()`.
        unsafe {
            sse41_vp8_lpf_h(
                plane,
                stride,
                edge_offset + c,
                count - c,
                blimit,
                ilimit,
                hev_thresh,
                is_sub,
            );
        }
    }
}

/// Filter a horizontal VP8 macroblock or subblock edge (`count` columns) using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn sse41_vp8_lpf_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_cvtepu8_epi16, _mm_loadl_epi64, _mm_packus_epi16, _mm_setzero_si128,
        _mm_storel_epi64,
    };
    let mut c = 0usize;
    while c + 8 <= count {
        let mut s = [_mm_setzero_si128(); 8];
        for (idx, off) in (-4isize..4).enumerate() {
            // SAFETY: `check_h_edge_bounds(..., 4)` guarantees `edge_offset >= 4 * stride`, `c + 8 <= count <= stride`, and `edge_offset + 3 * stride + count <= plane.len()`, so 8-byte load at `addr` is in bounds.
            let row_u8 = unsafe {
                let addr = plane
                    .as_ptr()
                    .offset((edge_offset + c) as isize + off * stride as isize);
                _mm_loadl_epi64(addr.cast::<__m128i>())
            };
            s[idx] = _mm_cvtepu8_epi16(row_u8);
        }
        // SAFETY: Caller guarantees `sse4.1,ssse3` and `s` contains 8 `u8` pixels per row zero-extended to `i16`.
        unsafe { sse41_lpf_core_8(&mut s, blimit, ilimit, hev_thresh, is_sub) };
        let range = if is_sub { 2usize..6 } else { 1usize..7 };
        for idx in range {
            let p = _mm_packus_epi16(s[idx], s[idx]);
            let row_off = (edge_offset + c) as isize + (idx as isize - 4) * stride as isize;
            // SAFETY: `idx in 1..7`, `c + 8 <= count`, and `check_h_edge_bounds(..., 4)` guarantees `row_off..row_off + 8` is uniquely writable in `plane`.
            unsafe { _mm_storel_epi64(plane.as_mut_ptr().offset(row_off).cast::<__m128i>(), p) };
        }
        c += 8;
    }
    for col in c..count {
        let mut s = [
            plane[edge_offset - 4 * stride + col],
            plane[edge_offset - 3 * stride + col],
            plane[edge_offset - 2 * stride + col],
            plane[edge_offset - stride + col],
            plane[edge_offset + col],
            plane[edge_offset + stride + col],
            plane[edge_offset + 2 * stride + col],
            plane[edge_offset + 3 * stride + col],
        ];
        if is_sub {
            filter_sub_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[edge_offset - 2 * stride + col] = s[2];
            plane[edge_offset - stride + col] = s[3];
            plane[edge_offset + col] = s[4];
            plane[edge_offset + stride + col] = s[5];
        } else {
            filter_mb_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[edge_offset - 3 * stride + col] = s[1];
            plane[edge_offset - 2 * stride + col] = s[2];
            plane[edge_offset - stride + col] = s[3];
            plane[edge_offset + col] = s[4];
            plane[edge_offset + stride + col] = s[5];
            plane[edge_offset + 2 * stride + col] = s[6];
        }
    }
}

/// Filter a vertical VP8 macroblock or subblock edge (`count` rows) using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature (and `sse4.1,ssse3`).
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_vp8_lpf_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_setzero_si128, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_packus_epi16, _mm256_set_m128i, _mm256_setzero_si256,
    };

    let mut r = 0usize;
    while r + 16 <= count {
        let mut r_lo = [_mm_setzero_si128(); 8];
        let mut r_hi = [_mm_setzero_si128(); 8];
        for row in 0..8 {
            // SAFETY: `r + 8 + row < count` and `check_v_edge_bounds(..., 4)` guarantees `edge_offset >= 4` and `(count - 1) * stride + edge_offset + 4 <= plane.len()`, so 8-byte `_mm_loadl_epi64` reads are in bounds.
            r_lo[row] = unsafe {
                _mm_loadl_epi64(
                    plane
                        .as_ptr()
                        .add(edge_offset + (r + row) * stride - 4)
                        .cast::<__m128i>(),
                )
            };
            // SAFETY: `r + 8 + row < count` and `check_v_edge_bounds(..., 4)` ensures 8-byte `_mm_loadl_epi64` is in bounds.
            r_hi[row] = unsafe {
                _mm_loadl_epi64(
                    plane
                        .as_ptr()
                        .add(edge_offset + (r + 8 + row) * stride - 4)
                        .cast::<__m128i>(),
                )
            };
        }
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let c_lo = unsafe { sse41_transpose_8x8_u8_to_i16(r_lo) };
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let c_hi = unsafe { sse41_transpose_8x8_u8_to_i16(r_hi) };
        let mut s = [_mm256_setzero_si256(); 8];
        for i in 0..8 {
            s[i] = _mm256_set_m128i(c_hi[i], c_lo[i]);
        }
        // SAFETY: Caller guarantees `avx2`; `avx2_lpf_core_16` operates purely on registers.
        unsafe { avx2_lpf_core_16(&mut s, blimit, ilimit, hev_thresh, is_sub) };

        let mut p_lo = [0u64; 8];
        let mut p_hi = [0u64; 8];
        let mut b_lo = [_mm_setzero_si128(); 8];
        let mut b_hi = [_mm_setzero_si128(); 8];
        for i in 0..8 {
            let p = _mm256_packus_epi16(s[i], s[i]);
            b_lo[i] = _mm256_castsi256_si128(p);
            b_hi[i] = _mm256_extracti128_si256::<1>(p);
        }
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let t_lo = unsafe { sse41_transpose_8x8_u8_to_i16(b_lo) };
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let t_hi = unsafe { sse41_transpose_8x8_u8_to_i16(b_hi) };
        for row in 0..8 {
            let pl = core::arch::x86_64::_mm_packus_epi16(t_lo[row], t_lo[row]);
            let ph = core::arch::x86_64::_mm_packus_epi16(t_hi[row], t_hi[row]);
            p_lo[row] = core::arch::x86_64::_mm_cvtsi128_si64(pl) as u64;
            p_hi[row] = core::arch::x86_64::_mm_cvtsi128_si64(ph) as u64;
        }
        for row in 0..8 {
            // SAFETY: `r + row < count` and `check_v_edge_bounds(..., 4)` guarantees `[idx - 4..idx + 4]` is in `plane`.
            let ptr_lo = unsafe { plane.as_mut_ptr().add(edge_offset + (r + row) * stride) };
            // SAFETY: `r + 8 + row < count` and `check_v_edge_bounds(..., 4)` guarantees `[idx - 4..idx + 4]` is in `plane`.
            let ptr_hi = unsafe { plane.as_mut_ptr().add(edge_offset + (r + 8 + row) * stride) };
            if is_sub {
                // SAFETY: `ptr_lo.sub(2)..+4` and `ptr_hi.sub(2)..+4` are disjoint (`stride >= 8`) and within `plane`.
                unsafe {
                    ptr_lo
                        .sub(2)
                        .cast::<u32>()
                        .write_unaligned((p_lo[row] >> 16) as u32);
                    ptr_hi
                        .sub(2)
                        .cast::<u32>()
                        .write_unaligned((p_hi[row] >> 16) as u32);
                }
            } else {
                // SAFETY: `ptr_lo.sub(4)..+8` and `ptr_hi.sub(4)..+8` are disjoint (`stride >= 8`) and within `plane`.
                unsafe {
                    ptr_lo.sub(4).cast::<u64>().write_unaligned(p_lo[row]);
                    ptr_hi.sub(4).cast::<u64>().write_unaligned(p_hi[row]);
                }
            }
        }
        r += 16;
    }
    if r < count {
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `count - r >= 1` and remaining rows `[r..count]` satisfy `check_v_edge_bounds(..., 4)`.
        unsafe {
            sse41_vp8_lpf_v(
                plane,
                stride,
                edge_offset + r * stride,
                count - r,
                blimit,
                ilimit,
                hev_thresh,
                is_sub,
            );
        }
    }
}

/// Filter a vertical VP8 macroblock or subblock edge (`count` rows) using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[allow(clippy::too_many_arguments)]
unsafe fn sse41_vp8_lpf_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::x86_64::{
        __m128i, _mm_cvtsi128_si64, _mm_loadl_epi64, _mm_packus_epi16, _mm_setzero_si128,
    };
    let mut r = 0usize;
    while r + 8 <= count {
        let mut rows = [_mm_setzero_si128(); 8];
        for (row, slot) in rows.iter_mut().enumerate() {
            // SAFETY: `r + row < count` and `check_v_edge_bounds(..., 4)` guarantees `[idx - 4..idx + 4]` is in `plane`; 8-byte load is in bounds.
            *slot = unsafe {
                _mm_loadl_epi64(
                    plane
                        .as_ptr()
                        .add(edge_offset + (r + row) * stride - 4)
                        .cast::<__m128i>(),
                )
            };
        }
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let mut s = unsafe { sse41_transpose_8x8_u8_to_i16(rows) };
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_lpf_core_8` operates purely on registers.
        unsafe { sse41_lpf_core_8(&mut s, blimit, ilimit, hev_thresh, is_sub) };
        let b_cols = s.map(|v| _mm_packus_epi16(v, v));
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let t_rows = unsafe { sse41_transpose_8x8_u8_to_i16(b_cols) };
        for (row, &trow) in t_rows.iter().enumerate() {
            let val64 = _mm_cvtsi128_si64(_mm_packus_epi16(trow, trow)) as u64;
            // SAFETY: `r + row < count` and `check_v_edge_bounds(..., 4)` guarantees `[idx - 4..idx + 4]` is in `plane`.
            let ptr = unsafe { plane.as_mut_ptr().add(edge_offset + (r + row) * stride) };
            if is_sub {
                // SAFETY: `ptr.sub(2)..+4` is within `plane` and uniquely borrowed.
                unsafe {
                    ptr.sub(2)
                        .cast::<u32>()
                        .write_unaligned((val64 >> 16) as u32);
                }
            } else {
                // SAFETY: `ptr.sub(4)..+8` is within `plane` and uniquely borrowed.
                unsafe { ptr.sub(4).cast::<u64>().write_unaligned(val64) };
            }
        }
        r += 8;
    }
    for row in r..count {
        let idx = edge_offset + row * stride;
        let mut s = [0u8; 8];
        s.copy_from_slice(&plane[idx - 4..idx + 4]);
        if is_sub {
            filter_sub_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[idx - 2..idx + 2].copy_from_slice(&s[2..6]);
        } else {
            filter_mb_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[idx - 4..idx + 4].copy_from_slice(&s);
        }
    }
}

/// Apply the simple VP8 loop filter across 16 parallel edges in `s[0..4]` using AVX2.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_lpf_simple_core_16(s: &mut [core::arch::x86_64::__m256i; 4], blimit: i32) {
    use core::arch::x86_64::{
        __m256i, _mm256_abs_epi16, _mm256_add_epi16, _mm256_blendv_epi8, _mm256_cmpgt_epi16,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_mullo_epi16, _mm256_set1_epi16,
        _mm256_slli_epi16, _mm256_srai_epi16, _mm256_sub_epi16,
    };
    let clamp_s8_v = |v: __m256i| -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_set1_epi16(-128)),
            _mm256_set1_epi16(127),
        )
    };
    let clamp_u8_v = |v: __m256i| -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_set1_epi16(0)),
            _mm256_set1_epi16(255),
        )
    };
    let d_p0q0 = _mm256_abs_epi16(_mm256_sub_epi16(s[1], s[2]));
    let d_p1q1 = _mm256_abs_epi16(_mm256_sub_epi16(s[0], s[3]));
    let b_sum = _mm256_add_epi16(
        _mm256_slli_epi16::<1>(d_p0q0),
        _mm256_srai_epi16::<1>(d_p1q1),
    );
    let fail = _mm256_cmpgt_epi16(b_sum, _mm256_set1_epi16(blimit as i16));
    let mask = _mm256_cmpgt_epi16(_mm256_set1_epi16(0), fail); // wait: fail is -1 or 0 -> mask = ~fail!
    let _ = mask;
    let mask = core::arch::x86_64::_mm256_andnot_si256(fail, _mm256_set1_epi16(-1));

    let outer = clamp_s8_v(_mm256_sub_epi16(s[0], s[3]));
    let a = clamp_s8_v(_mm256_add_epi16(
        outer,
        _mm256_mullo_epi16(_mm256_sub_epi16(s[2], s[1]), _mm256_set1_epi16(3)),
    ));
    let f1 = _mm256_srai_epi16::<3>(clamp_s8_v(_mm256_add_epi16(a, _mm256_set1_epi16(4))));
    let f2 = _mm256_srai_epi16::<3>(clamp_s8_v(_mm256_add_epi16(a, _mm256_set1_epi16(3))));
    s[1] = _mm256_blendv_epi8(s[1], clamp_u8_v(_mm256_add_epi16(s[1], f2)), mask);
    s[2] = _mm256_blendv_epi8(s[2], clamp_u8_v(_mm256_sub_epi16(s[2], f1)), mask);
}

/// Apply the simple VP8 loop filter across 8 parallel edges in `s[0..4]` using SSE4.1/SSSE3.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_lpf_simple_core_8(s: &mut [core::arch::x86_64::__m128i; 4], blimit: i32) {
    use core::arch::x86_64::{
        __m128i, _mm_abs_epi16, _mm_add_epi16, _mm_andnot_si128, _mm_blendv_epi8, _mm_cmpgt_epi16,
        _mm_max_epi16, _mm_min_epi16, _mm_mullo_epi16, _mm_set1_epi16, _mm_slli_epi16,
        _mm_srai_epi16, _mm_sub_epi16,
    };
    let clamp_s8_v = |v: __m128i| -> __m128i {
        _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(-128)), _mm_set1_epi16(127))
    };
    let clamp_u8_v = |v: __m128i| -> __m128i {
        _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(0)), _mm_set1_epi16(255))
    };
    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(s[1], s[2]));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(s[0], s[3]));
    let b_sum = _mm_add_epi16(_mm_slli_epi16::<1>(d_p0q0), _mm_srai_epi16::<1>(d_p1q1));
    let fail = _mm_cmpgt_epi16(b_sum, _mm_set1_epi16(blimit as i16));
    let mask = _mm_andnot_si128(fail, _mm_set1_epi16(-1));

    let outer = clamp_s8_v(_mm_sub_epi16(s[0], s[3]));
    let a = clamp_s8_v(_mm_add_epi16(
        outer,
        _mm_mullo_epi16(_mm_sub_epi16(s[2], s[1]), _mm_set1_epi16(3)),
    ));
    let f1 = _mm_srai_epi16::<3>(clamp_s8_v(_mm_add_epi16(a, _mm_set1_epi16(4))));
    let f2 = _mm_srai_epi16::<3>(clamp_s8_v(_mm_add_epi16(a, _mm_set1_epi16(3))));
    s[1] = _mm_blendv_epi8(s[1], clamp_u8_v(_mm_add_epi16(s[1], f2)), mask);
    s[2] = _mm_blendv_epi8(s[2], clamp_u8_v(_mm_sub_epi16(s[2], f1)), mask);
}

/// Apply the simple VP8 loop filter to a horizontal edge (`count` columns) using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature (and `sse4.1,ssse3`).
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_lpf_simple_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_packus_epi16, _mm256_permute4x64_epi64,
    };
    let mut c = 0usize;
    while c + 16 <= count {
        // SAFETY: `check_h_edge_bounds(..., 2)` guarantees `edge_offset >= 2 * stride`, `c + 16 <= count <= stride`, and `edge_offset + stride + count <= plane.len()`, so all four 16-byte loads are in bounds.
        let (r0, r1, r2, r3) = unsafe {
            let p = plane.as_ptr();
            (
                _mm_loadu_si128(p.add(edge_offset - 2 * stride + c).cast::<__m128i>()),
                _mm_loadu_si128(p.add(edge_offset - stride + c).cast::<__m128i>()),
                _mm_loadu_si128(p.add(edge_offset + c).cast::<__m128i>()),
                _mm_loadu_si128(p.add(edge_offset + stride + c).cast::<__m128i>()),
            )
        };
        let mut s = [
            _mm256_cvtepu8_epi16(r0),
            _mm256_cvtepu8_epi16(r1),
            _mm256_cvtepu8_epi16(r2),
            _mm256_cvtepu8_epi16(r3),
        ];
        // SAFETY: Caller guarantees `avx2`; `avx2_lpf_simple_core_16` operates purely on registers.
        unsafe { avx2_lpf_simple_core_16(&mut s, blimit) };
        let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s[1], s[1]));
        let q0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s[2], s[2]));
        // SAFETY: `c + 16 <= count <= stride` and `check_h_edge_bounds(..., 2)` ensures rows `-stride` and `0` are disjoint and have 16 writable bytes at `+c`.
        unsafe {
            _mm_storeu_si128(
                plane
                    .as_mut_ptr()
                    .add(edge_offset - stride + c)
                    .cast::<__m128i>(),
                _mm256_castsi256_si128(p0),
            );
            _mm_storeu_si128(
                plane.as_mut_ptr().add(edge_offset + c).cast::<__m128i>(),
                _mm256_castsi256_si128(q0),
            );
        }
        c += 16;
    }
    if c < count {
        // SAFETY: `avx2` implies `sse4.1,ssse3`; tail `[c..count]` satisfies `check_h_edge_bounds(..., 2)`.
        unsafe { sse41_vp8_lpf_simple_h(plane, stride, edge_offset + c, count - c, blimit) };
    }
}

/// Apply the simple VP8 loop filter to a horizontal edge (`count` columns) using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_vp8_lpf_simple_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::x86_64::{
        __m128i, _mm_cvtepu8_epi16, _mm_loadl_epi64, _mm_packus_epi16, _mm_storel_epi64,
    };
    let mut c = 0usize;
    while c + 8 <= count {
        // SAFETY: `check_h_edge_bounds(..., 2)` guarantees `edge_offset >= 2 * stride`, `c + 8 <= count <= stride`, and `edge_offset + stride + count <= plane.len()`, so all four 8-byte loads are in bounds.
        let (r0, r1, r2, r3) = unsafe {
            let p = plane.as_ptr();
            (
                _mm_loadl_epi64(p.add(edge_offset - 2 * stride + c).cast::<__m128i>()),
                _mm_loadl_epi64(p.add(edge_offset - stride + c).cast::<__m128i>()),
                _mm_loadl_epi64(p.add(edge_offset + c).cast::<__m128i>()),
                _mm_loadl_epi64(p.add(edge_offset + stride + c).cast::<__m128i>()),
            )
        };
        let mut s = [
            _mm_cvtepu8_epi16(r0),
            _mm_cvtepu8_epi16(r1),
            _mm_cvtepu8_epi16(r2),
            _mm_cvtepu8_epi16(r3),
        ];
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_lpf_simple_core_8` operates purely on registers.
        unsafe { sse41_lpf_simple_core_8(&mut s, blimit) };
        // SAFETY: `c + 8 <= count <= stride` and `check_h_edge_bounds(..., 2)` ensures rows `-stride` and `0` are disjoint and have 8 writable bytes at `+c`.
        unsafe {
            _mm_storel_epi64(
                plane
                    .as_mut_ptr()
                    .add(edge_offset - stride + c)
                    .cast::<__m128i>(),
                _mm_packus_epi16(s[1], s[1]),
            );
            _mm_storel_epi64(
                plane.as_mut_ptr().add(edge_offset + c).cast::<__m128i>(),
                _mm_packus_epi16(s[2], s[2]),
            );
        }
        c += 8;
    }
    for col in c..count {
        let mut s = [
            plane[edge_offset - 2 * stride + col],
            plane[edge_offset - stride + col],
            plane[edge_offset + col],
            plane[edge_offset + stride + col],
        ];
        filter_simple_scalar(&mut s, blimit);
        plane[edge_offset - stride + col] = s[1];
        plane[edge_offset + col] = s[2];
    }
}

/// Apply the simple VP8 loop filter to a vertical edge (`count` rows) using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature (and `sse4.1,ssse3`).
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_vp8_lpf_simple_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::x86_64::{
        __m128i, _mm_set_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set_m128i,
    };

    let mut r = 0usize;
    while r + 16 <= count {
        let mut r_lo = [core::arch::x86_64::_mm_setzero_si128(); 8];
        let mut r_hi = r_lo;
        for row in 0..8 {
            // SAFETY: `r + row < count` and `check_v_edge_bounds(..., 2)` ensures `[idx - 2..idx + 2]` is in bounds of `plane`; unaligned `i32` load reads 4 bytes.
            let v_lo = unsafe {
                plane
                    .as_ptr()
                    .add(edge_offset + (r + row) * stride - 2)
                    .cast::<i32>()
                    .read_unaligned()
            };
            // SAFETY: `r + 8 + row < count` and `check_v_edge_bounds(..., 2)` ensures `[idx - 2..idx + 2]` is in bounds of `plane`; unaligned `i32` load reads 4 bytes.
            let v_hi = unsafe {
                plane
                    .as_ptr()
                    .add(edge_offset + (r + 8 + row) * stride - 2)
                    .cast::<i32>()
                    .read_unaligned()
            };
            r_lo[row] = _mm_set_epi32(0, 0, 0, v_lo);
            r_hi[row] = _mm_set_epi32(0, 0, 0, v_hi);
        }
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let c_lo = unsafe { sse41_transpose_8x8_u8_to_i16(r_lo) };
        // SAFETY: `avx2` implies `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let c_hi = unsafe { sse41_transpose_8x8_u8_to_i16(r_hi) };
        let mut s = [
            _mm256_set_m128i(c_hi[0], c_lo[0]),
            _mm256_set_m128i(c_hi[1], c_lo[1]),
            _mm256_set_m128i(c_hi[2], c_lo[2]),
            _mm256_set_m128i(c_hi[3], c_lo[3]),
        ];
        // SAFETY: Caller guarantees `avx2`; `avx2_lpf_simple_core_16` operates purely on registers.
        unsafe { avx2_lpf_simple_core_16(&mut s, blimit) };
        let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s[1], s[1]));
        let q0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s[2], s[2]));
        let mut p_arr = [0u8; 16];
        let mut q_arr = [0u8; 16];
        let _ = (_mm256_castsi256_si128, _mm256_extracti128_si256::<1>);
        // SAFETY: `p_arr` and `q_arr` are disjoint `[u8; 16]` stack buffers; unaligned 16-byte stores are in bounds.
        unsafe {
            core::arch::x86_64::_mm_storeu_si128(
                p_arr.as_mut_ptr().cast::<__m128i>(),
                _mm256_castsi256_si128(p0),
            );
            core::arch::x86_64::_mm_storeu_si128(
                q_arr.as_mut_ptr().cast::<__m128i>(),
                _mm256_castsi256_si128(q0),
            );
        }
        for row in 0..16 {
            let idx = edge_offset + (r + row) * stride;
            plane[idx - 1] = p_arr[row];
            plane[idx] = q_arr[row];
        }
        r += 16;
    }
    if r < count {
        // SAFETY: `avx2` implies `sse4.1,ssse3`; remaining rows `[r..count]` satisfy `check_v_edge_bounds(..., 2)`.
        unsafe {
            sse41_vp8_lpf_simple_v(plane, stride, edge_offset + r * stride, count - r, blimit);
        }
    }
}

/// Apply the simple VP8 loop filter to a vertical edge (`count` rows) using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_vp8_lpf_simple_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::x86_64::{_mm_packus_epi16, _mm_set_epi32, _mm_storel_epi64};
    let mut r = 0usize;
    while r + 8 <= count {
        let mut rows = [core::arch::x86_64::_mm_setzero_si128(); 8];
        for (row, slot) in rows.iter_mut().enumerate() {
            // SAFETY: `r + row < count` and `check_v_edge_bounds(..., 2)` ensures `[idx - 2..idx + 2]` is in bounds of `plane`; unaligned `i32` load reads 4 bytes.
            let v = unsafe {
                plane
                    .as_ptr()
                    .add(edge_offset + (r + row) * stride - 2)
                    .cast::<i32>()
                    .read_unaligned()
            };
            *slot = _mm_set_epi32(0, 0, 0, v);
        }
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_transpose_8x8_u8_to_i16` operates purely on registers.
        let cols = unsafe { sse41_transpose_8x8_u8_to_i16(rows) };
        let mut s = [cols[0], cols[1], cols[2], cols[3]];
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_lpf_simple_core_8` operates purely on registers.
        unsafe { sse41_lpf_simple_core_8(&mut s, blimit) };
        let mut p_arr = [0u8; 8];
        let mut q_arr = [0u8; 8];
        // SAFETY: `p_arr` and `q_arr` are disjoint `[u8; 8]` stack buffers; 8-byte `_mm_storel_epi64` stores are in bounds.
        unsafe {
            _mm_storel_epi64(p_arr.as_mut_ptr().cast(), _mm_packus_epi16(s[1], s[1]));
            _mm_storel_epi64(q_arr.as_mut_ptr().cast(), _mm_packus_epi16(s[2], s[2]));
        }
        for row in 0..8 {
            let idx = edge_offset + (r + row) * stride;
            plane[idx - 1] = p_arr[row];
            plane[idx] = q_arr[row];
        }
        r += 8;
    }
    for row in r..count {
        let idx = edge_offset + row * stride;
        let mut s = [0u8; 4];
        s.copy_from_slice(&plane[idx - 2..idx + 2]);
        filter_simple_scalar(&mut s, blimit);
        plane[(idx - 1)..=idx].copy_from_slice(&s[1..3]);
    }
}

/// Filter 8 parallel VP8 loop-filter edges in `s[0..8]` (`p3..q3` in `i16`) using AArch64 NEON.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_lpf_core_8(
    s: &mut [core::arch::aarch64::int16x8_t; 8],
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::aarch64::{
        int16x8_t, vabsq_s16, vaddq_s16, vandq_u16, vbicq_u16, vbslq_s16, vcgtq_s16, vdupq_n_s16,
        vmaxq_s16, vminq_s16, vmulq_n_s16, vorrq_u16, vshlq_n_s16, vshrq_n_s16, vsubq_s16,
    };
    let clamp_s8_v = |v: int16x8_t| vminq_s16(vmaxq_s16(v, vdupq_n_s16(-128)), vdupq_n_s16(127));
    let clamp_u8_v = |v: int16x8_t| vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(255));

    let d_p0q0 = vabsq_s16(vsubq_s16(s[3], s[4]));
    let d_p1q1 = vabsq_s16(vsubq_s16(s[2], s[5]));
    let b_sum = vaddq_s16(vshlq_n_s16::<1>(d_p0q0), vshrq_n_s16::<1>(d_p1q1));
    let d32 = vabsq_s16(vsubq_s16(s[0], s[1]));
    let d21 = vabsq_s16(vsubq_s16(s[1], s[2]));
    let d10 = vabsq_s16(vsubq_s16(s[2], s[3]));
    let e10 = vabsq_s16(vsubq_s16(s[5], s[4]));
    let e21 = vabsq_s16(vsubq_s16(s[6], s[5]));
    let e32 = vabsq_s16(vsubq_s16(s[7], s[6]));
    let max_i = vmaxq_s16(
        vmaxq_s16(d32, d21),
        vmaxq_s16(vmaxq_s16(d10, e10), vmaxq_s16(e21, e32)),
    );
    let fail = vorrq_u16(
        vcgtq_s16(b_sum, vdupq_n_s16(blimit as i16)),
        vcgtq_s16(max_i, vdupq_n_s16(ilimit as i16)),
    );
    let mask = core::arch::aarch64::vmvnq_u16(fail);
    let hev = vorrq_u16(
        vcgtq_s16(d10, vdupq_n_s16(hev_thresh as i16)),
        vcgtq_s16(e10, vdupq_n_s16(hev_thresh as i16)),
    );

    let outer = clamp_s8_v(vsubq_s16(s[2], s[5]));
    let three_q0p0 = vmulq_n_s16(vsubq_s16(s[4], s[3]), 3);
    let a_hev = clamp_s8_v(vaddq_s16(outer, three_q0p0));
    let a = if is_sub {
        vbslq_s16(hev, a_hev, clamp_s8_v(three_q0p0))
    } else {
        a_hev
    };
    let f1 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(4))));
    let f2 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(3))));
    let p0_ca = clamp_u8_v(vaddq_s16(s[3], f2));
    let q0_ca = clamp_u8_v(vsubq_s16(s[4], f1));
    if is_sub {
        let a2 = vshrq_n_s16::<1>(vaddq_s16(f1, vdupq_n_s16(1)));
        let p1_nh = clamp_u8_v(vaddq_s16(s[2], a2));
        let q1_nh = clamp_u8_v(vsubq_s16(s[5], a2));
        s[2] = vbslq_s16(mask, vbslq_s16(hev, s[2], p1_nh), s[2]);
        s[3] = vbslq_s16(mask, p0_ca, s[3]);
        s[4] = vbslq_s16(mask, q0_ca, s[4]);
        s[5] = vbslq_s16(mask, vbslq_s16(hev, s[5], q1_nh), s[5]);
    } else {
        let c63 = vdupq_n_s16(63);
        let a1 = clamp_s8_v(vshrq_n_s16::<7>(vaddq_s16(vmulq_n_s16(a, 27), c63)));
        let a2 = clamp_s8_v(vshrq_n_s16::<7>(vaddq_s16(vmulq_n_s16(a, 18), c63)));
        let a3 = clamp_s8_v(vshrq_n_s16::<7>(vaddq_s16(vmulq_n_s16(a, 9), c63)));
        let non_hev = vbicq_u16(mask, hev);
        let _ = vandq_u16;
        s[1] = vbslq_s16(non_hev, clamp_u8_v(vaddq_s16(s[1], a3)), s[1]);
        s[2] = vbslq_s16(non_hev, clamp_u8_v(vaddq_s16(s[2], a2)), s[2]);
        s[3] = vbslq_s16(
            mask,
            vbslq_s16(hev, p0_ca, clamp_u8_v(vaddq_s16(s[3], a1))),
            s[3],
        );
        s[4] = vbslq_s16(
            mask,
            vbslq_s16(hev, q0_ca, clamp_u8_v(vsubq_s16(s[4], a1))),
            s[4],
        );
        s[5] = vbslq_s16(non_hev, clamp_u8_v(vsubq_s16(s[5], a2)), s[5]);
        s[6] = vbslq_s16(non_hev, clamp_u8_v(vsubq_s16(s[6], a3)), s[6]);
    }
}

/// Filter a horizontal VP8 macroblock or subblock edge (`count` columns) using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_vp8_lpf_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::aarch64::{
        vdupq_n_s16, vld1_u8, vmovl_u8, vqmovun_s16, vreinterpretq_s16_u16, vst1_u8,
    };
    let mut c = 0usize;
    while c + 8 <= count {
        let mut s = [vdupq_n_s16(0); 8];
        for (idx, off) in (-4isize..4).enumerate() {
            // SAFETY: `check_h_edge_bounds(..., 4)` guarantees `edge_offset >= 4 * stride`, `c + 8 <= count <= stride`, and `edge_offset + 3 * stride + count <= plane.len()`, so 8-byte `vld1_u8` reads are in bounds.
            let row_u8 = unsafe {
                let ptr = plane
                    .as_ptr()
                    .offset((edge_offset + c) as isize + off * stride as isize);
                vld1_u8(ptr)
            };
            s[idx] = vreinterpretq_s16_u16(vmovl_u8(row_u8));
        }
        // SAFETY: Caller guarantees `neon`; `neon_lpf_core_8` operates purely on registers.
        unsafe { neon_lpf_core_8(&mut s, blimit, ilimit, hev_thresh, is_sub) };
        let range = if is_sub { 2usize..6 } else { 1usize..7 };
        for idx in range {
            // SAFETY: `idx in 1..7`, `c + 8 <= count <= stride`, and `check_h_edge_bounds(..., 4)` ensures 8 writable bytes at `ptr`.
            unsafe {
                let ptr = plane
                    .as_mut_ptr()
                    .offset((edge_offset + c) as isize + (idx as isize - 4) * stride as isize);
                vst1_u8(ptr, vqmovun_s16(s[idx]));
            }
        }
        c += 8;
    }
    for col in c..count {
        let mut s = [
            plane[edge_offset - 4 * stride + col],
            plane[edge_offset - 3 * stride + col],
            plane[edge_offset - 2 * stride + col],
            plane[edge_offset - stride + col],
            plane[edge_offset + col],
            plane[edge_offset + stride + col],
            plane[edge_offset + 2 * stride + col],
            plane[edge_offset + 3 * stride + col],
        ];
        if is_sub {
            filter_sub_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[edge_offset - 2 * stride + col] = s[2];
            plane[edge_offset - stride + col] = s[3];
            plane[edge_offset + col] = s[4];
            plane[edge_offset + stride + col] = s[5];
        } else {
            filter_mb_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[edge_offset - 3 * stride + col] = s[1];
            plane[edge_offset - 2 * stride + col] = s[2];
            plane[edge_offset - stride + col] = s[3];
            plane[edge_offset + col] = s[4];
            plane[edge_offset + stride + col] = s[5];
            plane[edge_offset + 2 * stride + col] = s[6];
        }
    }
}

/// Filter a vertical VP8 macroblock or subblock edge (`count` rows) using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 4)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_vp8_lpf_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
    ilimit: i32,
    hev_thresh: i32,
    is_sub: bool,
) {
    use core::arch::aarch64::{vdupq_n_s16, vgetq_lane_s16, vsetq_lane_s16};
    let mut r = 0usize;
    while r + 8 <= count {
        let mut s = [vdupq_n_s16(0); 8];
        for row in 0..8 {
            let idx = edge_offset + (r + row) * stride;
            for k in 0..8 {
                let v = i16::from(plane[idx - 4 + k]);
                s[k] = match row {
                    0 => vsetq_lane_s16::<0>(v, s[k]),
                    1 => vsetq_lane_s16::<1>(v, s[k]),
                    2 => vsetq_lane_s16::<2>(v, s[k]),
                    3 => vsetq_lane_s16::<3>(v, s[k]),
                    4 => vsetq_lane_s16::<4>(v, s[k]),
                    5 => vsetq_lane_s16::<5>(v, s[k]),
                    6 => vsetq_lane_s16::<6>(v, s[k]),
                    _ => vsetq_lane_s16::<7>(v, s[k]),
                };
            }
        }
        // SAFETY: Caller guarantees `neon`; `neon_lpf_core_8` operates purely on registers.
        unsafe { neon_lpf_core_8(&mut s, blimit, ilimit, hev_thresh, is_sub) };
        let range = if is_sub { 2usize..6 } else { 1usize..7 };
        for row in 0..8 {
            let idx = edge_offset + (r + row) * stride;
            for k in range.clone() {
                let v = match row {
                    0 => vgetq_lane_s16::<0>(s[k]),
                    1 => vgetq_lane_s16::<1>(s[k]),
                    2 => vgetq_lane_s16::<2>(s[k]),
                    3 => vgetq_lane_s16::<3>(s[k]),
                    4 => vgetq_lane_s16::<4>(s[k]),
                    5 => vgetq_lane_s16::<5>(s[k]),
                    6 => vgetq_lane_s16::<6>(s[k]),
                    _ => vgetq_lane_s16::<7>(s[k]),
                };
                plane[idx - 4 + k] = v as u8;
            }
        }
        r += 8;
    }
    for row in r..count {
        let idx = edge_offset + row * stride;
        let mut s = [0u8; 8];
        s.copy_from_slice(&plane[idx - 4..idx + 4]);
        if is_sub {
            filter_sub_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[idx - 2..idx + 2].copy_from_slice(&s[2..6]);
        } else {
            filter_mb_edge_scalar(&mut s, blimit, ilimit, hev_thresh);
            plane[idx - 4..idx + 4].copy_from_slice(&s);
        }
    }
}

/// Apply the simple VP8 loop filter to a horizontal edge (`count` columns) using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_h_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_lpf_simple_h(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::aarch64::{
        vabsq_s16, vaddq_s16, vbslq_s16, vcgtq_s16, vdupq_n_s16, vld1_u8, vmaxq_s16, vminq_s16,
        vmovl_u8, vmulq_n_s16, vmvnq_u16, vqmovun_s16, vreinterpretq_s16_u16, vshlq_n_s16,
        vshrq_n_s16, vst1_u8, vsubq_s16,
    };
    let mut c = 0usize;
    while c + 8 <= count {
        // SAFETY: `check_h_edge_bounds(..., 2)` guarantees `edge_offset >= 2 * stride`, `c + 8 <= count <= stride`, and `edge_offset + stride + count <= plane.len()`, so all four 8-byte `vld1_u8` reads are in bounds.
        let (p1_u8, p0_u8, q0_u8, q1_u8) = unsafe {
            let p = plane.as_ptr();
            (
                vld1_u8(p.add(edge_offset - 2 * stride + c)),
                vld1_u8(p.add(edge_offset - stride + c)),
                vld1_u8(p.add(edge_offset + c)),
                vld1_u8(p.add(edge_offset + stride + c)),
            )
        };
        let p1 = vreinterpretq_s16_u16(vmovl_u8(p1_u8));
        let p0 = vreinterpretq_s16_u16(vmovl_u8(p0_u8));
        let q0 = vreinterpretq_s16_u16(vmovl_u8(q0_u8));
        let q1 = vreinterpretq_s16_u16(vmovl_u8(q1_u8));
        let b_sum = vaddq_s16(
            vshlq_n_s16::<1>(vabsq_s16(vsubq_s16(p0, q0))),
            vshrq_n_s16::<1>(vabsq_s16(vsubq_s16(p1, q1))),
        );
        let mask = vmvnq_u16(vcgtq_s16(b_sum, vdupq_n_s16(blimit as i16)));
        let clamp_s8_v = |v| vminq_s16(vmaxq_s16(v, vdupq_n_s16(-128)), vdupq_n_s16(127));
        let clamp_u8_v = |v| vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(255));
        let a = clamp_s8_v(vaddq_s16(
            clamp_s8_v(vsubq_s16(p1, q1)),
            vmulq_n_s16(vsubq_s16(q0, p0), 3),
        ));
        let f1 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(4))));
        let f2 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(3))));
        let p0_n = vbslq_s16(mask, clamp_u8_v(vaddq_s16(p0, f2)), p0);
        let q0_n = vbslq_s16(mask, clamp_u8_v(vsubq_s16(q0, f1)), q0);
        // SAFETY: `c + 8 <= count <= stride` and `check_h_edge_bounds(..., 2)` ensures rows `-stride` and `0` are disjoint and have 8 writable bytes at `+c`.
        unsafe {
            vst1_u8(
                plane.as_mut_ptr().add(edge_offset - stride + c),
                vqmovun_s16(p0_n),
            );
            vst1_u8(plane.as_mut_ptr().add(edge_offset + c), vqmovun_s16(q0_n));
        }
        c += 8;
    }
    for col in c..count {
        let mut s = [
            plane[edge_offset - 2 * stride + col],
            plane[edge_offset - stride + col],
            plane[edge_offset + col],
            plane[edge_offset + stride + col],
        ];
        filter_simple_scalar(&mut s, blimit);
        plane[edge_offset - stride + col] = s[1];
        plane[edge_offset + col] = s[2];
    }
}

/// Apply the simple VP8 loop filter to a vertical edge (`count` rows) using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_v_edge_bounds(plane.len(), stride, edge_offset, count, 2)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_vp8_lpf_simple_v(
    plane: &mut [u8],
    stride: usize,
    edge_offset: usize,
    count: usize,
    blimit: i32,
) {
    use core::arch::aarch64::{
        vabsq_s16, vaddq_s16, vbslq_s16, vcgtq_s16, vdupq_n_s16, vgetq_lane_s16, vmaxq_s16,
        vminq_s16, vmulq_n_s16, vmvnq_u16, vsetq_lane_s16, vshlq_n_s16, vshrq_n_s16, vsubq_s16,
    };
    let mut r = 0usize;
    while r + 8 <= count {
        let mut s = [vdupq_n_s16(0); 4];
        for row in 0..8 {
            let idx = edge_offset + (r + row) * stride;
            for k in 0..4 {
                let v = i16::from(plane[idx - 2 + k]);
                s[k] = match row {
                    0 => vsetq_lane_s16::<0>(v, s[k]),
                    1 => vsetq_lane_s16::<1>(v, s[k]),
                    2 => vsetq_lane_s16::<2>(v, s[k]),
                    3 => vsetq_lane_s16::<3>(v, s[k]),
                    4 => vsetq_lane_s16::<4>(v, s[k]),
                    5 => vsetq_lane_s16::<5>(v, s[k]),
                    6 => vsetq_lane_s16::<6>(v, s[k]),
                    _ => vsetq_lane_s16::<7>(v, s[k]),
                };
            }
        }
        let b_sum = vaddq_s16(
            vshlq_n_s16::<1>(vabsq_s16(vsubq_s16(s[1], s[2]))),
            vshrq_n_s16::<1>(vabsq_s16(vsubq_s16(s[0], s[3]))),
        );
        let mask = vmvnq_u16(vcgtq_s16(b_sum, vdupq_n_s16(blimit as i16)));
        let clamp_s8_v = |v| vminq_s16(vmaxq_s16(v, vdupq_n_s16(-128)), vdupq_n_s16(127));
        let clamp_u8_v = |v| vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vdupq_n_s16(255));
        let a = clamp_s8_v(vaddq_s16(
            clamp_s8_v(vsubq_s16(s[0], s[3])),
            vmulq_n_s16(vsubq_s16(s[2], s[1]), 3),
        ));
        let f1 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(4))));
        let f2 = vshrq_n_s16::<3>(clamp_s8_v(vaddq_s16(a, vdupq_n_s16(3))));
        let p0_n = vbslq_s16(mask, clamp_u8_v(vaddq_s16(s[1], f2)), s[1]);
        let q0_n = vbslq_s16(mask, clamp_u8_v(vsubq_s16(s[2], f1)), s[2]);
        for row in 0..8 {
            let idx = edge_offset + (r + row) * stride;
            plane[idx - 1] = match row {
                0 => vgetq_lane_s16::<0>(p0_n),
                1 => vgetq_lane_s16::<1>(p0_n),
                2 => vgetq_lane_s16::<2>(p0_n),
                3 => vgetq_lane_s16::<3>(p0_n),
                4 => vgetq_lane_s16::<4>(p0_n),
                5 => vgetq_lane_s16::<5>(p0_n),
                6 => vgetq_lane_s16::<6>(p0_n),
                _ => vgetq_lane_s16::<7>(p0_n),
            } as u8;
            plane[idx] = match row {
                0 => vgetq_lane_s16::<0>(q0_n),
                1 => vgetq_lane_s16::<1>(q0_n),
                2 => vgetq_lane_s16::<2>(q0_n),
                3 => vgetq_lane_s16::<3>(q0_n),
                4 => vgetq_lane_s16::<4>(q0_n),
                5 => vgetq_lane_s16::<5>(q0_n),
                6 => vgetq_lane_s16::<6>(q0_n),
                _ => vgetq_lane_s16::<7>(q0_n),
            } as u8;
        }
        r += 8;
    }
    for row in r..count {
        let idx = edge_offset + row * stride;
        let mut s = [0u8; 4];
        s.copy_from_slice(&plane[idx - 2..idx + 2]);
        filter_simple_scalar(&mut s, blimit);
        plane[idx - 1..idx + 1].copy_from_slice(&s[1..3]);
    }
}
