// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Runtime-dispatched JPEG SIMD kernels (`Avx2`, `Sse41`, `Neon`, `Scalar`):
//! - 8-bit (`PASS1_BITS = 2`) and 12-bit (`PASS1_BITS = 1`) integer LLM IDCT
//! - 8-bit and 12-bit integer LLM FDCT + division-free reciprocal quantization
//! - IJG `jdcolor` / `jccolor` planar YCbCr <-> packed RGB conversion
//! - IJG `jdsample` fancy upsampling (`h2v1`, `h2v2`, `h1v2`) and `jcsample` box downsampling

use crate::SimdLevel;

const CONST_BITS: u32 = 13;
const PASS1_BITS_8: u32 = 2;
const PASS1_BITS_12: u32 = 1;

const FIX_0_298_631_336: i32 = 2446;
const FIX_0_390_180_644: i32 = 3196;
const FIX_0_541_196_100: i32 = 4433;
const FIX_0_765_366_865: i32 = 6270;
const FIX_0_899_976_223: i32 = 7373;
const FIX_1_175_875_602: i32 = 9633;
const FIX_1_501_321_110: i32 = 12299;
const FIX_1_847_759_065: i32 = 15137;
const FIX_1_961_570_560: i32 = 16069;
const FIX_2_053_119_869: i32 = 16819;
const FIX_2_562_915_447: i32 = 20995;
const FIX_3_072_711_026: i32 = 25172;

// 12-bit intermediate bound: +/- 2^26 keeps all i64 products < 2^41 (far below i64::MAX)
// while never clipping any valid 12-bit JPEG coefficient or Pass-1 intermediate.
const U12_INTERMEDIATE_CLAMP: i64 = 67_108_864;

#[inline]
const fn descale_i32(x: i32, n: u32) -> i32 {
    (x + (1 << (n - 1))) >> n
}

#[inline]
const fn descale_i64(x: i64, n: u32) -> i64 {
    (x + (1i64 << (n - 1))) >> n
}

#[inline]
fn check_8x8_stride(len: usize, stride: usize) -> bool {
    stride >= 8
        && 7usize
            .checked_mul(stride)
            .and_then(|s| s.checked_add(8))
            .is_some_and(|req| len >= req)
}

// ============================================================================
// 8-bit Integer IDCT (CONST_BITS = 13, PASS1_BITS = 2)
// ============================================================================

/// Perform an 8x8 8-bit integer IDCT (IJG `jidctint.c`, `CONST_BITS = 13`, `PASS1_BITS = 2`)
/// using the highest detected [`SimdLevel`].
#[inline]
pub fn idct8x8_u8(coeffs: &[i32; 64], quant: &[u16; 64], out: &mut [u8], out_stride: usize) {
    idct8x8_u8_with_level(coeffs, quant, out, out_stride, SimdLevel::detect());
}

/// Perform an 8x8 8-bit integer IDCT using an explicit [`SimdLevel`].
///
/// Dequantized products and Pass-1 intermediates are clamped to `[-16384, 16383]` so
/// adversarial inputs can never overflow `i32` (`SAFE-S1T05-004`).
pub fn idct8x8_u8_with_level(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u8],
    out_stride: usize,
    level: SimdLevel,
) {
    if !check_8x8_stride(out.len(), out_stride) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
            unsafe { avx2_idct8x8_u8(coeffs, quant, out, out_stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
            unsafe { sse41_idct8x8_u8(coeffs, quant, out, out_stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
        unsafe { neon_idct8x8_u8(coeffs, quant, out, out_stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_idct8x8_u8(coeffs, quant, out, out_stride);
}

#[inline]
fn dequant_u8_clamped(coeffs: &[i32; 64], quant: &[u16; 64]) -> [i32; 64] {
    let mut nat = [0i32; 64];
    for i in 0..64 {
        nat[i] = (i64::from(coeffs[i]) * i64::from(quant[i])).clamp(-16384, 16383) as i32;
    }
    nat
}

#[inline]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn idct_1d_8bit_step(
    x0: i32,
    x1: i32,
    x2: i32,
    x3: i32,
    x4: i32,
    x5: i32,
    x6: i32,
    x7: i32,
    shift: u32,
) -> [i32; 8] {
    let z1 = (x2 + x6) * FIX_0_541_196_100;
    let tmp2 = z1 + x6 * (-FIX_1_847_759_065);
    let tmp3 = z1 + x2 * FIX_0_765_366_865;

    let tmp0 = (x0 + x4) << CONST_BITS;
    let tmp1 = (x0 - x4) << CONST_BITS;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let mut o0 = x7;
    let mut o1 = x5;
    let mut o2 = x3;
    let mut o3 = x1;

    let oz1 = o0 + o3;
    let oz2 = o1 + o2;
    let oz3 = o0 + o2;
    let oz4 = o1 + o3;
    let oz5 = (oz3 + oz4) * FIX_1_175_875_602;

    o0 *= FIX_0_298_631_336;
    o1 *= FIX_2_053_119_869;
    o2 *= FIX_3_072_711_026;
    o3 *= FIX_1_501_321_110;
    let oz1 = oz1 * (-FIX_0_899_976_223);
    let oz2 = oz2 * (-FIX_2_562_915_447);
    let oz3 = oz3 * (-FIX_1_961_570_560) + oz5;
    let oz4 = oz4 * (-FIX_0_390_180_644) + oz5;

    o0 += oz1 + oz3;
    o1 += oz2 + oz4;
    o2 += oz2 + oz3;
    o3 += oz1 + oz4;

    [
        descale_i32(tmp10 + o3, shift),
        descale_i32(tmp11 + o2, shift),
        descale_i32(tmp12 + o1, shift),
        descale_i32(tmp13 + o0, shift),
        descale_i32(tmp13 - o0, shift),
        descale_i32(tmp12 - o1, shift),
        descale_i32(tmp11 - o2, shift),
        descale_i32(tmp10 - o3, shift),
    ]
}

fn scalar_idct8x8_u8(coeffs: &[i32; 64], quant: &[u16; 64], out: &mut [u8], out_stride: usize) {
    let nat = dequant_u8_clamped(coeffs, quant);
    let mut ws = [0i32; 64];
    for col in 0..8 {
        if nat[col + 8] == 0
            && nat[col + 16] == 0
            && nat[col + 24] == 0
            && nat[col + 32] == 0
            && nat[col + 40] == 0
            && nat[col + 48] == 0
            && nat[col + 56] == 0
        {
            let dc = (nat[col] << PASS1_BITS_8).clamp(-16384, 16383);
            for r in 0..8 {
                ws[col + r * 8] = dc;
            }
            continue;
        }
        let col_out = idct_1d_8bit_step(
            nat[col],
            nat[col + 8],
            nat[col + 16],
            nat[col + 24],
            nat[col + 32],
            nat[col + 40],
            nat[col + 48],
            nat[col + 56],
            CONST_BITS - PASS1_BITS_8,
        );
        for r in 0..8 {
            ws[col + r * 8] = col_out[r].clamp(-16384, 16383);
        }
    }

    let shift2 = CONST_BITS + PASS1_BITS_8 + 3;
    for row in 0..8 {
        let b = row * 8;
        let dst = &mut out[row * out_stride..row * out_stride + 8];
        if ws[b + 1] == 0
            && ws[b + 2] == 0
            && ws[b + 3] == 0
            && ws[b + 4] == 0
            && ws[b + 5] == 0
            && ws[b + 6] == 0
            && ws[b + 7] == 0
        {
            let dc = (descale_i32(ws[b], PASS1_BITS_8 + 3) + 128).clamp(0, 255) as u8;
            dst.fill(dc);
            continue;
        }
        let row_out = idct_1d_8bit_step(
            ws[b],
            ws[b + 1],
            ws[b + 2],
            ws[b + 3],
            ws[b + 4],
            ws[b + 5],
            ws[b + 6],
            ws[b + 7],
            shift2,
        );
        for c in 0..8 {
            dst[c] = (row_out[c] + 128).clamp(0, 255) as u8;
        }
    }
}

/// Transpose an 8x8 matrix of `i32` values in 8 AVX2 registers in place.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_transpose_8x8_i32(rows: &mut [core::arch::x86_64::__m256i; 8]) {
    use core::arch::x86_64::{
        _mm256_permute2x128_si256, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
        _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    };
    let t0 = _mm256_unpacklo_epi32(rows[0], rows[1]);
    let t1 = _mm256_unpackhi_epi32(rows[0], rows[1]);
    let t2 = _mm256_unpacklo_epi32(rows[2], rows[3]);
    let t3 = _mm256_unpackhi_epi32(rows[2], rows[3]);
    let t4 = _mm256_unpacklo_epi32(rows[4], rows[5]);
    let t5 = _mm256_unpackhi_epi32(rows[4], rows[5]);
    let t6 = _mm256_unpacklo_epi32(rows[6], rows[7]);
    let t7 = _mm256_unpackhi_epi32(rows[6], rows[7]);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    rows[0] = _mm256_permute2x128_si256::<0x20>(u0, u4);
    rows[1] = _mm256_permute2x128_si256::<0x20>(u1, u5);
    rows[2] = _mm256_permute2x128_si256::<0x20>(u2, u6);
    rows[3] = _mm256_permute2x128_si256::<0x20>(u3, u7);
    rows[4] = _mm256_permute2x128_si256::<0x31>(u0, u4);
    rows[5] = _mm256_permute2x128_si256::<0x31>(u1, u5);
    rows[6] = _mm256_permute2x128_si256::<0x31>(u2, u6);
    rows[7] = _mm256_permute2x128_si256::<0x31>(u3, u7);
}

/// Transpose an 8x8 matrix of `i16` values in 8 SSE4.1/SSSE3 registers in place.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_transpose_8x8_i16(rows: &mut [core::arch::x86_64::__m128i; 8]) {
    use core::arch::x86_64::{
        _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
        _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };
    let t0 = _mm_unpacklo_epi16(rows[0], rows[1]);
    let t1 = _mm_unpackhi_epi16(rows[0], rows[1]);
    let t2 = _mm_unpacklo_epi16(rows[2], rows[3]);
    let t3 = _mm_unpackhi_epi16(rows[2], rows[3]);
    let t4 = _mm_unpacklo_epi16(rows[4], rows[5]);
    let t5 = _mm_unpackhi_epi16(rows[4], rows[5]);
    let t6 = _mm_unpacklo_epi16(rows[6], rows[7]);
    let t7 = _mm_unpackhi_epi16(rows[6], rows[7]);

    let u0 = _mm_unpacklo_epi32(t0, t2);
    let u1 = _mm_unpackhi_epi32(t0, t2);
    let u2 = _mm_unpacklo_epi32(t1, t3);
    let u3 = _mm_unpackhi_epi32(t1, t3);
    let u4 = _mm_unpacklo_epi32(t4, t6);
    let u5 = _mm_unpackhi_epi32(t4, t6);
    let u6 = _mm_unpacklo_epi32(t5, t7);
    let u7 = _mm_unpackhi_epi32(t5, t7);

    rows[0] = _mm_unpacklo_epi64(u0, u4);
    rows[1] = _mm_unpackhi_epi64(u0, u4);
    rows[2] = _mm_unpacklo_epi64(u1, u5);
    rows[3] = _mm_unpackhi_epi64(u1, u5);
    rows[4] = _mm_unpacklo_epi64(u2, u6);
    rows[5] = _mm_unpackhi_epi64(u2, u6);
    rows[6] = _mm_unpacklo_epi64(u3, u7);
    rows[7] = _mm_unpackhi_epi64(u3, u7);
}

/// Perform 1-D 8-point 8-bit LLM IDCT across 8 `i32` columns in AVX2 registers.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_idct_1d_8bit(
    x: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_slli_epi32,
        _mm256_sub_epi32,
    };

    let z1 = _mm256_mullo_epi32(
        _mm256_add_epi32(x[2], x[6]),
        _mm256_set1_epi32(FIX_0_541_196_100),
    );
    let tmp2 = _mm256_add_epi32(
        z1,
        _mm256_mullo_epi32(x[6], _mm256_set1_epi32(-FIX_1_847_759_065)),
    );
    let tmp3 = _mm256_add_epi32(
        z1,
        _mm256_mullo_epi32(x[2], _mm256_set1_epi32(FIX_0_765_366_865)),
    );

    let tmp0 = _mm256_slli_epi32::<13>(_mm256_add_epi32(x[0], x[4]));
    let tmp1 = _mm256_slli_epi32::<13>(_mm256_sub_epi32(x[0], x[4]));

    let tmp10 = _mm256_add_epi32(tmp0, tmp3);
    let tmp13 = _mm256_sub_epi32(tmp0, tmp3);
    let tmp11 = _mm256_add_epi32(tmp1, tmp2);
    let tmp12 = _mm256_sub_epi32(tmp1, tmp2);

    let oz1 = _mm256_add_epi32(x[7], x[1]);
    let oz2 = _mm256_add_epi32(x[5], x[3]);
    let oz3 = _mm256_add_epi32(x[7], x[3]);
    let oz4 = _mm256_add_epi32(x[5], x[1]);
    let oz5 = _mm256_mullo_epi32(
        _mm256_add_epi32(oz3, oz4),
        _mm256_set1_epi32(FIX_1_175_875_602),
    );

    let o0 = _mm256_mullo_epi32(x[7], _mm256_set1_epi32(FIX_0_298_631_336));
    let o1 = _mm256_mullo_epi32(x[5], _mm256_set1_epi32(FIX_2_053_119_869));
    let o2 = _mm256_mullo_epi32(x[3], _mm256_set1_epi32(FIX_3_072_711_026));
    let o3 = _mm256_mullo_epi32(x[1], _mm256_set1_epi32(FIX_1_501_321_110));

    let oz1 = _mm256_mullo_epi32(oz1, _mm256_set1_epi32(-FIX_0_899_976_223));
    let oz2 = _mm256_mullo_epi32(oz2, _mm256_set1_epi32(-FIX_2_562_915_447));
    let oz3 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz3, _mm256_set1_epi32(-FIX_1_961_570_560)),
        oz5,
    );
    let oz4 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz4, _mm256_set1_epi32(-FIX_0_390_180_644)),
        oz5,
    );

    let r0 = _mm256_add_epi32(o0, _mm256_add_epi32(oz1, oz3));
    let r1 = _mm256_add_epi32(o1, _mm256_add_epi32(oz2, oz4));
    let r2 = _mm256_add_epi32(o2, _mm256_add_epi32(oz2, oz3));
    let r3 = _mm256_add_epi32(o3, _mm256_add_epi32(oz1, oz4));

    [
        _mm256_add_epi32(tmp10, r3),
        _mm256_add_epi32(tmp11, r2),
        _mm256_add_epi32(tmp12, r1),
        _mm256_add_epi32(tmp13, r0),
        _mm256_sub_epi32(tmp13, r0),
        _mm256_sub_epi32(tmp12, r1),
        _mm256_sub_epi32(tmp11, r2),
        _mm256_sub_epi32(tmp10, r3),
    ]
}

/// Perform an 8x8 8-bit integer IDCT into `out` using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_idct8x8_u8(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u8],
    out_stride: usize,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_storel_epi64, _mm256_add_epi32, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epi32, _mm256_min_epi32,
        _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_srai_epi32,
    };

    let nat = dequant_u8_clamped(coeffs, quant);
    let mut rows = [_mm256_setzero_si256(); 8];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `nat` is `[i32; 64]`; `r < 8` guarantees `r * 8 + 8 <= 64`, so unaligned 32-byte load is in bounds.
        *slot = unsafe { _mm256_loadu_si256(nat.as_ptr().add(r * 8).cast::<__m256i>()) };
    }

    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_8bit` operates purely on registers.
    let mut ws = unsafe { avx2_idct_1d_8bit(rows) };
    let bias1 = _mm256_set1_epi32(1 << 10);
    let lo_clamp = _mm256_set1_epi32(-16384);
    let hi_clamp = _mm256_set1_epi32(16383);
    for r in &mut ws {
        let shifted = _mm256_srai_epi32::<11>(_mm256_add_epi32(*r, bias1));
        *r = _mm256_min_epi32(_mm256_max_epi32(shifted, lo_clamp), hi_clamp);
    }

    // SAFETY: Caller guarantees `avx2`; `avx2_transpose_8x8_i32` operates purely on registers.
    unsafe { avx2_transpose_8x8_i32(&mut ws) };

    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_8bit` operates purely on registers.
    let res = unsafe { avx2_idct_1d_8bit(ws) };
    let bias2 = _mm256_set1_epi32(1 << 17);
    let c128 = _mm256_set1_epi32(128);
    let mut out_rows = [bias2; 8];
    for (dst, &src) in out_rows.iter_mut().zip(res.iter()) {
        *dst = _mm256_add_epi32(_mm256_srai_epi32::<18>(_mm256_add_epi32(src, bias2)), c128);
    }
    // Pass 2 transformed columns of the transposed work array; transpose back to row-major.
    // SAFETY: Caller guarantees `avx2`; `avx2_transpose_8x8_i32` operates purely on registers.
    unsafe { avx2_transpose_8x8_i32(&mut out_rows) };

    for r in 0..4 {
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            out_rows[r * 2],
            out_rows[r * 2 + 1],
        ));
        let p8 = _mm256_packus_epi16(p16, p16);
        let lo_lane = _mm256_castsi256_si128(p8);
        let hi_lane = _mm256_extracti128_si256::<1>(p8);
        // SAFETY: `check_8x8_stride(out.len(), out_stride)` ensures rows `r * 2` and `r * 2 + 1` (`<= 7`) are disjoint (`out_stride >= 8`) and each have 8 writable bytes.
        unsafe {
            _mm_storel_epi64(
                out.as_mut_ptr().add((r * 2) * out_stride).cast::<__m128i>(),
                lo_lane,
            );
            _mm_storel_epi64(
                out.as_mut_ptr()
                    .add((r * 2 + 1) * out_stride)
                    .cast::<__m128i>(),
                hi_lane,
            );
        }
    }
}

/// Perform 1-D 8-point 8-bit LLM IDCT across 4 interleaved `i16` columns in SSE4.1/SSSE3 registers.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_idct_1d_8bit_half(
    p04: core::arch::x86_64::__m128i,
    p26: core::arch::x86_64::__m128i,
    p75: core::arch::x86_64::__m128i,
    p31: core::arch::x86_64::__m128i,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::{_mm_add_epi32, _mm_madd_epi16, _mm_set_epi16, _mm_sub_epi32};

    let c_8192_p = _mm_set_epi16(8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192);
    let c_8192_m = _mm_set_epi16(-8192, 8192, -8192, 8192, -8192, 8192, -8192, 8192);
    let c_e1 = _mm_set_epi16(4433, 10703, 4433, 10703, 4433, 10703, 4433, 10703);
    let c_e2 = _mm_set_epi16(-10704, 4433, -10704, 4433, -10704, 4433, -10704, 4433);

    let e0 = _mm_madd_epi16(p04, c_8192_p);
    let e1 = _mm_madd_epi16(p04, c_8192_m);
    let e2 = _mm_madd_epi16(p26, c_e1);
    let e3 = _mm_madd_epi16(p26, c_e2);

    let t10 = _mm_add_epi32(e0, e2);
    let t13 = _mm_sub_epi32(e0, e2);
    let t11 = _mm_add_epi32(e1, e3);
    let t12 = _mm_sub_epi32(e1, e3);

    let o0 = _mm_add_epi32(
        _mm_madd_epi16(
            p75,
            _mm_set_epi16(9633, -11363, 9633, -11363, 9633, -11363, 9633, -11363),
        ),
        _mm_madd_epi16(
            p31,
            _mm_set_epi16(2260, -6436, 2260, -6436, 2260, -6436, 2260, -6436),
        ),
    );
    let o1 = _mm_add_epi32(
        _mm_madd_epi16(
            p75,
            _mm_set_epi16(2261, 9633, 2261, 9633, 2261, 9633, 2261, 9633),
        ),
        _mm_madd_epi16(
            p31,
            _mm_set_epi16(6437, -11362, 6437, -11362, 6437, -11362, 6437, -11362),
        ),
    );
    let o2 = _mm_add_epi32(
        _mm_madd_epi16(
            p75,
            _mm_set_epi16(-11362, -6436, -11362, -6436, -11362, -6436, -11362, -6436),
        ),
        _mm_madd_epi16(
            p31,
            _mm_set_epi16(9633, -2259, 9633, -2259, 9633, -2259, 9633, -2259),
        ),
    );
    let o3 = _mm_add_epi32(
        _mm_madd_epi16(
            p75,
            _mm_set_epi16(6437, 2260, 6437, 2260, 6437, 2260, 6437, 2260),
        ),
        _mm_madd_epi16(
            p31,
            _mm_set_epi16(11363, 9633, 11363, 9633, 11363, 9633, 11363, 9633),
        ),
    );

    [
        _mm_add_epi32(t10, o3),
        _mm_add_epi32(t11, o2),
        _mm_add_epi32(t12, o1),
        _mm_add_epi32(t13, o0),
        _mm_sub_epi32(t13, o0),
        _mm_sub_epi32(t12, o1),
        _mm_sub_epi32(t11, o2),
        _mm_sub_epi32(t10, o3),
    ]
}

/// Perform an 8x8 8-bit integer IDCT into `out` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_idct8x8_u8(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u8],
    out_stride: usize,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_max_epi16, _mm_min_epi16, _mm_packs_epi32,
        _mm_packus_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_srai_epi32, _mm_storel_epi64,
        _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    };

    let nat = dequant_u8_clamped(coeffs, quant);
    let mut rows = [_mm_set1_epi16(0); 8];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `nat` is `[i32; 64]`; `r < 8` ensures `r * 8 + 4 <= 64`, so unaligned 16-byte load is in bounds.
        let lo = unsafe { _mm_loadu_si128(nat.as_ptr().add(r * 8).cast::<__m128i>()) };
        // SAFETY: `nat` is `[i32; 64]`; `r < 8` ensures `r * 8 + 8 <= 64`, so unaligned 16-byte load is in bounds.
        let hi = unsafe { _mm_loadu_si128(nat.as_ptr().add(r * 8 + 4).cast::<__m128i>()) };
        *slot = _mm_packs_epi32(lo, hi);
    }

    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_8bit_half` operates purely on registers.
    let lo_res = unsafe {
        sse41_idct_1d_8bit_half(
            _mm_unpacklo_epi16(rows[0], rows[4]),
            _mm_unpacklo_epi16(rows[2], rows[6]),
            _mm_unpacklo_epi16(rows[7], rows[5]),
            _mm_unpacklo_epi16(rows[3], rows[1]),
        )
    };
    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_8bit_half` operates purely on registers.
    let hi_res = unsafe {
        sse41_idct_1d_8bit_half(
            _mm_unpackhi_epi16(rows[0], rows[4]),
            _mm_unpackhi_epi16(rows[2], rows[6]),
            _mm_unpackhi_epi16(rows[7], rows[5]),
            _mm_unpackhi_epi16(rows[3], rows[1]),
        )
    };

    let bias1 = _mm_set1_epi32(1 << 10);
    let lo_clamp = _mm_set1_epi16(-16384);
    let hi_clamp = _mm_set1_epi16(16383);
    for r in 0..8 {
        let l = _mm_srai_epi32::<11>(_mm_add_epi32(lo_res[r], bias1));
        let h = _mm_srai_epi32::<11>(_mm_add_epi32(hi_res[r], bias1));
        let p = _mm_packs_epi32(l, h);
        rows[r] = _mm_min_epi16(_mm_max_epi16(p, lo_clamp), hi_clamp);
    }

    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_transpose_8x8_i16` operates purely on registers.
    unsafe { sse41_transpose_8x8_i16(&mut rows) };

    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_8bit_half` operates purely on registers.
    let lo_res2 = unsafe {
        sse41_idct_1d_8bit_half(
            _mm_unpacklo_epi16(rows[0], rows[4]),
            _mm_unpacklo_epi16(rows[2], rows[6]),
            _mm_unpacklo_epi16(rows[7], rows[5]),
            _mm_unpacklo_epi16(rows[3], rows[1]),
        )
    };
    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_8bit_half` operates purely on registers.
    let hi_res2 = unsafe {
        sse41_idct_1d_8bit_half(
            _mm_unpackhi_epi16(rows[0], rows[4]),
            _mm_unpackhi_epi16(rows[2], rows[6]),
            _mm_unpackhi_epi16(rows[7], rows[5]),
            _mm_unpackhi_epi16(rows[3], rows[1]),
        )
    };

    let bias2 = _mm_set1_epi32(1 << 17);
    let c128 = _mm_set1_epi32(128);
    for r in 0..8 {
        let l = _mm_add_epi32(_mm_srai_epi32::<18>(_mm_add_epi32(lo_res2[r], bias2)), c128);
        let h = _mm_add_epi32(_mm_srai_epi32::<18>(_mm_add_epi32(hi_res2[r], bias2)), c128);
        rows[r] = _mm_packs_epi32(l, h);
    }
    // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_transpose_8x8_i16` operates purely on registers.
    unsafe { sse41_transpose_8x8_i16(&mut rows) };
    for (r, &row) in rows.iter().enumerate() {
        let p8 = _mm_packus_epi16(row, row);
        // SAFETY: `r < 8` and `check_8x8_stride(out.len(), out_stride)` ensures `r * out_stride + 8 <= out.len()`; 8-byte store is in bounds.
        unsafe { _mm_storel_epi64(out.as_mut_ptr().add(r * out_stride).cast::<__m128i>(), p8) };
    }
}

/// Perform an 8x8 8-bit integer IDCT into `out` using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_idct8x8_u8(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u8],
    out_stride: usize,
) {
    use core::arch::aarch64::{
        int32x4_t, vaddq_s32, vcombine_s16, vdupq_n_s32, vld1q_s32, vmaxq_s32, vminq_s32,
        vmlaq_n_s32, vmulq_n_s32, vqmovn_s32, vqmovun_s16, vshlq_n_s32, vshrq_n_s32, vst1_u8,
        vst1q_s32, vsubq_s32,
    };
    let nat = dequant_u8_clamped(coeffs, quant);
    let mut ws = [0i32; 64];
    for half in 0..2 {
        let off = half * 4;
        let load_col = |r: usize| -> int32x4_t {
            // SAFETY: `r < 8` and `off in {0, 4}`, so `r * 8 + off + 4 <= 64 == nat.len()`; `vld1q_s32` reads 4 `i32`s in bounds.
            unsafe { vld1q_s32(nat.as_ptr().add(r * 8 + off)) }
        };
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (
            load_col(0),
            load_col(1),
            load_col(2),
            load_col(3),
            load_col(4),
            load_col(5),
            load_col(6),
            load_col(7),
        );
        let z1 = vmulq_n_s32(vaddq_s32(x2, x6), FIX_0_541_196_100);
        let tmp2 = vmlaq_n_s32(z1, x6, -FIX_1_847_759_065);
        let tmp3 = vmlaq_n_s32(z1, x2, FIX_0_765_366_865);
        let tmp0 = vshlq_n_s32::<13>(vaddq_s32(x0, x4));
        let tmp1 = vshlq_n_s32::<13>(vsubq_s32(x0, x4));
        let (t10, t13, t11, t12) = (
            vaddq_s32(tmp0, tmp3),
            vsubq_s32(tmp0, tmp3),
            vaddq_s32(tmp1, tmp2),
            vsubq_s32(tmp1, tmp2),
        );
        let (oz1, oz2, oz3, oz4) = (
            vaddq_s32(x7, x1),
            vaddq_s32(x5, x3),
            vaddq_s32(x7, x3),
            vaddq_s32(x5, x1),
        );
        let oz5 = vmulq_n_s32(vaddq_s32(oz3, oz4), FIX_1_175_875_602);
        let o0 = vaddq_s32(
            vmulq_n_s32(x7, FIX_0_298_631_336),
            vaddq_s32(
                vmulq_n_s32(oz1, -FIX_0_899_976_223),
                vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o1 = vaddq_s32(
            vmulq_n_s32(x5, FIX_2_053_119_869),
            vaddq_s32(
                vmulq_n_s32(oz2, -FIX_2_562_915_447),
                vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let o2 = vaddq_s32(
            vmulq_n_s32(x3, FIX_3_072_711_026),
            vaddq_s32(
                vmulq_n_s32(oz2, -FIX_2_562_915_447),
                vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o3 = vaddq_s32(
            vmulq_n_s32(x1, FIX_1_501_321_110),
            vaddq_s32(
                vmulq_n_s32(oz1, -FIX_0_899_976_223),
                vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let b1 = vdupq_n_s32(1 << 10);
        let lo_c = vdupq_n_s32(-16384);
        let hi_c = vdupq_n_s32(16383);
        let res = [
            vaddq_s32(t10, o3),
            vaddq_s32(t11, o2),
            vaddq_s32(t12, o1),
            vaddq_s32(t13, o0),
            vsubq_s32(t13, o0),
            vsubq_s32(t12, o1),
            vsubq_s32(t11, o2),
            vsubq_s32(t10, o3),
        ];
        for (r, v) in res.iter().enumerate() {
            let s = vminq_s32(vmaxq_s32(vshrq_n_s32::<11>(vaddq_s32(*v, b1)), lo_c), hi_c);
            // SAFETY: `r < 8` and `off in {0, 4}` guarantees `r * 8 + off + 4 <= 64 == ws.len()`; `vst1q_s32` stores 4 `i32`s in bounds.
            unsafe { vst1q_s32(ws.as_mut_ptr().add(r * 8 + off), s) };
        }
    }
    let mut ws_t = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            ws_t[c * 8 + r] = ws[r * 8 + c];
        }
    }
    let mut out_tmp = [0i32; 64];
    for half in 0..2 {
        let off = half * 4;
        let load_col = |r: usize| -> int32x4_t {
            // SAFETY: `r < 8` and `off in {0, 4}` guarantees `r * 8 + off + 4 <= 64 == ws_t.len()`; `vld1q_s32` reads 4 `i32`s in bounds.
            unsafe { vld1q_s32(ws_t.as_ptr().add(r * 8 + off)) }
        };
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (
            load_col(0),
            load_col(1),
            load_col(2),
            load_col(3),
            load_col(4),
            load_col(5),
            load_col(6),
            load_col(7),
        );
        let z1 = vmulq_n_s32(vaddq_s32(x2, x6), FIX_0_541_196_100);
        let tmp2 = vmlaq_n_s32(z1, x6, -FIX_1_847_759_065);
        let tmp3 = vmlaq_n_s32(z1, x2, FIX_0_765_366_865);
        let tmp0 = vshlq_n_s32::<13>(vaddq_s32(x0, x4));
        let tmp1 = vshlq_n_s32::<13>(vsubq_s32(x0, x4));
        let (t10, t13, t11, t12) = (
            vaddq_s32(tmp0, tmp3),
            vsubq_s32(tmp0, tmp3),
            vaddq_s32(tmp1, tmp2),
            vsubq_s32(tmp1, tmp2),
        );
        let (oz1, oz2, oz3, oz4) = (
            vaddq_s32(x7, x1),
            vaddq_s32(x5, x3),
            vaddq_s32(x7, x3),
            vaddq_s32(x5, x1),
        );
        let oz5 = vmulq_n_s32(vaddq_s32(oz3, oz4), FIX_1_175_875_602);
        let o0 = vaddq_s32(
            vmulq_n_s32(x7, FIX_0_298_631_336),
            vaddq_s32(
                vmulq_n_s32(oz1, -FIX_0_899_976_223),
                vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o1 = vaddq_s32(
            vmulq_n_s32(x5, FIX_2_053_119_869),
            vaddq_s32(
                vmulq_n_s32(oz2, -FIX_2_562_915_447),
                vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let o2 = vaddq_s32(
            vmulq_n_s32(x3, FIX_3_072_711_026),
            vaddq_s32(
                vmulq_n_s32(oz2, -FIX_2_562_915_447),
                vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o3 = vaddq_s32(
            vmulq_n_s32(x1, FIX_1_501_321_110),
            vaddq_s32(
                vmulq_n_s32(oz1, -FIX_0_899_976_223),
                vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let b2 = vdupq_n_s32(1 << 17);
        let c128 = vdupq_n_s32(128);
        let res = [
            vaddq_s32(t10, o3),
            vaddq_s32(t11, o2),
            vaddq_s32(t12, o1),
            vaddq_s32(t13, o0),
            vsubq_s32(t13, o0),
            vsubq_s32(t12, o1),
            vsubq_s32(t11, o2),
            vsubq_s32(t10, o3),
        ];
        for (c, v) in res.iter().enumerate() {
            let val = vaddq_s32(vshrq_n_s32::<18>(vaddq_s32(*v, b2)), c128);
            // SAFETY: `c < 8` and `off in {0, 4}` guarantees `c * 8 + off + 4 <= 64 == out_tmp.len()`; `vst1q_s32` stores 4 `i32`s in bounds.
            unsafe { vst1q_s32(out_tmp.as_mut_ptr().add(c * 8 + off), val) };
        }
    }
    let mut row_vals = [0i32; 8];
    for r in 0..8 {
        for c in 0..8 {
            row_vals[c] = out_tmp[c * 8 + r];
        }
        // SAFETY: `row_vals` is `[i32; 8]`; `vld1q_s32` reads 4 `i32`s from `[0..4]` in bounds.
        let lo = unsafe { vld1q_s32(row_vals.as_ptr()) };
        // SAFETY: `row_vals` is `[i32; 8]`; `vld1q_s32` reads 4 `i32`s from `[4..8]` in bounds.
        let hi = unsafe { vld1q_s32(row_vals.as_ptr().add(4)) };
        let p8 = vqmovun_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        // SAFETY: `r < 8` and `check_8x8_stride(out.len(), out_stride)` ensures `r * out_stride + 8 <= out.len()`; `vst1_u8` stores 8 bytes in bounds.
        unsafe { vst1_u8(out.as_mut_ptr().add(r * out_stride), p8) };
    }
}

// ============================================================================
// 12-bit Integer IDCT (CONST_BITS = 13, PASS1_BITS = 1, +2048, [0..=4095])
// ============================================================================

/// Perform an 8x8 12-bit integer IDCT matching `libjpeg-turbo` `jpeg12_idct_islow`
/// (`CONST_BITS = 13`, `PASS1_BITS = 1`) using the highest detected [`SimdLevel`].
#[inline]
pub fn idct8x8_u12(coeffs: &[i32; 64], quant: &[u16; 64], out: &mut [u16], out_stride: usize) {
    idct8x8_u12_with_level(coeffs, quant, out, out_stride, SimdLevel::detect());
}

/// Perform an 8x8 12-bit integer IDCT (`CONST_BITS = 13`, `PASS1_BITS = 1`) using an explicit [`SimdLevel`].
pub fn idct8x8_u12_with_level(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u16],
    out_stride: usize,
    level: SimdLevel,
) {
    if !check_8x8_stride(out.len(), out_stride) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
            unsafe { avx2_idct8x8_u12(coeffs, quant, out, out_stride) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
            unsafe { sse41_idct8x8_u12(coeffs, quant, out, out_stride) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: `neon` CPU support verified above and `check_8x8_stride(out.len(), out_stride)` holds.
        unsafe { neon_idct8x8_u12(coeffs, quant, out, out_stride) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_idct8x8_u12(coeffs, quant, out, out_stride);
}

#[inline]
fn dequant_u12_clamped(coeffs: &[i32; 64], quant: &[u16; 64]) -> [i32; 64] {
    let mut nat = [0i32; 64];
    for i in 0..64 {
        nat[i] = (i64::from(coeffs[i]) * i64::from(quant[i]))
            .clamp(-U12_INTERMEDIATE_CLAMP, U12_INTERMEDIATE_CLAMP) as i32;
    }
    nat
}

#[inline]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn idct_1d_i64_step(
    x0: i64,
    x1: i64,
    x2: i64,
    x3: i64,
    x4: i64,
    x5: i64,
    x6: i64,
    x7: i64,
    shift: u32,
) -> [i64; 8] {
    let z1 = (x2 + x6) * i64::from(FIX_0_541_196_100);
    let tmp2 = z1 + x6 * i64::from(-FIX_1_847_759_065);
    let tmp3 = z1 + x2 * i64::from(FIX_0_765_366_865);

    let tmp0 = (x0 + x4) << CONST_BITS;
    let tmp1 = (x0 - x4) << CONST_BITS;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let mut o0 = x7;
    let mut o1 = x5;
    let mut o2 = x3;
    let mut o3 = x1;

    let oz1 = o0 + o3;
    let oz2 = o1 + o2;
    let oz3 = o0 + o2;
    let oz4 = o1 + o3;
    let oz5 = (oz3 + oz4) * i64::from(FIX_1_175_875_602);

    o0 *= i64::from(FIX_0_298_631_336);
    o1 *= i64::from(FIX_2_053_119_869);
    o2 *= i64::from(FIX_3_072_711_026);
    o3 *= i64::from(FIX_1_501_321_110);
    let oz1 = oz1 * i64::from(-FIX_0_899_976_223);
    let oz2 = oz2 * i64::from(-FIX_2_562_915_447);
    let oz3 = oz3 * i64::from(-FIX_1_961_570_560) + oz5;
    let oz4 = oz4 * i64::from(-FIX_0_390_180_644) + oz5;

    o0 += oz1 + oz3;
    o1 += oz2 + oz4;
    o2 += oz2 + oz3;
    o3 += oz1 + oz4;

    [
        descale_i64(tmp10 + o3, shift),
        descale_i64(tmp11 + o2, shift),
        descale_i64(tmp12 + o1, shift),
        descale_i64(tmp13 + o0, shift),
        descale_i64(tmp13 - o0, shift),
        descale_i64(tmp12 - o1, shift),
        descale_i64(tmp11 - o2, shift),
        descale_i64(tmp10 - o3, shift),
    ]
}

fn scalar_idct8x8_u12(coeffs: &[i32; 64], quant: &[u16; 64], out: &mut [u16], out_stride: usize) {
    let nat = dequant_u12_clamped(coeffs, quant);
    let mut ws = [0i64; 64];
    for col in 0..8 {
        if nat[col + 8] == 0
            && nat[col + 16] == 0
            && nat[col + 24] == 0
            && nat[col + 32] == 0
            && nat[col + 40] == 0
            && nat[col + 48] == 0
            && nat[col + 56] == 0
        {
            let dc = (i64::from(nat[col]) << PASS1_BITS_12)
                .clamp(-U12_INTERMEDIATE_CLAMP, U12_INTERMEDIATE_CLAMP);
            for r in 0..8 {
                ws[col + r * 8] = dc;
            }
            continue;
        }
        let col_out = idct_1d_i64_step(
            i64::from(nat[col]),
            i64::from(nat[col + 8]),
            i64::from(nat[col + 16]),
            i64::from(nat[col + 24]),
            i64::from(nat[col + 32]),
            i64::from(nat[col + 40]),
            i64::from(nat[col + 48]),
            i64::from(nat[col + 56]),
            CONST_BITS - PASS1_BITS_12,
        );
        for r in 0..8 {
            ws[col + r * 8] = col_out[r].clamp(-U12_INTERMEDIATE_CLAMP, U12_INTERMEDIATE_CLAMP);
        }
    }

    let shift2 = CONST_BITS + PASS1_BITS_12 + 3;
    for row in 0..8 {
        let b = row * 8;
        let dst = &mut out[row * out_stride..row * out_stride + 8];
        if ws[b + 1] == 0
            && ws[b + 2] == 0
            && ws[b + 3] == 0
            && ws[b + 4] == 0
            && ws[b + 5] == 0
            && ws[b + 6] == 0
            && ws[b + 7] == 0
        {
            let dc = (descale_i64(ws[b], PASS1_BITS_12 + 3) + 2048).clamp(0, 4095) as u16;
            dst.fill(dc);
            continue;
        }
        let row_out = idct_1d_i64_step(
            ws[b],
            ws[b + 1],
            ws[b + 2],
            ws[b + 3],
            ws[b + 4],
            ws[b + 5],
            ws[b + 6],
            ws[b + 7],
            shift2,
        );
        for c in 0..8 {
            dst[c] = (row_out[c] + 2048).clamp(0, 4095) as u16;
        }
    }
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
    let toggled = _mm256_xor_si256(v, sign);
    _mm256_sub_epi64(_mm256_srli_epi64::<SHIFT>(toggled), sign_shifted)
}

/// Perform 1-D 8-point 12-bit LLM IDCT across 4 `i64` lanes in AVX2 registers.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_idct_1d_i64(
    x: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_mul_epi32, _mm256_set1_epi64x, _mm256_slli_epi64, _mm256_sub_epi64,
    };
    let z1 = _mm256_mul_epi32(
        _mm256_add_epi64(x[2], x[6]),
        _mm256_set1_epi64x(i64::from(FIX_0_541_196_100)),
    );
    let tmp2 = _mm256_add_epi64(
        z1,
        _mm256_mul_epi32(x[6], _mm256_set1_epi64x(i64::from(-FIX_1_847_759_065))),
    );
    let tmp3 = _mm256_add_epi64(
        z1,
        _mm256_mul_epi32(x[2], _mm256_set1_epi64x(i64::from(FIX_0_765_366_865))),
    );
    let tmp0 = _mm256_slli_epi64::<13>(_mm256_add_epi64(x[0], x[4]));
    let tmp1 = _mm256_slli_epi64::<13>(_mm256_sub_epi64(x[0], x[4]));
    let tmp10 = _mm256_add_epi64(tmp0, tmp3);
    let tmp13 = _mm256_sub_epi64(tmp0, tmp3);
    let tmp11 = _mm256_add_epi64(tmp1, tmp2);
    let tmp12 = _mm256_sub_epi64(tmp1, tmp2);

    let oz1 = _mm256_add_epi64(x[7], x[1]);
    let oz2 = _mm256_add_epi64(x[5], x[3]);
    let oz3 = _mm256_add_epi64(x[7], x[3]);
    let oz4 = _mm256_add_epi64(x[5], x[1]);
    let oz5 = _mm256_mul_epi32(
        _mm256_add_epi64(oz3, oz4),
        _mm256_set1_epi64x(i64::from(FIX_1_175_875_602)),
    );

    let o0 = _mm256_mul_epi32(x[7], _mm256_set1_epi64x(i64::from(FIX_0_298_631_336)));
    let o1 = _mm256_mul_epi32(x[5], _mm256_set1_epi64x(i64::from(FIX_2_053_119_869)));
    let o2 = _mm256_mul_epi32(x[3], _mm256_set1_epi64x(i64::from(FIX_3_072_711_026)));
    let o3 = _mm256_mul_epi32(x[1], _mm256_set1_epi64x(i64::from(FIX_1_501_321_110)));

    let oz1 = _mm256_mul_epi32(oz1, _mm256_set1_epi64x(i64::from(-FIX_0_899_976_223)));
    let oz2 = _mm256_mul_epi32(oz2, _mm256_set1_epi64x(i64::from(-FIX_2_562_915_447)));
    let oz3 = _mm256_add_epi64(
        _mm256_mul_epi32(oz3, _mm256_set1_epi64x(i64::from(-FIX_1_961_570_560))),
        oz5,
    );
    let oz4 = _mm256_add_epi64(
        _mm256_mul_epi32(oz4, _mm256_set1_epi64x(i64::from(-FIX_0_390_180_644))),
        oz5,
    );

    let r0 = _mm256_add_epi64(o0, _mm256_add_epi64(oz1, oz3));
    let r1 = _mm256_add_epi64(o1, _mm256_add_epi64(oz2, oz4));
    let r2 = _mm256_add_epi64(o2, _mm256_add_epi64(oz2, oz3));
    let r3 = _mm256_add_epi64(o3, _mm256_add_epi64(oz1, oz4));

    [
        _mm256_add_epi64(tmp10, r3),
        _mm256_add_epi64(tmp11, r2),
        _mm256_add_epi64(tmp12, r1),
        _mm256_add_epi64(tmp13, r0),
        _mm256_sub_epi64(tmp13, r0),
        _mm256_sub_epi64(tmp12, r1),
        _mm256_sub_epi64(tmp11, r2),
        _mm256_sub_epi64(tmp10, r3),
    ]
}

/// Pack the low 32 bits of two `i64x4` AVX2 registers (`lo`, `hi`) into one `i32x8` register.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_pack_i64_pair_to_i32(
    lo: core::arch::x86_64::__m256i,
    hi: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::{
        _mm256_permute4x64_epi64, _mm256_shuffle_epi32, _mm256_unpacklo_epi64,
    };
    // Input `lo` has `[a0, _, a1, _ | a2, _, a3, _]` and `hi` has `[b0, _, b1, _ | b2, _, b3, _]`.
    // `_mm256_shuffle_epi32::<0xD8>` packs bits `[0,2]` into `[0..63]` of each 128-bit lane:
    // `[a0, a1, _, _ | a2, a3, _, _]` and `[b0, b1, _, _ | b2, b3, _, _]`.
    let l = _mm256_shuffle_epi32::<0xD8>(lo);
    let h = _mm256_shuffle_epi32::<0xD8>(hi);
    let combined = _mm256_unpacklo_epi64(l, h); // [a0, a1, b0, b1 | a2, a3, b2, b3]
    _mm256_permute4x64_epi64::<0xD8>(combined) // [a0, a1, a2, a3 | b0, b1, b2, b3]
}

/// Perform an 8x8 12-bit integer IDCT into `out` using AVX2.
///
/// # Safety
/// - The CPU must support the `avx2` target feature.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_idct8x8_u12(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u16],
    out_stride: usize,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_storeu_si128, _mm256_add_epi32, _mm256_add_epi64,
        _mm256_castsi256_si128, _mm256_cvtepi32_epi64, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_max_epi32, _mm256_min_epi32, _mm256_packus_epi32,
        _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_set1_epi64x,
    };

    let nat = dequant_u12_clamped(coeffs, quant);
    let mut rows_lo = [_mm256_set1_epi64x(0); 8];
    let mut rows_hi = [_mm256_set1_epi64x(0); 8];
    for r in 0..8 {
        // SAFETY: `nat` is `[i32; 64]`; `r < 8` guarantees `r * 8 + 8 <= 64`, so unaligned 32-byte load is in bounds.
        let v = unsafe { _mm256_loadu_si256(nat.as_ptr().add(r * 8).cast::<__m256i>()) };
        rows_lo[r] = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
        rows_hi[r] = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v));
    }

    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_i64` operates purely on registers.
    let ws_lo = unsafe { avx2_idct_1d_i64(rows_lo) };
    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_i64` operates purely on registers.
    let ws_hi = unsafe { avx2_idct_1d_i64(rows_hi) };
    let b1 = _mm256_set1_epi64x(1i64 << 11);
    let lo_c = _mm256_set1_epi32(-(U12_INTERMEDIATE_CLAMP as i32));
    let hi_c = _mm256_set1_epi32(U12_INTERMEDIATE_CLAMP as i32);
    let mut ws = [lo_c; 8];
    for r in 0..8 {
        // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates purely on registers.
        let sl = unsafe { avx2_srai_epi64::<12>(_mm256_add_epi64(ws_lo[r], b1)) };
        // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates purely on registers.
        let sh = unsafe { avx2_srai_epi64::<12>(_mm256_add_epi64(ws_hi[r], b1)) };
        // SAFETY: Caller guarantees `avx2`; `avx2_pack_i64_pair_to_i32` operates purely on registers.
        let p = unsafe { avx2_pack_i64_pair_to_i32(sl, sh) };
        ws[r] = _mm256_min_epi32(_mm256_max_epi32(p, lo_c), hi_c);
    }

    // SAFETY: Caller guarantees `avx2`; `avx2_transpose_8x8_i32` operates purely on registers.
    unsafe { avx2_transpose_8x8_i32(&mut ws) };

    for r in 0..8 {
        rows_lo[r] = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(ws[r]));
        rows_hi[r] = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(ws[r]));
    }
    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_i64` operates purely on registers.
    let out_lo = unsafe { avx2_idct_1d_i64(rows_lo) };
    // SAFETY: Caller guarantees `avx2`; `avx2_idct_1d_i64` operates purely on registers.
    let out_hi = unsafe { avx2_idct_1d_i64(rows_hi) };
    let b2 = _mm256_set1_epi64x(1i64 << 16);
    let c2048 = _mm256_set1_epi32(2048);
    let zero = _mm256_set1_epi32(0);
    let max4095 = _mm256_set1_epi32(4095);
    let mut out_rows = [zero; 8];
    for (r, slot) in out_rows.iter_mut().enumerate() {
        // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates purely on registers.
        let sl = unsafe { avx2_srai_epi64::<17>(_mm256_add_epi64(out_lo[r], b2)) };
        // SAFETY: Caller guarantees `avx2`; `avx2_srai_epi64` operates purely on registers.
        let sh = unsafe { avx2_srai_epi64::<17>(_mm256_add_epi64(out_hi[r], b2)) };
        // SAFETY: Caller guarantees `avx2`; `avx2_pack_i64_pair_to_i32` operates purely on registers.
        let packed_32 = unsafe { avx2_pack_i64_pair_to_i32(sl, sh) };
        let p = _mm256_add_epi32(packed_32, c2048);
        *slot = _mm256_min_epi32(_mm256_max_epi32(p, zero), max4095);
    }
    // SAFETY: Caller guarantees `avx2`; `avx2_transpose_8x8_i32` operates purely on registers.
    unsafe { avx2_transpose_8x8_i32(&mut out_rows) };
    for (r, &row) in out_rows.iter().enumerate() {
        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(row, row));
        // SAFETY: `r < 8` and `check_8x8_stride(out.len(), out_stride)` ensures `r * out_stride + 8 <= out.len()` `u16`s (16 bytes); unaligned 16-byte store is in bounds.
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(r * out_stride).cast::<__m128i>(),
                _mm256_castsi256_si128(packed),
            );
        }
    }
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
    let toggled = _mm_xor_si128(v, sign);
    _mm_sub_epi64(_mm_srli_epi64::<SHIFT>(toggled), sign_shifted)
}

/// Perform 1-D 8-point 12-bit LLM IDCT across 2 `i64` lanes in SSE4.1/SSSE3 registers.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_idct_1d_i64(
    x: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::{
        _mm_add_epi64, _mm_mul_epi32, _mm_set1_epi64x, _mm_slli_epi64, _mm_sub_epi64,
    };
    let z1 = _mm_mul_epi32(
        _mm_add_epi64(x[2], x[6]),
        _mm_set1_epi64x(i64::from(FIX_0_541_196_100)),
    );
    let tmp2 = _mm_add_epi64(
        z1,
        _mm_mul_epi32(x[6], _mm_set1_epi64x(i64::from(-FIX_1_847_759_065))),
    );
    let tmp3 = _mm_add_epi64(
        z1,
        _mm_mul_epi32(x[2], _mm_set1_epi64x(i64::from(FIX_0_765_366_865))),
    );
    let tmp0 = _mm_slli_epi64::<13>(_mm_add_epi64(x[0], x[4]));
    let tmp1 = _mm_slli_epi64::<13>(_mm_sub_epi64(x[0], x[4]));
    let tmp10 = _mm_add_epi64(tmp0, tmp3);
    let tmp13 = _mm_sub_epi64(tmp0, tmp3);
    let tmp11 = _mm_add_epi64(tmp1, tmp2);
    let tmp12 = _mm_sub_epi64(tmp1, tmp2);

    let oz1 = _mm_add_epi64(x[7], x[1]);
    let oz2 = _mm_add_epi64(x[5], x[3]);
    let oz3 = _mm_add_epi64(x[7], x[3]);
    let oz4 = _mm_add_epi64(x[5], x[1]);
    let oz5 = _mm_mul_epi32(
        _mm_add_epi64(oz3, oz4),
        _mm_set1_epi64x(i64::from(FIX_1_175_875_602)),
    );

    let o0 = _mm_mul_epi32(x[7], _mm_set1_epi64x(i64::from(FIX_0_298_631_336)));
    let o1 = _mm_mul_epi32(x[5], _mm_set1_epi64x(i64::from(FIX_2_053_119_869)));
    let o2 = _mm_mul_epi32(x[3], _mm_set1_epi64x(i64::from(FIX_3_072_711_026)));
    let o3 = _mm_mul_epi32(x[1], _mm_set1_epi64x(i64::from(FIX_1_501_321_110)));

    let oz1 = _mm_mul_epi32(oz1, _mm_set1_epi64x(i64::from(-FIX_0_899_976_223)));
    let oz2 = _mm_mul_epi32(oz2, _mm_set1_epi64x(i64::from(-FIX_2_562_915_447)));
    let oz3 = _mm_add_epi64(
        _mm_mul_epi32(oz3, _mm_set1_epi64x(i64::from(-FIX_1_961_570_560))),
        oz5,
    );
    let oz4 = _mm_add_epi64(
        _mm_mul_epi32(oz4, _mm_set1_epi64x(i64::from(-FIX_0_390_180_644))),
        oz5,
    );

    let r0 = _mm_add_epi64(o0, _mm_add_epi64(oz1, oz3));
    let r1 = _mm_add_epi64(o1, _mm_add_epi64(oz2, oz4));
    let r2 = _mm_add_epi64(o2, _mm_add_epi64(oz2, oz3));
    let r3 = _mm_add_epi64(o3, _mm_add_epi64(oz1, oz4));

    [
        _mm_add_epi64(tmp10, r3),
        _mm_add_epi64(tmp11, r2),
        _mm_add_epi64(tmp12, r1),
        _mm_add_epi64(tmp13, r0),
        _mm_sub_epi64(tmp13, r0),
        _mm_sub_epi64(tmp12, r1),
        _mm_sub_epi64(tmp11, r2),
        _mm_sub_epi64(tmp10, r3),
    ]
}

/// Perform an 8x8 12-bit integer IDCT into `out` using SSE4.1/SSSE3.
///
/// # Safety
/// - The CPU must support `sse4.1` and `ssse3`.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_idct8x8_u12(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u16],
    out_stride: usize,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_add_epi64, _mm_cvtepi32_epi64, _mm_loadl_epi64,
        _mm_loadu_si128, _mm_max_epi32, _mm_min_epi32, _mm_packus_epi32, _mm_set1_epi32,
        _mm_set1_epi64x, _mm_shuffle_epi32, _mm_storeu_si128, _mm_unpacklo_epi64,
    };

    let nat = dequant_u12_clamped(coeffs, quant);
    let mut ws = [0i32; 64];
    let b1 = _mm_set1_epi64x(1i64 << 11);
    let lo_c = _mm_set1_epi32(-(U12_INTERMEDIATE_CLAMP as i32));
    let hi_c = _mm_set1_epi32(U12_INTERMEDIATE_CLAMP as i32);

    for q in 0..4 {
        let mut x = [_mm_set1_epi64x(0); 8];
        for (r, slot) in x.iter_mut().enumerate() {
            // SAFETY: `r < 8` and `q < 4` ensures `r * 8 + q * 2 + 2 <= 64 == nat.len()`; 8-byte load (`2 * i32`) is in bounds.
            let v64 = unsafe { _mm_loadl_epi64(nat.as_ptr().add(r * 8 + q * 2).cast::<__m128i>()) };
            *slot = _mm_cvtepi32_epi64(v64);
        }
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_i64` operates purely on registers.
        let res = unsafe { sse41_idct_1d_i64(x) };
        for r in 0..8 {
            // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_srai_epi64` operates purely on registers.
            let s = unsafe { sse41_srai_epi64::<12>(_mm_add_epi64(res[r], b1)) };
            let p32 = _mm_shuffle_epi32::<0x08>(s); // [s0_lo, s1_lo, _, _]
            let c32 = _mm_min_epi32(_mm_max_epi32(p32, lo_c), hi_c);
            let val0 = core::arch::x86_64::_mm_cvtsi128_si32(c32);
            let val1 = core::arch::x86_64::_mm_extract_epi32::<1>(c32);
            ws[r * 8 + q * 2] = val0;
            ws[r * 8 + q * 2 + 1] = val1;
        }
    }

    // Transpose `ws` into `ws_t` for row-wise Pass 2 in 2-column chunks.
    let mut ws_t = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            ws_t[c * 8 + r] = ws[r * 8 + c];
        }
    }

    let b2 = _mm_set1_epi64x(1i64 << 16);
    let c2048 = _mm_set1_epi32(2048);
    let zero = _mm_set1_epi32(0);
    let max4095 = _mm_set1_epi32(4095);
    let mut out_tmp = [0i32; 64];
    for q in 0..4 {
        let mut x = [_mm_set1_epi64x(0); 8];
        for (c, slot) in x.iter_mut().enumerate() {
            // SAFETY: `c < 8` and `q < 4` ensures `c * 8 + q * 2 + 2 <= 64 == ws_t.len()`; 8-byte load is in bounds.
            let v64 = unsafe {
                let ptr = ws_t.as_ptr().add(c * 8 + q * 2).cast::<__m128i>();
                _mm_loadl_epi64(ptr)
            };
            *slot = _mm_cvtepi32_epi64(v64);
        }
        // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_idct_1d_i64` operates purely on registers.
        let res = unsafe { sse41_idct_1d_i64(x) };
        for c in 0..8 {
            // SAFETY: Caller guarantees `sse4.1,ssse3`; `sse41_srai_epi64` operates purely on registers.
            let s = unsafe { sse41_srai_epi64::<17>(_mm_add_epi64(res[c], b2)) };
            let p32 = _mm_add_epi32(_mm_shuffle_epi32::<0x08>(s), c2048);
            let c32 = _mm_min_epi32(_mm_max_epi32(p32, zero), max4095);
            out_tmp[(q * 2) * 8 + c] = core::arch::x86_64::_mm_cvtsi128_si32(c32);
            out_tmp[(q * 2 + 1) * 8 + c] = core::arch::x86_64::_mm_extract_epi32::<1>(c32);
        }
    }

    for r in 0..8 {
        // SAFETY: `r < 8` ensures `r * 8 + 4 <= 64 == out_tmp.len()`; unaligned 16-byte load is in bounds.
        let lo = unsafe { _mm_loadu_si128(out_tmp.as_ptr().add(r * 8).cast::<__m128i>()) };
        // SAFETY: `r < 8` ensures `r * 8 + 8 <= 64 == out_tmp.len()`; unaligned 16-byte load is in bounds.
        let hi = unsafe { _mm_loadu_si128(out_tmp.as_ptr().add(r * 8 + 4).cast::<__m128i>()) };
        let p16 = _mm_packus_epi32(lo, hi);
        let _ = _mm_unpacklo_epi64(p16, p16);
        // SAFETY: `r < 8` and `check_8x8_stride(out.len(), out_stride)` ensures `r * out_stride + 8 <= out.len()` `u16`s (16 bytes); unaligned 16-byte store is in bounds.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().add(r * out_stride).cast::<__m128i>(), p16) };
    }
}

/// Perform an 8x8 12-bit integer IDCT into `out` using AArch64 NEON.
///
/// # Safety
/// - The CPU must support the `neon` target feature.
/// - `check_8x8_stride(out.len(), out_stride)` must hold.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_idct8x8_u12(
    coeffs: &[i32; 64],
    quant: &[u16; 64],
    out: &mut [u16],
    out_stride: usize,
) {
    use core::arch::aarch64::{
        int64x2_t, vaddq_s64, vcombine_u16, vdupq_n_s64, vget_low_s32, vld1_s32, vld1q_s32,
        vmaxq_s32, vminq_s32, vmlal_n_s32, vmovn_s64, vmull_n_s32, vqmovun_s32, vshlq_n_s64,
        vshrq_n_s64, vst1q_u16, vsubq_s64,
    };

    let nat = dequant_u12_clamped(coeffs, quant);
    let mut ws = [0i32; 64];
    let b1 = vdupq_n_s64(1i64 << 11);
    for q in 0..4 {
        let off = q * 2;
        let load = |r: usize| {
            // SAFETY: `r < 8` and `off in {0, 2, 4, 6}` guarantees `r * 8 + off + 2 <= 64 == nat.len()`; `vld1_s32` reads 2 `i32`s in bounds.
            unsafe { vld1_s32(nat.as_ptr().add(r * 8 + off)) }
        };
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (
            load(0),
            load(1),
            load(2),
            load(3),
            load(4),
            load(5),
            load(6),
            load(7),
        );
        let x2p6 = vmovn_s64(vaddq_s64(
            core::arch::aarch64::vmovl_s32(x2),
            core::arch::aarch64::vmovl_s32(x6),
        ));
        let z1 = vmull_n_s32(x2p6, FIX_0_541_196_100);
        let tmp2 = vmlal_n_s32(z1, x6, -FIX_1_847_759_065);
        let tmp3 = vmlal_n_s32(z1, x2, FIX_0_765_366_865);
        let x0l = core::arch::aarch64::vmovl_s32(x0);
        let x4l = core::arch::aarch64::vmovl_s32(x4);
        let tmp0 = vshlq_n_s64::<13>(vaddq_s64(x0l, x4l));
        let tmp1 = vshlq_n_s64::<13>(vsubq_s64(x0l, x4l));
        let (t10, t13, t11, t12) = (
            vaddq_s64(tmp0, tmp3),
            vsubq_s64(tmp0, tmp3),
            vaddq_s64(tmp1, tmp2),
            vsubq_s64(tmp1, tmp2),
        );
        let (x7l, x5l, x3l, x1l) = (
            core::arch::aarch64::vmovl_s32(x7),
            core::arch::aarch64::vmovl_s32(x5),
            core::arch::aarch64::vmovl_s32(x3),
            core::arch::aarch64::vmovl_s32(x1),
        );
        let oz1 = vmovn_s64(vaddq_s64(x7l, x1l));
        let oz2 = vmovn_s64(vaddq_s64(x5l, x3l));
        let oz3 = vmovn_s64(vaddq_s64(x7l, x3l));
        let oz4 = vmovn_s64(vaddq_s64(x5l, x1l));
        let oz3p4 = vmovn_s64(vaddq_s64(vaddq_s64(x7l, x3l), vaddq_s64(x5l, x1l)));
        let oz5 = vmull_n_s32(oz3p4, FIX_1_175_875_602);
        let o0 = vaddq_s64(
            vmull_n_s32(x7, FIX_0_298_631_336),
            vaddq_s64(
                vmull_n_s32(oz1, -FIX_0_899_976_223),
                vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o1 = vaddq_s64(
            vmull_n_s32(x5, FIX_2_053_119_869),
            vaddq_s64(
                vmull_n_s32(oz2, -FIX_2_562_915_447),
                vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let o2 = vaddq_s64(
            vmull_n_s32(x3, FIX_3_072_711_026),
            vaddq_s64(
                vmull_n_s32(oz2, -FIX_2_562_915_447),
                vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o3 = vaddq_s64(
            vmull_n_s32(x1, FIX_1_501_321_110),
            vaddq_s64(
                vmull_n_s32(oz1, -FIX_0_899_976_223),
                vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let res: [int64x2_t; 8] = [
            vaddq_s64(t10, o3),
            vaddq_s64(t11, o2),
            vaddq_s64(t12, o1),
            vaddq_s64(t13, o0),
            vsubq_s64(t13, o0),
            vsubq_s64(t12, o1),
            vsubq_s64(t11, o2),
            vsubq_s64(t10, o3),
        ];
        for (r, v) in res.iter().enumerate() {
            let s = vshrq_n_s64::<12>(vaddq_s64(*v, b1));
            let s32 = vmovn_s64(s);
            let v0 = core::arch::aarch64::vget_lane_s32::<0>(s32).clamp(
                -(U12_INTERMEDIATE_CLAMP as i32),
                U12_INTERMEDIATE_CLAMP as i32,
            );
            let v1 = core::arch::aarch64::vget_lane_s32::<1>(s32).clamp(
                -(U12_INTERMEDIATE_CLAMP as i32),
                U12_INTERMEDIATE_CLAMP as i32,
            );
            ws[r * 8 + off] = v0;
            ws[r * 8 + off + 1] = v1;
        }
    }

    let mut ws_t = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            ws_t[c * 8 + r] = ws[r * 8 + c];
        }
    }

    let b2 = vdupq_n_s64(1i64 << 16);
    let mut out_tmp = [0i32; 64];
    for q in 0..4 {
        let off = q * 2;
        let load = |c: usize| {
            // SAFETY: `c < 8` and `off in {0, 2, 4, 6}` guarantees `c * 8 + off + 2 <= 64 == ws_t.len()`; `vld1_s32` reads 2 `i32`s in bounds.
            unsafe { vld1_s32(ws_t.as_ptr().add(c * 8 + off)) }
        };
        let (x0, x1, x2, x3, x4, x5, x6, x7) = (
            load(0),
            load(1),
            load(2),
            load(3),
            load(4),
            load(5),
            load(6),
            load(7),
        );
        let x2p6 = vmovn_s64(vaddq_s64(
            core::arch::aarch64::vmovl_s32(x2),
            core::arch::aarch64::vmovl_s32(x6),
        ));
        let z1 = vmull_n_s32(x2p6, FIX_0_541_196_100);
        let tmp2 = vmlal_n_s32(z1, x6, -FIX_1_847_759_065);
        let tmp3 = vmlal_n_s32(z1, x2, FIX_0_765_366_865);
        let x0l = core::arch::aarch64::vmovl_s32(x0);
        let x4l = core::arch::aarch64::vmovl_s32(x4);
        let tmp0 = vshlq_n_s64::<13>(vaddq_s64(x0l, x4l));
        let tmp1 = vshlq_n_s64::<13>(vsubq_s64(x0l, x4l));
        let (t10, t13, t11, t12) = (
            vaddq_s64(tmp0, tmp3),
            vsubq_s64(tmp0, tmp3),
            vaddq_s64(tmp1, tmp2),
            vsubq_s64(tmp1, tmp2),
        );
        let (x7l, x5l, x3l, x1l) = (
            core::arch::aarch64::vmovl_s32(x7),
            core::arch::aarch64::vmovl_s32(x5),
            core::arch::aarch64::vmovl_s32(x3),
            core::arch::aarch64::vmovl_s32(x1),
        );
        let oz1 = vmovn_s64(vaddq_s64(x7l, x1l));
        let oz2 = vmovn_s64(vaddq_s64(x5l, x3l));
        let oz3 = vmovn_s64(vaddq_s64(x7l, x3l));
        let oz4 = vmovn_s64(vaddq_s64(x5l, x1l));
        let oz3p4 = vmovn_s64(vaddq_s64(vaddq_s64(x7l, x3l), vaddq_s64(x5l, x1l)));
        let oz5 = vmull_n_s32(oz3p4, FIX_1_175_875_602);
        let o0 = vaddq_s64(
            vmull_n_s32(x7, FIX_0_298_631_336),
            vaddq_s64(
                vmull_n_s32(oz1, -FIX_0_899_976_223),
                vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o1 = vaddq_s64(
            vmull_n_s32(x5, FIX_2_053_119_869),
            vaddq_s64(
                vmull_n_s32(oz2, -FIX_2_562_915_447),
                vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let o2 = vaddq_s64(
            vmull_n_s32(x3, FIX_3_072_711_026),
            vaddq_s64(
                vmull_n_s32(oz2, -FIX_2_562_915_447),
                vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
            ),
        );
        let o3 = vaddq_s64(
            vmull_n_s32(x1, FIX_1_501_321_110),
            vaddq_s64(
                vmull_n_s32(oz1, -FIX_0_899_976_223),
                vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
            ),
        );
        let res = [
            vaddq_s64(t10, o3),
            vaddq_s64(t11, o2),
            vaddq_s64(t12, o1),
            vaddq_s64(t13, o0),
            vsubq_s64(t13, o0),
            vsubq_s64(t12, o1),
            vsubq_s64(t11, o2),
            vsubq_s64(t10, o3),
        ];
        for (c, v) in res.iter().enumerate() {
            let s32 = vmovn_s64(vshrq_n_s64::<17>(vaddq_s64(*v, b2)));
            out_tmp[off * 8 + c] =
                (core::arch::aarch64::vget_lane_s32::<0>(s32) + 2048).clamp(0, 4095);
            out_tmp[(off + 1) * 8 + c] =
                (core::arch::aarch64::vget_lane_s32::<1>(s32) + 2048).clamp(0, 4095);
        }
    }
    let zero = core::arch::aarch64::vdupq_n_s32(0);
    let max4095 = core::arch::aarch64::vdupq_n_s32(4095);
    for r in 0..8 {
        // SAFETY: `r < 8` guarantees `r * 8 + 4 <= 64 == out_tmp.len()`; `vld1q_s32` reads 4 `i32`s in bounds.
        let v_lo = unsafe { vld1q_s32(out_tmp.as_ptr().add(r * 8)) };
        let lo = vminq_s32(vmaxq_s32(v_lo, zero), max4095);
        // SAFETY: `r < 8` guarantees `r * 8 + 8 <= 64 == out_tmp.len()`; `vld1q_s32` reads 4 `i32`s in bounds.
        let v_hi = unsafe { vld1q_s32(out_tmp.as_ptr().add(r * 8 + 4)) };
        let hi = vminq_s32(vmaxq_s32(v_hi, zero), max4095);
        let u16v = vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi));
        let _ = vget_low_s32(lo);
        // SAFETY: `r < 8` and `check_8x8_stride(out.len(), out_stride)` ensures `r * out_stride + 8 <= out.len()` `u16`s (16 bytes); `vst1q_u16` stores 8 `u16`s in bounds.
        unsafe { vst1q_u16(out.as_mut_ptr().add(r * out_stride), u16v) };
    }
}

// ============================================================================
// Reciprocal Quantization + Forward DCT (8-bit and 12-bit)
// ============================================================================

/// Precomputed division-free reciprocal quantization table matching symmetric integer rounding
/// `(coef + q/2) / q` (away from zero) bit-for-bit for all `coef in -32768..=32767` and `q in 1..=65535`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastQuantTable {
    reciprocals: [u32; 64],
    corrections: [u16; 64],
    shifts: [u8; 64],
    quant: [u16; 64],
}

impl FastQuantTable {
    /// Construct a [`FastQuantTable`] from natural-order quantization steps (clamping `0` to `1`).
    #[must_use]
    pub fn new(quant: &[u16; 64]) -> Self {
        let (reciprocals, corrections, shifts) = compute_quant_reciprocals(quant);
        let mut sanitized = [1u16; 64];
        for i in 0..64 {
            sanitized[i] = quant[i].max(1);
        }
        Self {
            reciprocals,
            corrections,
            shifts,
            quant: sanitized,
        }
    }

    /// Reciprocal multipliers `(ceil(2^shift / q))`.
    #[must_use]
    pub const fn reciprocals(&self) -> &[u32; 64] {
        &self.reciprocals
    }

    /// Rounding bias corrections (`q >> 1`).
    #[must_use]
    pub const fn corrections(&self) -> &[u16; 64] {
        &self.corrections
    }

    /// Right-shift counts (`16..=32`).
    #[must_use]
    pub const fn shifts(&self) -> &[u8; 64] {
        &self.shifts
    }

    /// Sanitized quantization denominators (`>= 1`).
    #[must_use]
    pub const fn quant_values(&self) -> &[u16; 64] {
        &self.quant
    }
}

/// Compute division-free reciprocal quantization parameters `(reciprocals, corrections, shifts)`
/// for a natural-order 64-entry quantization table (`0` entries are safely treated as `1`).
#[must_use]
pub fn compute_quant_reciprocals(quant: &[u16; 64]) -> ([u32; 64], [u16; 64], [u8; 64]) {
    let mut recips = [0u32; 64];
    let mut corrs = [0u16; 64];
    let mut shifts = [0u8; 64];
    for i in 0..64 {
        let q = quant[i].max(1);
        let k = if q <= 1 { 0 } else { (q - 1).ilog2() + 1 };
        let shift = 16 + k;
        let recip = (1u64 << shift).div_ceil(u64::from(q)) as u32;
        recips[i] = recip;
        corrs[i] = q >> 1;
        shifts[i] = shift as u8;
    }
    (recips, corrs, shifts)
}

/// Quantize a slice of `i16` DCT coefficients using precomputed `(recip, corr, shift)` arrays
/// with symmetric round-half-away-from-zero, using the highest detected [`SimdLevel`].
#[inline]
pub fn quantize_row(coeffs: &[i16], recip: &[u32], corr: &[u16], shift: &[u8], out: &mut [i16]) {
    quantize_row_with_level(coeffs, recip, corr, shift, out, SimdLevel::detect());
}

/// Quantize a slice of `i16` DCT coefficients using precomputed reciprocal parameters and an
/// explicit [`SimdLevel`].
pub fn quantize_row_with_level(
    coeffs: &[i16],
    recip: &[u32],
    corr: &[u16],
    shift: &[u8],
    out: &mut [i16],
    level: SimdLevel,
) {
    let n = coeffs
        .len()
        .min(recip.len())
        .min(corr.len())
        .min(shift.len())
        .min(out.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above and all slice arguments are truncated to exact length `n`.
            unsafe {
                avx2_quantize_row(
                    &coeffs[..n],
                    &recip[..n],
                    &corr[..n],
                    &shift[..n],
                    &mut out[..n],
                );
            }
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 4
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: CPU feature `sse4.1` is detected above and all slice arguments are truncated to exact length `n`.
            unsafe {
                sse41_quantize_row(
                    &coeffs[..n],
                    &recip[..n],
                    &corr[..n],
                    &shift[..n],
                    &mut out[..n],
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above and all slice arguments are truncated to exact length `n`.
        unsafe {
            neon_quantize_row(
                &coeffs[..n],
                &recip[..n],
                &corr[..n],
                &shift[..n],
                &mut out[..n],
            );
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_quantize_row(
        &coeffs[..n],
        &recip[..n],
        &corr[..n],
        &shift[..n],
        &mut out[..n],
    );
}

#[inline]
fn scalar_quantize_row(coeffs: &[i16], recip: &[u32], corr: &[u16], shift: &[u8], out: &mut [i16]) {
    for i in 0..coeffs.len() {
        let sh = u32::from(shift[i]);
        if sh >= 64 {
            out[i] = 0;
            continue;
        }
        let c = coeffs[i];
        let n = u64::from(c.unsigned_abs()) + u64::from(corr[i]);
        let q_abs = ((n * u64::from(recip[i])) >> sh).min(i32::MAX as u64) as i32;
        let signed = if c < 0 { -q_abs } else { q_abs };
        out[i] = signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
}

/// Quantize `coeffs` using AVX2 integer multiply-shift intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `recip`, `corr`, `shift`, and `out`
/// all have length at least `coeffs.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_quantize_row(
    coeffs: &[i16],
    recip: &[u32],
    corr: &[u16],
    shift: &[u8],
    out: &mut [i16],
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_loadl_epi64, _mm_loadu_si128, _mm_storeu_si128, _mm256_abs_epi32,
        _mm256_add_epi32, _mm256_and_si256, _mm256_cvtepi16_epi32, _mm256_cvtepu8_epi32,
        _mm256_cvtepu16_epi32, _mm256_loadu_si256, _mm256_mul_epu32, _mm256_or_si256,
        _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_sign_epi32,
        _mm256_slli_epi64, _mm256_srli_epi64, _mm256_srlv_epi64,
    };

    let lo32_mask = _mm256_set1_epi64x(0xFFFF_FFFF);
    let n = coeffs.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == coeffs.len()` guarantees 8 `i16` values (16 bytes) at `coeffs[i..]`.
        let c16 = unsafe { _mm_loadu_si128(coeffs.as_ptr().add(i).cast::<__m128i>()) };
        let c32 = _mm256_cvtepi16_epi32(c16);
        let abs_c = _mm256_abs_epi32(c32);
        // SAFETY: `corr.len() >= n >= i + 8` guarantees 8 `u16` values (16 bytes) at `corr[i..]`.
        let corr16 = unsafe { _mm_loadu_si128(corr.as_ptr().add(i).cast::<__m128i>()) };
        let corr32 = _mm256_cvtepu16_epi32(corr16);
        let num = _mm256_add_epi32(abs_c, corr32);
        // SAFETY: `recip.len() >= n >= i + 8` guarantees 8 `u32` values (32 bytes) at `recip[i..]`.
        let rec = unsafe { _mm256_loadu_si256(recip.as_ptr().add(i).cast::<__m256i>()) };
        // SAFETY: `shift.len() >= n >= i + 8` guarantees 8 `u8` values (8 bytes) at `shift[i..]`.
        let sh8 = unsafe { _mm_loadl_epi64(shift.as_ptr().add(i).cast::<__m128i>()) };
        let sh32 = _mm256_cvtepu8_epi32(sh8);

        // Even u32 lanes (0, 2, 4, 6): mask upper 32 bits so 64-bit shift uses only `shift[even]`.
        let sh_even = _mm256_and_si256(sh32, lo32_mask);
        let q_even = _mm256_srlv_epi64(_mm256_mul_epu32(num, rec), sh_even);
        // Odd u32 lanes (1, 3, 5, 7):
        let num_odd = _mm256_srli_epi64::<32>(num);
        let rec_odd = _mm256_srli_epi64::<32>(rec);
        let sh_odd = _mm256_srli_epi64::<32>(sh32);
        let q_odd = _mm256_slli_epi64::<32>(_mm256_srlv_epi64(
            _mm256_mul_epu32(num_odd, rec_odd),
            sh_odd,
        ));
        let q_abs = _mm256_or_si256(q_even, q_odd);
        let signed = _mm256_sign_epi32(q_abs, c32);
        // Note: `signed` fits in i16 except `-32768` at q=1, which `_mm256_packs_epi32` represents as `-32768`.
        let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(signed, signed));
        // SAFETY: `out.len() >= n >= i + 8` guarantees 8 `i16` values (16 bytes) at `out[i..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(i).cast::<__m128i>(),
                core::arch::x86_64::_mm256_castsi256_si128(p16),
            );
        }
        i += 8;
    }
    scalar_quantize_row(
        &coeffs[i..],
        &recip[i..],
        &corr[i..],
        &shift[i..],
        &mut out[i..],
    );
}

/// Quantize `coeffs` using SSE4.1 integer multiply-shift intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and that `recip`, `corr`, `shift`, and `out`
/// all have length at least `coeffs.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sse41_quantize_row(
    coeffs: &[i16],
    recip: &[u32],
    corr: &[u16],
    shift: &[u8],
    out: &mut [i16],
) {
    use core::arch::x86_64::{
        __m128i, _mm_abs_epi32, _mm_add_epi32, _mm_cvtepi16_epi32, _mm_cvtepu16_epi32,
        _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_loadl_epi64, _mm_loadu_si128, _mm_mul_epu32,
        _mm_packs_epi32, _mm_set_epi32, _mm_sign_epi32, _mm_srl_epi64, _mm_srli_epi64,
        _mm_srli_si128, _mm_storel_epi64,
    };

    let n = coeffs.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == coeffs.len()` guarantees 4 `i16` values (8 bytes) at `coeffs[i..]`.
        let c16 = unsafe { _mm_loadl_epi64(coeffs.as_ptr().add(i).cast::<__m128i>()) };
        let c32 = _mm_cvtepi16_epi32(c16);
        let abs_c = _mm_abs_epi32(c32);
        // SAFETY: `corr.len() >= n >= i + 4` guarantees 4 `u16` values (8 bytes) at `corr[i..]`.
        let corr16 = unsafe { _mm_loadl_epi64(corr.as_ptr().add(i).cast::<__m128i>()) };
        let corr32 = _mm_cvtepu16_epi32(corr16);
        let num = _mm_add_epi32(abs_c, corr32);
        // SAFETY: `recip.len() >= n >= i + 4` guarantees 4 `u32` values (16 bytes) at `recip[i..]`.
        let rec = unsafe { _mm_loadu_si128(recip.as_ptr().add(i).cast::<__m128i>()) };

        let p_even = _mm_mul_epu32(num, rec);
        let p_odd = _mm_mul_epu32(_mm_srli_epi64::<32>(num), _mm_srli_epi64::<32>(rec));
        // Shift each lane by its exact per-element shift (`shift[i..i+4]`):
        let q0 = _mm_srl_epi64(p_even, _mm_cvtsi64_si128(i64::from(shift[i])));
        let q1 = _mm_srl_epi64(p_odd, _mm_cvtsi64_si128(i64::from(shift[i + 1])));
        let q2 = _mm_srl_epi64(
            _mm_srli_si128::<8>(p_even),
            _mm_cvtsi64_si128(i64::from(shift[i + 2])),
        );
        let q3 = _mm_srl_epi64(
            _mm_srli_si128::<8>(p_odd),
            _mm_cvtsi64_si128(i64::from(shift[i + 3])),
        );
        let v0 = _mm_cvtsi128_si32(q0);
        let v1 = _mm_cvtsi128_si32(q1);
        let v2 = _mm_cvtsi128_si32(q2);
        let v3 = _mm_cvtsi128_si32(q3);
        let q_abs = _mm_set_epi32(v3, v2, v1, v0);
        let signed = _mm_sign_epi32(q_abs, c32);
        let p16 = _mm_packs_epi32(signed, signed);
        // SAFETY: `out.len() >= n >= i + 4` guarantees 4 `i16` values (8 bytes) at `out[i..]` and `out` is uniquely borrowed.
        unsafe { _mm_storel_epi64(out.as_mut_ptr().add(i).cast::<__m128i>(), p16) };
        i += 4;
    }
    scalar_quantize_row(
        &coeffs[i..],
        &recip[i..],
        &corr[i..],
        &shift[i..],
        &mut out[i..],
    );
}

/// Quantize `coeffs` using aarch64 NEON integer multiply-shift intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `recip`, `corr`, `shift`, and `out`
/// all have length at least `coeffs.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_quantize_row(
    coeffs: &[i16],
    recip: &[u32],
    corr: &[u16],
    shift: &[u8],
    out: &mut [i16],
) {
    use core::arch::aarch64::{
        vabsq_s32, vaddq_u32, vld1_s16, vld1_u16, vld1q_u32, vmovl_s16, vmovl_u16, vmovn_u64,
        vmull_u32, vnegq_s32, vqmovn_s32, vreinterpretq_u32_s32, vshlq_u64, vst1_s16,
    };
    let n = coeffs.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n == coeffs.len()` guarantees 4 `i16` values (8 bytes) at `coeffs[i..]`.
        let c16 = unsafe { vld1_s16(coeffs.as_ptr().add(i)) };
        let c32 = vmovl_s16(c16);
        let abs_c = vreinterpretq_u32_s32(vabsq_s32(c32));
        // SAFETY: `corr.len() >= n >= i + 4` guarantees 4 `u16` values (8 bytes) at `corr[i..]`.
        let corr16 = unsafe { vld1_u16(corr.as_ptr().add(i)) };
        let corr32 = vmovl_u16(corr16);
        let num = vaddq_u32(abs_c, corr32);
        // SAFETY: `recip.len() >= n >= i + 4` guarantees 4 `u32` values (16 bytes) at `recip[i..]`.
        let rec = unsafe { vld1q_u32(recip.as_ptr().add(i)) };

        let lo64 = vmull_u32(
            core::arch::aarch64::vget_low_u32(num),
            core::arch::aarch64::vget_low_u32(rec),
        );
        let hi64 = vmull_u32(
            core::arch::aarch64::vget_high_u32(num),
            core::arch::aarch64::vget_high_u32(rec),
        );
        // Clamp shifts to `64` before negating so the signed low 8-bit `USHL` shift count
        // stays in `-64..=0` (avoiding wrap for `shift >= 129`) and shifts `>= 64` yield `0`.
        let sh_lo = core::arch::aarch64::vcombine_s64(
            core::arch::aarch64::vcreate_s64((-i64::from(shift[i].min(64))) as u64),
            core::arch::aarch64::vcreate_s64((-i64::from(shift[i + 1].min(64))) as u64),
        );
        let sh_hi = core::arch::aarch64::vcombine_s64(
            core::arch::aarch64::vcreate_s64((-i64::from(shift[i + 2].min(64))) as u64),
            core::arch::aarch64::vcreate_s64((-i64::from(shift[i + 3].min(64))) as u64),
        );
        let q_lo = vmovn_u64(vshlq_u64(lo64, sh_lo));
        let q_hi = vmovn_u64(vshlq_u64(hi64, sh_hi));
        let q_abs = core::arch::aarch64::vreinterpretq_s32_u32(core::arch::aarch64::vcombine_u32(
            q_lo, q_hi,
        ));
        let neg = vnegq_s32(q_abs);
        let mask = core::arch::aarch64::vcltzq_s32(c32);
        let signed = core::arch::aarch64::vbslq_s32(mask, neg, q_abs);
        let p16 = vqmovn_s32(signed);
        // SAFETY: `out.len() >= n >= i + 4` guarantees 4 `i16` values (8 bytes) at `out[i..]` and `out` is uniquely borrowed.
        unsafe { vst1_s16(out.as_mut_ptr().add(i), p16) };
        i += 4;
    }
    scalar_quantize_row(
        &coeffs[i..],
        &recip[i..],
        &corr[i..],
        &shift[i..],
        &mut out[i..],
    );
}

/// Forward 8x8 8-bit integer LLM DCT (`PASS1_BITS = 2`, `-128` level shift) + division-free
/// reciprocal quantization into zigzag order using the highest detected [`SimdLevel`].
#[inline]
pub fn fdct8x8_quant_u8(
    samples: &[u8; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
) {
    fdct8x8_quant_u8_with_level(samples, quant, out_zz, zigzag_to_nat, SimdLevel::detect());
}

/// Forward 8x8 8-bit integer LLM DCT + reciprocal quantization using an explicit [`SimdLevel`].
pub fn fdct8x8_quant_u8_with_level(
    samples: &[u8; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
    level: SimdLevel,
) {
    let mut work = [0i32; 64];
    for i in 0..64 {
        work[i] = i32::from(samples[i]) - 128;
    }
    fdct8x8_u8_work_and_quant(&mut work, quant, out_zz, zigzag_to_nat, level);
}

/// Forward 8x8 8-bit integer LLM DCT + reciprocal quantization directly from a strided 8-bit plane.
#[inline]
pub fn fdct8x8_quant_u8_strided(
    samples: &[u8],
    stride: usize,
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
) {
    fdct8x8_quant_u8_strided_with_level(
        samples,
        stride,
        quant,
        out_zz,
        zigzag_to_nat,
        SimdLevel::detect(),
    );
}

/// Forward 8x8 8-bit integer LLM DCT + reciprocal quantization from a strided 8-bit plane
/// using an explicit [`SimdLevel`].
pub fn fdct8x8_quant_u8_strided_with_level(
    samples: &[u8],
    stride: usize,
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
    level: SimdLevel,
) {
    if !check_8x8_stride(samples.len(), stride) {
        return;
    }
    let mut work = [0i32; 64];
    for r in 0..8 {
        let row = &samples[r * stride..r * stride + 8];
        for c in 0..8 {
            work[r * 8 + c] = i32::from(row[c]) - 128;
        }
    }
    fdct8x8_u8_work_and_quant(&mut work, quant, out_zz, zigzag_to_nat, level);
}

fn fdct8x8_u8_work_and_quant(
    work: &mut [i32; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
    level: SimdLevel,
) {
    let mut nat_q = [0i16; 64];
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above and fixed-size arrays satisfy buffer invariants.
            unsafe { avx2_fdct8x8_u8_and_quant(work, quant, &mut nat_q) };
            for (zz_idx, &nat_idx) in zigzag_to_nat.iter().enumerate() {
                out_zz[zz_idx] = nat_q[nat_idx & 63].clamp(-32767, 32767);
            }
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above and fixed-size arrays satisfy buffer invariants.
            unsafe { sse41_fdct8x8_u8_and_quant(work, quant, &mut nat_q) };
            for (zz_idx, &nat_idx) in zigzag_to_nat.iter().enumerate() {
                out_zz[zz_idx] = nat_q[nat_idx & 63].clamp(-32767, 32767);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above and fixed-size arrays satisfy buffer invariants.
        unsafe { neon_fdct8x8_u8_and_quant(work, quant, &mut nat_q) };
        for (zz_idx, &nat_idx) in zigzag_to_nat.iter().enumerate() {
            out_zz[zz_idx] = nat_q[nat_idx & 63].clamp(-32767, 32767);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_fdct8x8_u8(work);
    let mut coeffs16 = [0i16; 64];
    for i in 0..64 {
        coeffs16[i] = work[i].clamp(-32767, 32767) as i16;
    }
    scalar_quantize_row(
        &coeffs16,
        quant.reciprocals(),
        quant.corrections(),
        quant.shifts(),
        &mut nat_q,
    );
    for (zz_idx, &nat_idx) in zigzag_to_nat.iter().enumerate() {
        out_zz[zz_idx] = nat_q[nat_idx & 63].clamp(-32767, 32767);
    }
}

#[inline]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn fdct_1d_i32_step(
    x0: i32,
    x1: i32,
    x2: i32,
    x3: i32,
    x4: i32,
    x5: i32,
    x6: i32,
    x7: i32,
    dc_shift: u32,
    ac_shift: u32,
    shift_dc_left: bool,
) -> [i32; 8] {
    let tmp0 = x0 + x7;
    let tmp7 = x0 - x7;
    let tmp1 = x1 + x6;
    let tmp6 = x1 - x6;
    let tmp2 = x2 + x5;
    let tmp5 = x2 - x5;
    let tmp3 = x3 + x4;
    let tmp4 = x3 - x4;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let (w0, w4) = if shift_dc_left {
        ((tmp10 + tmp11) << dc_shift, (tmp10 - tmp11) << dc_shift)
    } else {
        (
            descale_i32(tmp10 + tmp11, dc_shift),
            descale_i32(tmp10 - tmp11, dc_shift),
        )
    };

    let z1 = (tmp12 + tmp13) * FIX_0_541_196_100;
    let w2 = descale_i32(z1 + tmp13 * FIX_0_765_366_865, ac_shift);
    let w6 = descale_i32(z1 - tmp12 * FIX_1_847_759_065, ac_shift);

    let oz1 = tmp4 + tmp7;
    let oz2 = tmp5 + tmp6;
    let oz3 = tmp4 + tmp6;
    let oz4 = tmp5 + tmp7;
    let oz5 = (oz3 + oz4) * FIX_1_175_875_602;

    let t4 = tmp4 * FIX_0_298_631_336;
    let t5 = tmp5 * FIX_2_053_119_869;
    let t6 = tmp6 * FIX_3_072_711_026;
    let t7 = tmp7 * FIX_1_501_321_110;
    let oz1 = oz1 * (-FIX_0_899_976_223);
    let oz2 = oz2 * (-FIX_2_562_915_447);
    let oz3 = oz3 * (-FIX_1_961_570_560) + oz5;
    let oz4 = oz4 * (-FIX_0_390_180_644) + oz5;

    let w7 = descale_i32(t4 + oz1 + oz3, ac_shift);
    let w5 = descale_i32(t5 + oz2 + oz4, ac_shift);
    let w3 = descale_i32(t6 + oz2 + oz3, ac_shift);
    let w1 = descale_i32(t7 + oz1 + oz4, ac_shift);
    [w0, w1, w2, w3, w4, w5, w6, w7]
}

fn scalar_fdct8x8_u8(work: &mut [i32; 64]) {
    for row in 0..8 {
        let b = row * 8;
        let out = fdct_1d_i32_step(
            work[b],
            work[b + 1],
            work[b + 2],
            work[b + 3],
            work[b + 4],
            work[b + 5],
            work[b + 6],
            work[b + 7],
            PASS1_BITS_8,
            CONST_BITS - PASS1_BITS_8,
            true,
        );
        work[b..b + 8].copy_from_slice(&out);
    }
    for col in 0..8 {
        let out = fdct_1d_i32_step(
            work[col],
            work[col + 8],
            work[col + 16],
            work[col + 24],
            work[col + 32],
            work[col + 40],
            work[col + 48],
            work[col + 56],
            PASS1_BITS_8 + 3,
            CONST_BITS + PASS1_BITS_8 + 3,
            false,
        );
        for (r, &v) in out.iter().enumerate() {
            work[col + r * 8] = v;
        }
    }
}

/// Run pass 1 of the AVX2 8-bit 1D forward LLM DCT on 8 columns.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_fdct_1d_pass1(
    x: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_slli_epi32,
        _mm256_srai_epi32, _mm256_sub_epi32,
    };
    let tmp0 = _mm256_add_epi32(x[0], x[7]);
    let tmp7 = _mm256_sub_epi32(x[0], x[7]);
    let tmp1 = _mm256_add_epi32(x[1], x[6]);
    let tmp6 = _mm256_sub_epi32(x[1], x[6]);
    let tmp2 = _mm256_add_epi32(x[2], x[5]);
    let tmp5 = _mm256_sub_epi32(x[2], x[5]);
    let tmp3 = _mm256_add_epi32(x[3], x[4]);
    let tmp4 = _mm256_sub_epi32(x[3], x[4]);

    let tmp10 = _mm256_add_epi32(tmp0, tmp3);
    let tmp13 = _mm256_sub_epi32(tmp0, tmp3);
    let tmp11 = _mm256_add_epi32(tmp1, tmp2);
    let tmp12 = _mm256_sub_epi32(tmp1, tmp2);

    let b1 = _mm256_set1_epi32(1 << 10);
    let w0 = _mm256_slli_epi32::<2>(_mm256_add_epi32(tmp10, tmp11));
    let w4 = _mm256_slli_epi32::<2>(_mm256_sub_epi32(tmp10, tmp11));

    let z1 = _mm256_mullo_epi32(
        _mm256_add_epi32(tmp12, tmp13),
        _mm256_set1_epi32(FIX_0_541_196_100),
    );
    let w2 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_add_epi32(
            z1,
            _mm256_mullo_epi32(tmp13, _mm256_set1_epi32(FIX_0_765_366_865)),
        ),
        b1,
    ));
    let w6 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_sub_epi32(
            z1,
            _mm256_mullo_epi32(tmp12, _mm256_set1_epi32(FIX_1_847_759_065)),
        ),
        b1,
    ));

    let oz1 = _mm256_add_epi32(tmp4, tmp7);
    let oz2 = _mm256_add_epi32(tmp5, tmp6);
    let oz3 = _mm256_add_epi32(tmp4, tmp6);
    let oz4 = _mm256_add_epi32(tmp5, tmp7);
    let oz5 = _mm256_mullo_epi32(
        _mm256_add_epi32(oz3, oz4),
        _mm256_set1_epi32(FIX_1_175_875_602),
    );

    let t4 = _mm256_mullo_epi32(tmp4, _mm256_set1_epi32(FIX_0_298_631_336));
    let t5 = _mm256_mullo_epi32(tmp5, _mm256_set1_epi32(FIX_2_053_119_869));
    let t6 = _mm256_mullo_epi32(tmp6, _mm256_set1_epi32(FIX_3_072_711_026));
    let t7 = _mm256_mullo_epi32(tmp7, _mm256_set1_epi32(FIX_1_501_321_110));
    let oz1 = _mm256_mullo_epi32(oz1, _mm256_set1_epi32(-FIX_0_899_976_223));
    let oz2 = _mm256_mullo_epi32(oz2, _mm256_set1_epi32(-FIX_2_562_915_447));
    let oz3 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz3, _mm256_set1_epi32(-FIX_1_961_570_560)),
        oz5,
    );
    let oz4 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz4, _mm256_set1_epi32(-FIX_0_390_180_644)),
        oz5,
    );

    let w7 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_add_epi32(t4, _mm256_add_epi32(oz1, oz3)),
        b1,
    ));
    let w5 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_add_epi32(t5, _mm256_add_epi32(oz2, oz4)),
        b1,
    ));
    let w3 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_add_epi32(t6, _mm256_add_epi32(oz2, oz3)),
        b1,
    ));
    let w1 = _mm256_srai_epi32::<11>(_mm256_add_epi32(
        _mm256_add_epi32(t7, _mm256_add_epi32(oz1, oz4)),
        b1,
    ));
    [w0, w1, w2, w3, w4, w5, w6, w7]
}

/// Run pass 2 of the AVX2 8-bit 1D forward LLM DCT on 8 columns.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_fdct_1d_pass2(
    x: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_srai_epi32,
        _mm256_sub_epi32,
    };
    let tmp0 = _mm256_add_epi32(x[0], x[7]);
    let tmp7 = _mm256_sub_epi32(x[0], x[7]);
    let tmp1 = _mm256_add_epi32(x[1], x[6]);
    let tmp6 = _mm256_sub_epi32(x[1], x[6]);
    let tmp2 = _mm256_add_epi32(x[2], x[5]);
    let tmp5 = _mm256_sub_epi32(x[2], x[5]);
    let tmp3 = _mm256_add_epi32(x[3], x[4]);
    let tmp4 = _mm256_sub_epi32(x[3], x[4]);

    let tmp10 = _mm256_add_epi32(tmp0, tmp3);
    let tmp13 = _mm256_sub_epi32(tmp0, tmp3);
    let tmp11 = _mm256_add_epi32(tmp1, tmp2);
    let tmp12 = _mm256_sub_epi32(tmp1, tmp2);

    let b_dc = _mm256_set1_epi32(1 << 4);
    let b_ac = _mm256_set1_epi32(1 << 17);
    let w0 = _mm256_srai_epi32::<5>(_mm256_add_epi32(_mm256_add_epi32(tmp10, tmp11), b_dc));
    let w4 = _mm256_srai_epi32::<5>(_mm256_add_epi32(_mm256_sub_epi32(tmp10, tmp11), b_dc));

    let z1 = _mm256_mullo_epi32(
        _mm256_add_epi32(tmp12, tmp13),
        _mm256_set1_epi32(FIX_0_541_196_100),
    );
    let w2 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_add_epi32(
            z1,
            _mm256_mullo_epi32(tmp13, _mm256_set1_epi32(FIX_0_765_366_865)),
        ),
        b_ac,
    ));
    let w6 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_sub_epi32(
            z1,
            _mm256_mullo_epi32(tmp12, _mm256_set1_epi32(FIX_1_847_759_065)),
        ),
        b_ac,
    ));

    let oz1 = _mm256_add_epi32(tmp4, tmp7);
    let oz2 = _mm256_add_epi32(tmp5, tmp6);
    let oz3 = _mm256_add_epi32(tmp4, tmp6);
    let oz4 = _mm256_add_epi32(tmp5, tmp7);
    let oz5 = _mm256_mullo_epi32(
        _mm256_add_epi32(oz3, oz4),
        _mm256_set1_epi32(FIX_1_175_875_602),
    );

    let t4 = _mm256_mullo_epi32(tmp4, _mm256_set1_epi32(FIX_0_298_631_336));
    let t5 = _mm256_mullo_epi32(tmp5, _mm256_set1_epi32(FIX_2_053_119_869));
    let t6 = _mm256_mullo_epi32(tmp6, _mm256_set1_epi32(FIX_3_072_711_026));
    let t7 = _mm256_mullo_epi32(tmp7, _mm256_set1_epi32(FIX_1_501_321_110));
    let oz1 = _mm256_mullo_epi32(oz1, _mm256_set1_epi32(-FIX_0_899_976_223));
    let oz2 = _mm256_mullo_epi32(oz2, _mm256_set1_epi32(-FIX_2_562_915_447));
    let oz3 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz3, _mm256_set1_epi32(-FIX_1_961_570_560)),
        oz5,
    );
    let oz4 = _mm256_add_epi32(
        _mm256_mullo_epi32(oz4, _mm256_set1_epi32(-FIX_0_390_180_644)),
        oz5,
    );

    let w7 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_add_epi32(t4, _mm256_add_epi32(oz1, oz3)),
        b_ac,
    ));
    let w5 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_add_epi32(t5, _mm256_add_epi32(oz2, oz4)),
        b_ac,
    ));
    let w3 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_add_epi32(t6, _mm256_add_epi32(oz2, oz3)),
        b_ac,
    ));
    let w1 = _mm256_srai_epi32::<18>(_mm256_add_epi32(
        _mm256_add_epi32(t7, _mm256_add_epi32(oz1, oz4)),
        b_ac,
    ));
    [w0, w1, w2, w3, w4, w5, w6, w7]
}

/// Run the 8-bit AVX2 2D forward DCT and quantize into natural order.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fdct8x8_u8_and_quant(
    work: &[i32; 64],
    quant: &FastQuantTable,
    out_nat_q: &mut [i16; 64],
) {
    use core::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_packs_epi32, _mm256_permute4x64_epi64,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let mut rows = [_mm256_setzero_si256(); 8];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `r < 8` and `work` is `[i32; 64]`, so `r * 8 + 8 <= 64` (32-byte load in bounds).
        *slot = unsafe { _mm256_loadu_si256(work.as_ptr().add(r * 8).cast::<__m256i>()) };
    }
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { avx2_transpose_8x8_i32(&mut rows) };
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let mut pass1 = unsafe { avx2_fdct_1d_pass1(rows) };
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { avx2_transpose_8x8_i32(&mut pass1) };
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let pass2 = unsafe { avx2_fdct_1d_pass2(pass1) };

    let mut nat_coeffs = [0i16; 64];
    for r in 0..4 {
        let p =
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(pass2[r * 2], pass2[r * 2 + 1]));
        // SAFETY: `r < 4` and `nat_coeffs` is `[i16; 64]`, so `r * 16 + 16 <= 64` (32-byte store in bounds).
        unsafe { _mm256_storeu_si256(nat_coeffs.as_mut_ptr().add(r * 16).cast::<__m256i>(), p) };
    }
    // SAFETY: `avx2` is enabled and all `nat_coeffs`, `quant` slices, and `out_nat_q` have length 64.
    unsafe {
        avx2_quantize_row(
            &nat_coeffs,
            quant.reciprocals(),
            quant.corrections(),
            quant.shifts(),
            out_nat_q,
        );
    }
}

/// Run one 4-column half of the SSE4.1 8-bit 1D forward LLM DCT.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_fdct_1d_half(
    rows: &[core::arch::x86_64::__m128i; 8],
    is_pass1: bool,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::{
        _mm_add_epi16, _mm_add_epi32, _mm_madd_epi16, _mm_set_epi16, _mm_set1_epi32,
        _mm_slli_epi32, _mm_srai_epi32, _mm_sub_epi16, _mm_unpacklo_epi16,
    };

    let [r0, r1, r2, r3, r4, r5, r6, r7] = *rows;
    let t0 = _mm_add_epi16(r0, r7);
    let t7 = _mm_sub_epi16(r0, r7);
    let t1 = _mm_add_epi16(r1, r6);
    let t6 = _mm_sub_epi16(r1, r6);
    let t2 = _mm_add_epi16(r2, r5);
    let t5 = _mm_sub_epi16(r2, r5);
    let t3 = _mm_add_epi16(r3, r4);
    let t4 = _mm_sub_epi16(r3, r4);

    let t10 = _mm_add_epi16(t0, t3);
    let t13 = _mm_sub_epi16(t0, t3);
    let t11 = _mm_add_epi16(t1, t2);
    let t12 = _mm_sub_epi16(t1, t2);

    let dc_pair = _mm_unpacklo_epi16(t10, t11);
    let sum_dc = _mm_madd_epi16(dc_pair, _mm_set_epi16(1, 1, 1, 1, 1, 1, 1, 1));
    let diff_dc = _mm_madd_epi16(dc_pair, _mm_set_epi16(-1, 1, -1, 1, -1, 1, -1, 1));

    let e_pair = _mm_unpacklo_epi16(t12, t13);
    let w2_raw = _mm_madd_epi16(
        e_pair,
        _mm_set_epi16(10703, 4433, 10703, 4433, 10703, 4433, 10703, 4433),
    );
    let w6_raw = _mm_madd_epi16(
        e_pair,
        _mm_set_epi16(4433, -10704, 4433, -10704, 4433, -10704, 4433, -10704),
    );

    let p45 = _mm_unpacklo_epi16(t4, t5);
    let p67 = _mm_unpacklo_epi16(t6, t7);
    let w7_raw = _mm_add_epi32(
        _mm_madd_epi16(
            p45,
            _mm_set_epi16(9633, -11363, 9633, -11363, 9633, -11363, 9633, -11363),
        ),
        _mm_madd_epi16(
            p67,
            _mm_set_epi16(2260, -6436, 2260, -6436, 2260, -6436, 2260, -6436),
        ),
    );
    let w5_raw = _mm_add_epi32(
        _mm_madd_epi16(
            p45,
            _mm_set_epi16(2261, 9633, 2261, 9633, 2261, 9633, 2261, 9633),
        ),
        _mm_madd_epi16(
            p67,
            _mm_set_epi16(6437, -11362, 6437, -11362, 6437, -11362, 6437, -11362),
        ),
    );
    let w3_raw = _mm_add_epi32(
        _mm_madd_epi16(
            p45,
            _mm_set_epi16(-11362, -6436, -11362, -6436, -11362, -6436, -11362, -6436),
        ),
        _mm_madd_epi16(
            p67,
            _mm_set_epi16(9633, -2259, 9633, -2259, 9633, -2259, 9633, -2259),
        ),
    );
    let w1_raw = _mm_add_epi32(
        _mm_madd_epi16(
            p45,
            _mm_set_epi16(6437, 2260, 6437, 2260, 6437, 2260, 6437, 2260),
        ),
        _mm_madd_epi16(
            p67,
            _mm_set_epi16(11363, 9633, 11363, 9633, 11363, 9633, 11363, 9633),
        ),
    );

    if is_pass1 {
        let b = _mm_set1_epi32(1 << 10);
        [
            _mm_slli_epi32::<2>(sum_dc),
            _mm_srai_epi32::<11>(_mm_add_epi32(w1_raw, b)),
            _mm_srai_epi32::<11>(_mm_add_epi32(w2_raw, b)),
            _mm_srai_epi32::<11>(_mm_add_epi32(w3_raw, b)),
            _mm_slli_epi32::<2>(diff_dc),
            _mm_srai_epi32::<11>(_mm_add_epi32(w5_raw, b)),
            _mm_srai_epi32::<11>(_mm_add_epi32(w6_raw, b)),
            _mm_srai_epi32::<11>(_mm_add_epi32(w7_raw, b)),
        ]
    } else {
        let b_dc = _mm_set1_epi32(1 << 4);
        let b_ac = _mm_set1_epi32(1 << 17);
        [
            _mm_srai_epi32::<5>(_mm_add_epi32(sum_dc, b_dc)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w1_raw, b_ac)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w2_raw, b_ac)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w3_raw, b_ac)),
            _mm_srai_epi32::<5>(_mm_add_epi32(diff_dc, b_dc)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w5_raw, b_ac)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w6_raw, b_ac)),
            _mm_srai_epi32::<18>(_mm_add_epi32(w7_raw, b_ac)),
        ]
    }
}

/// Run the 8-bit SSE4.1 2D forward DCT and quantize into natural order.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_fdct8x8_u8_and_quant(
    work: &[i32; 64],
    quant: &FastQuantTable,
    out_nat_q: &mut [i16; 64],
) {
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_packs_epi32, _mm_setzero_si128, _mm_storeu_si128,
        _mm_unpackhi_epi64,
    };

    let mut rows = [_mm_setzero_si128(); 8];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `r < 8` and `work` is `[i32; 64]`, so `r * 8 + 4 <= 64` (16-byte load in bounds).
        let lo = unsafe { _mm_loadu_si128(work.as_ptr().add(r * 8).cast::<__m128i>()) };
        // SAFETY: `r < 8` and `work` is `[i32; 64]`, so `r * 8 + 8 <= 64` (16-byte load in bounds).
        let hi = unsafe { _mm_loadu_si128(work.as_ptr().add(r * 8 + 4).cast::<__m128i>()) };
        *slot = _mm_packs_epi32(lo, hi);
    }
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    unsafe { sse41_transpose_8x8_i16(&mut rows) };

    let hi_rows = rows.map(|v| _mm_unpackhi_epi64(v, v));
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    let p1_lo = unsafe { sse41_fdct_1d_half(&rows, true) };
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    let p1_hi = unsafe { sse41_fdct_1d_half(&hi_rows, true) };
    for r in 0..8 {
        rows[r] = _mm_packs_epi32(p1_lo[r], p1_hi[r]);
    }
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    unsafe { sse41_transpose_8x8_i16(&mut rows) };

    let hi_rows2 = rows.map(|v| _mm_unpackhi_epi64(v, v));
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    let p2_lo = unsafe { sse41_fdct_1d_half(&rows, false) };
    // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
    let p2_hi = unsafe { sse41_fdct_1d_half(&hi_rows2, false) };
    let mut nat_coeffs = [0i16; 64];
    for r in 0..8 {
        let p = _mm_packs_epi32(p2_lo[r], p2_hi[r]);
        // SAFETY: `r < 8` and `nat_coeffs` is `[i16; 64]`, so `r * 8 + 8 <= 64` (16-byte store in bounds).
        unsafe { _mm_storeu_si128(nat_coeffs.as_mut_ptr().add(r * 8).cast::<__m128i>(), p) };
    }
    // SAFETY: `sse4.1` is enabled and all `nat_coeffs`, `quant` slices, and `out_nat_q` have length 64.
    unsafe {
        sse41_quantize_row(
            &nat_coeffs,
            quant.reciprocals(),
            quant.corrections(),
            quant.shifts(),
            out_nat_q,
        );
    }
}

/// Run the 8-bit NEON 2D forward DCT and quantize into natural order.
///
/// # Safety
/// The caller must ensure the CPU supports `neon`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_fdct8x8_u8_and_quant(
    work: &mut [i32; 64],
    quant: &FastQuantTable,
    out_nat_q: &mut [i16; 64],
) {
    use core::arch::aarch64::{
        int32x4_t, vaddq_s32, vdupq_n_s32, vld1q_s32, vmlaq_n_s32, vmulq_n_s32, vshlq_n_s32,
        vshrq_n_s32, vst1q_s32, vsubq_s32,
    };
    let mut tmp = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            tmp[c * 8 + r] = work[r * 8 + c];
        }
    }
    for pass in 0..2 {
        let src = if pass == 0 { &tmp } else { work as &[i32; 64] };
        let mut res_t = [0i32; 64];
        for half in 0..2 {
            let off = half * 4;
            let load = |i: usize| -> int32x4_t {
                // SAFETY: `i < 8`, `off in {0, 4}`, and `src` is `[i32; 64]`, so `i * 8 + off + 4 <= 64`.
                unsafe { vld1q_s32(src.as_ptr().add(i * 8 + off)) }
            };
            let (x0, x1, x2, x3, x4, x5, x6, x7) = (
                load(0),
                load(1),
                load(2),
                load(3),
                load(4),
                load(5),
                load(6),
                load(7),
            );
            let (t0, t7, t1, t6, t2, t5, t3, t4) = (
                vaddq_s32(x0, x7),
                vsubq_s32(x0, x7),
                vaddq_s32(x1, x6),
                vsubq_s32(x1, x6),
                vaddq_s32(x2, x5),
                vsubq_s32(x2, x5),
                vaddq_s32(x3, x4),
                vsubq_s32(x3, x4),
            );
            let (t10, t13, t11, t12) = (
                vaddq_s32(t0, t3),
                vsubq_s32(t0, t3),
                vaddq_s32(t1, t2),
                vsubq_s32(t1, t2),
            );
            let z1 = vmulq_n_s32(vaddq_s32(t12, t13), FIX_0_541_196_100);
            let w2_r = vmlaq_n_s32(z1, t13, FIX_0_765_366_865);
            let w6_r = vmlaq_n_s32(z1, t12, -FIX_1_847_759_065);
            let (oz1, oz2, oz3, oz4) = (
                vaddq_s32(t4, t7),
                vaddq_s32(t5, t6),
                vaddq_s32(t4, t6),
                vaddq_s32(t5, t7),
            );
            let oz5 = vmulq_n_s32(vaddq_s32(oz3, oz4), FIX_1_175_875_602);
            let w7_r = vaddq_s32(
                vmulq_n_s32(t4, FIX_0_298_631_336),
                vaddq_s32(
                    vmulq_n_s32(oz1, -FIX_0_899_976_223),
                    vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
                ),
            );
            let w5_r = vaddq_s32(
                vmulq_n_s32(t5, FIX_2_053_119_869),
                vaddq_s32(
                    vmulq_n_s32(oz2, -FIX_2_562_915_447),
                    vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
                ),
            );
            let w3_r = vaddq_s32(
                vmulq_n_s32(t6, FIX_3_072_711_026),
                vaddq_s32(
                    vmulq_n_s32(oz2, -FIX_2_562_915_447),
                    vmlaq_n_s32(oz5, oz3, -FIX_1_961_570_560),
                ),
            );
            let w1_r = vaddq_s32(
                vmulq_n_s32(t7, FIX_1_501_321_110),
                vaddq_s32(
                    vmulq_n_s32(oz1, -FIX_0_899_976_223),
                    vmlaq_n_s32(oz5, oz4, -FIX_0_390_180_644),
                ),
            );
            let outs = if pass == 0 {
                let b1 = vdupq_n_s32(1 << 10);
                [
                    vshlq_n_s32::<2>(vaddq_s32(t10, t11)),
                    vshrq_n_s32::<11>(vaddq_s32(w1_r, b1)),
                    vshrq_n_s32::<11>(vaddq_s32(w2_r, b1)),
                    vshrq_n_s32::<11>(vaddq_s32(w3_r, b1)),
                    vshlq_n_s32::<2>(vsubq_s32(t10, t11)),
                    vshrq_n_s32::<11>(vaddq_s32(w5_r, b1)),
                    vshrq_n_s32::<11>(vaddq_s32(w6_r, b1)),
                    vshrq_n_s32::<11>(vaddq_s32(w7_r, b1)),
                ]
            } else {
                let b_dc = vdupq_n_s32(1 << 4);
                let b_ac = vdupq_n_s32(1 << 17);
                [
                    vshrq_n_s32::<5>(vaddq_s32(vaddq_s32(t10, t11), b_dc)),
                    vshrq_n_s32::<18>(vaddq_s32(w1_r, b_ac)),
                    vshrq_n_s32::<18>(vaddq_s32(w2_r, b_ac)),
                    vshrq_n_s32::<18>(vaddq_s32(w3_r, b_ac)),
                    vshrq_n_s32::<5>(vaddq_s32(vsubq_s32(t10, t11), b_dc)),
                    vshrq_n_s32::<18>(vaddq_s32(w5_r, b_ac)),
                    vshrq_n_s32::<18>(vaddq_s32(w6_r, b_ac)),
                    vshrq_n_s32::<18>(vaddq_s32(w7_r, b_ac)),
                ]
            };
            for (r, v) in outs.iter().enumerate() {
                // SAFETY: `r < 8`, `off in {0, 4}`, and `res_t` is `[i32; 64]`, so `r * 8 + off + 4 <= 64`.
                unsafe { vst1q_s32(res_t.as_mut_ptr().add(r * 8 + off), *v) };
            }
        }
        if pass == 0 {
            for r in 0..8 {
                for c in 0..8 {
                    work[c * 8 + r] = res_t[r * 8 + c];
                }
            }
        } else {
            *work = res_t;
        }
    }
    let mut nat_c = [0i16; 64];
    for i in 0..64 {
        nat_c[i] = work[i].clamp(-32767, 32767) as i16;
    }
    // SAFETY: `neon` is enabled and all `nat_c`, `quant` slices, and `out_nat_q` have length 64.
    unsafe {
        neon_quantize_row(
            &nat_c,
            quant.reciprocals(),
            quant.corrections(),
            quant.shifts(),
            out_nat_q,
        );
    }
}

/// Forward 8x8 12-bit integer LLM DCT (`PASS1_BITS = 1`, `-2048` level shift) + quantization
/// into zigzag order using the highest detected [`SimdLevel`].
#[inline]
pub fn fdct8x8_quant_u12(
    samples: &[u16; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
) {
    fdct8x8_quant_u12_with_level(samples, quant, out_zz, zigzag_to_nat, SimdLevel::detect());
}

/// Forward 8x8 12-bit integer LLM DCT (`PASS1_BITS = 1`, `-2048` level shift) + quantization
/// into zigzag order using an explicit [`SimdLevel`].
pub fn fdct8x8_quant_u12_with_level(
    samples: &[u16; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
    level: SimdLevel,
) {
    let mut work = [0i64; 64];
    for i in 0..64 {
        work[i] = i64::from(samples[i]) - 2048;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above and `work` is `[i64; 64]`.
            unsafe { avx2_fdct8x8_u12(&mut work) };
            quantize_u12_to_zigzag(&work, quant, out_zz, zigzag_to_nat);
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above and `work` is `[i64; 64]`.
            unsafe { sse41_fdct8x8_u12(&mut work) };
            quantize_u12_to_zigzag(&work, quant, out_zz, zigzag_to_nat);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above and `work` is `[i64; 64]`.
        unsafe { neon_fdct8x8_u12(&mut work) };
        quantize_u12_to_zigzag(&work, quant, out_zz, zigzag_to_nat);
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_fdct8x8_u12(&mut work);
    quantize_u12_to_zigzag(&work, quant, out_zz, zigzag_to_nat);
}

fn quantize_u12_to_zigzag(
    work: &[i64; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    zigzag_to_nat: &[usize; 64],
) {
    let recips = quant.reciprocals();
    let corrs = quant.corrections();
    let shifts = quant.shifts();
    let qvals = quant.quant_values();
    for (zz_idx, &nat_idx) in zigzag_to_nat.iter().enumerate() {
        let idx = nat_idx & 63;
        let c = work[idx];
        let rounded = if (-32768..=32767).contains(&c) {
            let abs_c = (c as i16).unsigned_abs();
            let n = u64::from(abs_c) + u64::from(corrs[idx]);
            let q_abs = ((n * u64::from(recips[idx])) >> u32::from(shifts[idx])) as i64;
            if c < 0 { -q_abs } else { q_abs }
        } else {
            let q = i64::from(qvals[idx]);
            if c >= 0 {
                (c + q / 2) / q
            } else {
                -(((-c) + q / 2) / q)
            }
        };
        out_zz[zz_idx] = rounded.clamp(-32767, 32767) as i16;
    }
}

#[inline]
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn fdct_1d_i64_step(
    x0: i64,
    x1: i64,
    x2: i64,
    x3: i64,
    x4: i64,
    x5: i64,
    x6: i64,
    x7: i64,
    dc_shift: u32,
    ac_shift: u32,
    shift_dc_left: bool,
) -> [i64; 8] {
    let tmp0 = x0 + x7;
    let tmp7 = x0 - x7;
    let tmp1 = x1 + x6;
    let tmp6 = x1 - x6;
    let tmp2 = x2 + x5;
    let tmp5 = x2 - x5;
    let tmp3 = x3 + x4;
    let tmp4 = x3 - x4;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let (w0, w4) = if shift_dc_left {
        ((tmp10 + tmp11) << dc_shift, (tmp10 - tmp11) << dc_shift)
    } else {
        (
            descale_i64(tmp10 + tmp11, dc_shift),
            descale_i64(tmp10 - tmp11, dc_shift),
        )
    };

    let z1 = (tmp12 + tmp13) * i64::from(FIX_0_541_196_100);
    let w2 = descale_i64(z1 + tmp13 * i64::from(FIX_0_765_366_865), ac_shift);
    let w6 = descale_i64(z1 - tmp12 * i64::from(FIX_1_847_759_065), ac_shift);

    let oz1 = tmp4 + tmp7;
    let oz2 = tmp5 + tmp6;
    let oz3 = tmp4 + tmp6;
    let oz4 = tmp5 + tmp7;
    let oz5 = (oz3 + oz4) * i64::from(FIX_1_175_875_602);

    let t4 = tmp4 * i64::from(FIX_0_298_631_336);
    let t5 = tmp5 * i64::from(FIX_2_053_119_869);
    let t6 = tmp6 * i64::from(FIX_3_072_711_026);
    let t7 = tmp7 * i64::from(FIX_1_501_321_110);
    let oz1 = oz1 * i64::from(-FIX_0_899_976_223);
    let oz2 = oz2 * i64::from(-FIX_2_562_915_447);
    let oz3 = oz3 * i64::from(-FIX_1_961_570_560) + oz5;
    let oz4 = oz4 * i64::from(-FIX_0_390_180_644) + oz5;

    let w7 = descale_i64(t4 + oz1 + oz3, ac_shift);
    let w5 = descale_i64(t5 + oz2 + oz4, ac_shift);
    let w3 = descale_i64(t6 + oz2 + oz3, ac_shift);
    let w1 = descale_i64(t7 + oz1 + oz4, ac_shift);
    [w0, w1, w2, w3, w4, w5, w6, w7]
}

fn scalar_fdct8x8_u12(work: &mut [i64; 64]) {
    for row in 0..8 {
        let b = row * 8;
        let out = fdct_1d_i64_step(
            work[b],
            work[b + 1],
            work[b + 2],
            work[b + 3],
            work[b + 4],
            work[b + 5],
            work[b + 6],
            work[b + 7],
            PASS1_BITS_12,
            CONST_BITS - PASS1_BITS_12,
            true,
        );
        work[b..b + 8].copy_from_slice(&out);
    }
    for col in 0..8 {
        let out = fdct_1d_i64_step(
            work[col],
            work[col + 8],
            work[col + 16],
            work[col + 24],
            work[col + 32],
            work[col + 40],
            work[col + 48],
            work[col + 56],
            PASS1_BITS_12 + 3,
            CONST_BITS + PASS1_BITS_12 + 3,
            false,
        );
        for (r, &v) in out.iter().enumerate() {
            work[col + r * 8] = v;
        }
    }
}

/// Run pass 1 or pass 2 of the AVX2 64-bit 1D forward LLM DCT on 4 columns.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_fdct_1d_i64(
    x: [core::arch::x86_64::__m256i; 8],
    is_pass1: bool,
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_mul_epi32, _mm256_set1_epi64x, _mm256_slli_epi64, _mm256_sub_epi64,
    };
    let tmp0 = _mm256_add_epi64(x[0], x[7]);
    let tmp7 = _mm256_sub_epi64(x[0], x[7]);
    let tmp1 = _mm256_add_epi64(x[1], x[6]);
    let tmp6 = _mm256_sub_epi64(x[1], x[6]);
    let tmp2 = _mm256_add_epi64(x[2], x[5]);
    let tmp5 = _mm256_sub_epi64(x[2], x[5]);
    let tmp3 = _mm256_add_epi64(x[3], x[4]);
    let tmp4 = _mm256_sub_epi64(x[3], x[4]);

    let tmp10 = _mm256_add_epi64(tmp0, tmp3);
    let tmp13 = _mm256_sub_epi64(tmp0, tmp3);
    let tmp11 = _mm256_add_epi64(tmp1, tmp2);
    let tmp12 = _mm256_sub_epi64(tmp1, tmp2);

    let z1 = _mm256_mul_epi32(
        _mm256_add_epi64(tmp12, tmp13),
        _mm256_set1_epi64x(i64::from(FIX_0_541_196_100)),
    );
    let w2_r = _mm256_add_epi64(
        z1,
        _mm256_mul_epi32(tmp13, _mm256_set1_epi64x(i64::from(FIX_0_765_366_865))),
    );
    let w6_r = _mm256_sub_epi64(
        z1,
        _mm256_mul_epi32(tmp12, _mm256_set1_epi64x(i64::from(FIX_1_847_759_065))),
    );

    let oz1 = _mm256_add_epi64(tmp4, tmp7);
    let oz2 = _mm256_add_epi64(tmp5, tmp6);
    let oz3 = _mm256_add_epi64(tmp4, tmp6);
    let oz4 = _mm256_add_epi64(tmp5, tmp7);
    let oz5 = _mm256_mul_epi32(
        _mm256_add_epi64(oz3, oz4),
        _mm256_set1_epi64x(i64::from(FIX_1_175_875_602)),
    );

    let t4 = _mm256_mul_epi32(tmp4, _mm256_set1_epi64x(i64::from(FIX_0_298_631_336)));
    let t5 = _mm256_mul_epi32(tmp5, _mm256_set1_epi64x(i64::from(FIX_2_053_119_869)));
    let t6 = _mm256_mul_epi32(tmp6, _mm256_set1_epi64x(i64::from(FIX_3_072_711_026)));
    let t7 = _mm256_mul_epi32(tmp7, _mm256_set1_epi64x(i64::from(FIX_1_501_321_110)));
    let oz1 = _mm256_mul_epi32(oz1, _mm256_set1_epi64x(i64::from(-FIX_0_899_976_223)));
    let oz2 = _mm256_mul_epi32(oz2, _mm256_set1_epi64x(i64::from(-FIX_2_562_915_447)));
    let oz3 = _mm256_add_epi64(
        _mm256_mul_epi32(oz3, _mm256_set1_epi64x(i64::from(-FIX_1_961_570_560))),
        oz5,
    );
    let oz4 = _mm256_add_epi64(
        _mm256_mul_epi32(oz4, _mm256_set1_epi64x(i64::from(-FIX_0_390_180_644))),
        oz5,
    );

    let w7_r = _mm256_add_epi64(t4, _mm256_add_epi64(oz1, oz3));
    let w5_r = _mm256_add_epi64(t5, _mm256_add_epi64(oz2, oz4));
    let w3_r = _mm256_add_epi64(t6, _mm256_add_epi64(oz2, oz3));
    let w1_r = _mm256_add_epi64(t7, _mm256_add_epi64(oz1, oz4));

    if is_pass1 {
        let b1 = _mm256_set1_epi64x(1i64 << 11);
        // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
        unsafe {
            [
                _mm256_slli_epi64::<1>(_mm256_add_epi64(tmp10, tmp11)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w1_r, b1)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w2_r, b1)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w3_r, b1)),
                _mm256_slli_epi64::<1>(_mm256_sub_epi64(tmp10, tmp11)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w5_r, b1)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w6_r, b1)),
                avx2_srai_epi64::<12>(_mm256_add_epi64(w7_r, b1)),
            ]
        }
    } else {
        let b_dc = _mm256_set1_epi64x(1i64 << 3);
        let b_ac = _mm256_set1_epi64x(1i64 << 16);
        // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
        unsafe {
            [
                avx2_srai_epi64::<4>(_mm256_add_epi64(_mm256_add_epi64(tmp10, tmp11), b_dc)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w1_r, b_ac)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w2_r, b_ac)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w3_r, b_ac)),
                avx2_srai_epi64::<4>(_mm256_add_epi64(_mm256_sub_epi64(tmp10, tmp11), b_dc)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w5_r, b_ac)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w6_r, b_ac)),
                avx2_srai_epi64::<17>(_mm256_add_epi64(w7_r, b_ac)),
            ]
        }
    }
}

/// Run the 12-bit AVX2 2D forward DCT in place on `work`.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_fdct8x8_u12(work: &mut [i64; 64]) {
    use core::arch::x86_64::{
        __m256i, _mm256_castsi256_si128, _mm256_cvtepi32_epi64, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let mut work32 = [0i32; 64];
    for i in 0..64 {
        work32[i] = work[i] as i32;
    }
    let mut rows = [_mm256_setzero_si256(); 8];
    for (r, slot) in rows.iter_mut().enumerate() {
        // SAFETY: `r < 8` and `work32` is `[i32; 64]`, so `r * 8 + 8 <= 64` (32-byte load in bounds).
        *slot = unsafe { _mm256_loadu_si256(work32.as_ptr().add(r * 8).cast::<__m256i>()) };
    }
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { avx2_transpose_8x8_i32(&mut rows) };

    let mut lo = [_mm256_set1_epi64x(0); 8];
    let mut hi = [_mm256_set1_epi64x(0); 8];
    for r in 0..8 {
        lo[r] = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(rows[r]));
        hi[r] = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(rows[r]));
    }
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let p1_lo = unsafe { avx2_fdct_1d_i64(lo, true) };
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let p1_hi = unsafe { avx2_fdct_1d_i64(hi, true) };
    for r in 0..8 {
        // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
        rows[r] = unsafe { avx2_pack_i64_pair_to_i32(p1_lo[r], p1_hi[r]) };
    }
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { avx2_transpose_8x8_i32(&mut rows) };

    for r in 0..8 {
        lo[r] = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(rows[r]));
        hi[r] = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(rows[r]));
    }
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let p2_lo = unsafe { avx2_fdct_1d_i64(lo, false) };
    // SAFETY: `avx2` is enabled by this function's `#[target_feature]`.
    let p2_hi = unsafe { avx2_fdct_1d_i64(hi, false) };
    for r in 0..8 {
        // SAFETY: `r < 8` and `work` is `[i64; 64]`, so `r * 8 + 8 <= 64` (two disjoint 32-byte stores in bounds).
        unsafe {
            _mm256_storeu_si256(work.as_mut_ptr().add(r * 8).cast::<__m256i>(), p2_lo[r]);
            _mm256_storeu_si256(work.as_mut_ptr().add(r * 8 + 4).cast::<__m256i>(), p2_hi[r]);
        }
    }
}

/// Run pass 1 or pass 2 of the SSE4.1 64-bit 1D forward LLM DCT on 2 columns.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_fdct_1d_i64(
    x: [core::arch::x86_64::__m128i; 8],
    is_pass1: bool,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::{
        _mm_add_epi64, _mm_mul_epi32, _mm_set1_epi64x, _mm_slli_epi64, _mm_sub_epi64,
    };
    let tmp0 = _mm_add_epi64(x[0], x[7]);
    let tmp7 = _mm_sub_epi64(x[0], x[7]);
    let tmp1 = _mm_add_epi64(x[1], x[6]);
    let tmp6 = _mm_sub_epi64(x[1], x[6]);
    let tmp2 = _mm_add_epi64(x[2], x[5]);
    let tmp5 = _mm_sub_epi64(x[2], x[5]);
    let tmp3 = _mm_add_epi64(x[3], x[4]);
    let tmp4 = _mm_sub_epi64(x[3], x[4]);

    let tmp10 = _mm_add_epi64(tmp0, tmp3);
    let tmp13 = _mm_sub_epi64(tmp0, tmp3);
    let tmp11 = _mm_add_epi64(tmp1, tmp2);
    let tmp12 = _mm_sub_epi64(tmp1, tmp2);

    let z1 = _mm_mul_epi32(
        _mm_add_epi64(tmp12, tmp13),
        _mm_set1_epi64x(i64::from(FIX_0_541_196_100)),
    );
    let w2_r = _mm_add_epi64(
        z1,
        _mm_mul_epi32(tmp13, _mm_set1_epi64x(i64::from(FIX_0_765_366_865))),
    );
    let w6_r = _mm_sub_epi64(
        z1,
        _mm_mul_epi32(tmp12, _mm_set1_epi64x(i64::from(FIX_1_847_759_065))),
    );

    let oz1 = _mm_add_epi64(tmp4, tmp7);
    let oz2 = _mm_add_epi64(tmp5, tmp6);
    let oz3 = _mm_add_epi64(tmp4, tmp6);
    let oz4 = _mm_add_epi64(tmp5, tmp7);
    let oz5 = _mm_mul_epi32(
        _mm_add_epi64(oz3, oz4),
        _mm_set1_epi64x(i64::from(FIX_1_175_875_602)),
    );

    let t4 = _mm_mul_epi32(tmp4, _mm_set1_epi64x(i64::from(FIX_0_298_631_336)));
    let t5 = _mm_mul_epi32(tmp5, _mm_set1_epi64x(i64::from(FIX_2_053_119_869)));
    let t6 = _mm_mul_epi32(tmp6, _mm_set1_epi64x(i64::from(FIX_3_072_711_026)));
    let t7 = _mm_mul_epi32(tmp7, _mm_set1_epi64x(i64::from(FIX_1_501_321_110)));
    let oz1 = _mm_mul_epi32(oz1, _mm_set1_epi64x(i64::from(-FIX_0_899_976_223)));
    let oz2 = _mm_mul_epi32(oz2, _mm_set1_epi64x(i64::from(-FIX_2_562_915_447)));
    let oz3 = _mm_add_epi64(
        _mm_mul_epi32(oz3, _mm_set1_epi64x(i64::from(-FIX_1_961_570_560))),
        oz5,
    );
    let oz4 = _mm_add_epi64(
        _mm_mul_epi32(oz4, _mm_set1_epi64x(i64::from(-FIX_0_390_180_644))),
        oz5,
    );

    let w7_r = _mm_add_epi64(t4, _mm_add_epi64(oz1, oz3));
    let w5_r = _mm_add_epi64(t5, _mm_add_epi64(oz2, oz4));
    let w3_r = _mm_add_epi64(t6, _mm_add_epi64(oz2, oz3));
    let w1_r = _mm_add_epi64(t7, _mm_add_epi64(oz1, oz4));

    if is_pass1 {
        let b1 = _mm_set1_epi64x(1i64 << 11);
        // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
        unsafe {
            [
                _mm_slli_epi64::<1>(_mm_add_epi64(tmp10, tmp11)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w1_r, b1)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w2_r, b1)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w3_r, b1)),
                _mm_slli_epi64::<1>(_mm_sub_epi64(tmp10, tmp11)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w5_r, b1)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w6_r, b1)),
                sse41_srai_epi64::<12>(_mm_add_epi64(w7_r, b1)),
            ]
        }
    } else {
        let b_dc = _mm_set1_epi64x(1i64 << 3);
        let b_ac = _mm_set1_epi64x(1i64 << 16);
        // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
        unsafe {
            [
                sse41_srai_epi64::<4>(_mm_add_epi64(_mm_add_epi64(tmp10, tmp11), b_dc)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w1_r, b_ac)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w2_r, b_ac)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w3_r, b_ac)),
                sse41_srai_epi64::<4>(_mm_add_epi64(_mm_sub_epi64(tmp10, tmp11), b_dc)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w5_r, b_ac)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w6_r, b_ac)),
                sse41_srai_epi64::<17>(_mm_add_epi64(w7_r, b_ac)),
            ]
        }
    }
}

/// Run the 12-bit SSE4.1 2D forward DCT in place on `work`.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_fdct8x8_u12(work: &mut [i64; 64]) {
    use core::arch::x86_64::{
        __m128i, _mm_cvtepi32_epi64, _mm_loadl_epi64, _mm_set1_epi64x, _mm_storeu_si128,
    };

    let mut work_t = [0i32; 64];
    for r in 0..8 {
        for c in 0..8 {
            work_t[c * 8 + r] = work[r * 8 + c] as i32;
        }
    }
    let mut pass1_cols = [0i32; 64];
    for q in 0..4 {
        let mut x = [_mm_set1_epi64x(0); 8];
        for (i, slot) in x.iter_mut().enumerate() {
            // SAFETY: `i < 8`, `q < 4`, and `work_t` is `[i32; 64]`, so `i * 8 + q * 2 + 2 <= 64` (8-byte load in bounds).
            let pair = unsafe {
                let ptr = work_t.as_ptr().add(i * 8 + q * 2).cast::<__m128i>();
                _mm_loadl_epi64(ptr)
            };
            *slot = _mm_cvtepi32_epi64(pair);
        }
        // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
        let res = unsafe { sse41_fdct_1d_i64(x, true) };
        for i in 0..8 {
            pass1_cols[(q * 2) * 8 + i] = core::arch::x86_64::_mm_cvtsi128_si32(res[i]);
            pass1_cols[(q * 2 + 1) * 8 + i] = core::arch::x86_64::_mm_extract_epi32::<2>(res[i]);
        }
    }
    for q in 0..4 {
        let mut x = [_mm_set1_epi64x(0); 8];
        for (i, slot) in x.iter_mut().enumerate() {
            // SAFETY: `i < 8`, `q < 4`, and `pass1_cols` is `[i32; 64]`, so `i * 8 + q * 2 + 2 <= 64` (8-byte load in bounds).
            let pair = unsafe {
                _mm_loadl_epi64(pass1_cols.as_ptr().add(i * 8 + q * 2).cast::<__m128i>())
            };
            *slot = _mm_cvtepi32_epi64(pair);
        }
        // SAFETY: `sse4.1` and `ssse3` are enabled by this function's `#[target_feature]`.
        let res = unsafe { sse41_fdct_1d_i64(x, false) };
        for (i, &res_i) in res.iter().enumerate() {
            // SAFETY: `i < 8`, `q < 4`, and `work` is `[i64; 64]`, so `i * 8 + q * 2 + 2 <= 64` (16-byte store in bounds).
            unsafe {
                _mm_storeu_si128(
                    work.as_mut_ptr().add(i * 8 + q * 2).cast::<__m128i>(),
                    res_i,
                );
            }
        }
    }
}

/// Run the 12-bit NEON 2D forward DCT in place on `work`.
///
/// # Safety
/// The caller must ensure the CPU supports `neon`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_fdct8x8_u12(work: &mut [i64; 64]) {
    use core::arch::aarch64::{
        vaddq_s64, vdupq_n_s64, vld1q_s64, vmlal_n_s32, vmovn_s64, vmull_n_s32, vshlq_n_s64,
        vshrq_n_s64, vst1q_s64, vsubq_s64,
    };
    let mut work_t = [0i64; 64];
    for r in 0..8 {
        for c in 0..8 {
            work_t[c * 8 + r] = work[r * 8 + c];
        }
    }
    for pass in 0..2 {
        let mut out_t = [0i64; 64];
        {
            let src = if pass == 0 { &work_t } else { &*work };
            for q in 0..4 {
                let off = q * 2;
                let load = |i: usize| {
                    // SAFETY: `i < 8`, `off in {0, 2, 4, 6}`, and `src` is `[i64; 64]`, so `i * 8 + off + 2 <= 64`.
                    unsafe { vld1q_s64(src.as_ptr().add(i * 8 + off)) }
                };
                let (x0, x1, x2, x3, x4, x5, x6, x7) = (
                    load(0),
                    load(1),
                    load(2),
                    load(3),
                    load(4),
                    load(5),
                    load(6),
                    load(7),
                );
                let (t0, t7, t1, t6, t2, t5, t3, t4) = (
                    vaddq_s64(x0, x7),
                    vsubq_s64(x0, x7),
                    vaddq_s64(x1, x6),
                    vsubq_s64(x1, x6),
                    vaddq_s64(x2, x5),
                    vsubq_s64(x2, x5),
                    vaddq_s64(x3, x4),
                    vsubq_s64(x3, x4),
                );
                let (t10, t13, t11, t12) = (
                    vaddq_s64(t0, t3),
                    vsubq_s64(t0, t3),
                    vaddq_s64(t1, t2),
                    vsubq_s64(t1, t2),
                );
                let z1 = vmull_n_s32(vmovn_s64(vaddq_s64(t12, t13)), FIX_0_541_196_100);
                let w2_r = vmlal_n_s32(z1, vmovn_s64(t13), FIX_0_765_366_865);
                let w6_r = vmlal_n_s32(z1, vmovn_s64(t12), -FIX_1_847_759_065);
                let (oz1, oz2, oz3, oz4) = (
                    vmovn_s64(vaddq_s64(t4, t7)),
                    vmovn_s64(vaddq_s64(t5, t6)),
                    vmovn_s64(vaddq_s64(t4, t6)),
                    vmovn_s64(vaddq_s64(t5, t7)),
                );
                let oz5 = vmull_n_s32(
                    vmovn_s64(vaddq_s64(vaddq_s64(t4, t6), vaddq_s64(t5, t7))),
                    FIX_1_175_875_602,
                );
                let w7_r = vaddq_s64(
                    vmull_n_s32(vmovn_s64(t4), FIX_0_298_631_336),
                    vaddq_s64(
                        vmull_n_s32(oz1, -FIX_0_899_976_223),
                        vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
                    ),
                );
                let w5_r = vaddq_s64(
                    vmull_n_s32(vmovn_s64(t5), FIX_2_053_119_869),
                    vaddq_s64(
                        vmull_n_s32(oz2, -FIX_2_562_915_447),
                        vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
                    ),
                );
                let w3_r = vaddq_s64(
                    vmull_n_s32(vmovn_s64(t6), FIX_3_072_711_026),
                    vaddq_s64(
                        vmull_n_s32(oz2, -FIX_2_562_915_447),
                        vmlal_n_s32(oz5, oz3, -FIX_1_961_570_560),
                    ),
                );
                let w1_r = vaddq_s64(
                    vmull_n_s32(vmovn_s64(t7), FIX_1_501_321_110),
                    vaddq_s64(
                        vmull_n_s32(oz1, -FIX_0_899_976_223),
                        vmlal_n_s32(oz5, oz4, -FIX_0_390_180_644),
                    ),
                );
                let outs = if pass == 0 {
                    let b1 = vdupq_n_s64(1i64 << 11);
                    [
                        vshlq_n_s64::<1>(vaddq_s64(t10, t11)),
                        vshrq_n_s64::<12>(vaddq_s64(w1_r, b1)),
                        vshrq_n_s64::<12>(vaddq_s64(w2_r, b1)),
                        vshrq_n_s64::<12>(vaddq_s64(w3_r, b1)),
                        vshlq_n_s64::<1>(vsubq_s64(t10, t11)),
                        vshrq_n_s64::<12>(vaddq_s64(w5_r, b1)),
                        vshrq_n_s64::<12>(vaddq_s64(w6_r, b1)),
                        vshrq_n_s64::<12>(vaddq_s64(w7_r, b1)),
                    ]
                } else {
                    let b_dc = vdupq_n_s64(1i64 << 3);
                    let b_ac = vdupq_n_s64(1i64 << 16);
                    [
                        vshrq_n_s64::<4>(vaddq_s64(vaddq_s64(t10, t11), b_dc)),
                        vshrq_n_s64::<17>(vaddq_s64(w1_r, b_ac)),
                        vshrq_n_s64::<17>(vaddq_s64(w2_r, b_ac)),
                        vshrq_n_s64::<17>(vaddq_s64(w3_r, b_ac)),
                        vshrq_n_s64::<4>(vaddq_s64(vsubq_s64(t10, t11), b_dc)),
                        vshrq_n_s64::<17>(vaddq_s64(w5_r, b_ac)),
                        vshrq_n_s64::<17>(vaddq_s64(w6_r, b_ac)),
                        vshrq_n_s64::<17>(vaddq_s64(w7_r, b_ac)),
                    ]
                };
                for (i, v) in outs.iter().enumerate() {
                    // SAFETY: `i < 8`, `off in {0, 2, 4, 6}`, and `out_t` is `[i64; 64]`, so `i * 8 + off + 2 <= 64`.
                    unsafe { vst1q_s64(out_t.as_mut_ptr().add(i * 8 + off), *v) };
                }
            }
        }
        if pass == 0 {
            for r in 0..8 {
                for c in 0..8 {
                    work[c * 8 + r] = out_t[r * 8 + c];
                }
            }
        } else {
            *work = out_t;
        }
    }
}

// ============================================================================
// IJG jdcolor / jccolor Planar YCbCr <-> Packed RGB
// ============================================================================

/// Convert planar 8-bit `Y`, `Cb`, `Cr` slices into packed `RGB` (`3 * n` bytes) matching
/// `libjpeg-turbo` `jdcolor.c` bit-for-bit using the highest detected [`SimdLevel`].
#[inline]
pub fn jpeg_ycbcr_to_rgb_planar(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) {
    jpeg_ycbcr_to_rgb_planar_with_level(y, cb, cr, rgb, SimdLevel::detect());
}

/// Convert planar 8-bit `Y`, `Cb`, `Cr` into packed `RGB` using an explicit [`SimdLevel`].
pub fn jpeg_ycbcr_to_rgb_planar_with_level(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    rgb: &mut [u8],
    level: SimdLevel,
) {
    let n = y.len().min(cb.len()).min(cr.len()).min(rgb.len() / 3);
    if n == 0 {
        return;
    }
    let (ys, cbs, crs, dst) = (&y[..n], &cb[..n], &cr[..n], &mut rgb[..n * 3]);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above, `ys/cbs/crs` have length `n >= 32`, and `dst` has length `n * 3`.
            unsafe { avx2_jpeg_ycbcr_to_rgb_planar(ys, cbs, crs, dst) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above, `ys/cbs/crs` have length `n >= 16`, and `dst` has length `n * 3`.
            unsafe { sse41_jpeg_ycbcr_to_rgb_planar(ys, cbs, crs, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above, `ys/cbs/crs` have length `n >= 16`, and `dst` has length `n * 3`.
        unsafe { neon_jpeg_ycbcr_to_rgb_planar(ys, cbs, crs, dst) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_jpeg_ycbcr_to_rgb_planar(ys, cbs, crs, dst);
}

#[inline]
fn scalar_jpeg_ycbcr_to_rgb_planar(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) {
    for i in 0..y.len() {
        let yv = i32::from(y[i]);
        let cbv = i32::from(cb[i]) - 128;
        let crv = i32::from(cr[i]) - 128;
        let r = yv + ((91881 * crv + 32768) >> 16);
        let g = yv + ((-22554 * cbv - 46802 * crv + 32768) >> 16);
        let b = yv + ((116_130 * cbv + 32768) >> 16);
        rgb[i * 3] = r.clamp(0, 255) as u8;
        rgb[i * 3 + 1] = g.clamp(0, 255) as u8;
        rgb[i * 3 + 2] = b.clamp(0, 255) as u8;
    }
}

/// Store 16 planar RGB pixels as 48 interleaved RGB bytes using SSSE3 `pshufb`.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `dst` is valid for
/// unaligned writes of 48 contiguous bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
pub(crate) unsafe fn sse41_store_planar_rgb_16(
    r: core::arch::x86_64::__m128i,
    g: core::arch::x86_64::__m128i,
    b: core::arch::x86_64::__m128i,
    dst: *mut u8,
) {
    use core::arch::x86_64::{
        __m128i, _mm_or_si128, _mm_setr_epi8, _mm_shuffle_epi8, _mm_storeu_si128,
    };
    const X: i8 = -128; // 0x80 zeroes lane in pshufb
    let mr0 = _mm_setr_epi8(0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X, X, 5);
    let mg0 = _mm_setr_epi8(X, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X, X);
    let mb0 = _mm_setr_epi8(X, X, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X);
    let mr1 = _mm_setr_epi8(X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X, 10, X);
    let mg1 = _mm_setr_epi8(5, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X, 10);
    let mb1 = _mm_setr_epi8(X, 5, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X);
    let mr2 = _mm_setr_epi8(X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15, X, X);
    let mg2 = _mm_setr_epi8(X, X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15, X);
    let mb2 = _mm_setr_epi8(10, X, X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15);

    let o0 = _mm_or_si128(
        _mm_shuffle_epi8(r, mr0),
        _mm_or_si128(_mm_shuffle_epi8(g, mg0), _mm_shuffle_epi8(b, mb0)),
    );
    let o1 = _mm_or_si128(
        _mm_shuffle_epi8(r, mr1),
        _mm_or_si128(_mm_shuffle_epi8(g, mg1), _mm_shuffle_epi8(b, mb1)),
    );
    let o2 = _mm_or_si128(
        _mm_shuffle_epi8(r, mr2),
        _mm_or_si128(_mm_shuffle_epi8(g, mg2), _mm_shuffle_epi8(b, mb2)),
    );
    // SAFETY: The caller guarantees `dst` is valid for 48 contiguous writable bytes at offsets 0, 16, 32.
    unsafe {
        _mm_storeu_si128(dst.cast::<__m128i>(), o0);
        _mm_storeu_si128(dst.add(16).cast::<__m128i>(), o1);
        _mm_storeu_si128(dst.add(32).cast::<__m128i>(), o2);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
const fn pack_i16_pair(lo: i16, hi: i16) -> i32 {
    ((((hi as u16) as u32) << 16) | ((lo as u16) as u32)) as i32
}

/// Convert planar YCbCr to packed RGB using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `cb.len() >= y.len()`,
/// `cr.len() >= y.len()`, and `rgb.len() >= y.len() * 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_jpeg_ycbcr_to_rgb_planar(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) {
    const X: i8 = -128;
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_or_si256,
        _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256,
        _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8,
        _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srai_epi32, _mm256_storeu_si256,
        _mm256_sub_epi16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    };

    let c128 = _mm256_set1_epi16(128);
    let two16 = _mm256_set1_epi16(2);
    let half32 = _mm256_set1_epi32(32768);
    let k_cr_r = _mm256_set1_epi32(pack_i16_pair(26345, 16384));
    let k_cb_b = _mm256_set1_epi32(pack_i16_pair(-14942, 16384));
    let k_g = _mm256_set1_epi32(pack_i16_pair(-11277, -23401));
    let mr0 = _mm256_setr_epi8(
        0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X, X, 5, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X,
        X, 5,
    );
    let mg0 = _mm256_setr_epi8(
        X, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X, X, X, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4,
        X, X,
    );
    let mb0 = _mm256_setr_epi8(
        X, X, 0, X, X, 1, X, X, 2, X, X, 3, X, X, 4, X, X, X, 0, X, X, 1, X, X, 2, X, X, 3, X, X,
        4, X,
    );
    let mr1 = _mm256_setr_epi8(
        X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X, 10, X, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X,
        10, X,
    );
    let mg1 = _mm256_setr_epi8(
        5, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X, 10, 5, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X,
        X, 10,
    );
    let mb1 = _mm256_setr_epi8(
        X, 5, X, X, 6, X, X, 7, X, X, 8, X, X, 9, X, X, X, 5, X, X, 6, X, X, 7, X, X, 8, X, X, 9,
        X, X,
    );
    let mr2 = _mm256_setr_epi8(
        X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15, X, X, X, 11, X, X, 12, X, X, 13, X, X, 14,
        X, X, 15, X, X,
    );
    let mg2 = _mm256_setr_epi8(
        X, X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15, X, X, X, 11, X, X, 12, X, X, 13, X, X,
        14, X, X, 15, X,
    );
    let mb2 = _mm256_setr_epi8(
        10, X, X, 11, X, X, 12, X, X, 13, X, X, 14, X, X, 15, 10, X, X, 11, X, X, 12, X, X, 13, X,
        X, 14, X, X, 15,
    );

    let n = y.len();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == y.len()` guarantees 32 readable bytes at `y[i..]`.
        let yv = unsafe { _mm256_loadu_si256(y.as_ptr().add(i).cast::<__m256i>()) };
        // SAFETY: `cb.len() >= n >= i + 32` guarantees 32 readable bytes at `cb[i..]`.
        let cbv = unsafe { _mm256_loadu_si256(cb.as_ptr().add(i).cast::<__m256i>()) };
        // SAFETY: `cr.len() >= n >= i + 32` guarantees 32 readable bytes at `cr[i..]`.
        let crv = unsafe { _mm256_loadu_si256(cr.as_ptr().add(i).cast::<__m256i>()) };

        // Process low 16 and high 16 bytes (since cvtepu8_epi16 expands 16 bytes -> 16 x i16).
        let y_lo16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(yv));
        let y_hi16 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(yv));
        let cb_lo16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(cbv)), c128);
        let cb_hi16 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(cbv)),
            c128,
        );
        let cr_lo16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(crv)), c128);
        let cr_hi16 = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(crv)),
            c128,
        );

        let compute16 =
            |y16: __m256i, cb16: __m256i, cr16: __m256i| -> (__m256i, __m256i, __m256i) {
                let cb2 = _mm256_slli_epi16::<1>(cb16);
                let cr2 = _mm256_slli_epi16::<1>(cr16);
                // Note: unpacklo/hi operate per 128-bit lane!
                let r_lo = _mm256_add_epi32(
                    _mm256_srai_epi32::<16>(_mm256_madd_epi16(
                        _mm256_unpacklo_epi16(cr16, two16),
                        k_cr_r,
                    )),
                    _mm256_add_epi32(
                        _mm256_srai_epi32::<16>(_mm256_unpacklo_epi16(cr16, cr16)),
                        _mm256_srai_epi32::<16>(_mm256_unpacklo_epi16(y16, y16)),
                    ),
                );
                let _ = r_lo;
                // Use `srai::<16>(unpacklo(zero, x))`? Wait: `cvtepi16_epi32` is cleaner on 128-bit halves,
                // OR `madd(unpack(y16, zero), [1, 0])`! Actually `unpacklo_epi16(x, x)` + `srai_epi32::<16>` is exact sign-extension?
                // Wait: `unpacklo_epi16(x, x)` puts `x` in BOTH low16 and high16, so `srai_epi32::<16>` gets `x` cleanly in ONE shift!
                let y_l = _mm256_srai_epi32::<16>(_mm256_unpacklo_epi16(y16, y16));
                let y_h = _mm256_srai_epi32::<16>(_mm256_unpackhi_epi16(y16, y16));
                let cr_l = _mm256_srai_epi32::<16>(_mm256_unpacklo_epi16(cr16, cr16));
                let cr_h = _mm256_srai_epi32::<16>(_mm256_unpackhi_epi16(cr16, cr16));
                let cb2_l = _mm256_srai_epi32::<16>(_mm256_unpacklo_epi16(cb2, cb2));
                let cb2_h = _mm256_srai_epi32::<16>(_mm256_unpackhi_epi16(cb2, cb2));

                let r_l = _mm256_add_epi32(
                    _mm256_add_epi32(y_l, cr_l),
                    _mm256_srai_epi32::<16>(_mm256_madd_epi16(
                        _mm256_unpacklo_epi16(cr16, two16),
                        k_cr_r,
                    )),
                );
                let r_h = _mm256_add_epi32(
                    _mm256_add_epi32(y_h, cr_h),
                    _mm256_srai_epi32::<16>(_mm256_madd_epi16(
                        _mm256_unpackhi_epi16(cr16, two16),
                        k_cr_r,
                    )),
                );
                let g_l = _mm256_add_epi32(
                    y_l,
                    _mm256_srai_epi32::<16>(_mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_unpacklo_epi16(cb2, cr2), k_g),
                        half32,
                    )),
                );
                let g_h = _mm256_add_epi32(
                    y_h,
                    _mm256_srai_epi32::<16>(_mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_unpackhi_epi16(cb2, cr2), k_g),
                        half32,
                    )),
                );
                let b_l = _mm256_add_epi32(
                    _mm256_add_epi32(y_l, cb2_l),
                    _mm256_srai_epi32::<16>(_mm256_madd_epi16(
                        _mm256_unpacklo_epi16(cb16, two16),
                        k_cb_b,
                    )),
                );
                let b_h = _mm256_add_epi32(
                    _mm256_add_epi32(y_h, cb2_h),
                    _mm256_srai_epi32::<16>(_mm256_madd_epi16(
                        _mm256_unpackhi_epi16(cb16, two16),
                        k_cb_b,
                    )),
                );
                // Note: unpacklo/hi inside each 128-bit lane produced [px 0..3 | px 8..11] and [px 4..7 | px 12..15].
                // `_mm256_packs_epi32(l, h)` reassembles [px 0..7 | px 8..15] automatically inside each lane!
                (
                    _mm256_packs_epi32(r_l, r_h),
                    _mm256_packs_epi32(g_l, g_h),
                    _mm256_packs_epi32(b_l, b_h),
                )
            };

        let (r0_16, g0_16, b0_16) = compute16(y_lo16, cb_lo16, cr_lo16);
        let (r1_16, g1_16, b1_16) = compute16(y_hi16, cb_hi16, cr_hi16);
        // packus_epi16(lo, hi) produces [px 0..7, px 16..23 | px 8..15, px 24..31], permute4x64(0xD8) restores [0..15 | 16..31]!
        let r8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0_16, r1_16));
        let g8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(g0_16, g1_16));
        let b8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(b0_16, b1_16));

        let out0 = _mm256_or_si256(
            _mm256_shuffle_epi8(r8, mr0),
            _mm256_or_si256(_mm256_shuffle_epi8(g8, mg0), _mm256_shuffle_epi8(b8, mb0)),
        );
        let out1 = _mm256_or_si256(
            _mm256_shuffle_epi8(r8, mr1),
            _mm256_or_si256(_mm256_shuffle_epi8(g8, mg1), _mm256_shuffle_epi8(b8, mb1)),
        );
        let out2 = _mm256_or_si256(
            _mm256_shuffle_epi8(r8, mr2),
            _mm256_or_si256(_mm256_shuffle_epi8(g8, mg2), _mm256_shuffle_epi8(b8, mb2)),
        );
        let s0 = _mm256_permute2x128_si256::<0x20>(out0, out1);
        let s1 = _mm256_permute2x128_si256::<0x30>(out2, out0);
        let s2 = _mm256_permute2x128_si256::<0x31>(out1, out2);
        let _ = core::mem::size_of::<__m128i>();
        // SAFETY: `i + 32 <= n` guarantees `i * 3 + 96 <= n * 3 <= rgb.len()`; three disjoint 32-byte unaligned stores are in bounds.
        unsafe {
            let dst_ptr = rgb.as_mut_ptr().add(i * 3);
            _mm256_storeu_si256(dst_ptr.cast::<__m256i>(), s0);
            _mm256_storeu_si256(dst_ptr.add(32).cast::<__m256i>(), s1);
            _mm256_storeu_si256(dst_ptr.add(64).cast::<__m256i>(), s2);
        }
        i += 32;
    }
    scalar_jpeg_ycbcr_to_rgb_planar(&y[i..], &cb[i..], &cr[i..], &mut rgb[i * 3..]);
}

/// Convert planar YCbCr to packed RGB using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `cb.len() >= y.len()`,
/// `cr.len() >= y.len()`, and `rgb.len() >= y.len() * 3`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_jpeg_ycbcr_to_rgb_planar(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtepi8_epi16, _mm_cvtepu8_epi16, _mm_loadl_epi64,
        _mm_loadu_si128, _mm_madd_epi16, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi8,
        _mm_set1_epi16, _mm_set1_epi32, _mm_slli_epi16, _mm_srai_epi32, _mm_sub_epi16,
        _mm_unpackhi_epi16, _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_xor_si128,
    };

    let c128_8 = _mm_set1_epi8(-128i8);
    let two16 = _mm_set1_epi16(2);
    let half32 = _mm_set1_epi32(32768);
    let k_cr_r = _mm_set1_epi32(pack_i16_pair(26345, 16384));
    let k_cb_b = _mm_set1_epi32(pack_i16_pair(-14942, 16384));
    let k_g = _mm_set1_epi32(pack_i16_pair(-11277, -23401));

    let n = y.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == y.len()` guarantees 16 readable bytes at `y[i..]`.
        let y_raw = unsafe { _mm_loadu_si128(y.as_ptr().add(i).cast::<__m128i>()) };
        // SAFETY: `cb.len() >= n >= i + 16` guarantees 16 readable bytes at `cb[i..]`.
        let cb_raw = unsafe { _mm_loadu_si128(cb.as_ptr().add(i).cast::<__m128i>()) };
        // SAFETY: `cr.len() >= n >= i + 16` guarantees 16 readable bytes at `cr[i..]`.
        let cr_raw = unsafe { _mm_loadu_si128(cr.as_ptr().add(i).cast::<__m128i>()) };

        // `u8 ^ 0x80` maps `[0..255]` -> `[-128..127]` as `i8`, avoiding 16-bit subtract!
        let cb_s8 = _mm_xor_si128(cb_raw, c128_8);
        let cr_s8 = _mm_xor_si128(cr_raw, c128_8);

        let compute8 =
            |y_half: __m128i, cb_half: __m128i, cr_half: __m128i| -> (__m128i, __m128i, __m128i) {
                let y16 = _mm_cvtepu8_epi16(y_half);
                let cb16 = _mm_cvtepi8_epi16(cb_half);
                let cr16 = _mm_cvtepi8_epi16(cr_half);
                let cb2 = _mm_slli_epi16::<1>(cb16);
                let cr2 = _mm_slli_epi16::<1>(cr16);

                let y_l = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(y16, y16));
                let y_h = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(y16, y16));
                let cr_l = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(cr16, cr16));
                let cr_h = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(cr16, cr16));
                let cb2_l = _mm_srai_epi32::<16>(_mm_unpacklo_epi16(cb2, cb2));
                let cb2_h = _mm_srai_epi32::<16>(_mm_unpackhi_epi16(cb2, cb2));

                let r_l = _mm_add_epi32(
                    _mm_add_epi32(y_l, cr_l),
                    _mm_srai_epi32::<16>(_mm_madd_epi16(_mm_unpacklo_epi16(cr16, two16), k_cr_r)),
                );
                let r_h = _mm_add_epi32(
                    _mm_add_epi32(y_h, cr_h),
                    _mm_srai_epi32::<16>(_mm_madd_epi16(_mm_unpackhi_epi16(cr16, two16), k_cr_r)),
                );
                let g_l = _mm_add_epi32(
                    y_l,
                    _mm_srai_epi32::<16>(_mm_add_epi32(
                        _mm_madd_epi16(_mm_unpacklo_epi16(cb2, cr2), k_g),
                        half32,
                    )),
                );
                let g_h = _mm_add_epi32(
                    y_h,
                    _mm_srai_epi32::<16>(_mm_add_epi32(
                        _mm_madd_epi16(_mm_unpackhi_epi16(cb2, cr2), k_g),
                        half32,
                    )),
                );
                let b_l = _mm_add_epi32(
                    _mm_add_epi32(y_l, cb2_l),
                    _mm_srai_epi32::<16>(_mm_madd_epi16(_mm_unpacklo_epi16(cb16, two16), k_cb_b)),
                );
                let b_h = _mm_add_epi32(
                    _mm_add_epi32(y_h, cb2_h),
                    _mm_srai_epi32::<16>(_mm_madd_epi16(_mm_unpackhi_epi16(cb16, two16), k_cb_b)),
                );
                (
                    _mm_packs_epi32(r_l, r_h),
                    _mm_packs_epi32(g_l, g_h),
                    _mm_packs_epi32(b_l, b_h),
                )
            };

        let _ = (_mm_sub_epi16, _mm_loadl_epi64);
        let (r0, g0, b0) = compute8(y_raw, cb_s8, cr_s8);
        let (r1, g1, b1) = compute8(
            _mm_unpackhi_epi64(y_raw, y_raw),
            _mm_unpackhi_epi64(cb_s8, cb_s8),
            _mm_unpackhi_epi64(cr_s8, cr_s8),
        );
        let r8 = _mm_packus_epi16(r0, r1);
        let g8 = _mm_packus_epi16(g0, g1);
        let b8 = _mm_packus_epi16(b0, b1);
        // SAFETY: `sse4.1` and `ssse3` are enabled and `i + 16 <= n` guarantees 48 contiguous writable bytes at `rgb[i * 3..]`.
        unsafe { sse41_store_planar_rgb_16(r8, g8, b8, rgb.as_mut_ptr().add(i * 3)) };
        i += 16;
    }
    scalar_jpeg_ycbcr_to_rgb_planar(&y[i..], &cb[i..], &cr[i..], &mut rgb[i * 3..]);
}

/// Convert planar YCbCr to packed RGB using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `cb.len() >= y.len()`,
/// `cr.len() >= y.len()`, and `rgb.len() >= y.len() * 3`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_jpeg_ycbcr_to_rgb_planar(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) {
    use core::arch::aarch64::{
        uint8x16x3_t, vaddq_s32, vcombine_s16, vcombine_u8, vdupq_n_s16, vdupq_n_s32,
        vget_high_s16, vget_high_u8, vget_low_s16, vget_low_u8, vld1q_u8, vmovl_s16, vmovl_u8,
        vmulq_n_s32, vqmovn_s32, vqmovun_s16, vreinterpretq_s16_u16, vshrq_n_s32, vst3q_u8,
        vsubq_s16,
    };

    let c128 = vdupq_n_s16(128);
    let half32 = vdupq_n_s32(32768);
    let n = y.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == y.len()` guarantees 16 readable bytes at `y[i..]`.
        let yv = unsafe { vld1q_u8(y.as_ptr().add(i)) };
        // SAFETY: `cb.len() >= n >= i + 16` guarantees 16 readable bytes at `cb[i..]`.
        let cbv = unsafe { vld1q_u8(cb.as_ptr().add(i)) };
        // SAFETY: `cr.len() >= n >= i + 16` guarantees 16 readable bytes at `cr[i..]`.
        let crv = unsafe { vld1q_u8(cr.as_ptr().add(i)) };

        let y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(yv)));
        let y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(yv)));
        let cb_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(cbv))), c128);
        let cb_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(cbv))), c128);
        let cr_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(crv))), c128);
        let cr_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(crv))), c128);

        let compute8 = |y16, cb16, cr16| {
            let y_l = vmovl_s16(vget_low_s16(y16));
            let y_h = vmovl_s16(vget_high_s16(y16));
            let cb_l = vmovl_s16(vget_low_s16(cb16));
            let cb_h = vmovl_s16(vget_high_s16(cb16));
            let cr_l = vmovl_s16(vget_low_s16(cr16));
            let cr_h = vmovl_s16(vget_high_s16(cr16));

            let r_l = vaddq_s32(
                y_l,
                vshrq_n_s32::<16>(vaddq_s32(vmulq_n_s32(cr_l, 91881), half32)),
            );
            let r_h = vaddq_s32(
                y_h,
                vshrq_n_s32::<16>(vaddq_s32(vmulq_n_s32(cr_h, 91881), half32)),
            );
            let g_l = vaddq_s32(
                y_l,
                vshrq_n_s32::<16>(vaddq_s32(
                    vaddq_s32(vmulq_n_s32(cb_l, -22554), vmulq_n_s32(cr_l, -46802)),
                    half32,
                )),
            );
            let g_h = vaddq_s32(
                y_h,
                vshrq_n_s32::<16>(vaddq_s32(
                    vaddq_s32(vmulq_n_s32(cb_h, -22554), vmulq_n_s32(cr_h, -46802)),
                    half32,
                )),
            );
            let b_l = vaddq_s32(
                y_l,
                vshrq_n_s32::<16>(vaddq_s32(vmulq_n_s32(cb_l, 116_130), half32)),
            );
            let b_h = vaddq_s32(
                y_h,
                vshrq_n_s32::<16>(vaddq_s32(vmulq_n_s32(cb_h, 116_130), half32)),
            );
            (
                vqmovun_s16(vcombine_s16(vqmovn_s32(r_l), vqmovn_s32(r_h))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(g_l), vqmovn_s32(g_h))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(b_l), vqmovn_s32(b_h))),
            )
        };
        let (rl, gl, bl) = compute8(y_lo, cb_lo, cr_lo);
        let (rh, gh, bh) = compute8(y_hi, cb_hi, cr_hi);
        let packed = uint8x16x3_t(
            vcombine_u8(rl, rh),
            vcombine_u8(gl, gh),
            vcombine_u8(bl, bh),
        );
        // SAFETY: `i + 16 <= n` guarantees `i * 3 + 48 <= n * 3 <= rgb.len()` writable bytes for `vst3q_u8`.
        unsafe { vst3q_u8(rgb.as_mut_ptr().add(i * 3), packed) };
        i += 16;
    }
    scalar_jpeg_ycbcr_to_rgb_planar(&y[i..], &cb[i..], &cr[i..], &mut rgb[i * 3..]);
}

/// Convert packed 8-bit `RGB` (`3 * n` bytes) into planar `Y`, `Cb`, `Cr` slices matching
/// `libjpeg-turbo` `jccolor.c` bit-for-bit using the highest detected [`SimdLevel`].
#[inline]
pub fn jpeg_rgb_to_ycbcr_planar(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    jpeg_rgb_to_ycbcr_planar_with_level(rgb, y, cb, cr, SimdLevel::detect());
}

/// Convert packed 8-bit `RGB` into planar `Y`, `Cb`, `Cr` using an explicit [`SimdLevel`].
pub fn jpeg_rgb_to_ycbcr_planar_with_level(
    rgb: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    level: SimdLevel,
) {
    let n = y.len().min(cb.len()).min(cr.len()).min(rgb.len() / 3);
    if n == 0 {
        return;
    }
    let (src, ys, cbs, crs) = (&rgb[..n * 3], &mut y[..n], &mut cb[..n], &mut cr[..n]);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above, `src` has length `n * 3`, and `ys/cbs/crs` have length `n >= 32`.
            unsafe { avx2_jpeg_rgb_to_ycbcr_planar(src, ys, cbs, crs) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above, `src` has length `n * 3`, and `ys/cbs/crs` have length `n >= 16`.
            unsafe { sse41_jpeg_rgb_to_ycbcr_planar(src, ys, cbs, crs) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above, `src` has length `n * 3`, and `ys/cbs/crs` have length `n >= 16`.
        unsafe { neon_jpeg_rgb_to_ycbcr_planar(src, ys, cbs, crs) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_jpeg_rgb_to_ycbcr_planar(src, ys, cbs, crs);
}

#[inline]
fn scalar_jpeg_rgb_to_ycbcr_planar(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    const CBCR_OFFSET_M1: i32 = (128 << 16) + 32767;
    for i in 0..y.len() {
        let r = i32::from(rgb[i * 3]);
        let g = i32::from(rgb[i * 3 + 1]);
        let b = i32::from(rgb[i * 3 + 2]);
        y[i] = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as u8;
        cb[i] = ((-11059 * r - 21709 * g + 32768 * b + CBCR_OFFSET_M1) >> 16) as u8;
        cr[i] = ((32768 * r - 27439 * g - 5329 * b + CBCR_OFFSET_M1) >> 16) as u8;
    }
}

/// Load 16 packed RGB pixels (48 bytes) from `src` and deinterleave into `(r, g, b)` vectors.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `src` is valid for
/// unaligned reads of 48 contiguous bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
#[inline]
unsafe fn sse41_load_deinterleave_rgb_16(
    src: *const u8,
) -> (
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
    core::arch::x86_64::__m128i,
) {
    const X: i8 = -128;
    use core::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_or_si128, _mm_setr_epi8, _mm_shuffle_epi8,
    };
    // SAFETY: Caller guarantees `src` is valid for 16-byte unaligned read at offset 0.
    let v0 = unsafe { _mm_loadu_si128(src.cast::<__m128i>()) };
    // SAFETY: Caller guarantees `src` is valid for 48 contiguous readable bytes (offset 16..32 in bounds).
    let v1 = unsafe { _mm_loadu_si128(src.add(16).cast::<__m128i>()) };
    // SAFETY: Caller guarantees `src` is valid for 48 contiguous readable bytes (offset 32..48 in bounds).
    let v2 = unsafe { _mm_loadu_si128(src.add(32).cast::<__m128i>()) };

    let r = _mm_or_si128(
        _mm_shuffle_epi8(
            v0,
            _mm_setr_epi8(0, 3, 6, 9, 12, 15, X, X, X, X, X, X, X, X, X, X),
        ),
        _mm_or_si128(
            _mm_shuffle_epi8(
                v1,
                _mm_setr_epi8(X, X, X, X, X, X, 2, 5, 8, 11, 14, X, X, X, X, X),
            ),
            _mm_shuffle_epi8(
                v2,
                _mm_setr_epi8(X, X, X, X, X, X, X, X, X, X, X, 1, 4, 7, 10, 13),
            ),
        ),
    );
    let g = _mm_or_si128(
        _mm_shuffle_epi8(
            v0,
            _mm_setr_epi8(1, 4, 7, 10, 13, X, X, X, X, X, X, X, X, X, X, X),
        ),
        _mm_or_si128(
            _mm_shuffle_epi8(
                v1,
                _mm_setr_epi8(X, X, X, X, X, 0, 3, 6, 9, 12, 15, X, X, X, X, X),
            ),
            _mm_shuffle_epi8(
                v2,
                _mm_setr_epi8(X, X, X, X, X, X, X, X, X, X, X, 2, 5, 8, 11, 14),
            ),
        ),
    );
    let b = _mm_or_si128(
        _mm_shuffle_epi8(
            v0,
            _mm_setr_epi8(2, 5, 8, 11, 14, X, X, X, X, X, X, X, X, X, X, X),
        ),
        _mm_or_si128(
            _mm_shuffle_epi8(
                v1,
                _mm_setr_epi8(X, X, X, X, X, 1, 4, 7, 10, 13, X, X, X, X, X, X),
            ),
            _mm_shuffle_epi8(
                v2,
                _mm_setr_epi8(X, X, X, X, X, X, X, X, X, X, 0, 3, 6, 9, 12, 15),
            ),
        ),
    );
    (r, g, b)
}

/// Convert packed RGB to planar YCbCr using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `rgb.len() >= y.len() * 3`,
/// `cb.len() >= y.len()`, and `cr.len() >= y.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_jpeg_rgb_to_ycbcr_planar(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_or_si256,
        _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256,
        _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_slli_epi16, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi16,
        _mm256_unpacklo_epi16,
    };

    const X: i8 = -128;
    let mr0 = _mm256_setr_epi8(
        0, 3, 6, 9, 12, 15, X, X, X, X, X, X, X, X, X, X, 0, 3, 6, 9, 12, 15, X, X, X, X, X, X, X,
        X, X, X,
    );
    let mr1 = _mm256_setr_epi8(
        X, X, X, X, X, X, 2, 5, 8, 11, 14, X, X, X, X, X, X, X, X, X, X, X, 2, 5, 8, 11, 14, X, X,
        X, X, X,
    );
    let mr2 = _mm256_setr_epi8(
        X, X, X, X, X, X, X, X, X, X, X, 1, 4, 7, 10, 13, X, X, X, X, X, X, X, X, X, X, X, 1, 4, 7,
        10, 13,
    );
    let mg0 = _mm256_setr_epi8(
        1, 4, 7, 10, 13, X, X, X, X, X, X, X, X, X, X, X, 1, 4, 7, 10, 13, X, X, X, X, X, X, X, X,
        X, X, X,
    );
    let mg1 = _mm256_setr_epi8(
        X, X, X, X, X, 0, 3, 6, 9, 12, 15, X, X, X, X, X, X, X, X, X, X, 0, 3, 6, 9, 12, 15, X, X,
        X, X, X,
    );
    let mg2 = _mm256_setr_epi8(
        X, X, X, X, X, X, X, X, X, X, X, 2, 5, 8, 11, 14, X, X, X, X, X, X, X, X, X, X, X, 2, 5, 8,
        11, 14,
    );
    let mb0 = _mm256_setr_epi8(
        2, 5, 8, 11, 14, X, X, X, X, X, X, X, X, X, X, X, 2, 5, 8, 11, 14, X, X, X, X, X, X, X, X,
        X, X, X,
    );
    let mb1 = _mm256_setr_epi8(
        X, X, X, X, X, 1, 4, 7, 10, 13, X, X, X, X, X, X, X, X, X, X, X, 1, 4, 7, 10, 13, X, X, X,
        X, X, X,
    );
    let mb2 = _mm256_setr_epi8(
        X, X, X, X, X, X, X, X, X, X, 0, 3, 6, 9, 12, 15, X, X, X, X, X, X, X, X, X, X, 0, 3, 6, 9,
        12, 15,
    );

    let ky_rg = _mm256_set1_epi32(pack_i16_pair(19595, 19235)); // [19595*R + 19235*(2G)]
    let ky_b0 = _mm256_set1_epi32(7471);
    let kcb_rg = _mm256_set1_epi32(pack_i16_pair(-11059, -21709));
    let kcb_b = _mm256_set1_epi32(16384);
    let kcr_rg = _mm256_set1_epi32(pack_i16_pair(16384, -27439));
    let kcr_b = _mm256_set1_epi32(-5329);
    let y_half = _mm256_set1_epi32(32768);
    let cbcr_off = _mm256_set1_epi32((128 << 16) + 32767);

    let n = y.len();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` guarantees `i * 3 + 96 <= n * 3 <= rgb.len()`; three unaligned 32-byte loads at offsets 0, 32, 64 are in bounds.
        let (s0, s1, s2) = unsafe {
            let p = rgb.as_ptr().add(i * 3);
            (
                _mm256_loadu_si256(p.cast::<__m256i>()),
                _mm256_loadu_si256(p.add(32).cast::<__m256i>()),
                _mm256_loadu_si256(p.add(64).cast::<__m256i>()),
            )
        };

        // Regroup [s0.lo | s1.hi], [s0.hi | s2.lo], [s1.lo | s2.hi] for two 16-px lanes:
        let v0 = _mm256_permute2x128_si256::<0x30>(s0, s1); // [0..15 | 48..63]
        let v1 = _mm256_permute2x128_si256::<0x21>(s0, s2); // [16..31 | 64..79]
        let v2 = _mm256_permute2x128_si256::<0x30>(s1, s2); // [32..47 | 80..95]

        let r8 = _mm256_or_si256(
            _mm256_shuffle_epi8(v0, mr0),
            _mm256_or_si256(_mm256_shuffle_epi8(v1, mr1), _mm256_shuffle_epi8(v2, mr2)),
        );
        let g8 = _mm256_or_si256(
            _mm256_shuffle_epi8(v0, mg0),
            _mm256_or_si256(_mm256_shuffle_epi8(v1, mg1), _mm256_shuffle_epi8(v2, mg2)),
        );
        let b8 = _mm256_or_si256(
            _mm256_shuffle_epi8(v0, mb0),
            _mm256_or_si256(_mm256_shuffle_epi8(v1, mb1), _mm256_shuffle_epi8(v2, mb2)),
        );

        let compute16 = |rl: __m256i, gl: __m256i, bl: __m256i| -> (__m256i, __m256i, __m256i) {
            let r2 = _mm256_slli_epi16::<1>(rl);
            let g2 = _mm256_slli_epi16::<1>(gl);
            let b2 = _mm256_slli_epi16::<1>(bl);
            let zero = _mm256_set1_epi32(0);

            let y_l = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(rl, g2), ky_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(bl, zero), ky_b0),
                    y_half,
                ),
            ));
            let y_h = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(rl, g2), ky_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(bl, zero), ky_b0),
                    y_half,
                ),
            ));
            let cb_l = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(rl, gl), kcb_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(b2, zero), kcb_b),
                    cbcr_off,
                ),
            ));
            let cb_h = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(rl, gl), kcb_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(b2, zero), kcb_b),
                    cbcr_off,
                ),
            ));
            let cr_l = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, gl), kcr_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(bl, zero), kcr_b),
                    cbcr_off,
                ),
            ));
            let cr_h = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, gl), kcr_rg),
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(bl, zero), kcr_b),
                    cbcr_off,
                ),
            ));
            (
                _mm256_packs_epi32(y_l, y_h),
                _mm256_packs_epi32(cb_l, cb_h),
                _mm256_packs_epi32(cr_l, cr_h),
            )
        };

        let (y0_16, cb0_16, cr0_16) = compute16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(r8)),
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(g8)),
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b8)),
        );
        let (y1_16, cb1_16, cr1_16) = compute16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(r8)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(g8)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(b8)),
        );
        let y_out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(y0_16, y1_16));
        let cb_out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(cb0_16, cb1_16));
        let cr_out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(cr0_16, cr1_16));
        // SAFETY: `i + 32 <= n` guarantees 32 writable bytes at `y[i..]`, `cb[i..]`, and `cr[i..]`; slices are disjoint.
        unsafe {
            _mm256_storeu_si256(y.as_mut_ptr().add(i).cast::<__m256i>(), y_out);
            _mm256_storeu_si256(cb.as_mut_ptr().add(i).cast::<__m256i>(), cb_out);
            _mm256_storeu_si256(cr.as_mut_ptr().add(i).cast::<__m256i>(), cr_out);
        }
        i += 32;
    }
    scalar_jpeg_rgb_to_ycbcr_planar(&rgb[i * 3..], &mut y[i..], &mut cb[i..], &mut cr[i..]);
}

/// Convert packed RGB to planar YCbCr using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `rgb.len() >= y.len() * 3`,
/// `cb.len() >= y.len()`, and `cr.len() >= y.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_jpeg_rgb_to_ycbcr_planar(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtepu8_epi16, _mm_madd_epi16, _mm_packs_epi32,
        _mm_packus_epi16, _mm_set1_epi32, _mm_setzero_si128, _mm_slli_epi16, _mm_srli_epi32,
        _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    };

    let ky_rg = _mm_set1_epi32(pack_i16_pair(19595, 19235));
    let ky_b = _mm_set1_epi32(7471);
    let kcb_rg = _mm_set1_epi32(pack_i16_pair(-11059, -21709));
    let kcb_b = _mm_set1_epi32(16384);
    let kcr_rg = _mm_set1_epi32(pack_i16_pair(16384, -27439));
    let kcr_b = _mm_set1_epi32(-5329);
    let y_half = _mm_set1_epi32(32768);
    let cbcr_off = _mm_set1_epi32((128 << 16) + 32767);
    let zero = _mm_setzero_si128();

    let n = y.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `sse4.1` and `ssse3` are enabled and `i + 16 <= n` guarantees 48 contiguous readable bytes at `rgb[i * 3..]`.
        let (r8, g8, b8) = unsafe { sse41_load_deinterleave_rgb_16(rgb.as_ptr().add(i * 3)) };
        let compute8 = |rh: __m128i, gh: __m128i, bh: __m128i| -> (__m128i, __m128i, __m128i) {
            let rl = _mm_cvtepu8_epi16(rh);
            let gl = _mm_cvtepu8_epi16(gh);
            let bl = _mm_cvtepu8_epi16(bh);
            let r2 = _mm_slli_epi16::<1>(rl);
            let g2 = _mm_slli_epi16::<1>(gl);
            let b2 = _mm_slli_epi16::<1>(bl);

            let y_l = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(rl, g2), ky_rg),
                _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(bl, zero), ky_b), y_half),
            ));
            let y_h = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(rl, g2), ky_rg),
                _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(bl, zero), ky_b), y_half),
            ));
            let cb_l = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(rl, gl), kcb_rg),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(b2, zero), kcb_b),
                    cbcr_off,
                ),
            ));
            let cb_h = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(rl, gl), kcb_rg),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(b2, zero), kcb_b),
                    cbcr_off,
                ),
            ));
            let cr_l = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(r2, gl), kcr_rg),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(bl, zero), kcr_b),
                    cbcr_off,
                ),
            ));
            let cr_h = _mm_srli_epi32::<16>(_mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(r2, gl), kcr_rg),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(bl, zero), kcr_b),
                    cbcr_off,
                ),
            ));
            (
                _mm_packs_epi32(y_l, y_h),
                _mm_packs_epi32(cb_l, cb_h),
                _mm_packs_epi32(cr_l, cr_h),
            )
        };
        let (y0, cb0, cr0) = compute8(r8, g8, b8);
        let (y1, cb1, cr1) = compute8(
            _mm_unpackhi_epi64(r8, r8),
            _mm_unpackhi_epi64(g8, g8),
            _mm_unpackhi_epi64(b8, b8),
        );
        // SAFETY: `i + 16 <= n` guarantees 16 writable bytes at `y[i..]`, `cb[i..]`, and `cr[i..]`; slices are disjoint.
        unsafe {
            _mm_storeu_si128(
                y.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_packus_epi16(y0, y1),
            );
            _mm_storeu_si128(
                cb.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_packus_epi16(cb0, cb1),
            );
            _mm_storeu_si128(
                cr.as_mut_ptr().add(i).cast::<__m128i>(),
                _mm_packus_epi16(cr0, cr1),
            );
        }
        i += 16;
    }
    scalar_jpeg_rgb_to_ycbcr_planar(&rgb[i * 3..], &mut y[i..], &mut cb[i..], &mut cr[i..]);
}

/// Convert packed RGB to planar YCbCr using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `rgb.len() >= y.len() * 3`,
/// `cb.len() >= y.len()`, and `cr.len() >= y.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_jpeg_rgb_to_ycbcr_planar(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    use core::arch::aarch64::{
        vaddq_s32, vcombine_s16, vcombine_u8, vdupq_n_s32, vget_high_u8, vget_low_u8, vld3q_u8,
        vmlaq_n_s32, vmovl_s16, vmovl_u8, vmulq_n_s32, vqmovn_s32, vqmovun_s16,
        vreinterpretq_s16_u16, vshrq_n_s32, vst1q_u8,
    };

    let y_half = vdupq_n_s32(32768);
    let cbcr_off = vdupq_n_s32((128 << 16) + 32767);
    let n = y.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` guarantees `i * 3 + 48 <= n * 3 <= rgb.len()` readable bytes for `vld3q_u8`.
        let px = unsafe { vld3q_u8(rgb.as_ptr().add(i * 3)) };
        let compute8 = |r8, g8, b8| {
            let r16 = vreinterpretq_s16_u16(vmovl_u8(r8));
            let g16 = vreinterpretq_s16_u16(vmovl_u8(g8));
            let b16 = vreinterpretq_s16_u16(vmovl_u8(b8));
            let rl = vmovl_s16(core::arch::aarch64::vget_low_s16(r16));
            let rh = vmovl_s16(core::arch::aarch64::vget_high_s16(r16));
            let gl = vmovl_s16(core::arch::aarch64::vget_low_s16(g16));
            let gh = vmovl_s16(core::arch::aarch64::vget_high_s16(g16));
            let bl = vmovl_s16(core::arch::aarch64::vget_low_s16(b16));
            let bh = vmovl_s16(core::arch::aarch64::vget_high_s16(b16));

            let yl = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rl, 19595), gl, 38470), bl, 7471),
                y_half,
            ));
            let yh = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rh, 19595), gh, 38470), bh, 7471),
                y_half,
            ));
            let cbl = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rl, -11059), gl, -21709), bl, 32768),
                cbcr_off,
            ));
            let cbh = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rh, -11059), gh, -21709), bh, 32768),
                cbcr_off,
            ));
            let crl = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rl, 32768), gl, -27439), bl, -5329),
                cbcr_off,
            ));
            let crh = vshrq_n_s32::<16>(vaddq_s32(
                vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(rh, 32768), gh, -27439), bh, -5329),
                cbcr_off,
            ));
            (
                vqmovun_s16(vcombine_s16(vqmovn_s32(yl), vqmovn_s32(yh))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(cbl), vqmovn_s32(cbh))),
                vqmovun_s16(vcombine_s16(vqmovn_s32(crl), vqmovn_s32(crh))),
            )
        };
        let (yl, cbl, crl) = compute8(vget_low_u8(px.0), vget_low_u8(px.1), vget_low_u8(px.2));
        let (yh, cbh, crh) = compute8(vget_high_u8(px.0), vget_high_u8(px.1), vget_high_u8(px.2));
        // SAFETY: `i + 16 <= n` guarantees 16 writable bytes at `y[i..]`, `cb[i..]`, and `cr[i..]`; slices are disjoint.
        unsafe {
            vst1q_u8(y.as_mut_ptr().add(i), vcombine_u8(yl, yh));
            vst1q_u8(cb.as_mut_ptr().add(i), vcombine_u8(cbl, cbh));
            vst1q_u8(cr.as_mut_ptr().add(i), vcombine_u8(crl, crh));
        }
        i += 16;
    }
    scalar_jpeg_rgb_to_ycbcr_planar(&rgb[i * 3..], &mut y[i..], &mut cb[i..], &mut cr[i..]);
}

// ============================================================================
// IJG jdsample Fancy Upsampling & jcsample Box Downsampling
// ============================================================================

/// Fancy horizontal 2:1 upsample matching `libjpeg-turbo` `jdsample.c` (`h2v1_fancy_upsample` +
/// box fallback when `inp.len() <= 2`, supporting both even `2 * inp.len()` and odd `2 * inp.len() - 1`
/// output widths).
#[inline]
pub fn upsample_h2v1_fancy_row(inp: &[u8], out: &mut [u8]) {
    upsample_h2v1_fancy_row_with_level(inp, out, SimdLevel::detect());
}

/// Fancy horizontal 2:1 upsample using an explicit [`SimdLevel`].
pub fn upsample_h2v1_fancy_row_with_level(inp: &[u8], out: &mut [u8], level: SimdLevel) {
    if inp.is_empty() || out.is_empty() {
        return;
    }
    let out_len = out.len().min(inp.len().saturating_mul(2));
    if inp.len() <= 2 {
        for (x, dst) in out[..out_len].iter_mut().enumerate() {
            *dst = inp[x >> 1];
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && inp.len() >= 34
            && out_len >= 66
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: CPU feature `avx2` is detected above, `inp.len() >= 34`, and `out[..out_len]` has `out_len >= 66`.
            unsafe { avx2_upsample_h2v1_fancy_row(inp, &mut out[..out_len]) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && inp.len() >= 18
            && out_len >= 34
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above, `inp.len() >= 18`, and `out[..out_len]` has `out_len >= 34`.
            unsafe { sse41_upsample_h2v1_fancy_row(inp, &mut out[..out_len]) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && inp.len() >= 18
        && out_len >= 34
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: CPU feature `neon` is detected above, `inp.len() >= 18`, and `out[..out_len]` has `out_len >= 34`.
        unsafe { neon_upsample_h2v1_fancy_row(inp, &mut out[..out_len]) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_upsample_h2v1_fancy_row(inp, &mut out[..out_len]);
}

#[inline]
fn scalar_upsample_h2v1_fancy_row(inp: &[u8], out: &mut [u8]) {
    let out_len = out.len();
    out[0] = inp[0];
    if out_len > 1 {
        out[1] = ((3 * u32::from(inp[0]) + u32::from(inp[1]) + 2) >> 2) as u8;
    }
    for k in 1..inp.len() - 1 {
        let c = 3 * u32::from(inp[k]);
        let x0 = k * 2;
        if x0 < out_len {
            out[x0] = ((c + u32::from(inp[k - 1]) + 1) >> 2) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((c + u32::from(inp[k + 1]) + 2) >> 2) as u8;
        }
    }
    let last = inp.len() - 1;
    let x0 = last * 2;
    if x0 < out_len {
        out[x0] = ((3 * u32::from(inp[last]) + u32::from(inp[last - 1]) + 1) >> 2) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = inp[last];
    }
}

/// Fancy 2:1 horizontal upsample using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`, `inp.len() >= 3`, and `out.len() >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_upsample_h2v1_fancy_row(inp: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_packus_epi16,
        _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };
    let out_len = out.len();
    out[0] = inp[0];
    out[1] = ((3 * u32::from(inp[0]) + u32::from(inp[1]) + 2) >> 2) as u8;

    let w_even = _mm256_set1_epi16((3i16 << 8) | 1); // [1*prev + 3*cur]
    let w_odd = _mm256_set1_epi16((1i16 << 8) | 3); // [3*cur + 1*next]
    let bias_even = _mm256_set1_epi16(1);
    let bias_odd = _mm256_set1_epi16(2);

    let limit = (inp.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 32 <= limit {
        // SAFETY: `k + 32 <= limit <= inp.len() - 1` guarantees 32 readable bytes at `inp[k..]`.
        let cur = unsafe { _mm256_loadu_si256(inp.as_ptr().add(k).cast::<__m256i>()) };
        // SAFETY: `k >= 1` and `k + 32 <= inp.len()` guarantees 32 readable bytes at `inp[k - 1..]`.
        let prev = unsafe { _mm256_loadu_si256(inp.as_ptr().add(k - 1).cast::<__m256i>()) };
        // SAFETY: `k + 32 <= inp.len() - 1` guarantees `k + 1 + 32 <= inp.len()`, so 32 readable bytes at `inp[k + 1..]`.
        let next = unsafe { _mm256_loadu_si256(inp.as_ptr().add(k + 1).cast::<__m256i>()) };

        // Note: `_mm256_maddubs_epi16(u8, i8)` takes u8 first and i8 second!
        // Since weights 1 and 3 are small positive ints, both fit in i8 (`0..=127`).
        let e_lo = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpacklo_epi8(prev, cur), w_even),
            bias_even,
        ));
        let e_hi = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpackhi_epi8(prev, cur), w_even),
            bias_even,
        ));
        let o_lo = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpacklo_epi8(cur, next), w_odd),
            bias_odd,
        ));
        let o_hi = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpackhi_epi8(cur, next), w_odd),
            bias_odd,
        ));

        let even8 = _mm256_packus_epi16(e_lo, e_hi);
        let odd8 = _mm256_packus_epi16(o_lo, o_hi);
        let p_lo = _mm256_unpacklo_epi8(even8, odd8);
        let p_hi = _mm256_unpackhi_epi8(even8, odd8);
        let out_lo = _mm256_permute2x128_si256::<0x20>(p_lo, p_hi);
        let out_hi = _mm256_permute2x128_si256::<0x31>(p_lo, p_hi);
        let _ = _mm256_set1_epi32(0);
        // SAFETY: `k + 32 <= out_len / 2` guarantees `k * 2 + 64 <= out_len == out.len()` (two disjoint 32-byte stores).
        unsafe {
            _mm256_storeu_si256(out.as_mut_ptr().add(k * 2).cast::<__m256i>(), out_lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(k * 2 + 32).cast::<__m256i>(), out_hi);
        }
        k += 32;
    }

    for col in k..inp.len() - 1 {
        let c = 3 * u32::from(inp[col]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((c + u32::from(inp[col - 1]) + 1) >> 2) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((c + u32::from(inp[col + 1]) + 2) >> 2) as u8;
        }
    }
    let last = inp.len() - 1;
    let x0 = last * 2;
    if x0 < out_len {
        out[x0] = ((3 * u32::from(inp[last]) + u32::from(inp[last - 1]) + 1) >> 2) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = inp[last];
    }
}

/// Fancy 2:1 horizontal upsample using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`, `inp.len() >= 3`, and `out.len() >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_upsample_h2v1_fancy_row(inp: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_maddubs_epi16, _mm_packus_epi16,
        _mm_set1_epi16, _mm_srli_epi16, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };
    let out_len = out.len();
    out[0] = inp[0];
    out[1] = ((3 * u32::from(inp[0]) + u32::from(inp[1]) + 2) >> 2) as u8;

    let w_even = _mm_set1_epi16((3i16 << 8) | 1);
    let w_odd = _mm_set1_epi16((1i16 << 8) | 3);
    let bias_even = _mm_set1_epi16(1);
    let bias_odd = _mm_set1_epi16(2);

    let limit = (inp.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 16 <= limit {
        // SAFETY: `k + 16 <= limit <= inp.len() - 1` guarantees 16 readable bytes at `inp[k..]`.
        let cur = unsafe { _mm_loadu_si128(inp.as_ptr().add(k).cast::<__m128i>()) };
        // SAFETY: `k >= 1` and `k + 16 <= inp.len()` guarantees 16 readable bytes at `inp[k - 1..]`.
        let prev = unsafe { _mm_loadu_si128(inp.as_ptr().add(k - 1).cast::<__m128i>()) };
        // SAFETY: `k + 16 <= inp.len() - 1` guarantees `k + 1 + 16 <= inp.len()`, so 16 readable bytes at `inp[k + 1..]`.
        let next = unsafe { _mm_loadu_si128(inp.as_ptr().add(k + 1).cast::<__m128i>()) };

        let e_lo = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpacklo_epi8(prev, cur), w_even),
            bias_even,
        ));
        let e_hi = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpackhi_epi8(prev, cur), w_even),
            bias_even,
        ));
        let o_lo = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpacklo_epi8(cur, next), w_odd),
            bias_odd,
        ));
        let o_hi = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpackhi_epi8(cur, next), w_odd),
            bias_odd,
        ));

        let even8 = _mm_packus_epi16(e_lo, e_hi);
        let odd8 = _mm_packus_epi16(o_lo, o_hi);
        // SAFETY: `k + 16 <= out_len / 2` guarantees `k * 2 + 32 <= out_len == out.len()` (two disjoint 16-byte stores).
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(k * 2).cast::<__m128i>(),
                _mm_unpacklo_epi8(even8, odd8),
            );
            _mm_storeu_si128(
                out.as_mut_ptr().add(k * 2 + 16).cast::<__m128i>(),
                _mm_unpackhi_epi8(even8, odd8),
            );
        }
        k += 16;
    }

    for col in k..inp.len() - 1 {
        let c = 3 * u32::from(inp[col]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((c + u32::from(inp[col - 1]) + 1) >> 2) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((c + u32::from(inp[col + 1]) + 2) >> 2) as u8;
        }
    }
    let last = inp.len() - 1;
    let x0 = last * 2;
    if x0 < out_len {
        out[x0] = ((3 * u32::from(inp[last]) + u32::from(inp[last - 1]) + 1) >> 2) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = inp[last];
    }
}

/// Fancy 2:1 horizontal upsample using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon`, `inp.len() >= 3`, and `out.len() >= 2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_upsample_h2v1_fancy_row(inp: &[u8], out: &mut [u8]) {
    use core::arch::aarch64::{
        uint8x16x2_t, vaddq_u16, vcombine_u8, vdup_n_u8, vdupq_n_u16, vget_high_u8, vget_low_u8,
        vld1q_u8, vmlal_u8, vmovl_u8, vmovn_u16, vshrq_n_u16, vst2q_u8,
    };
    let out_len = out.len();
    out[0] = inp[0];
    out[1] = ((3 * u32::from(inp[0]) + u32::from(inp[1]) + 2) >> 2) as u8;

    let three = vdup_n_u8(3);
    let b1 = vdupq_n_u16(1);
    let b2 = vdupq_n_u16(2);
    let limit = (inp.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 16 <= limit {
        // SAFETY: `k + 16 <= limit <= inp.len() - 1` guarantees 16 readable bytes at `inp[k..]`.
        let cur = unsafe { vld1q_u8(inp.as_ptr().add(k)) };
        // SAFETY: `k >= 1` and `k + 16 <= inp.len()` guarantees 16 readable bytes at `inp[k - 1..]`.
        let prev = unsafe { vld1q_u8(inp.as_ptr().add(k - 1)) };
        // SAFETY: `k + 16 <= inp.len() - 1` guarantees `k + 1 + 16 <= inp.len()`, so 16 readable bytes at `inp[k + 1..]`.
        let next = unsafe { vld1q_u8(inp.as_ptr().add(k + 1)) };

        let e_lo = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_low_u8(prev)), vget_low_u8(cur), three),
            b1,
        ));
        let e_hi = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_high_u8(prev)), vget_high_u8(cur), three),
            b1,
        ));
        let o_lo = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_low_u8(next)), vget_low_u8(cur), three),
            b2,
        ));
        let o_hi = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_high_u8(next)), vget_high_u8(cur), three),
            b2,
        ));

        let even8 = vcombine_u8(vmovn_u16(e_lo), vmovn_u16(e_hi));
        let odd8 = vcombine_u8(vmovn_u16(o_lo), vmovn_u16(o_hi));
        // SAFETY: `k + 16 <= out_len / 2` guarantees `k * 2 + 32 <= out_len == out.len()` writable bytes for `vst2q_u8`.
        unsafe { vst2q_u8(out.as_mut_ptr().add(k * 2), uint8x16x2_t(even8, odd8)) };
        k += 16;
    }
    for col in k..inp.len() - 1 {
        let c = 3 * u32::from(inp[col]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((c + u32::from(inp[col - 1]) + 1) >> 2) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((c + u32::from(inp[col + 1]) + 2) >> 2) as u8;
        }
    }
    let last = inp.len() - 1;
    let x0 = last * 2;
    if x0 < out_len {
        out[x0] = ((3 * u32::from(inp[last]) + u32::from(inp[last - 1]) + 1) >> 2) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = inp[last];
    }
}

/// Fancy 2x2 bilinear triangle upsample row matching `libjpeg-turbo` `jdsample.c`
/// (`h2v2_fancy_upsample`: `+8` on even output columns, `+7` on odd output columns, and
/// box fallback when `cur.len().min(near.len()) <= 2`) using the highest detected [`SimdLevel`].
#[inline]
pub fn upsample_h2v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8]) {
    upsample_h2v2_fancy_row_with_level(cur, near, out, SimdLevel::detect());
}

/// Fancy 2x2 bilinear triangle upsample row using an explicit [`SimdLevel`].
pub fn upsample_h2v2_fancy_row_with_level(
    cur: &[u8],
    near: &[u8],
    out: &mut [u8],
    level: SimdLevel,
) {
    let in_len = cur.len().min(near.len());
    if in_len == 0 || out.is_empty() {
        return;
    }
    let out_len = out.len().min(in_len.saturating_mul(2));
    let (cur_s, near_s, out_s) = (&cur[..in_len], &near[..in_len], &mut out[..out_len]);
    if in_len <= 2 {
        for (x, dst) in out_s.iter_mut().enumerate() {
            *dst = cur_s[x >> 1];
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2
            && in_len >= 34
            && out_len >= 66
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: CPU feature `avx2` is detected above, `cur_s/near_s` have length `in_len >= 34`, and `out_s` has `out_len >= 66`.
            unsafe { avx2_upsample_h2v2_fancy_row(cur_s, near_s, out_s) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && in_len >= 18
            && out_len >= 34
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above, `cur_s/near_s` have length `in_len >= 18`, and `out_s` has `out_len >= 34`.
            unsafe { sse41_upsample_h2v2_fancy_row(cur_s, near_s, out_s) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && in_len >= 18
        && out_len >= 34
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: CPU feature `neon` is detected above, `cur_s/near_s` have length `in_len >= 18`, and `out_s` has `out_len >= 34`.
        unsafe { neon_upsample_h2v2_fancy_row(cur_s, near_s, out_s) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_upsample_h2v2_fancy_row(cur_s, near_s, out_s);
}

#[inline]
fn scalar_upsample_h2v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8]) {
    let out_len = out.len();
    let mut thiscolsum = 3 * u32::from(cur[0]) + u32::from(near[0]);
    let nextcolsum = 3 * u32::from(cur[1]) + u32::from(near[1]);
    out[0] = ((thiscolsum * 4 + 8) >> 4) as u8;
    if out_len > 1 {
        out[1] = ((thiscolsum * 3 + nextcolsum + 7) >> 4) as u8;
    }
    let mut lastcolsum = thiscolsum;
    thiscolsum = nextcolsum;
    for col in 1..cur.len() - 1 {
        let next = 3 * u32::from(cur[col + 1]) + u32::from(near[col + 1]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((thiscolsum * 3 + next + 7) >> 4) as u8;
        }
        lastcolsum = thiscolsum;
        thiscolsum = next;
    }
    let x0 = (cur.len() - 1) * 2;
    if x0 < out_len {
        out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = ((thiscolsum * 4 + 7) >> 4) as u8;
    }
}

/// Fancy 2x2 bilinear upsample row using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2`, `cur.len() >= 3`, `near.len() >= cur.len()`,
/// and `out.len() >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_upsample_h2v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_mullo_epi16,
        _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_srli_epi16,
        _mm256_storeu_si256, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    let out_len = out.len();
    let cs0 = 3 * u32::from(cur[0]) + u32::from(near[0]);
    let cs1 = 3 * u32::from(cur[1]) + u32::from(near[1]);
    out[0] = ((cs0 * 4 + 8) >> 4) as u8;
    out[1] = ((cs0 * 3 + cs1 + 7) >> 4) as u8;

    let w_col = _mm256_set1_epi16((1i16 << 8) | 3); // [3*cur + 1*near] in 0..=1020
    let three16 = _mm256_set1_epi16(3);
    let bias8 = _mm256_set1_epi16(8);
    let bias7 = _mm256_set1_epi16(7);

    let limit = (cur.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 32 <= limit {
        let colsum16 = |off: usize| -> (__m256i, __m256i) {
            // SAFETY: Callers pass `off in {k - 1, k, k + 1}` with `k >= 1` and `k + 32 <= limit <= cur.len() - 1`, so `off + 32 <= cur.len()`.
            let c = unsafe { _mm256_loadu_si256(cur.as_ptr().add(off).cast::<__m256i>()) };
            // SAFETY: `near.len() >= cur.len()` and `off + 32 <= cur.len()` guarantee 32 readable bytes at `near[off..]`.
            let n = unsafe { _mm256_loadu_si256(near.as_ptr().add(off).cast::<__m256i>()) };
            // Wait: `unpacklo/hi` works per 128-bit lane! Keep track: lo has [0..7 | 16..23], hi has [8..15 | 24..31].
            (
                _mm256_maddubs_epi16(_mm256_unpacklo_epi8(c, n), w_col),
                _mm256_maddubs_epi16(_mm256_unpackhi_epi8(c, n), w_col),
            )
        };
        let (p_lo, p_hi) = colsum16(k - 1);
        let (c_lo, c_hi) = colsum16(k);
        let (n_lo, n_hi) = colsum16(k + 1);

        let c3_lo = _mm256_mullo_epi16(c_lo, three16);
        let c3_hi = _mm256_mullo_epi16(c_hi, three16);

        let e_lo = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(c3_lo, p_lo), bias8));
        let e_hi = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(c3_hi, p_hi), bias8));
        let o_lo = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(c3_lo, n_lo), bias7));
        let o_hi = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(c3_hi, n_hi), bias7));

        let even8 = _mm256_packus_epi16(e_lo, e_hi);
        let odd8 = _mm256_packus_epi16(o_lo, o_hi);
        let u_lo = _mm256_unpacklo_epi8(even8, odd8);
        let u_hi = _mm256_unpackhi_epi8(even8, odd8);
        let out_lo = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
        let out_hi = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
        // SAFETY: `k + 32 <= out_len / 2` guarantees `k * 2 + 64 <= out_len == out.len()` (two disjoint 32-byte stores).
        unsafe {
            _mm256_storeu_si256(out.as_mut_ptr().add(k * 2).cast::<__m256i>(), out_lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(k * 2 + 32).cast::<__m256i>(), out_hi);
        }
        k += 32;
    }

    let mut lastcolsum = 3 * u32::from(cur[k - 1]) + u32::from(near[k - 1]);
    let mut thiscolsum = 3 * u32::from(cur[k]) + u32::from(near[k]);
    for col in k..cur.len() - 1 {
        let next = 3 * u32::from(cur[col + 1]) + u32::from(near[col + 1]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((thiscolsum * 3 + next + 7) >> 4) as u8;
        }
        lastcolsum = thiscolsum;
        thiscolsum = next;
    }
    let x0 = (cur.len() - 1) * 2;
    if x0 < out_len {
        out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = ((thiscolsum * 4 + 7) >> 4) as u8;
    }
}

/// Fancy 2x2 bilinear upsample row using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3`, `cur.len() >= 3`,
/// `near.len() >= cur.len()`, and `out.len() >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_upsample_h2v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_maddubs_epi16, _mm_mullo_epi16,
        _mm_packus_epi16, _mm_set1_epi16, _mm_srli_epi16, _mm_storeu_si128, _mm_unpackhi_epi8,
        _mm_unpacklo_epi8,
    };

    let out_len = out.len();
    let cs0 = 3 * u32::from(cur[0]) + u32::from(near[0]);
    let cs1 = 3 * u32::from(cur[1]) + u32::from(near[1]);
    out[0] = ((cs0 * 4 + 8) >> 4) as u8;
    out[1] = ((cs0 * 3 + cs1 + 7) >> 4) as u8;

    let w_col = _mm_set1_epi16((1i16 << 8) | 3);
    let three16 = _mm_set1_epi16(3);
    let bias8 = _mm_set1_epi16(8);
    let bias7 = _mm_set1_epi16(7);

    let limit = (cur.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 16 <= limit {
        let colsum16 = |off: usize| -> (__m128i, __m128i) {
            // SAFETY: Callers pass `off in {k - 1, k, k + 1}` with `k >= 1` and `k + 16 <= limit <= cur.len() - 1`, so `off + 16 <= cur.len()`.
            let c = unsafe { _mm_loadu_si128(cur.as_ptr().add(off).cast::<__m128i>()) };
            // SAFETY: `near.len() >= cur.len()` and `off + 16 <= cur.len()` guarantee 16 readable bytes at `near[off..]`.
            let n = unsafe { _mm_loadu_si128(near.as_ptr().add(off).cast::<__m128i>()) };
            (
                _mm_maddubs_epi16(_mm_unpacklo_epi8(c, n), w_col),
                _mm_maddubs_epi16(_mm_unpackhi_epi8(c, n), w_col),
            )
        };
        let (p_lo, p_hi) = colsum16(k - 1);
        let (c_lo, c_hi) = colsum16(k);
        let (n_lo, n_hi) = colsum16(k + 1);

        let c3_lo = _mm_mullo_epi16(c_lo, three16);
        let c3_hi = _mm_mullo_epi16(c_hi, three16);

        let e_lo = _mm_srli_epi16::<4>(_mm_add_epi16(_mm_add_epi16(c3_lo, p_lo), bias8));
        let e_hi = _mm_srli_epi16::<4>(_mm_add_epi16(_mm_add_epi16(c3_hi, p_hi), bias8));
        let o_lo = _mm_srli_epi16::<4>(_mm_add_epi16(_mm_add_epi16(c3_lo, n_lo), bias7));
        let o_hi = _mm_srli_epi16::<4>(_mm_add_epi16(_mm_add_epi16(c3_hi, n_hi), bias7));

        let even8 = _mm_packus_epi16(e_lo, e_hi);
        let odd8 = _mm_packus_epi16(o_lo, o_hi);
        // SAFETY: `k + 16 <= out_len / 2` guarantees `k * 2 + 32 <= out_len == out.len()` (two disjoint 16-byte stores).
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(k * 2).cast::<__m128i>(),
                _mm_unpacklo_epi8(even8, odd8),
            );
            _mm_storeu_si128(
                out.as_mut_ptr().add(k * 2 + 16).cast::<__m128i>(),
                _mm_unpackhi_epi8(even8, odd8),
            );
        }
        k += 16;
    }

    let mut lastcolsum = 3 * u32::from(cur[k - 1]) + u32::from(near[k - 1]);
    let mut thiscolsum = 3 * u32::from(cur[k]) + u32::from(near[k]);
    for col in k..cur.len() - 1 {
        let next = 3 * u32::from(cur[col + 1]) + u32::from(near[col + 1]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((thiscolsum * 3 + next + 7) >> 4) as u8;
        }
        lastcolsum = thiscolsum;
        thiscolsum = next;
    }
    let x0 = (cur.len() - 1) * 2;
    if x0 < out_len {
        out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = ((thiscolsum * 4 + 7) >> 4) as u8;
    }
}

/// Fancy 2x2 bilinear upsample row using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon`, `cur.len() >= 3`, `near.len() >= cur.len()`,
/// and `out.len() >= 2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_upsample_h2v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8]) {
    use core::arch::aarch64::{
        uint8x16x2_t, uint16x8_t, vaddq_u16, vcombine_u8, vdup_n_u8, vdupq_n_u16, vget_high_u8,
        vget_low_u8, vld1q_u8, vmlal_u8, vmlaq_n_u16, vmovl_u8, vmovn_u16, vshrq_n_u16, vst2q_u8,
    };

    let out_len = out.len();
    let cs0 = 3 * u32::from(cur[0]) + u32::from(near[0]);
    let cs1 = 3 * u32::from(cur[1]) + u32::from(near[1]);
    out[0] = ((cs0 * 4 + 8) >> 4) as u8;
    out[1] = ((cs0 * 3 + cs1 + 7) >> 4) as u8;

    let three = vdup_n_u8(3);
    let b8 = vdupq_n_u16(8);
    let b7 = vdupq_n_u16(7);
    let limit = (cur.len() - 1).min(out_len / 2);
    let mut k = 1usize;
    while k + 16 <= limit {
        let colsum = |off: usize| -> (uint16x8_t, uint16x8_t) {
            // SAFETY: Callers pass `off in {k - 1, k, k + 1}` with `k >= 1` and `k + 16 <= limit <= cur.len() - 1`, so `off + 16 <= cur.len()`.
            let c = unsafe { vld1q_u8(cur.as_ptr().add(off)) };
            // SAFETY: `near.len() >= cur.len()` and `off + 16 <= cur.len()` guarantee 16 readable bytes at `near[off..]`.
            let n = unsafe { vld1q_u8(near.as_ptr().add(off)) };
            (
                vmlal_u8(vmovl_u8(vget_low_u8(n)), vget_low_u8(c), three),
                vmlal_u8(vmovl_u8(vget_high_u8(n)), vget_high_u8(c), three),
            )
        };
        let (p_lo, p_hi) = colsum(k - 1);
        let (c_lo, c_hi) = colsum(k);
        let (n_lo, n_hi) = colsum(k + 1);

        let e_lo = vshrq_n_u16::<4>(vaddq_u16(vmlaq_n_u16(p_lo, c_lo, 3), b8));
        let e_hi = vshrq_n_u16::<4>(vaddq_u16(vmlaq_n_u16(p_hi, c_hi, 3), b8));
        let o_lo = vshrq_n_u16::<4>(vaddq_u16(vmlaq_n_u16(n_lo, c_lo, 3), b7));
        let o_hi = vshrq_n_u16::<4>(vaddq_u16(vmlaq_n_u16(n_hi, c_hi, 3), b7));

        let even8 = vcombine_u8(vmovn_u16(e_lo), vmovn_u16(e_hi));
        let odd8 = vcombine_u8(vmovn_u16(o_lo), vmovn_u16(o_hi));
        // SAFETY: `k + 16 <= out_len / 2` guarantees `k * 2 + 32 <= out_len == out.len()` writable bytes for `vst2q_u8`.
        unsafe { vst2q_u8(out.as_mut_ptr().add(k * 2), uint8x16x2_t(even8, odd8)) };
        k += 16;
    }

    let mut lastcolsum = 3 * u32::from(cur[k - 1]) + u32::from(near[k - 1]);
    let mut thiscolsum = 3 * u32::from(cur[k]) + u32::from(near[k]);
    for col in k..cur.len() - 1 {
        let next = 3 * u32::from(cur[col + 1]) + u32::from(near[col + 1]);
        let x0 = col * 2;
        if x0 < out_len {
            out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
        }
        if x0 + 1 < out_len {
            out[x0 + 1] = ((thiscolsum * 3 + next + 7) >> 4) as u8;
        }
        lastcolsum = thiscolsum;
        thiscolsum = next;
    }
    let x0 = (cur.len() - 1) * 2;
    if x0 < out_len {
        out[x0] = ((thiscolsum * 3 + lastcolsum + 8) >> 4) as u8;
    }
    if x0 + 1 < out_len {
        out[x0 + 1] = ((thiscolsum * 4 + 7) >> 4) as u8;
    }
}

/// Fancy vertical 1:2 upsample row (`(3 * cur[x] + near[x] + bias) >> 2`, `bias = 1 + u8::from(is_odd_row)`)
/// matching `libjpeg-turbo` `jdsample.c` (`h1v2_fancy_upsample`) using the highest detected [`SimdLevel`].
#[inline]
pub fn upsample_h1v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8], is_odd_row: bool) {
    upsample_h1v2_fancy_row_with_level(cur, near, out, is_odd_row, SimdLevel::detect());
}

/// Fancy vertical 1:2 upsample row using an explicit [`SimdLevel`].
pub fn upsample_h1v2_fancy_row_with_level(
    cur: &[u8],
    near: &[u8],
    out: &mut [u8],
    is_odd_row: bool,
    level: SimdLevel,
) {
    let n = cur.len().min(near.len()).min(out.len());
    if n == 0 {
        return;
    }
    let bias = 1 + u16::from(is_odd_row);
    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && n >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above and all slices are truncated to exact length `n >= 32`.
            unsafe { avx2_upsample_h1v2_fancy_row(&cur[..n], &near[..n], &mut out[..n], bias) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && n >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above and all slices are truncated to exact length `n >= 16`.
            unsafe { sse41_upsample_h1v2_fancy_row(&cur[..n], &near[..n], &mut out[..n], bias) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon && n >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: CPU feature `neon` is detected above and all slices are truncated to exact length `n >= 16`.
        unsafe { neon_upsample_h1v2_fancy_row(&cur[..n], &near[..n], &mut out[..n], bias) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_upsample_h1v2_fancy_row(&cur[..n], &near[..n], &mut out[..n], bias);
}

#[inline]
fn scalar_upsample_h1v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8], bias: u16) {
    let b = u32::from(bias);
    for i in 0..cur.len() {
        out[i] = ((3 * u32::from(cur[i]) + u32::from(near[i]) + b) >> 2) as u8;
    }
}

/// Fancy 1:2 vertical upsample row using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `near.len() >= cur.len()` and
/// `out.len() >= cur.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_upsample_h1v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8], bias: u16) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_packus_epi16,
        _mm256_set1_epi16, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_unpackhi_epi8,
        _mm256_unpacklo_epi8,
    };
    let weights = _mm256_set1_epi16((1i16 << 8) | 3);
    let bias_vec = _mm256_set1_epi16(bias as i16);
    let len = cur.len();
    let mut idx = 0usize;
    while idx + 32 <= len {
        // SAFETY: `idx + 32 <= len == cur.len()` guarantees 32 readable bytes at `cur[idx..]`.
        let cur_v = unsafe { _mm256_loadu_si256(cur.as_ptr().add(idx).cast::<__m256i>()) };
        // SAFETY: `near.len() >= len >= idx + 32` guarantees 32 readable bytes at `near[idx..]`.
        let near_v = unsafe { _mm256_loadu_si256(near.as_ptr().add(idx).cast::<__m256i>()) };
        let lo = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpacklo_epi8(cur_v, near_v), weights),
            bias_vec,
        ));
        let hi = _mm256_srli_epi16::<2>(_mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_unpackhi_epi8(cur_v, near_v), weights),
            bias_vec,
        ));
        // SAFETY: `out.len() >= len >= idx + 32` guarantees 32 writable bytes at `out[idx..]` and `out` is uniquely borrowed.
        unsafe {
            _mm256_storeu_si256(
                out.as_mut_ptr().add(idx).cast::<__m256i>(),
                _mm256_packus_epi16(lo, hi),
            );
        }
        idx += 32;
    }
    scalar_upsample_h1v2_fancy_row(&cur[idx..], &near[idx..], &mut out[idx..], bias);
}

/// Fancy 1:2 vertical upsample row using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `near.len() >= cur.len()`
/// and `out.len() >= cur.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_upsample_h1v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8], bias: u16) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_maddubs_epi16, _mm_packus_epi16,
        _mm_set1_epi16, _mm_srli_epi16, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };
    let weights = _mm_set1_epi16((1i16 << 8) | 3);
    let bias_vec = _mm_set1_epi16(bias as i16);
    let len = cur.len();
    let mut idx = 0usize;
    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len == cur.len()` guarantees 16 readable bytes at `cur[idx..]`.
        let cur_v = unsafe { _mm_loadu_si128(cur.as_ptr().add(idx).cast::<__m128i>()) };
        // SAFETY: `near.len() >= len >= idx + 16` guarantees 16 readable bytes at `near[idx..]`.
        let near_v = unsafe { _mm_loadu_si128(near.as_ptr().add(idx).cast::<__m128i>()) };
        let lo = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpacklo_epi8(cur_v, near_v), weights),
            bias_vec,
        ));
        let hi = _mm_srli_epi16::<2>(_mm_add_epi16(
            _mm_maddubs_epi16(_mm_unpackhi_epi8(cur_v, near_v), weights),
            bias_vec,
        ));
        // SAFETY: `out.len() >= len >= idx + 16` guarantees 16 writable bytes at `out[idx..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(idx).cast::<__m128i>(),
                _mm_packus_epi16(lo, hi),
            );
        }
        idx += 16;
    }
    scalar_upsample_h1v2_fancy_row(&cur[idx..], &near[idx..], &mut out[idx..], bias);
}

/// Fancy 1:2 vertical upsample row using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `near.len() >= cur.len()` and
/// `out.len() >= cur.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_upsample_h1v2_fancy_row(cur: &[u8], near: &[u8], out: &mut [u8], bias: u16) {
    use core::arch::aarch64::{
        vaddq_u16, vcombine_u8, vdup_n_u8, vdupq_n_u16, vget_high_u8, vget_low_u8, vld1q_u8,
        vmlal_u8, vmovl_u8, vmovn_u16, vshrq_n_u16, vst1q_u8,
    };
    let three = vdup_n_u8(3);
    let bias_vec = vdupq_n_u16(bias);
    let len = cur.len();
    let mut idx = 0usize;
    while idx + 16 <= len {
        // SAFETY: `idx + 16 <= len == cur.len()` guarantees 16 readable bytes at `cur[idx..]`.
        let cur_v = unsafe { vld1q_u8(cur.as_ptr().add(idx)) };
        // SAFETY: `near.len() >= len >= idx + 16` guarantees 16 readable bytes at `near[idx..]`.
        let near_v = unsafe { vld1q_u8(near.as_ptr().add(idx)) };
        let lo = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_low_u8(near_v)), vget_low_u8(cur_v), three),
            bias_vec,
        ));
        let hi = vshrq_n_u16::<2>(vaddq_u16(
            vmlal_u8(vmovl_u8(vget_high_u8(near_v)), vget_high_u8(cur_v), three),
            bias_vec,
        ));
        // SAFETY: `out.len() >= len >= idx + 16` guarantees 16 writable bytes at `out[idx..]` and `out` is uniquely borrowed.
        unsafe {
            vst1q_u8(
                out.as_mut_ptr().add(idx),
                vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)),
            );
        }
        idx += 16;
    }
    scalar_upsample_h1v2_fancy_row(&cur[idx..], &near[idx..], &mut out[idx..], bias);
}

/// Box 2:1 horizontal downsample row matching `libjpeg-turbo` `jcsample.c` (`h2v1_downsample`:
/// `(a + b + (col & 1)) >> 1`) using the highest detected [`SimdLevel`].
#[inline]
pub fn downsample_h2v1_box_row(inp: &[u8], out: &mut [u8]) {
    downsample_h2v1_box_row_with_level(inp, out, SimdLevel::detect());
}

/// Box 2:1 horizontal downsample row using an explicit [`SimdLevel`].
pub fn downsample_h2v1_box_row_with_level(inp: &[u8], out: &mut [u8], level: SimdLevel) {
    if inp.is_empty() || out.is_empty() {
        return;
    }
    let out_len = out.len().min(inp.len().div_ceil(2));
    let full_pairs = (inp.len() / 2).min(out_len);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && full_pairs >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above and `16 <= full_pairs <= (inp.len() / 2).min(out_len)`.
            unsafe { avx2_downsample_h2v1_box_row(inp, &mut out[..out_len], full_pairs) };
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && full_pairs >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above and `8 <= full_pairs <= (inp.len() / 2).min(out_len)`.
            unsafe { sse41_downsample_h2v1_box_row(inp, &mut out[..out_len], full_pairs) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && full_pairs >= 8
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: CPU feature `neon` is detected above and `8 <= full_pairs <= (inp.len() / 2).min(out_len)`.
        unsafe { neon_downsample_h2v1_box_row(inp, &mut out[..out_len], full_pairs) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_downsample_h2v1_box_row(inp, &mut out[..out_len], full_pairs, 0);
}

#[inline]
fn scalar_downsample_h2v1_box_row(inp: &[u8], out: &mut [u8], full_pairs: usize, start_col: usize) {
    for c in start_col..full_pairs {
        let a = u32::from(inp[c * 2]);
        let b = u32::from(inp[c * 2 + 1]);
        out[c] = ((a + b + (c as u32 & 1)) >> 1) as u8;
    }
    if full_pairs < out.len() {
        out[full_pairs] = inp[inp.len() - 1];
    }
}

/// Box 2:1 horizontal downsample row using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `full_pairs <= inp.len() / 2` and
/// `full_pairs <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_downsample_h2v1_box_row(inp: &[u8], out: &mut [u8], full_pairs: usize) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_storeu_si128, _mm256_add_epi16, _mm256_castsi256_si128,
        _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_srli_epi16,
    };
    let ones = _mm256_set1_epi16(0x0101);
    let bias = _mm256_set1_epi32(0x0001_0000); // alternating [0, 1, 0, 1, ...]
    let mut c = 0usize;
    while c + 16 <= full_pairs {
        // SAFETY: `c + 16 <= full_pairs <= inp.len() / 2` guarantees `c * 2 + 32 <= inp.len()` readable bytes.
        let v = unsafe { _mm256_loadu_si256(inp.as_ptr().add(c * 2).cast::<__m256i>()) };
        let sums = _mm256_maddubs_epi16(v, ones); // 16 x u16 pair sums
        let avg = _mm256_srli_epi16::<1>(_mm256_add_epi16(sums, bias));
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(avg, avg));
        // SAFETY: `c + 16 <= full_pairs <= out.len()` guarantees 16 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(c).cast::<__m128i>(),
                _mm256_castsi256_si128(p),
            );
        }
        c += 16;
    }
    scalar_downsample_h2v1_box_row(inp, out, full_pairs, c);
}

/// Box 2:1 horizontal downsample row using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that
/// `full_pairs <= inp.len() / 2` and `full_pairs <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_downsample_h2v1_box_row(inp: &[u8], out: &mut [u8], full_pairs: usize) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_maddubs_epi16, _mm_packus_epi16,
        _mm_set1_epi16, _mm_set1_epi32, _mm_srli_epi16, _mm_storel_epi64,
    };
    let ones = _mm_set1_epi16(0x0101);
    let bias = _mm_set1_epi32(0x0001_0000);
    let mut c = 0usize;
    while c + 8 <= full_pairs {
        // SAFETY: `c + 8 <= full_pairs <= inp.len() / 2` guarantees `c * 2 + 16 <= inp.len()` readable bytes.
        let v = unsafe { _mm_loadu_si128(inp.as_ptr().add(c * 2).cast::<__m128i>()) };
        let sums = _mm_maddubs_epi16(v, ones);
        let avg = _mm_srli_epi16::<1>(_mm_add_epi16(sums, bias));
        // SAFETY: `c + 8 <= full_pairs <= out.len()` guarantees 8 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storel_epi64(
                out.as_mut_ptr().add(c).cast::<__m128i>(),
                _mm_packus_epi16(avg, avg),
            );
        }
        c += 8;
    }
    scalar_downsample_h2v1_box_row(inp, out, full_pairs, c);
}

/// Box 2:1 horizontal downsample row using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `full_pairs <= inp.len() / 2` and
/// `full_pairs <= out.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_downsample_h2v1_box_row(inp: &[u8], out: &mut [u8], full_pairs: usize) {
    use core::arch::aarch64::{vaddq_u16, vld2_u8, vmovl_u8, vmovn_u16, vshrq_n_u16, vst1_u8};
    let bias_arr = [0u16, 1, 0, 1, 0, 1, 0, 1];
    // SAFETY: `bias_arr` is a `[u16; 8]` array (16 bytes), so loading 8 `u16`s is in bounds.
    let bias = unsafe { core::arch::aarch64::vld1q_u16(bias_arr.as_ptr()) };
    let mut c = 0usize;
    while c + 8 <= full_pairs {
        // SAFETY: `c + 8 <= full_pairs <= inp.len() / 2` guarantees `c * 2 + 16 <= inp.len()` readable bytes for `vld2_u8`.
        let p = unsafe { vld2_u8(inp.as_ptr().add(c * 2)) };
        let sum = vaddq_u16(vaddq_u16(vmovl_u8(p.0), vmovl_u8(p.1)), bias);
        // SAFETY: `c + 8 <= full_pairs <= out.len()` guarantees 8 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe { vst1_u8(out.as_mut_ptr().add(c), vmovn_u16(vshrq_n_u16::<1>(sum))) };
        c += 8;
    }
    scalar_downsample_h2v1_box_row(inp, out, full_pairs, c);
}

/// Box 2x2 downsample two rows matching `libjpeg-turbo` `jcsample.c` (`h2v2_downsample`:
/// `(r0[2c] + r0[2c+1] + r1[2c] + r1[2c+1] + 1 + (c & 1)) >> 2`) using the highest detected [`SimdLevel`].
#[inline]
pub fn downsample_h2v2_box_rows(row0: &[u8], row1: &[u8], out: &mut [u8]) {
    downsample_h2v2_box_rows_with_level(row0, row1, out, SimdLevel::detect());
}

/// Box 2x2 downsample two rows using an explicit [`SimdLevel`].
pub fn downsample_h2v2_box_rows_with_level(
    row0: &[u8],
    row1: &[u8],
    out: &mut [u8],
    level: SimdLevel,
) {
    let w = row0.len().min(row1.len());
    if w == 0 || out.is_empty() {
        return;
    }
    let out_len = out.len().min(w.div_ceil(2));
    let full_pairs = (w / 2).min(out_len);

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && full_pairs >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` is detected above, `row0/row1` are truncated to `w`, and `16 <= full_pairs <= (w / 2).min(out_len)`.
            unsafe {
                avx2_downsample_h2v2_box_rows(
                    &row0[..w],
                    &row1[..w],
                    &mut out[..out_len],
                    full_pairs,
                );
            }
            return;
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && full_pairs >= 8
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features `sse4.1` and `ssse3` are detected above, `row0/row1` are truncated to `w`, and `8 <= full_pairs <= (w / 2).min(out_len)`.
            unsafe {
                sse41_downsample_h2v2_box_rows(
                    &row0[..w],
                    &row1[..w],
                    &mut out[..out_len],
                    full_pairs,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && full_pairs >= 8
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: CPU feature `neon` is detected above, `row0/row1` are truncated to `w`, and `8 <= full_pairs <= (w / 2).min(out_len)`.
        unsafe {
            neon_downsample_h2v2_box_rows(&row0[..w], &row1[..w], &mut out[..out_len], full_pairs);
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    scalar_downsample_h2v2_box_rows(&row0[..w], &row1[..w], &mut out[..out_len], full_pairs, 0);
}

#[inline]
fn scalar_downsample_h2v2_box_rows(
    row0: &[u8],
    row1: &[u8],
    out: &mut [u8],
    full_pairs: usize,
    start_col: usize,
) {
    for c in start_col..full_pairs {
        let sum = u32::from(row0[c * 2])
            + u32::from(row0[c * 2 + 1])
            + u32::from(row1[c * 2])
            + u32::from(row1[c * 2 + 1]);
        out[c] = ((sum + 1 + (c as u32 & 1)) >> 2) as u8;
    }
    if full_pairs < out.len() {
        let last = row0.len() - 1;
        let sum = 2 * (u32::from(row0[last]) + u32::from(row1[last]));
        out[full_pairs] = ((sum + 1 + (full_pairs as u32 & 1)) >> 2) as u8;
    }
}

/// Box 2x2 downsample two rows using AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `avx2` and that `full_pairs <= row0.len() / 2`,
/// `full_pairs <= row1.len() / 2`, and `full_pairs <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_downsample_h2v2_box_rows(
    row0: &[u8],
    row1: &[u8],
    out: &mut [u8],
    full_pairs: usize,
) {
    use core::arch::x86_64::{
        __m128i, __m256i, _mm_storeu_si128, _mm256_add_epi16, _mm256_castsi256_si128,
        _mm256_loadu_si256, _mm256_maddubs_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_srli_epi16,
    };
    let ones = _mm256_set1_epi16(0x0101);
    let bias = _mm256_set1_epi32(0x0002_0001); // alternating [1, 2, 1, 2, ...]
    let mut c = 0usize;
    while c + 16 <= full_pairs {
        // SAFETY: `c + 16 <= full_pairs <= row0.len() / 2` guarantees `c * 2 + 32 <= row0.len()` readable bytes.
        let a = unsafe { _mm256_loadu_si256(row0.as_ptr().add(c * 2).cast::<__m256i>()) };
        // SAFETY: `c + 16 <= full_pairs <= row1.len() / 2` guarantees `c * 2 + 32 <= row1.len()` readable bytes.
        let b = unsafe { _mm256_loadu_si256(row1.as_ptr().add(c * 2).cast::<__m256i>()) };
        let s0 = _mm256_maddubs_epi16(a, ones);
        let s1 = _mm256_maddubs_epi16(b, ones);
        let avg = _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(s0, s1), bias));
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(avg, avg));
        // SAFETY: `c + 16 <= full_pairs <= out.len()` guarantees 16 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storeu_si128(
                out.as_mut_ptr().add(c).cast::<__m128i>(),
                _mm256_castsi256_si128(p),
            );
        }
        c += 16;
    }
    scalar_downsample_h2v2_box_rows(row0, row1, out, full_pairs, c);
}

/// Box 2x2 downsample two rows using SSE4.1 and SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `sse4.1` and `ssse3` and that `full_pairs <= row0.len() / 2`,
/// `full_pairs <= row1.len() / 2`, and `full_pairs <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_downsample_h2v2_box_rows(
    row0: &[u8],
    row1: &[u8],
    out: &mut [u8],
    full_pairs: usize,
) {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_loadu_si128, _mm_maddubs_epi16, _mm_packus_epi16,
        _mm_set1_epi16, _mm_set1_epi32, _mm_srli_epi16, _mm_storel_epi64,
    };
    let ones = _mm_set1_epi16(0x0101);
    let bias = _mm_set1_epi32(0x0002_0001);
    let mut c = 0usize;
    while c + 8 <= full_pairs {
        // SAFETY: `c + 8 <= full_pairs <= row0.len() / 2` guarantees `c * 2 + 16 <= row0.len()` readable bytes.
        let a = unsafe { _mm_loadu_si128(row0.as_ptr().add(c * 2).cast::<__m128i>()) };
        // SAFETY: `c + 8 <= full_pairs <= row1.len() / 2` guarantees `c * 2 + 16 <= row1.len()` readable bytes.
        let b = unsafe { _mm_loadu_si128(row1.as_ptr().add(c * 2).cast::<__m128i>()) };
        let sum = _mm_add_epi16(_mm_maddubs_epi16(a, ones), _mm_maddubs_epi16(b, ones));
        let avg = _mm_srli_epi16::<2>(_mm_add_epi16(sum, bias));
        // SAFETY: `c + 8 <= full_pairs <= out.len()` guarantees 8 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe {
            _mm_storel_epi64(
                out.as_mut_ptr().add(c).cast::<__m128i>(),
                _mm_packus_epi16(avg, avg),
            );
        }
        c += 8;
    }
    scalar_downsample_h2v2_box_rows(row0, row1, out, full_pairs, c);
}

/// Box 2x2 downsample two rows using aarch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports `neon` and that `full_pairs <= row0.len() / 2`,
/// `full_pairs <= row1.len() / 2`, and `full_pairs <= out.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_downsample_h2v2_box_rows(
    row0: &[u8],
    row1: &[u8],
    out: &mut [u8],
    full_pairs: usize,
) {
    use core::arch::aarch64::{vaddq_u16, vld2_u8, vmovl_u8, vmovn_u16, vshrq_n_u16, vst1_u8};
    let bias_arr = [1u16, 2, 1, 2, 1, 2, 1, 2];
    // SAFETY: `bias_arr` is a `[u16; 8]` array (16 bytes), so loading 8 `u16`s is in bounds.
    let bias = unsafe { core::arch::aarch64::vld1q_u16(bias_arr.as_ptr()) };
    let mut c = 0usize;
    while c + 8 <= full_pairs {
        // SAFETY: `c + 8 <= full_pairs <= row0.len() / 2` guarantees `c * 2 + 16 <= row0.len()` readable bytes for `vld2_u8`.
        let a = unsafe { vld2_u8(row0.as_ptr().add(c * 2)) };
        // SAFETY: `c + 8 <= full_pairs <= row1.len() / 2` guarantees `c * 2 + 16 <= row1.len()` readable bytes for `vld2_u8`.
        let b = unsafe { vld2_u8(row1.as_ptr().add(c * 2)) };
        let s0 = vaddq_u16(vmovl_u8(a.0), vmovl_u8(a.1));
        let s1 = vaddq_u16(vmovl_u8(b.0), vmovl_u8(b.1));
        let avg = vshrq_n_u16::<2>(vaddq_u16(vaddq_u16(s0, s1), bias));
        // SAFETY: `c + 8 <= full_pairs <= out.len()` guarantees 8 writable bytes at `out[c..]` and `out` is uniquely borrowed.
        unsafe { vst1_u8(out.as_mut_ptr().add(c), vmovn_u16(avg)) };
        c += 8;
    }
    scalar_downsample_h2v2_box_rows(row0, row1, out, full_pairs, c);
}
