// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration and parity tests for `tiff-simd` scalar and vector kernels across all supported tiers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use tiff_simd::SimdLevel;
use tiff_simd::checksum::{
    adler32, adler32_with_level, crc32_ieee, crc32_ieee_with_level, crc64_ecma182,
    crc64_ecma182_with_level,
};
use tiff_simd::color::{
    YCbCrTable, rgb_to_ycbcr_row, rgb_to_ycbcr_row_with_level, rgba_to_ycbcr_row,
    ycbcr_to_rgba_row, ycbcr_to_rgba_row_with_table,
};
use tiff_simd::jpeg_simd::{
    FastQuantTable, compute_quant_reciprocals, downsample_h2v1_box_row,
    downsample_h2v1_box_row_with_level, downsample_h2v2_box_rows,
    downsample_h2v2_box_rows_with_level, fdct8x8_quant_u8, fdct8x8_quant_u8_strided,
    fdct8x8_quant_u8_strided_with_level, fdct8x8_quant_u8_with_level, fdct8x8_quant_u12,
    fdct8x8_quant_u12_with_level, idct8x8_u8, idct8x8_u8_with_level, idct8x8_u12,
    idct8x8_u12_with_level, jpeg_rgb_to_ycbcr_planar, jpeg_rgb_to_ycbcr_planar_with_level,
    jpeg_ycbcr_to_rgb_planar, jpeg_ycbcr_to_rgb_planar_with_level, quantize_row,
    quantize_row_with_level, upsample_h1v2_fancy_row, upsample_h1v2_fancy_row_with_level,
    upsample_h2v1_fancy_row, upsample_h2v1_fancy_row_with_level, upsample_h2v2_fancy_row,
    upsample_h2v2_fancy_row_with_level,
};
use tiff_simd::predictor::{
    decode_fp_predictor, decode_fp_predictor_with_level, decode_horizontal_u8,
    decode_horizontal_u8_with_level, decode_horizontal_u16, decode_horizontal_u16_with_level,
    decode_horizontal_u32, decode_horizontal_u32_with_level, encode_fp_predictor,
    encode_fp_predictor_with_level, encode_horizontal_u8, encode_horizontal_u8_with_level,
    encode_horizontal_u16, encode_horizontal_u16_with_level, encode_horizontal_u32,
    encode_horizontal_u32_with_level,
};
use tiff_simd::swab::{
    bit_rev_table, reverse_bits, reverse_bits_with_level, swab_triples, swab_u16,
    swab_u16_with_level, swab_u32, swab_u32_with_level, swab_u64, swab_u64_with_level,
};
use tiff_simd::webp_simd::{
    vp8_fdct4x4, vp8_fdct4x4_with_level, vp8_idct4x4_add, vp8_idct4x4_add_with_level, vp8_lpf_mbh,
    vp8_lpf_mbh_with_level, vp8_lpf_mbv, vp8_lpf_mbv_with_level, vp8_lpf_simple_h,
    vp8_lpf_simple_h_with_level, vp8_lpf_simple_v, vp8_lpf_simple_v_with_level, vp8_lpf_subh,
    vp8_lpf_subh_with_level, vp8_lpf_subv, vp8_lpf_subv_with_level, vp8_sad4x4,
    vp8_sad4x4_with_level, vp8_sad16x16, vp8_sad16x16_with_level, vp8_sse4x4,
    vp8_sse4x4_with_level, vp8_sse16x16, vp8_sse16x16_with_level, vp8_upsample_row_420_to_rgb,
    vp8_upsample_row_420_to_rgb_with_level, vp8_upsample_row_420_to_rgba,
    vp8_upsample_row_420_to_rgba_with_level, vp8_yuv_to_rgb_planar,
    vp8_yuv_to_rgb_planar_with_level, vp8_yuv_to_rgba_planar, vp8_yuv_to_rgba_planar_with_level,
};
use tiff_simd::{
    dispatch_fast, dispatch_fast_ctx, dispatch_fast_ctx_with_level, dispatch_fast_with_level,
};

#[test]
fn test_simd_detection_and_swab_parity() {
    assert_eq!(SimdLevel::select(true, true, false), SimdLevel::Avx2);
    assert_eq!(SimdLevel::select(false, true, false), SimdLevel::Sse41);
    assert_eq!(SimdLevel::select(false, false, true), SimdLevel::Neon);
    assert_eq!(SimdLevel::select(false, false, false), SimdLevel::Scalar);

    let detected = SimdLevel::detect();
    assert!(detected.is_supported());
    // Call `detect()` again to verify AtomicU8 cached fast path.
    assert_eq!(SimdLevel::detect(), detected);
    assert!(SimdLevel::Scalar.is_supported());
    #[cfg(target_arch = "x86_64")]
    {
        assert!(!SimdLevel::Neon.is_supported());
        assert!(SimdLevel::Sse41.is_supported());
        assert_eq!(
            SimdLevel::Avx2.is_supported(),
            std::is_x86_feature_detected!("avx2")
        );
    }

    let rev_tbl = bit_rev_table(true);
    let id_tbl = bit_rev_table(false);
    assert_eq!(rev_tbl[0x80], 0x01);
    assert_eq!(id_tbl[0x80], 0x80);

    for len in [
        0usize, 1, 7, 15, 16, 31, 32, 33, 127, 259, 4096, 4097, 4098, 4099,
    ] {
        let orig_bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 3) as u8).collect();
        for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
            let mut buf = orig_bytes.clone();
            reverse_bits_with_level(&mut buf, level);
            let mut rt = buf.clone();
            reverse_bits(&mut rt);
            assert_eq!(rt, orig_bytes);
            if level != SimdLevel::Scalar {
                let mut sc = orig_bytes.clone();
                reverse_bits_with_level(&mut sc, SimdLevel::Scalar);
                assert_eq!(buf, sc);
            }
        }

        let orig_u16: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(0x0103)).collect();
        for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
            let mut v16 = orig_u16.clone();
            swab_u16_with_level(&mut v16, level);
            let mut s16 = orig_u16.clone();
            swab_u16_with_level(&mut s16, SimdLevel::Scalar);
            assert_eq!(v16, s16);
            swab_u16(&mut v16);
            assert_eq!(v16, orig_u16);
        }

        let orig_u32: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(0x0102_0305))
            .collect();
        for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
            let mut v32 = orig_u32.clone();
            swab_u32_with_level(&mut v32, level);
            let mut s32 = orig_u32.clone();
            swab_u32_with_level(&mut s32, SimdLevel::Scalar);
            assert_eq!(v32, s32);
            swab_u32(&mut v32);
            assert_eq!(v32, orig_u32);
        }

        let orig_u64: Vec<u64> = (0..len)
            .map(|i| (i as u64).wrapping_mul(0x0102_0304_0506_0709))
            .collect();
        for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
            let mut v64 = orig_u64.clone();
            swab_u64_with_level(&mut v64, level);
            let mut s64 = orig_u64.clone();
            swab_u64_with_level(&mut s64, SimdLevel::Scalar);
            assert_eq!(v64, s64);
            swab_u64(&mut v64);
            assert_eq!(v64, orig_u64);
        }
    }

    let mut tri = vec![1, 2, 3, 4, 5, 6, 7];
    swab_triples(&mut tri);
    assert_eq!(tri, vec![3, 2, 1, 6, 5, 4, 7]);
}

#[test]
fn test_predictors_scalar_sse41_avx2_and_fp() {
    // Exercise aligned and unaligned remainders across strides 1..=5
    for stride in [1usize, 2, 3, 4, 5] {
        for len in [17usize, 75, 131] {
            let orig8: Vec<u8> = (0..len).map(|i| ((i * 19 + 5) & 0xFF) as u8).collect();
            let mut sc_enc8 = orig8.clone();
            encode_horizontal_u8_with_level(&mut sc_enc8, stride, SimdLevel::Scalar);
            for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
                let mut enc8 = orig8.clone();
                encode_horizontal_u8_with_level(&mut enc8, stride, level);
                assert_eq!(enc8, sc_enc8);
                decode_horizontal_u8_with_level(&mut enc8, stride, level);
                assert_eq!(enc8, orig8);
            }
            let mut rt8 = orig8.clone();
            encode_horizontal_u8(&mut rt8, stride);
            decode_horizontal_u8(&mut rt8, stride);
            assert_eq!(rt8, orig8);

            let orig16: Vec<u16> = (0..len / 2 + 7).map(|i| (i * 513) as u16).collect();
            let mut sc_enc16 = orig16.clone();
            encode_horizontal_u16_with_level(&mut sc_enc16, stride, SimdLevel::Scalar);
            for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
                let mut buf16 = orig16.clone();
                encode_horizontal_u16_with_level(&mut buf16, stride, level);
                assert_eq!(buf16, sc_enc16);
                decode_horizontal_u16_with_level(&mut buf16, stride, level);
                assert_eq!(buf16, orig16);
            }
            let mut rt16 = orig16.clone();
            encode_horizontal_u16(&mut rt16, stride);
            decode_horizontal_u16(&mut rt16, stride);
            assert_eq!(rt16, orig16);

            let orig32: Vec<u32> = (0..len / 4 + 5).map(|i| i as u32 * 0x0102_0304).collect();
            let mut sc_enc32 = orig32.clone();
            encode_horizontal_u32_with_level(&mut sc_enc32, stride, SimdLevel::Scalar);
            for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
                let mut buf32 = orig32.clone();
                encode_horizontal_u32_with_level(&mut buf32, stride, level);
                assert_eq!(buf32, sc_enc32);
                decode_horizontal_u32_with_level(&mut buf32, stride, level);
                assert_eq!(buf32, orig32);
            }
            let mut rt32 = orig32.clone();
            encode_horizontal_u32(&mut rt32, stride);
            decode_horizontal_u32(&mut rt32, stride);
            assert_eq!(rt32, orig32);
        }
    }

    // Edge cases: zero stride or short slice MUST leave buffers completely unchanged
    let mut short = vec![9u8, 8];
    encode_horizontal_u8(&mut short, 0);
    assert_eq!(short, [9, 8]);
    decode_horizontal_u8(&mut short, 0);
    assert_eq!(short, [9, 8]);
    let mut s16 = vec![123u16];
    encode_horizontal_u16(&mut s16, 2);
    assert_eq!(s16, [123]);
    decode_horizontal_u16(&mut s16, 2);
    assert_eq!(s16, [123]);
    let mut s32 = vec![456u32];
    encode_horizontal_u32(&mut s32, 2);
    assert_eq!(s32, [456]);
    decode_horizontal_u32(&mut s32, 2);
    assert_eq!(s32, [456]);

    // Floating-point predictor: widths {2,3,4,8}, spp {1,3,4}, LE & BE, Scalar vs Sse41 vs Avx2
    for width in [2usize, 3, 4, 8] {
        for spp in [1usize, 3, 4] {
            for host_le in [true, false] {
                let samples = if width == 4 { 37 } else { 19 };
                let src: Vec<u8> = (0..(width * samples)).map(|i| (i * 11 + 1) as u8).collect();
                let mut enc_ref = vec![0u8; src.len()];
                encode_fp_predictor_with_level(
                    &src,
                    &mut enc_ref,
                    width,
                    spp,
                    host_le,
                    SimdLevel::Scalar,
                )
                .unwrap();

                for level in [SimdLevel::Scalar, SimdLevel::Sse41, SimdLevel::Avx2] {
                    let mut enc = vec![0u8; src.len()];
                    let mut out = vec![0u8; src.len()];
                    encode_fp_predictor_with_level(&src, &mut enc, width, spp, host_le, level)
                        .unwrap();
                    assert_eq!(enc, enc_ref);
                    decode_fp_predictor_with_level(&mut enc, &mut out, width, spp, host_le, level)
                        .unwrap();
                    assert_eq!(out, src);
                }
                let mut enc = vec![0u8; src.len()];
                let mut out = vec![0u8; src.len()];
                encode_fp_predictor(&src, &mut enc, width, spp, host_le).unwrap();
                decode_fp_predictor(&mut enc, &mut out, width, spp, host_le).unwrap();
                assert_eq!(out, src);
            }
        }
    }

    assert!(encode_fp_predictor(&[0; 4], &mut [0; 4], 1, 1, true).is_err());
    assert!(encode_fp_predictor(&[0; 4], &mut [0; 4], 4, 0, true).is_err());
    assert!(encode_fp_predictor(&[0; 4], &mut [0; 3], 4, 1, true).is_err());
    assert!(decode_fp_predictor(&mut [0; 4], &mut [0; 4], 9, 1, true).is_err());
    assert!(decode_fp_predictor(&mut [0; 4], &mut [0; 4], 4, 0, true).is_err());
    assert!(decode_fp_predictor(&mut [0; 5], &mut [0; 5], 4, 1, true).is_err());
}

fn crc32_bytewise_ref(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[test]
fn test_checksums_and_color_q16_exact() {
    assert_eq!(crc32_ieee(0, b"123456789"), 0xCBF4_3926);
    let long_crc: Vec<u8> = (0..1027).map(|i| (i * 13 + 5) as u8).collect();
    assert_eq!(crc32_ieee(0, &long_crc), crc32_bytewise_ref(0, &long_crc));
    assert_eq!(adler32(1, b"Wikipedia"), 0x11E6_0398);

    // Multi-block chunking (128B unroll + 5504/5536 block bounds + 32B/scalar tails) and unaligned offsets
    for len in [
        0usize, 1, 31, 32, 37, 127, 128, 129, 160, 255, 256, 5503, 5504, 5505, 5536, 5539, 11008,
        11040, 12013, 65537,
    ] {
        let big: Vec<u8> = (0..len + 31).map(|i| ((i * 73 + 9) & 0xFF) as u8).collect();
        for offset in [0usize, 1, 17, 31] {
            let slice = &big[offset..offset + len];
            for &init in &[0u32, 1, 0xFFF0_FFF0] {
                let s = adler32_with_level(init, slice, SimdLevel::Scalar);
                for level in LEVELS {
                    assert_eq!(
                        adler32_with_level(init, slice, level),
                        s,
                        "len={len} offset={offset} init={init:#x} level={level:?}"
                    );
                }
                if init == 1 {
                    assert_eq!(adler32(init, slice), s);
                }
            }
        }
    }
    // Worst-case 0xFF saturation check across 5504B + 128B/32B boundaries with maximal mod-65521 seed
    let max_bytes = vec![0xFFu8; 11045];
    let s_max = adler32_with_level(0xFFF0_FFF0, &max_bytes, SimdLevel::Scalar);
    for level in LEVELS {
        assert_eq!(adler32_with_level(0xFFF0_FFF0, &max_bytes, level), s_max);
    }

    // Verify LibTIFF-exact Q16 YCbCr -> RGBA including chroma, clamping, and tail pixels
    let ycbcr = [
        16u8, 128, 128, // neutral 16
        235, 128, 128, // neutral 235
        128, 200, 90, // chroma test from S0-T06-COV-001
        0, 2, 104, // exact C parity case (0, 2, 104) -> (0, 60, 0)
        0, 7, 145, // exact C parity case (0, 7, 145) -> (24, 29, 0)
    ];
    let mut rgba = [0u8; 20];
    ycbcr_to_rgba_row(&ycbcr, &mut rgba).unwrap();
    assert_eq!(&rgba[0..4], &[16, 16, 16, 255]);
    assert_eq!(&rgba[4..8], &[235, 235, 235, 255]);
    assert_eq!(&rgba[8..12], &[75, 130, 255, 255]);
    assert_eq!(&rgba[12..16], &[0, 60, 0, 255]);
    assert_eq!(&rgba[16..20], &[24, 29, 0, 255]);

    assert!(ycbcr_to_rgba_row(&[1, 2], &mut rgba).is_err());
    assert!(ycbcr_to_rgba_row(&[16, 128, 128], &mut [0; 3]).is_err());

    // Custom YCbCrTable with degenerate/fractional/extreme tag floats (zero i32 overflow)
    let custom = YCbCrTable::from_luma_and_ref(
        [0.2126, 0.0, 0.0722],
        [16.0, 16.0, 128.0, 240.0, 128.0, 240.0],
    );
    assert_eq!(custom.cr_r_tab()[128], 0);
    assert_eq!(custom.cb_b_tab()[128], 0);
    assert_eq!(custom.cr_g_tab()[128], 0);
    assert_eq!(custom.cb_g_tab()[128], 32768);
    assert_eq!(custom.y_tab()[16], 0);
    let mut c_out = [0u8; 4];
    ycbcr_to_rgba_row_with_table(&[16, 128, 128], &mut c_out, &custom, SimdLevel::Scalar).unwrap();
    assert_eq!(c_out, [0, 0, 0, 255]);

    for (luma, rbw) in [
        (
            [0.299, 0.587, 0.114],
            [0.0, 255.0, 127.5, 255.0, 127.5, 255.0],
        ),
        (
            [0.299, 0.587, 0.114],
            [0.0, 255.0, 128.0, 128.001, 128.0, 128.001],
        ),
        (
            [1.2, 0.587, 0.114],
            [0.0, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
        ([1.2, 0.0, 0.114], [0.0, 255.0, 128.0, 255.0, 128.0, 255.0]),
        (
            [0.299, 0.587, 0.114],
            [-3e9, 255.0, 128.0, 255.0, 128.0, 255.0],
        ),
        (
            [0.299, 0.587, 0.114],
            [0.0, 1e-7, 128.0, 255.0, 128.0, 255.0],
        ),
    ] {
        let adv = YCbCrTable::from_luma_and_ref(luma, rbw);
        let mut buf = [0u8; 20];
        ycbcr_to_rgba_row_with_table(&ycbcr, &mut buf, &adv, SimdLevel::Scalar).unwrap();
    }

    // RGB -> YCbCr & RGBA -> YCbCr round-trip + error paths
    let rgb_in = [0u8, 0, 0, 255, 255, 255, 200, 100, 50, 10, 240, 120];
    let mut ycc = [0u8; 12];
    rgb_to_ycbcr_row(&rgb_in, &mut ycc).unwrap();
    assert_eq!(&ycc[0..3], &[0, 128, 128]);
    assert_eq!(&ycc[3..6], &[255, 128, 128]);
    let mut rt_rgba = [0u8; 16];
    ycbcr_to_rgba_row(&ycc, &mut rt_rgba).unwrap();
    for (p, chunk) in rt_rgba.chunks_exact(4).enumerate() {
        assert!((i16::from(chunk[0]) - i16::from(rgb_in[p * 3])).abs() <= 1);
        assert!((i16::from(chunk[1]) - i16::from(rgb_in[p * 3 + 1])).abs() <= 1);
        assert!((i16::from(chunk[2]) - i16::from(rgb_in[p * 3 + 2])).abs() <= 1);
    }

    let rgba_in = [200u8, 100, 50, 99, 10, 240, 120, 42];
    let mut ycc2 = [0u8; 6];
    rgba_to_ycbcr_row(&rgba_in, &mut ycc2).unwrap();
    assert_eq!(&ycc2, &ycc[6..12]);
    let mut ycc3 = [0u8; 12];
    rgb_to_ycbcr_row_with_level(&rgb_in, &mut ycc3, SimdLevel::Scalar).unwrap();
    assert_eq!(ycc3, ycc);

    assert!(rgb_to_ycbcr_row(&[1, 2], &mut [0; 2]).is_err());
    assert!(rgb_to_ycbcr_row(&[1, 2, 3], &mut [0; 6]).is_err());
    assert!(rgba_to_ycbcr_row(&[1, 2, 3], &mut [0; 3]).is_err());
    assert!(rgba_to_ycbcr_row(&[1, 2, 3, 4], &mut [0; 4]).is_err());
}

const LEVELS: [SimdLevel; 4] = [
    SimdLevel::Scalar,
    SimdLevel::Sse41,
    SimdLevel::Avx2,
    SimdLevel::Neon,
];

const ZIGZAG_TO_NAT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[test]
fn test_jpeg_idct_u8_u12_parity_and_safety() {
    // Bad strides and short buffers must no-op safely.
    let mut bad_u8 = [0xAAu8; 64];
    idct8x8_u8(&[0; 64], &[1; 64], &mut bad_u8, 7);
    idct8x8_u8(&[0; 64], &[1; 64], &mut bad_u8[..63], 8);
    assert!(bad_u8.iter().all(|&b| b == 0xAA));

    let mut bad_u16 = [0xBEEFu16; 64];
    idct8x8_u12(&[0; 64], &[1; 64], &mut bad_u16, 7);
    idct8x8_u12(&[0; 64], &[1; 64], &mut bad_u16[..63], 8);
    assert!(bad_u16.iter().all(|&v| v == 0xBEEF));

    let mut q_std = [16u16; 64];
    for (i, slot) in q_std.iter_mut().enumerate() {
        *slot = ((i % 19) + 1) as u16;
    }

    // DC-only, AC rich, and adversarial clamping cases (`SAFE-S1T05-004`).
    let mut dc_only = [0i32; 64];
    dc_only[0] = 32;
    let mut ac_coeffs = [0i32; 64];
    for (i, slot) in ac_coeffs.iter_mut().enumerate() {
        *slot = (((i as i32 * 73) % 211) - 105) * if i & 1 == 0 { 1 } else { -1 };
    }
    let mut adv_coeffs = [0i32; 64];
    for (i, slot) in adv_coeffs.iter_mut().enumerate() {
        *slot = match i % 4 {
            0 => i32::MAX,
            1 => i32::MIN,
            2 => 16384,
            _ => -16384,
        };
    }
    let adv_quant = [u16::MAX; 64];

    for (coeffs, quant) in [
        (&dc_only, &q_std),
        (&ac_coeffs, &q_std),
        (&adv_coeffs, &adv_quant),
    ] {
        let mut expected_u8 = [0u8; 8 * 12];
        idct8x8_u8_with_level(coeffs, quant, &mut expected_u8, 12, SimdLevel::Scalar);
        for level in LEVELS {
            let mut got = [0u8; 8 * 12];
            idct8x8_u8_with_level(coeffs, quant, &mut got, 12, level);
            assert_eq!(got, expected_u8, "idct8x8_u8 mismatch at {level:?}");
        }
        let mut detected_u8 = [0u8; 8 * 12];
        idct8x8_u8(coeffs, quant, &mut detected_u8, 12);
        assert_eq!(detected_u8, expected_u8);

        let mut expected_u12 = [0u16; 8 * 10];
        idct8x8_u12_with_level(coeffs, quant, &mut expected_u12, 10, SimdLevel::Scalar);
        assert!(expected_u12.iter().all(|&v| v <= 4095));
        for level in LEVELS {
            let mut got = [0u16; 8 * 10];
            idct8x8_u12_with_level(coeffs, quant, &mut got, 10, level);
            assert_eq!(got, expected_u12, "idct8x8_u12 mismatch at {level:?}");
        }
        let mut detected_u12 = [0u16; 8 * 10];
        idct8x8_u12(coeffs, quant, &mut detected_u12, 10);
        assert_eq!(detected_u12, expected_u12);
    }

    // Check DC center +2048 for 12-bit and +128 for 8-bit.
    let mut zero_u8 = [0u8; 64];
    idct8x8_u8(&[0; 64], &[1; 64], &mut zero_u8, 8);
    assert!(zero_u8.iter().all(|&v| v == 128));
    let mut zero_u12 = [0u16; 64];
    idct8x8_u12(&[0; 64], &[1; 64], &mut zero_u12, 8);
    assert!(zero_u12.iter().all(|&v| v == 2048));
}

#[test]
fn test_jpeg_quant_reciprocals_exhaustive_and_fdct_parity() {
    let ref_div = |coef: i32, q: i32| -> i16 {
        if coef >= 0 {
            ((coef + q / 2) / q) as i16
        } else {
            (-((-coef + q / 2) / q)) as i16
        }
    };

    // Exercise 0 -> 1 sanitization and full coefficient sweeps on key divisors.
    let mut q_tbl = [1u16; 64];
    q_tbl[0] = 0;
    let fqt = FastQuantTable::new(&q_tbl);
    assert_eq!(fqt.quant_values()[0], 1);
    let _ = (fqt.reciprocals(), fqt.corrections(), fqt.shifts());

    for &q in &[
        1u16, 2, 3, 4, 5, 7, 16, 17, 127, 255, 512, 1023, 32767, 65535,
    ] {
        let qt = FastQuantTable::new(&[q; 64]);
        let all_coeffs: Vec<i16> = (-32768i32..=32767i32).map(|v| v as i16).collect();
        let expected: Vec<i16> = all_coeffs
            .iter()
            .map(|&c| ref_div(i32::from(c), i32::from(q)))
            .collect();
        for chunk in [0usize, 1, 3, 4, 7, 8, 15, 16, 63] {
            let mut recips = vec![qt.reciprocals()[0]; chunk];
            let mut corrs = vec![qt.corrections()[0]; chunk];
            let mut shifts = vec![qt.shifts()[0]; chunk];
            if chunk > 0 {
                recips[chunk - 1] = qt.reciprocals()[0];
                corrs[chunk - 1] = qt.corrections()[0];
                shifts[chunk - 1] = qt.shifts()[0];
            }
            for level in LEVELS {
                let mut out = vec![0i16; chunk];
                quantize_row_with_level(
                    &all_coeffs[..chunk],
                    &recips,
                    &corrs,
                    &shifts,
                    &mut out,
                    level,
                );
                assert_eq!(out, expected[..chunk], "q={q} len={chunk} level={level:?}");
            }
        }
        // Full 65536 sweep across Scalar, Sse41, Avx2.
        let recips = vec![qt.reciprocals()[0]; all_coeffs.len()];
        let corrs = vec![qt.corrections()[0]; all_coeffs.len()];
        let shifts = vec![qt.shifts()[0]; all_coeffs.len()];
        let mut out_det = vec![0i16; all_coeffs.len()];
        quantize_row(&all_coeffs, &recips, &corrs, &shifts, &mut out_det);
        assert_eq!(out_det, expected, "exhaustive q={q} detected");
        for level in LEVELS {
            let mut out = vec![0i16; all_coeffs.len()];
            quantize_row_with_level(&all_coeffs, &recips, &corrs, &shifts, &mut out, level);
            assert_eq!(out, expected, "exhaustive q={q} level={level:?}");
        }
    }

    // Sweep q = 1..=257 with diverse boundary coefficients.
    let (r_map, c_map, s_map) =
        compute_quant_reciprocals(&core::array::from_fn(|i| (i + 1) as u16));
    assert_eq!(r_map.len(), 64);
    assert_eq!(c_map.len(), 64);
    assert_eq!(s_map.len(), 64);
    for q_val in 1u16..=257 {
        let qt = FastQuantTable::new(&[q_val; 64]);
        let q = i32::from(q_val);
        let mut probe = Vec::new();
        for c in -2 * q - 3..=2 * q + 3 {
            probe.push(c as i16);
        }
        for c in [
            -32768i16, -32767, -16385, -16384, -1, 0, 1, 16383, 16384, 32766, 32767,
        ] {
            probe.push(c);
        }
        let recips = vec![qt.reciprocals()[0]; probe.len()];
        let corrs = vec![qt.corrections()[0]; probe.len()];
        let shifts = vec![qt.shifts()[0]; probe.len()];
        let mut out = vec![0i16; probe.len()];
        quantize_row(&probe, &recips, &corrs, &shifts, &mut out);
        for (idx, &c) in probe.iter().enumerate() {
            assert_eq!(out[idx], ref_div(i32::from(c), q), "q={q_val} c={c}");
        }
    }

    // SAFE-S1T05-R2-005: `shift >= 64` (including `64`, `128`, `255`) must return `0` without
    // debug panic or release wrap, and `shift == 32` / mixed shifts must match across all levels.
    let edge_coeffs: [i16; 64] = core::array::from_fn(|i| match i % 6 {
        0 => -32768,
        1 => 32767,
        2 => -16384,
        3 => 16384,
        4 => -1,
        _ => 1,
    });
    let large_recip = [u32::MAX / 2; 64];
    let nonzero_corr = [32767u16; 64];
    let mixed_shifts: [u8; 64] = core::array::from_fn(|i| {
        const PAT: [u8; 8] = [16, 17, 31, 32, 63, 64, 128, 255];
        PAT[i & 7]
    });
    for (shift_arr, recip_arr) in [
        (&[64u8; 64], &large_recip),
        (&[65u8; 64], &large_recip),
        (&[128u8; 64], &large_recip),
        (&[255u8; 64], &large_recip),
        (&[32u8; 64], &large_recip),
        (&[63u8; 64], &large_recip),
        (&[0u8; 64], &[100u32; 64]),
        (&mixed_shifts, &[1u32 << 30; 64]),
    ] {
        for &len in &[0usize, 1, 3, 4, 7, 8, 9, 16, 64] {
            let mut expected = vec![0i16; len];
            quantize_row_with_level(
                &edge_coeffs[..len],
                &recip_arr[..len],
                &nonzero_corr[..len],
                &shift_arr[..len],
                &mut expected,
                SimdLevel::Scalar,
            );
            if shift_arr[0] >= 64 && shift_arr.iter().all(|&s| s == shift_arr[0]) {
                assert!(expected.iter().all(|&v| v == 0));
            }
            for level in LEVELS {
                let mut out = vec![99i16; len];
                quantize_row_with_level(
                    &edge_coeffs[..len],
                    &recip_arr[..len],
                    &nonzero_corr[..len],
                    &shift_arr[..len],
                    &mut out,
                    level,
                );
                assert_eq!(
                    out, expected,
                    "shift0={} len={len} level={level:?}",
                    shift_arr[0]
                );
            }
        }
    }

    // FDCT 8-bit & 12-bit parity + bad stride guard + u12 large amplitude fallback.
    let q_u8 = FastQuantTable::new(&core::array::from_fn(|i| (i as u16 % 15) + 1));
    let mut bad_zz = [999i16; 64];
    fdct8x8_quant_u8_strided(&[100u8; 63], 8, &q_u8, &mut bad_zz, &ZIGZAG_TO_NAT);
    assert!(bad_zz.iter().all(|&v| v == 999));

    let samples_u8: [u8; 64] = core::array::from_fn(|i| ((i * 29 + 17) & 0xFF) as u8);
    let mut strided_plane = [0u8; 8 * 11];
    for r in 0..8 {
        strided_plane[r * 11..r * 11 + 8].copy_from_slice(&samples_u8[r * 8..r * 8 + 8]);
    }
    let mut exp_u8 = [0i16; 64];
    fdct8x8_quant_u8_with_level(
        &samples_u8,
        &q_u8,
        &mut exp_u8,
        &ZIGZAG_TO_NAT,
        SimdLevel::Scalar,
    );
    for level in LEVELS {
        let mut got = [0i16; 64];
        fdct8x8_quant_u8_with_level(&samples_u8, &q_u8, &mut got, &ZIGZAG_TO_NAT, level);
        assert_eq!(got, exp_u8, "fdct u8 {level:?}");
        let mut got_s = [0i16; 64];
        fdct8x8_quant_u8_strided_with_level(
            &strided_plane,
            11,
            &q_u8,
            &mut got_s,
            &ZIGZAG_TO_NAT,
            level,
        );
        assert_eq!(got_s, exp_u8, "fdct u8 strided {level:?}");
    }
    let mut det_u8 = [0i16; 64];
    fdct8x8_quant_u8(&samples_u8, &q_u8, &mut det_u8, &ZIGZAG_TO_NAT);
    assert_eq!(det_u8, exp_u8);
    let mut det_s = [0i16; 64];
    fdct8x8_quant_u8_strided(&strided_plane, 11, &q_u8, &mut det_s, &ZIGZAG_TO_NAT);
    assert_eq!(det_s, exp_u8);

    // 12-bit FDCT including typical [0..4095], huge positive, and huge negative (< -32767) paths.
    let samples_u12_norm: [u16; 64] = core::array::from_fn(|i| ((i * 251 + 19) & 0xFFF) as u16);
    let samples_u12_huge: [u16; 64] = core::array::from_fn(|i| if i & 1 == 0 { 60000 } else { 0 });
    let samples_u12_neg: [u16; 64] = core::array::from_fn(|i| if i < 32 { 0 } else { 65535 });
    let q_u12 = FastQuantTable::new(&core::array::from_fn(|i| {
        if i == 0 { 1 } else { (i as u16 % 7) + 1 }
    }));
    for samples_u12 in [&samples_u12_norm, &samples_u12_huge, &samples_u12_neg] {
        let mut exp_u12 = [0i16; 64];
        fdct8x8_quant_u12_with_level(
            samples_u12,
            &q_u12,
            &mut exp_u12,
            &ZIGZAG_TO_NAT,
            SimdLevel::Scalar,
        );
        for level in LEVELS {
            let mut got = [0i16; 64];
            fdct8x8_quant_u12_with_level(samples_u12, &q_u12, &mut got, &ZIGZAG_TO_NAT, level);
            assert_eq!(got, exp_u12, "fdct u12 {level:?}");
        }
        let mut det_u12 = [0i16; 64];
        fdct8x8_quant_u12(samples_u12, &q_u12, &mut det_u12, &ZIGZAG_TO_NAT);
        assert_eq!(det_u12, exp_u12);
    }
}

#[test]
fn test_jpeg_color_and_sampling_parity() {
    // Planar YCbCr <-> RGB parity across empty, small tails, SIMD boundaries, and saturating colors.
    for &len in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 67] {
        let y: Vec<u8> = (0..len).map(|i| ((i * 37) % 256) as u8).collect();
        let cb: Vec<u8> = (0..len)
            .map(|i| {
                if i % 5 == 0 {
                    255
                } else {
                    ((i * 53 + 11) % 256) as u8
                }
            })
            .collect();
        let cr: Vec<u8> = (0..len)
            .map(|i| {
                if i % 7 == 0 {
                    0
                } else {
                    ((i * 89 + 41) % 256) as u8
                }
            })
            .collect();
        let mut exp_rgb = vec![0u8; len * 3];
        jpeg_ycbcr_to_rgb_planar_with_level(&y, &cb, &cr, &mut exp_rgb, SimdLevel::Scalar);
        for level in LEVELS {
            let mut got = vec![0u8; len * 3];
            jpeg_ycbcr_to_rgb_planar_with_level(&y, &cb, &cr, &mut got, level);
            assert_eq!(got, exp_rgb, "jpeg ycbcr2rgb len={len} {level:?}");
        }
        let mut det_rgb = vec![0u8; len * 3];
        jpeg_ycbcr_to_rgb_planar(&y, &cb, &cr, &mut det_rgb);
        assert_eq!(det_rgb, exp_rgb);

        // Include exact ONE_HALF-1 Cb/Cr rounding boundary points (R=0,G=0,B=0 / 255,255,255 / arbitrary).
        let mut rgb_in = exp_rgb.clone();
        if len >= 2 {
            rgb_in[0..6].copy_from_slice(&[0, 0, 0, 255, 255, 255]);
        }
        let (mut ey, mut ecb, mut ecr) = (vec![0u8; len], vec![0u8; len], vec![0u8; len]);
        jpeg_rgb_to_ycbcr_planar_with_level(
            &rgb_in,
            &mut ey,
            &mut ecb,
            &mut ecr,
            SimdLevel::Scalar,
        );
        for level in LEVELS {
            let (mut gy, mut gcb, mut gcr) = (vec![0u8; len], vec![0u8; len], vec![0u8; len]);
            jpeg_rgb_to_ycbcr_planar_with_level(&rgb_in, &mut gy, &mut gcb, &mut gcr, level);
            assert_eq!(
                (&gy, &gcb, &gcr),
                (&ey, &ecb, &ecr),
                "jpeg rgb2ycbcr len={len} {level:?}"
            );
        }
        let (mut dy, mut dcb, mut dcr) = (vec![0u8; len], vec![0u8; len], vec![0u8; len]);
        jpeg_rgb_to_ycbcr_planar(&rgb_in, &mut dy, &mut dcb, &mut dcr);
        assert_eq!((&dy, &dcb, &dcr), (&ey, &ecb, &ecr));
    }

    // Empty / tiny resampling early exits + all widths (1, 2 box fallback, 3..67) + even/odd out_len.
    upsample_h2v1_fancy_row(&[], &mut []);
    upsample_h2v2_fancy_row(&[], &[], &mut []);
    upsample_h1v2_fancy_row(&[], &[], &mut [], false);
    downsample_h2v1_box_row(&[], &mut []);
    downsample_h2v2_box_rows(&[], &[], &mut []);

    for &in_len in &[1usize, 2, 3, 4, 17, 18, 19, 33, 34, 35, 67] {
        let cur: Vec<u8> = (0..in_len).map(|i| ((i * 31 + 5) % 256) as u8).collect();
        let near: Vec<u8> = (0..in_len).map(|i| ((i * 73 + 9) % 256) as u8).collect();
        for &out_len in &[in_len * 2, in_len * 2 - 1] {
            let mut exp_21 = vec![0u8; out_len];
            upsample_h2v1_fancy_row_with_level(&cur, &mut exp_21, SimdLevel::Scalar);
            let mut exp_22 = vec![0u8; out_len];
            upsample_h2v2_fancy_row_with_level(&cur, &near, &mut exp_22, SimdLevel::Scalar);

            for level in LEVELS {
                let mut g21 = vec![0u8; out_len];
                upsample_h2v1_fancy_row_with_level(&cur, &mut g21, level);
                assert_eq!(g21, exp_21, "h2v1 in={in_len} out={out_len} {level:?}");

                let mut g22 = vec![0u8; out_len];
                upsample_h2v2_fancy_row_with_level(&cur, &near, &mut g22, level);
                assert_eq!(g22, exp_22, "h2v2 in={in_len} out={out_len} {level:?}");
            }
            let mut d21 = vec![0u8; out_len];
            upsample_h2v1_fancy_row(&cur, &mut d21);
            assert_eq!(d21, exp_21);
            let mut d22 = vec![0u8; out_len];
            upsample_h2v2_fancy_row(&cur, &near, &mut d22);
            assert_eq!(d22, exp_22);
        }

        // h1v2 (even & odd rows) and box downsample (even & odd input widths).
        for is_odd in [false, true] {
            let mut exp_12 = vec![0u8; in_len];
            upsample_h1v2_fancy_row_with_level(&cur, &near, &mut exp_12, is_odd, SimdLevel::Scalar);
            for level in LEVELS {
                let mut g12 = vec![0u8; in_len];
                upsample_h1v2_fancy_row_with_level(&cur, &near, &mut g12, is_odd, level);
                assert_eq!(g12, exp_12, "h1v2 n={in_len} odd={is_odd} {level:?}");
            }
            let mut d12 = vec![0u8; in_len];
            upsample_h1v2_fancy_row(&cur, &near, &mut d12, is_odd);
            assert_eq!(d12, exp_12);
        }

        let ds_len = in_len.div_ceil(2);
        let mut exp_ds1 = vec![0u8; ds_len];
        downsample_h2v1_box_row_with_level(&cur, &mut exp_ds1, SimdLevel::Scalar);
        let mut exp_ds2 = vec![0u8; ds_len];
        downsample_h2v2_box_rows_with_level(&cur, &near, &mut exp_ds2, SimdLevel::Scalar);
        for level in LEVELS {
            let mut gds1 = vec![0u8; ds_len];
            downsample_h2v1_box_row_with_level(&cur, &mut gds1, level);
            assert_eq!(gds1, exp_ds1, "ds1 in={in_len} {level:?}");

            let mut gds2 = vec![0u8; ds_len];
            downsample_h2v2_box_rows_with_level(&cur, &near, &mut gds2, level);
            assert_eq!(gds2, exp_ds2, "ds2 in={in_len} {level:?}");
        }
        let mut dds1 = vec![0u8; ds_len];
        downsample_h2v1_box_row(&cur, &mut dds1);
        assert_eq!(dds1, exp_ds1);
        let mut dds2 = vec![0u8; ds_len];
        downsample_h2v2_box_rows(&cur, &near, &mut dds2);
        assert_eq!(dds2, exp_ds2);
    }
}

#[test]
fn test_webp_dct_distortion_and_yuv_parity() {
    // 4x4 IDCT: invalid bounds guard, standard block, and adversarial i16::MIN/MAX (no overflow).
    let mut bad_dst = [7u8; 16];
    vp8_idct4x4_add(&[0; 16], &mut bad_dst, 3);
    assert!(bad_dst.iter().all(|&b| b == 7));

    let coeffs_norm: [i16; 16] = [42, -17, 9, -4, 31, -88, 12, 5, -6, 19, -3, 2, 11, -7, 1, -2];
    let coeffs_ext: [i16; 16] = [
        i16::MAX,
        i16::MIN,
        i16::MAX,
        i16::MIN,
        30000,
        -30000,
        12345,
        -12345,
        0,
        i16::MIN,
        i16::MAX,
        0,
        -1,
        1,
        i16::MIN,
        i16::MAX,
    ];
    for coeffs in [&coeffs_norm, &coeffs_ext] {
        let base = [120u8; 4 * 8];
        let mut exp = base;
        vp8_idct4x4_add_with_level(coeffs, &mut exp, 8, SimdLevel::Scalar);
        for level in LEVELS {
            let mut got = base;
            vp8_idct4x4_add_with_level(coeffs, &mut got, 8, level);
            assert_eq!(got, exp, "vp8_idct4x4 {level:?}");
        }
        let mut det = base;
        vp8_idct4x4_add(coeffs, &mut det, 8);
        assert_eq!(det, exp);
    }

    // 4x4 FDCT: both SIMD-safe range (`|v| <= 2047`) and overflow-safe scalar fallback (`> 2047`).
    let res_norm: [i32; 16] = core::array::from_fn(|i| ((i as i32 * 53) % 511) - 255);
    let res_big: [i32; 16] = core::array::from_fn(|i| if i & 1 == 0 { 100_000 } else { -100_000 });
    for res in [&res_norm, &res_big] {
        let mut exp = [0i32; 16];
        vp8_fdct4x4_with_level(res, &mut exp, SimdLevel::Scalar);
        for level in LEVELS {
            let mut got = [0i32; 16];
            vp8_fdct4x4_with_level(res, &mut got, level);
            assert_eq!(got, exp, "vp8_fdct4x4 {level:?}");
        }
        let mut det = [0i32; 16];
        vp8_fdct4x4(res, &mut det);
        assert_eq!(det, exp);
    }

    // Distortion (SSE/SAD 4x4 & 16x16) + invalid bounds returning 0.
    assert_eq!(vp8_sse4x4(&[0; 12], 4, &[0; 16], 4), 0);
    assert_eq!(vp8_sad4x4(&[0; 12], 4, &[0; 16], 4), 0);
    assert_eq!(vp8_sse16x16(&[0; 128], 16, &[0; 256], 16), 0);
    assert_eq!(vp8_sad16x16(&[0; 128], 16, &[0; 256], 16), 0);

    let a_plane: Vec<u8> = (0..16 * 20).map(|i| ((i * 19 + 3) % 256) as u8).collect();
    let b_plane: Vec<u8> = (0..16 * 24).map(|i| ((i * 43 + 71) % 256) as u8).collect();
    let e_sse4 = vp8_sse4x4_with_level(&a_plane, 20, &b_plane, 24, SimdLevel::Scalar);
    let e_sad4 = vp8_sad4x4_with_level(&a_plane, 20, &b_plane, 24, SimdLevel::Scalar);
    let e_sse16 = vp8_sse16x16_with_level(&a_plane, 20, &b_plane, 24, SimdLevel::Scalar);
    let e_sad16 = vp8_sad16x16_with_level(&a_plane, 20, &b_plane, 24, SimdLevel::Scalar);
    for level in LEVELS {
        assert_eq!(
            vp8_sse4x4_with_level(&a_plane, 20, &b_plane, 24, level),
            e_sse4
        );
        assert_eq!(
            vp8_sad4x4_with_level(&a_plane, 20, &b_plane, 24, level),
            e_sad4
        );
        assert_eq!(
            vp8_sse16x16_with_level(&a_plane, 20, &b_plane, 24, level),
            e_sse16
        );
        assert_eq!(
            vp8_sad16x16_with_level(&a_plane, 20, &b_plane, 24, level),
            e_sad16
        );
    }
    assert_eq!(vp8_sse4x4(&a_plane, 20, &b_plane, 24), e_sse4);
    assert_eq!(vp8_sad4x4(&a_plane, 20, &b_plane, 24), e_sad4);
    assert_eq!(vp8_sse16x16(&a_plane, 20, &b_plane, 24), e_sse16);
    assert_eq!(vp8_sad16x16(&a_plane, 20, &b_plane, 24), e_sad16);

    // SAFE-S1T06-R2-001: exact 16-byte `[u8; 16]` (`stride = 4`) and tight 25-byte strided slices
    // (`stride = 7`, ending cleanly after 4 bytes of row 3) with zero OOB reads across all levels.
    let exact16_cases: [([u8; 16], [u8; 16]); 4] = [
        ([0u8; 16], [0u8; 16]),
        ([0u8; 16], [255u8; 16]),
        ([255u8; 16], [0u8; 16]),
        (
            core::array::from_fn(|i| if i % 2 == 0 { 0 } else { 255 }),
            core::array::from_fn(|i| if i % 2 == 0 { 255 } else { 0 }),
        ),
    ];
    for (a16, b16) in exact16_cases {
        let exp_sse = vp8_sse4x4_with_level(&a16, 4, &b16, 4, SimdLevel::Scalar);
        let exp_sad = vp8_sad4x4_with_level(&a16, 4, &b16, 4, SimdLevel::Scalar);
        assert_eq!(vp8_sse4x4(&a16, 4, &b16, 4), exp_sse);
        assert_eq!(vp8_sad4x4(&a16, 4, &b16, 4), exp_sad);
        for level in LEVELS {
            assert_eq!(vp8_sse4x4_with_level(&a16, 4, &b16, 4, level), exp_sse);
            assert_eq!(vp8_sad4x4_with_level(&a16, 4, &b16, 4, level), exp_sad);
        }
    }
    assert_eq!(vp8_sse4x4(&[0u8; 16], 4, &[255u8; 16], 4), 16 * 255 * 255);
    assert_eq!(vp8_sad4x4(&[0u8; 16], 4, &[255u8; 16], 4), 16 * 255);

    for seed in 1u32..=24 {
        let mut s = seed.wrapping_mul(0x9E37_79B9);
        let mut next_byte = || -> u8 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s & 0xFF) as u8
        };
        let a16: [u8; 16] = core::array::from_fn(|_| next_byte());
        let b16: [u8; 16] = core::array::from_fn(|_| next_byte());
        let exp_sse = vp8_sse4x4_with_level(&a16, 4, &b16, 4, SimdLevel::Scalar);
        let exp_sad = vp8_sad4x4_with_level(&a16, 4, &b16, 4, SimdLevel::Scalar);
        assert_eq!(vp8_sse4x4(&a16, 4, &b16, 4), exp_sse);
        assert_eq!(vp8_sad4x4(&a16, 4, &b16, 4), exp_sad);
        for level in LEVELS {
            assert_eq!(vp8_sse4x4_with_level(&a16, 4, &b16, 4, level), exp_sse);
            assert_eq!(vp8_sad4x4_with_level(&a16, 4, &b16, 4, level), exp_sad);
        }

        // Exact minimum tight strided allocation (`3 * 7 + 4 = 25` bytes), with `0xFF` in padding.
        let mut a25 = [0xFFu8; 25];
        let mut b25 = [0u8; 25];
        for r in 0..4 {
            a25[r * 7..r * 7 + 4].copy_from_slice(&a16[r * 4..r * 4 + 4]);
            b25[r * 7..r * 7 + 4].copy_from_slice(&b16[r * 4..r * 4 + 4]);
        }
        assert_eq!(vp8_sse4x4(&a25, 7, &b25, 7), exp_sse);
        assert_eq!(vp8_sad4x4(&a25, 7, &b25, 7), exp_sad);
        for level in LEVELS {
            assert_eq!(vp8_sse4x4_with_level(&a25, 7, &b25, 7, level), exp_sse);
            assert_eq!(vp8_sad4x4_with_level(&a25, 7, &b25, 7, level), exp_sad);
        }
    }

    let a256: [u8; 256] = core::array::from_fn(|i| ((i * 37 + 11) & 0xFF) as u8);
    let b256: [u8; 256] = core::array::from_fn(|i| ((i * 53 + 201) & 0xFF) as u8);
    let exp_sse16 = vp8_sse16x16_with_level(&a256, 16, &b256, 16, SimdLevel::Scalar);
    let exp_sad16 = vp8_sad16x16_with_level(&a256, 16, &b256, 16, SimdLevel::Scalar);
    assert_eq!(vp8_sse16x16(&a256, 16, &b256, 16), exp_sse16);
    assert_eq!(vp8_sad16x16(&a256, 16, &b256, 16), exp_sad16);
    for level in LEVELS {
        assert_eq!(
            vp8_sse16x16_with_level(&a256, 16, &b256, 16, level),
            exp_sse16
        );
        assert_eq!(
            vp8_sad16x16_with_level(&a256, 16, &b256, 16, level),
            exp_sad16
        );
    }

    // VP8 YUV -> RGB/RGBA planar & 4:2:0 bilinear upsampling across empty/odd/large widths.
    for &w in &[0usize, 1, 2, 3, 15, 16, 17, 63, 64, 131] {
        let y: Vec<u8> = (0..w).map(|i| ((i * 23 + 16) % 256) as u8).collect();
        let u: Vec<u8> = (0..w).map(|i| ((i * 41 + 90) % 256) as u8).collect();
        let v: Vec<u8> = (0..w).map(|i| ((i * 59 + 150) % 256) as u8).collect();
        let alpha: Vec<u8> = (0..w).map(|i| ((i * 17) % 256) as u8).collect();

        let mut exp_rgb = vec![0u8; w * 3];
        vp8_yuv_to_rgb_planar_with_level(&y, &u, &v, &mut exp_rgb, SimdLevel::Scalar);
        let mut exp_rgba_none = vec![0u8; w * 4];
        vp8_yuv_to_rgba_planar_with_level(&y, &u, &v, None, &mut exp_rgba_none, SimdLevel::Scalar);
        let mut exp_rgba_some = vec![0u8; w * 4];
        vp8_yuv_to_rgba_planar_with_level(
            &y,
            &u,
            &v,
            Some(&alpha),
            &mut exp_rgba_some,
            SimdLevel::Scalar,
        );

        let uv_w = w.div_ceil(2);
        let u_c: Vec<u8> = (0..uv_w).map(|i| ((i * 29 + 100) % 256) as u8).collect();
        let u_n: Vec<u8> = (0..uv_w).map(|i| ((i * 31 + 140) % 256) as u8).collect();
        let v_c: Vec<u8> = (0..uv_w).map(|i| ((i * 37 + 120) % 256) as u8).collect();
        let v_n: Vec<u8> = (0..uv_w).map(|i| ((i * 43 + 80) % 256) as u8).collect();

        let mut exp_420_rgb = vec![0u8; w * 3];
        vp8_upsample_row_420_to_rgb_with_level(
            &y,
            &u_c,
            &u_n,
            &v_c,
            &v_n,
            &mut exp_420_rgb,
            SimdLevel::Scalar,
        );
        let mut exp_420_rgba = vec![0u8; w * 4];
        vp8_upsample_row_420_to_rgba_with_level(
            &y,
            &u_c,
            &u_n,
            &v_c,
            &v_n,
            Some(&alpha),
            &mut exp_420_rgba,
            SimdLevel::Scalar,
        );

        for level in LEVELS {
            let mut got_rgb = vec![0u8; w * 3];
            vp8_yuv_to_rgb_planar_with_level(&y, &u, &v, &mut got_rgb, level);
            assert_eq!(got_rgb, exp_rgb);

            let mut got_rgba_none = vec![0u8; w * 4];
            vp8_yuv_to_rgba_planar_with_level(&y, &u, &v, None, &mut got_rgba_none, level);
            assert_eq!(got_rgba_none, exp_rgba_none);

            let mut got_rgba_some = vec![0u8; w * 4];
            vp8_yuv_to_rgba_planar_with_level(&y, &u, &v, Some(&alpha), &mut got_rgba_some, level);
            assert_eq!(got_rgba_some, exp_rgba_some);

            let mut got_420_rgb = vec![0u8; w * 3];
            vp8_upsample_row_420_to_rgb_with_level(
                &y,
                &u_c,
                &u_n,
                &v_c,
                &v_n,
                &mut got_420_rgb,
                level,
            );
            assert_eq!(got_420_rgb, exp_420_rgb);

            let mut got_420_rgba = vec![0u8; w * 4];
            vp8_upsample_row_420_to_rgba_with_level(
                &y,
                &u_c,
                &u_n,
                &v_c,
                &v_n,
                Some(&alpha),
                &mut got_420_rgba,
                level,
            );
            assert_eq!(got_420_rgba, exp_420_rgba);
        }

        let (mut d1, mut d2, mut d3, mut d4) = (
            vec![0u8; w * 3],
            vec![0u8; w * 4],
            vec![0u8; w * 3],
            vec![0u8; w * 4],
        );
        vp8_yuv_to_rgb_planar(&y, &u, &v, &mut d1);
        vp8_yuv_to_rgba_planar(&y, &u, &v, None, &mut d2);
        vp8_upsample_row_420_to_rgb(&y, &u_c, &u_n, &v_c, &v_n, &mut d3);
        vp8_upsample_row_420_to_rgba(&y, &u_c, &u_n, &v_c, &v_n, Some(&alpha), &mut d4);
        assert_eq!(d1, exp_rgb);
        assert_eq!(d2, exp_rgba_none);
        assert_eq!(d3, exp_420_rgb);
        assert_eq!(d4, exp_420_rgba);
    }
    // Check y non-empty with zero chroma and zero output width guards for 4:2:0 upsampler.
    vp8_upsample_row_420_to_rgb(&[128; 4], &[], &[], &[], &[], &mut [0u8; 12]);
    vp8_upsample_row_420_to_rgba(&[128; 4], &[], &[], &[], &[], None, &mut [0u8; 16]);
    vp8_upsample_row_420_to_rgb(
        &[128; 4],
        &[128; 2],
        &[128; 2],
        &[128; 2],
        &[128; 2],
        &mut [0u8; 2],
    );
}

#[test]
fn test_webp_loop_filter_parity() {
    let stride = 32usize;
    let height = 32usize;
    // Construct a buffer containing gentle edges, high-edge-variance steps, and flat regions.
    let make_plane = || -> Vec<u8> {
        let mut buf = vec![128u8; stride * height];
        for r in 0..height {
            for c in 0..stride {
                let edge_jump = if c >= 12 { 10u8 } else { 0 };
                let row_jump = if r >= 12 { 14u8 } else { 0 };
                let hev_spike = if (r % 5 == 0 || c % 5 == 0) && (c == 11 || r == 11) {
                    45
                } else {
                    0
                };
                let val = 100u16
                    + edge_jump as u16
                    + row_jump as u16
                    + hev_spike
                    + ((r * 3 + c * 5) % 9) as u16;
                buf[r * stride + c] = val.min(255) as u8;
            }
        }
        buf
    };

    // Guard branches: negative limits, count = 0, insufficient offset.
    let mut guard = make_plane();
    let orig = guard.clone();
    vp8_lpf_mbv(&mut guard, stride, 12, 16, -1, 10, 1);
    vp8_lpf_mbh(&mut guard, stride, 12 * stride, 16, 40, -1, 1);
    vp8_lpf_subv(&mut guard, stride, 3, 16, 40, 10, 1);
    vp8_lpf_subh(&mut guard, stride, stride, 16, 40, 10, 1);
    vp8_lpf_simple_v(&mut guard, stride, 1, 16, 40);
    vp8_lpf_simple_h(&mut guard, stride, 0, 16, -1);
    vp8_lpf_mbv(&mut guard, stride, 12, 0, 40, 10, 1);
    assert_eq!(guard, orig);

    for &count in &[4usize, 7, 8, 11, 16, 20] {
        // Vertical MB & Sub & Simple edges (`edge_offset = 12`).
        let mut exp_mbv = make_plane();
        vp8_lpf_mbv_with_level(
            &mut exp_mbv,
            stride,
            12,
            count,
            60,
            20,
            2,
            SimdLevel::Scalar,
        );
        let mut exp_subv = make_plane();
        vp8_lpf_subv_with_level(
            &mut exp_subv,
            stride,
            12,
            count,
            60,
            20,
            2,
            SimdLevel::Scalar,
        );
        let mut exp_sv = make_plane();
        vp8_lpf_simple_v_with_level(&mut exp_sv, stride, 12, count, 60, SimdLevel::Scalar);

        // Horizontal MB & Sub & Simple edges (`edge_offset = 12 * stride`).
        let h_off = 12 * stride;
        let mut exp_mbh = make_plane();
        vp8_lpf_mbh_with_level(
            &mut exp_mbh,
            stride,
            h_off,
            count,
            60,
            20,
            2,
            SimdLevel::Scalar,
        );
        let mut exp_subh = make_plane();
        vp8_lpf_subh_with_level(
            &mut exp_subh,
            stride,
            h_off,
            count,
            60,
            20,
            2,
            SimdLevel::Scalar,
        );
        let mut exp_sh = make_plane();
        vp8_lpf_simple_h_with_level(&mut exp_sh, stride, h_off, count, 60, SimdLevel::Scalar);

        for level in LEVELS {
            let mut g_mbv = make_plane();
            vp8_lpf_mbv_with_level(&mut g_mbv, stride, 12, count, 60, 20, 2, level);
            assert_eq!(g_mbv, exp_mbv, "mbv count={count} {level:?}");

            let mut g_subv = make_plane();
            vp8_lpf_subv_with_level(&mut g_subv, stride, 12, count, 60, 20, 2, level);
            assert_eq!(g_subv, exp_subv, "subv count={count} {level:?}");

            let mut g_sv = make_plane();
            vp8_lpf_simple_v_with_level(&mut g_sv, stride, 12, count, 60, level);
            assert_eq!(g_sv, exp_sv, "simple_v count={count} {level:?}");

            let mut g_mbh = make_plane();
            vp8_lpf_mbh_with_level(&mut g_mbh, stride, h_off, count, 60, 20, 2, level);
            assert_eq!(g_mbh, exp_mbh, "mbh count={count} {level:?}");

            let mut g_subh = make_plane();
            vp8_lpf_subh_with_level(&mut g_subh, stride, h_off, count, 60, 20, 2, level);
            assert_eq!(g_subh, exp_subh, "subh count={count} {level:?}");

            let mut g_sh = make_plane();
            vp8_lpf_simple_h_with_level(&mut g_sh, stride, h_off, count, 60, level);
            assert_eq!(g_sh, exp_sh, "simple_h count={count} {level:?}");
        }

        let mut d_mbv = make_plane();
        let mut d_mbh = make_plane();
        let mut d_subv = make_plane();
        let mut d_subh = make_plane();
        let mut d_sv = make_plane();
        let mut d_sh = make_plane();
        vp8_lpf_mbv(&mut d_mbv, stride, 12, count, 60, 20, 2);
        vp8_lpf_mbh(&mut d_mbh, stride, h_off, count, 60, 20, 2);
        vp8_lpf_subv(&mut d_subv, stride, 12, count, 60, 20, 2);
        vp8_lpf_subh(&mut d_subh, stride, h_off, count, 60, 20, 2);
        vp8_lpf_simple_v(&mut d_sv, stride, 12, count, 60);
        vp8_lpf_simple_h(&mut d_sh, stride, h_off, count, 60);
        assert_eq!(d_mbv, exp_mbv);
        assert_eq!(d_mbh, exp_mbh);
        assert_eq!(d_subv, exp_subv);
        assert_eq!(d_subh, exp_subh);
        assert_eq!(d_sv, exp_sv);
        assert_eq!(d_sh, exp_sh);
    }

    // Exercise scalar (`count = 3 < 8`) non-HEV smoothing and `clamp_s8` saturation bounds (`<-128`, `>127`).
    for (p_val, q_val) in [(10u8, 80u8), (200u8, 130u8)] {
        let mut smooth_v = [p_val; 16 * 16];
        for r in 0..16 {
            for c in 8..16 {
                smooth_v[r * 16 + c] = q_val;
            }
        }
        let mut s_mbv = smooth_v;
        let mut a_mbv = smooth_v;
        vp8_lpf_mbv_with_level(&mut s_mbv, 16, 8, 3, 200, 100, 2, SimdLevel::Scalar);
        vp8_lpf_mbv_with_level(&mut a_mbv, 16, 8, 3, 200, 100, 2, SimdLevel::Avx2);
        assert_eq!(s_mbv, a_mbv);

        let mut s_subv = smooth_v;
        let mut a_subv = smooth_v;
        vp8_lpf_subv_with_level(&mut s_subv, 16, 8, 3, 200, 100, 2, SimdLevel::Scalar);
        vp8_lpf_subv_with_level(&mut a_subv, 16, 8, 3, 200, 100, 2, SimdLevel::Avx2);
        assert_eq!(s_subv, a_subv);
    }
}

#[test]
fn test_dispatch_fast_and_pclmul_checksum_parity() {
    #[inline]
    fn mix_words(vals: &[u64]) -> u64 {
        let mut acc = 0u64;
        for (idx, &v) in vals.iter().enumerate() {
            let rot = v.rotate_right(((idx * 7) & 63) as u32);
            acc = acc.wrapping_add(rot ^ u64::from(v.trailing_zeros()));
        }
        acc
    }

    let words: Vec<u64> = (0..128u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let expected = dispatch_fast_with_level(SimdLevel::Scalar, || mix_words(&words));
    for level in [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ] {
        assert_eq!(
            dispatch_fast_with_level(level, || mix_words(&words)),
            expected
        );
    }
    // Second call exercises the cached `has_x86_v3()` fast path as well.
    assert_eq!(dispatch_fast(|| mix_words(&words)), expected);
    assert_eq!(dispatch_fast(|| mix_words(&words)), expected);

    // Exercise `dispatch_fast_ctx` / `dispatch_fast_ctx_with_level` across all levels.
    for level in [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ] {
        assert_eq!(
            dispatch_fast_ctx_with_level(
                level,
                &words[..],
                |w| mix_words(w) ^ 1,
                |w| mix_words(w) ^ 1,
            ),
            expected ^ 1
        );
    }
    assert_eq!(
        dispatch_fast_ctx(&words[..], |w| mix_words(w) ^ 1, |w| mix_words(w) ^ 1),
        expected ^ 1
    );

    assert_eq!(crc32_ieee(0, b"123456789"), 0xCBF4_3926);
    assert_eq!(crc64_ecma182(0, b"123456789"), 0x995D_C9BB_DF19_39FA);

    let max_len = 519usize;
    let payload: Vec<u8> = (0..max_len)
        .map(|i| ((i.wrapping_mul(131) + 17) & 0xFF) as u8)
        .collect();
    for &len in &[0usize, 1, 7, 8, 15, 63, 64, 65, 127, 128, 129, 255, 519] {
        let slice = &payload[..len];
        for &init32 in &[0u32, 0x1234_5678u32] {
            let exp32 = crc32_ieee_with_level(init32, slice, SimdLevel::Scalar);
            assert_eq!(crc32_ieee(init32, slice), exp32);
            for level in [SimdLevel::Sse41, SimdLevel::Avx2, SimdLevel::Neon] {
                assert_eq!(crc32_ieee_with_level(init32, slice, level), exp32);
            }
        }
        for &init64 in &[0u64, 0x1234_5678_9ABC_DEF0u64] {
            let exp64 = crc64_ecma182_with_level(init64, slice, SimdLevel::Scalar);
            assert_eq!(crc64_ecma182(init64, slice), exp64);
            for level in [SimdLevel::Sse41, SimdLevel::Avx2, SimdLevel::Neon] {
                assert_eq!(crc64_ecma182_with_level(init64, slice, level), exp64);
            }
        }
    }

    // Chained incremental updates match single-pass calls for both CRC32 and CRC64.
    let split = 137usize;
    let c32_chained = crc32_ieee(crc32_ieee(0, &payload[..split]), &payload[split..]);
    assert_eq!(c32_chained, crc32_ieee(0, &payload));
    let c64_chained = crc64_ecma182(crc64_ecma182(0, &payload[..split]), &payload[split..]);
    assert_eq!(c64_chained, crc64_ecma182(0, &payload));
}

#[test]
#[allow(unsafe_code)]
fn test_read_only_mmap_bounds_and_lifecycle() {
    use std::io::Write;
    use tiff_simd::mmap::ReadOnlyMmap;

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReadOnlyMmap>();

    let mut path = std::env::temp_dir();
    path.push(format!(
        "tiff_simd_mmap_test_{}_{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    let payload: Vec<u8> = (0..1027usize)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    {
        let mut f = std::fs::File::create(&path).expect("create temp file");
        f.write_all(&payload).expect("write temp file");
    }
    let file = std::fs::File::open(&path).expect("open temp file");

    // SAFETY: `file` is read-only and never truncated or mutated while tests run.
    unsafe {
        assert!(ReadOnlyMmap::from_file(&file, 0).is_none());
        assert!(ReadOnlyMmap::from_file(&file, (isize::MAX as u64).saturating_add(1)).is_none());
        assert!(ReadOnlyMmap::from_file(&file, u64::MAX).is_none());
        assert!(ReadOnlyMmap::from_file(&file, (payload.len() as u64) + 1).is_none());
    }

    // SAFETY: `file` is read-only, non-empty, `payload.len() <= file.metadata().len()`, and
    // stays untouched for the lifetime of `mmap`.
    let mmap =
        unsafe { ReadOnlyMmap::from_file(&file, payload.len() as u64) }.expect("mmap temp file");
    assert_eq!(mmap.as_slice(), payload.as_slice());
    let dbg = format!("{mmap:?}");
    assert!(dbg.contains("ReadOnlyMmap"));
    drop(mmap);
    drop(file);
    let _ = std::fs::remove_file(&path);

    // Non-mappable file descriptor (directory or pipe) cleanly returns None on Unix.
    #[cfg(unix)]
    {
        let dir = std::fs::File::open(std::env::temp_dir()).expect("open temp dir");
        // SAFETY: directory descriptor; OS/metadata check rejects mapping.
        assert!(unsafe { ReadOnlyMmap::from_file(&dir, 64) }.is_none());
    }
}

#[test]
fn test_swab_bytes_unaligned_and_all_levels() {
    use tiff_simd::swab::{
        swab_u16_bytes, swab_u16_bytes_with_level, swab_u32_bytes, swab_u32_bytes_with_level,
        swab_u64_bytes, swab_u64_bytes_with_level,
    };

    fn scalar_swab(buf: &mut [u8], w: usize) {
        for chunk in buf.chunks_exact_mut(w) {
            chunk.reverse();
        }
    }

    let levels = [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ];
    let byte_lens = [
        0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 64, 65, 95, 131,
    ];
    for &len in &byte_lens {
        for &offset in &[0usize, 1] {
            let mut raw = vec![0u8; len + offset];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 53 + 19) & 0xFF) as u8;
            }
            // u16
            let mut exp16 = raw.clone();
            scalar_swab(&mut exp16[offset..], 2);
            let mut def16 = raw.clone();
            swab_u16_bytes(&mut def16[offset..]);
            assert_eq!(def16, exp16);
            for level in levels {
                let mut got = raw.clone();
                swab_u16_bytes_with_level(&mut got[offset..], level);
                assert_eq!(got, exp16, "u16 len={len} offset={offset} level={level:?}");
            }
            // u32
            let mut exp32 = raw.clone();
            scalar_swab(&mut exp32[offset..], 4);
            let mut def32 = raw.clone();
            swab_u32_bytes(&mut def32[offset..]);
            assert_eq!(def32, exp32);
            for level in levels {
                let mut got = raw.clone();
                swab_u32_bytes_with_level(&mut got[offset..], level);
                assert_eq!(got, exp32, "u32 len={len} offset={offset} level={level:?}");
            }
            // u64
            let mut exp64 = raw.clone();
            scalar_swab(&mut exp64[offset..], 8);
            let mut def64 = raw.clone();
            swab_u64_bytes(&mut def64[offset..]);
            assert_eq!(def64, exp64);
            for level in levels {
                let mut got = raw.clone();
                swab_u64_bytes_with_level(&mut got[offset..], level);
                assert_eq!(got, exp64, "u64 len={len} offset={offset} level={level:?}");
            }
        }
    }
}

#[test]
fn test_predictor_u64_strides_byte_slices_and_fp_widths() {
    use tiff_simd::predictor::{
        decode_fp_predictor_with_level, decode_horizontal_u8_with_level,
        decode_horizontal_u16_bytes_inplace_with_level, decode_horizontal_u16_bytes_with_level,
        decode_horizontal_u16_with_level, decode_horizontal_u32_bytes_inplace_with_level,
        decode_horizontal_u32_bytes_with_level, decode_horizontal_u32_with_level,
        decode_horizontal_u64, decode_horizontal_u64_bytes_inplace_with_level,
        decode_horizontal_u64_bytes_with_level, decode_horizontal_u64_with_level,
        encode_fp_predictor_with_level, encode_horizontal_u8_with_level,
        encode_horizontal_u16_bytes_with_level, encode_horizontal_u16_with_level,
        encode_horizontal_u32_bytes_with_level, encode_horizontal_u32_with_level,
        encode_horizontal_u64, encode_horizontal_u64_bytes_with_level,
        encode_horizontal_u64_with_level,
    };

    let levels = [
        SimdLevel::Scalar,
        SimdLevel::Sse41,
        SimdLevel::Avx2,
        SimdLevel::Neon,
    ];

    // Multi-lane u8/u16/u32/u64 horizontal round-trip across strides 0..=5 (esp. 3 and 4).
    for stride in 0..=5usize {
        for &count in &[0usize, 1, 2, 3, 4, 7, 12, 16, 17, 36, 75, 131] {
            let orig_u8: Vec<u8> = (0..count).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
            let mut ref_u8 = orig_u8.clone();
            encode_horizontal_u8_with_level(&mut ref_u8, stride, SimdLevel::Scalar);
            for level in levels {
                let mut row = orig_u8.clone();
                encode_horizontal_u8_with_level(&mut row, stride, level);
                assert_eq!(row, ref_u8);
                decode_horizontal_u8_with_level(&mut row, stride, level);
                assert_eq!(row, orig_u8);
            }

            let orig_u16: Vec<u16> = (0..count)
                .map(|i| ((i * 257 + 13) & 0xFFFF) as u16)
                .collect();
            let mut ref_u16 = orig_u16.clone();
            encode_horizontal_u16_with_level(&mut ref_u16, stride, SimdLevel::Scalar);
            for level in levels {
                let mut row = orig_u16.clone();
                encode_horizontal_u16_with_level(&mut row, stride, level);
                assert_eq!(row, ref_u16);
                decode_horizontal_u16_with_level(&mut row, stride, level);
                assert_eq!(row, orig_u16);
            }

            let orig_u32: Vec<u32> = (0..count)
                .map(|i| (i as u32).wrapping_mul(0x0101_0007).wrapping_add(19))
                .collect();
            let mut ref_u32 = orig_u32.clone();
            encode_horizontal_u32_with_level(&mut ref_u32, stride, SimdLevel::Scalar);
            for level in levels {
                let mut row = orig_u32.clone();
                encode_horizontal_u32_with_level(&mut row, stride, level);
                assert_eq!(row, ref_u32);
                decode_horizontal_u32_with_level(&mut row, stride, level);
                assert_eq!(row, orig_u32);
            }

            let orig_u64: Vec<u64> = (0..count)
                .map(|i| {
                    (i as u64)
                        .wrapping_mul(0x0102_0304_0506_0709)
                        .wrapping_add(23)
                })
                .collect();
            let mut def_u64 = orig_u64.clone();
            encode_horizontal_u64(&mut def_u64, stride);
            let mut ref_u64 = orig_u64.clone();
            encode_horizontal_u64_with_level(&mut ref_u64, stride, SimdLevel::Scalar);
            assert_eq!(def_u64, ref_u64);
            decode_horizontal_u64(&mut def_u64, stride);
            assert_eq!(def_u64, orig_u64);
            for level in levels {
                let mut row = orig_u64.clone();
                encode_horizontal_u64_with_level(&mut row, stride, level);
                assert_eq!(row, ref_u64);
                decode_horizontal_u64_with_level(&mut row, stride, level);
                assert_eq!(row, orig_u64);
            }
        }
    }

    // Byte-slice horizontal encode/decode/inplace with all (swap_src, swap_dst) flags & unaligned offsets.
    for stride in 0..=5usize {
        for &count in &[0usize, 1, 2, 3, 5, 9, 17, 36] {
            for (swap_src, swap_dst) in [(false, false), (false, true), (true, false), (true, true)]
            {
                // u16 bytes
                let src16: Vec<u8> = (0..count * 2)
                    .map(|i| ((i * 29 + 3) & 0xFF) as u8)
                    .collect();
                let mut exp_enc16 = vec![0u8; src16.len()];
                encode_horizontal_u16_bytes_with_level(
                    &src16,
                    &mut exp_enc16,
                    swap_src,
                    swap_dst,
                    stride,
                    SimdLevel::Scalar,
                );
                let mut exp_dec16 = vec![0u8; src16.len()];
                decode_horizontal_u16_bytes_with_level(
                    &exp_enc16,
                    &mut exp_dec16,
                    swap_dst,
                    swap_src,
                    stride,
                    SimdLevel::Scalar,
                );
                if stride > 0 {
                    assert_eq!(exp_dec16, src16);
                }
                for level in levels {
                    let mut enc = vec![0u8; src16.len()];
                    encode_horizontal_u16_bytes_with_level(
                        &src16, &mut enc, swap_src, swap_dst, stride, level,
                    );
                    assert_eq!(enc, exp_enc16);
                    let mut dec = vec![0u8; src16.len()];
                    decode_horizontal_u16_bytes_with_level(
                        &enc, &mut dec, swap_dst, swap_src, stride, level,
                    );
                    assert_eq!(dec, exp_dec16);
                    let mut inp = enc.clone();
                    decode_horizontal_u16_bytes_inplace_with_level(
                        &mut inp, swap_dst, swap_src, stride, level,
                    );
                    if stride > 0 {
                        assert_eq!(inp, src16);
                    }
                }

                // u32 bytes
                let src32: Vec<u8> = (0..count * 4)
                    .map(|i| ((i * 31 + 5) & 0xFF) as u8)
                    .collect();
                let mut exp_enc32 = vec![0u8; src32.len()];
                encode_horizontal_u32_bytes_with_level(
                    &src32,
                    &mut exp_enc32,
                    swap_src,
                    swap_dst,
                    stride,
                    SimdLevel::Scalar,
                );
                let mut exp_dec32 = vec![0u8; src32.len()];
                decode_horizontal_u32_bytes_with_level(
                    &exp_enc32,
                    &mut exp_dec32,
                    swap_dst,
                    swap_src,
                    stride,
                    SimdLevel::Scalar,
                );
                if stride > 0 {
                    assert_eq!(exp_dec32, src32);
                }
                for level in levels {
                    let mut enc = vec![0u8; src32.len()];
                    encode_horizontal_u32_bytes_with_level(
                        &src32, &mut enc, swap_src, swap_dst, stride, level,
                    );
                    assert_eq!(enc, exp_enc32);
                    let mut dec = vec![0u8; src32.len()];
                    decode_horizontal_u32_bytes_with_level(
                        &enc, &mut dec, swap_dst, swap_src, stride, level,
                    );
                    assert_eq!(dec, exp_dec32);
                    let mut inp = enc.clone();
                    decode_horizontal_u32_bytes_inplace_with_level(
                        &mut inp, swap_dst, swap_src, stride, level,
                    );
                    if stride > 0 {
                        assert_eq!(inp, src32);
                    }
                }

                // u64 bytes
                let src64: Vec<u8> = (0..count * 8)
                    .map(|i| ((i * 37 + 9) & 0xFF) as u8)
                    .collect();
                let mut exp_enc64 = vec![0u8; src64.len()];
                encode_horizontal_u64_bytes_with_level(
                    &src64,
                    &mut exp_enc64,
                    swap_src,
                    swap_dst,
                    stride,
                    SimdLevel::Scalar,
                );
                let mut exp_dec64 = vec![0u8; src64.len()];
                decode_horizontal_u64_bytes_with_level(
                    &exp_enc64,
                    &mut exp_dec64,
                    swap_dst,
                    swap_src,
                    stride,
                    SimdLevel::Scalar,
                );
                if stride > 0 {
                    assert_eq!(exp_dec64, src64);
                }
                for level in levels {
                    let mut enc = vec![0u8; src64.len()];
                    encode_horizontal_u64_bytes_with_level(
                        &src64, &mut enc, swap_src, swap_dst, stride, level,
                    );
                    assert_eq!(enc, exp_enc64);
                    let mut dec = vec![0u8; src64.len()];
                    decode_horizontal_u64_bytes_with_level(
                        &enc, &mut dec, swap_dst, swap_src, stride, level,
                    );
                    assert_eq!(dec, exp_dec64);
                    let mut inp = enc.clone();
                    decode_horizontal_u64_bytes_inplace_with_level(
                        &mut inp, swap_dst, swap_src, stride, level,
                    );
                    if stride > 0 {
                        assert_eq!(inp, src64);
                    }
                }
            }
        }
    }

    // FP predictor widths 2 (fp16), 3 (fp24), 4 (f32), 5 (generic), 8 (f64) with LE/BE.
    for &bps in &[2usize, 3, 4, 5, 8] {
        for &count in &[1usize, 7, 16, 35] {
            for &host_le in &[true, false] {
                let orig: Vec<u8> = (0..count * bps)
                    .map(|i| ((i * 43 + 17) & 0xFF) as u8)
                    .collect();
                let mut exp_enc = vec![0u8; orig.len()];
                encode_fp_predictor_with_level(
                    &orig,
                    &mut exp_enc,
                    bps,
                    3,
                    host_le,
                    SimdLevel::Scalar,
                )
                .expect("fp encode scalar");
                for level in levels {
                    let mut enc = vec![0u8; orig.len()];
                    encode_fp_predictor_with_level(&orig, &mut enc, bps, 3, host_le, level)
                        .expect("fp encode");
                    assert_eq!(enc, exp_enc);
                    let mut dec = vec![0u8; orig.len()];
                    decode_fp_predictor_with_level(&mut enc, &mut dec, bps, 3, host_le, level)
                        .expect("fp decode");
                    assert_eq!(dec, orig);
                }
            }
        }
    }
}
