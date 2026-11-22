// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Std-only release benchmark harness timing all `tiff-simd` kernels (`--check` for CI gate).

#![allow(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::hint::black_box;
use std::time::Instant;

use tiff_simd::SimdLevel;
use tiff_simd::checksum::{adler32, crc32_ieee};
use tiff_simd::color::{rgb_to_ycbcr_row, ycbcr_to_rgba_row};
use tiff_simd::jpeg_simd::{
    FastQuantTable, downsample_h2v2_box_rows, fdct8x8_quant_u8, idct8x8_u8, idct8x8_u12,
    jpeg_rgb_to_ycbcr_planar, jpeg_ycbcr_to_rgb_planar, upsample_h2v2_fancy_row,
};
use tiff_simd::predictor::{
    decode_fp_predictor, decode_horizontal_u8, decode_horizontal_u16, decode_horizontal_u32,
    encode_fp_predictor, encode_horizontal_u8, encode_horizontal_u16, encode_horizontal_u32,
};
use tiff_simd::swab::{reverse_bits, swab_u16, swab_u32, swab_u64};
use tiff_simd::webp_simd::{
    vp8_fdct4x4, vp8_idct4x4_add, vp8_lpf_mbh, vp8_lpf_mbv, vp8_sad16x16,
    vp8_upsample_row_420_to_rgba, vp8_yuv_to_rgba_planar,
};

fn bench_gb_s<F: FnMut()>(bytes_per_iter: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..8 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-9);
        if elapsed < best {
            best = elapsed;
        }
    }
    (bytes_per_iter as f64 * iters as f64) / (best * 1e9)
}

fn main() {
    let check_mode = std::env::args().any(|a| a == "--check");
    let n = 4096usize;
    let iters = if check_mode { 256 } else { 4096 };
    println!("Detected SIMD level: {:?}", SimdLevel::detect());

    let mut bytes: Vec<u8> = (0..n * 4).map(|i| (i * 37 + 1) as u8).collect();
    let rev_gb = bench_gb_s(bytes.len(), iters, || reverse_bits(black_box(&mut bytes)));

    let mut u16s: Vec<u16> = (0..n * 2).map(|i| i as u16).collect();
    let sw16_gb = bench_gb_s(u16s.len() * 2, iters, || swab_u16(black_box(&mut u16s)));
    let mut u32s: Vec<u32> = (0..n).map(|i| i as u32).collect();
    let sw32_gb = bench_gb_s(u32s.len() * 4, iters, || swab_u32(black_box(&mut u32s)));
    let mut u64s: Vec<u64> = (0..n / 2).map(|i| i as u64).collect();
    let sw64_gb = bench_gb_s(u64s.len() * 8, iters, || swab_u64(black_box(&mut u64s)));

    let adler_gb = bench_gb_s(bytes.len(), iters, || {
        black_box(adler32(1, black_box(&bytes)));
    });
    let crc_gb = bench_gb_s(bytes.len(), iters, || {
        black_box(crc32_ieee(0, black_box(&bytes)));
    });

    let p8_enc_s3 = bench_gb_s(bytes.len(), iters, || {
        encode_horizontal_u8(black_box(&mut bytes), 3);
    });
    let p8_dec_s3 = bench_gb_s(bytes.len(), iters, || {
        decode_horizontal_u8(black_box(&mut bytes), 3);
    });
    let p8_dec_s4 = bench_gb_s(bytes.len(), iters, || {
        decode_horizontal_u8(black_box(&mut bytes), 4);
    });
    let p16_enc = bench_gb_s(u16s.len() * 2, iters, || {
        encode_horizontal_u16(black_box(&mut u16s), 3);
    });
    let p16_dec = bench_gb_s(u16s.len() * 2, iters, || {
        decode_horizontal_u16(black_box(&mut u16s), 3);
    });
    let p32_enc = bench_gb_s(u32s.len() * 4, iters, || {
        encode_horizontal_u32(black_box(&mut u32s), 1);
    });
    let p32_dec = bench_gb_s(u32s.len() * 4, iters, || {
        decode_horizontal_u32(black_box(&mut u32s), 1);
    });

    let fp_in = vec![0x3Fu8; n * 4];
    let mut fp_enc = vec![0u8; n * 4];
    let mut fp_out = vec![0u8; n * 4];
    let fp_e = bench_gb_s(fp_in.len(), iters, || {
        encode_fp_predictor(black_box(&fp_in), black_box(&mut fp_enc), 4, 3, true).unwrap();
    });
    let fp_d = bench_gb_s(fp_in.len(), iters, || {
        decode_fp_predictor(black_box(&mut fp_enc), black_box(&mut fp_out), 4, 3, true).unwrap();
    });

    let ycbcr = vec![128u8; n * 3];
    let mut rgba = vec![0u8; n * 4];
    let y2r = bench_gb_s(ycbcr.len(), iters, || {
        ycbcr_to_rgba_row(black_box(&ycbcr), black_box(&mut rgba)).unwrap();
    });
    let mut rgb_out = vec![0u8; n * 3];
    let r2y = bench_gb_s(rgb_out.len(), iters, || {
        rgb_to_ycbcr_row(black_box(&ycbcr), black_box(&mut rgb_out)).unwrap();
    });

    // JPEG SIMD kernels
    let zz: [usize; 64] = core::array::from_fn(|i| i);
    let q_tbl = [16u16; 64];
    let fqt = FastQuantTable::new(&q_tbl);
    let coeffs_i32 = [12i32; 64];
    let mut idct_u8_out = [0u8; 64];
    let idct_u8_gb = bench_gb_s(64 * 16, iters, || {
        for _ in 0..16 {
            idct8x8_u8(
                black_box(&coeffs_i32),
                black_box(&q_tbl),
                black_box(&mut idct_u8_out),
                8,
            );
        }
    });
    let mut idct_u12_out = [0u16; 64];
    let idct_u12_gb = bench_gb_s(128 * 16, iters, || {
        for _ in 0..16 {
            idct8x8_u12(
                black_box(&coeffs_i32),
                black_box(&q_tbl),
                black_box(&mut idct_u12_out),
                8,
            );
        }
    });
    let samples_u8 = [128u8; 64];
    let mut fdct_zz = [0i16; 64];
    let fdct_u8_gb = bench_gb_s(64 * 16, iters, || {
        for _ in 0..16 {
            fdct8x8_quant_u8(
                black_box(&samples_u8),
                black_box(&fqt),
                black_box(&mut fdct_zz),
                black_box(&zz),
            );
        }
    });
    let py = vec![128u8; n];
    let pcb = vec![120u8; n];
    let pcr = vec![140u8; n];
    let jp_y2r = bench_gb_s(n * 3, iters, || {
        jpeg_ycbcr_to_rgb_planar(
            black_box(&py),
            black_box(&pcb),
            black_box(&pcr),
            black_box(&mut rgb_out),
        );
    });
    let (mut oy, mut ocb, mut ocr) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
    let jp_r2y = bench_gb_s(n * 3, iters, || {
        jpeg_rgb_to_ycbcr_planar(
            black_box(&rgb_out),
            black_box(&mut oy),
            black_box(&mut ocb),
            black_box(&mut ocr),
        );
    });
    let ds_in = vec![128u8; n * 2];
    let mut up_out = vec![0u8; n * 2];
    let mut ds_out = vec![0u8; n];
    let jp_up = bench_gb_s(n * 2, iters, || {
        upsample_h2v2_fancy_row(black_box(&py), black_box(&pcb), black_box(&mut up_out));
    });
    let jp_ds = bench_gb_s(n * 4, iters, || {
        downsample_h2v2_box_rows(
            black_box(&ds_in),
            black_box(&up_out),
            black_box(&mut ds_out),
        );
    });

    // WebP SIMD kernels
    let vp8_coeffs = [8i16; 16];
    let mut vp8_dst = [128u8; 64];
    let wp_idct = bench_gb_s(16 * 32, iters, || {
        for _ in 0..32 {
            vp8_idct4x4_add(black_box(&vp8_coeffs), black_box(&mut vp8_dst), 8);
        }
    });
    let vp8_res = [12i32; 16];
    let mut vp8_fdct_out = [0i32; 16];
    let wp_fdct = bench_gb_s(16 * 32, iters, || {
        for _ in 0..32 {
            vp8_fdct4x4(black_box(&vp8_res), black_box(&mut vp8_fdct_out));
        }
    });
    let mb_a = vec![100u8; 256];
    let mb_b = vec![110u8; 256];
    let wp_sad16 = bench_gb_s(512 * 16, iters, || {
        for _ in 0..16 {
            black_box(vp8_sad16x16(black_box(&mb_a), 16, black_box(&mb_b), 16));
        }
    });
    let wp_y2r = bench_gb_s(n * 4, iters, || {
        vp8_yuv_to_rgba_planar(
            black_box(&py),
            black_box(&pcb),
            black_box(&pcr),
            None,
            black_box(&mut rgba),
        );
    });
    let up_w = n / 2;
    let wp_up = bench_gb_s(n * 4, iters, || {
        vp8_upsample_row_420_to_rgba(
            black_box(&py),
            black_box(&pcb[..up_w]),
            black_box(&pcr[..up_w]),
            black_box(&pcb[..up_w]),
            black_box(&pcr[..up_w]),
            None,
            black_box(&mut rgba),
        );
    });
    let mut lpf_buf = vec![120u8; 32 * 32];
    let wp_lpfv = bench_gb_s(16 * 8 * 16, iters, || {
        for _ in 0..16 {
            vp8_lpf_mbv(black_box(&mut lpf_buf), 32, 16, 16, 40, 10, 2);
        }
    });
    let wp_lpfh = bench_gb_s(16 * 8 * 16, iters, || {
        for _ in 0..16 {
            vp8_lpf_mbh(black_box(&mut lpf_buf), 32, 16 * 32, 16, 40, 10, 2);
        }
    });

    println!(
        "reverse_bits={rev_gb:.2} swab16={sw16_gb:.2} swab32={sw32_gb:.2} swab64={sw64_gb:.2} \
         adler32={adler_gb:.2} crc32={crc_gb:.2} pred8_e_s3={p8_enc_s3:.2} pred8_d_s3={p8_dec_s3:.2} \
         pred8_d_s4={p8_dec_s4:.2} pred16_e={p16_enc:.2} pred16_d={p16_dec:.2} pred32_e={p32_enc:.2} \
         pred32_d={p32_dec:.2} fp_e={fp_e:.2} fp_d={fp_d:.2} ycbcr2rgba={y2r:.2} rgb2ycbcr={r2y:.2} \
         jp_idct8={idct_u8_gb:.2} jp_idct12={idct_u12_gb:.2} jp_fdct8={fdct_u8_gb:.2} \
         jp_y2r={jp_y2r:.2} jp_r2y={jp_r2y:.2} jp_up22={jp_up:.2} jp_ds22={jp_ds:.2} \
         wp_idct4={wp_idct:.2} wp_fdct4={wp_fdct:.2} wp_sad16={wp_sad16:.2} \
         wp_y2rgba={wp_y2r:.2} wp_up420={wp_up:.2} wp_lpfv={wp_lpfv:.2} wp_lpfh={wp_lpfh:.2} GB/s"
    );
}
