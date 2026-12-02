// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Safe integration tests for Stage 6 S1-T19 safety remediations (`SAFE-S1T19-W3R5-001..005`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use lerc_rs::{AddCompression, CodecVersion, Lerc2Header, LercParameters, compress_tiff_lerc};
use libtiff_core::{
    ByteOrder, Codec, CodecOptionValue, CodecParams, DeflateCodec, FillOrder, LercCodec,
    OpenOptions, Photometric, PlanarConfig, PredictorKind, RasterCodec, SampleFormat, TiffError,
    WebpCodec, compression, tag_ids,
};
use webp_rs::{EncodeOptions, PixelFormat, encode_with_options};

#[allow(clippy::too_many_arguments)]
fn make_params(
    comp: u16,
    w: u32,
    h: u32,
    spp: u16,
    bps: u16,
    sf: SampleFormat,
    ph: Photometric,
    opts: OpenOptions,
) -> CodecParams {
    CodecParams {
        compression: comp,
        image_width: w,
        image_length: h,
        rows_per_strip: h,
        tile_width: 0,
        tile_length: 0,
        is_tiled: false,
        bits_per_sample: bps,
        samples_per_pixel: spp,
        planar_config: PlanarConfig::Contig,
        fill_order: FillOrder::Msb2Lsb,
        byte_order: ByteOrder::native(),
        photometric: ph,
        sample_format: sf,
        predictor: PredictorKind::None,
        row_bytes: 0,
        alloc_tracker: None,
        open_options: opts,
    }
}

#[allow(clippy::needless_pass_by_value)]
fn assert_alloc_err<T: core::fmt::Debug>(res: libtiff_core::common::Result<T>) {
    assert!(
        matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
        "expected AllocationLimitExceeded, got {res:?}"
    );
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (*seed >> 32) as u32
}

fn craft_lerc2_large_mbs_blob(
    version: CodecVersion,
    dt: lerc_rs::DataType,
    n_depth: usize,
) -> Vec<u8> {
    let hdr = Lerc2Header {
        version,
        checksum: 0,
        n_rows: 256,
        n_cols: 256,
        n_depth,
        num_valid_pixel: 65_536,
        micro_block_size: 256,
        blob_size: 0,
        data_type: dt,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: false,
        max_z_error: 0.0,
        z_min: 0.0,
        z_max: 5.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: 0,
        mask_offset: 0,
    };
    let mut blob = Vec::new();
    hdr.write(&mut blob).unwrap();
    if n_depth > 1 {
        let dt_sz = dt.byte_size();
        for _ in 0..n_depth {
            blob.extend(core::iter::repeat_n(0u8, dt_sz));
        }
        for _ in 0..n_depth {
            let mut v = vec![0u8; dt_sz];
            v[0] = 5;
            blob.extend_from_slice(&v);
        }
    }
    if dt == lerc_rs::DataType::Byte || dt == lerc_rs::DataType::Char {
        blob.push(0);
    }
    for _ in 0..n_depth {
        blob.push(0xC3);
        blob.push(2);
    }
    Lerc2Header::patch_size_and_checksum(version, &mut blob).unwrap();
    blob
}

fn make_webp_pixels(width: u32, height: u32, ch: usize, kind: &str) -> Vec<u8> {
    let px_count = (width as usize) * (height as usize);
    let mut out = vec![0u8; px_count * ch];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (u64::from(width) << 16) ^ u64::from(height);
    for row in 0..height as usize {
        for col in 0..width as usize {
            let idx = row * (width as usize) + col;
            let (r, g, b, a) = match kind {
                "noise" => (
                    (lcg(&mut seed) & 0xff) as u8,
                    (lcg(&mut seed) & 0xff) as u8,
                    (lcg(&mut seed) & 0xff) as u8,
                    ((lcg(&mut seed) & 0xfe) | 1) as u8,
                ),
                "cache1024" => (
                    ((col * 17 + row * 31 + (idx >> 2)) & 0xff) as u8,
                    ((col * 23 + row * 7 + (col & 3) * 19) & 0xff) as u8,
                    ((col * 11 + row * 19 + (row & 7) * 13) & 0xff) as u8,
                    (128 + ((col * 5 + row * 9) & 0x7f)) as u8,
                ),
                _ => (
                    ((col * 7 + row * 3) & 0xff) as u8,
                    ((col * 3 + row * 11) & 0xff) as u8,
                    (((col ^ row) * 5) & 0xff) as u8,
                    200u8.wrapping_add(((col + row) & 0x3f) as u8),
                ),
            };
            let off = idx * ch;
            out[off] = r;
            out[off + 1] = g;
            out[off + 2] = b;
            if ch == 4 {
                out[off + 3] = a;
            }
        }
    }
    out
}

#[test]
fn s1t19_w3r5_001_lerc2_micro_block_size_and_bitplane_prev_row() {
    // 1. L2V6 u8 256x256 d=1 mbs=256 (99 B crafted payload)
    let b1 = craft_lerc2_large_mbs_blob(CodecVersion::Lerc2V6, lerc_rs::DataType::Byte, 1);
    assert!(b1.len() <= 104);
    let p1_rej = make_params(
        compression::LERC,
        256,
        256,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(70_000),
            max_cumulated_mem_alloc: Some(90_000),
            ..OpenOptions::default()
        },
    );
    let mut out1 = vec![0u8; 65_536];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p1_rej, &b1, &mut out1));
    let mut p1_ok = p1_rej;
    p1_ok.open_options.max_single_mem_alloc = Some(270_000);
    p1_ok.open_options.max_cumulated_mem_alloc = Some(450_000);
    assert!(
        !matches!(
            LercCodec::new().decode_strip_or_tile(&p1_ok, &b1, &mut out1),
            Err(TiffError::AllocationLimitExceeded { .. })
        ),
        "b1 should clear allocation gate under generous cap"
    );

    // 2. L2V6 u8 256x256 d=2 mbs=256 (102 B crafted payload)
    let b2 = craft_lerc2_large_mbs_blob(CodecVersion::Lerc2V6, lerc_rs::DataType::Byte, 2);
    assert!(b2.len() <= 112);
    let p2_rej = make_params(
        compression::LERC,
        256,
        256,
        2,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(140_000),
            max_cumulated_mem_alloc: Some(160_000),
            ..OpenOptions::default()
        },
    );
    let mut out2 = vec![0u8; 131_072];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p2_rej, &b2, &mut out2));
    let mut p2_ok = p2_rej;
    p2_ok.open_options.max_single_mem_alloc = Some(270_000);
    p2_ok.open_options.max_cumulated_mem_alloc = Some(900_000);
    assert!(
        !matches!(
            LercCodec::new().decode_strip_or_tile(&p2_ok, &b2, &mut out2),
            Err(TiffError::AllocationLimitExceeded { .. })
        ),
        "b2 should clear allocation gate under generous cap"
    );

    // 3. L2V5 i32 256x256 d=2 mbs=256
    let b3 = craft_lerc2_large_mbs_blob(CodecVersion::Lerc2V5, lerc_rs::DataType::Int, 2);
    let p3_rej = make_params(
        compression::LERC,
        256,
        256,
        2,
        32,
        SampleFormat::Int,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(550_000),
            max_cumulated_mem_alloc: Some(600_000),
            ..OpenOptions::default()
        },
    );
    let mut out3 = vec![0u8; 524_288];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p3_rej, &b3, &mut out3));
    let mut p3_ok = p3_rej;
    p3_ok.open_options.max_single_mem_alloc = Some(550_000);
    p3_ok.open_options.max_cumulated_mem_alloc = Some(1_700_000);
    assert!(
        !matches!(
            LercCodec::new().decode_strip_or_tile(&p3_ok, &b3, &mut out3),
            Err(TiffError::AllocationLimitExceeded { .. })
        ),
        "b3 should clear allocation gate under generous cap"
    );

    // 4. L2V6 f64 65536x1 BitPlane (prev_row = bp_cols * 8 = 524_288 B)
    let f64_vals: Vec<f64> = (0..65_536usize)
        .map(|i| ((i % 97) as f64) * 0.125 + (i as f64) * 0.0001)
        .collect();
    let f64_bytes: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let bp_blob = compress_tiff_lerc(
        &f64_vals,
        1,
        65_536,
        1,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V6,
            max_z_error: 0.0,
            add_compression: AddCompression::None,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p4_rej = make_params(
        compression::LERC,
        65_536,
        1,
        1,
        64,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(530_000),
            max_cumulated_mem_alloc: Some(1_100_000),
            ..OpenOptions::default()
        },
    );
    let mut out4 = vec![0u8; 524_288];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p4_rej, &bp_blob, &mut out4));
    let mut p4_ok = p4_rej;
    p4_ok.open_options.max_cumulated_mem_alloc = Some(1_650_000);
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p4_ok, &bp_blob, &mut out4)
            .unwrap(),
        524_288
    );
    assert_eq!(out4, f64_bytes);

    // 5. L2V6 f32 n_depth=2 BitPlane covers bp_cols = info.n_depth branch in reserve_decode_work.
    let f32_vals: Vec<f32> = (0..128 * 64 * 2)
        .map(|i| ((i % 53) as f32) * 0.125 + (i as f32) * 0.001)
        .collect();
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let bp_nd = compress_tiff_lerc(
        &f32_vals,
        2,
        128,
        64,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V6,
            max_z_error: 0.0,
            add_compression: AddCompression::None,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p5_ok = make_params(
        compression::LERC,
        128,
        64,
        2,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(100_000),
            max_cumulated_mem_alloc: Some(250_000),
            ..OpenOptions::default()
        },
    );
    let mut out5 = vec![0u8; f32_bytes.len()];
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p5_ok, &bp_nd, &mut out5)
            .unwrap(),
        f32_bytes.len()
    );
    assert_eq!(out5, f32_bytes);
}

#[test]
fn s1t19_w3r5_002_and_003_deflate_zlib_and_lerc_secondary_budgets() {
    // SAFE-S1T19-W3R5-003: DeflateCodec DEFLATE_SUBCODEC_ZLIB engine workspace reservations.
    for (sz, rej_s, rej_c, ok_s, ok_c) in [
        (64usize, 4_096u64, 4_096u64, 200_000u64, 760_000u64),
        (4_096, 16_384, 16_384, 200_000, 760_000),
        (65_536, 150_000, 150_000, 200_000, 820_000),
        (140_000, 131_072, 750_000, 262_144, 1_100_000),
    ] {
        let inp: Vec<u8> = (0..sz).map(|i| ((i * 73) ^ (i >> 3)) as u8).collect();
        let mut dc = DeflateCodec::adobe_deflate();
        dc.set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(0))
            .unwrap();
        let p_rej = make_params(
            compression::ADOBE_DEFLATE,
            sz as u32,
            1,
            1,
            8,
            SampleFormat::Uint,
            Photometric::MinIsBlack,
            OpenOptions {
                max_single_mem_alloc: Some(rej_s),
                max_cumulated_mem_alloc: Some(rej_c),
                ..OpenOptions::default()
            },
        );
        assert_alloc_err(dc.encode_strip_or_tile(&p_rej, &inp, &mut Vec::new()));

        let mut p_ok = p_rej;
        p_ok.open_options.max_single_mem_alloc = Some(ok_s);
        p_ok.open_options.max_cumulated_mem_alloc = Some(ok_c);
        let mut out = Vec::new();
        dc.encode_strip_or_tile(&p_ok, &inp, &mut out).unwrap();
        let mut dec = vec![0u8; sz];
        assert_eq!(dc.decode_strip_or_tile(&p_ok, &out, &mut dec).unwrap(), sz);
        assert_eq!(dec, inp);
    }

    // SAFE-S1T19-W3R5-002 (1) crafted Zstd-LERC1 32768x32768 under 40K/64K
    let mut fake_l1 = Vec::from(&b"CntZImage "[..]);
    fake_l1.extend_from_slice(&11i32.to_le_bytes());
    fake_l1.extend_from_slice(&8i32.to_le_bytes());
    fake_l1.extend_from_slice(&32768i32.to_le_bytes());
    fake_l1.extend_from_slice(&32768i32.to_le_bytes());
    fake_l1.resize(66, 0);
    let zfake = zstd_rs::compress(&fake_l1, 3).unwrap();
    let p_fake = make_params(
        compression::LERC,
        16,
        16,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(40_000),
            max_cumulated_mem_alloc: Some(64_000),
            ..OpenOptions::default()
        },
    );
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_fake, &zfake, &mut [0u8; 256]));

    // (2)(3)(4) Valid 64x32 f32, 32x32 f32, 128x128 f32 L2V4 Zstd decode
    let d64_f32: Vec<f32> = (0..64 * 32)
        .map(|i| ((i * 29) & 0xff) as f32 * 0.25)
        .collect();
    let z64 = compress_tiff_lerc(
        &d64_f32,
        1,
        64,
        32,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V4,
            add_compression: AddCompression::Zstd,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p_64_rej = make_params(
        compression::LERC,
        64,
        32,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(40_000),
            max_cumulated_mem_alloc: Some(64_000),
            ..OpenOptions::default()
        },
    );
    let mut dec64 = vec![0u8; 64 * 32 * 4];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_64_rej, &z64, &mut dec64));
    let mut p_64_ok = p_64_rej;
    p_64_ok.open_options.max_single_mem_alloc = Some(135_168);
    p_64_ok.open_options.max_cumulated_mem_alloc = Some(360_000);
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_64_ok, &z64, &mut dec64)
            .unwrap(),
        dec64.len()
    );
    let mut s = 0x5555_6666_7777_8888u64;
    let d128_f32: Vec<f32> = (0..128 * 128)
        .map(|_| ((lcg(&mut s) & 0xffff) as f32) * 0.125)
        .collect();
    let d128_bytes: Vec<u8> = d128_f32.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let z128 = compress_tiff_lerc(
        &d128_f32,
        1,
        128,
        128,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V4,
            add_compression: AddCompression::Zstd,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p_128_rej = make_params(
        compression::LERC,
        128,
        128,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(325_103),
            ..OpenOptions::default()
        },
    );
    let mut dec128 = vec![0u8; d128_bytes.len()];
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_128_rej, &z128, &mut dec128));
    let mut p_128_ok = p_128_rej;
    p_128_ok.open_options.max_single_mem_alloc = Some(135_168);
    p_128_ok.open_options.max_cumulated_mem_alloc = Some(500_000);
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_128_ok, &z128, &mut dec128)
            .unwrap(),
        d128_bytes.len()
    );
    assert_eq!(dec128, d128_bytes);

    // (5a) 128x128 i8 L2V6 Deflate enc, (5b) 1000x7 f32 LERC1 Deflate enc, (5c) est_blob > 131_072 Deflate enc
    let di8: Vec<u8> = (0..128 * 128).map(|_| (lcg(&mut s) & 0xff) as u8).collect();
    let mut lc_i8 = LercCodec::new();
    lc_i8
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(6))
        .unwrap();
    lc_i8
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(1))
        .unwrap();
    let p_i8_rej = make_params(
        compression::LERC,
        128,
        128,
        1,
        8,
        SampleFormat::Int,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(367_215),
            ..OpenOptions::default()
        },
    );
    assert_alloc_err(lc_i8.encode_strip_or_tile(&p_i8_rej, &di8, &mut Vec::new()));
    let mut p_i8_ok = p_i8_rej;
    p_i8_ok.open_options.max_single_mem_alloc = Some(200_000);
    p_i8_ok.open_options.max_cumulated_mem_alloc = Some(840_000);
    let mut enc_i8 = Vec::new();
    lc_i8
        .encode_strip_or_tile(&p_i8_ok, &di8, &mut enc_i8)
        .unwrap();

    let dl1: Vec<u8> = (0..7000)
        .flat_map(|_| f32::from_bits(lcg(&mut s) & 0x3f80_ffff).to_ne_bytes())
        .collect();
    let mut lc_l1 = LercCodec::new();
    lc_l1
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(0))
        .unwrap();
    lc_l1
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(1))
        .unwrap();
    let p_l1_rej = make_params(
        compression::LERC,
        1000,
        7,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(414_196),
            ..OpenOptions::default()
        },
    );
    assert_alloc_err(lc_l1.encode_strip_or_tile(&p_l1_rej, &dl1, &mut Vec::new()));
    let mut p_l1_ok = p_l1_rej;
    p_l1_ok.open_options.max_single_mem_alloc = Some(200_000);
    p_l1_ok.open_options.max_cumulated_mem_alloc = Some(880_000);
    lc_l1
        .encode_strip_or_tile(&p_l1_ok, &dl1, &mut Vec::new())
        .unwrap();

    // (5c) Large LERC-Deflate encode (est_blob > 131_072 covers slot 0 doubling) + decode mem_cap / ratio_cap branches.
    let big_d: Vec<u8> = (0..512 * 128)
        .map(|i| ((i * 37) ^ (i >> 5)) as u8)
        .collect();
    let p_big_deflate = make_params(
        compression::LERC,
        512,
        128,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(300_000),
            max_cumulated_mem_alloc: Some(1_500_000),
            ..OpenOptions::default()
        },
    );
    let mut big_enc = Vec::new();
    lc_i8
        .encode_strip_or_tile(&p_big_deflate, &big_d, &mut big_enc)
        .unwrap();
    let mut big_dec = vec![0u8; big_d.len()];
    let mut p_def_mem = p_big_deflate.clone();
    p_def_mem.open_options.max_cumulated_mem_alloc = Some(100_000);
    assert_alloc_err(LercCodec::new().decode_strip_or_tile(&p_def_mem, &big_enc, &mut big_dec));
    // Ratio-limited (mem_cap = None) Deflate-LERC decompression rejects via CodecError/CompressionBomb.
    let mut bomb_dc = DeflateCodec::adobe_deflate();
    bomb_dc
        .set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(0))
        .unwrap();
    let mut bomb_deflate = Vec::new();
    bomb_dc
        .encode_strip_or_tile(
            &make_params(
                compression::ADOBE_DEFLATE,
                512,
                1,
                1,
                8,
                SampleFormat::Uint,
                Photometric::MinIsBlack,
                OpenOptions::default(),
            ),
            &[0u8; 512],
            &mut bomb_deflate,
        )
        .unwrap();
    let mut bomb_out = vec![0u8; bomb_deflate.len() * 2];
    let p_def_ratio = make_params(
        compression::LERC,
        bomb_out.len() as u32,
        1,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(1_000_000),
            max_cumulated_mem_alloc: Some(2_000_000),
            max_compression_ratio: Some(3.0),
            ..OpenOptions::default()
        },
    );
    assert!(matches!(
        LercCodec::new().decode_strip_or_tile(&p_def_ratio, &bomb_deflate, &mut bomb_out),
        Err(TiffError::CodecError(_) | TiffError::CompressionBomb { .. })
    ));
    let mut p_big_dec = p_big_deflate;
    p_big_dec.open_options.max_compression_ratio = None;
    assert_eq!(
        LercCodec::new()
            .decode_strip_or_tile(&p_big_dec, &big_enc, &mut big_dec)
            .unwrap(),
        big_d.len()
    );
    assert_eq!(big_dec, big_d);

    // (6) 128x128 f32 L2V2 Zstd enc + 200x200 u8 DoubleFast s=15 && h=16 promotion coverage
    let mut lc_z2 = LercCodec::new();
    lc_z2
        .set_option(tag_ids::LERC_VERSION, &CodecOptionValue::U32(2))
        .unwrap();
    lc_z2
        .set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(2))
        .unwrap();
    let p_z2_rej = make_params(
        compression::LERC,
        128,
        128,
        1,
        32,
        SampleFormat::IeeeFp,
        Photometric::MinIsBlack,
        OpenOptions {
            max_cumulated_mem_alloc: Some(1_466_402),
            ..OpenOptions::default()
        },
    );
    assert_alloc_err(lc_z2.encode_strip_or_tile(&p_z2_rej, &d128_bytes, &mut Vec::new()));
    let mut p_z2_ok = p_z2_rej;
    p_z2_ok.open_options.max_single_mem_alloc = Some(524_288);
    p_z2_ok.open_options.max_cumulated_mem_alloc = Some(1_720_000);
    let mut enc_z2 = Vec::new();
    lc_z2
        .encode_strip_or_tile(&p_z2_ok, &d128_bytes, &mut enc_z2)
        .unwrap();

    // 200x200 u8 -> est_blob in 32_769..=65_536 so clamp_hash(17) == 16 triggers `if s == 15 && h == 16`
    let d200 = vec![5u8; 200 * 200];
    let p_200 = make_params(
        compression::LERC,
        200,
        200,
        1,
        8,
        SampleFormat::Uint,
        Photometric::MinIsBlack,
        OpenOptions {
            max_single_mem_alloc: Some(1_000_000),
            max_cumulated_mem_alloc: Some(2_000_000),
            ..OpenOptions::default()
        },
    );
    lc_z2
        .encode_strip_or_tile(&p_200, &d200, &mut Vec::new())
        .unwrap();
}

#[test]
fn s1t19_w3r5_004_and_005_webp_meta_hbits_slabs_and_decode_workspace() {
    // 16383x2 and 2x16383 LL lvl=50 roundtrips + 16383x2 lossy RGBA lvl=75
    for (w, h, ll, lvl, kind, s_cap, c_cap) in [
        (
            16_383u32,
            2u32,
            true,
            50i32,
            "cache1024",
            1_048_714u64,
            4_522_306u64,
        ),
        (2, 16_383, true, 50, "cache1024", 1_048_714, 4_522_116),
        (16_383, 2, false, 75, "cache1024", 2_097_235, 7_000_000),
        (31, 31, false, 75, "noise", 65_600, 250_000),
        (30, 16, true, 75, "cache1024", 65_600, 300_000),
    ] {
        let pix = make_webp_pixels(w, h, 4, kind);
        let mut wc = WebpCodec::new();
        wc.set_option(
            tag_ids::WEBP_LOSSLESS,
            &CodecOptionValue::U32(u32::from(ll)),
        )
        .unwrap();
        wc.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(lvl))
            .unwrap();
        let p = make_params(
            compression::WEBP,
            w,
            h,
            4,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(s_cap),
                max_cumulated_mem_alloc: Some(c_cap),
                ..OpenOptions::default()
            },
        );
        let mut enc = Vec::new();
        wc.encode_strip_or_tile(&p, &pix, &mut enc).unwrap();
        let mut dec = vec![0u8; pix.len()];
        assert_eq!(
            wc.decode_strip_or_tile(
                &make_params(
                    compression::WEBP,
                    w,
                    h,
                    4,
                    8,
                    SampleFormat::Uint,
                    Photometric::Rgb,
                    OpenOptions::default()
                ),
                &enc,
                &mut dec
            )
            .unwrap(),
            pix.len()
        );
        if ll {
            assert_eq!(dec, pix);
        }
    }

    // Sub-64K slab doubling tight rejections + 1024x512 choose_meta_hbits pixels >= 524_288
    let p_30x16_rej = make_params(
        compression::WEBP,
        30,
        16,
        4,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        OpenOptions {
            max_single_mem_alloc: Some(35_000),
            max_cumulated_mem_alloc: Some(200_000),
            ..OpenOptions::default()
        },
    );
    let mut wc_ll75 = WebpCodec::new();
    wc_ll75
        .set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::U32(1))
        .unwrap();
    wc_ll75
        .set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(75))
        .unwrap();
    assert_alloc_err(wc_ll75.encode_strip_or_tile(
        &p_30x16_rej,
        &make_webp_pixels(30, 16, 4, "cache1024"),
        &mut Vec::new(),
    ));

    let p_big = make_params(
        compression::WEBP,
        1024,
        512,
        4,
        8,
        SampleFormat::Uint,
        Photometric::Rgb,
        OpenOptions {
            max_single_mem_alloc: Some(10_000_000),
            max_cumulated_mem_alloc: Some(40_000_000),
            ..OpenOptions::default()
        },
    );
    let pix_big = make_webp_pixels(1024, 512, 4, "cache1024");
    let mut enc_big = Vec::new();
    wc_ll75
        .encode_strip_or_tile(&p_big, &pix_big, &mut enc_big)
        .unwrap();

    // SAFE-S1T19-W3R5-005: decode workspace single_only and wide-strip ring/lossless caps
    let pix1 = make_webp_pixels(16_383, 1, 3, "grad");
    let enc1 = encode_with_options(
        &pix1,
        16_383,
        1,
        16_383 * 3,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: false,
            quality: 75.0,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let mut out1 = vec![0u8; 16_383 * 3];
    assert_alloc_err(WebpCodec::new().decode_strip_or_tile(
        &make_params(
            compression::WEBP,
            16_383,
            1,
            3,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(60_000),
                ..OpenOptions::default()
            },
        ),
        &enc1,
        &mut out1,
    ));
    assert_alloc_err(WebpCodec::new().decode_strip_or_tile(
        &make_params(
            compression::WEBP,
            16_383,
            1,
            3,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(580_000),
                max_cumulated_mem_alloc: Some(580_000),
                ..OpenOptions::default()
            },
        ),
        &enc1,
        &mut out1,
    ));
    assert_eq!(
        WebpCodec::new()
            .decode_strip_or_tile(
                &make_params(
                    compression::WEBP,
                    16_383,
                    1,
                    3,
                    8,
                    SampleFormat::Uint,
                    Photometric::Rgb,
                    OpenOptions {
                        max_single_mem_alloc: Some(400_000),
                        max_cumulated_mem_alloc: Some(860_000),
                        ..OpenOptions::default()
                    },
                ),
                &enc1,
                &mut out1,
            )
            .unwrap(),
        16_383 * 3
    );

    let pix2 = make_webp_pixels(512, 512, 3, "grad");
    let enc2 = encode_with_options(
        &pix2,
        512,
        512,
        512 * 3,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: true,
            level: 5,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let mut out2 = vec![0u8; 512 * 512 * 3];
    assert_alloc_err(WebpCodec::new().decode_strip_or_tile(
        &make_params(
            compression::WEBP,
            512,
            512,
            3,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(800_000),
                ..OpenOptions::default()
            },
        ),
        &enc2,
        &mut out2,
    ));
    assert_eq!(
        WebpCodec::new()
            .decode_strip_or_tile(
                &make_params(
                    compression::WEBP,
                    512,
                    512,
                    3,
                    8,
                    SampleFormat::Uint,
                    Photometric::Rgb,
                    OpenOptions {
                        max_single_mem_alloc: Some(1_100_000),
                        max_cumulated_mem_alloc: Some(2_700_000),
                        ..OpenOptions::default()
                    },
                ),
                &enc2,
                &mut out2,
            )
            .unwrap(),
        512 * 512 * 3
    );

    // 64x64 lossy RGBA decode exercises alpha_extra > 0 (`decode_alph` argb = 16_384 > vp8 rings).
    let pix_la = make_webp_pixels(64, 64, 4, "grad");
    let enc_la = encode_with_options(
        &pix_la,
        64,
        64,
        64 * 4,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: false,
            quality: 75.0,
            alpha_compression: true,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let mut out_la = vec![0u8; 64 * 64 * 4];
    assert_alloc_err(WebpCodec::new().decode_strip_or_tile(
        &make_params(
            compression::WEBP,
            64,
            64,
            4,
            8,
            SampleFormat::Uint,
            Photometric::Rgb,
            OpenOptions {
                max_single_mem_alloc: Some(12_000),
                ..OpenOptions::default()
            },
        ),
        &enc_la,
        &mut out_la,
    ));
    assert_eq!(
        WebpCodec::new()
            .decode_strip_or_tile(
                &make_params(
                    compression::WEBP,
                    64,
                    64,
                    4,
                    8,
                    SampleFormat::Uint,
                    Photometric::Rgb,
                    OpenOptions {
                        max_single_mem_alloc: Some(20_000),
                        max_cumulated_mem_alloc: Some(64_000),
                        ..OpenOptions::default()
                    },
                ),
                &enc_la,
                &mut out_la,
            )
            .unwrap(),
        64 * 64 * 4
    );
}
