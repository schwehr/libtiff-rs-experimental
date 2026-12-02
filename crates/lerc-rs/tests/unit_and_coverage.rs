// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, corner-case, error-path, and malformed-stream tests for `lerc-rs`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use lerc_rs::bitstuffer::{
    BitStuffFlavor, bit_width_for_max, bitstuff_decode, bitstuff_encode, rle_compress_mask,
    rle_decode_bytes, rle_decompress_mask, rle_encode_bytes,
};
use lerc_rs::error::{checked_alloc_bytes, checked_total_values};
use lerc_rs::header::{LERC1_IMAGE_TYPE_CNT_Z, LERC1_MAGIC, LERC1_VERSION};
use lerc_rs::huffman::{
    HuffmanTable, compute_u8_deltas, decode_huffman_raw, decode_huffman_u8, encode_huffman_raw,
    try_encode_huffman_u8,
};
use lerc_rs::lerc1::{decode_lerc1, encode_lerc1, inspect_blob};
use lerc_rs::{
    AddCompression, CodecVersion, DEFAULT_MAX_ALLOC_BYTES, DataType, ErrCode, Lerc1Header,
    Lerc2Header, LercError, LercParameters, LercSample, compress_additional, compress_tiff_lerc,
    compress_tiff_lerc_4d, decode, decode_4d, decode_to_f64, decode_to_f64_4d,
    decompress_additional, decompress_tiff_lerc, decompress_tiff_lerc_4d,
    decompress_tiff_lerc_to_f64, decompress_tiff_lerc_to_f64_4d, encode, encode_4d, fletcher32,
    get_data_ranges, parse_blob_info,
};

#[test]
fn error_types_display_errcode_and_checked_math() {
    let errors = [
        (LercError::WrongParam("bad"), ErrCode::WrongParam),
        (
            LercError::BufferTooSmall {
                needed: 10,
                available: 4,
            },
            ErrCode::BufferTooSmall,
        ),
        (LercError::NaN, ErrCode::NaN),
        (LercError::HasNoData, ErrCode::HasNoData),
        (LercError::Truncated("eof"), ErrCode::Failed),
        (LercError::InvalidHeader("hdr"), ErrCode::Failed),
        (
            LercError::ChecksumMismatch {
                expected: 1,
                actual: 2,
            },
            ErrCode::Failed,
        ),
        (LercError::UnsupportedVersion(99), ErrCode::Failed),
        (LercError::Overflow("ovf"), ErrCode::WrongParam),
        (
            LercError::AllocationLimit {
                requested: 100,
                limit: 50,
            },
            ErrCode::Failed,
        ),
        (LercError::CorruptData("bad"), ErrCode::Failed),
        (LercError::Compression("cmp"), ErrCode::Failed),
    ];

    for (err, code) in &errors {
        assert_eq!(err.err_code(), *code);
        assert!(!err.to_string().is_empty());
    }

    assert_eq!(checked_total_values(1, 2, 3, 4).unwrap(), 24);
    assert!(matches!(
        checked_total_values(0, 2, 3, 4).unwrap_err(),
        LercError::WrongParam(_)
    ));
    assert!(matches!(
        checked_total_values(1, usize::MAX, 2, 1).unwrap_err(),
        LercError::Overflow(_)
    ));
    assert!(matches!(
        checked_total_values(usize::MAX, 1, 2, 1).unwrap_err(),
        LercError::Overflow(_)
    ));
    assert!(matches!(
        checked_total_values(1, 1, usize::MAX / 2 + 1, 2).unwrap_err(),
        LercError::Overflow(_)
    ));

    assert_eq!(checked_alloc_bytes(4, 8, 64).unwrap(), 32);
    assert!(matches!(
        checked_alloc_bytes(usize::MAX, 2, usize::MAX).unwrap_err(),
        LercError::Overflow(_)
    ));
    assert!(matches!(
        checked_alloc_bytes(10, 10, 50).unwrap_err(),
        LercError::AllocationLimit { .. }
    ));
}

#[test]
fn header_types_versions_and_corrupt_header_rejection() {
    assert_eq!(
        DataType::from_u32(8).unwrap_err().err_code(),
        ErrCode::WrongParam
    );
    for (c_ver, expected) in [
        (-1, CodecVersion::Lerc2V6),
        (0, CodecVersion::Lerc1),
        (2, CodecVersion::Lerc2V2),
        (3, CodecVersion::Lerc2V3),
        (4, CodecVersion::Lerc2V4),
        (5, CodecVersion::Lerc2V5),
        (6, CodecVersion::Lerc2V6),
    ] {
        assert_eq!(CodecVersion::from_c_version(c_ver).unwrap(), expected);
    }
    assert!(CodecVersion::from_c_version(1).is_err());
    assert!(CodecVersion::from_c_version(7).is_err());
    assert_eq!(CodecVersion::Lerc1.as_u32(), 0);
    assert_eq!(Lerc2Header::header_len(CodecVersion::Lerc1), 0);

    // LERC1Header write/parse + corrupt variants
    let valid_lerc1 = encode_lerc1(&[1.0, 2.0, 3.0, 4.0], 2, 2, None, 0.0).unwrap();
    assert!(Lerc1Header::parse(&valid_lerc1[..20]).is_err());
    let mut bad_magic = valid_lerc1.clone();
    bad_magic[0] = b'X';
    assert!(Lerc1Header::parse(&bad_magic).is_err());
    assert!(parse_blob_info(&bad_magic).is_err());

    let mut bad_ver = valid_lerc1.clone();
    bad_ver[10..14].copy_from_slice(&10i32.to_le_bytes());
    assert!(Lerc1Header::parse(&bad_ver).is_err());

    let mut bad_img_type = valid_lerc1.clone();
    bad_img_type[14..18].copy_from_slice(&9i32.to_le_bytes());
    assert!(Lerc1Header::parse(&bad_img_type).is_err());

    let mut bad_h = valid_lerc1.clone();
    bad_h[18..22].copy_from_slice(&0i32.to_le_bytes());
    assert!(Lerc1Header::parse(&bad_h).is_err());

    let mut bad_w = valid_lerc1.clone();
    bad_w[22..26].copy_from_slice(&(-1i32).to_le_bytes());
    assert!(Lerc1Header::parse(&bad_w).is_err());

    let mut bad_err = valid_lerc1.clone();
    bad_err[26..34].copy_from_slice(&(-0.5f64).to_le_bytes());
    assert!(Lerc1Header::parse(&bad_err).is_err());

    let mut bad_cnt_neg = valid_lerc1.clone();
    bad_cnt_neg[34..38].copy_from_slice(&(-1i32).to_le_bytes());
    assert!(Lerc1Header::parse(&bad_cnt_neg).is_err());

    let mut bad_z_trunc = valid_lerc1.clone();
    bad_z_trunc.pop();
    assert!(Lerc1Header::parse(&bad_z_trunc).is_err());

    let mut bad_z_hdr_trunc = valid_lerc1.clone();
    bad_z_hdr_trunc.truncate(55);
    assert!(Lerc1Header::parse(&bad_z_hdr_trunc).is_err());

    // Lerc2Header corruptions
    let valid_lerc2 = encode(
        &[1u16, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(Lerc2Header::parse(&valid_lerc2[..5], true).is_err());
    let mut b2 = valid_lerc2.clone();
    b2[0] = b'Z';
    assert!(Lerc2Header::parse(&b2, true).is_err());
    let mut b2_ver = valid_lerc2.clone();
    b2_ver[6..10].copy_from_slice(&99i32.to_le_bytes());
    assert!(Lerc2Header::parse(&b2_ver, true).is_err());
    assert!(Lerc2Header::parse(&valid_lerc2[..40], true).is_err());

    // Corrupted n_valid > n_pixels, bad blob_size, bad dataType, checksum mismatch
    let mut b2_nv = valid_lerc2.clone();
    b2_nv[26..30].copy_from_slice(&999i32.to_le_bytes());
    assert!(Lerc2Header::parse(&b2_nv, false).is_err());

    let mut b2_bs = valid_lerc2.clone();
    b2_bs[34..38].copy_from_slice(&99999i32.to_le_bytes());
    assert!(Lerc2Header::parse(&b2_bs, false).is_err());

    let mut b2_dt = valid_lerc2.clone();
    b2_dt[38..42].copy_from_slice(&(-1i32).to_le_bytes());
    assert!(Lerc2Header::parse(&b2_dt, false).is_err());

    let mut b2_csum = valid_lerc2.clone();
    b2_csum[10] ^= 0xff;
    assert!(matches!(
        Lerc2Header::parse(&b2_csum, true).unwrap_err(),
        LercError::ChecksumMismatch { .. }
    ));

    let mut b2_mask = valid_lerc2.clone();
    b2_mask[90..94].copy_from_slice(&999i32.to_le_bytes());
    assert!(Lerc2Header::parse(&b2_mask, false).is_err());

    // Header write error with Lerc1 passed to patch_size_and_checksum
    let mut dummy = vec![0u8; 64];
    assert!(Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc1, &mut dummy).is_err());

    // Odd-byte Fletcher32 coverage + large >360 word loop
    let odd_buf = vec![0xABu8; 901];
    assert_ne!(fletcher32(&odd_buf), 0);

    // Multi-band concatenation mismatch in parse_blob_info & get_data_ranges
    let band_a = encode(
        &[1u16, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let band_b = encode(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut mixed_dt = band_a.clone();
    mixed_dt.extend_from_slice(&band_b);
    assert!(parse_blob_info(&mixed_dt).is_err());

    let mut bad_trail = band_a.clone();
    bad_trail.extend_from_slice(b"NotLerc2!");
    assert_eq!(parse_blob_info(&bad_trail).unwrap().blob_size, band_a.len());

    // All-invalid band + get_data_ranges checks
    let mask_zero = [0u8; 4];
    let inv_v4 = encode(
        &[1i16, 2, 3, 4],
        1,
        2,
        2,
        1,
        1,
        Some(&mask_zero),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let inv_info = parse_blob_info(&inv_v4).unwrap();
    assert_eq!(inv_info.n_valid_pixels, 0);
    assert_eq!(inv_info.z_min, 0.0);
    let inv_dr = get_data_ranges(&inv_v4, 1, 1).unwrap();
    assert_eq!(inv_dr.mins, vec![0.0]);
    assert_eq!(inv_dr.maxs, vec![0.0]);

    assert!(get_data_ranges(&inv_v4, 0, 1).is_err());
    assert!(get_data_ranges(&inv_v4, usize::MAX, 2).is_err());
    assert!(get_data_ranges(&inv_v4, 2, 1).is_err());

    // V3 get_data_ranges & truncated per-depth ranges
    let v3_blob = encode(
        &[5u16, 10, 15, 20],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V3,
    )
    .unwrap();
    let v3_dr = get_data_ranges(&v3_blob, 1, 1).unwrap();
    assert_eq!(v3_dr.mins, vec![5.0]);
    assert_eq!(v3_dr.maxs, vec![20.0]);

    // Shared mask vs per-band mask get_data_ranges
    let m2 = [1u8, 0, 1, 1, 1, 1, 0, 1];
    let mb_mask = encode(
        &[1u8, 2, 3, 4, 5, 6, 7, 8],
        1,
        2,
        2,
        2,
        2,
        Some(&m2),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mb_dr = get_data_ranges(&mb_mask, 1, 2).unwrap();
    assert_eq!(mb_dr.mins, vec![1.0, 5.0]);
    assert_eq!(mb_dr.maxs, vec![4.0, 8.0]);

    let lerc1_dr = get_data_ranges(&valid_lerc1, 1, 1).unwrap();
    assert_eq!(lerc1_dr.mins, vec![1.0]);
    assert_eq!(lerc1_dr.maxs, vec![4.0]);

    // Constant multi-depth v4 -> per_depth_const
    let c_d2 = encode(
        &[7i16, 42, 7, 42, 7, 42, 7, 42],
        2,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut out_d2 = vec![0i16; 8];
    decode(&c_d2, 2, 2, 2, 1, 0, None, &mut out_d2).unwrap();
    assert_eq!(out_d2, vec![7, 42, 7, 42, 7, 42, 7, 42]);
}

#[test]
fn bitstuffer_edge_cases_and_malformed_streams() {
    // RLE literal + run + error cases
    let mixed_bytes = vec![1, 2, 3, 4, 4, 4, 4, 4, 5, 6];
    let rle = rle_encode_bytes(&mixed_bytes);
    assert_eq!(
        rle_decode_bytes(&rle, mixed_bytes.len(), 1024).unwrap(),
        mixed_bytes
    );
    assert!(rle_decode_bytes(&rle, mixed_bytes.len(), 2).is_err());
    assert!(rle_decode_bytes(&[0x01], 2, 100).is_err()); // truncated
    assert!(rle_decode_bytes(&[0x00, 0x00], 2, 100).is_err()); // zero-len token
    let run_missing = (-5i16).to_le_bytes();
    assert!(rle_decode_bytes(&run_missing, 10, 100).is_err());
    let mut run_overshoot = Vec::new();
    run_overshoot.extend_from_slice(&(-5i16).to_le_bytes());
    run_overshoot.push(0xAA);
    run_overshoot.extend_from_slice(&i16::MIN.to_le_bytes());
    assert!(rle_decode_bytes(&run_overshoot, 2, 100).is_err());

    let mut lit_trunc = Vec::new();
    lit_trunc.extend_from_slice(&10i16.to_le_bytes());
    lit_trunc.push(0xAA);
    assert!(rle_decode_bytes(&lit_trunc, 20, 100).is_err());

    let mut lit_overshoot = Vec::new();
    lit_overshoot.extend_from_slice(&4i16.to_le_bytes());
    lit_overshoot.extend_from_slice(&[1, 2, 3, 4]);
    lit_overshoot.extend_from_slice(&i16::MIN.to_le_bytes());
    assert!(rle_decode_bytes(&lit_overshoot, 2, 100).is_err());
    assert!(rle_decode_bytes(&lit_overshoot, 10, 100).is_err()); // exact len mismatch
    assert!(rle_decompress_mask(&rle, 100, 10).is_err());

    assert_eq!(bit_width_for_max(0), 0);
    assert_eq!(bit_width_for_max(u32::MAX), 32);

    // BitStuffer V2 & V3Plus: empty, zeros, u16 length (300), u32 length (70000), 32-bit values
    for flavor in [BitStuffFlavor::V2, BitStuffFlavor::V3Plus] {
        let mut buf = Vec::new();
        bitstuff_encode(&[], flavor, &mut buf).unwrap();
        let (dec, used) = bitstuff_decode(&buf, flavor, Some(0), 10).unwrap();
        assert!(dec.is_empty());
        assert_eq!(used, buf.len());

        let zeros = vec![0u32; 300];
        let mut zbuf = Vec::new();
        bitstuff_encode(&zeros, flavor, &mut zbuf).unwrap();
        let (zdec, _) = bitstuff_decode(&zbuf, flavor, Some(300), 300).unwrap();
        assert_eq!(zdec, zeros);

        let large_u32: Vec<u32> = (0..70_000u32).map(|i| i * 3 + 1).collect();
        let mut lbuf = Vec::new();
        bitstuff_encode(&large_u32, flavor, &mut lbuf).unwrap();
        let (ldec, _) = bitstuff_decode(&lbuf, flavor, Some(70_000), 70_000).unwrap();
        assert_eq!(ldec, large_u32);

        let max32 = vec![u32::MAX, 0x1234_5678, 0, u32::MAX - 1];
        let mut mbuf = Vec::new();
        bitstuff_encode(&max32, flavor, &mut mbuf).unwrap();
        let (mdec, _) = bitstuff_decode(&mbuf, flavor, Some(4), 10).unwrap();
        assert_eq!(mdec, max32);
    }

    // BitStuffer error checks
    assert!(bitstuff_decode(&[], BitStuffFlavor::V3Plus, None, 10).is_err());
    assert!(bitstuff_decode(&[0x21 | (2 << 6), 1], BitStuffFlavor::V3Plus, None, 10).is_err()); // >32 bits
    assert!(bitstuff_decode(&[1 | (3 << 6), 1], BitStuffFlavor::V3Plus, None, 10).is_err()); // len_flag 3
    assert!(bitstuff_decode(&[1, 1, 0], BitStuffFlavor::V3Plus, None, 10).is_err()); // trunc count
    assert!(bitstuff_decode(&[1 | (2 << 6), 50], BitStuffFlavor::V3Plus, None, 10).is_err()); // > max
    assert!(bitstuff_decode(&[1 | (2 << 6), 5], BitStuffFlavor::V3Plus, Some(4), 10).is_err()); // expected mismatch
    assert!(bitstuff_decode(&[8 | (2 << 6), 5, 0], BitStuffFlavor::V3Plus, Some(5), 10).is_err()); // payload trunc
}

#[test]
fn huffman_limit_lengths_and_error_paths() {
    // Empty counts -> None; single symbol -> code length 1
    assert!(HuffmanTable::from_counts(&[0u64; 256]).is_none());
    let single = HuffmanTable::from_counts(&{
        let mut c = [0u64; 256];
        c[42] = 100;
        c
    })
    .unwrap();
    assert_eq!(single.code_lengths[42], 1);

    // Fibonacci weights for 40 symbols force raw tree depth > 32 -> exercises limit_code_lengths!
    let mut fib_counts = [0u64; 256];
    let mut a = 1u64;
    let mut b = 1u64;
    for slot in fib_counts.iter_mut().take(40) {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let limited = HuffmanTable::from_counts(&fib_counts).unwrap();
    assert!(limited.code_lengths.iter().all(|&l| l <= 32));

    // Roundtrip write/read under both BitStuff flavors (V2 & V3Plus) + wrap-around table
    let mut wrap_counts = [0u64; 256];
    wrap_counts[250] = 10;
    wrap_counts[5] = 20;
    let wrap_tbl = HuffmanTable::from_counts(&wrap_counts).unwrap();
    for flv in [BitStuffFlavor::V2, BitStuffFlavor::V3Plus] {
        let mut bytes = Vec::new();
        wrap_tbl.write_to_memory(flv, &mut bytes).unwrap();
        let (parsed, used) = HuffmanTable::read_from_memory(&bytes, flv).unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(parsed.code_lengths, wrap_tbl.code_lengths);
    }

    // Corrupt Huffman headers & bitstreams
    let mut raw_tbl = Vec::new();
    wrap_tbl
        .write_to_memory(BitStuffFlavor::V3Plus, &mut raw_tbl)
        .unwrap();
    assert!(HuffmanTable::read_from_memory(&[], BitStuffFlavor::V3Plus).is_err());
    let mut bad_ver = raw_tbl.clone();
    bad_ver[0] = 3;
    assert!(HuffmanTable::read_from_memory(&bad_ver, BitStuffFlavor::V3Plus).is_err());
    let mut bad_sz = raw_tbl.clone();
    bad_sz[4..8].copy_from_slice(&0i32.to_le_bytes());
    assert!(HuffmanTable::read_from_memory(&bad_sz, BitStuffFlavor::V3Plus).is_err());
    let mut bad_bounds = raw_tbl.clone();
    bad_bounds[8..12].copy_from_slice(&10i32.to_le_bytes());
    bad_bounds[12..16].copy_from_slice(&5i32.to_le_bytes());
    assert!(HuffmanTable::read_from_memory(&bad_bounds, BitStuffFlavor::V3Plus).is_err());

    // Unsupported Huffman mode and truncated encoded stream
    let vals = vec![0u8; 64];
    assert!(
        try_encode_huffman_u8(
            &vals,
            8,
            8,
            1,
            Some(&[0u8; 64]),
            CodecVersion::Lerc2V6,
            usize::MAX,
            false
        )
        .unwrap()
        .is_none()
    );
    let syms: Vec<u8> = (0..256).map(|i| (i % 4) as u8).collect();
    let (_, hbytes) = try_encode_huffman_u8(
        &syms,
        16,
        16,
        1,
        None,
        CodecVersion::Lerc2V6,
        usize::MAX,
        false,
    )
    .unwrap()
    .unwrap();
    assert!(decode_huffman_u8(&hbytes, 9, 16, 16, 1, None, BitStuffFlavor::V3Plus, false).is_err());
    assert!(
        decode_huffman_u8(
            &hbytes[..hbytes.len() - 6],
            1,
            16,
            16,
            1,
            None,
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );
}

#[test]
fn lerc1_legacy_cnt_tiles_rle_and_errors() {
    // Parameter validation errors on encode_lerc1
    assert!(encode_lerc1(&[1.0], 0, 1, None, 0.0).is_err());
    assert!(encode_lerc1(&[1.0], 2, 2, None, 0.0).is_err());
    assert!(encode_lerc1(&[1.0; 4], 2, 2, Some(&[1]), 0.0).is_err());
    assert!(encode_lerc1(&[1.0; 4], 2, 2, None, -1.0).is_err());
    assert!(encode_lerc1(&[1.0; 4], 2, 2, None, f64::NAN).is_err());

    // All-NaN / all-invalid LERC1 -> 0 valid pixels
    let nans = [f32::NAN; 16];
    let l1_empty = encode_lerc1(&nans, 4, 4, None, 0.0).unwrap();
    let info0 = inspect_blob(&l1_empty, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(info0.n_valid_pixels, 0);
    let (_, vals0, mask0) = decode_lerc1(&l1_empty, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(mask0, vec![0u8; 16]);
    assert_eq!(vals0, vec![0.0; 16]);

    // Constant negative i16 offset (-200) and fractional f32 offset (1.25) + raw fallback when lossy isn't exact
    let c_neg = encode_lerc1(&[-200.0f32; 64], 8, 8, None, 0.0).unwrap();
    let (_, dec_neg, _) = decode_lerc1(&c_neg, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(dec_neg, vec![-200.0f32; 64]);

    let c_frac = encode_lerc1(&[1.25f32; 64], 8, 8, None, 0.0).unwrap();
    let (_, dec_frac, _) = decode_lerc1(&c_frac, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(dec_frac, vec![1.25f32; 64]);

    // Huge float values exceeding u32 range -> forces raw f32 tile mode 0
    let huge: Vec<f32> = (0..64).map(|i| if i == 0 { -1e30 } else { 1e30 }).collect();
    let l1_raw = encode_lerc1(&huge, 8, 8, None, 0.1).unwrap();
    let (_, dec_raw, _) = decode_lerc1(&l1_raw, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(dec_raw, huge);

    // Manually craft a legacy tiled-Cnt LERC1 blob (ntv_c=1, nth_c=1) with Cnt bitstuffer + Z tiles
    let mut cnt_tile = vec![0x03u8]; // mode=3 const 1.0 (ot=0 f32)
    cnt_tile.extend_from_slice(&1.0f32.to_le_bytes());
    let mut z_tile = vec![0x02u8]; // const 0.0
    let mut legacy = Vec::new();
    legacy.extend_from_slice(LERC1_MAGIC);
    legacy.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    legacy.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    legacy.extend_from_slice(&4i32.to_le_bytes());
    legacy.extend_from_slice(&4i32.to_le_bytes());
    legacy.extend_from_slice(&0.0f64.to_le_bytes());
    Lerc1Header::write_part_header(&mut legacy, 1, 1, cnt_tile.len(), 1.0).unwrap();
    legacy.extend_from_slice(&cnt_tile);
    Lerc1Header::write_part_header(&mut legacy, 1, 1, z_tile.len(), 0.0).unwrap();
    legacy.extend_from_slice(&z_tile);
    let (_, leg_vals, leg_mask) = decode_lerc1(&legacy, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(leg_mask, vec![1u8; 16]);
    assert_eq!(leg_vals, vec![0.0; 16]);

    // Corrupt legacy Cnt mismatch: one-zero tile count, tile_h == 0, length mismatch, empty Z with valid px, bad otype 3
    let mut bad_cnt_mix = legacy.clone();
    bad_cnt_mix[34..38].copy_from_slice(&0i32.to_le_bytes());
    assert!(decode_lerc1(&bad_cnt_mix, DEFAULT_MAX_ALLOC_BYTES).is_err());

    let mut bad_cnt_dim0 = legacy.clone();
    bad_cnt_dim0[34..38].copy_from_slice(&10i32.to_le_bytes());
    assert!(decode_lerc1(&bad_cnt_dim0, DEFAULT_MAX_ALLOC_BYTES).is_err());

    // Append an extra dummy byte into cnt_tile and rebuild headers
    cnt_tile.push(0x99);
    let mut bad_len_blob = Vec::new();
    bad_len_blob.extend_from_slice(&legacy[..34]);
    Lerc1Header::write_part_header(&mut bad_len_blob, 1, 1, cnt_tile.len(), 1.0).unwrap();
    bad_len_blob.extend_from_slice(&cnt_tile);
    Lerc1Header::write_part_header(&mut bad_len_blob, 1, 1, z_tile.len(), 0.0).unwrap();
    bad_len_blob.extend_from_slice(&z_tile);
    assert!(decode_lerc1(&bad_len_blob, DEFAULT_MAX_ALLOC_BYTES).is_err());

    // Invalid otype 3 on LERC1 const tile
    z_tile[0] = (3 << 6) | 3;
    let mut bad_ot3 = Vec::new();
    bad_ot3.extend_from_slice(&legacy[..34]);
    Lerc1Header::write_part_header(&mut bad_ot3, 1, 1, 0, 1.0).unwrap();
    Lerc1Header::write_part_header(&mut bad_ot3, 1, 1, z_tile.len(), 0.0).unwrap();
    bad_ot3.extend_from_slice(&z_tile);
    assert!(decode_lerc1(&bad_ot3, DEFAULT_MAX_ALLOC_BYTES).is_err());
}

#[test]
fn lerc2_v5_all_int_types_4d_fallbacks_and_compression_api() {
    // 1. v5 cross-depth diff across ALL 6 integer types (i8, u8, i16, u16, i32, u32)
    fn test_v5_int<T: LercSample + std::fmt::Debug>(vals: &[T]) {
        let blob = encode(vals, 2, 8, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
        let mut dec = vec![T::zero(); vals.len()];
        decode(&blob, 2, 8, 8, 1, 0, None, &mut dec).unwrap();
        assert_eq!(dec, vals);
        let mut f64_out = vec![0.0; vals.len()];
        decode_to_f64(&blob, 2, 8, 8, 1, 0, None, &mut f64_out).unwrap();
    }
    test_v5_int::<i8>(
        &(0..128)
            .map(|i| {
                if i % 2 == 0 {
                    (i / 2 % 30) as i8 - 20
                } else {
                    (i / 2 % 30) as i8 - 17
                }
            })
            .collect::<Vec<_>>(),
    );
    test_v5_int::<u8>(
        &(0..128)
            .map(|i| {
                if i % 2 == 0 {
                    100 + (i / 2 % 20) as u8
                } else {
                    103 + (i / 2 % 20) as u8
                }
            })
            .collect::<Vec<_>>(),
    );
    test_v5_int::<u16>(
        &(0..128)
            .map(|i| {
                if i % 2 == 0 {
                    (i / 2 * 10) as u16
                } else {
                    (i / 2 * 10 + 500) as u16
                }
            })
            .collect::<Vec<_>>(),
    );
    test_v5_int::<i32>(
        &(0..128)
            .map(|i| {
                if i % 2 == 0 {
                    (i / 2) * 100
                } else {
                    (i / 2) * 100 - 40_000
                }
            })
            .collect::<Vec<_>>(),
    );
    // Also test delta exceeding i32 range on u32 (falls back cleanly to indep_buf)
    test_v5_int::<u32>(
        &(0..128)
            .map(|i| {
                if i % 2 == 0 {
                    10
                } else {
                    u32::MAX - (i as u32)
                }
            })
            .collect::<Vec<_>>(),
    );

    // 2. 4D noData fallbacks:
    // Case A: valid values cover entire u8 range 0..=255 -> choose_temp_no_data returns None -> lossless fallback!
    let mut u8_full: Vec<u8> = (0..512).map(|i| ((i / 2) % 256) as u8).collect();
    u8_full[1] = 200; // mixed with noData = 200 on pixel 0 (where depth 0 = 0, depth 1 = 200!)
    let b_u8_4d = encode_4d(
        &u8_full,
        2,
        16,
        16,
        1,
        0,
        None,
        5.0, // forces lossless when temp_nd impossible!
        CodecVersion::Lerc2V6,
        &[true],
        &[200.0],
    )
    .unwrap();
    let mut dec_u8 = vec![0u8; 512];
    let mut mask_u8 = vec![0u8; 256];
    let mut u_nd = [false];
    let mut nd_v = [0.0];
    decode_4d(
        &b_u8_4d,
        2,
        16,
        16,
        1,
        1,
        Some(&mut mask_u8),
        &mut dec_u8,
        &mut u_nd,
        &mut nd_v,
    )
    .unwrap();
    assert!(u_nd[0]);
    assert_eq!(nd_v[0], 200.0);
    assert_eq!(mask_u8[200], 0);
    for (px, &m) in mask_u8.iter().enumerate() {
        if m != 0 {
            assert_eq!(dec_u8[px * 2..px * 2 + 2], u8_full[px * 2..px * 2 + 2]);
        }
    }

    // Case B: valid values near u8::MIN (0..=10) -> choose_temp_no_data chooses ABOVE valid_max!
    let mut u8_low = vec![2u8; 64];
    u8_low[1] = 250; // noData=250 on pixel 0 (depth 0=2, depth 1=250)
    let b_u8_above = encode_4d(
        &u8_low,
        2,
        4,
        8,
        1,
        0,
        None,
        1.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[250.0],
    )
    .unwrap();
    let mut dec_above = vec![0u8; 64];
    decode_4d(
        &b_u8_above,
        2,
        4,
        8,
        1,
        0,
        None,
        &mut dec_above,
        &mut u_nd,
        &mut nd_v,
    )
    .unwrap();
    assert!(u_nd[0]);
    assert_eq!(dec_above[1], 250);

    // Case C: LERC1 passthrough on decode_4d & decode_to_f64_4d + NaN/WrongParam rejections
    let l1 = encode_lerc1(&[3.0f32; 16], 4, 4, None, 0.0).unwrap();
    let mut l1_out = vec![0.0f32; 16];
    let mut m1 = vec![0u8; 16];
    decode_4d(
        &l1,
        1,
        4,
        4,
        1,
        1,
        Some(&mut m1),
        &mut l1_out,
        &mut u_nd,
        &mut nd_v,
    )
    .unwrap();
    assert!(!u_nd[0]);
    assert_eq!(l1_out, vec![3.0; 16]);
    let mut l1_f64 = vec![0.0f64; 16];
    decode_to_f64_4d(&l1, 1, 4, 4, 1, 0, None, &mut l1_f64, &mut u_nd, &mut nd_v).unwrap();
    assert_eq!(l1_f64, vec![3.0; 16]);

    // Mixed depth NaN without v6 / uses_no_data rejections
    assert!(
        encode(
            &[1.0f32, f32::NAN, 1.0, 2.0],
            2,
            2,
            1,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6
        )
        .is_err()
    );
    assert!(
        encode_4d(
            &[1.0f32, -999.0],
            2,
            1,
            1,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V5,
            &[true],
            &[-999.0]
        )
        .is_err()
    );
    assert!(
        encode(
            &[1.0f32; 4],
            2,
            2,
            1,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V3
        )
        .is_err()
    );
    assert!(encode(&[1u16; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc1).is_err());
    assert!(
        encode(
            &[1.0f32; 4],
            1,
            2,
            2,
            1,
            5,
            None,
            0.0,
            CodecVersion::Lerc2V4
        )
        .is_err()
    );
    assert!(
        encode(
            &[1.0f32; 4],
            1,
            2,
            2,
            1,
            1,
            None,
            0.0,
            CodecVersion::Lerc2V4
        )
        .is_err()
    );
    assert!(
        encode(
            &[1.0f32; 4],
            1,
            2,
            2,
            1,
            0,
            None,
            -0.1,
            CodecVersion::Lerc2V4
        )
        .is_err()
    );

    // 3. BitPlane with raw plane (cm=2), PackBits (cm=3), Huffman (cm=0), Const (cm=1) + corrupt BitPlane
    // Create noisy 32x32 f64 so some planes pick raw/RLE/Huffman
    let bp_f64: Vec<f64> = (0usize..(32 * 32))
        .map(|i| {
            100.0 + ((i.wrapping_mul(1_103_515_245).wrapping_add(12345)) & 0xFFFF) as f64 * 1e-12
        })
        .collect();
    let bp_blob = encode(&bp_f64, 1, 32, 32, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut bp_out = vec![0.0f64; bp_f64.len()];
    decode(&bp_blob, 1, 32, 32, 1, 0, None, &mut bp_out).unwrap();
    assert_eq!(bp_out, bp_f64);

    // 4. Compression.rs APIs: AddCompression, LercParameters, compress/decompress 4D & to_f64
    assert_eq!(AddCompression::from_u32(0).unwrap(), AddCompression::None);
    assert_eq!(
        AddCompression::from_u32(1).unwrap(),
        AddCompression::Deflate
    );
    assert_eq!(AddCompression::from_u32(2).unwrap(), AddCompression::Zstd);
    assert!(AddCompression::from_u32(3).is_err());

    let def = LercParameters::default();
    assert_eq!(def.to_tag_values(), [4, 0]);
    let p_l1 = LercParameters::from_tag_values(&[0, 1]).unwrap();
    assert_eq!(p_l1.version, CodecVersion::Lerc1);
    let p_v6 = LercParameters::from_tag_values(&[6, 2]).unwrap();
    assert_eq!(p_v6.add_compression, AddCompression::Zstd);
    assert!(LercParameters::from_tag_values(&[4]).is_err());
    assert!(LercParameters::from_tag_values(&[u32::MAX, 0]).is_err());
    assert!(LercParameters::from_tag_values(&[99, 0]).is_err());

    assert!(decompress_additional(&[0u8; 20], AddCompression::None, 10).is_err());
    assert!(decompress_additional(&[0xff, 0x00, 0x01], AddCompression::Deflate, 1024).is_err());
    assert!(decompress_additional(&[0xff, 0x00, 0x01], AddCompression::Zstd, 1024).is_err());
    assert_ne!(
        compress_additional(&[1, 2, 3, 4], AddCompression::Deflate, Some(6))
            .unwrap()
            .len(),
        0
    );

    let nd_data = vec![1.0f32, -999.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    for add in [
        AddCompression::None,
        AddCompression::Deflate,
        AddCompression::Zstd,
    ] {
        let params = LercParameters {
            version: CodecVersion::Lerc2V6,
            add_compression: add,
            compression_level: None,
            max_z_error: 0.0,
        };
        let comp4d =
            compress_tiff_lerc_4d(&nd_data, 2, 2, 2, 1, 0, None, params, &[true], &[-999.0])
                .unwrap();
        let mut out4d = vec![0.0f32; 8];
        let mut out4d_f64 = vec![0.0f64; 8];
        decompress_tiff_lerc_4d(
            &comp4d, add, 2, 2, 2, 1, 0, None, &mut out4d, &mut u_nd, &mut nd_v,
        )
        .unwrap();
        assert_eq!(out4d, nd_data);
        decompress_tiff_lerc_to_f64_4d(
            &comp4d,
            add,
            2,
            2,
            2,
            1,
            0,
            None,
            &mut out4d_f64,
            &mut u_nd,
            &mut nd_v,
        )
        .unwrap();
        assert_eq!(out4d_f64[1], -999.0);

        let clean = vec![10u16, 20, 30, 40];
        let comp = compress_tiff_lerc(
            &clean,
            1,
            2,
            2,
            1,
            0,
            None,
            LercParameters {
                version: CodecVersion::Lerc2V4,
                add_compression: add,
                compression_level: None,
                max_z_error: 0.0,
            },
        )
        .unwrap();
        let mut out_c = vec![0u16; 4];
        let mut out_cf64 = vec![0.0f64; 4];
        decompress_tiff_lerc(&comp, add, 1, 2, 2, 1, 0, None, &mut out_c).unwrap();
        assert_eq!(out_c, clean);
        decompress_tiff_lerc_to_f64(&comp, add, 1, 2, 2, 1, 0, None, &mut out_cf64).unwrap();
        assert_eq!(out_cf64, vec![10.0, 20.0, 30.0, 40.0]);
    }
}

#[test]
fn bitstuffer_and_compression_additional_error_paths() {
    use lerc_rs::bitstuffer::rle_decompress_mask;
    use lerc_rs::compression::{
        AddCompression, LercParameters, compress_tiff_lerc_4d, decompress_tiff_lerc,
        decompress_tiff_lerc_4d, decompress_tiff_lerc_to_f64, decompress_tiff_lerc_to_f64_4d,
    };
    use lerc_rs::header::CodecVersion;

    // Truncated RLE literal run in bitmask
    assert!(rle_decompress_mask(&[0x05, 0xff], 8, 1024).is_err());

    // Invalid add_compression value + all valid versions in TIFFTAG_LERC_PARAMETERS
    assert!(LercParameters::from_tag_values(&[4, 999]).is_err());
    for ver in [0u32, 2, 3, 4, 5, 6] {
        assert_eq!(
            LercParameters::from_tag_values(&[ver, 0])
                .unwrap()
                .to_tag_values(),
            [ver, 0]
        );
    }

    // compress_tiff_lerc_4d error forwarding
    let lparams = LercParameters {
        version: CodecVersion::Lerc2V6,
        add_compression: AddCompression::None,
        compression_level: None,
        max_z_error: 0.0,
    };
    assert!(
        compress_tiff_lerc_4d(&[0.0f32; 2], 1, 2, 2, 1, 0, None, lparams, &[false], &[0.0],)
            .is_err()
    );

    // Decompression failure forwarding across all 4 TIFF wrappers
    let bad_deflate = [0x78u8, 0x9c, 0xff, 0xff, 0x00];
    let mut out_f32 = [0.0f32; 4];
    let mut out_f64 = [0.0f64; 4];
    let mut uses_nd = [false; 1];
    let mut nd_vals = [0.0f64; 1];
    assert!(
        decompress_tiff_lerc(
            &bad_deflate,
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut out_f32
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_4d(
            &bad_deflate,
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut out_f32,
            &mut uses_nd,
            &mut nd_vals,
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_to_f64(
            &bad_deflate,
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut out_f64,
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_to_f64_4d(
            &bad_deflate,
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut out_f64,
            &mut uses_nd,
            &mut nd_vals,
        )
        .is_err()
    );
}

#[test]
fn header_truncation_sweep_and_overflow_checks() {
    use lerc_rs::error::LercError;
    use lerc_rs::header::{
        CodecVersion, Lerc1Header, Lerc2Header, get_data_ranges, parse_blob_info,
    };
    use lerc_rs::lerc2::encode_4d;

    // Build a LERC1 blob with mask so both header + mask + Z header offsets exist.
    let l1_data: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let mut l1_mask = vec![1u8; 64];
    l1_mask[0] = 0;
    let l1_blob = lerc_rs::lerc1::encode_lerc1(&l1_data, 8, 8, Some(&l1_mask), 0.1).unwrap();
    for cut in 0..70.min(l1_blob.len()) {
        assert!(Lerc1Header::parse(&l1_blob[..cut]).is_err());
        assert!(parse_blob_info(&l1_blob[..cut]).is_err());
        assert!(get_data_ranges(&l1_blob[..cut], 1, 1).is_err());
    }

    // Build a 2-band LERC2 v6 4D noData blob (with mixed valid/invalid pixel).
    let l2_data = vec![
        1.0f32,
        f32::NAN,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0, // band 0 (2x2x2)
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        13.0,
        14.0,
        15.0, // band 1
    ];
    let l2_v6_nd = encode_4d(
        &l2_data,
        2,
        2,
        2,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true, false],
        &[f64::NAN, 0.0],
    )
    .unwrap();
    // Truncating anywhere inside band 0 header fails parse_blob_info & Lerc2Header::parse
    let b0_hdr_len = Lerc2Header::header_len(CodecVersion::Lerc2V6);
    for cut in 0..b0_hdr_len {
        assert!(Lerc2Header::parse(&l2_v6_nd[..cut], true).is_err());
        assert!(parse_blob_info(&l2_v6_nd[..cut]).is_err());
        assert!(get_data_ranges(&l2_v6_nd[..cut], 2, 2).is_err());
    }
    // 4D noData fails get_data_ranges with HasNoData
    assert!(matches!(
        get_data_ranges(&l2_v6_nd, 2, 2),
        Err(LercError::HasNoData)
    ));

    // Truncating band 1 inside header fails parse_blob_info & get_data_ranges
    let b0 = Lerc2Header::parse(&l2_v6_nd, true).unwrap();
    assert!(parse_blob_info(&l2_v6_nd[..b0.blob_size + 10]).is_err());

    // Build a 2-band LERC2 v6 non-noData n_depth=2 blob and truncate band 1 inside per-depth min/max
    let l2_2b = encode_4d(
        &[
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0,
        ],
        2,
        2,
        2,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[false, false],
        &[0.0, 0.0],
    )
    .unwrap();
    let dr_ok = get_data_ranges(&l2_2b, 2, 2).unwrap();
    assert_eq!(dr_ok.mins.len(), 4);
    let b0_2 = Lerc2Header::parse(&l2_2b, true).unwrap();
    // Corrupt band 1 blob header
    assert!(get_data_ranges(&l2_2b[..b0_2.blob_size + 10], 2, 2).is_err());
    // Truncate band 1 inside its depth_mins/depth_maxs region using Lerc2V5 (checksum optional for ranges, blob_size at 34..38)
    let mut l2_v5_2b = encode_4d(
        &[
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0,
        ],
        2,
        2,
        2,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V5,
        &[false, false],
        &[0.0, 0.0],
    )
    .unwrap();
    let v5_b0 = Lerc2Header::parse(&l2_v5_2b, true).unwrap();
    let b1_off = v5_b0.blob_size;
    let b1_hdr = Lerc2Header::parse(&l2_v5_2b[b1_off..], true).unwrap();
    let b1_end = b1_off + b1_hdr.mask_offset + b1_hdr.num_bytes_mask + 2;
    let short_sz = ((b1_hdr.mask_offset + b1_hdr.num_bytes_mask + 2) as i32).to_le_bytes();
    l2_v5_2b[b1_off + 34..b1_off + 38].copy_from_slice(&short_sz);
    let chk = lerc_rs::header::fletcher32(&l2_v5_2b[b1_off + 14..b1_end]);
    l2_v5_2b[b1_off + 10..b1_off + 14].copy_from_slice(&chk.to_le_bytes());
    assert!(get_data_ranges(&l2_v5_2b[..b1_end], 2, 2).is_err());
    // Band 1 completely garbage fails get_data_ranges
    let mut bad_b1 = l2_v5_2b[..b1_off].to_vec();
    bad_b1.extend_from_slice(&[0u8; 80]);
    assert!(get_data_ranges(&bad_b1, 2, 2).is_err());

    // Build LERC2 v4 n_depth=2 blob and truncate right inside depth_mins & depth_maxs
    let l2_v4 = encode_4d(
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        2,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
        &[false],
        &[0.0],
    )
    .unwrap();
    let v4_hdr = Lerc2Header::parse(&l2_v4, false).unwrap();
    let depth_start = v4_hdr.mask_offset + v4_hdr.num_bytes_mask;
    assert!(get_data_ranges(&l2_v4[..depth_start + 2], 2, 1).is_err());
    assert!(get_data_ranges(&l2_v4[..depth_start + 10], 2, 1).is_err());
    // Constant v4 n_depth=2 hits fast path in get_data_ranges when z_min == z_max!
    let l2_v4_const = encode_4d(
        &[3.0f32; 8],
        2,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
        &[false],
        &[0.0],
    )
    .unwrap();
    assert_eq!(
        get_data_ranges(&l2_v4_const, 2, 1).unwrap().mins,
        vec![3.0, 3.0]
    );

    // Check Lerc1Header & Lerc2Header overflow branches directly
    let mut bad_l1 = l1_hdr_template();
    for field in 0..5 {
        let mut h = bad_l1;
        match field {
            0 => h.height = usize::MAX,
            1 => h.width = usize::MAX,
            2 => h.num_tiles_vert_cnt = usize::MAX,
            3 => h.num_tiles_hori_cnt = usize::MAX,
            _ => h.num_bytes_cnt = usize::MAX,
        }
        assert!(h.write_prefix(&mut Vec::new()).is_err());
    }
    bad_l1.width = 2;
    assert!(bad_l1.write_prefix(&mut Vec::new()).is_ok());

    let l2_base = Lerc2Header::parse(&l2_v4, false).unwrap();
    for field in 0..7 {
        let mut h = l2_base;
        h.version = CodecVersion::Lerc2V6;
        match field {
            0 => h.n_rows = usize::MAX,
            1 => h.n_cols = usize::MAX,
            2 => h.n_depth = usize::MAX,
            3 => h.num_valid_pixel = usize::MAX,
            4 => h.micro_block_size = usize::MAX,
            5 => h.n_remaining_bands = usize::MAX,
            _ => h.num_bytes_mask = usize::MAX,
        }
        assert!(h.write(&mut Vec::new()).is_err());
    }
}

fn l1_hdr_template() -> lerc_rs::header::Lerc1Header {
    lerc_rs::header::Lerc1Header {
        version: 11,
        image_type: 8,
        height: 2,
        width: 2,
        max_z_error: 0.0,
        num_tiles_vert_cnt: 0,
        num_tiles_hori_cnt: 0,
        num_bytes_cnt: 0,
        max_cnt_in_img: 1.0,
        cnt_data_offset: 50,
        num_tiles_vert_z: 1,
        num_tiles_hori_z: 1,
        num_bytes_z: 16,
        max_z_in_img: 1.0,
        z_data_offset: 66,
        blob_size: 82,
    }
}

#[test]
fn huffman_deep_tree_wraparound_signed_char_and_corrupt_tables() {
    use lerc_rs::bitstuffer::{BitStuffFlavor, bitstuff_encode};
    use lerc_rs::header::CodecVersion;
    use lerc_rs::huffman::{
        HuffmanTable, decode_huffman_raw, decode_huffman_u8, encode_huffman_raw,
        try_encode_huffman_u8,
    };

    // Empty histogram -> empty table
    assert!(HuffmanTable::from_counts(&[]).is_none());
    assert!(HuffmanTable::from_counts(&[0; 256]).is_none());
    let empty_tbl = HuffmanTable {
        code_lengths: vec![],
        codes: vec![],
        size: 0,
    };
    assert!(
        empty_tbl
            .write_to_memory(BitStuffFlavor::V3Plus, &mut Vec::new())
            .is_err()
    );

    // Skewed exponential histogram > 45 distinct symbols forces multi-pass limit_code_lengths redistribution!
    let mut fib = [0u64; 256];
    let mut a = 1u64;
    let mut b = 1u64;
    for slot in fib.iter_mut().take(48) {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let deep = HuffmanTable::from_counts(&fib).unwrap();
    let max_len = *deep.code_lengths.iter().max().unwrap_or(&0);
    assert!((16..=32).contains(&max_len));
    let mut tbytes = Vec::new();
    deep.write_to_memory(BitStuffFlavor::V3Plus, &mut tbytes)
        .unwrap();
    for cut in 0..tbytes.len() {
        assert!(HuffmanTable::read_from_memory(&tbytes[..cut], BitStuffFlavor::V3Plus).is_err());
    }
    let (deep2, used) = HuffmanTable::read_from_memory(&tbytes, BitStuffFlavor::V3Plus).unwrap();
    assert_eq!(used, tbytes.len());
    assert!(!deep2.codes.is_empty());

    // Force > 1 bit length reduction pass & 32-bit read_bits(32) via length-32 table
    let mut very_skewed = [0u64; 256];
    very_skewed[0] = 1;
    very_skewed[1] = 1;
    let mut cur = 2u64;
    for slot in very_skewed.iter_mut().take(48).skip(2) {
        *slot = cur;
        cur = cur.saturating_mul(2);
    }
    let deep32 = HuffmanTable::from_counts(&very_skewed).unwrap();
    let mut b32 = Vec::new();
    deep32
        .write_to_memory(BitStuffFlavor::V3Plus, &mut b32)
        .unwrap();
    let (r32, _) = HuffmanTable::read_from_memory(&b32, BitStuffFlavor::V3Plus).unwrap();
    assert_eq!(r32.size, deep32.size);
    // Sweep skewed counts with multi-leaf depth > 32 to hit limit_code_lengths redistribution (`lengths[pos] -= 1`)
    for n_small in [3u64, 4, 5, 7, 10] {
        let mut h_skew = [0u64; 256];
        for slot in h_skew.iter_mut().take(n_small as usize) {
            *slot = 1;
        }
        let mut w = 2u64;
        for slot in h_skew.iter_mut().take(46).skip(n_small as usize) {
            *slot = w;
            w = w.saturating_mul(2);
        }
        let _ = HuffmanTable::from_counts(&h_skew).unwrap();
    }
    // Symbol count overflow in decode_huffman_u8
    assert!(
        decode_huffman_u8(
            &b32,
            2,
            usize::MAX,
            1,
            usize::MAX,
            None,
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );
    // Explicit 32-bit code length at bit 0 in read_from_memory hits BitReader::read_bits(32) u32::MAX mask!
    let mut lens32 = vec![0u32; 33];
    lens32[0] = 32;
    lens32[1] = 32;
    for (i, slot) in lens32.iter_mut().enumerate().skip(2) {
        *slot = (i - 1) as u32;
    }
    let mut tbl32_bytes = Vec::new();
    tbl32_bytes.extend_from_slice(&4i32.to_le_bytes());
    tbl32_bytes.extend_from_slice(&33i32.to_le_bytes());
    tbl32_bytes.extend_from_slice(&0i32.to_le_bytes());
    tbl32_bytes.extend_from_slice(&33i32.to_le_bytes());
    bitstuff_encode(&lens32, BitStuffFlavor::V3Plus, &mut tbl32_bytes).unwrap();
    tbl32_bytes.extend_from_slice(&[0xffu8; 128]);
    assert!(HuffmanTable::read_from_memory(&tbl32_bytes, BitStuffFlavor::V3Plus).is_ok());
    // Symbol count overflow in decode_huffman_u8 using known-good table
    let t_ok = HuffmanTable::from_counts(&[10, 20, 30, 40]).unwrap();
    let mut t_ok_b = Vec::new();
    t_ok.write_to_memory(BitStuffFlavor::V3Plus, &mut t_ok_b)
        .unwrap();
    assert!(
        decode_huffman_u8(
            &t_ok_b,
            2,
            usize::MAX,
            1,
            usize::MAX,
            None,
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );

    // Circular wrap-around table where span wraps across 255 -> 0
    let mut wrap_hist = [0u64; 256];
    for i in 0..8 {
        wrap_hist[i] = 20;
        wrap_hist[248 + i] = 20;
    }
    let wrap_tbl = HuffmanTable::from_counts(&wrap_hist).unwrap();
    assert!(!wrap_tbl.code_lengths.is_empty());

    // [7u8; 4] has constant direct_syms -> HuffmanTable::from_counts returns None -> encode_u8_symbol_stream Ok(None)
    let _ = try_encode_huffman_u8(
        &[7, 7, 7, 7],
        2,
        2,
        1,
        None,
        CodecVersion::Lerc2V5,
        100,
        false,
    )
    .unwrap();

    // Incompressible uniform raw array fails to shrink via try_encode_huffman_u8; encode_huffman_raw still roundtrips
    assert!(
        encode_huffman_raw(&[], BitStuffFlavor::V3Plus)
            .unwrap()
            .is_none()
    );
    let uniform: Vec<u8> = (0..=255u8).collect();
    if let Some(u_enc) = encode_huffman_raw(&uniform, BitStuffFlavor::V3Plus).unwrap() {
        let (u_dec, _) = decode_huffman_raw(&u_enc, uniform.len(), BitStuffFlavor::V3Plus).unwrap();
        assert_eq!(u_dec, uniform);
    }
    let mut rng = 0x1234_5678u32;
    let noisy: Vec<u8> = (0..256)
        .map(|_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 24) as u8
        })
        .collect();
    assert!(
        try_encode_huffman_u8(&noisy, 16, 16, 1, None, CodecVersion::Lerc2V4, 254, false,)
            .unwrap()
            .is_none()
    );

    // Signed char smooth (mode 1) and alternating bimodal (mode 2) roundtrips + truncation sweep
    let smooth_i8: Vec<u8> = (0..256).map(|i| (((i / 4) as i8) - 20) as u8).collect();
    let (m1, enc1) = try_encode_huffman_u8(
        &smooth_i8,
        16,
        16,
        1,
        None,
        CodecVersion::Lerc2V4,
        1024,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(m1, 1);
    let (dec1, _) =
        decode_huffman_u8(&enc1, 1, 16, 16, 1, None, BitStuffFlavor::V3Plus, true).unwrap();
    assert_eq!(dec1, smooth_i8);
    for cut in 0..enc1.len() {
        let res = decode_huffman_u8(
            &enc1[..cut],
            1,
            16,
            16,
            1,
            None,
            BitStuffFlavor::V3Plus,
            true,
        );
        if cut < enc1.len().saturating_sub(4) {
            assert!(res.is_err());
        }
    }

    let bimodal_i8: Vec<u8> = (0..256)
        .map(|i| {
            if (i ^ (i >> 4)) & 1 == 0 {
                (-40i8) as u8
            } else {
                40u8
            }
        })
        .collect();
    let (m2, enc2) = try_encode_huffman_u8(
        &bimodal_i8,
        16,
        16,
        1,
        None,
        CodecVersion::Lerc2V4,
        1024,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(m2, 2);
    let (dec2, _) =
        decode_huffman_u8(&enc2, 2, 16, 16, 1, None, BitStuffFlavor::V3Plus, true).unwrap();
    assert_eq!(dec2, bimodal_i8);
    for cut in 0..enc2.len() {
        let res = decode_huffman_u8(
            &enc2[..cut],
            2,
            16,
            16,
            1,
            None,
            BitStuffFlavor::V3Plus,
            true,
        );
        if cut < enc2.len().saturating_sub(4) {
            assert!(res.is_err());
        }
    }

    // Raw Huffman roundtrip + truncation
    let raw_in = vec![0x11u8; 100]
        .into_iter()
        .chain(vec![0x22u8; 50])
        .chain(vec![0x33u8; 25])
        .collect::<Vec<_>>();
    let raw_enc = encode_huffman_raw(&raw_in, BitStuffFlavor::V3Plus)
        .unwrap()
        .unwrap();
    let (raw_dec, _) = decode_huffman_raw(&raw_enc, raw_in.len(), BitStuffFlavor::V3Plus).unwrap();
    assert_eq!(raw_dec, raw_in);
    for cut in 0..raw_enc.len() {
        let res = decode_huffman_raw(&raw_enc[..cut], raw_in.len(), BitStuffFlavor::V3Plus);
        if cut < raw_enc.len().saturating_sub(4) {
            assert!(res.is_err());
        }
    }

    // Craft malformed Huffman tables to hit length > 32, all zeros, non-prefix-free, incomplete tree, sym > 255
    let build_raw_tbl =
        |ver: i32, size: i32, i0: i32, i1: i32, lens: &[u32], extra: &[u8]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&ver.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&i0.to_le_bytes());
            buf.extend_from_slice(&i1.to_le_bytes());
            bitstuff_encode(lens, BitStuffFlavor::V3Plus, &mut buf).unwrap();
            buf.extend_from_slice(extra);
            buf
        };
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, 0, 2, &[33, 33], &[0u8; 16]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, 0, 2, &[0, 0], &[0u8; 8]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, 0, 2, &[8, 8], &[0]), // truncated code bits
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    // Non-prefix-free [1, 2, 2] with 0 bits overwrites Leaf(0) when descending for sym 1
    let non_pfx = build_raw_tbl(4, 3, 0, 3, &[1, 2, 2], &[0u8; 8]);
    assert!(decode_huffman_raw(&non_pfx, 1, BitStuffFlavor::V3Plus).is_err());
    // Negative size / i0 / i1
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, -1, 0, 1, &[1], &[0u8; 4]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, -1, 1, &[1], &[0u8; 4]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, 0, -1, &[1], &[0u8; 4]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    // Valid lengths with empty extra hits BitReader::refill EOF
    assert!(
        HuffmanTable::read_from_memory(
            &build_raw_tbl(4, 2, 0, 2, &[1, 1], &[]),
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );
    // Incomplete tree: symbol 0 gets 1-bit code `0`, bit `1` is unassigned -> decoding 0xff hits invalid code
    let inc1 = build_raw_tbl(
        4,
        2,
        0,
        2,
        &[1, 0],
        &[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    );
    let inc2 = build_raw_tbl(
        4,
        2,
        0,
        2,
        &[1, 0],
        &[0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff],
    );
    assert!(
        decode_huffman_raw(&inc1, 1, BitStuffFlavor::V3Plus).is_err()
            || decode_huffman_raw(&inc2, 1, BitStuffFlavor::V3Plus).is_err()
    );
    // Out-of-u8-range symbol: size = 260, i0 = 255, i1 = 257 with lengths [1, 1]
    let oob_sym = build_raw_tbl(
        4,
        260,
        255,
        257,
        &[1, 1],
        &[0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    );
    assert!(decode_huffman_raw(&oob_sym, 1, BitStuffFlavor::V3Plus).is_err());
    // Valid 4-symbol table missing encoded bitstream fails decode_huffman_u8
    let t_26 = HuffmanTable::from_counts(&[1, 1, 1, 1]).unwrap();
    let mut tb = Vec::new();
    t_26.write_to_memory(BitStuffFlavor::V3Plus, &mut tb)
        .unwrap();
    assert!(decode_huffman_u8(&tb, 1, 2, 2, 1, None, BitStuffFlavor::V3Plus, false).is_err());
}

#[test]
fn lerc1_full_paths_bitstuffer_v2_and_errors() {
    use lerc_rs::header::{CodecVersion, Lerc1Header};
    use lerc_rs::lerc1::{decode_lerc1, encode_lerc1, inspect_blob};
    use lerc_rs::lerc2::{decode, decode_4d, decode_to_f64, decode_to_f64_4d, encode};

    // All zeros LERC1
    let zeros = vec![0.0f32; 256];
    let z_blob = encode_lerc1(&zeros, 16, 16, None, 0.0).unwrap();
    let (zh, zv, zm) = decode_lerc1(&z_blob, 1 << 20).unwrap();
    assert_eq!(zh.width, 16);
    assert_eq!(zv, zeros);
    assert!(zm.iter().all(|&m| m == 1));
    assert_eq!(inspect_blob(&z_blob, 1 << 20).unwrap().z_min, 0.0);

    // 32x32 LERC1 with 4 offset regimes across tiles: 0.0 (i8/u8), -10.0 (i8), -1000.0 (i16), 0.25 (f32)
    let mut l1_vals = vec![0.0f32; 32 * 32];
    for r in 0..32 {
        for c in 0..32 {
            let base = match (r >= 16, c >= 16) {
                (false, false) => 0.0f32,
                (false, true) => -10.0f32,
                (true, false) => -1000.0f32,
                (true, true) => 0.25f32,
            };
            l1_vals[r * 32 + c] = base + ((r % 8) + (c % 8)) as f32;
        }
    }
    let q_blob = encode(&l1_vals, 1, 32, 32, 1, 0, None, 0.25, CodecVersion::Lerc1).unwrap();
    let mut dec_f32 = vec![0.0f32; 32 * 32];
    decode(&q_blob, 1, 32, 32, 1, 0, None, &mut dec_f32).unwrap();
    for (a, b) in l1_vals.iter().zip(dec_f32.iter()) {
        assert!((a - b).abs() <= 0.26);
    }

    // decode_4d and decode_to_f64_4d on LERC1
    let mut dec4_f32 = vec![0.0f32; 32 * 32];
    let mut uses_nd = [true];
    let mut nd_vals = [99.0];
    decode_4d(
        &q_blob,
        1,
        32,
        32,
        1,
        0,
        None,
        &mut dec4_f32,
        &mut uses_nd,
        &mut nd_vals,
    )
    .unwrap();
    assert!(!uses_nd[0]);
    let mut dec_f64 = vec![0.0f64; 32 * 32];
    decode_to_f64_4d(
        &q_blob,
        1,
        32,
        32,
        1,
        0,
        None,
        &mut dec_f64,
        &mut uses_nd,
        &mut nd_vals,
    )
    .unwrap();

    // LERC1 decode error paths via lerc2::decode / decode_to_f64
    let mut small = vec![0.0f32; 4];
    assert!(decode(&q_blob, 1, 32, 32, 1, 2, None, &mut dec_f32).is_err());
    assert!(decode(&q_blob, 1, 4, 1, 1, 0, None, &mut small).is_err());
    let mut bad_mask = vec![0u8; 10];
    assert!(decode(&q_blob, 1, 32, 32, 1, 1, Some(&mut bad_mask), &mut dec_f32).is_err());

    // Extreme dynamic range LERC1 triggers raw Z tile fallback (exact = false)
    let mut extreme = vec![0.0f32; 16 * 16];
    for (i, v) in extreme.iter_mut().enumerate() {
        *v = if i % 2 == 0 { -1.0e38 } else { 1.0e38 };
    }
    let raw_l1 = encode_lerc1(&extreme, 16, 16, None, 1.0).unwrap();
    let (_, raw_dec, _) = decode_lerc1(&raw_l1, 1 << 20).unwrap();
    assert_eq!(raw_dec, extreme);

    // Truncated LERC1 Z-tile sweep (num_bytes_z is at 58..62 in LERC1 header when cnt is empty!)
    for blob in [&q_blob, &raw_l1] {
        for cut in 66..blob.len() {
            let mut corrupt = blob[..cut].to_vec();
            let new_z = (cut - 66) as i32;
            corrupt[58..62].copy_from_slice(&new_z.to_le_bytes());
            let _ = decode_lerc1(&corrupt, 1 << 20);
        }
    }
    // Quantized constant non-zero tiles (mode=3 with i8, i16, f32 offsets) + truncation
    let c_tiles = [0.25f32; 64];
    let c_blob = encode_lerc1(&c_tiles, 8, 8, None, 0.0).unwrap();
    let (_, c_dec, _) = decode_lerc1(&c_blob, 1 << 20).unwrap();
    assert_eq!(c_dec, c_tiles);
    for cut in 66..c_blob.len() {
        let mut corrupt = c_blob[..cut].to_vec();
        corrupt[58..62].copy_from_slice(&((cut - 66) as i32).to_le_bytes());
        let _ = decode_lerc1(&corrupt, 1 << 20);
    }
    // High precision quantization failure -> exact = false; plus 1x2 bitstuff >= raw -> raw fallback
    let prec_fail = vec![1_000.0f32, 1_000.000_1, 1_000.000_2, 1_000.000_3];
    let pf_blob = encode_lerc1(&prec_fail, 2, 2, None, 1e-5).unwrap();
    assert_eq!(decode_lerc1(&pf_blob, 1 << 20).unwrap().1, prec_fail);
    // tiny2 with wide span forces bitstuff >= raw -> hits LERC1 raw fallback arm
    let tiny2 = vec![0.1234f32, 200_000.0];
    assert_eq!(
        decode_lerc1(&encode_lerc1(&tiny2, 2, 1, None, 0.0001).unwrap(), 1 << 20)
            .unwrap()
            .1,
        tiny2
    );
    assert!(decode_lerc1(&[0u8; 5], 1 << 20).is_err());

    // LERC1 with num_bytes_z == 0 and valid vs invalid pixels; and ntv_z > height (tile_h == 0)
    let all_inv_hdr = Lerc1Header {
        version: 11,
        image_type: 8,
        height: 4,
        width: 4,
        max_z_error: 0.0,
        num_tiles_vert_cnt: 0,
        num_tiles_hori_cnt: 0,
        num_bytes_cnt: 0,
        max_cnt_in_img: 0.0,
        cnt_data_offset: 50,
        num_tiles_vert_z: 1,
        num_tiles_hori_z: 1,
        num_bytes_z: 0,
        max_z_in_img: 0.0,
        z_data_offset: 66,
        blob_size: 66,
    };
    let mut empty_inv_blob = Vec::new();
    all_inv_hdr.write_prefix(&mut empty_inv_blob).unwrap();
    Lerc1Header::write_part_header(&mut empty_inv_blob, 1, 1, 0, 0.0).unwrap();
    let (_, ev, em) = decode_lerc1(&empty_inv_blob, 1 << 20).unwrap();
    assert_eq!(ev, vec![0.0f32; 16]);
    assert_eq!(em, vec![0u8; 16]);

    // Same with max_cnt_in_img = 1.0 -> valid pixels present with empty Z payload -> Err
    let mut bad_empty_z = empty_inv_blob.clone();
    bad_empty_z[46..50].copy_from_slice(&1.0f32.to_le_bytes());
    assert!(decode_lerc1(&bad_empty_z, 1 << 20).is_err());

    // ntv_z = 8 > height = 4 AND num_bytes_z = 1 -> tile_h == 0 -> Err
    let mut bad_tile_dim = bad_empty_z.clone();
    bad_tile_dim[50..54].copy_from_slice(&8i32.to_le_bytes());
    bad_tile_dim[58..62].copy_from_slice(&1i32.to_le_bytes());
    bad_tile_dim.push(0x02);
    assert!(decode_lerc1(&bad_tile_dim, 1 << 20).is_err());

    // Legacy tiled Cnt (ntv_c = 2, nth_c = 2) with 1 valid tile and 3 empty tiles on 4x4 image
    let mut legacy_cnt = Vec::new();
    let mut l_cnt_payload = Vec::new();
    // 4 constant tiles: mode 2 = const 0.0, mode 3 = const f32 1.0
    l_cnt_payload.push(0x02); // const 0
    l_cnt_payload.push(0x03); // const f32 1.0 (ot=0, mode=3)
    l_cnt_payload.extend_from_slice(&1.0f32.to_le_bytes());
    l_cnt_payload.push(0x02);
    l_cnt_payload.push(0x02);
    let legacy_hdr = Lerc1Header {
        version: 11,
        image_type: 8,
        height: 4,
        width: 4,
        max_z_error: 0.0,
        num_tiles_vert_cnt: 2,
        num_tiles_hori_cnt: 2,
        num_bytes_cnt: l_cnt_payload.len(),
        max_cnt_in_img: 1.0,
        cnt_data_offset: 50,
        num_tiles_vert_z: 1,
        num_tiles_hori_z: 1,
        num_bytes_z: 1,
        max_z_in_img: 0.0,
        z_data_offset: 66 + l_cnt_payload.len(),
        blob_size: 67 + l_cnt_payload.len(),
    };
    legacy_hdr.write_prefix(&mut legacy_cnt).unwrap();
    legacy_cnt.extend_from_slice(&l_cnt_payload);
    Lerc1Header::write_part_header(&mut legacy_cnt, 1, 1, 1, 0.0).unwrap();
    legacy_cnt.push(0x02);
    let (_, _, lm) = decode_lerc1(&legacy_cnt, 1 << 20).unwrap();
    assert_eq!(lm.iter().filter(|&&x| x != 0).count(), 4);

    // decode_to_f64 fails cleanly on corrupt LERC1
    assert!(decode_to_f64(&bad_empty_z, 1, 4, 4, 1, 0, None, &mut [0.0; 16]).is_err());
}

#[test]
fn lerc2_offsets_bitplane_depthdiff_raw_and_corrupt_coverage() {
    use lerc_rs::header::{CodecVersion, Lerc2Header};
    use lerc_rs::lerc2::{LercSample, decode, decode_4d, decode_to_f64, encode, encode_4d};

    // read_le short-slice EOF checks across sample types
    assert!(<i8 as LercSample>::read_le(&[]).is_err());
    assert!(<u8 as LercSample>::read_le(&[]).is_err());
    assert!(<i16 as LercSample>::read_le(&[0]).is_err());
    assert!(<u16 as LercSample>::read_le(&[0]).is_err());
    assert!(<i32 as LercSample>::read_le(&[0]).is_err());
    assert!(<u32 as LercSample>::read_le(&[0]).is_err());
    assert!(<f32 as LercSample>::read_le(&[0]).is_err());
    assert!(<f64 as LercSample>::read_le(&[0]).is_err());
    // Also exercise LercParameters + compress_tiff_lerc::<f32> error forwarding
    let bad_p = lerc_rs::compression::LercParameters::from_tag_values(&[6, 0]).unwrap();
    assert!(
        lerc_rs::compression::compress_tiff_lerc(&[0.0f32; 2], 1, 2, 2, 1, 0, None, bad_p).is_err()
    );

    // Encode validation error paths
    assert!(
        encode(
            &[0.0f32; 2],
            1,
            2,
            2,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6
        )
        .is_err()
    );
    assert!(
        encode_4d(
            &[0.0f32; 4],
            1,
            2,
            2,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6,
            &[],
            &[],
        )
        .is_err()
    );
    assert!(
        encode(
            &[0.0f32; 4],
            1,
            2,
            2,
            1,
            1,
            Some(&[1u8; 2]),
            0.0,
            CodecVersion::Lerc2V6
        )
        .is_err()
    );
    assert!(
        encode_4d(
            &[0.0f32; 4],
            1,
            2,
            2,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc1,
            &[true],
            &[0.0],
        )
        .is_err()
    );
    assert!(
        encode_4d(
            &[1.0f32, f32::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            2,
            2,
            2,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V5,
            &[true],
            &[f64::NAN],
        )
        .is_err()
    );

    // Decode & decode_to_f64 validation errors
    let v6_ok = encode(
        &[1.0f32, 2.0, 3.0, 4.0],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let l1_sample = encode(
        &[1.0f32, 2.0, 3.0, 4.0],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc1,
    )
    .unwrap();
    let mut l1_cross = [0i32; 4];
    decode(&l1_sample, 1, 2, 2, 1, 0, None, &mut l1_cross).unwrap();
    assert_eq!(l1_cross, [1, 2, 3, 4]);
    assert!(decode(b"BAD!MAGIC!", 1, 2, 2, 1, 0, None, &mut [0.0f32; 4]).is_err());
    assert!(decode(&v6_ok, 1, 2, 2, 1, 0, None, &mut [0.0f32; 2]).is_err());
    assert!(
        decode_4d(
            &v6_ok,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 2],
            &mut [false],
            &mut [0.0]
        )
        .is_err()
    );
    assert!(decode(&v6_ok, 1, 2, 2, 1, 2, None, &mut [0.0f32; 4]).is_err());
    assert!(decode(&v6_ok, 1, 2, 2, 1, 1, Some(&mut [0u8; 2]), &mut [0.0f32; 4]).is_err());
    assert!(
        decode_4d(
            &v6_ok,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 4],
            &mut [],
            &mut []
        )
        .is_err()
    );
    assert!(decode_to_f64(&v6_ok, 1, 2, 2, 1, 0, None, &mut [0.0f64; 2]).is_err());
    assert!(
        lerc_rs::lerc2::decode_to_f64_4d(
            &v6_ok,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f64; 4],
            &mut [],
            &mut [],
        )
        .is_err()
    );
    let mut bad_l1 = l1_sample.clone();
    bad_l1[10..14].copy_from_slice(&99i32.to_le_bytes());
    assert!(
        lerc_rs::lerc2::decode_to_f64_4d(
            &bad_l1,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f64; 4],
            &mut [false],
            &mut [0.0],
        )
        .is_err()
    );
    assert!(decode(&v6_ok, 1, 2, 2, 2, 0, None, &mut [0.0f32; 8]).is_err()); // ended before band 1
    assert!(decode(&v6_ok, 1, 2, 2, 1, 0, None, &mut [0i32; 4]).is_err()); // wrong type
    assert!(decode(&v6_ok, 1, 4, 1, 1, 0, None, &mut [0.0f32; 4]).is_err()); // wrong dims

    // In v4..=v6 headers: 26..30 is num_valid_pixel, 34..38 is blob_size!
    // Partial mask + zero num_bytes_mask on band 0 -> InvalidHeader
    let mut bad_mask_hdr = encode(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    bad_mask_hdr[26..30].copy_from_slice(&2i32.to_le_bytes()); // num_valid_pixel = 2 != n_pixels
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_mask_hdr).unwrap();
    assert!(decode(&bad_mask_hdr, 1, 2, 2, 1, 0, None, &mut [0u8; 4]).is_err());

    // Mask valid count mismatch against header (num_valid_pixel != mask 1s)
    let mut masked_blob = encode(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        1,
        Some(&[1u8, 0, 1, 1]),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    masked_blob[26..30].copy_from_slice(&2i32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut masked_blob).unwrap();
    assert!(
        decode(
            &masked_blob,
            1,
            2,
            2,
            1,
            1,
            Some(&mut [0u8; 4]),
            &mut [0u8; 4]
        )
        .is_err()
    );

    // Truncated inside depth_mins/depth_maxs inside decode_single_band & missing payload mode byte
    let v5_2d = encode(
        &[1i32, 2, 3, 4, 5, 6, 7, 8],
        2,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let v5h = Lerc2Header::parse(&v5_2d, true).unwrap();
    let mut trunc_dm = v5_2d[..v5h.mask_offset + 2].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut trunc_dm).unwrap();
    assert!(decode(&trunc_dm, 2, 2, 2, 1, 0, None, &mut [0i32; 8]).is_err());

    let mut trunc_mode = v5_2d[..v5h.mask_offset + 16].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut trunc_mode).unwrap();
    assert!(decode(&trunc_mode, 2, 2, 2, 1, 0, None, &mut [0i32; 8]).is_err());

    // Constant-band & all-invalid-band & per-depth-constant decoding in Rust
    let inv_blob = encode(
        &[1.0f32; 4],
        1,
        2,
        2,
        1,
        1,
        Some(&[0u8; 4]),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut inv_out = [9.0f32; 4];
    let mut inv_mask = [0u8; 4];
    decode(&inv_blob, 1, 2, 2, 1, 1, Some(&mut inv_mask), &mut inv_out).unwrap();
    assert_eq!(inv_out, [0.0f32; 4]);
    assert_eq!(inv_mask, [0u8; 4]);

    let pconst = encode(
        &[42i16; 4],
        1,
        2,
        2,
        1,
        1,
        Some(&[1, 0, 1, 0]),
        0.0,
        CodecVersion::Lerc2V3,
    )
    .unwrap();
    let mut pconst_out = [0i16; 4];
    let mut pconst_mask = [0u8; 4];
    decode(
        &pconst,
        1,
        2,
        2,
        1,
        1,
        Some(&mut pconst_mask),
        &mut pconst_out,
    )
    .unwrap();
    assert_eq!(pconst_out, [42, 0, 42, 0]);
    assert_eq!(pconst_mask, [1, 0, 1, 0]);

    let dconst = encode(
        &[10i32, 20, 99, 99, 10, 20, 99, 99],
        2,
        2,
        2,
        1,
        1,
        Some(&[1, 0, 1, 0]),
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let mut dconst_out = [0i32; 8];
    let mut dconst_mask = [0u8; 4];
    decode(
        &dconst,
        2,
        2,
        2,
        1,
        1,
        Some(&mut dconst_mask),
        &mut dconst_out,
    )
    .unwrap();
    assert_eq!(dconst_out, [10, 20, 0, 0, 10, 20, 0, 0]);

    // Raw WriteDataOneBlock (mode = 1) on tiny incompressible noise + truncated raw block
    let raw_i32 = [0x1234_5678i32, -0x2345_6789, 0x3456_789a, -0x4567_89ab];
    let raw_b = encode(&raw_i32, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
    let mut raw_out = [0i32; 4];
    decode(&raw_b, 1, 2, 2, 1, 0, None, &mut raw_out).unwrap();
    assert_eq!(raw_out, raw_i32);
    // Truncate payload inside mode=1 raw block (blob_size at 34..38 for V5)
    let rh = Lerc2Header::parse(&raw_b, true).unwrap();
    let mut bad_raw = raw_b[..rh.blob_size - 4].to_vec();
    let bad_sz = ((bad_raw.len()) as i32).to_le_bytes();
    bad_raw[34..38].copy_from_slice(&bad_sz);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut bad_raw).unwrap();
    assert!(decode(&bad_raw, 1, 2, 2, 1, 0, None, &mut raw_out).is_err());

    // Exhaustive offset type coverage across all 8 sample types on 16x16 with 1 masked-out 8x8 tile
    let mut tile_mask = vec![1u8; 16 * 16];
    for r in 0..8 {
        for c in 8..16 {
            tile_mask[r * 16 + c] = 0; // top-right 8x8 tile completely invalid -> n_blk_valid == 0 skip
        }
    }
    let tile_idx = |r: usize, c: usize| -> usize { (r / 8) * 2 + (c / 8) };
    macro_rules! check_offsets {
        ($ty:ty, $bases:expr, $err:expr) => {{
            let bases: [$ty; 4] = $bases;
            let mut img = vec![0 as $ty; 256];
            for r in 0..16 {
                for c in 0..16 {
                    let b = bases[tile_idx(r, c)];
                    img[r * 16 + c] = b + (((r % 8) + (c % 8)) as $ty);
                }
            }
            let blob = encode(
                &img,
                1,
                16,
                16,
                1,
                1,
                Some(&tile_mask),
                $err,
                CodecVersion::Lerc2V5,
            )
            .unwrap();
            let mut dec = vec![0 as $ty; 256];
            let mut dm = vec![0u8; 256];
            decode(&blob, 1, 16, 16, 1, 1, Some(&mut dm), &mut dec).unwrap();
            for (px, &m) in tile_mask.iter().enumerate() {
                if m != 0 {
                    assert!(
                        ((dec[px] as f64) - (img[px] as f64)).abs()
                            <= (($err) as f64).max(0.5) + 1e-3
                    );
                }
            }
            // Also verify decode_to_f64
            let mut dec64 = vec![0.0f64; 256];
            decode_to_f64(&blob, 1, 16, 16, 1, 1, Some(&mut dm), &mut dec64).unwrap();
        }};
    }
    check_offsets!(i8, [-100, 0, -50, 10], 0.5);
    check_offsets!(u8, [0, 50, 100, 200], 1.0); // scale=2 >= 2 triggers 8-bit lossy tile path without sub_mode
    check_offsets!(i16, [-1000, 200, -10, 5000], 0.5);
    check_offsets!(u16, [5, 1000, 40000, 10], 0.5);
    check_offsets!(i32, [5, -1000, 40000, 100_000], 0.5);
    check_offsets!(u32, [5, 0, 1000, 100_000], 0.5);
    check_offsets!(f32, [5.0, -1000.0, 100_000.0, 1.25], 0.125);
    check_offsets!(f64, [-1000.0, 2.0, 100_000.0, 1.000_000_000_123_456], 0.125);

    // Lossless u8 sub_mode=0 (decode_tiles) + corrupt 8-bit sub_mode errors
    let mut u8_tiles_img = vec![0u8; 256];
    for r in 0..16 {
        for c in 0..16 {
            u8_tiles_img[r * 16 + c] = if r < 8 && c < 8 {
                ((r ^ c) & 1) as u8 * 250
            } else {
                0
            };
        }
    }
    let b_u8_tiles = encode(
        &u8_tiles_img,
        1,
        16,
        16,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let mut out_u8_tiles = vec![0u8; 256];
    decode(&b_u8_tiles, 1, 16, 16, 1, 0, None, &mut out_u8_tiles).unwrap();
    assert_eq!(out_u8_tiles, u8_tiles_img);

    // Corrupt 8-bit sub_mode on Lerc2V3 (sub_mode=2 forbidden before V4, sub_mode=9 invalid, truncated sub_mode)
    let b_v3_u8 = encode(
        &u8_tiles_img,
        1,
        16,
        16,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V3,
    )
    .unwrap();
    let hv3 = Lerc2Header::parse(&b_v3_u8, true).unwrap();
    let p_start = hv3.mask_offset + hv3.num_bytes_mask;
    for bad_sm in [2u8, 9u8] {
        let mut cblob = b_v3_u8.clone();
        cblob[p_start] = 0x00;
        cblob[p_start + 1] = bad_sm;
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V3, &mut cblob).unwrap();
        assert!(decode(&cblob, 1, 16, 16, 1, 0, None, &mut out_u8_tiles).is_err());
    }
    // Truncated sub_mode byte on Lerc2V3 (blob_size is at 30..34 on V3 because no n_depth!)
    let mut trunc_sm = b_v3_u8[..=p_start].to_vec();
    let t_sz = (trunc_sm.len() as i32).to_le_bytes();
    trunc_sm[30..34].copy_from_slice(&t_sz);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V3, &mut trunc_sm).unwrap();
    assert!(decode(&trunc_sm, 1, 16, 16, 1, 0, None, &mut out_u8_tiles).is_err());

    // Non-constant i32 16x16 with all-zero top-left 8x8 tile -> hits mode=2 zero tile in decode_tiles
    let mut ztile_i32 = vec![0i32; 256];
    for r in 8..16 {
        for c in 8..16 {
            ztile_i32[r * 16 + c] = (r + c) as i32;
        }
    }
    let zt_blob = encode(
        &ztile_i32,
        1,
        16,
        16,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let mut zt_out = vec![0i32; 256];
    decode(&zt_blob, 1, 16, 16, 1, 0, None, &mut zt_out).unwrap();
    assert_eq!(zt_out, ztile_i32);

    // Depth-diff (n_depth = 3) for Int and Float covering diff mode=2 (0 diff), mode=3 (const offset), mode=1 (bitstuff), mode=0 (raw)
    let mut dd_int = vec![0i32; 16 * 16 * 3];
    for r in 0..16 {
        for c in 0..16 {
            let base = (r * 16 + c) * 3;
            let t = tile_idx(r, c);
            let d0 = ((r * 10 + c) as i32) * 100;
            dd_int[base] = d0;
            dd_int[base + 1] = match t {
                0 => d0,                    // mode=2 diff == 0
                1 => d0 + 42,               // mode=3 const diff
                2 => d0 + ((r + c) as i32), // mode=1 bitstuffed diff
                _ => d0 + ((((r * 31 + c * 17) & 1) as i32) * 2_000_000_000 - 1_000_000_000), // mode=0 raw diff
            };
            dd_int[base + 2] = dd_int[base + 1];
        }
    }
    let dd_int_blob = encode(&dd_int, 3, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut dd_int_out = vec![0i32; dd_int.len()];
    decode(&dd_int_blob, 3, 16, 16, 1, 0, None, &mut dd_int_out).unwrap();
    assert_eq!(dd_int_out, dd_int);

    let mut dd_f32 = vec![0.0f32; 16 * 16 * 3];
    for r in 0..16 {
        for c in 0..16 {
            let base = (r * 16 + c) * 3;
            let t = tile_idx(r, c);
            let d0 = (r * 16 + c) as f32 * 0.25;
            dd_f32[base] = d0;
            dd_f32[base + 1] = match t {
                0 => d0,
                1 => d0 + 1.5,
                2 => d0 + ((r + c) as f32) * 0.25,
                _ => {
                    if (r + c) % 2 == 0 {
                        1.0e12
                    } else {
                        -1.0e12
                    }
                }
            };
            dd_f32[base + 2] = dd_f32[base + 1];
        }
    }
    let dd_f32_blob = encode(&dd_f32, 3, 16, 16, 1, 0, None, 0.125, CodecVersion::Lerc2V6).unwrap();
    let mut dd_f32_out = vec![0.0f32; dd_f32.len()];
    decode(&dd_f32_blob, 3, 16, 16, 1, 0, None, &mut dd_f32_out).unwrap();
    for (a, b) in dd_f32.iter().zip(dd_f32_out.iter()) {
        if a.abs() < 100.0 {
            assert!((a - b).abs() <= 0.13);
        }
    }

    // LERC2 v6 BitPlane f32 & f64 lossless roundtrips decoded in Rust + pred 0/1/2 + PackBits RLE + corrupt BitPlane
    let bp_f32: Vec<f32> = (0..32 * 32)
        .map(|i| 10.0 + (i as f32) * 0.001_23 + ((i % 7) as f32) * 0.000_01)
        .collect();
    let bp_f32_blob = encode(&bp_f32, 1, 32, 32, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut bp_f32_out = vec![0.0f32; bp_f32.len()];
    decode(&bp_f32_blob, 1, 32, 32, 1, 0, None, &mut bp_f32_out).unwrap();
    assert_eq!(bp_f32_out, bp_f32);

    let bp_f64: Vec<f64> = (0..32 * 32)
        .map(|i| 10.0 + (i as f64) * 0.001_234_567_89)
        .collect();
    let bp_f64_blob = encode(&bp_f64, 1, 32, 32, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut bp_f64_out = vec![0.0f64; bp_f64.len()];
    decode(&bp_f64_blob, 1, 32, 32, 1, 0, None, &mut bp_f64_out).unwrap();
    assert_eq!(bp_f64_out, bp_f64);

    // Exercise pred=0, 1, 2 and PackBits RLE (runs + literals + errors) in BitPlane decoder by synthesizing valid v6 BitPlane blobs
    let synth_bp =
        |is_f64: bool, pred: u8, n_cols: usize, n_rows: usize, plane_modes: &[u8]| -> Vec<u8> {
            let total = n_cols * n_rows;
            let hdr = Lerc2Header {
                version: CodecVersion::Lerc2V6,
                checksum: 0,
                n_rows,
                n_cols,
                n_depth: 1,
                num_valid_pixel: total,
                micro_block_size: 8,
                blob_size: 0,
                data_type: if is_f64 {
                    lerc_rs::header::DataType::Double
                } else {
                    lerc_rs::header::DataType::Float
                },
                n_remaining_bands: 0,
                uses_no_data: false,
                is_int: false,
                max_z_error: 0.0,
                z_min: 1.0,
                z_max: 2.5,
                no_data_val: 0.0,
                no_data_val_orig: 0.0,
                num_bytes_mask: 0,
                mask_offset: 50,
            };
            let mut blob = Vec::new();
            hdr.write(&mut blob).unwrap();
            if is_f64 {
                blob.extend_from_slice(&1.0f64.to_le_bytes());
                blob.extend_from_slice(&2.5f64.to_le_bytes());
            } else {
                blob.extend_from_slice(&1.0f32.to_le_bytes());
                blob.extend_from_slice(&2.5f32.to_le_bytes());
            }
            blob.push(0x00); // outer mode 0
            blob.push(0x03); // bitplane marker
            blob.push(pred);
            for (p_idx, &cm) in plane_modes.iter().enumerate() {
                let mut body = Vec::new();
                body.push(cm);
                match cm {
                    1 => {
                        // Const plane of 0
                        body.push(0);
                        body.extend_from_slice(&(total as u32).to_le_bytes());
                    }
                    2 => {
                        // Raw plane
                        body.extend((0..total).map(|k| ((k * 7) & 0xff) as u8));
                    }
                    3 => {
                        // PackBits RLE: if total == 6, 3-byte run + 3 literals
                        body.push(0x80 | 1); // repeat 3 times
                        body.push(0x3f);
                        let rem = total - 3;
                        body.push((rem - 1) as u8);
                        body.extend((0..rem).map(|k| (k as u8).wrapping_add(1)));
                    }
                    _ => unreachable!(),
                }
                blob.push(p_idx as u8);
                blob.push(0);
                blob.extend_from_slice(&(body.len() as i32).to_le_bytes());
                blob.extend_from_slice(&body);
            }
            Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut blob).unwrap();
            blob
        };

    for pred in [0u8, 1u8, 2u8] {
        let s32 = synth_bp(false, pred, 4, 2, &[2, 3, 1, 1]);
        let mut o32 = vec![0.0f32; 8];
        decode(&s32, 1, 4, 2, 1, 0, None, &mut o32).unwrap();
        let s64 = synth_bp(true, pred, 4, 2, &[2, 3, 1, 1, 1, 1, 1, 1]);
        let mut o64 = vec![0.0f64; 8];
        decode(&s64, 1, 4, 2, 1, 0, None, &mut o64).unwrap();
    }

    // Corrupt BitPlane cases (pred=3, truncated, plane idx mismatch, nBytes<=0, const len!=5, const count!=total, raw len!=total, invalid cm, RLE errors, Huffman plane cm=0)
    // Also synthesize a Huffman-encoded BitPlane (cm=0) on a 16x8 f32 image so decode_huffman_raw in BitPlane executes!
    {
        let h_tot = 16usize * 8usize;
        let p_in: Vec<u8> = (0..h_tot)
            .map(|k| if k % 2 == 0 { 0x11 } else { 0x22 })
            .collect();
        let h_body_payload = lerc_rs::huffman::encode_huffman_raw(
            &p_in,
            lerc_rs::bitstuffer::BitStuffFlavor::V3Plus,
        )
        .unwrap()
        .unwrap();
        let mut h_bp = synth_bp(false, 2, 16, 8, &[1, 1, 1, 1]);
        let h_hdr = Lerc2Header::parse(&h_bp, true).unwrap();
        let p0_start = h_hdr.mask_offset + 8 + 3;
        h_bp.truncate(p0_start);
        for pi in 0..4u8 {
            let mut body = vec![0u8]; // cm=0 Huffman
            body.extend_from_slice(&h_body_payload);
            h_bp.push(pi);
            h_bp.push(0);
            h_bp.extend_from_slice(&(body.len() as i32).to_le_bytes());
            h_bp.extend_from_slice(&body);
        }
        let h_sz = (h_bp.len() as i32).to_le_bytes();
        h_bp[34..38].copy_from_slice(&h_sz);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut h_bp).unwrap();
        let mut h_out = vec![0.0f32; h_tot];
        decode(&h_bp, 1, 16, 8, 1, 0, None, &mut h_out).unwrap();
    }

    let valid_bp = synth_bp(false, 2, 4, 2, &[2, 3, 1, 1]);
    let bp_hdr_end = Lerc2Header::parse(&valid_bp, true).unwrap().mask_offset + 8; // +4+4 f32 depth min/max
    let mut bad_pred = valid_bp.clone();
    bad_pred[bp_hdr_end + 2] = 3;
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_pred).unwrap();
    assert!(decode(&bad_pred, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    // Invalid pred truncated right at bp marker (blob_size at 34..38!)
    let mut trunc_pred = valid_bp[..bp_hdr_end + 2].to_vec();
    let ts = (trunc_pred.len() as i32).to_le_bytes();
    trunc_pred[34..38].copy_from_slice(&ts);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut trunc_pred).unwrap();
    assert!(decode(&trunc_pred, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    // Plane header truncated, index mismatch, nBytes<=0, payload truncated, wrong lengths
    let plane0_off = bp_hdr_end + 3;
    let mut trunc_ph = valid_bp[..plane0_off + 3].to_vec();
    let ts2 = (trunc_ph.len() as i32).to_le_bytes();
    trunc_ph[34..38].copy_from_slice(&ts2);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut trunc_ph).unwrap();
    assert!(decode(&trunc_ph, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    let mut bad_idx = valid_bp.clone();
    bad_idx[plane0_off] = 9;
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_idx).unwrap();
    assert!(decode(&bad_idx, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    let mut bad_nbytes = valid_bp.clone();
    bad_nbytes[plane0_off + 2..plane0_off + 6].copy_from_slice(&0i32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_nbytes).unwrap();
    assert!(decode(&bad_nbytes, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    let mut huge_nbytes = valid_bp.clone();
    huge_nbytes[plane0_off + 2..plane0_off + 6].copy_from_slice(&9999i32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut huge_nbytes).unwrap();
    assert!(decode(&huge_nbytes, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    // Wrong raw length, wrong const length, wrong const count, unsupported cm=9, PackBits RLE errors
    let make_p0_err = |body: &[u8]| {
        let mut blob = valid_bp[..plane0_off].to_vec();
        blob.push(0);
        blob.push(0);
        blob.extend_from_slice(&(body.len() as i32).to_le_bytes());
        blob.extend_from_slice(body);
        blob.extend_from_slice(&[0u8; 4]);
        let sz = (blob.len() as i32).to_le_bytes();
        blob[34..38].copy_from_slice(&sz);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut blob).unwrap();
        assert!(decode(&blob, 1, 4, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());
    };
    make_p0_err(&[1, 0, 0]); // const len != 5
    make_p0_err(&[1, 0, 99, 0, 0, 0]); // const count != total (8)
    make_p0_err(&[2, 1, 2]); // raw len != 8
    make_p0_err(&[9, 1, 2]); // unsupported cm = 9
    make_p0_err(&[3]); // PackBits RLE header missing
    make_p0_err(&[3, 0x05, 1, 2]); // RLE literal truncated
    make_p0_err(&[
        3, 0x0f, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ]); // RLE literal overflow
    make_p0_err(&[3, 0x80]); // RLE run byte missing
    make_p0_err(&[3, 0x80 | 0x14, 7]); // RLE run overflow
    make_p0_err(&[3, 0x80 | 6, 7, 99]); // RLE trailing bytes (total=8, 8 bytes + extra 99)

    // Unsupported LERC2 outer payload mode (0x05)
    let mut bad_outer = v6_ok.clone();
    let ok_h = Lerc2Header::parse(&bad_outer, true).unwrap();
    bad_outer[ok_h.mask_offset + ok_h.num_bytes_mask + 8] = 0x05;
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_outer).unwrap();
    assert!(decode(&bad_outer, 1, 2, 2, 1, 0, None, &mut [0.0f32; 4]).is_err());

    // 4D noData sentinel choosing across integer & float edges + None fallback for Float & u8
    // 1) Float where min = -3.0e38 triggers above sentinel, and max = 2.999_999_9e38 exercises precision check + fallback
    let f32_edge = [-3.0e38f32, f32::NAN, 10.0, 20.0];
    let b_edge1 = encode_4d(
        &f32_edge,
        2,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[f64::NAN],
    )
    .unwrap();
    let mut d_edge1 = [0.0f32; 4];
    let mut u_nd = [false];
    let mut v_nd = [0.0];
    decode_4d(
        &b_edge1,
        2,
        2,
        1,
        1,
        0,
        None,
        &mut d_edge1,
        &mut u_nd,
        &mut v_nd,
    )
    .unwrap();
    assert!(u_nd[0] && d_edge1[1].is_nan());

    // 2) Float out-of-range [-3.5e38, 3.5e38] + noData = NaN -> choose_temp_no_data returns None -> lossless fallback with safe_orig = 0.0
    let f32_full = [-3.2e38f32, f32::NAN, 3.2e38, 1.0];
    let b_full = encode_4d(
        &f32_full,
        2,
        2,
        1,
        1,
        0,
        None,
        1.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[f64::NAN],
    )
    .unwrap();
    let mut d_full = [0.0f32; 4];
    decode_4d(
        &b_full,
        2,
        2,
        1,
        1,
        0,
        None,
        &mut d_full,
        &mut u_nd,
        &mut v_nd,
    )
    .unwrap();
    assert!(u_nd[0] && d_full[1].is_nan() && d_full[0] == -3.2e38);

    // 3) 4D noData with all-8 sample types (i8, u8, i16, u16, i32, u32, f64) so choose_temp_no_data arms all execute
    macro_rules! check_nd_type {
        ($ty:ty, $v0:expr, $v1:expr, $v2:expr, $nd:expr) => {{
            let arr = [$v0, $nd, $v1, $v2];
            let blob = encode_4d(
                &arr,
                2,
                2,
                1,
                1,
                0,
                None,
                0.0,
                CodecVersion::Lerc2V6,
                &[true],
                &[$nd as f64],
            )
            .unwrap();
            let mut out = [0 as $ty; 4];
            let mut u = [false];
            let mut v = [0.0];
            decode_4d(&blob, 2, 2, 1, 1, 0, None, &mut out, &mut u, &mut v).unwrap();
            assert!(u[0]);
            assert_eq!(out, arr);
        }};
    }
    check_nd_type!(i8, -10i8, 20i8, 30i8, -99i8);
    check_nd_type!(u8, 10u8, 20u8, 30u8, 250u8);
    check_nd_type!(i16, -100i16, 200i16, 300i16, -999i16);
    check_nd_type!(u16, 100u16, 200u16, 300u16, 65000u16);
    check_nd_type!(i32, -1000i32, 2000i32, 3000i32, -999_999i32);
    check_nd_type!(u32, 1000u32, 2000u32, 3000u32, 999_999u32);
    check_nd_type!(f64, -1.5e100f64, 2.5f64, 3.5f64, -1.0f64);
    check_nd_type!(f64, -9_007_199_254_740_994.0f64, 2.5f64, 3.5f64, -1.0f64);

    // Lossy quantized 4D noData tolerance recovery where decoded quantized value != mapped yet within tol and (< z_min or > z_max)
    for (nd_val, px0) in [(-10.0f64, -9.5f32), (20.0f64, 19.5f32)] {
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V6,
            checksum: 0,
            n_rows: 2,
            n_cols: 2,
            n_depth: 1,
            num_valid_pixel: 4,
            micro_block_size: 8,
            blob_size: 0,
            data_type: lerc_rs::header::DataType::Float,
            n_remaining_bands: 0,
            uses_no_data: true,
            is_int: false,
            max_z_error: 1.0,
            z_min: 0.0,
            z_max: 10.0,
            no_data_val: nd_val,
            no_data_val_orig: -999.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V6),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        b.extend_from_slice(&(-10.0f32).to_le_bytes()); // depth_min
        b.extend_from_slice(&20.0f32.to_le_bytes()); // depth_max
        b.push(0x00); // outer mode 0 (tiles)
        b.push(0x00); // tile mode 0 raw
        for v in [px0, 0.0, 5.0, 10.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut b).unwrap();
        let mut tol_out = [0.0f32; 4];
        decode_4d(&b, 1, 2, 2, 1, 0, None, &mut tol_out, &mut u_nd, &mut v_nd).unwrap();
        assert!(u_nd[0] && tol_out[0] == -999.0);
    }

    // Lossy quantized 4D noData near sentinel triggers tolerance clamping/restore in decode_single_band & decode_tiles
    let f32_lossy_nd = [10.0f32, f32::NAN, 11.1, 12.2, 13.3, 14.4, 15.5, 16.6];
    let b_lossy_nd = encode_4d(
        &f32_lossy_nd,
        2,
        2,
        2,
        1,
        0,
        None,
        0.5,
        CodecVersion::Lerc2V6,
        &[true],
        &[f64::NAN],
    )
    .unwrap();
    let mut d_lossy_nd = [0.0f32; 8];
    decode_4d(
        &b_lossy_nd,
        2,
        2,
        2,
        1,
        0,
        None,
        &mut d_lossy_nd,
        &mut u_nd,
        &mut v_nd,
    )
    .unwrap();
    assert!(u_nd[0] && d_lossy_nd[1].is_nan());

    // Handcrafted decode_tiles edge cases:
    // 1) is_depth_diff raw mode=0 for i32 and f32 + block errors (missing header, column-check v4 & v5, truncated raw, invalid otype, truncated 1B/2B/4B offsets)
    let make_tile_blob = |ver: CodecVersion,
                          dt: lerc_rs::header::DataType,
                          n_depth: usize,
                          z_mins: &[u8],
                          z_maxs: &[u8],
                          tile_payload: &[u8]|
     -> Vec<u8> {
        let hdr = Lerc2Header {
            version: ver,
            checksum: 0,
            n_rows: 2,
            n_cols: 2,
            n_depth,
            num_valid_pixel: 4,
            micro_block_size: 8,
            blob_size: 0,
            data_type: dt,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: dt.is_integer(),
            max_z_error: 0.0,
            z_min: 1.0,
            z_max: 10.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(ver),
        };
        let mut blob = Vec::new();
        hdr.write(&mut blob).unwrap();
        if ver >= CodecVersion::Lerc2V4 {
            blob.extend_from_slice(z_mins);
            blob.extend_from_slice(z_maxs);
        }
        blob.push(0x00); // outer mode 0 (tiles)
        blob.extend_from_slice(tile_payload);
        Lerc2Header::patch_size_and_checksum(ver, &mut blob).unwrap();
        blob
    };
    // Raw depth_diff i32 (n_depth=2, block d0=[1,2,3,4], block d1 depth-diff mode=0 raw [10,10,10,10])
    let mut i32_dd_raw = vec![0x00u8]; // d=0: mode=0 raw
    for x in [1i32, 2, 3, 4] {
        i32_dd_raw.extend_from_slice(&x.to_le_bytes());
    }
    i32_dd_raw.push(1u8 << 2); // d=1: is_depth_diff=1 (bit2=1), mode=0 raw
    for x in [10i32, 10, 10, 10] {
        i32_dd_raw.extend_from_slice(&x.to_le_bytes());
    }
    let z4_i32 = [1i32.to_le_bytes(), 1i32.to_le_bytes()].concat();
    let zm_i32 = [20i32.to_le_bytes(), 20i32.to_le_bytes()].concat();
    let i32_dd_blob = make_tile_blob(
        CodecVersion::Lerc2V5,
        lerc_rs::header::DataType::Int,
        2,
        &z4_i32,
        &zm_i32,
        &i32_dd_raw,
    );
    let mut out_dd_i32 = [0i32; 8];
    decode(&i32_dd_blob, 2, 2, 2, 1, 0, None, &mut out_dd_i32).unwrap();
    assert_eq!(out_dd_i32, [1, 11, 2, 12, 3, 13, 4, 14]);

    // Raw depth_diff f32 (exercises vals_dt != DataType::Int branch)
    let mut f32_dd_raw = vec![0x00u8];
    for x in [1.0f32, 2.0, 3.0, 4.0] {
        f32_dd_raw.extend_from_slice(&x.to_le_bytes());
    }
    f32_dd_raw.push(1u8 << 2);
    for x in [0.5f32, 0.5, 0.5, 0.5] {
        f32_dd_raw.extend_from_slice(&x.to_le_bytes());
    }
    let z4_f32 = [1.0f32.to_le_bytes(), 1.0f32.to_le_bytes()].concat();
    let zm_f32 = [10.0f32.to_le_bytes(), 10.0f32.to_le_bytes()].concat();
    let f32_dd_blob = make_tile_blob(
        CodecVersion::Lerc2V5,
        lerc_rs::header::DataType::Float,
        2,
        &z4_f32,
        &zm_f32,
        &f32_dd_raw,
    );
    let mut out_dd_f32 = [0.0f32; 8];
    decode(&f32_dd_blob, 2, 2, 2, 1, 0, None, &mut out_dd_f32).unwrap();
    assert_eq!(out_dd_f32, [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]);

    // Tile errors: missing block header, v4 column check mismatch, v5 column check mismatch, truncated raw block, invalid otype=3, truncated 1B/2B/4B offsets
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V4,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[0x04 << 2]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[0x04 << 2]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[0x00, 1, 2]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    // Unsupported offset type & truncated offsets across remaining (dt, otype) arms (Char uses 8-bit sub_mode=0 prefix!)
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Float,
                1,
                &1.0f32.to_le_bytes(),
                &10.0f32.to_le_bytes(),
                &[(3 << 6) | 3, 0, 0, 0, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Char,
                1,
                &1i8.to_le_bytes(),
                &10i8.to_le_bytes(),
                &[0, 3]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i8; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::UInt,
                1,
                &1u32.to_le_bytes(),
                &10u32.to_le_bytes(),
                &[(1 << 6) | 3, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::UShort,
                1,
                &1u16.to_le_bytes(),
                &10u16.to_le_bytes(),
                &[3, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u16; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::UInt,
                1,
                &1u32.to_le_bytes(),
                &10u32.to_le_bytes(),
                &[3, 0, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Float,
                1,
                &1.0f32.to_le_bytes(),
                &10.0f32.to_le_bytes(),
                &[3, 0, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Float,
                1,
                &1.0f32.to_le_bytes(),
                &10.0f32.to_le_bytes(),
                &[(1 << 6) | 3, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 4]
        )
        .is_err()
    );
    // Truncated 1B, 2B, 4B, 8B offsets + bitstuff_decode error in mode=1
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[(3 << 6) | 3]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[(2 << 6) | 3, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[3, 0, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Double,
                1,
                &1.0f64.to_le_bytes(),
                &10.0f64.to_le_bytes(),
                &[3, 0, 0, 0]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f64; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[(3 << 6) | 1, 0, 0xff]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );

    // Quantized is_depth_diff block (d=0 raw [1,2,3,4], d=1 diff const bitstuffed with 0s -> +0 offset + bitstuff [1,1,1,1])
    let mut dd_q = vec![0x00u8];
    for x in [1i32, 2, 3, 4] {
        dd_q.extend_from_slice(&x.to_le_bytes());
    }
    dd_q.push((3 << 6) | (1 << 2) | 1); // d=1: otype=3 (u8 offset), is_depth_diff=1, mode=1 (bitstuff)
    dd_q.push(5); // offset = +5
    lerc_rs::bitstuffer::bitstuff_encode(
        &[0, 1, 0, 1],
        lerc_rs::bitstuffer::BitStuffFlavor::V3Plus,
        &mut dd_q,
    )
    .unwrap();
    let mut dd_hdr = Lerc2Header {
        version: CodecVersion::Lerc2V5,
        checksum: 0,
        n_rows: 2,
        n_cols: 2,
        n_depth: 2,
        num_valid_pixel: 4,
        micro_block_size: 8,
        blob_size: 0,
        data_type: lerc_rs::header::DataType::Int,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: true,
        max_z_error: 0.5,
        z_min: 1.0,
        z_max: 10.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: 0,
        mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
    };
    let mut dd_q_blob = Vec::new();
    dd_hdr.write(&mut dd_q_blob).unwrap();
    dd_q_blob.extend_from_slice(&z4_i32);
    dd_q_blob.extend_from_slice(&zm_i32);
    dd_q_blob.push(0x00);
    dd_q_blob.extend_from_slice(&dd_q);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut dd_q_blob).unwrap();
    dd_hdr = Lerc2Header::parse(&dd_q_blob, true).unwrap();
    assert_eq!(dd_hdr.max_z_error, 0.5);
    decode(&dd_q_blob, 2, 2, 2, 1, 0, None, &mut out_dd_i32).unwrap();
    assert_eq!(out_dd_i32, [1, 6, 2, 8, 3, 8, 4, 10]);

    // decode_tiles non-depth-diff mode=1 quantized 4D noData where vf == no_data_val < depth_mins[0] hits `if is_nd { vf }`
    {
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V6,
            checksum: 0,
            n_rows: 2,
            n_cols: 2,
            n_depth: 1,
            num_valid_pixel: 4,
            micro_block_size: 8,
            blob_size: 0,
            data_type: lerc_rs::header::DataType::Float,
            n_remaining_bands: 0,
            uses_no_data: true,
            is_int: false,
            max_z_error: 0.5,
            z_min: 0.0,
            z_max: 10.0,
            no_data_val: -2.0,
            no_data_val_orig: -999.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V6),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        b.extend_from_slice(&0.0f32.to_le_bytes()); // depth_min > no_data_val (-2.0)
        b.extend_from_slice(&10.0f32.to_le_bytes());
        b.push(0x00); // outer mode 0 (tiles)
        b.push((1 << 6) | 1); // mode=1 bitstuffed, otype=1 (i16)
        b.extend_from_slice(&(-2i16).to_le_bytes());
        lerc_rs::bitstuffer::bitstuff_encode(
            &[0, 2, 5, 10],
            lerc_rs::bitstuffer::BitStuffFlavor::V3Plus,
            &mut b,
        )
        .unwrap();
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut b).unwrap();
        let mut out_tnd = [0.0f32; 4];
        decode_4d(&b, 1, 2, 2, 1, 0, None, &mut out_tnd, &mut u_nd, &mut v_nd).unwrap();
        assert_eq!(out_tnd[0], -999.0);
    }

    // Masked WriteDataOneBlock (raw mode=1) + masked BitPlane f32 & f64 (cover m == 0 skip arms!)
    let mut pmask = vec![1u8; 4];
    pmask[0] = 0;
    let raw_masked = encode(
        &raw_i32,
        1,
        2,
        2,
        1,
        1,
        Some(&pmask),
        0.0,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let mut raw_m_out = [9i32; 4];
    let mut raw_mm = [0u8; 4];
    decode(
        &raw_masked,
        1,
        2,
        2,
        1,
        1,
        Some(&mut raw_mm),
        &mut raw_m_out,
    )
    .unwrap();
    assert_eq!(raw_m_out[0], 0);
    assert_eq!(&raw_m_out[1..], &raw_i32[1..]);

    let mut pmask_bp = vec![1u8; 32 * 32];
    pmask_bp[0] = 0;
    let bp_f32_masked = encode(
        &bp_f32,
        1,
        32,
        32,
        1,
        1,
        Some(&pmask_bp),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut bp_m_out = vec![0u8; 32 * 32];
    decode(
        &bp_f32_masked,
        1,
        32,
        32,
        1,
        1,
        Some(&mut bp_m_out),
        &mut bp_f32_out,
    )
    .unwrap();
    assert_eq!(bp_m_out[0], 0);
    assert_eq!(bp_f32_out, bp_f32);
    let bp_f64_masked = encode(
        &bp_f64,
        1,
        32,
        32,
        1,
        1,
        Some(&pmask_bp),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    decode(
        &bp_f64_masked,
        1,
        32,
        32,
        1,
        1,
        Some(&mut bp_m_out),
        &mut bp_f64_out,
    )
    .unwrap();
    assert_eq!(bp_m_out[0], 0);
    assert_eq!(bp_f64_out, bp_f64);

    // Truncated BitPlane cm=0 Huffman body, invalid f64 BitPlane, mode=1 missing offset, bad LERC1 via decode, bad LERC2 via decode_to_f64
    make_p0_err(&[0, 1, 2, 3]);
    let bad_bp64 = synth_bp(true, 2, 4, 2, &[2, 3, 1, 1, 1, 1, 1, 1]);
    let mut bad_bp64_corrupt = bad_bp64.clone();
    let bp64_end = Lerc2Header::parse(&bad_bp64_corrupt, true)
        .unwrap()
        .mask_offset
        + 16;
    bad_bp64_corrupt[bp64_end + 2] = 3;
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_bp64_corrupt).unwrap();
    assert!(decode(&bad_bp64_corrupt, 1, 4, 2, 1, 0, None, &mut [0.0f64; 8]).is_err());
    assert!(
        decode(
            &make_tile_blob(
                CodecVersion::Lerc2V5,
                lerc_rs::header::DataType::Int,
                1,
                &1i32.to_le_bytes(),
                &10i32.to_le_bytes(),
                &[(3 << 6) | 1]
            ),
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );
    let mut bad_l1_magic = l1_sample.clone();
    bad_l1_magic[10..14].copy_from_slice(&99i32.to_le_bytes());
    assert!(decode(&bad_l1_magic, 1, 2, 2, 1, 0, None, &mut [0.0f32; 4]).is_err());
    assert!(decode_to_f64(&bad_bp64_corrupt, 1, 4, 2, 1, 0, None, &mut [0.0f64; 8]).is_err());
    // 2-band corrupt band 1 checksum & corrupt band 0 mask RLE & corrupt u8 Huffman sub_mode=1
    let two_b = encode(
        &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        1,
        2,
        2,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut bad_b1_chk = two_b.clone();
    let tb0 = Lerc2Header::parse(&two_b, true).unwrap().blob_size;
    bad_b1_chk[tb0 + 10] ^= 0xff;
    assert!(decode(&bad_b1_chk, 1, 2, 2, 2, 0, None, &mut [0.0f32; 8]).is_err());
    let mut bad_rle_m = masked_blob.clone();
    let moff = Lerc2Header::parse(&masked_blob, true).unwrap().mask_offset;
    bad_rle_m[moff] ^= 0xff;
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_rle_m).unwrap();
    assert!(decode(&bad_rle_m, 1, 2, 2, 1, 0, None, &mut [0u8; 4]).is_err());
    let mut bad_u8_huff = masked_blob.clone();
    let moff2 = Lerc2Header::parse(&bad_u8_huff, true).unwrap().mask_offset + 2;
    bad_u8_huff.truncate(moff2);
    bad_u8_huff.extend_from_slice(&[0x00, 0x01, 0x00]); // outer=0, sub_mode=1 (Huffman), truncated table
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_u8_huff).unwrap();
    assert!(decode(&bad_u8_huff, 1, 2, 2, 1, 0, None, &mut [0u8; 4]).is_err());

    // Overflow & DoS allocation limit guards on public entry points
    assert!(
        encode_4d(
            &[0.0f32; 0],
            usize::MAX,
            2,
            2,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6,
            &[false],
            &[0.0]
        )
        .is_err()
    );
    assert!(decode(&v6_ok, usize::MAX, 2, 2, 1, 0, None, &mut [0.0f64; 0]).is_err());
    assert!(decode(&v6_ok, 1, 100_000, 100_000, 1, 0, None, &mut [0.0f64; 0]).is_err());
    assert!(
        decode_4d(
            &v6_ok,
            1,
            100_000,
            100_000,
            1,
            0,
            None,
            &mut [0.0f64; 0],
            &mut [false],
            &mut [0.0]
        )
        .is_err()
    );
    assert!(decode_to_f64(&v6_ok, usize::MAX, 2, 2, 1, 0, None, &mut [0.0f64; 0]).is_err());
    assert!(decode_to_f64(&v6_ok, 1, 100_000, 100_000, 1, 0, None, &mut [0.0f64; 0]).is_err());
    assert!(lerc_rs::header::get_data_ranges(&v6_ok, usize::MAX, 1).is_err());
    assert!(lerc_rs::header::get_data_ranges(&v6_ok, 100_000_000, 4).is_err());
    assert!(lerc_rs::lerc1::inspect_blob(&l1_sample, 4).is_err());
    assert!(lerc_rs::lerc1::decode_lerc1(&l1_sample, 4).is_err());
    assert!(lerc_rs::lerc1::encode_lerc1(&[], usize::MAX, 2, None, 0.0).is_err());
    assert!(lerc_rs::lerc1::encode_lerc1(&[], 100_000, 100_000, None, 0.0).is_err());

    // Negative header field sweeps + invalid data_type on LERC1 and LERC2 headers
    let l1_valid = encode(&[1.0f32; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc1).unwrap();
    for off in [34usize, 38, 42, 50, 54, 58] {
        let mut bad = l1_valid.clone();
        bad[off..off + 4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(lerc_rs::header::Lerc1Header::parse(&bad).is_err());
    }
    let l2_v6_single = encode(
        &[1.0f32; 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    for off in [14usize, 18, 22, 26, 30, 34, 42, 90] {
        let mut bad = l2_v6_single.clone();
        bad[off..off + 4].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(Lerc2Header::parse(&bad, false).is_err());
    }
    let mut bad_dt = l2_v6_single.clone();
    bad_dt[38..42].copy_from_slice(&99i32.to_le_bytes());
    assert!(Lerc2Header::parse(&bad_dt, false).is_err());

    // Truncated legacy Cnt tile inside LERC1
    let mut bad_l1_cnt = l1_valid.clone();
    bad_l1_cnt[34..38].copy_from_slice(&1i32.to_le_bytes());
    bad_l1_cnt[38..42].copy_from_slice(&1i32.to_le_bytes());
    bad_l1_cnt[42..46].copy_from_slice(&1i32.to_le_bytes()); // num_bytes_cnt=1, payload=[0x00] (raw 4 floats needed -> Err)
    bad_l1_cnt.insert(50, 0x00);
    assert!(lerc_rs::lerc1::decode_lerc1(&bad_l1_cnt, 1 << 20).is_err());
    // LERC1 quantization exact = false (`1.0` vs `16_777_218.0`, max_z_error = 1.0 -> recon = 16_777_220.0, diff = 2.0 > 1.0)
    let exact_fail_l1 = [1.0f32, 16_777_218.0, 1.0, 16_777_218.0];
    let ef_blob = lerc_rs::lerc1::encode_lerc1(&exact_fail_l1, 2, 2, None, 1.0).unwrap();
    assert_eq!(
        lerc_rs::lerc1::decode_lerc1(&ef_blob, 1 << 20).unwrap().1,
        exact_fail_l1
    );
}

#[test]
fn lerc1_malformed_truncated_tile_safe_rejection() {
    // Regression test for BUG-CODEC-001 (`libLerc.so.4` SIGSEGV on `lerc_getBlobInfo` and
    // `lerc_decode` when given a truncated 67-byte `CntZImage ` blob with empty Cnt part
    // and 1-byte/2-byte Z-tile headers).
    let mut header = Vec::with_capacity(67);
    header.extend_from_slice(LERC1_MAGIC);
    header.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    header.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    header.extend_from_slice(&2i32.to_le_bytes());
    header.extend_from_slice(&2i32.to_le_bytes());
    header.extend_from_slice(&0.0f64.to_le_bytes());
    Lerc1Header::write_part_header(&mut header, 0, 0, 0, 1.0).unwrap();

    let mut blob_z1 = header.clone();
    Lerc1Header::write_part_header(&mut blob_z1, 1, 1, 1, 0.0).unwrap();
    blob_z1.push(0x01);
    assert_eq!(blob_z1.len(), 67);
    assert!(parse_blob_info(&blob_z1).is_err());
    let mut out = [0.0f32; 4];
    let mut mask = [0u8; 4];
    assert!(decode(&blob_z1, 1, 2, 2, 1, 1, Some(&mut mask), &mut out).is_err());

    let mut blob_z2 = header;
    Lerc1Header::write_part_header(&mut blob_z2, 1, 1, 2, 0.0).unwrap();
    blob_z2.extend_from_slice(&[0x41, 0x00]);
    assert!(decode(&blob_z2, 1, 2, 2, 1, 1, Some(&mut mask), &mut out).is_err());
}

#[test]
fn r1_safety_and_edge_coverage() {
    use lerc_rs::bitstuffer::{BitStuffFlavor, bitstuff_decode, bitstuff_encode};
    use lerc_rs::huffman::{HuffmanTable, decode_huffman_raw, encode_huffman_raw};

    // SAFE-S1T07-001: reject out-of-range micro_block_size (0 and 257), accept custom 16
    let valid_u16 = encode(
        &[1u16, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    for bad_mbs in [0i32, 257] {
        let mut bad = valid_u16.clone();
        bad[30..34].copy_from_slice(&bad_mbs.to_le_bytes());
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad).unwrap();
        assert!(Lerc2Header::parse(&bad, true).is_err());
    }

    // SAFE-S1T07-002: reject NaN/inverted zMin..zMax in header and per-depth arrays, plus zMax-only clamp
    let v6_2x2 = encode(
        &[10.0f32, 20.0, 30.0, 40.0],
        1,
        2,
        2,
        1,
        0,
        None,
        0.5,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    for bad_rng in [(f64::NAN, 10.0), (10.0, f64::NAN), (50.0, 10.0)] {
        let mut bad = v6_2x2.clone();
        bad[58..66].copy_from_slice(&bad_rng.0.to_le_bytes());
        bad[66..74].copy_from_slice(&bad_rng.1.to_le_bytes());
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad).unwrap();
        assert!(Lerc2Header::parse(&bad, true).is_err());
    }
    let h2x2 = Lerc2Header::parse(&v6_2x2, true).unwrap();
    let mut bad_depth_rng = v6_2x2.clone();
    bad_depth_rng[h2x2.mask_offset..h2x2.mask_offset + 4].copy_from_slice(&100.0f32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_depth_rng).unwrap();
    assert!(decode(&bad_depth_rng, 1, 2, 2, 1, 0, None, &mut [0.0f32; 4]).is_err());

    // zMax-only clamp: raise zMin slightly in depth_mins while keeping zMin <= zMax -> values stay at offset
    let mut zmax_only = v6_2x2.clone();
    zmax_only[58..66].copy_from_slice(&15.0f64.to_le_bytes());
    zmax_only[h2x2.mask_offset..h2x2.mask_offset + 4].copy_from_slice(&15.0f32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut zmax_only).unwrap();
    let mut zm_out = [0.0f32; 4];
    decode(&zmax_only, 1, 2, 2, 1, 0, None, &mut zm_out).unwrap();
    assert_eq!(zm_out[0], 10.0);

    // SAFE-S1T07-003: huge n_bands / overflow checks run BEFORE band allocations
    let mut tmp1 = [0.0f32; 1];
    let mut nd_u = [false; 1];
    let mut nd_v = [0.0f64; 1];
    assert!(
        encode(
            &tmp1,
            1,
            1,
            1,
            usize::MAX,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V4
        )
        .is_err()
    );
    assert!(decode(&v6_2x2, 1, 2, 2, usize::MAX, 0, None, &mut tmp1).is_err());
    assert!(
        decode_4d(
            &v6_2x2,
            1,
            2,
            2,
            usize::MAX,
            0,
            None,
            &mut tmp1,
            &mut nd_u,
            &mut nd_v
        )
        .is_err()
    );
    assert!(decode_to_f64(&v6_2x2, 1, 2, 2, usize::MAX, 0, None, &mut nd_v).is_err());
    let mut nd_v2 = nd_v;
    assert!(
        decode_to_f64_4d(
            &v6_2x2,
            1,
            2,
            2,
            usize::MAX,
            0,
            None,
            &mut nd_v,
            &mut nd_u,
            &mut nd_v2
        )
        .is_err()
    );

    // SAFE-S1T07-004: skewed 42-symbol histogram hits depth > 32 limit and exact Kraft refill without collision
    let mut skewed_counts = [0u64; 256];
    let mut a = 1u64;
    let mut b = 1u64;
    for slot in skewed_counts.iter_mut().take(42) {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let tbl = HuffmanTable::from_counts(&skewed_counts).expect("skewed 42-sym table");
    let kraft: u64 = tbl
        .code_lengths
        .iter()
        .filter(|&&l| l > 0)
        .map(|&l| 1u64 << (32 - usize::from(l)))
        .sum();
    assert_eq!(kraft, 1u64 << 32);
    let mut raw_syms = Vec::with_capacity(64);
    for s in 0..42u8 {
        raw_syms.push(s);
    }
    let hraw = encode_huffman_raw(&raw_syms, BitStuffFlavor::V3Plus)
        .unwrap()
        .unwrap();
    let (hdec, _) = decode_huffman_raw(&hraw, raw_syms.len(), BitStuffFlavor::V3Plus).unwrap();
    assert_eq!(hdec, raw_syms);

    // SAFE-S1T07-005: reject non-finite max_z_error or non-finite 2 * max_z_error
    for bad_err in [-0.1, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            encode(
                &[1.0f32; 4],
                1,
                2,
                2,
                1,
                0,
                None,
                bad_err,
                CodecVersion::Lerc1
            )
            .is_err()
        );
        assert!(
            encode(
                &[1.0f32; 4],
                1,
                2,
                2,
                1,
                0,
                None,
                bad_err,
                CodecVersion::Lerc2V6
            )
            .is_err()
        );
        let mut bad_hdr = v6_2x2.clone();
        bad_hdr[50..58].copy_from_slice(&bad_err.to_le_bytes());
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_hdr).unwrap();
        assert!(Lerc2Header::parse(&bad_hdr, false).is_err());
    }

    // SAFE-S1T07-006: prevalidate decompress limits + patch_size_and_checksum short guard
    assert!(Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut [0u8; 10]).is_err());
    assert!(
        decompress_tiff_lerc(
            &[0u8; 10],
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            1,
            None,
            &mut [0.0f32; 4]
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_4d(
            &[0u8; 10],
            AddCompression::Deflate,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0.0f32; 4],
            &mut [false; 2],
            &mut [0.0f64; 1]
        )
        .is_err()
    );
    let mut big_out = [0.0f32; 4];
    assert!(
        decompress_tiff_lerc(
            &[0u8; 10],
            AddCompression::Zstd,
            usize::MAX,
            1,
            1,
            1,
            0,
            None,
            &mut big_out
        )
        .is_err()
    );

    // BitStuffer2 2-bit, 4-bit, 8-bit, 16-bit, 32-bit odd-length roundtrips & corrupt LUT rejections
    for (max_v, n) in [(3u32, 7usize), (15, 7), (255, 5), (65535, 3), (u32::MAX, 3)] {
        let vals: Vec<u32> = (0..n)
            .map(|i| if i == 0 { max_v } else { i as u32 })
            .collect();
        let mut enc = Vec::new();
        bitstuff_encode(&vals, BitStuffFlavor::V3Plus, &mut enc).unwrap();
        let (dec, _) = bitstuff_decode(&enc, BitStuffFlavor::V3Plus, Some(n), n).unwrap();
        assert_eq!(dec, vals);
    }
    assert!(bitstuff_decode(&[0x80, 0x04], BitStuffFlavor::V3Plus, Some(4), 4).is_err());
    // LUT corrupt cases: n_lut < 2, truncated LUT, OOB index
    assert!(bitstuff_decode(&[0x80 | 0x20 | 5, 4], BitStuffFlavor::V3Plus, Some(4), 4).is_err());
    assert!(bitstuff_decode(&[0x80 | 0x20 | 5, 4, 1], BitStuffFlavor::V3Plus, Some(4), 4).is_err());
    assert!(
        bitstuff_decode(
            &[0x80 | 0x20 | 8, 4, 2, 99],
            BitStuffFlavor::V3Plus,
            Some(4),
            4
        )
        .is_err()
    );
    assert!(
        bitstuff_decode(
            &[0x80 | 0x20 | 8, 4, 3, 99, 100, 0x03],
            BitStuffFlavor::V3Plus,
            Some(4),
            4
        )
        .is_err()
    );

    // Custom mbs = 16 LERC2 blob roundtrip + BitStuffer2 LUT block roundtrip via LERC2
    let lut_data: Vec<u16> = (0..16 * 16).map(|i| [100u16, 1100, 4000][i % 3]).collect();
    let lut_blob = encode(&lut_data, 1, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut lut_out = vec![0u16; 256];
    decode(&lut_blob, 1, 16, 16, 1, 0, None, &mut lut_out).unwrap();
    assert_eq!(lut_out, lut_data);

    // Direct 4-corner mixed-mask BitStuffer 1-bit + 2-bit/4-bit block roundtrips
    let rle1 = lerc_rs::bitstuffer::rle_encode_bytes(&[1, 1, 1, 0, 2, 3]);
    let d1 = lerc_rs::bitstuffer::rle_decode_bytes(&rle1, 6, 100).unwrap();
    assert_eq!(d1, &[1, 1, 1, 0, 2, 3]);
    // 1-bit + 2-bit odd-length BitStuffer V3Plus roundtrip
    for n in [3usize, 5, 64] {
        let v2: Vec<u32> = (0..n).map(|i| (i % 4) as u32).collect();
        let mut e2 = Vec::new();
        bitstuff_encode(&v2, BitStuffFlavor::V3Plus, &mut e2).unwrap();
        let (d2, _) = bitstuff_decode(&e2, BitStuffFlavor::V3Plus, Some(n), n).unwrap();
        assert_eq!(d2, v2);
    }

    // Exercise LercSample::read_le / write_le across all 8 types (including truncated reads)
    macro_rules! check_rw_le {
        ($ty:ty, $val:expr) => {{
            let mut buf = Vec::new();
            let v: $ty = $val;
            v.write_le(&mut buf);
            assert_eq!(<$ty as LercSample>::read_le(&buf).unwrap(), v);
            assert!(<$ty as LercSample>::read_le(&[]).is_err());
        }};
    }
    check_rw_le!(i8, -7);
    check_rw_le!(u8, 250);
    check_rw_le!(i16, -1234);
    check_rw_le!(u16, 40000);
    check_rw_le!(i32, -123_456);
    check_rw_le!(u32, 3_000_000_000);
    check_rw_le!(f32, 3.25);
    check_rw_le!(f64, -1.5);

    // Exercise compute_u8_deltas across masked, n_depth=1, and n_depth=3, plus decode_huffman_u8
    let deltas_m = lerc_rs::huffman::compute_u8_deltas(
        &[10u8, 12, 14, 16, 20, 22, 30, 32],
        2,
        2,
        2,
        Some(&[1, 0, 1, 1]),
    );
    assert_eq!(deltas_m.len(), 6);
    let deltas_d1 = lerc_rs::huffman::compute_u8_deltas(&[5u8, 6, 9, 10], 2, 2, 1, None);
    assert_eq!(deltas_d1, vec![5, 1, 4, 1]);
    let deltas_d3 = lerc_rs::huffman::compute_u8_deltas(
        &[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        2,
        2,
        3,
        None,
    );
    assert_eq!(deltas_d3.len(), 12);

    // Skewed Huffman stream with code length > 12 (DecodeTree + read_bit + n_depth=3 & n_depth=4 unmasked)
    let mut long_u8 = vec![0u8; 16384];
    for (idx, val) in [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        .iter()
        .enumerate()
    {
        // Place rare distinct jumps spaced out cleanly so count(delta=0) >> 8192 and rare delta has len >= 13
        let pos = 100 + idx * 1000;
        long_u8[pos] = *val;
    }
    let long_huff = lerc_rs::huffman::try_encode_huffman_u8(
        &long_u8,
        128,
        128,
        1,
        None,
        CodecVersion::Lerc2V6,
        usize::MAX,
        false,
    )
    .unwrap()
    .unwrap();
    let (dec_long, _) = lerc_rs::huffman::decode_huffman_u8(
        &long_huff.1,
        long_huff.0,
        128,
        128,
        1,
        None,
        BitStuffFlavor::V3Plus,
        false,
    )
    .unwrap();
    assert_eq!(dec_long, long_u8);
    // Truncate long Huffman bitstream so read_bit hits EOF cleanly
    assert!(
        lerc_rs::huffman::decode_huffman_u8(
            &long_huff.1[..long_huff.1.len() - 6],
            long_huff.0,
            128,
            128,
            1,
            None,
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );

    // Unmasked smooth u8 n_depth=3 (v2.4 & v2.6) and n_depth=4 (v2.6) + masked i8 mode=2 Huffman
    for (nd, ver) in [
        (3usize, CodecVersion::Lerc2V4),
        (3, CodecVersion::Lerc2V6),
        (4, CodecVersion::Lerc2V6),
    ] {
        let smooth: Vec<u8> = (0..32 * 32 * nd).map(|i| ((i / nd) % 64) as u8).collect();
        let b = encode(&smooth, nd, 32, 32, 1, 0, None, 0.0, ver).unwrap();
        let mut out_s = vec![0u8; smooth.len()];
        decode(&b, nd, 32, 32, 1, 0, None, &mut out_s).unwrap();
        assert_eq!(out_s, smooth);
    }
    let mut m_i8 = vec![1u8; 32 * 32];
    m_i8[0] = 0;
    let rand_i8: Vec<i8> = (0..32 * 32)
        .map(|i| (((i * 73 + 19) % 16) as i8) - 8)
        .collect();
    let enc_i8_m2 = encode(
        &rand_i8,
        1,
        32,
        32,
        1,
        1,
        Some(&m_i8),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut dec_i8_m2 = vec![0i8; rand_i8.len()];
    let mut dm2 = vec![0u8; 32 * 32];
    decode(&enc_i8_m2, 1, 32, 32, 1, 1, Some(&mut dm2), &mut dec_i8_m2).unwrap();
    assert_eq!(&dec_i8_m2[1..], &rand_i8[1..]);

    // decode_huffman_u8 masked & error paths
    let m_huff_data: Vec<u8> = (0..256usize).map(|i| ((i % 16) * 2) as u8).collect();
    let m_huff_mask: Vec<u8> = (0..256).map(|i| u8::from(i % 7 != 0)).collect();
    let mh_enc = lerc_rs::huffman::try_encode_huffman_u8(
        &m_huff_data,
        16,
        16,
        1,
        Some(&m_huff_mask),
        CodecVersion::Lerc2V6,
        usize::MAX,
        false,
    )
    .unwrap()
    .unwrap();
    let (mh_dec, _) = lerc_rs::huffman::decode_huffman_u8(
        &mh_enc.1,
        mh_enc.0,
        16,
        16,
        1,
        Some(&m_huff_mask),
        BitStuffFlavor::V3Plus,
        false,
    )
    .unwrap();
    assert_eq!(
        mh_dec.len(),
        m_huff_mask.iter().filter(|&&b| b != 0).count()
    );
    assert!(
        lerc_rs::huffman::try_encode_huffman_u8(
            &m_huff_data,
            16,
            16,
            1,
            Some(&[1u8; 5]),
            CodecVersion::Lerc2V6,
            usize::MAX,
            false
        )
        .is_err()
    );

    // Unmasked float with single NaN (n_depth=1), mbs=16 n_depth=2 heap tiles, and empty-block corrupt headers
    let nan_img = [1.0f32, f32::NAN, 2.0, 3.0];
    let nan_blob = encode(&nan_img, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut nan_out = [9.0f32; 4];
    let mut nan_mask = [0u8; 4];
    decode(&nan_blob, 1, 2, 2, 1, 1, Some(&mut nan_mask), &mut nan_out).unwrap();
    assert_eq!(nan_mask, [1, 0, 1, 1]);
    assert_eq!(nan_out[0], 1.0);
    assert_eq!(nan_out[1], 0.0);

    // mbs=16 blob crafted cleanly to exercise >64 pixel tile heap scratch in decode_tiles
    let mut mbs16_blob = encode(
        &(0..16 * 16 * 2)
            .map(|i| (i % 50) as u16)
            .collect::<Vec<_>>(),
        2,
        16,
        16,
        1,
        0,
        None,
        0.5,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    // Corrupt empty-block header check (v4 nibble mismatch, v5 bit mismatch, mode != 2) + mbs=16 header
    mbs16_blob[30..34].copy_from_slice(&16i32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut mbs16_blob).unwrap();
    // Note: 16x16 with mbs=16 only has 1 block instead of 4; empty-block corrupt tests below cover block parser errors.
    assert!(decode(&mbs16_blob, 2, 16, 16, 1, 0, None, &mut vec![0u16; 512]).is_err());

    let empty_tile_mask = {
        let mut m = vec![1u8; 16 * 16];
        for r in 0..8 {
            for c in 0..8 {
                m[r * 16 + c] = 0;
            }
        }
        m
    };
    let emp_data: Vec<u16> = (0..256).map(|i| (i * 3) as u16).collect();
    for ver in [CodecVersion::Lerc2V4, CodecVersion::Lerc2V6] {
        let mut eb = encode(&emp_data, 1, 16, 16, 1, 1, Some(&empty_tile_mask), 0.0, ver).unwrap();
        let eh = Lerc2Header::parse(&eb, true).unwrap();
        let mut p_off = eh.mask_offset + eh.num_bytes_mask;
        if ver >= CodecVersion::Lerc2V4 {
            p_off += 4; // depth_mins + depth_maxs (u16 * 2)
        }
        p_off += 1; // payload mode 0
        // Break col_tag / bits5_2 on empty block 0
        let mut bad_col = eb.clone();
        bad_col[p_off] ^= 0x08;
        Lerc2Header::patch_size_and_checksum(ver, &mut bad_col).unwrap();
        assert!(
            decode(
                &bad_col,
                1,
                16,
                16,
                1,
                1,
                Some(&mut vec![0u8; 256]),
                &mut vec![0u16; 256]
            )
            .is_err()
        );
        // Break mode != 2 on empty block 0
        eb[p_off] = (eb[p_off] & !0x03) | 0x03;
        Lerc2Header::patch_size_and_checksum(ver, &mut eb).unwrap();
        assert!(
            decode(
                &eb,
                1,
                16,
                16,
                1,
                1,
                Some(&mut vec![0u8; 256]),
                &mut vec![0u16; 256]
            )
            .is_err()
        );
    }

    // patch_size_and_checksum Lerc1 rejection + get_data_ranges inverted per-depth + header u32 checks
    let mut l1_small = [0u8; 70];
    l1_small[..6].copy_from_slice(b"Lerc1 ");
    assert!(Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc1, &mut l1_small).is_err());
    let mut d_multi_inv = [1i16; 8];
    d_multi_inv[1] = 5;
    d_multi_inv[4] = 9;
    let mb_blob = encode(
        &d_multi_inv,
        1,
        2,
        2,
        2,
        2,
        Some(&[1, 0, 1, 0, 1, 1, 1, 1]),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(decode(&mb_blob, 1, 2, 2, 2, 1, Some(&mut [0u8; 4]), &mut [0i16; 8]).is_err());
    let mut mb_m = [0u8; 8];
    let mut mb_out = [0i16; 8];
    decode(&mb_blob, 1, 2, 2, 2, 2, Some(&mut mb_m), &mut mb_out).unwrap();
}

#[test]
fn r1_deep_coverage_push() {
    // 1. decode_tiles_typed<f64> full coverage: interior mode 2/3/1 (both no_zmax_clamp true & false),
    //    unmasked edge partial mode 1, masked valid_bytes_out=None, 4D noData, decode_to_f64 Double,
    //    truncated mode 0 raw blocks, and v5 n_depth=2 depth-diff f64 blocks (modes 0/1/2/3).
    let mut f64_grid = vec![0.0f64; 24 * 24];
    for r in 0..24 {
        for c in 0..24 {
            let bi = r / 8;
            let bj = c / 8;
            f64_grid[r * 24 + c] = match (bi, bj) {
                (1, 1) => 0.0,
                (1, 0) => 5.5,
                (0, 1) => ((r % 8) * 8 + (c % 8)) as f64 * 0.1,
                _ => (((r * 13 + c * 7) % 100) as f64) * 0.1 + 20.0,
            };
        }
    }
    let f64_blob_v4 = encode(
        &f64_grid,
        1,
        24,
        24,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut f64_dec = vec![0.0f64; 24 * 24];
    decode(&f64_blob_v4, 1, 24, 24, 1, 0, None, &mut f64_dec).unwrap();
    for (&a, &b) in f64_grid.iter().zip(f64_dec.iter()) {
        assert!((a - b).abs() <= 0.0101);
    }
    let mut f64_as_f64 = vec![0.0f64; 24 * 24];
    decode_to_f64(&f64_blob_v4, 1, 24, 24, 1, 0, None, &mut f64_as_f64).unwrap();
    assert_eq!(f64_as_f64, f64_dec);

    // Tight z_max so interior 8x8 bitstuff overflows z_max and exercises clamp path (`no_zmax_clamp = false`).
    let mut f64_clamp = vec![0.0f64; 16 * 16];
    for (i, v) in f64_clamp.iter_mut().enumerate() {
        *v = (i % 11) as f64;
    }
    let f64_clamp_blob = encode(
        &f64_clamp,
        1,
        16,
        16,
        1,
        0,
        None,
        2.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut f64_clamp_out = vec![0.0f64; 16 * 16];
    decode(&f64_clamp_blob, 1, 16, 16, 1, 0, None, &mut f64_clamp_out).unwrap();

    // Unmasked 20x20 border partial tile mode 1 for f64.
    let f64_20: Vec<f64> = (0..20 * 20).map(|i| (i % 29) as f64 * 0.25).collect();
    let f64_20_blob = encode(&f64_20, 1, 20, 20, 1, 0, None, 0.01, CodecVersion::Lerc2V4).unwrap();
    let mut f64_20_out = vec![0.0f64; 20 * 20];
    decode(&f64_20_blob, 1, 20, 20, 1, 0, None, &mut f64_20_out).unwrap();

    // Masked f64 decoded with mask buffer (covers prepare_lerc2_band and decode_tiles_typed<f64> masked).
    let mut m_f64 = vec![1u8; 16 * 16];
    m_f64[0] = 0;
    m_f64[100] = 0;
    let f64_masked_blob = encode(
        &f64_clamp,
        1,
        16,
        16,
        1,
        1,
        Some(&m_f64),
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut f64_masked_out = vec![0.0f64; 16 * 16];
    let mut m_f64_out = vec![0u8; 16 * 16];
    decode(
        &f64_masked_blob,
        1,
        16,
        16,
        1,
        1,
        Some(&mut m_f64_out),
        &mut f64_masked_out,
    )
    .unwrap();
    assert_eq!(f64_masked_out[0], 0.0);
    assert_eq!(m_f64_out, m_f64);

    // f64 4D noData decode_4d (n_depth=2 mixed pixel so band_uses_nd == true with n_masks=0).
    let mut f64_nd = vec![10.0f64; 64 * 2];
    for px in 0..64 {
        f64_nd[px * 2] = if px % 5 == 0 {
            -9999.0
        } else {
            (px % 7) as f64 * 0.5
        };
        f64_nd[px * 2 + 1] = (px % 9) as f64 * 0.25 + 1.0;
    }
    let f64_nd_blob = encode_4d(
        &f64_nd,
        2,
        8,
        8,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V6,
        &[true],
        &[-9999.0],
    )
    .unwrap();
    let mut f64_nd_out = vec![0.0f64; 64 * 2];
    let mut u_nd = [false];
    let mut v_nd = [0.0];
    decode_4d(
        &f64_nd_blob,
        2,
        8,
        8,
        1,
        0,
        None,
        &mut f64_nd_out,
        &mut u_nd,
        &mut v_nd,
    )
    .unwrap();
    assert!(u_nd[0]);
    assert_eq!(f64_nd_out[0], -9999.0);

    // Truncated raw interior block (8x8 unmasked) and partial raw block (2x2) on f64.
    for (nc, nr) in [(8usize, 8usize), (2, 2)] {
        let vals: Vec<f64> = (0..nc * nr)
            .map(|i| (i as f64) * 1.123_456_789 + 0.1)
            .collect();
        let mut raw_b = encode(&vals, 1, nc, nr, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
        raw_b.truncate(raw_b.len() - 4);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut raw_b).unwrap();
        assert!(decode(&raw_b, 1, nc, nr, 1, 0, None, &mut vec![0.0f64; nc * nr]).is_err());
    }

    // Crafted LERC2 v5 f64 n_depth=2 with depth-diff blocks (modes 2, 3, 0, 1).
    for diff_mode in [2u8, 3, 0, 1] {
        let mut blob = Vec::new();
        let hdr = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 2,
            n_cols: 2,
            n_depth: 2,
            num_valid_pixel: 4,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::Double,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: false,
            max_z_error: 0.01,
            z_min: 1.0,
            z_max: 5.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        hdr.write(&mut blob).unwrap();
        // per-depth min/max: d=0 (1..4), d=1 (2..5)
        for v in [1.0f64, 2.0, 4.0, 5.0] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        blob.push(0x00); // tile mode
        // d=0: const block 2.0
        blob.push(0x03);
        blob.extend_from_slice(&2.0f64.to_le_bytes());
        // d=1: depth_diff (bits5_2 = 1 -> byte = (1 << 2) | diff_mode)
        match diff_mode {
            2 => blob.push(0x04 | 2),
            3 => {
                blob.push(0x04 | 3);
                blob.extend_from_slice(&1.5f64.to_le_bytes());
            }
            0 => {
                blob.push(0x04);
                for v in [0.1f64, 0.2, 0.3, 0.4] {
                    blob.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                blob.push(0x04 | 1);
                blob.extend_from_slice(&0.5f64.to_le_bytes());
                bitstuff_encode(&[0, 1, 2, 3], BitStuffFlavor::V3Plus, &mut blob).unwrap();
            }
        }
        let _ = hdr;
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut blob).unwrap();
        let mut out = vec![0.0f64; 8];
        decode(&blob, 2, 2, 2, 1, 0, None, &mut out).unwrap();
    }

    // 2. f32 encode paths: Lerc1 multi-band error, n_masks=n_bands, all-invalid mask,
    //    4D noData choose_temp_no_data == None, encode_one_block max_q==0 base==0, raw fallback, span overflow, BitPlane delta constant.
    assert!(encode(&[1.0f32; 8], 1, 2, 2, 2, 0, None, 0.0, CodecVersion::Lerc1).is_err());
    let mb_f32 = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mb_f32_masks = vec![1u8, 0, 1, 1, 1, 1, 0, 1];
    let mb_f32_blob = encode(
        &mb_f32,
        1,
        2,
        2,
        2,
        2,
        Some(&mb_f32_masks),
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut mb_f32_dec = vec![0.0f32; 8];
    let mut mb_f32_m_out = vec![0u8; 8];
    decode(
        &mb_f32_blob,
        1,
        2,
        2,
        2,
        2,
        Some(&mut mb_f32_m_out),
        &mut mb_f32_dec,
    )
    .unwrap();
    assert_eq!(mb_f32_m_out, mb_f32_masks);

    let all_zero_mask = vec![0u8; 16];
    let z_blob = encode(
        &[3.0f32; 16],
        1,
        4,
        4,
        1,
        1,
        Some(&all_zero_mask),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut z_out = vec![9.0f32; 16];
    let mut z_m = vec![1u8; 16];
    decode(&z_blob, 1, 4, 4, 1, 1, Some(&mut z_m), &mut z_out).unwrap();
    assert_eq!(z_out, vec![0.0f32; 16]);

    // Huge f32 range (n_depth=2 mixed noData) -> choose_temp_no_data == None AND span overflow
    let huge_nd = [-f32::MAX, f32::MAX, -1.0e38, 1.0e38, 0.0, 1.0, 2.0, 3.0];
    let huge_nd_b = encode_4d(
        &huge_nd,
        2,
        2,
        2,
        1,
        0,
        None,
        1.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[-1.0e38],
    )
    .unwrap();
    let mut huge_out = [0.0f32; 8];
    let mut hu = [false];
    let mut hv = [0.0];
    decode_4d(
        &huge_nd_b,
        2,
        2,
        2,
        1,
        0,
        None,
        &mut huge_out,
        &mut hu,
        &mut hv,
    )
    .unwrap();

    // base == 0.0 and max_q == 0 on 4x4 block with max_z_error = 1.0
    let mut zero_q = vec![0.0f32; 16];
    zero_q[5] = 0.05;
    let zq_b = encode(&zero_q, 1, 4, 4, 1, 0, None, 1.0, CodecVersion::Lerc2V4).unwrap();
    let mut zq_dec = vec![1.0f32; 16];
    decode(&zq_b, 1, 4, 4, 1, 0, None, &mut zq_dec).unwrap();
    assert_eq!(zq_dec, vec![0.0f32; 16]);

    // 2x2 f32 bitstuff doesn't shrink -> raw fallback
    let small_raw = encode(
        &[1.0f32, 2.0, 3.0, 4.0],
        1,
        2,
        2,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    assert!(small_raw.len() > 20);

    // LERC1 encode_lerc1_z_tile: max_q == 0 (min=0 and min=5) and exact=false
    let _ = encode_lerc1(&zero_q, 4, 4, None, 1.0).unwrap();
    let mut five_q = vec![5.0f32; 16];
    five_q[3] = 5.05;
    let _ = encode_lerc1(&five_q, 4, 4, None, 1.0).unwrap();
    let l1_huge = encode_lerc1(&[-1.0e30f32, 1.0e30, 0.0, 1.0], 2, 2, None, 0.001).unwrap();
    assert_eq!(
        decode_lerc1(&l1_huge, DEFAULT_MAX_ALLOC_BYTES)
            .unwrap()
            .0
            .width,
        2
    );

    // BitPlane constant delta byte plane (flg == 1 constant plane) + invalid flg=2 corrupt check
    let ramp_bp: Vec<f32> = (0..64u32)
        .map(|i| f32::from_bits(0x3f80_0000 + i))
        .collect();
    let mut bp_blob = encode(&ramp_bp, 1, 8, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut bp_out = vec![0.0f32; 64];
    decode(&bp_blob, 1, 8, 8, 1, 0, None, &mut bp_out).unwrap();
    assert_eq!(bp_out, ramp_bp);
    let bp_hdr = Lerc2Header::parse(&bp_blob, true).unwrap();
    let mode_off = bp_hdr.mask_offset + bp_hdr.num_bytes_mask;
    if bp_blob.get(mode_off + 1) == Some(&0x03) {
        bp_blob[mode_off + 4] = 6; // invalid plane flag flg > 5 on plane 0
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bp_blob).unwrap();
        assert!(decode(&bp_blob, 1, 8, 8, 1, 0, None, &mut bp_out).is_err());
    }

    // Valid mbs=16 16x16 Lerc2V6 decode (hits heap scratch in decode_tiles_typed)
    let mut mbs16_ok = Vec::new();
    let h16 = Lerc2Header {
        version: CodecVersion::Lerc2V6,
        checksum: 0,
        n_rows: 16,
        n_cols: 16,
        n_depth: 1,
        num_valid_pixel: 256,
        micro_block_size: 16,
        blob_size: 0,
        data_type: DataType::Short,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: true,
        max_z_error: 0.5,
        z_min: -5.0,
        z_max: 5.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: 0,
        mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V6),
    };
    h16.write(&mut mbs16_ok).unwrap();
    mbs16_ok.extend_from_slice(&(-5i16).to_le_bytes());
    mbs16_ok.extend_from_slice(&5i16.to_le_bytes());
    mbs16_ok.push(0x00);
    mbs16_ok.push(0x02); // single 16x16 block all-zero
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut mbs16_ok).unwrap();
    let mut mbs16_dec = vec![9i16; 256];
    decode(&mbs16_ok, 1, 16, 16, 1, 0, None, &mut mbs16_dec).unwrap();
    assert_eq!(mbs16_dec, vec![0i16; 256]);

    // 3. compression.rs decompress_tiff_lerc_4d parameter errors
    let ref_b = encode(&[1u8; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut comp_b = compress_tiff_lerc_4d(
        &[1u8; 4],
        1,
        2,
        2,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V6,
            add_compression: AddCompression::None,
            compression_level: None,
            max_z_error: 0.0,
        },
        &[false],
        &[0.0],
    )
    .unwrap();
    let mut out_comp = vec![0u8; 4];
    let mut u_c = [false];
    let mut v_c = [0.0];
    assert!(
        decompress_tiff_lerc_4d(
            &comp_b,
            AddCompression::None,
            1,
            2,
            2,
            1,
            2,
            None,
            &mut out_comp,
            &mut u_c,
            &mut v_c
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_4d(
            &comp_b,
            AddCompression::None,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u8; 2],
            &mut u_c,
            &mut v_c
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_4d(
            &comp_b,
            AddCompression::None,
            1,
            2,
            2,
            1,
            1,
            Some(&mut [0u8; 2]),
            &mut out_comp,
            &mut u_c,
            &mut v_c,
        )
        .is_err()
    );
    let _ = (ref_b, &mut comp_b);

    // 4. header.rs get_data_ranges inverted per-depth range and parse_blob_info NaN zMin on 0-valid band
    let mut bad_range_b = encode(
        &[1u16, 5, 2, 6],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let rh = Lerc2Header::parse(&bad_range_b, true).unwrap();
    bad_range_b[rh.mask_offset..rh.mask_offset + 2].copy_from_slice(&10u16.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut bad_range_b).unwrap();
    assert!(get_data_ranges(&bad_range_b, 1, 1).is_err());

    let mut nan_v2 = encode(&[0u8; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V3).unwrap();
    // Corrupt num_valid_pixel to 0 and zMin/zMax to NaN in v3 header (zMin@46..54, zMax@54..62).
    nan_v2[22..26].copy_from_slice(&0i32.to_le_bytes());
    nan_v2[46..54].copy_from_slice(&f64::NAN.to_le_bytes());
    nan_v2[54..62].copy_from_slice(&f64::NAN.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V3, &mut nan_v2).unwrap();
    let nan_info = parse_blob_info(&nan_v2).unwrap();
    assert_eq!(nan_info.z_min, 0.0);
    assert_eq!(nan_info.z_max, 0.0);

    // 5. huffman.rs: len > 12 (Fibonacci weights -> len = 14) on both even & odd columns + truncated read_bit +
    //    masked mode 2 (u8 & i8) + mismatched mask length + constant stream.
    let fib_counts: [usize; 15] = [987, 610, 377, 233, 144, 89, 55, 34, 21, 13, 8, 5, 3, 2, 2];
    let fib_syms: [u8; 15] = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 3, 5, 9, 17, 33];
    let mut delta_seq = Vec::with_capacity(2583);
    for (idx, &cnt) in fib_counts.iter().enumerate() {
        for _ in 0..cnt {
            delta_seq.push(fib_syms[idx]);
        }
    }
    // Spread rare long-code symbols across odd & even columns in rows >= 1 of a 64x41 raster.
    let cols_h = 64usize;
    let rows_h = 41usize;
    let mut swap_pos = 128usize;
    for s_idx in 0..delta_seq.len() {
        if delta_seq[s_idx] == 17 || delta_seq[s_idx] == 33 {
            while delta_seq[swap_pos] == 17 || delta_seq[swap_pos] == 33 {
                swap_pos += 1;
            }
            delta_seq.swap(s_idx, swap_pos);
            swap_pos += 3;
        }
    }
    let mut h_img = vec![0u8; cols_h * rows_h];
    for r in 0..rows_h {
        let mut prev = 0u8;
        for c in 0..cols_h {
            let idx = r * cols_h + c;
            let d = if idx < delta_seq.len() {
                delta_seq[idx]
            } else {
                0
            };
            prev = if c == 0 {
                let above = if r == 0 { 0 } else { h_img[(r - 1) * cols_h] };
                above.wrapping_add(d)
            } else {
                prev.wrapping_add(d)
            };
            h_img[idx] = prev;
        }
    }
    let h_long_blob = encode(
        &h_img,
        1,
        cols_h,
        rows_h,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut h_long_dec = vec![0u8; h_img.len()];
    decode(&h_long_blob, 1, cols_h, rows_h, 1, 0, None, &mut h_long_dec).unwrap();
    assert_eq!(h_long_dec, h_img);

    // Truncated len>12 bitstream hitting read_bit Truncated error
    let mut h_long_trunc = h_long_blob[..h_long_blob.len() - 6].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut h_long_trunc).unwrap();
    assert!(
        decode(
            &h_long_trunc,
            1,
            cols_h,
            rows_h,
            1,
            0,
            None,
            &mut vec![0u8; h_img.len()]
        )
        .is_err()
    );

    // Masked mode == 2 (i8 & u8, n_depth=2) + try_encode constant + mask len mismatch
    let osc_u8: Vec<u8> = (0..32 * 32 * 2)
        .map(|i| if (i / 2 + i % 2) & 1 == 0 { 0 } else { 255 })
        .collect();
    let osc_m: Vec<u8> = (0..32 * 32).map(|i| u8::from(i % 5 != 0)).collect();
    let osc_enc = try_encode_huffman_u8(
        &osc_u8,
        32,
        32,
        2,
        Some(&osc_m),
        CodecVersion::Lerc2V6,
        usize::MAX,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(osc_enc.0, 2);
    let (osc_vals, _) = decode_huffman_u8(
        &osc_enc.1,
        osc_enc.0,
        32,
        32,
        2,
        Some(&osc_m),
        BitStuffFlavor::V3Plus,
        false,
    )
    .unwrap();
    assert!(!osc_vals.is_empty());
    assert!(
        decode_huffman_u8(
            &osc_enc.1,
            osc_enc.0,
            32,
            32,
            2,
            Some(&[1u8; 3]),
            BitStuffFlavor::V3Plus,
            false,
        )
        .is_err()
    );
    assert!(
        try_encode_huffman_u8(&[0u8; 64], 8, 8, 1, None, CodecVersion::Lerc2V6, 2, false)
            .unwrap()
            .is_none()
    );
    assert!(
        try_encode_huffman_u8(
            &[0u8; 64],
            8,
            8,
            1,
            Some(&[0u8; 64]),
            CodecVersion::Lerc2V6,
            usize::MAX,
            false
        )
        .unwrap()
        .is_none()
    );
    let osc_i8: Vec<i8> = osc_u8.iter().map(|&u| u as i8).collect();
    let osc_i8_blob = encode(
        &osc_i8,
        2,
        32,
        32,
        1,
        1,
        Some(&osc_m),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut osc_i8_out = vec![0i8; osc_i8.len()];
    let mut osc_m_out = vec![0u8; 32 * 32];
    decode(
        &osc_i8_blob,
        2,
        32,
        32,
        1,
        1,
        Some(&mut osc_m_out),
        &mut osc_i8_out,
    )
    .unwrap();
    for (px, &mv) in osc_m.iter().enumerate() {
        if mv != 0 {
            assert_eq!(osc_i8_out[px * 2], osc_i8[px * 2]);
            assert_eq!(osc_i8_out[px * 2 + 1], osc_i8[px * 2 + 1]);
        }
    }
}

#[test]
fn r1_deep_coverage_push_part2() {
    use lerc_rs::bitstuffer::rle_compress_mask;

    // 1. decode_single_band_typed<f32>: unmasked & masked constant, n_depth=2 per-depth constant, masked raw & truncated raw
    let f32_const_b = encode(
        &[4.25f32; 16],
        1,
        4,
        4,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut f32_out = vec![0.0f32; 16];
    decode(&f32_const_b, 1, 4, 4, 1, 0, None, &mut f32_out).unwrap();
    assert_eq!(f32_out, vec![4.25f32; 16]);

    let m4x4 = [1u8, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0];
    let f32_mconst_b = encode(
        &[4.25f32; 16],
        1,
        4,
        4,
        1,
        1,
        Some(&m4x4),
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut m4x4_out = vec![0u8; 16];
    decode(
        &f32_mconst_b,
        1,
        4,
        4,
        1,
        1,
        Some(&mut m4x4_out),
        &mut f32_out,
    )
    .unwrap();
    assert_eq!(f32_out[1], 0.0);
    assert_eq!(f32_out[0], 4.25);

    let f32_dconst: Vec<f32> = (0..16).flat_map(|_| [2.0f32, 7.0f32]).collect();
    let f32_dc_u = encode(
        &f32_dconst,
        2,
        4,
        4,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let f32_dc_m = encode(
        &f32_dconst,
        2,
        4,
        4,
        1,
        1,
        Some(&m4x4),
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut f32_d_out = vec![0.0f32; 32];
    decode(&f32_dc_u, 2, 4, 4, 1, 0, None, &mut f32_d_out).unwrap();
    decode(
        &f32_dc_m,
        2,
        4,
        4,
        1,
        1,
        Some(&mut m4x4_out),
        &mut f32_d_out,
    )
    .unwrap();

    let mut f32_mraw: Vec<f32> = (0..16).map(|i| (i as f32) * 1.123_456 + 0.3).collect();
    f32_mraw[1] = 0.0;
    let f32_mraw_b = encode(
        &f32_mraw,
        1,
        4,
        4,
        1,
        1,
        Some(&m4x4),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    decode(
        &f32_mraw_b,
        1,
        4,
        4,
        1,
        1,
        Some(&mut m4x4_out),
        &mut f32_out,
    )
    .unwrap();
    let mut f32_mraw_trunc = f32_mraw_b[..f32_mraw_b.len() - 4].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut f32_mraw_trunc).unwrap();
    assert!(
        decode(
            &f32_mraw_trunc,
            1,
            4,
            4,
            1,
            1,
            Some(&mut m4x4_out),
            &mut f32_out
        )
        .is_err()
    );

    // 2. decode_tiles_typed<f64>: mbs=16 (n_depth=1 & 2), empty masked blocks + corrupt checks,
    //    non-empty col_tag / bits5_2 errors, 24x24 mode 0 interior raw, 16x16 masked mode 2/3/0/trunc
    for nd in [1usize, 2usize] {
        let mut mbs16_f64 = Vec::new();
        let h16 = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 16,
            n_cols: 16,
            n_depth: nd,
            num_valid_pixel: 256,
            micro_block_size: 16,
            blob_size: 0,
            data_type: DataType::Double,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: false,
            max_z_error: 0.01,
            z_min: 0.0,
            z_max: 5.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        h16.write(&mut mbs16_f64).unwrap();
        for _ in 0..nd {
            mbs16_f64.extend_from_slice(&0.0f64.to_le_bytes());
        }
        for _ in 0..nd {
            mbs16_f64.extend_from_slice(&5.0f64.to_le_bytes());
        }
        mbs16_f64.push(0x00);
        mbs16_f64.extend(std::iter::repeat_n(0x02u8, nd));
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut mbs16_f64).unwrap();
        let mut out16 = vec![9.0f64; 256 * nd];
        decode(&mbs16_f64, nd, 16, 16, 1, 0, None, &mut out16).unwrap();
    }

    let mut empty_m = vec![1u8; 256];
    for r in 0..8 {
        for c in 0..8 {
            empty_m[r * 16 + c] = 0;
        }
    }
    let f64_emp_vals: Vec<f64> = (0..256).map(|i| (i as f64) * 0.1 + 1.0).collect();
    for ver in [CodecVersion::Lerc2V4, CodecVersion::Lerc2V6] {
        let mut eb = encode(&f64_emp_vals, 1, 16, 16, 1, 1, Some(&empty_m), 0.01, ver).unwrap();
        let mut eo = vec![0.0f64; 256];
        let mut em = vec![0u8; 256];
        decode(&eb, 1, 16, 16, 1, 1, Some(&mut em), &mut eo).unwrap();
        let eh = Lerc2Header::parse(&eb, true).unwrap();
        let blk0_off = eh.mask_offset + eh.num_bytes_mask + 16 + 1;
        let mut b_col = eb.clone();
        b_col[blk0_off] ^= 0x08;
        Lerc2Header::patch_size_and_checksum(ver, &mut b_col).unwrap();
        assert!(decode(&b_col, 1, 16, 16, 1, 1, Some(&mut em), &mut eo).is_err());
        eb[blk0_off] = (eb[blk0_off] & !0x03) | 0x03;
        Lerc2Header::patch_size_and_checksum(ver, &mut eb).unwrap();
        assert!(decode(&eb, 1, 16, 16, 1, 1, Some(&mut em), &mut eo).is_err());
    }

    // Non-empty block col_tag (v4) / bits5_2 (v6) mismatch on f64
    for ver in [CodecVersion::Lerc2V4, CodecVersion::Lerc2V6] {
        let mut fb = encode(&f64_emp_vals, 1, 16, 16, 1, 0, None, 0.01, ver).unwrap();
        let fh = Lerc2Header::parse(&fb, true).unwrap();
        let blk0_off = fh.mask_offset + fh.num_bytes_mask + 16 + 1;
        fb[blk0_off] ^= 0x08;
        Lerc2Header::patch_size_and_checksum(ver, &mut fb).unwrap();
        assert!(decode(&fb, 1, 16, 16, 1, 0, None, &mut vec![0.0f64; 256]).is_err());
    }

    // 24x24 f64 v4 maxZ=0.0 -> interior 8x8 block (1,1) is mode 0 raw!
    let mut f64_24_raw = vec![0.0f64; 24 * 24];
    for r in 8..16 {
        for c in 8..16 {
            f64_24_raw[r * 24 + c] = (r * 24 + c) as f64 * 1.123_456_789_012 + 0.7;
        }
    }
    let f64_24_b = encode(
        &f64_24_raw,
        1,
        24,
        24,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut f64_24_out = vec![0.0f64; 24 * 24];
    decode(&f64_24_b, 1, 24, 24, 1, 0, None, &mut f64_24_out).unwrap();
    assert_eq!(f64_24_out[8 * 24 + 8], f64_24_raw[8 * 24 + 8]);

    // 16x16 masked f64 v4 maxZ=0.0: block (0,0) zero mode 2, (0,1) const 5.5 mode 3, (1,0) raw mode 0 + truncated
    let mut m16 = vec![1u8; 256];
    m16[0] = 0;
    m16[8] = 0;
    m16[8 * 16] = 0;
    m16[8 * 16 + 8] = 0;
    let mut d16 = vec![0.0f64; 256];
    for r in 0..8 {
        for c in 8..16 {
            d16[r * 16 + c] = 5.5;
        }
    }
    for r in 8..16 {
        for c in 0..16 {
            d16[r * 16 + c] = (r * 16 + c) as f64 * 1.333_333_333 + 0.25;
        }
    }
    let d16_b = encode(
        &d16,
        1,
        16,
        16,
        1,
        1,
        Some(&m16),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut d16_out = vec![0.0f64; 256];
    let mut m16_out = vec![0u8; 256];
    decode(&d16_b, 1, 16, 16, 1, 1, Some(&mut m16_out), &mut d16_out).unwrap();
    let mut d16_trunc = d16_b[..d16_b.len() - 4].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut d16_trunc).unwrap();
    assert!(
        decode(
            &d16_trunc,
            1,
            16,
            16,
            1,
            1,
            Some(&mut m16_out),
            &mut d16_out
        )
        .is_err()
    );

    // 16x16 n_depth=2 masked f64 v5 (non-diff d=1 -> prev_buf copy + mode 2/1 masked)
    let mut d16_2d = vec![0.0f64; 256 * 2];
    for px in 16..256 {
        d16_2d[px * 2] = (px % 13) as f64 * 0.5 + 1.0;
        d16_2d[px * 2 + 1] = (px % 7) as f64 * 0.25 + 2.0;
    }
    let d16_2d_b = encode(
        &d16_2d,
        2,
        16,
        16,
        1,
        1,
        Some(&m16),
        0.01,
        CodecVersion::Lerc2V5,
    )
    .unwrap();
    let mut d16_2d_out = vec![0.0f64; 512];
    decode(
        &d16_2d_b,
        2,
        16,
        16,
        1,
        1,
        Some(&mut m16_out),
        &mut d16_2d_out,
    )
    .unwrap();

    // 3. encode_single_band_typed<f32> & encode_one_block_typed<f32>
    let legacy_mixed = [f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let lm_b = encode(
        &legacy_mixed,
        2,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut lm_out = [0.0f32; 8];
    decode(&lm_b, 2, 2, 2, 1, 0, None, &mut lm_out).unwrap();

    let mb_f32_shared = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let m2x2 = [1u8, 0, 1, 1];
    let sh_b = encode(
        &mb_f32_shared,
        1,
        2,
        2,
        2,
        1,
        Some(&m2x2),
        0.01,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut sh_out = [0.0f32; 8];
    let mut sh_m = [0u8; 4];
    decode(&sh_b, 1, 2, 2, 2, 1, Some(&mut sh_m), &mut sh_out).unwrap();

    // 16x16 f32 with (0,0) all 0.0, (0,1) all 5.5, (1,0) ramp -> hits L1907..1915 on f32
    let mut f32_16 = vec![0.0f32; 256];
    for r in 0..8 {
        for c in 8..16 {
            f32_16[r * 16 + c] = 5.5;
        }
    }
    for r in 8..16 {
        for c in 0..16 {
            f32_16[r * 16 + c] = (r * 16 + c) as f32 * 0.25;
        }
    }
    let f32_16_b = encode(&f32_16, 1, 16, 16, 1, 0, None, 0.01, CodecVersion::Lerc2V4).unwrap();
    let mut f32_16_out = vec![0.0f32; 256];
    decode(&f32_16_b, 1, 16, 16, 1, 0, None, &mut f32_16_out).unwrap();

    // 4. decode_lerc1_to_slice & decode_cross_type_lerc2 error paths
    let l1_masked_b =
        encode_lerc1(&[1.0f32, 2.0, 3.0, 4.0], 2, 2, Some(&[1u8, 0, 1, 1]), 0.0).unwrap();
    assert!(
        decode(
            &l1_masked_b,
            2,
            2,
            1,
            1,
            1,
            Some(&mut [0u8; 2]),
            &mut [0.0f32; 4]
        )
        .is_err()
    );
    assert!(decode(&l1_masked_b, 1, 2, 2, 1, 0, None, &mut [0.0f32; 4]).is_err());
    let l1_2b_mask = vec![0u8; 8];
    let mut l1_2b_m = l1_2b_mask;
    assert!(
        decode(
            &l1_masked_b,
            1,
            2,
            2,
            1,
            2,
            Some(&mut l1_2b_m),
            &mut [0.0f32; 4]
        )
        .is_err()
    );

    // Cross-type decode error checks on truncated/short headers (covers lines 2903..3003)
    let trunc_i8 = encode(&[1i8; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let trunc_u8 = encode(&[1u8; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let trunc_i16 = encode(&[1i16; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let trunc_u16 = encode(&[1u16; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let trunc_i32 = encode(&[1i32; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let trunc_u32 = encode(&[1u32; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    assert!(
        decode(
            &trunc_i8[..trunc_i8.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u8; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &trunc_u8[..trunc_u8.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i8; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &trunc_i16[..trunc_i16.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u16; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &trunc_u16[..trunc_u16.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i16; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &trunc_i32[..trunc_i32.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0u32; 4]
        )
        .is_err()
    );
    assert!(
        decode(
            &trunc_u32[..trunc_u32.len() - 1],
            1,
            2,
            2,
            1,
            0,
            None,
            &mut [0i32; 4]
        )
        .is_err()
    );

    // 5. prepare_lerc2_band: wrong dt on band 1, wrong mask count (n_masks=1 and 2), partial valid num_bytes_mask=0, all-0 n_masks=2
    let mut b0_u8 = encode(&[1u8; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let b1_u16 = encode(&[1u16; 4], 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    b0_u8.extend_from_slice(&b1_u16);
    assert!(decode(&b0_u8, 1, 2, 2, 2, 0, None, &mut [0u8; 8]).is_err());

    let bad_mask_rle = rle_compress_mask(&[1u8, 0, 1, 1]); // 3 valid, but claim 2 valid in header!
    let mut bad_m_hdr = Lerc2Header {
        version: CodecVersion::Lerc2V6,
        checksum: 0,
        n_rows: 2,
        n_cols: 2,
        n_depth: 1,
        num_valid_pixel: 2,
        micro_block_size: 8,
        blob_size: 0,
        data_type: DataType::Byte,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: false,
        max_z_error: 0.5,
        z_min: 1.0,
        z_max: 1.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: bad_mask_rle.len(),
        mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V6),
    };
    let mut bad_m_blob = Vec::new();
    bad_m_hdr.write(&mut bad_m_blob).unwrap();
    bad_m_blob.extend_from_slice(&bad_mask_rle);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_m_blob).unwrap();
    assert!(
        decode(
            &bad_m_blob,
            1,
            2,
            2,
            1,
            1,
            Some(&mut [0u8; 4]),
            &mut [0u8; 4]
        )
        .is_err()
    );
    bad_m_hdr.n_remaining_bands = 1;
    let mut bad_m2 = Vec::new();
    bad_m_hdr.write(&mut bad_m2).unwrap();
    bad_m2.extend_from_slice(&bad_mask_rle);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_m2).unwrap();
    let mut bad_m2_full = bad_m2.clone();
    bad_m2_full.extend_from_slice(&bad_m2);
    assert!(
        decode(
            &bad_m2_full,
            1,
            2,
            2,
            2,
            2,
            Some(&mut [0u8; 8]),
            &mut [0u8; 8]
        )
        .is_err()
    );

    // Partial valid with num_bytes_mask == 0 on n_masks = 1 and n_masks = 2
    bad_m_hdr.num_bytes_mask = 0;
    bad_m_hdr.n_remaining_bands = 0;
    let mut pm0_blob = Vec::new();
    bad_m_hdr.write(&mut pm0_blob).unwrap();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut pm0_blob).unwrap();
    assert!(decode(&pm0_blob, 1, 2, 2, 1, 1, Some(&mut [0u8; 4]), &mut [0u8; 4]).is_err());
    bad_m_hdr.n_remaining_bands = 1;
    let mut pm0_2 = Vec::new();
    bad_m_hdr.write(&mut pm0_2).unwrap();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut pm0_2).unwrap();
    let mut pm0_2f = pm0_2.clone();
    pm0_2f.extend_from_slice(&pm0_2);
    assert!(decode(&pm0_2f, 1, 2, 2, 2, 2, Some(&mut [0u8; 8]), &mut [0u8; 8]).is_err());

    // n_masks = 2 all-invalid bands (hits dst_m.fill(0) in n_masks == n_bands)
    let zero_2b = encode(
        &[1u8; 8],
        1,
        2,
        2,
        2,
        2,
        Some(&[0u8; 8]),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut z2_m = [1u8; 8];
    let mut z2_o = [9u8; 8];
    decode(&zero_2b, 1, 2, 2, 2, 2, Some(&mut z2_m), &mut z2_o).unwrap();
    assert_eq!(z2_m, [0u8; 8]);

    // 6. encode_bitplane_planes flg=1 constant delta plane: byte 0 = 1..=8 while pred=0 wins
    let bp_delta_const: Vec<f32> = (0..8u32)
        .map(|i| {
            let hi = if i & 1 == 0 { 0x0040_0000u32 } else { 0u32 };
            let enc_u = (i + 1) | (hi << 9);
            f32::from_bits(enc_u.rotate_right(9))
        })
        .collect();
    let bp_dc_blob = encode(
        &bp_delta_const,
        1,
        8,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut bp_dc_out = [0.0f32; 8];
    decode(&bp_dc_blob, 1, 8, 1, 1, 0, None, &mut bp_dc_out).unwrap();
    assert_eq!(bp_dc_out.as_slice(), bp_delta_const.as_slice());

    // 7. huffman.rs odd-column e1==0 in len>12 + truncated n_depth=3 and n_depth=4
    let fib_counts: [usize; 15] = [987, 610, 377, 233, 144, 89, 55, 34, 21, 13, 8, 5, 3, 2, 2];
    let fib_syms: [u8; 15] = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 3, 5, 9, 17, 33];
    let mut dseq = Vec::new();
    for (idx, &cnt) in fib_counts.iter().enumerate() {
        dseq.extend(std::iter::repeat_n(fib_syms[idx], cnt));
    }
    // Place long symbol 33 at row=3, col=5 (odd) and col=4 (even) by swapping from tail
    let pos_odd = 3 * 64 + 5;
    let pos_even = 3 * 64 + 4;
    let last33 = dseq.iter().rposition(|&x| x == 33).unwrap();
    dseq.swap(pos_odd, last33);
    let last17 = dseq.iter().rposition(|&x| x == 17).unwrap();
    dseq.swap(pos_even, last17);
    let mut h_odd = vec![0u8; 64 * 41];
    for r in 0..41 {
        let mut prev = 0u8;
        for c in 0..64 {
            let idx = r * 64 + c;
            let d = if idx < dseq.len() { dseq[idx] } else { 0 };
            prev = if c == 0 {
                (if r == 0 { 0 } else { h_odd[(r - 1) * 64] }).wrapping_add(d)
            } else {
                prev.wrapping_add(d)
            };
            h_odd[idx] = prev;
        }
    }
    let h_odd_b = encode(&h_odd, 1, 64, 41, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut h_odd_out = vec![0u8; h_odd.len()];
    decode(&h_odd_b, 1, 64, 41, 1, 0, None, &mut h_odd_out).unwrap();
    assert_eq!(h_odd_out, h_odd);

    // n_depth = 3 and 4 truncated mode 1 Huffman -> hits ? at 1317, 1331
    for nd in [3usize, 4usize] {
        let mut hd = vec![0u8; 16 * 16 * nd];
        for (i, slot) in hd.iter_mut().enumerate() {
            *slot = ((i * 11) % 32) as u8;
        }
        let mut hb = encode(&hd, nd, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
        hb.truncate(hb.len() - 5);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut hb).unwrap();
        assert!(decode(&hb, nd, 16, 16, 1, 0, None, &mut vec![0u8; hd.len()]).is_err());
    }

    // 8. compression.rs to_f64 / to_f64_4d param errors + header.rs patch_size_and_checksum Lerc2 magic w/ Lerc1 ver
    assert!(
        decompress_tiff_lerc_to_f64(
            &trunc_u8,
            AddCompression::None,
            1,
            2,
            2,
            1,
            2,
            None,
            &mut [0.0f64; 4],
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_to_f64_4d(
            &trunc_u8,
            AddCompression::None,
            1,
            2,
            2,
            1,
            2,
            None,
            &mut [0.0f64; 4],
            &mut [false],
            &mut [0.0],
        )
        .is_err()
    );
    let mut l2_with_l1_ver = trunc_u8.clone();
    assert!(
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc1, &mut l2_with_l1_ver).is_err()
    );

    // Valid cross-type integer bit-cast round-trips for all 6 pairs (covers lines 2901..3001)
    let mut c_u8 = [0u8; 4];
    let mut c_i8 = [0i8; 4];
    let mut c_u16 = [0u16; 4];
    let mut c_i16 = [0i16; 4];
    let mut c_u32 = [0u32; 4];
    let mut c_i32 = [0i32; 4];
    decode(&trunc_i8, 1, 2, 2, 1, 0, None, &mut c_u8).unwrap();
    decode(&trunc_u8, 1, 2, 2, 1, 0, None, &mut c_i8).unwrap();
    decode(&trunc_i16, 1, 2, 2, 1, 0, None, &mut c_u16).unwrap();
    decode(&trunc_u16, 1, 2, 2, 1, 0, None, &mut c_i16).unwrap();
    decode(&trunc_i32, 1, 2, 2, 1, 0, None, &mut c_u32).unwrap();
    decode(&trunc_u32, 1, 2, 2, 1, 0, None, &mut c_i32).unwrap();

    // 16x16 f64 v4 maxZ=0 where (0,0) is all-0 const (so tile mode 0 wins) and (1,1) is raw mode 0 truncated -> L4016
    let mut f64_mix_raw = vec![0.0f64; 256];
    for r in 8..16 {
        for c in 8..16 {
            f64_mix_raw[r * 16 + c] = (r * 16 + c) as f64 * 1.123_456_789 + 0.5;
        }
    }
    let mut f64_mr_b = encode(
        &f64_mix_raw,
        1,
        16,
        16,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    f64_mr_b.truncate(f64_mr_b.len() - 8);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut f64_mr_b).unwrap();
    assert!(decode(&f64_mr_b, 1, 16, 16, 1, 0, None, &mut vec![0.0f64; 256]).is_err());

    // prepare_lerc2_band corrupt RLE bytes on n_masks = 1 and n_masks = 2 + f32 inverted per-depth zMin/zMax
    let trunc_rle = vec![0xFFu8, 0xFF];
    let mut bad_rle_hdr = bad_m_hdr;
    bad_rle_hdr.num_bytes_mask = trunc_rle.len();
    bad_rle_hdr.n_remaining_bands = 0;
    let mut rle1_b = Vec::new();
    bad_rle_hdr.write(&mut rle1_b).unwrap();
    rle1_b.extend_from_slice(&trunc_rle);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut rle1_b).unwrap();
    assert!(decode(&rle1_b, 1, 2, 2, 1, 1, Some(&mut [0u8; 4]), &mut [0u8; 4]).is_err());
    bad_rle_hdr.n_remaining_bands = 1;
    let mut rle2_b = Vec::new();
    bad_rle_hdr.write(&mut rle2_b).unwrap();
    rle2_b.extend_from_slice(&trunc_rle);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut rle2_b).unwrap();
    let mut rle2_f = rle2_b.clone();
    rle2_f.extend_from_slice(&rle2_b);
    assert!(decode(&rle2_f, 1, 2, 2, 2, 2, Some(&mut [0u8; 8]), &mut [0u8; 8]).is_err());

    let mut inv_f32_2d = encode(
        &[1.0f32, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        2,
        2,
        2,
        1,
        0,
        None,
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let ih = Lerc2Header::parse(&inv_f32_2d, true).unwrap();
    let off_d = ih.mask_offset + ih.num_bytes_mask;
    inv_f32_2d[off_d..off_d + 4].copy_from_slice(&99.0f32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut inv_f32_2d).unwrap();
    assert!(decode(&inv_f32_2d, 2, 2, 2, 1, 0, None, &mut [0.0f32; 8]).is_err());

    // Triangular enc_u = [1, 3, 6, 10, 15, 21, 28, 36] with pred=1 -> plane 0 = 1..=8 (flg=1 constant delta!)
    let tri_bp: Vec<f32> = (0..8u32)
        .map(|i| {
            let tri = (i + 1) * (i + 2) / 2;
            f32::from_bits(tri.rotate_right(9))
        })
        .collect();
    let tri_b = encode(&tri_bp, 1, 8, 1, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut tri_o = [0.0f32; 8];
    decode(&tri_b, 1, 8, 1, 1, 0, None, &mut tri_o).unwrap();
    assert_eq!(tri_o.as_slice(), tri_bp.as_slice());
}

fn check_depth_diff_raw<T: LercSample + PartialEq + std::fmt::Debug>(
    init: [T; 4],
    expect: [T; 4],
    d0: i32,
    d1: i32,
) {
    let base_b = encode(&init, 2, 2, 1, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
    let h = Lerc2Header::parse(&base_b, true).unwrap();
    let payload_start = h.mask_offset + h.num_bytes_mask + 2 * 2 * h.data_type.byte_size();
    let mut crafted = base_b[..payload_start].to_vec();
    crafted.push(0x00); // tiles payload mode
    if matches!(h.data_type, DataType::Char | DataType::Byte) {
        crafted.push(0x00); // 8-bit sub-mode 0 = tiles
    }
    crafted.push(0x02); // d=0 const 0 (bits5_2=0, mode=2)
    crafted.push(0x04); // d=1 raw depth-diff (bits5_2=1, mode=0)
    crafted.extend_from_slice(&d0.to_le_bytes());
    crafted.extend_from_slice(&d1.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut crafted).unwrap();
    let mut out = [init[0]; 4];
    decode(&crafted, 2, 2, 1, 1, 0, None, &mut out).unwrap();
    assert_eq!(out, expect);
}

#[test]
fn r1_deep_coverage_push_part3() {
    // 1. compression.rs:243 (n_masks = 1 with wrong valid_bytes_out slice length).
    let comp_b = compress_tiff_lerc(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        1,
        Some(&[1u8, 0, 1, 1]),
        LercParameters::default(),
    )
    .unwrap();
    let mut bad_m = [0u8; 3];
    let mut out4 = [0u8; 4];
    assert!(
        decompress_tiff_lerc(
            &comp_b,
            AddCompression::None,
            1,
            2,
            2,
            1,
            1,
            Some(&mut bad_m),
            &mut out4,
        )
        .is_err()
    );

    // 3. decode_to_f64 on DataType::Double (lerc2.rs:3582) + cross-type decode error.
    let f64_v = [1.5f64, 2.5, 3.5, 4.5];
    let f64_b = encode(&f64_v, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let mut f64_out = [0.0f64; 4];
    decode_to_f64(&f64_b, 1, 2, 2, 1, 0, None, &mut f64_out).unwrap();
    assert_eq!(f64_out, f64_v);

    let mut i8_b = encode(
        &[-5i8, 10, 20, -30],
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    i8_b.pop();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut i8_b).unwrap();
    assert!(decode(&i8_b, 1, 2, 2, 1, 0, None, &mut [0u8; 4]).is_err());

    // header.rs:756 & 928 (patch_size_and_checksum Lerc1 + get_data_ranges truncated RLE mask)
    assert!(Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc1, &mut [0u8; 64]).is_err());
    let mut bad_mask_rle = encode(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        1,
        Some(&[1u8, 0, 1, 1]),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let bmh = Lerc2Header::parse(&bad_mask_rle, true).unwrap();
    bad_mask_rle[bmh.mask_offset] = 0x80; // -128 EOF sentinel -> truncated mask in get_data_ranges
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut bad_mask_rle).unwrap();
    assert!(get_data_ranges(&bad_mask_rle, 1, 1).is_err());

    // lerc1.rs:494-497 exact=false fallback when f32 rounding exceeds max_z_error
    let l1_ulp = [16_777_216.0f32, 16_777_226.0, 16_777_216.0, 16_777_226.0];
    let l1_ulp_b = encode(&l1_ulp, 1, 2, 2, 1, 0, None, 1.1, CodecVersion::Lerc1).unwrap();
    let mut l1_ulp_o = [0.0f32; 4];
    decode(&l1_ulp_b, 1, 2, 2, 1, 0, None, &mut l1_ulp_o).unwrap();
    assert_eq!(l1_ulp_o, l1_ulp);

    // lerc2 decode_8bit_band: i8 Huffman decode ok + truncated error propagation
    let i8_h_mix: Vec<i8> = (0..64 * 64).map(|k| ((k % 64) % 3) as i8).collect();
    let i8_h_b = encode(&i8_h_mix, 1, 64, 64, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let ih_hdr = Lerc2Header::parse(&i8_h_b, true).unwrap();
    let p_start = ih_hdr.mask_offset + ih_hdr.num_bytes_mask + 2;
    assert_eq!(i8_h_b[p_start], 0);
    assert!(matches!(i8_h_b[p_start + 1], 1 | 2));
    let mut i8_h_out = vec![0i8; 64 * 64];
    decode(&i8_h_b, 1, 64, 64, 1, 0, None, &mut i8_h_out).unwrap();
    assert_eq!(i8_h_out, i8_h_mix);
    let mut i8_h_trunc = i8_h_b[..p_start + 6].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut i8_h_trunc).unwrap();
    assert!(decode(&i8_h_trunc, 1, 64, 64, 1, 0, None, &mut vec![0i8; 64 * 64]).is_err());

    // 4. encode_one_block_typed ok = false span boundary (f64 [0.0, 4294967294.6], maxZ=0.5).
    let span_vals = [0.0f64, 4_294_967_294.6, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let span_b = encode(&span_vals, 1, 8, 1, 1, 0, None, 0.5, CodecVersion::Lerc2V4).unwrap();
    let mut span_out = [0.0f64; 8];
    decode(&span_b, 1, 8, 1, 1, 0, None, &mut span_out).unwrap();
    assert_eq!(span_out, span_vals);

    // 5. BitPlane flg=1 constant delta on 1x16 f32 (pred=0) + unsupported plane flag error.
    let bp_const_delta: Vec<f32> = (0..16u32)
        .map(|i| f32::from_bits(0x3f80_0001 + i))
        .collect();
    let bp_cd_b = encode(
        &bp_const_delta,
        1,
        16,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut bp_cd_o = vec![0.0f32; 16];
    decode(&bp_cd_b, 1, 16, 1, 1, 0, None, &mut bp_cd_o).unwrap();
    assert_eq!(bp_cd_o, bp_const_delta);

    let mut bad_bp_flg = bp_cd_b.clone();
    let bh = Lerc2Header::parse(&bad_bp_flg, true).unwrap();
    let p_off = bh.mask_offset + bh.num_bytes_mask + 8;
    assert_eq!(&bad_bp_flg[p_off..p_off + 2], &[0x00, 0x03]);
    bad_bp_flg[p_off + 4] = 6; // unsupported plane flag > 5
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut bad_bp_flg).unwrap();
    assert!(decode(&bad_bp_flg, 1, 16, 1, 1, 0, None, &mut bp_cd_o).is_err());

    // 6. 16x16 i8 non-masked bitstuffed tile decode -> decode_interior_int_block::<i8>.
    // Values in 0..=63 with high entropy ensure tiles beat Huffman and scale == 1.0 sets int_fast!
    let i8_16: Vec<i8> = (0..256)
        .map(|k| (((k * 73) ^ (k >> 3)) & 63) as i8)
        .collect();
    let i8_16_b = encode(&i8_16, 1, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let mut i8_16_o = vec![0i8; 256];
    decode(&i8_16_b, 1, 16, 16, 1, 0, None, &mut i8_16_o).unwrap();
    assert_eq!(i8_16_o, i8_16);

    // 7. Crafted 2x1 n_depth=2 v5 depth-diff raw (mode=0, is_depth_diff=1) for i8/u8/i16/u16/u32.
    check_depth_diff_raw([0i8, 0, 10, 20], [0, 7, 0, 9], 7, 9);
    check_depth_diff_raw([0u8, 0, 10, 20], [0, 7, 0, 9], 7, 9);
    check_depth_diff_raw([0i16, 0, 10, 20], [0, 7, 0, 9], 7, 9);
    check_depth_diff_raw([0u16, 0, 10, 20], [0, 7, 0, 9], 7, 9);
    check_depth_diff_raw([0u32, 0, 10, 20], [0, 7, 0, 9], 7, 9);

    // 8. Truncated empty-block header & truncated masked partial f32 bitstuff.
    let mut m16 = vec![0u8; 256];
    for r in 0..8 {
        for c in 0..8 {
            m16[r * 16 + c] = 1;
        }
    }
    let f_empty_src: Vec<f32> = (0..256).map(|k| k as f32 * 0.37).collect();
    let f_empty_b = encode(
        &f_empty_src,
        1,
        16,
        16,
        1,
        1,
        Some(&m16),
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut f_empty_trunc = f_empty_b[..f_empty_b.len() - 1].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut f_empty_trunc).unwrap();
    assert!(
        decode(
            &f_empty_trunc,
            1,
            16,
            16,
            1,
            1,
            Some(&mut [0u8; 256]),
            &mut [0.0f32; 256],
        )
        .is_err()
    );

    let mut m_sparse = vec![1u8; 64];
    m_sparse[0] = 0;
    let f8: Vec<f32> = (0..64).map(|k| k as f32 * 1.13).collect();
    let f8_b = encode(
        &f8,
        1,
        8,
        8,
        1,
        1,
        Some(&m_sparse),
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut f8_trunc = f8_b[..f8_b.len() - 2].to_vec();
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut f8_trunc).unwrap();
    assert!(
        decode(
            &f8_trunc,
            1,
            8,
            8,
            1,
            1,
            Some(&mut [0u8; 64]),
            &mut [0.0f32; 64],
        )
        .is_err()
    );

    // mbs=16 on f32 (exercises !use_stack heap buffers in decode_tiles_typed::<f32>).
    let f16: Vec<f32> = (0..256).map(|k| k as f32 * 0.25).collect();
    let f16_b = encode(&f16, 1, 16, 16, 1, 0, None, 0.01, CodecVersion::Lerc2V4).unwrap();
    let mut h16 = Lerc2Header::parse(&f16_b, true).unwrap();
    h16.micro_block_size = 16;
    let mut f16_c = Vec::new();
    h16.write(&mut f16_c).unwrap();
    f16_c.extend_from_slice(&0.0f32.to_le_bytes());
    f16_c.extend_from_slice(&(255.0f32 * 0.25).to_le_bytes());
    f16_c.push(0x00); // tiles mode
    f16_c.push(0x00); // block hdr: col 0, raw mode 0
    for &v in &f16 {
        f16_c.extend_from_slice(&v.to_le_bytes());
    }
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut f16_c).unwrap();
    let mut f16_o = vec![0.0f32; 256];
    decode(&f16_c, 1, 16, 16, 1, 0, None, &mut f16_o).unwrap();
    assert_eq!(f16_o, f16);

    // mbs=16, n_depth=2 on f32 (v5) so heap_prev and heap_diffs also execute for f32.
    h16.version = CodecVersion::Lerc2V5;
    h16.n_depth = 2;
    let mut f16_d2 = Vec::new();
    h16.write(&mut f16_d2).unwrap();
    f16_d2.extend_from_slice(&0.0f32.to_le_bytes());
    f16_d2.extend_from_slice(&0.0f32.to_le_bytes());
    f16_d2.extend_from_slice(&1.0f32.to_le_bytes());
    f16_d2.extend_from_slice(&1.0f32.to_le_bytes());
    f16_d2.push(0x00); // tiles mode
    f16_d2.push(0x02); // d=0 const 0
    f16_d2.push(0x02); // d=1 const 0
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut f16_d2).unwrap();
    let mut f16_d2_o = vec![1.0f32; 512];
    decode(&f16_d2, 2, 16, 16, 1, 0, None, &mut f16_d2_o).unwrap();
    assert!(f16_d2_o.iter().all(|&x| x == 0.0));

    // mbs=16 on f64 (n_depth=1 raw and n_depth=2 v5 const) for decode_tiles_typed::<f64>.
    let d16: Vec<f64> = (0..256).map(|k| k as f64 * 0.25).collect();
    let d16_b = encode(&d16, 1, 16, 16, 1, 0, None, 0.01, CodecVersion::Lerc2V5).unwrap();
    let mut hd16 = Lerc2Header::parse(&d16_b, true).unwrap();
    hd16.micro_block_size = 16;
    let mut d16_c = Vec::new();
    hd16.write(&mut d16_c).unwrap();
    d16_c.extend_from_slice(&0.0f64.to_le_bytes());
    d16_c.extend_from_slice(&(255.0f64 * 0.25).to_le_bytes());
    d16_c.push(0x00); // tiles mode
    d16_c.push(0x00); // raw block col 0
    for &v in &d16 {
        d16_c.extend_from_slice(&v.to_le_bytes());
    }
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut d16_c).unwrap();
    let mut d16_o = vec![0.0f64; 256];
    decode(&d16_c, 1, 16, 16, 1, 0, None, &mut d16_o).unwrap();
    assert_eq!(d16_o, d16);

    hd16.n_depth = 2;
    let mut d16_d2 = Vec::new();
    hd16.write(&mut d16_d2).unwrap();
    d16_d2.extend_from_slice(&0.0f64.to_le_bytes());
    d16_d2.extend_from_slice(&0.0f64.to_le_bytes());
    d16_d2.extend_from_slice(&1.0f64.to_le_bytes());
    d16_d2.extend_from_slice(&1.0f64.to_le_bytes());
    d16_d2.push(0x00);
    d16_d2.push(0x02);
    d16_d2.push(0x02);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut d16_d2).unwrap();
    let mut d16_d2_o = vec![1.0f64; 512];
    decode(&d16_d2, 2, 16, 16, 1, 0, None, &mut d16_d2_o).unwrap();
    assert!(d16_d2_o.iter().all(|&x| x == 0.0));

    // Lossy (maxZ=1.0, scale=2.0) across all 6 integer types on 13x13 (both no_zmax_clamp=true/false
    // in interior 8x8 block and both masked/unmasked partial blocks).
    macro_rules! check_lossy_int_cov {
        ($t:ty) => {{
            let v_noclamp: Vec<$t> = (0..13 * 13).map(|k| ((k % 64) * 2) as $t).collect();
            let b1 = encode(
                &v_noclamp,
                1,
                13,
                13,
                1,
                0,
                None,
                1.0,
                CodecVersion::Lerc2V4,
            )
            .unwrap();
            let mut o1 = vec![0 as $t; 13 * 13];
            decode(&b1, 1, 13, 13, 1, 0, None, &mut o1).unwrap();
            assert_eq!(o1, v_noclamp);

            let v_clamp: Vec<$t> = (0..13 * 13).map(|k| ((k % 51) * 2) as $t).collect();
            let mut m = vec![1u8; 13 * 13];
            m[12] = 0;
            let b2 = encode(
                &v_clamp,
                1,
                13,
                13,
                1,
                1,
                Some(&m),
                1.0,
                CodecVersion::Lerc2V4,
            )
            .unwrap();
            let mut mo = vec![0u8; 13 * 13];
            let mut o2 = vec![0 as $t; 13 * 13];
            decode(&b2, 1, 13, 13, 1, 1, Some(&mut mo), &mut o2).unwrap();
            for i in 0..13 * 13 {
                if m[i] != 0 {
                    assert!(((o2[i] as i64) - (v_clamp[i] as i64)).abs() <= 1);
                }
            }

            // n_depth = 2 (exercises fill_partial in decode_partial_bitstuff_sample).
            let mut v_d2 = vec![0 as $t; 13 * 13 * 2];
            for k in 0..13 * 13 {
                v_d2[k * 2] = ((k % 51) * 2) as $t;
                v_d2[k * 2 + 1] = ((k % 37) * 2) as $t;
            }
            let b3 = encode(&v_d2, 2, 13, 13, 1, 0, None, 1.0, CodecVersion::Lerc2V4).unwrap();
            let mut o3 = vec![0 as $t; 13 * 13 * 2];
            decode(&b3, 2, 13, 13, 1, 0, None, &mut o3).unwrap();
            for i in 0..13 * 13 * 2 {
                assert!(((o3[i] as i64) - (v_d2[i] as i64)).abs() <= 1);
            }
        }};
    }
    check_lossy_int_cov!(i8);
    check_lossy_int_cov!(u8);
    check_lossy_int_cov!(i16);
    check_lossy_int_cov!(u16);
    check_lossy_int_cov!(i32);
    check_lossy_int_cov!(u32);

    // Truncated read_lerc2_offset in interior mode=3, interior mode=1, and partial mode=1.
    let f_t_src: Vec<f32> = (0..64).map(|k| k as f32).collect();
    let f_t_base = encode(&f_t_src, 1, 8, 8, 1, 0, None, 0.01, CodecVersion::Lerc2V4).unwrap();
    let ht = Lerc2Header::parse(&f_t_base, true).unwrap();
    let p_start = ht.mask_offset + ht.num_bytes_mask + 8;
    for blk_hdr in [0x03u8, 0x01u8] {
        let mut trunc = f_t_base[..p_start].to_vec();
        trunc.push(0x00); // tiles mode
        trunc.push(blk_hdr); // col 0, offset type 0 (4 bytes) but truncated!
        trunc.push(0x00);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut trunc).unwrap();
        assert!(decode(&trunc, 1, 8, 8, 1, 0, None, &mut [0.0f32; 64]).is_err());
    }
    let mut m_t = vec![1u8; 64];
    m_t[0] = 0;
    let f_p_base = encode(
        &f_t_src,
        1,
        8,
        8,
        1,
        1,
        Some(&m_t),
        0.01,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let hp = Lerc2Header::parse(&f_p_base, true).unwrap();
    let pp_start = hp.mask_offset + hp.num_bytes_mask + 8;
    let mut trunc_p = f_p_base[..pp_start].to_vec();
    trunc_p.push(0x00); // tiles mode
    trunc_p.push(0x01); // partial mode=1 offset truncated
    trunc_p.push(0x00);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut trunc_p).unwrap();
    assert!(
        decode(
            &trunc_p,
            1,
            8,
            8,
            1,
            1,
            Some(&mut [0u8; 64]),
            &mut [0.0f32; 64]
        )
        .is_err()
    );

    // Public huffman error & deep-code coverage in the rlib instantiation.
    let incomplete = HuffmanTable {
        size: 2,
        code_lengths: vec![1, 13],
        codes: vec![0, 1u32 << 12],
    };
    let mut inc_blob = Vec::new();
    incomplete
        .write_to_memory(BitStuffFlavor::V3Plus, &mut inc_blob)
        .unwrap();
    let mut inc_e0 = inc_blob.clone();
    inc_e0.extend_from_slice(&0x6000_0000u32.to_le_bytes());
    inc_e0.extend_from_slice(&[0u8; 16]);
    assert!(decode_huffman_u8(&inc_e0, 1, 8, 1, 1, None, BitStuffFlavor::V3Plus, false).is_err());

    let mut inc_e1 = inc_blob.clone();
    inc_e1.extend_from_slice(&0x3000_0000u32.to_le_bytes());
    inc_e1.extend_from_slice(&[0u8; 16]);
    assert!(decode_huffman_u8(&inc_e1, 1, 8, 1, 1, None, BitStuffFlavor::V3Plus, false).is_err());

    let m4 = [1u8, 0, 1, 1];
    assert!(
        decode_huffman_u8(
            &inc_blob,
            2,
            2,
            2,
            1,
            Some(&m4),
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );
    assert!(
        decode_huffman_u8(
            &inc_blob,
            1,
            2,
            2,
            1,
            Some(&m4),
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );
    assert!(decode_huffman_u8(&inc_blob, 2, 2, 2, 1, None, BitStuffFlavor::V3Plus, false).is_err());

    // Long >12-bit Fibonacci Huffman codes encoded & decoded through public Huffman + encode/decode.
    let mut fib_raw = vec![0u8; 128 * 128];
    let mut pos_fib = 0usize;
    let mut f_a = 1usize;
    let mut f_b = 1usize;
    for sym in (0..18u8).rev() {
        let cnt = f_a;
        let next = f_a + f_b;
        f_a = f_b;
        f_b = next;
        for _ in 0..cnt {
            if pos_fib < fib_raw.len() {
                fib_raw[pos_fib] = sym;
                pos_fib += 1;
            }
        }
    }
    // Place long-code delta jumps at c=1 and c=2 in delta-free prefix rows so e0==0 & e1==0 hit.
    fib_raw[1] = 17;
    fib_raw[128 + 1] = 0;
    fib_raw[128 + 2] = 16;
    if let Some((hm, hbytes)) = try_encode_huffman_u8(
        &fib_raw,
        128,
        128,
        1,
        None,
        CodecVersion::Lerc2V4,
        16384,
        false,
    )
    .unwrap()
    {
        let (dec_fib, _) = decode_huffman_u8(
            &hbytes,
            hm,
            128,
            128,
            1,
            None,
            BitStuffFlavor::V3Plus,
            false,
        )
        .unwrap();
        assert_eq!(dec_fib, fib_raw);
    }

    // Extra coverage: LERC1 i16 offset, Huffman check_mode2=false (v3) n_depth=1/3,
    // Huffman read_bit EOF + overflow + sym0/tail errors in rlib, V6 float is_int check.
    let l1_i16 = [200.0f32, 200.0, 200.0, 200.0];
    let l1_i16_b = encode(&l1_i16, 1, 2, 2, 1, 0, None, 0.0, CodecVersion::Lerc1).unwrap();
    let mut l1_i16_o = [0.0f32; 4];
    decode(&l1_i16_b, 1, 2, 2, 1, 0, None, &mut l1_i16_o).unwrap();
    assert_eq!(l1_i16_o, l1_i16);

    let u8_v3: Vec<u8> = (0..64 * 64).map(|k| ((k % 64) % 3) as u8).collect();
    let _ =
        try_encode_huffman_u8(&u8_v3, 64, 64, 1, None, CodecVersion::Lerc2V3, 4096, false).unwrap();
    let u8_v3_d3: Vec<u8> = (0..64 * 64 * 3).map(|k| (k % 3) as u8).collect();
    let _ = try_encode_huffman_u8(
        &u8_v3_d3,
        64,
        64,
        3,
        None,
        CodecVersion::Lerc2V3,
        16384,
        false,
    )
    .unwrap();

    assert!(
        decode_huffman_u8(
            &[],
            1,
            usize::MAX,
            2,
            1,
            None,
            BitStuffFlavor::V3Plus,
            false
        )
        .is_err()
    );
    let mut inc_eof = inc_blob.clone();
    inc_eof.extend_from_slice(&0x0000_0800u32.to_le_bytes());
    assert!(decode_huffman_u8(&inc_eof, 1, 22, 1, 1, None, BitStuffFlavor::V3Plus, false).is_err());
    let mut inc_c0 = inc_blob.clone();
    inc_c0.extend_from_slice(&0xC000_0000u32.to_le_bytes());
    let mut inc_tail = inc_blob;
    inc_tail.extend_from_slice(&0x3000_0000u32.to_le_bytes());
    for d in [1usize, 2] {
        assert!(
            decode_huffman_u8(&inc_c0, 1, 4, 1, d, None, BitStuffFlavor::V3Plus, false).is_err()
        );
        assert!(
            decode_huffman_u8(&inc_tail, 1, 4, 1, d, None, BitStuffFlavor::V3Plus, false).is_err()
        );
    }

    let m_f = [1u8, 0, 1, 1];
    let f32_int_m = encode(
        &[1.0f32, 2.5, 3.0, 4.0],
        1,
        2,
        2,
        1,
        1,
        Some(&m_f),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(Lerc2Header::parse(&f32_int_m, true).unwrap().is_int);
    let f32_non_m = encode(
        &[1.0f32, 2.0, 3.5, 4.0],
        1,
        2,
        2,
        1,
        1,
        Some(&m_f),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(!Lerc2Header::parse(&f32_non_m, true).unwrap().is_int);
    let f64_int_m = encode(
        &[1.0f64, 2.5, 3.0, 4.0],
        1,
        2,
        2,
        1,
        1,
        Some(&m_f),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(Lerc2Header::parse(&f64_int_m, true).unwrap().is_int);
    let f64_non_m = encode(
        &[1.0f64, 2.0, 3.5, 4.0],
        1,
        2,
        2,
        1,
        1,
        Some(&m_f),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(!Lerc2Header::parse(&f64_non_m, true).unwrap().is_int);
    let f32_d2_int = encode(
        &[1.0f32, 2.0, 3.0, 4.0],
        2,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(Lerc2Header::parse(&f32_d2_int, true).unwrap().is_int);
    let f64_d2_int = encode(
        &[1.0f64, 2.0, 3.0, 4.0],
        2,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    assert!(Lerc2Header::parse(&f64_d2_int, true).unwrap().is_int);

    assert!(
        lerc_rs::LercSample::is_exact_int(0i8)
            && lerc_rs::LercSample::is_exact_int(0u8)
            && lerc_rs::LercSample::is_exact_int(0i16)
            && lerc_rs::LercSample::is_exact_int(0u16)
            && lerc_rs::LercSample::is_exact_int(0i32)
            && lerc_rs::LercSample::is_exact_int(0u32)
    );
    let _ = try_encode_huffman_u8(
        &u8_v3_d3[..64 * 64 * 2],
        64,
        64,
        2,
        None,
        CodecVersion::Lerc2V3,
        16384,
        false,
    )
    .unwrap();
    let b_nan_else = encode_4d(
        &[f32::NAN, 1.5, 2.0, 3.0],
        2,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[f32::NAN as f64],
    )
    .unwrap();
    let mut d_nan_else = [0.0f32; 4];
    let mut u_nan_else = [false; 1];
    let mut v_nan_else = [0.0f64; 1];
    decode_4d(
        &b_nan_else,
        2,
        2,
        1,
        1,
        0,
        None,
        &mut d_nan_else,
        &mut u_nan_else,
        &mut v_nan_else,
    )
    .unwrap();
    assert!(u_nan_else[0] && d_nan_else[0].is_nan());
    assert_eq!(&d_nan_else[1..], &[1.5, 2.0, 3.0]);

    let b_f64_else = encode_4d(
        &[1.0f64, 1.5, 2.0, 3.0],
        2,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[1.0],
    )
    .unwrap();
    let mut d_f64_else = [0.0f64; 4];
    let mut u_f64_else = [false; 1];
    let mut v_f64_else = [0.0f64; 1];
    decode_4d(
        &b_f64_else,
        2,
        2,
        1,
        1,
        0,
        None,
        &mut d_f64_else,
        &mut u_f64_else,
        &mut v_f64_else,
    )
    .unwrap();
    assert!(u_f64_else[0]);
    assert_eq!(d_f64_else, [1.0, 1.5, 2.0, 3.0]);
}

#[test]
fn r2_safety_conformance_and_coverage_regressions() {
    // 1. SAFE-S1T07-R2-001: 2-band 2x2 u8 LERC2 v4 shared-mask num_valid_pixel mismatch + truncated masked mode-1 raw chunk.
    let mut mb_blob = encode(
        &[10u8, 20, 0, 40, 1, 2, 0, 4],
        1,
        2,
        2,
        2,
        1,
        Some(&[1, 1, 0, 1]),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let b1_off = Lerc2Header::parse(&mb_blob, false).unwrap().blob_size;
    // Patch band 1's num_valid_pixel (offset +26 in v4) from 3 to 2 while num_bytes_mask remains 0.
    mb_blob[b1_off + 26..b1_off + 30].copy_from_slice(&2i32.to_le_bytes());
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut mb_blob[b1_off..]).unwrap();
    assert!(matches!(
        get_data_ranges(&mb_blob, 1, 2),
        Err(LercError::InvalidHeader(_))
    ));
    let mut out_u8 = [0u8; 8];
    let mut out_mask = [0u8; 4];
    assert!(decode(&mb_blob, 1, 2, 2, 2, 1, Some(&mut out_mask), &mut out_u8).is_err());
    assert!(matches!(
        decode(&mb_blob, 1, 2, 2, 2, 2, Some(&mut [0u8; 8]), &mut out_u8),
        Err(LercError::InvalidHeader(_))
    ));
    let mut out_f64 = [0.0f64; 8];
    assert!(decode_to_f64(&mb_blob, 1, 2, 2, 2, 1, Some(&mut out_mask), &mut out_f64).is_err());
    let mut out_u8_4d = [0u8; 8];
    let mut u_nd = [false; 2];
    let mut v_nd = [0.0f64; 2];
    assert!(
        decode_4d(
            &mb_blob,
            1,
            2,
            2,
            2,
            1,
            Some(&mut out_mask),
            &mut out_u8_4d,
            &mut u_nd,
            &mut v_nd
        )
        .is_err()
    );

    // Truncated masked LERC2 mode-1 raw chunk (exercises safe `payload.get(..)` check).
    let mask_enc = rle_encode_bytes(&[1u8, 1, 0, 1]);
    let trunc_hdr = Lerc2Header {
        version: CodecVersion::Lerc2V4,
        checksum: 0,
        n_rows: 2,
        n_cols: 2,
        n_depth: 1,
        num_valid_pixel: 3,
        micro_block_size: 8,
        blob_size: 0,
        data_type: DataType::Byte,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: true,
        max_z_error: 0.0,
        z_min: 1.0,
        z_max: 250.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: mask_enc.len(),
        mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V4),
    };
    let mut trunc_u8_hdr = Vec::new();
    trunc_hdr.write(&mut trunc_u8_hdr).unwrap();
    trunc_u8_hdr.extend_from_slice(&mask_enc);
    trunc_u8_hdr.push(1); // v4 per-depth z_min
    trunc_u8_hdr.push(250); // v4 per-depth z_max
    trunc_u8_hdr.extend_from_slice(&[0x01, 10, 20]); // mode=1 raw: 3 valid pixels expected, only 2 bytes present
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut trunc_u8_hdr).unwrap();
    let mut dec_trunc = [0u8; 4];
    let mut dec_trunc_m = [0u8; 4];
    assert!(
        decode(
            &trunc_u8_hdr,
            1,
            2,
            2,
            1,
            1,
            Some(&mut dec_trunc_m),
            &mut dec_trunc
        )
        .is_err()
    );

    // 2. SAFE-S1T07-R2-002: 67B 11585x11585 LERC1 rejects before allocating in decode_to_f64 / _4d / TIFF wrappers.
    let mut big_l1 = Vec::with_capacity(67);
    let l1h = Lerc1Header {
        version: LERC1_VERSION,
        image_type: LERC1_IMAGE_TYPE_CNT_Z,
        height: 11585,
        width: 11585,
        max_z_error: 0.0,
        num_tiles_vert_cnt: 1,
        num_tiles_hori_cnt: 1,
        num_bytes_cnt: 1,
        max_cnt_in_img: 1.0,
        cnt_data_offset: 50,
        num_tiles_vert_z: 1,
        num_tiles_hori_z: 1,
        num_bytes_z: 1,
        max_z_in_img: 0.0,
        z_data_offset: 67,
        blob_size: 68,
    };
    l1h.write_prefix(&mut big_l1).unwrap();
    big_l1.push(0); // cnt payload byte
    Lerc1Header::write_part_header(&mut big_l1, 1, 1, 1, 0.0).unwrap();
    assert_eq!(big_l1.len(), 67);
    assert_eq!(&big_l1[..10], LERC1_MAGIC);
    let mut small_f64 = [0.0f64; 4];
    assert!(decode_to_f64(&big_l1, 1, 2, 2, 1, 0, None, &mut small_f64).is_err());
    let mut u1 = [false; 1];
    let mut v1 = [0.0f64; 1];
    assert!(
        decode_to_f64_4d(
            &big_l1,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut small_f64,
            &mut u1,
            &mut v1
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_to_f64(
            &big_l1,
            AddCompression::None,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut small_f64
        )
        .is_err()
    );
    assert!(
        decompress_tiff_lerc_to_f64_4d(
            &big_l1,
            AddCompression::None,
            1,
            2,
            2,
            1,
            0,
            None,
            &mut small_f64,
            &mut u1,
            &mut v1,
        )
        .is_err()
    );
    assert!(decode_to_f64(b"BadMagic!!1234", 1, 1, 1, 1, 0, None, &mut small_f64[..1]).is_err());

    // 3. SAFE-S1T07-R2-003: encode_4d `else` fallback with mixed noData/all-noData depth slice never leaks +/-Inf.
    let mut full_u8_plus_nd = Vec::with_capacity(260);
    for v in 0u8..=255 {
        full_u8_plus_nd.push(v);
        full_u8_plus_nd.push(if v < 128 { 0 } else { v });
    }
    let mut u8_nd_slice = vec![0u8; 258 * 2];
    for px in 0..257 {
        u8_nd_slice[px * 2] = 0; // depth 0 is 100% noData (=0)
        u8_nd_slice[px * 2 + 1] = (px & 0xff) as u8;
    }
    u8_nd_slice[257 * 2] = 0;
    u8_nd_slice[257 * 2 + 1] = 255;
    let b_else_nd = encode_4d(
        &u8_nd_slice,
        2,
        258,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[0.0],
    )
    .unwrap();
    let info_else = parse_blob_info(&b_else_nd).unwrap();
    assert!(info_else.z_min.is_finite() && info_else.z_max.is_finite());
    let hdr_else = Lerc2Header::parse(&b_else_nd, true).unwrap();
    assert!(hdr_else.uses_no_data && hdr_else.z_min.is_finite() && hdr_else.z_max.is_finite());
    assert!(matches!(
        get_data_ranges(&b_else_nd, 2, 1),
        Err(LercError::HasNoData)
    ));
    let mut dec_u8_nd = vec![0u8; u8_nd_slice.len()];
    let mut dec_m_nd = vec![0u8; 258];
    decode_4d(
        &b_else_nd,
        2,
        258,
        1,
        1,
        1,
        Some(&mut dec_m_nd),
        &mut dec_u8_nd,
        &mut u1,
        &mut v1,
    )
    .unwrap();
    assert!(u1[0] && dec_m_nd[0] == 0 && dec_m_nd[1] == 1);

    // Unmasked full-domain u8 with mixed pixels hits `choose_temp_no_data == None` fallback cleanly.
    let mut u8_full_else = vec![0u8; 256 * 2];
    u8_full_else[0] = 1;
    u8_full_else[1] = 0;
    for px in 1..256 {
        u8_full_else[px * 2] = 0;
        u8_full_else[px * 2 + 1] = px as u8;
    }
    let b_full_else = encode_4d(
        &u8_full_else,
        2,
        256,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[0.0],
    )
    .unwrap();
    let mut dec_full_else = vec![0u8; u8_full_else.len()];
    decode_4d(
        &b_full_else,
        2,
        256,
        1,
        1,
        0,
        None,
        &mut dec_full_else,
        &mut u1,
        &mut v1,
    )
    .unwrap();
    assert!(u1[0]);

    // 4. SPEC-S1T07-R2-001: v6 BitPlane byte-delta flags `flg = 2..=5` round-trip for f32 and f64.
    for flg in [2u8, 3, 4, 5] {
        let f32_vals = [1.5f32, -2.25, 3.75, 100.125, -7.5, 0.0, 512.25, -0.5];
        let mut raw_f32_planes = [[0u8; 8]; 4];
        for (idx, &v) in f32_vals.iter().enumerate() {
            let u = v.to_bits();
            let rot = ((u & 0x7f80_0000) << 1) | ((u >> 31) << 23) | (u & 0x007f_ffff);
            let le = rot.to_le_bytes();
            for p in 0..4 {
                raw_f32_planes[p][idx] = le[p];
            }
        }
        // Apply `flg` forward adjacent-byte delta transforms matching inverse in `decode_bitplane_planes`.
        for p in &mut raw_f32_planes {
            for step in 0..usize::from(flg) {
                for i in (1 + step..p.len()).rev() {
                    p[i] = p[i].wrapping_sub(p[i - 1]);
                }
            }
        }
        let mut blob32 = Vec::new();
        let h32 = Lerc2Header {
            version: CodecVersion::Lerc2V6,
            checksum: 0,
            n_rows: 2,
            n_cols: 4,
            n_depth: 1,
            num_valid_pixel: 8,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::Float,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: false,
            max_z_error: 0.0,
            z_min: -7.5,
            z_max: 512.25,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V6),
        };
        h32.write(&mut blob32).unwrap();
        blob32.extend_from_slice(&(-7.5f32).to_le_bytes());
        blob32.extend_from_slice(&(512.25f32).to_le_bytes());
        blob32.extend_from_slice(&[0x00, 0x03, 0x00]); // BitPlane pred=0
        for (p_idx, p) in raw_f32_planes.iter().enumerate() {
            blob32.push(p_idx as u8);
            blob32.push(flg);
            blob32.extend_from_slice(&(9i32).to_le_bytes()); // cm(1) + raw(8)
            blob32.push(0x02);
            blob32.extend_from_slice(p);
        }
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut blob32).unwrap();
        let mut out32 = [0.0f32; 8];
        decode(&blob32, 1, 4, 2, 1, 0, None, &mut out32).unwrap();
        assert_eq!(out32, f32_vals, "f32 BitPlane flg={flg}");

        // Also verify `f64` 8-plane `flg = flg`.
        let f64_vals = [-12.5f64, 0.25, 42.125, -0.0625, 1.0, -99.5, 0.125, 7.75];
        let mut raw_f64_planes = [[0u8; 8]; 8];
        for (idx, &v) in f64_vals.iter().enumerate() {
            let le = v.to_bits().to_le_bytes();
            for p in 0..8 {
                raw_f64_planes[p][idx] = le[p];
            }
        }
        for p in &mut raw_f64_planes {
            for step in 0..usize::from(flg) {
                for i in (1 + step..p.len()).rev() {
                    p[i] = p[i].wrapping_sub(p[i - 1]);
                }
            }
        }
        let mut blob64 = Vec::new();
        let mut h64 = h32;
        h64.data_type = DataType::Double;
        h64.z_min = -99.5;
        h64.z_max = 42.125;
        h64.write(&mut blob64).unwrap();
        blob64.extend_from_slice(&(-99.5f64).to_le_bytes());
        blob64.extend_from_slice(&(42.125f64).to_le_bytes());
        blob64.extend_from_slice(&[0x00, 0x03, 0x00]);
        for (p_idx, p) in raw_f64_planes.iter().enumerate() {
            blob64.push(p_idx as u8);
            blob64.push(flg);
            blob64.extend_from_slice(&(9i32).to_le_bytes());
            blob64.push(0x02);
            blob64.extend_from_slice(p);
        }
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut blob64).unwrap();
        let mut out64 = [0.0f64; 8];
        decode_4d(&blob64, 1, 4, 2, 1, 0, None, &mut out64, &mut u1, &mut v1).unwrap();
        assert_eq!(out64, f64_vals, "f64 BitPlane flg={flg}");
    }

    // 5. SAFE-S1T07-R2-004: checked bounds on Huffman / BitStuffer V2 & V3 LUTs.
    assert!(bitstuff_decode(&[0x80 | 0x20 | 3, 4, 1], BitStuffFlavor::V2, Some(4), 16).is_err());
    assert!(bitstuff_decode(&[0x80 | 0x20 | 3, 4, 3, 0], BitStuffFlavor::V2, Some(4), 16).is_err());
    assert!(
        bitstuff_decode(
            &[0x80 | 0x20 | 3, 4, 2, 1],
            BitStuffFlavor::V3Plus,
            Some(4),
            16
        )
        .is_err()
    );
    assert!(try_encode_huffman_u8(&[], 0, 2, 1, None, CodecVersion::Lerc2V6, 100, false).is_err());
    assert!(
        try_encode_huffman_u8(&[1, 2], 2, 2, 1, None, CodecVersion::Lerc2V6, 100, false).is_err()
    );
    assert!(decode_huffman_u8(&[], 1, 2, 0, 1, None, BitStuffFlavor::V3Plus, false).is_err());
    assert_eq!(bit_width_for_max(0), 0);
    assert_eq!(checked_alloc_bytes(4, 4, 64).unwrap(), 16);
    assert_eq!(checked_total_values(2, 2, 2, 2).unwrap(), 16);
    assert!(inspect_blob(&big_l1[..20], DEFAULT_MAX_ALLOC_BYTES).is_err());
}

#[test]
fn r2_deep_coverage_push() {
    // 1. Masked 1D float with NaN inside valid mask + scan_1d_float_slice non-int path (L1468, L2221).
    let masked_nan = [1.5f32, f32::NAN, 2.25, 3.75];
    let b_mnan = encode(
        &masked_nan,
        1,
        2,
        2,
        1,
        1,
        Some(&[1, 1, 1, 1]),
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut dec_mnan = [0.0f32; 4];
    let mut dec_mmask = [0u8; 4];
    decode(&b_mnan, 1, 2, 2, 1, 1, Some(&mut dec_mmask), &mut dec_mnan).unwrap();
    assert_eq!(dec_mmask, [1, 0, 1, 1]);
    assert_eq!([dec_mnan[0], dec_mnan[2], dec_mnan[3]], [1.5, 2.25, 3.75]);

    let unmasked_nan = [f32::NAN, 1.5, 2.5, 3.5];
    let b_unan = encode_4d(
        &unmasked_nan,
        1,
        2,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
        &[false],
        &[0.0],
    )
    .unwrap();
    let mut um = [0u8; 4];
    decode(&b_unan, 1, 2, 2, 1, 1, Some(&mut um), &mut dec_mnan).unwrap();
    assert_eq!(um, [0, 1, 1, 1]);

    // 2. Large >=64x>=32768 BitPlane predictor sampling & winner selection (L3507-L3582) for f32 and f64.
    let (bw, bh) = (192usize, 192usize);
    let smooth32: Vec<f32> = (0..bw * bh)
        .map(|i| {
            let r = (i / bw) as f32;
            let c = (i % bw) as f32;
            100.0 + r * 0.25 + c * 0.125 + ((r * 0.05).sin() * 2.0)
        })
        .collect();
    let b_s32 = encode(&smooth32, 1, bw, bh, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut d_s32 = vec![0.0f32; smooth32.len()];
    decode(&b_s32, 1, bw, bh, 1, 0, None, &mut d_s32).unwrap();
    assert_eq!(d_s32, smooth32);

    // Flat + sparse values where pred=0 or pred=1 matches/ties or needs re-fill on f32 and f64.
    let mut alt32 = vec![42.5f32; bw * bh];
    let mut alt64 = vec![42.5f64; bw * bh];
    for r in 0..bh {
        for c in 0..bw {
            if c % 7 == 0 {
                alt32[r * bw + c] = 100.0 + ((r * 17 + c * 31) % 13) as f32 * 0.375;
                alt64[r * bw + c] = 100.0 + ((r * 17 + c * 31) % 13) as f64 * 0.375;
            }
        }
    }
    for _ in 0..1 {
        let b_a32 = encode(&alt32, 1, bw, bh, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
        let mut d_a32 = vec![0.0f32; alt32.len()];
        decode(&b_a32, 1, bw, bh, 1, 0, None, &mut d_a32).unwrap();
        assert_eq!(d_a32, alt32);

        let b_a64 = encode(&alt64, 1, bw, bh, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
        let mut d_a64 = vec![0.0f64; alt64.len()];
        decode(&b_a64, 1, bw, bh, 1, 0, None, &mut d_a64).unwrap();
        assert_eq!(d_a64, alt64);
    }

    let smooth64: Vec<f64> = (0..bw * bh)
        .map(|i| {
            let r = (i / bw) as f64;
            let c = (i % bw) as f64;
            200.0 + r * 0.25 + c * 0.125 + ((c * 0.04).cos() * 1.5)
        })
        .collect();
    let b_s64 = encode(&smooth64, 1, bw, bh, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut d_s64 = vec![0.0f64; smooth64.len()];
    decode(&b_s64, 1, bw, bh, 1, 0, None, &mut d_s64).unwrap();
    assert_eq!(d_s64, smooth64);

    // 3. u8 n_depth=5 unmasked smooth + noisy + masked with empty 8x8 tile (can_8bit + huffman fallback).
    let d5_smooth: Vec<u8> = (0..16 * 16 * 5)
        .map(|i| (((i / 5) % 16) * 3 + (i % 5) * 7) as u8)
        .collect();
    let mut d5_noisy = vec![0u8; 16 * 16 * 5];
    let mut seed = 0x1234_5678u32;
    for slot in &mut d5_noisy {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *slot = (seed >> 24) as u8;
    }
    let mut d5_mask = vec![1u8; 16 * 16];
    for r in 0..8 {
        for c in 0..8 {
            d5_mask[r * 16 + c] = 0; // empty top-left 8x8 tile
        }
    }
    for (data, m_opt, nm) in [
        (&d5_smooth, None, 0usize),
        (&d5_noisy, None, 0usize),
        (&d5_smooth, Some(d5_mask.as_slice()), 1usize),
    ] {
        let blob = encode(data, 5, 16, 16, 1, nm, m_opt, 0.0, CodecVersion::Lerc2V6).unwrap();
        let mut out = vec![0u8; data.len()];
        let mut om = vec![0u8; 16 * 16 * nm];
        decode(
            &blob,
            5,
            16,
            16,
            1,
            nm,
            (nm > 0).then_some(om.as_mut_slice()),
            &mut out,
        )
        .unwrap();
        for px in 0..16 * 16 {
            if m_opt.is_none_or(|m| m[px] != 0) {
                assert_eq!(&out[px * 5..(px + 1) * 5], &data[px * 5..(px + 1) * 5]);
            }
        }
    }

    // 4. n_depth=2, 3, 4 interior 8x8 tiles (encode_interior_8x8_nd<T, 4> & decode_interior_nd all modes).
    for nd in [2usize, 3, 4] {
        // Build 16x16 tiles: top-left 8x8 all zeros (mode=2), top-right const diff, bottom-left raw diff, bottom-right lossy quantized diff.
        let mut vals_i32 = vec![0i32; 16 * 16 * nd];
        let mut vals_f32 = vec![0.0f32; 16 * 16 * nd];
        for r in 0..16 {
            for c in 0..16 {
                let px = r * 16 + c;
                let tile_id = (r / 8) * 2 + (c / 8);
                for d in 0..nd {
                    vals_i32[px * nd + d] = match tile_id {
                        0 => 0,                                                       // mode 2 zero tile
                        1 => 500 + (r as i32) * 3 + (c as i32) * 5 + (d as i32) * 10, // mode 3 const diff
                        2 => {
                            if d == 0 {
                                ((r * 8 + c) as i32) * 1000
                            } else {
                                (((r * 13 + c * 7 + d * 19) % 256) as i32) * 1_000_000 - 128_000_000
                            }
                        } // wide diff forcing mode 0 raw depth diff
                        _ => (r as i32) * 7 + (c as i32) * 11 + (d as i32) * 20, // bitstuffed depth diff
                    };
                    vals_f32[px * nd + d] = match tile_id {
                        0 => 0.0,
                        1 => 10.0 + (d as f32) * 2.0,
                        _ => (r as f32) * 1.5 + (c as f32) * 0.75 + (d as f32) * 3.25,
                    };
                }
            }
        }
        for &mze in &[0.0, 1.0] {
            let b32 = encode(
                &vals_i32,
                nd,
                16,
                16,
                1,
                0,
                None,
                mze,
                CodecVersion::Lerc2V5,
            )
            .unwrap();
            let mut o32 = vec![0i32; vals_i32.len()];
            decode(&b32, nd, 16, 16, 1, 0, None, &mut o32).unwrap();
            for (&g, &e) in o32.iter().zip(vals_i32.iter()) {
                assert!((i64::from(g) - i64::from(e)).abs() <= mze as i64);
            }
        }
        let bf = encode(
            &vals_f32,
            nd,
            16,
            16,
            1,
            0,
            None,
            0.25,
            CodecVersion::Lerc2V5,
        )
        .unwrap();
        let mut of = vec![0.0f32; vals_f32.len()];
        decode(&bf, nd, 16, 16, 1, 0, None, &mut of).unwrap();
        for (&g, &e) in of.iter().zip(vals_f32.iter()) {
            assert!((g - e).abs() <= 0.251);
        }
    }

    // 5. Cross-type n_depth=2 integer decode (i8<->u8, i16<->u16, i32<->u32) hitting raw diff, quantized depth diff, and partial tile cross-wrap.
    let x_u16: Vec<u16> = (0..9 * 9 * 2)
        .map(|i| {
            let px = i / 2;
            let d = i % 2;
            if d == 0 {
                (px * 13 % 200) as u16
            } else {
                ((px * 29 % 256) as u16) * 200
            }
        })
        .collect();
    for &mze in &[0.0, 1.0] {
        let bx = encode(&x_u16, 2, 9, 9, 1, 0, None, mze, CodecVersion::Lerc2V5).unwrap();
        let mut ox = vec![0i16; x_u16.len()];
        decode(&bx, 2, 9, 9, 1, 0, None, &mut ox).unwrap();
    }
    let x_u8: Vec<u8> = (0..16 * 16 * 2)
        .map(|i| ((i * 37 + (i % 2) * 19) % 250) as u8)
        .collect();
    let bx8 = encode(&x_u8, 2, 16, 16, 1, 0, None, 1.0, CodecVersion::Lerc2V5).unwrap();
    let mut ox8 = vec![0i8; x_u8.len()];
    decode(&bx8, 2, 16, 16, 1, 0, None, &mut ox8).unwrap();

    // Cross-type invalid src_dt per-depth zMin > zMax (u8 zMin=200, zMax=10 appears valid if read as i8).
    let bad_x_hdr = Lerc2Header {
        version: CodecVersion::Lerc2V5,
        checksum: 0,
        n_rows: 2,
        n_cols: 2,
        n_depth: 1,
        num_valid_pixel: 4,
        micro_block_size: 8,
        blob_size: 0,
        data_type: DataType::Byte,
        n_remaining_bands: 0,
        uses_no_data: false,
        is_int: true,
        max_z_error: 0.0,
        z_min: 1.0,
        z_max: 250.0,
        no_data_val: 0.0,
        no_data_val_orig: 0.0,
        num_bytes_mask: 0,
        mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
    };
    let mut bad_x_blob = Vec::new();
    bad_x_hdr.write(&mut bad_x_blob).unwrap();
    bad_x_blob.push(200u8); // src_dt=Byte zMin=200 (> zMax=10)
    bad_x_blob.push(10u8);
    bad_x_blob.extend_from_slice(&[0x01, 1, 2, 3, 4]);
    Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut bad_x_blob).unwrap();
    assert!(matches!(
        decode(&bad_x_blob, 1, 2, 2, 1, 0, None, &mut [0i8; 4]),
        Err(LercError::InvalidHeader(_))
    ));

    // 6. Lerc2V4 n_depth=5 can_8bit_tiles_beat_huffman fallback (L2169, L2174) + zmax_to_i64 > 2^32 (L5214).
    let b5_v4 = encode(&d5_noisy, 5, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    let mut o5_v4 = vec![0u8; d5_noisy.len()];
    decode(&b5_v4, 5, 16, 16, 1, 0, None, &mut o5_v4).unwrap();
    assert_eq!(o5_v4, d5_noisy);

    let huge_f64: Vec<f64> = (0..64).map(|i| 1e10 + (i as f64) * 2.0).collect();
    let b_huge = encode(&huge_f64, 1, 8, 8, 1, 0, None, 1.0, CodecVersion::Lerc2V6).unwrap();
    let mut o_huge = vec![0.0f64; 64];
    decode(&b_huge, 1, 8, 8, 1, 0, None, &mut o_huge).unwrap();
    assert!((o_huge[63] - huge_f64[63]).abs() <= 1.001);

    // 7. Cross-type raw depth-diff (read_depth_diff_int_raw / from_i64_wrapping across all 6 int types).
    let build_raw_dd_2x2 = |dt: DataType, z0: &[u8], z1: &[u8]| -> Vec<u8> {
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 2,
            n_cols: 2,
            n_depth: 2,
            num_valid_pixel: 4,
            micro_block_size: 8,
            blob_size: 0,
            data_type: dt,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: true,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 20.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        let sz = dt.byte_size();
        for _ in 0..2 {
            b.resize(b.len() + sz, 0);
        }
        for _ in 0..2 {
            let mut v = vec![0u8; sz];
            v[0] = 20;
            b.extend_from_slice(&v);
        }
        b.push(0x00); // payload mode 0
        if matches!(dt, DataType::Char | DataType::Byte) {
            b.push(0x00); // 8-bit sub_mode 0 (tiles)
        }
        b.push(0x00); // d=0 raw
        b.extend_from_slice(z0);
        b.push(1 << 2); // d=1 is_depth_diff=1, mode=0 raw (Int)
        b.extend_from_slice(z1);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut b).unwrap();
        b
    };
    let dd_i32: Vec<u8> = [1i32, -1, 2, -2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b_dd_u8 = build_raw_dd_2x2(DataType::Byte, &[1, 2, 3, 4], &dd_i32);
    let b_dd_i8 = build_raw_dd_2x2(DataType::Char, &[1, 2, 3, 4], &dd_i32);
    let z0_16: Vec<u8> = [1u16, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b_dd_u16 = build_raw_dd_2x2(DataType::UShort, &z0_16, &dd_i32);
    let b_dd_i16 = build_raw_dd_2x2(DataType::Short, &z0_16, &dd_i32);
    let z0_32: Vec<u8> = [1u32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let b_dd_u32 = build_raw_dd_2x2(DataType::UInt, &z0_32, &dd_i32);
    let b_dd_i32 = build_raw_dd_2x2(DataType::Int, &z0_32, &dd_i32);

    decode(&b_dd_u8, 2, 2, 2, 1, 0, None, &mut [0i8; 8]).unwrap();
    decode(&b_dd_i8, 2, 2, 2, 1, 0, None, &mut [0u8; 8]).unwrap();
    decode(&b_dd_u16, 2, 2, 2, 1, 0, None, &mut [0i16; 8]).unwrap();
    decode(&b_dd_i16, 2, 2, 2, 1, 0, None, &mut [0u16; 8]).unwrap();
    decode(&b_dd_u32, 2, 2, 2, 1, 0, None, &mut [0i32; 8]).unwrap();
    decode(&b_dd_i32, 2, 2, 2, 1, 0, None, &mut [0u32; 8]).unwrap();

    // 8. decode_interior_nd & partial tile depth-diff scale_i != 1, non-int scale, raw diff, and truncated errors.
    let build_dd_tile_blob = |rows: usize, cols: usize, mze: f64, d1_mode: u8| -> Vec<u8> {
        let n = rows * cols;
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: rows,
            n_cols: cols,
            n_depth: 2,
            num_valid_pixel: n,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::Short,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: true,
            max_z_error: mze,
            z_min: 0.0,
            z_max: 20.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        for v in [0i16, 0, 20, 20] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(0x00); // payload mode 0
        b.push(0x02); // d=0 mode 2 (all 0)
        match d1_mode {
            3 => {
                b.push((3 << 6) | (1 << 2) | 3); // otype=3 u8 offset for Int, is_depth_diff=1, mode=3
                b.push(1);
            }
            1 => {
                b.push((3 << 6) | (1 << 2) | 1);
                b.push(1);
                let q: Vec<u32> = (0..n).map(|i| (i & 1) as u32).collect();
                bitstuff_encode(&q, BitStuffFlavor::V3Plus, &mut b).unwrap();
            }
            _ => {
                b.push(1 << 2);
                for i in 0..n {
                    b.extend_from_slice(&(i as i32).to_le_bytes());
                }
            }
        }
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut b).unwrap();
        b
    };
    let mut o8x8 = vec![0i16; 128];
    let mut o2x2 = vec![0i16; 8];
    decode(
        &build_dd_tile_blob(8, 8, 1.0, 1),
        2,
        8,
        8,
        1,
        0,
        None,
        &mut o8x8,
    )
    .unwrap();
    decode(
        &build_dd_tile_blob(2, 2, 1.0, 1),
        2,
        2,
        2,
        1,
        0,
        None,
        &mut o2x2,
    )
    .unwrap();
    decode(
        &build_dd_tile_blob(8, 8, 0.2, 3),
        2,
        8,
        8,
        1,
        0,
        None,
        &mut o8x8,
    )
    .unwrap();
    decode(
        &build_dd_tile_blob(8, 8, 0.2, 1),
        2,
        8,
        8,
        1,
        0,
        None,
        &mut o8x8,
    )
    .unwrap();
    decode(
        &build_dd_tile_blob(8, 8, 0.0, 0),
        2,
        8,
        8,
        1,
        0,
        None,
        &mut o8x8,
    )
    .unwrap();

    // Truncated 8x8 interior n_depth=2, 3, 4 raw block errors (L5543, L5751, L5768, L5785).
    for nd in [2usize, 3, 4] {
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 8,
            n_cols: 8,
            n_depth: nd,
            num_valid_pixel: 64,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::Short,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: true,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 20.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        for _ in 0..nd {
            b.extend_from_slice(&0i16.to_le_bytes());
        }
        for _ in 0..nd {
            b.extend_from_slice(&20i16.to_le_bytes());
        }
        b.push(0x00); // payload mode 0
        b.push(0x00); // d=0 mode 0 raw, truncated!
        b.extend_from_slice(&[0u8; 10]);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut b).unwrap();
        let mut out = vec![0i16; 64 * nd];
        assert!(decode(&b, nd, 8, 8, 1, 0, None, &mut out).is_err());
    }
}

#[test]
fn r2_final_coverage_push() {
    // 1) Exercise integer types across BOTH int_fast (mz=0, 1) and float-quant (!can_use_int_fast, mz=0.75)
    //    with 20x20 (interior 8x8 + partial edge + constant/raw tiles), n_depth=1..=5, masked/unmasked,
    //    Lerc2V4..V6, and uses_no_data=true/false so every best instantiation hits both paths.
    fn test_int_all_paths<T>(nd_marker: f64, base_off: i32, step: i32)
    where
        T: Copy + PartialEq + core::fmt::Debug + lerc_rs::LercSample + 'static,
    {
        let nc = 20usize;
        let nr = 20usize;
        let npx = nc * nr;
        let mut mask = vec![1u8; npx];
        // Block (0,0) constant or masked; block (1,1) all-zero mask; partial edge mixed mask
        for r in 8..16 {
            for c in 8..16 {
                mask[r * nc + c] = 0;
            }
        }
        for r in 16..20 {
            for c in 0..20 {
                mask[r * nc + c] = u8::from((r + c) % 3 != 0);
            }
        }
        let versions = [
            CodecVersion::Lerc2V4,
            CodecVersion::Lerc2V5,
            CodecVersion::Lerc2V6,
        ];
        for nd in [1usize, 2, 3, 4, 5] {
            let mut data = vec![T::from_f64(0.0); nd * npx];
            for r in 0..nr {
                for c in 0..nc {
                    let px = r * nc + c;
                    for d in 0..nd {
                        // Tile (0,0) constant = base_off; rest varied for quant/LUT/raw
                        let v = if r < 8 && c < 8 {
                            base_off + (d as i32) * 3
                        } else {
                            base_off + (((r * 13 + c * 7 + d * 11) % 60) as i32 * step)
                        };
                        data[px * nd + d] = T::from_f64(f64::from(v));
                    }
                }
            }
            for &ver in &versions {
                for &mz in &[0.0f64, 1.0, 0.75] {
                    for use_mask in [false, true] {
                        let m_opt = if use_mask {
                            Some(mask.as_slice())
                        } else {
                            None
                        };
                        let nm = usize::from(use_mask);
                        let blob = encode(&data, nd, nc, nr, 1, nm, m_opt, mz, ver).unwrap();
                        let mut out = vec![T::from_f64(0.0); nd * npx];
                        let mut out_m = vec![0u8; npx];
                        decode(
                            &blob,
                            nd,
                            nc,
                            nr,
                            1,
                            nm,
                            if use_mask { Some(&mut out_m[..]) } else { None },
                            &mut out,
                        )
                        .unwrap();
                        if use_mask {
                            assert_eq!(out_m, mask);
                        }
                        let tol = if T::DATA_TYPE.is_integer() && mz == 0.75 {
                            0.5
                        } else {
                            mz
                        };
                        for (px, &mv) in out_m.iter().enumerate() {
                            let _ = mv;
                            if !use_mask || mask[px] != 0 {
                                for d in 0..nd {
                                    let idx = px * nd + d;
                                    let diff = (out[idx].to_f64() - data[idx].to_f64()).abs();
                                    assert!(diff <= tol + 1e-6, "diff={diff} tol={tol} idx={idx}");
                                }
                            }
                        }
                    }
                }
            }
            // encode_4d / decode_4d with uses_no_data=true on mz=0.75 (!int_fast + uses_no_data) and mz=1.0
            let mut data_nd = data.clone();
            // Inject noData in partial tile & interior tile
            data_nd[(2 * nc + 2) * nd] = T::from_f64(nd_marker);
            data_nd[(18 * nc + 18) * nd] = T::from_f64(nd_marker);
            if nd > 1 {
                // Make slice 1 on pixel 0 noData too
                data_nd[1] = T::from_f64(nd_marker);
            }
            for &mz in &[0.75f64, 1.0] {
                let blob4 = encode_4d(
                    &data_nd,
                    nd,
                    nc,
                    nr,
                    1,
                    0,
                    None,
                    mz,
                    CodecVersion::Lerc2V6,
                    &[true],
                    &[nd_marker],
                )
                .unwrap();
                let mut out = vec![T::from_f64(0.0); nd * npx];
                let mut out_m = vec![0u8; npx];
                let mut u = [false; 1];
                let mut ndv = [0.0f64; 1];
                decode_4d(
                    &blob4,
                    nd,
                    nc,
                    nr,
                    1,
                    1,
                    Some(&mut out_m),
                    &mut out,
                    &mut u,
                    &mut ndv,
                )
                .unwrap();
                if nd > 1 {
                    assert_eq!(u, [true]);
                    assert_eq!(ndv, [nd_marker]);
                } else {
                    assert_eq!(u, [false]);
                    assert_eq!(ndv, [0.0]);
                }
                let tol = if mz == 0.75 { 0.5 } else { mz };
                for (px, &mv) in out_m.iter().enumerate() {
                    if mv != 0 {
                        for d in 0..nd {
                            let idx = px * nd + d;
                            if data_nd[idx].to_f64() == nd_marker {
                                assert_eq!(out[idx], T::from_f64(nd_marker));
                            } else {
                                let diff = (out[idx].to_f64() - data_nd[idx].to_f64()).abs();
                                assert!(diff <= tol + 1e-6, "4d diff={diff} tol={tol}");
                            }
                        }
                    }
                }
            }
        }
    }

    test_int_all_paths::<u16>(65000.0, 100, 13);
    test_int_all_paths::<i16>(30000.0, -500, 17);
    test_int_all_paths::<i8>(120.0, -60, 2);
    test_int_all_paths::<u8>(250.0, 10, 3);
    test_int_all_paths::<i32>(1_000_000.0, -5000, 997);

    // 2) u32 depth-diff (n_depth = 2, 3, 4, 5) to exercise u32::to_i64_sample!
    for nd in [2usize, 3, 4, 5] {
        let mut u32_data = vec![0u32; nd * 16 * 16];
        for px in 0..256 {
            for d in 0..nd {
                u32_data[px * nd + d] = 1000 + ((px * 5) as u32) + (d as u32) * 3;
            }
        }
        for &ver in &[CodecVersion::Lerc2V5, CodecVersion::Lerc2V6] {
            let b = encode(&u32_data, nd, 16, 16, 1, 0, None, 0.0, ver).unwrap();
            let mut out = vec![0u32; u32_data.len()];
            decode(&b, nd, 16, 16, 1, 0, None, &mut out).unwrap();
            assert_eq!(out, u32_data);
        }
    }

    // 3) Same-width signed<->unsigned cross-type int_fast decodes (hits L676, L822, L885, L948)
    {
        for &nd in &[1usize, 2] {
            let n = nd * 256;
            let src_i8: Vec<i8> = (0..n).map(|i| ((i * 7) % 100) as i8 - 20).collect();
            let src_i16: Vec<i16> = (0..n).map(|i| ((i * 7) % 100) as i16 - 20).collect();
            let src_u32: Vec<u32> = (0..n).map(|i| ((i * 7) % 100) as u32).collect();
            let src_i32: Vec<i32> = (0..n).map(|i| ((i * 7) % 100) as i32 - 20).collect();
            for &mz in &[0.0f64, 1.0] {
                let b_i8 =
                    encode(&src_i8, nd, 16, 16, 1, 0, None, mz, CodecVersion::Lerc2V5).unwrap();
                let mut o_u8 = vec![0u8; n];
                decode(&b_i8, nd, 16, 16, 1, 0, None, &mut o_u8).unwrap();
                for (&g, &e) in o_u8.iter().zip(src_i8.iter()) {
                    assert!((f64::from(g as i8) - f64::from(e)).abs() <= mz);
                }

                let b_i16 =
                    encode(&src_i16, nd, 16, 16, 1, 0, None, mz, CodecVersion::Lerc2V5).unwrap();
                let mut o_u16 = vec![0u16; n];
                decode(&b_i16, nd, 16, 16, 1, 0, None, &mut o_u16).unwrap();
                for (k, (&g, &e)) in o_u16.iter().zip(src_i16.iter()).enumerate() {
                    if nd == 2 && mz == 0.0 && (k & 1) == 1 && src_i16[k - 1] < 0 {
                        // Upstream libLerc depth-diff adds unsigned prev (655xx) + diff and clamps to zMax (79).
                        assert_eq!(g, 79);
                    } else {
                        assert!((f64::from(g as i16) - f64::from(e)).abs() <= mz);
                    }
                }

                let b_u32 =
                    encode(&src_u32, nd, 16, 16, 1, 0, None, mz, CodecVersion::Lerc2V5).unwrap();
                let mut o_i32 = vec![0i32; n];
                decode(&b_u32, nd, 16, 16, 1, 0, None, &mut o_i32).unwrap();
                for (&g, &e) in o_i32.iter().zip(src_u32.iter()) {
                    assert!((f64::from(g as u32) - f64::from(e)).abs() <= mz);
                }

                let b_i32 =
                    encode(&src_i32, nd, 16, 16, 1, 0, None, mz, CodecVersion::Lerc2V5).unwrap();
                let mut o_u32 = vec![0u32; n];
                decode(&b_i32, nd, 16, 16, 1, 0, None, &mut o_u32).unwrap();
                for (k, (&g, &e)) in o_u32.iter().zip(src_i32.iter()).enumerate() {
                    if nd == 2 && mz == 0.0 && (k & 1) == 1 && src_i32[k - 1] < 0 {
                        assert_eq!(g, 79);
                    } else {
                        assert!((f64::from(g as i32) - f64::from(e)).abs() <= mz);
                    }
                }
            }
        }
    }

    // 4) Crafted u16 n_depth=5 truncated offset block (hits L5942 in u16 decode_tiles_typed)
    {
        let h = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 8,
            n_cols: 8,
            n_depth: 5,
            num_valid_pixel: 64,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::UShort,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: true,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 20.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        let mut b = Vec::new();
        h.write(&mut b).unwrap();
        for _ in 0..5 {
            b.extend_from_slice(&0u16.to_le_bytes());
        }
        for _ in 0..5 {
            b.extend_from_slice(&20u16.to_le_bytes());
        }
        b.push(0x00); // payload mode 0
        b.push(0x41); // otype=2 (4B offset), mode=1, truncated immediately -> L5942!
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut b).unwrap();
        let mut out = vec![0u16; 64 * 5];
        assert!(decode(&b, 5, 8, 8, 1, 0, None, &mut out).is_err());
    }

    // 5) Crafted u16 8x8 !int_fast with zmax clamp triggered (no_zmax_clamp = false)
    {
        let orig: Vec<u16> = (0..64).map(|i| ((i % 4) * 3) as u16).collect();
        let b = encode(&orig, 1, 8, 8, 1, 0, None, 0.75, CodecVersion::Lerc2V4).unwrap();
        let mut out = vec![0u16; 64];
        decode(&b, 1, 8, 8, 1, 0, None, &mut out).unwrap();
        // Force z_max below offset + max_q*scale to hit !no_zmax_clamp in decode_tile_quants_flat
        let mut h = Lerc2Header::parse(&b, false).unwrap();
        h.z_max = 5.0;
        let mut patched = Vec::new();
        h.write(&mut patched).unwrap();
        let hl = Lerc2Header::header_len(CodecVersion::Lerc2V4);
        patched.extend_from_slice(&b[hl..]);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut patched).unwrap();
        decode(&patched, 1, 8, 8, 1, 0, None, &mut out).unwrap();
        assert!(out.iter().all(|&v| v <= 5));
    }

    // 6) f64 zmax_to_i64 (+/- > 4_294_967_296.0), ok=false in encode_one_block_typed, scan_1d_f64_slice fallback
    {
        let big_pos: Vec<f64> = (0..64).map(|i| 5_000_000_000.0 + (i % 7) as f64).collect();
        let bp = encode(&big_pos, 1, 8, 8, 1, 0, None, 0.5, CodecVersion::Lerc2V6).unwrap();
        let mut out_pos = vec![0.0f64; 64];
        decode(&bp, 1, 8, 8, 1, 0, None, &mut out_pos).unwrap();
        for (&g, &e) in out_pos.iter().zip(big_pos.iter()) {
            assert!((g - e).abs() <= 0.5 + 1e-6);
        }

        let big_neg: Vec<f64> = (0..64).map(|i| -5_000_000_000.0 + (i % 7) as f64).collect();
        let bn = encode(&big_neg, 1, 8, 8, 1, 0, None, 0.5, CodecVersion::Lerc2V6).unwrap();
        let mut out_neg = vec![0.0f64; 64];
        decode(&bn, 1, 8, 8, 1, 0, None, &mut out_neg).unwrap();
        for (&g, &e) in out_neg.iter().zip(big_neg.iter()) {
            assert!((g - e).abs() <= 0.5 + 1e-6);
        }

        // Span = 1.5e9 < 2^31, max_z_error = 0.25 -> scale = 0.5, q = 3e9 > 0x7FFF_FFFF -> ok=false in encode_one_block_typed
        let mut blk_ovf: Vec<f64> = (0..256).map(|i| (i % 5) as f64).collect();
        blk_ovf[0] = 0.0;
        blk_ovf[1] = 1_500_000_000.0;
        let bo = encode(&blk_ovf, 1, 16, 16, 1, 0, None, 0.25, CodecVersion::Lerc2V5).unwrap();
        let mut out_bo = vec![0.0f64; 256];
        decode(&bo, 1, 16, 16, 1, 0, None, &mut out_bo).unwrap();
        for (&g, &e) in out_bo.iter().zip(blk_ovf.iter()) {
            assert!((g - e).abs() <= 0.25 + 1e-6);
        }

        // scan_1d_f64_slice fallback: encode_4d f64 n_depth=1 with uses_no_data=true, mask=None & Some
        let f64_clean = vec![1.0f64; 256];
        let mut f64_nd = vec![1.0f64; 256];
        f64_nd[5] = -999.0;
        f64_nd[9] = f64::NAN;
        let f64_m: Vec<u8> = (0..256).map(|i| u8::from(i % 4 != 0)).collect();
        let b4a = encode_4d(
            &f64_clean,
            1,
            16,
            16,
            1,
            0,
            None,
            0.1,
            CodecVersion::Lerc2V6,
            &[true],
            &[-999.0],
        )
        .unwrap();
        let b4b = encode_4d(
            &f64_nd,
            1,
            16,
            16,
            1,
            1,
            Some(&f64_m),
            0.1,
            CodecVersion::Lerc2V6,
            &[true],
            &[-999.0],
        )
        .unwrap();
        for b in [&b4a, &b4b] {
            let mut out = vec![0.0f64; 256];
            let mut u = [false; 1];
            let mut ndv = [0.0f64; 1];
            let mut out_m = vec![0u8; 256];
            decode_4d(
                b,
                1,
                16,
                16,
                1,
                usize::from(b == &b4b),
                if b == &b4b {
                    Some(&mut out_m[..])
                } else {
                    None
                },
                &mut out,
                &mut u,
                &mut ndv,
            )
            .unwrap();
        }
    }

    // 7) can_8bit_beat_const_depth masked all-zero block byte_limit early-exit + V4 (!try_diff)
    {
        let nc = 32usize;
        let nr = 32usize;
        let npx = nc * nr;
        let mut mask = vec![1u8; npx];
        // Bottom half noisy? Put top blocks noisy so lb approaches byte_limit, then bottom all-zero mask blocks!
        for v in &mut mask[..24 * nc] {
            *v = 1;
        }
        for v in &mut mask[24 * nc..] {
            *v = 0;
        }
        // Keep a few non-zero mask tiles random & tiny data at end, also test multiple noise sizes
        let mut noisy = vec![0u8; 2 * npx];
        let mut x = 0x1234_5678u32;
        for slot in &mut noisy {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *slot = (x >> 24) as u8;
        }
        let b_v5 = encode(
            &noisy,
            2,
            nc,
            nr,
            1,
            1,
            Some(&mask),
            0.0,
            CodecVersion::Lerc2V5,
        )
        .unwrap();
        let b_v4 = encode(
            &noisy,
            2,
            nc,
            nr,
            1,
            1,
            Some(&mask),
            0.0,
            CodecVersion::Lerc2V4,
        )
        .unwrap();
        for b in [&b_v5, &b_v4] {
            let mut out = vec![0u8; 2 * npx];
            let mut om = vec![0u8; npx];
            decode(b, 2, nc, nr, 1, 1, Some(&mut om), &mut out).unwrap();
        }
    }

    // 7b) u16 20x20 n_depth=1 & i16 16x16 n_depth=2 with patched max_z_error=0.75 (int_scale_i=None)
    //     plus f32 blk_ovf (ok=false in encode_one_block_typed)
    {
        // u16 20x20 n_depth=1 unmasked & masked -> hits decode_tiles_typed float paths on u16 (5887..5947)
        let u16_20: Vec<u16> = (0..400).map(|i| ((i * 11) % 50) as u16).collect();
        let u16_m: Vec<u8> = (0..400)
            .map(|i| u8::from(!(i / 20 >= 16 && i % 20 >= 16 && i % 2 == 0)))
            .collect();
        for use_m in [false, true] {
            let b = encode(
                &u16_20,
                1,
                20,
                20,
                1,
                usize::from(use_m),
                if use_m { Some(&u16_m[..]) } else { None },
                1.0,
                CodecVersion::Lerc2V4,
            )
            .unwrap();
            let mut h = Lerc2Header::parse(&b, false).unwrap();
            h.max_z_error = 0.75; // scale = 1.5 -> int_scale_i = None!
            let mut patched = Vec::new();
            h.write(&mut patched).unwrap();
            let hl = Lerc2Header::header_len(CodecVersion::Lerc2V4);
            patched.extend_from_slice(&b[hl..]);
            Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut patched).unwrap();
            let mut out = vec![0u16; 400];
            let mut om = vec![0u8; 400];
            decode(
                &patched,
                1,
                20,
                20,
                1,
                usize::from(use_m),
                if use_m { Some(&mut om[..]) } else { None },
                &mut out,
            )
            .unwrap();
        }

        // i16 16x16 n_depth=2 with uses_no_data=true + patched max_z_error=0.75 -> hits decode_interior_nd float/dd paths (5539..5636)
        let mut i16_d2 = vec![0i16; 2 * 256];
        for px in 0..256 {
            let r = px / 16;
            let c = px % 16;
            let base = ((r * 7 + c * 5) % 40) as i16;
            i16_d2[px * 2] = base;
            // Block (0,0): d=1 == d=0 (diff mode=2); Block (0,1): d=1 = d=0 + 3 (diff mode=3);
            // Row >= 8: d=1 small quant diff from d=0 (diff mode=1)
            i16_d2[px * 2 + 1] = if r < 8 && c < 8 {
                base
            } else if r < 8 {
                base + 3
            } else {
                base + ((r + c) % 5) as i16
            };
        }
        let b_i16_d2 = encode(&i16_d2, 2, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V5).unwrap();
        let mut h2 = Lerc2Header::parse(&b_i16_d2, false).unwrap();
        h2.max_z_error = 0.75; // int_scale_i = None -> hits 5583..5590 & 5629..5636 in decode_interior_nd<i16, 2>
        let mut p2 = Vec::new();
        h2.write(&mut p2).unwrap();
        let hl5 = Lerc2Header::header_len(CodecVersion::Lerc2V5);
        p2.extend_from_slice(&b_i16_d2[hl5..]);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut p2).unwrap();
        let mut o2 = vec![0i16; 512];
        decode(&p2, 2, 16, 16, 1, 0, None, &mut o2).unwrap();

        // Also encode u16_d5 pattern with mz=0.0 and patch max_z_error=1.0 (scale_i=2, is_depth_diff=true -> L6023..6027)
        let u16_d5_dd: Vec<u16> = (0..5 * 256)
            .map(|k| {
                let px = k / 5;
                let d = k % 5;
                ((px * 5) % 40) as u16 + (d as u16) * 2 + ((px + d) % 4) as u16
            })
            .collect();
        let b5_dd = encode(
            &u16_d5_dd,
            5,
            16,
            16,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V5,
        )
        .unwrap();
        let mut h5 = Lerc2Header::parse(&b5_dd, false).unwrap();
        h5.max_z_error = 1.0;
        let mut p5 = Vec::new();
        h5.write(&mut p5).unwrap();
        p5.extend_from_slice(&b5_dd[hl5..]);
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V5, &mut p5).unwrap();
        let mut o5_dd = vec![0u16; u16_d5_dd.len()];
        decode(&p5, 5, 16, 16, 1, 0, None, &mut o5_dd).unwrap();

        // Also i16 D=2 with is_depth_diff=false (Lerc2V4) + uses_no_data=true (Lerc2V6)
        let mut i16_d2_nd = i16_d2.clone();
        i16_d2_nd[1] = -30000; // per-depth noData at px=0, d=1
        let b_v6_nd = encode_4d(
            &i16_d2_nd,
            2,
            16,
            16,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6,
            &[true],
            &[-30000.0],
        )
        .unwrap();
        let mut om2 = vec![0u8; 256];
        let mut u2 = [false; 1];
        let mut ndv2 = [0.0f64; 1];
        decode_4d(
            &b_v6_nd,
            2,
            16,
            16,
            1,
            1,
            Some(&mut om2),
            &mut o2,
            &mut u2,
            &mut ndv2,
        )
        .unwrap();

        // f32 blk_ovf (ok=false in encode_one_block_typed<f32>)
        let mut f32_ovf: Vec<f32> = (0..256).map(|i| (i % 5) as f32).collect();
        f32_ovf[1] = 1_500_000_000.0;
        let bf = encode(&f32_ovf, 1, 16, 16, 1, 0, None, 0.25, CodecVersion::Lerc2V5).unwrap();
        let mut of = vec![0.0f32; 256];
        decode(&bf, 1, 16, 16, 1, 0, None, &mut of).unwrap();
    }

    // 8) f32 int_fast + !int_fast (mz=0.5, 1.0, 0.1, patched z_max -> !no_clamp, masked & unmasked)
    //    across 20x20 so f32 best inst hits BOTH branches in decode_tile_quants_flat,
    //    decode_interior_1d_quants, and decode_partial_scatter_typed (136 regions)!
    {
        let nc = 20usize;
        let nr = 20usize;
        let npx = nc * nr;
        let mut f32_vals = vec![0.0f32; npx];
        for r in 0..nr {
            for c in 0..nc {
                let px = r * nc + c;
                f32_vals[px] = if r < 8 && c < 8 {
                    10.0
                } else {
                    ((r * 7 + c * 5) % 30) as f32
                };
            }
        }
        let f32_mask: Vec<u8> = (0..npx)
            .map(|px| u8::from(!(px / nc >= 16 && px % nc >= 16 && (px % 2 == 0))))
            .collect();
        for &ver in &[CodecVersion::Lerc2V4, CodecVersion::Lerc2V5] {
            for &mz in &[0.5f64, 1.0, 0.1] {
                for use_m in [false, true] {
                    let b = encode(
                        &f32_vals,
                        1,
                        nc,
                        nr,
                        1,
                        usize::from(use_m),
                        if use_m { Some(&f32_mask[..]) } else { None },
                        mz,
                        ver,
                    )
                    .unwrap();
                    let mut out = vec![0.0f32; npx];
                    let mut om = vec![0u8; npx];
                    decode(
                        &b,
                        1,
                        nc,
                        nr,
                        1,
                        usize::from(use_m),
                        if use_m { Some(&mut om[..]) } else { None },
                        &mut out,
                    )
                    .unwrap();

                    // Also patch z_max below offset + max_q*scale to trigger clamp paths (!no_clamp / !no_zmax_clamp)
                    if !use_m && ver == CodecVersion::Lerc2V4 {
                        let mut h = Lerc2Header::parse(&b, false).unwrap();
                        h.z_max = 12.0;
                        let mut patched = Vec::new();
                        h.write(&mut patched).unwrap();
                        let hl = Lerc2Header::header_len(CodecVersion::Lerc2V4);
                        patched.extend_from_slice(&b[hl..]);
                        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut patched)
                            .unwrap();
                        decode(&patched, 1, nc, nr, 1, 0, None, &mut out).unwrap();
                    }
                }
            }
        }
        // f32 uses_no_data=true on int_fast (mz=0.5) & !int_fast (mz=0.1) via encode_4d
        let mut f32_nd = f32_vals.clone();
        f32_nd[1] = -99.0;
        f32_nd[18 * nc + 18] = -99.0;
        for &mz in &[0.5f64, 0.1] {
            let b = encode_4d(
                &f32_nd,
                1,
                nc,
                nr,
                1,
                0,
                None,
                mz,
                CodecVersion::Lerc2V6,
                &[true],
                &[-99.0],
            )
            .unwrap();
            let mut out = vec![0.0f32; npx];
            let mut om = vec![0u8; npx];
            let mut u = [false; 1];
            let mut ndv = [0.0f64; 1];
            decode_4d(
                &b,
                1,
                nc,
                nr,
                1,
                1,
                Some(&mut om),
                &mut out,
                &mut u,
                &mut ndv,
            )
            .unwrap();
        }
    }

    // 9) f64 encode_4d n_depth=2 with per-depth noData (scan_1d_f64_slice fallback L2276-2277)
    {
        let mut f64_d2 = vec![5.0f64; 2 * 16 * 16];
        for px in 0..256 {
            f64_d2[px * 2] = (px % 17) as f64 + 0.25;
            f64_d2[px * 2 + 1] = if px % 5 == 0 {
                -999.0
            } else {
                (px % 11) as f64
            };
        }
        let b = encode_4d(
            &f64_d2,
            2,
            16,
            16,
            1,
            0,
            None,
            0.1,
            CodecVersion::Lerc2V6,
            &[true],
            &[-999.0],
        )
        .unwrap();
        let mut out = vec![0.0f64; f64_d2.len()];
        let mut om = vec![0u8; 256];
        let mut u = [false; 1];
        let mut ndv = [0.0f64; 1];
        decode_4d(
            &b,
            2,
            16,
            16,
            1,
            1,
            Some(&mut om),
            &mut out,
            &mut u,
            &mut ndv,
        )
        .unwrap();
    }

    // 10) Trigger huffman limit_code_lengths via FastByteHuffman::from_counts (max_len > 32 on 35 Fibonacci symbols)
    {
        // fib(0..35) sum = fib(36) - 1 = 14_930_351 -> depth 34 > MAX_CODE_LEN (32)
        // byte_limit=1000 hits FastByteHuffman::from_counts + limit_code_lengths and exits before body encode!
        let mut fibs = [1usize; 35];
        for i in 2..35 {
            fibs[i] = fibs[i - 1] + fibs[i - 2];
        }
        let total_needed: usize = fibs.iter().sum();
        let nc = 4096usize;
        let nr = total_needed.div_ceil(nc);
        let mut huff_src = vec![34u8; nc * nr];
        let mut pos = 0usize;
        for (sym, &cnt) in fibs.iter().enumerate() {
            huff_src[pos..pos + cnt].fill(sym as u8);
            pos += cnt;
        }
        let huff_res = try_encode_huffman_u8(
            &huff_src,
            nc,
            nr,
            1,
            None,
            CodecVersion::Lerc2V4,
            1000,
            false,
        )
        .unwrap();
        assert!(huff_res.is_none());
    }

    // 11) scan_1d_f64_slice fallback with NaN (L2276-2277) + i32 zmax_to_i64 (+/- > 2^53)
    {
        let mut f64_nan = vec![1.0f64; 16];
        f64_nan[5] = f64::NAN;
        let b = encode(&f64_nan, 1, 4, 4, 1, 0, None, 0.1, CodecVersion::Lerc2V6).unwrap();
        let mut out = vec![0.0f64; 16];
        let mut om = vec![0u8; 16];
        decode(&b, 1, 4, 4, 1, 1, Some(&mut om), &mut out).unwrap();

        let i32_small: Vec<i32> = (0..64).map(|i| i % 7).collect();
        let bi = encode(&i32_small, 1, 8, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
        let hl = Lerc2Header::header_len(CodecVersion::Lerc2V4);
        for &(zmin, zmax) in &[
            (0.0, 1e16),
            (-2e16, -1e16),
            (0.0, 5_000_000_000.0),
            (-6_000_000_000.0, -5_000_000_000.0),
        ] {
            let mut h = Lerc2Header::parse(&bi, false).unwrap();
            h.z_min = zmin;
            h.z_max = zmax;
            let mut patched = Vec::new();
            h.write(&mut patched).unwrap();
            patched.extend_from_slice(&bi[hl..]);
            Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V4, &mut patched).unwrap();
            let mut o_i32 = vec![0i32; 64];
            decode(&patched, 1, 8, 8, 1, 0, None, &mut o_i32).unwrap();
            if zmax > 0.0 {
                assert_eq!(o_i32, i32_small);
            } else {
                assert!(o_i32.iter().all(|&v| v == i32::MIN));
            }
        }
    }

    // 12) u16 decode_tiles_typed & i16 decode_interior_nd remaining branches & truncations
    {
        // u16 interior all-zero tile mode=2 (L5817-5820)
        let mut u16_z = vec![0u16; 16 * 16];
        for r in 8..16 {
            for c in 0..16 {
                u16_z[r * 16 + c] = (r * 3 + c) as u16;
            }
        }
        let bz = encode(&u16_z, 1, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
        let mut oz = vec![0u16; 256];
        decode(&bz, 1, 16, 16, 1, 0, None, &mut oz).unwrap();
        assert_eq!(oz, u16_z);

        // u16 n_depth=5 encode_4d with uses_no_data=true + depth-diff mode 2/3/1/0 (L5896-5974)
        let mut u16_d5 = vec![0u16; 5 * 16 * 16];
        for px in 0..256 {
            let base = ((px * 5) % 40) as u16;
            u16_d5[px * 5] = base; // d=0
            u16_d5[px * 5 + 1] = base; // d=1 == d=0 -> diff mode=2!
            u16_d5[px * 5 + 2] = base + 3; // d=2 const offset +3 -> diff mode=3!
            u16_d5[px * 5 + 3] = base + 3 + (px % 5) as u16; // d=3 quant diff mode=1!
            u16_d5[px * 5 + 4] = if px == 0 { 65000 } else { (px * 251) as u16 }; // d=4 noData + raw
        }
        let b5 = encode_4d(
            &u16_d5,
            5,
            16,
            16,
            1,
            0,
            None,
            0.0,
            CodecVersion::Lerc2V6,
            &[true],
            &[65000.0],
        )
        .unwrap();
        let mut o5 = vec![0u16; u16_d5.len()];
        let mut om5 = vec![0u8; 256];
        let mut u5 = [false; 1];
        let mut nd5 = [0.0f64; 1];
        decode_4d(
            &b5,
            5,
            16,
            16,
            1,
            1,
            Some(&mut om5),
            &mut o5,
            &mut u5,
            &mut nd5,
        )
        .unwrap();

        // u16 truncated tile blocks across n_depth=1..=5 & mode 0/1/3 + i16 D=2 truncations
        let mut h = Lerc2Header {
            version: CodecVersion::Lerc2V5,
            checksum: 0,
            n_rows: 16,
            n_cols: 16,
            n_depth: 1,
            num_valid_pixel: 256,
            micro_block_size: 8,
            blob_size: 0,
            data_type: DataType::UShort,
            n_remaining_bands: 0,
            uses_no_data: false,
            is_int: true,
            max_z_error: 0.0,
            z_min: 0.0,
            z_max: 100.0,
            no_data_val: 0.0,
            no_data_val_orig: 0.0,
            num_bytes_mask: 0,
            mask_offset: Lerc2Header::header_len(CodecVersion::Lerc2V5),
        };
        let make_u16_blob = |hdr: &Lerc2Header, payload: &[u8]| -> Vec<u8> {
            let mut b = Vec::new();
            hdr.write(&mut b).unwrap();
            for _ in 0..hdr.n_depth {
                b.extend_from_slice(&0u16.to_le_bytes());
            }
            for _ in 0..hdr.n_depth {
                b.extend_from_slice(&100u16.to_le_bytes());
            }
            b.push(0x00);
            b.extend_from_slice(payload);
            Lerc2Header::patch_size_and_checksum(hdr.version, &mut b).unwrap();
            b
        };
        // L5795 (truncated block hdr), L5824 (mode 3 trunc offset), L5834 (mode 0 trunc raw),
        // L5850 (mode 1 interior trunc offset), L5887 (mode 1 interior trunc bitstuff)
        for pay in [
            &[][..],
            &[0x43][..],
            &[0x00, 1, 2][..],
            &[0x41][..],
            &[0xC1, 0x00, 0x05][..],
        ] {
            let b = make_u16_blob(&h, pay);
            let mut o = vec![0u16; 256];
            assert!(decode(&b, 1, 16, 16, 1, 0, None, &mut o).is_err());
        }
        // L5921, L5923 (partial 12x12 block truncated offset & bitstuff)
        h.n_rows = 12;
        h.n_cols = 12;
        h.num_valid_pixel = 144;
        for pay in [
            &[0x02, 0x41][..], // block (0,0) constant 0 (mode=2), block (0,1) mode=1 trunc offset
            &[0x02, 0xC1, 0x00, 0x05][..], // block (0,1) mode=1 1B offset + trunc bitstuff -> L5923
        ] {
            let b = make_u16_blob(&h, pay);
            let mut o = vec![0u16; 144];
            assert!(decode(&b, 1, 12, 12, 1, 0, None, &mut o).is_err());
        }
        // L5752, L5769, L5786 (u16 interior n_depth=2,3,4 truncated) + L5927 (n_depth=5 trunc raw)
        h.n_rows = 16;
        h.n_cols = 16;
        h.num_valid_pixel = 256;
        for nd in [2usize, 3, 4, 5] {
            h.n_depth = nd;
            let b = make_u16_blob(&h, &[0x00, 1, 2]);
            let mut o = vec![0u16; 256 * nd];
            assert!(decode(&b, nd, 16, 16, 1, 0, None, &mut o).is_err());
        }
        // i16 D=2 interior truncated header/mode=3/mode=1 (L5504, L5519, L5561, L5563)
        h.data_type = DataType::Short;
        h.n_depth = 2;
        for pay in [&[][..], &[0x43][..], &[0x41][..], &[0xC1, 0x00, 0x05][..]] {
            let b = make_u16_blob(&h, pay);
            let mut o = vec![0i16; 256 * 2];
            assert!(decode(&b, 2, 16, 16, 1, 0, None, &mut o).is_err());
        }
    }
}

#[test]
fn r3_safety_conformance_and_bitstuffer_regressions() {
    // 1. SAFE-S1T07-R3-001: n_masks == 0 ignores valid_bytes_out across all 8 decode/decompress
    //    entrypoints on both LERC1 and LERC2 (1-band + 2-band) blobs with Some(&mut []).
    let lerc1_data: Vec<f32> = (0..16).map(|i| 10.0 + i as f32).collect();
    let lerc1_blob = encode_lerc1(&lerc1_data, 4, 4, None, 0.01).unwrap();
    let lerc2_data: Vec<u16> = (0..16).map(|i| 100 + i as u16 * 3).collect();
    let lerc2_1b = encode(&lerc2_data, 1, 4, 4, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let lerc2_2b_in: Vec<u16> = (0..32).map(|i| 50 + i as u16 * 5).collect();
    let lerc2_2b = encode(
        &lerc2_2b_in,
        1,
        4,
        4,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();

    for (blob, exp, nb) in [
        (
            lerc1_blob.as_slice(),
            lerc1_data.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            1usize,
        ),
        (
            lerc2_1b.as_slice(),
            lerc2_data.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            1usize,
        ),
        (
            lerc2_2b.as_slice(),
            lerc2_2b_in
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
            2usize,
        ),
    ] {
        let total = 16 * nb;
        let is_lerc1 = blob == lerc1_blob.as_slice();
        if is_lerc1 {
            let mut out_f32 = vec![0.0f32; total];
            decode(blob, 1, 4, 4, nb, 0, Some(&mut []), &mut out_f32).unwrap();
            for (g, e) in out_f32.iter().zip(exp.iter()) {
                assert!((f64::from(*g) - e).abs() <= 0.01);
            }
        } else {
            let mut out_u16 = vec![0u16; total];
            decode(blob, 1, 4, 4, nb, 0, Some(&mut []), &mut out_u16).unwrap();
            for (g, e) in out_u16.iter().zip(exp.iter()) {
                assert!((f64::from(*g) - e).abs() <= 0.01);
            }
        }

        let mut uses_nd = vec![true; nb];
        let mut nd_vals = vec![1.0; nb];
        let mut scratch_m = [0x5Au8; 4];
        if is_lerc1 {
            let mut out_f32 = vec![0.0f32; total];
            decode_4d(
                blob,
                1,
                4,
                4,
                nb,
                0,
                Some(&mut scratch_m),
                &mut out_f32,
                &mut uses_nd,
                &mut nd_vals,
            )
            .unwrap();
            for (g, e) in out_f32.iter().zip(exp.iter()) {
                assert!((f64::from(*g) - e).abs() <= 0.01);
            }
        } else {
            let mut out_u16 = vec![0u16; total];
            decode_4d(
                blob,
                1,
                4,
                4,
                nb,
                0,
                Some(&mut scratch_m),
                &mut out_u16,
                &mut uses_nd,
                &mut nd_vals,
            )
            .unwrap();
            for (g, e) in out_u16.iter().zip(exp.iter()) {
                assert!((f64::from(*g) - e).abs() <= 0.01);
            }
        }
        assert_eq!(scratch_m, [0x5Au8; 4]);
        assert!(uses_nd.iter().all(|&u| !u));

        let mut out_f64 = vec![0.0f64; total];
        decode_to_f64(blob, 1, 4, 4, nb, 0, Some(&mut []), &mut out_f64).unwrap();
        for (g, e) in out_f64.iter().zip(exp.iter()) {
            assert!((g - e).abs() <= 0.01);
        }

        out_f64.fill(0.0);
        decode_to_f64_4d(
            blob,
            1,
            4,
            4,
            nb,
            0,
            Some(&mut []),
            &mut out_f64,
            &mut uses_nd,
            &mut nd_vals,
        )
        .unwrap();

        for add in [
            AddCompression::None,
            AddCompression::Deflate,
            AddCompression::Zstd,
        ] {
            let comp = if blob == lerc1_blob.as_slice() {
                compress_additional(blob, add, None).unwrap()
            } else if nb == 1 {
                compress_tiff_lerc(
                    &lerc2_data,
                    1,
                    4,
                    4,
                    1,
                    0,
                    None,
                    LercParameters {
                        version: CodecVersion::Lerc2V6,
                        add_compression: add,
                        compression_level: None,
                        max_z_error: 0.0,
                    },
                )
                .unwrap()
            } else {
                compress_tiff_lerc_4d(
                    &lerc2_2b_in,
                    1,
                    4,
                    4,
                    2,
                    0,
                    None,
                    LercParameters {
                        version: CodecVersion::Lerc2V6,
                        add_compression: add,
                        compression_level: None,
                        max_z_error: 0.0,
                    },
                    &[false; 2],
                    &[0.0; 2],
                )
                .unwrap()
            };
            if is_lerc1 {
                let mut d_f32 = vec![0.0f32; total];
                decompress_tiff_lerc(&comp, add, 1, 4, 4, nb, 0, Some(&mut []), &mut d_f32)
                    .unwrap();
                for (g, e) in d_f32.iter().zip(exp.iter()) {
                    assert!((f64::from(*g) - e).abs() <= 0.01);
                }
                let mut d4_f32 = vec![0.0f32; total];
                decompress_tiff_lerc_4d(
                    &comp,
                    add,
                    1,
                    4,
                    4,
                    nb,
                    0,
                    Some(&mut []),
                    &mut d4_f32,
                    &mut uses_nd,
                    &mut nd_vals,
                )
                .unwrap();
                for (g, e) in d4_f32.iter().zip(exp.iter()) {
                    assert!((f64::from(*g) - e).abs() <= 0.01);
                }
            } else {
                let mut d_u16 = vec![0u16; total];
                decompress_tiff_lerc(&comp, add, 1, 4, 4, nb, 0, Some(&mut []), &mut d_u16)
                    .unwrap();
                for (g, e) in d_u16.iter().zip(exp.iter()) {
                    assert!((f64::from(*g) - e).abs() <= 0.01);
                }
                let mut d4_u16 = vec![0u16; total];
                decompress_tiff_lerc_4d(
                    &comp,
                    add,
                    1,
                    4,
                    4,
                    nb,
                    0,
                    Some(&mut []),
                    &mut d4_u16,
                    &mut uses_nd,
                    &mut nd_vals,
                )
                .unwrap();
                for (g, e) in d4_u16.iter().zip(exp.iter()) {
                    assert!((f64::from(*g) - e).abs() <= 0.01);
                }
            }
            let mut df = vec![0.0f64; total];
            decompress_tiff_lerc_to_f64(&comp, add, 1, 4, 4, nb, 0, Some(&mut []), &mut df)
                .unwrap();
            for (g, e) in df.iter().zip(exp.iter()) {
                assert!((g - e).abs() <= 0.01);
            }
            let mut d4f = vec![0.0f64; total];
            decompress_tiff_lerc_to_f64_4d(
                &comp,
                add,
                1,
                4,
                4,
                nb,
                0,
                Some(&mut []),
                &mut d4f,
                &mut uses_nd,
                &mut nd_vals,
            )
            .unwrap();
            for (g, e) in d4f.iter().zip(exp.iter()) {
                assert!((g - e).abs() <= 0.01);
            }
        }
    }

    // 2. SAFE-S1T07-R3-003: HuffmanTable::write_to_memory parameter checks.
    let mut dummy_out = Vec::new();
    let bad_zero = HuffmanTable {
        size: 0,
        code_lengths: vec![1, 1],
        codes: vec![0, 1],
    };
    assert!(matches!(
        bad_zero.write_to_memory(BitStuffFlavor::V3Plus, &mut dummy_out),
        Err(LercError::WrongParam(_))
    ));
    let bad_len_short = HuffmanTable {
        size: 4,
        code_lengths: vec![1, 1],
        codes: vec![0, 1, 0, 0],
    };
    assert!(matches!(
        bad_len_short.write_to_memory(BitStuffFlavor::V3Plus, &mut dummy_out),
        Err(LercError::WrongParam(_))
    ));
    let bad_codes_short = HuffmanTable {
        size: 4,
        code_lengths: vec![1, 1, 0, 0],
        codes: vec![0, 1],
    };
    assert!(matches!(
        bad_codes_short.write_to_memory(BitStuffFlavor::V3Plus, &mut dummy_out),
        Err(LercError::WrongParam(_))
    ));
    let bad_code_len_64 = HuffmanTable {
        size: 2,
        code_lengths: vec![64, 1],
        codes: vec![0, 1],
    };
    assert!(matches!(
        bad_code_len_64.write_to_memory(BitStuffFlavor::V3Plus, &mut dummy_out),
        Err(LercError::WrongParam(_))
    ));

    // 3. SPEC/CONF-R3-001: LercSample::from_f64 truncation toward zero + clamped public bounds,
    //    plus LERC2 dequantization truncation, wrapping, raw block z_max clamp, and depth-diff z_max clamp.
    assert_eq!(i8::from_f64(-1.9), -1);
    assert_eq!(u8::from_f64(254.9), 254);
    assert_eq!(i16::from_f64(-3.9), -3);
    assert_eq!(u16::from_f64(19.9), 19);
    assert_eq!(i32::from_f64(-99.9), -99);
    assert_eq!(u32::from_f64(42.9), 42);
    assert_eq!(u8::from_f64(300.0), 255);
    assert_eq!(i8::from_f64(-200.0), -128);

    // Crafted u8 v6 n_depth=2 blob with negative depth-diff wrapping (U8_1309 style: -17320 -> 88).
    let u8_hex = concat!(
        "4c6572633220060000005c4da30b060000001600000002000000840000000800000065010000",
        "010000000000000000000000000000000000e03f000000000000f03f0000000000c0",
        "6f4000000000000000000000000000000000000000000301fefc00000044cf1a636e6f036578",
        "68f97aac7acca2f3cba30628868bae5a59109e7173c815bd171b4dfb3fa95fad7e37f85bbfe0",
        "7c002dc711677f78f54e7768ee71ae79cba3f3bf9f0227a0889e595921927e5fbb0bd32a2136",
        "083a99619c7245fc72a5dc83009de8fe6b6e799b174c35badb3fc94885ee4db479f251a9187f",
        "47d74d8ccd5b201484841a89706c8b6d944d814215846485e9ff86304d361115893d0944165d",
        "8405de42519d91010811a242dbd1d420a583b28172db7cea738a0866837ac31f6e8a6972cb1a",
        "3cb512d28711e5377b9366d63e4a6d4daadc48e26f77241ecf8de3bb86240f1d9a0fbd2cb059",
        "892455b2edc76e80cb91df3857d0a7a4cfd2a1"
    );
    let u8_blob: Vec<u8> = (0..u8_hex.len() / 2)
        .map(|i| u8::from_str_radix(&u8_hex[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let mut u8_out = vec![0u8; 6 * 22 * 2];
    decode(&u8_blob, 2, 22, 6, 1, 0, None, &mut u8_out).unwrap();
    assert_eq!(u8_out[16 * 2], 102);
    assert_eq!(u8_out[16 * 2 + 1], 88);

    // 4. BitStuffer v3Plus unpack coverage for all bit widths 1..=32 and lengths 1..=65.
    for nb in [1usize, 2, 4, 7, 8, 14, 15, 16, 17, 21, 28, 29, 31, 32] {
        let mask_val = if nb == 32 { u32::MAX } else { (1u32 << nb) - 1 };
        for n in [1usize, 2, 3, 4, 5, 7, 63, 64] {
            let vals: Vec<u32> = (0..n)
                .map(|i| ((i as u32).wrapping_mul(2_654_435_761) ^ 0x5555_5555) & mask_val)
                .collect();
            let mut packed = Vec::new();
            bitstuff_encode(&vals, BitStuffFlavor::V3Plus, &mut packed).unwrap();
            let (dec, used) = bitstuff_decode(&packed, BitStuffFlavor::V3Plus, Some(n), n).unwrap();
            assert_eq!(used, packed.len());
            assert_eq!(dec, vals);
        }
    }

    // 5. LERC1 streaming inspect_blob + legacy tiled Cnt + LUT BitStuffer V2 coverage.
    let tiled_lerc1 = {
        // 4x4 LERC1 with 2x2 Cnt tiles (mode 3 const & mode 1 LUT) + 2x2 Z tiles (mode 3 & mode 0 raw).
        let mut cnt_bs = Vec::new();
        bitstuff_encode(&[1u32, 0, 1, 1], BitStuffFlavor::V2, &mut cnt_bs).unwrap();
        let mut cnt_pay = vec![
            0x83, 1u8,  // tile (0,0) const=1
            0x02, // tile (0,1) zeros
            0x01,
        ];
        cnt_pay.extend_from_slice(&0.0f32.to_le_bytes());
        cnt_pay.extend_from_slice(&cnt_bs); // tile (1,0) mode=1
        cnt_pay.push(0x83);
        cnt_pay.push(1u8); // tile (1,1) const=1

        let mut z_pay = vec![
            0x83, 7u8,  // tile (0,0) 4 valid const 7.0
            0x02, // tile (0,1) 0 valid
            0x00,
        ];
        for v in [1.0f32, 2.0, 3.0] {
            z_pay.extend_from_slice(&v.to_le_bytes());
        } // tile (1,0) raw 3 valid
        let mut z_bs = Vec::new();
        // Force V2 LUT chunked path too via bitstuff_encode with repeated nonzero values
        bitstuff_encode(&[5u32, 5, 1, 5], BitStuffFlavor::V2, &mut z_bs).unwrap();
        z_pay.push(0x81);
        z_pay.push(0u8);
        z_pay.extend_from_slice(&z_bs);

        let mut b = Vec::new();
        b.extend_from_slice(b"CntZImage ");
        b.extend_from_slice(&LERC1_VERSION.to_le_bytes());
        b.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
        b.extend_from_slice(&4i32.to_le_bytes());
        b.extend_from_slice(&4i32.to_le_bytes());
        b.extend_from_slice(&0.5f64.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        b.extend_from_slice(&(cnt_pay.len() as i32).to_le_bytes());
        b.extend_from_slice(&1.0f32.to_le_bytes());
        b.extend_from_slice(&cnt_pay);
        b.extend_from_slice(&2i32.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        b.extend_from_slice(&(z_pay.len() as i32).to_le_bytes());
        b.extend_from_slice(&100.0f32.to_le_bytes());
        b.extend_from_slice(&z_pay);
        b
    };
    let info_tiled = inspect_blob(&tiled_lerc1, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(info_tiled.n_valid_pixels, 11);
    assert_eq!(info_tiled.z_min, 1.0);
    assert_eq!(info_tiled.z_max, 7.0);
    let (_h, zv, zm) = decode_lerc1(&tiled_lerc1, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(zv.len(), 16);
    assert_eq!(zm.iter().filter(|&&m| m != 0).count(), 11);
    assert!(matches!(
        inspect_blob(&tiled_lerc1, 1),
        Err(LercError::AllocationLimit { .. })
    ));
    // Tiled Cnt peak_cnt limit (max_scratch = 16, peak_cnt = 18 -> limit 17 fails at peak_cnt check).
    assert!(matches!(
        inspect_blob(&tiled_lerc1, 17),
        Err(LercError::AllocationLimit { .. })
    ));

    // 6. LERC1 streaming inspect_blob RLE peak check, empty Z with valid pixels, bad tiled Cnt length, and V2 LUT tile.
    let rle_cnt = rle_compress_mask(&[1u8; 256]);
    let mut l1_rle_noz = Vec::new();
    l1_rle_noz.extend_from_slice(LERC1_MAGIC);
    l1_rle_noz.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    l1_rle_noz.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    l1_rle_noz.extend_from_slice(&16i32.to_le_bytes());
    l1_rle_noz.extend_from_slice(&16i32.to_le_bytes());
    l1_rle_noz.extend_from_slice(&0.0f64.to_le_bytes());
    Lerc1Header::write_part_header(&mut l1_rle_noz, 0, 0, rle_cnt.len(), 1.0).unwrap();
    l1_rle_noz.extend_from_slice(&rle_cnt);
    Lerc1Header::write_part_header(&mut l1_rle_noz, 1, 1, 0, 0.0).unwrap();
    assert!(matches!(
        inspect_blob(&l1_rle_noz, 10),
        Err(LercError::AllocationLimit { .. })
    ));
    assert!(inspect_blob(&l1_rle_noz, DEFAULT_MAX_ALLOC_BYTES).is_err());
    assert!(decode_lerc1(&l1_rle_noz, DEFAULT_MAX_ALLOC_BYTES).is_err());

    let mut l1_bad_cnt_len = tiled_lerc1.clone();
    l1_bad_cnt_len.extend_from_slice(&[0u8; 4]);
    let orig_cnt_len = i32::from_le_bytes(l1_bad_cnt_len[42..46].try_into().unwrap());
    // Shorten Cnt length by adding a trailing byte to a 1x1 Cnt tile
    let mut bad_t = Vec::new();
    bad_t.extend_from_slice(&tiled_lerc1[..34]);
    let bad_c = [0x83u8, 1, 0x99];
    Lerc1Header::write_part_header(&mut bad_t, 1, 1, bad_c.len(), 1.0).unwrap();
    bad_t.extend_from_slice(&bad_c);
    Lerc1Header::write_part_header(&mut bad_t, 1, 1, 2, 0.0).unwrap();
    bad_t.extend_from_slice(&[0x83, 0]);
    assert!(inspect_blob(&bad_t, DEFAULT_MAX_ALLOC_BYTES).is_err());
    let _ = orig_cnt_len;

    // LERC1 single-tile V2 LUT in inspect_blob & decode_lerc1 (24 elems: [0, 1, 0xfff] repeating).
    let l1_lut_z = vec![
        0x81u8, 0u8, // mode=1, i8 offset=0
        0xac, 24, 3, // BitStuffer V2 LUT hdr: 1B len=24, num_bits=12, n_lut=3
        0xff, 0x1f, 0x00, // V2-packed LUT [1, 0x0fff] at 12 bits
        0x18, 0x86, 0x61, 0x18, 0x86, 0x61, // V2-packed 2-bit indices [0,1,2]*8
    ];
    let mut l1_lut_blob = Vec::new();
    l1_lut_blob.extend_from_slice(LERC1_MAGIC);
    l1_lut_blob.extend_from_slice(&LERC1_VERSION.to_le_bytes());
    l1_lut_blob.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
    l1_lut_blob.extend_from_slice(&1i32.to_le_bytes());
    l1_lut_blob.extend_from_slice(&24i32.to_le_bytes());
    l1_lut_blob.extend_from_slice(&0.5f64.to_le_bytes());
    Lerc1Header::write_part_header(&mut l1_lut_blob, 0, 0, 0, 1.0).unwrap();
    Lerc1Header::write_part_header(&mut l1_lut_blob, 1, 1, l1_lut_z.len(), 4095.0).unwrap();
    l1_lut_blob.extend_from_slice(&l1_lut_z);
    let info_l1_lut = inspect_blob(&l1_lut_blob, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(info_l1_lut.z_max, 4095.0);
    let (_, dec_l1_lut, _) = decode_lerc1(&l1_lut_blob, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(dec_l1_lut[2], 4095.0);

    // 7. Huffman long-code (>12 bits) fallback at both even & odd slots across raw, mode 2, mode 1 (nDepth=1 & 3, signed).
    let mut fib_syms = Vec::with_capacity(16_428);
    let mut fib = [1usize; 18];
    for i in (0..16).rev() {
        fib[i] = fib[i + 1] + fib[i + 2];
    }
    for (sym, &cnt) in fib[..16].iter().enumerate() {
        for _ in 0..cnt {
            fib_syms.push(sym as u8);
        }
    }
    fib_syms.resize(16_428, 0);
    // Single occurrences of symbols 16 & 17 guarantee code_len > 12 bits at both even/odd slots.
    fib_syms[101] = 17; // raw/m2 e1==0; 128x128 c=101 (e0==0); 74x74 c=27 (e0==0)
    fib_syms[202] = 16; // raw/m2 e0==0; 128x128 c=74 (e1==0); 74x74 c=54 (e1==0)
    let huff_raw = encode_huffman_raw(&fib_syms, BitStuffFlavor::V3Plus)
        .unwrap()
        .unwrap();
    let (dec_raw_fib, _) = decode_huffman_raw(&huff_raw, 16_428, BitStuffFlavor::V3Plus).unwrap();
    assert_eq!(dec_raw_fib, fib_syms);
    // Truncated mid-long-code exercises read_bit EOF branch.
    assert!(
        decode_huffman_raw(
            &huff_raw[..huff_raw.len() - 6],
            16_428,
            BitStuffFlavor::V3Plus
        )
        .is_err()
    );

    let (dec_m2, _) = decode_huffman_u8(
        &huff_raw,
        2,
        128,
        128,
        1,
        None,
        BitStuffFlavor::V3Plus,
        false,
    )
    .unwrap();
    assert_eq!(dec_m2, fib_syms[..16_384]);
    let (dec_m1_1d, _) = decode_huffman_u8(
        &huff_raw,
        1,
        128,
        128,
        1,
        None,
        BitStuffFlavor::V3Plus,
        false,
    )
    .unwrap();
    assert_eq!(dec_m1_1d.len(), 16_384);
    let (dec_m1_1d_signed, _) = decode_huffman_u8(
        &huff_raw,
        1,
        128,
        128,
        1,
        None,
        BitStuffFlavor::V3Plus,
        true,
    )
    .unwrap();
    assert_eq!(dec_m1_1d_signed.len(), 16_384);
    let (dec_m1_3d, _) =
        decode_huffman_u8(&huff_raw, 1, 74, 74, 3, None, BitStuffFlavor::V3Plus, true).unwrap();
    assert_eq!(dec_m1_3d.len(), 74 * 74 * 3);
    assert!(compute_u8_deltas(&[], usize::MAX, 2, 1, None).is_empty());
    assert!(compute_u8_deltas(&[], 2, 2, usize::MAX, None).is_empty());

    // 8. Extreme f64 overflow quantization + LERC1 huge float -> i32/u32 conversion.
    let big_f64 = [1e308f64, -1e308, 0.0, 1.5];
    let blob_big = encode(&big_f64, 1, 2, 2, 1, 0, None, 1.0, CodecVersion::Lerc2V4).unwrap();
    let mut dec_f64 = [0.0f64; 4];
    decode(&blob_big, 1, 2, 2, 1, 0, None, &mut dec_f64).unwrap();
    assert_eq!(dec_f64, big_f64);
    let l1_huge = encode_lerc1(&[1e30f32, -1e30, 0.0, 1.5], 2, 2, None, 0.0).unwrap();
    let mut dec_i32 = [0i32; 4];
    let mut dec_u32 = [0u32; 4];
    decode(&l1_huge, 1, 2, 2, 1, 0, None, &mut dec_i32).unwrap();
    decode(&l1_huge, 1, 2, 2, 1, 0, None, &mut dec_u32).unwrap();
    assert_eq!(dec_i32[0], -1);
    assert_eq!(dec_u32[0], u32::MAX);

    // 9. LERC1 i16-overflow f32 offset + depth-diff 128..=65535 offset + sparse u8 mask Huffman cutoff.
    let l1_40k = encode_lerc1(&[40_000.0f32; 64], 8, 8, None, 0.0).unwrap();
    let (_, dec_40k, _) = decode_lerc1(&l1_40k, DEFAULT_MAX_ALLOC_BYTES).unwrap();
    assert_eq!(dec_40k[0], 40_000.0);

    let mut dd_u16 = Vec::with_capacity(16 * 16 * 2);
    for r in 0..16u16 {
        for c in 0..16u16 {
            let base = (r * 16 + c) * 3;
            dd_u16.push(base);
            dd_u16.push(base + 200 + (c & 3));
        }
    }
    let blob_dd = encode(&dd_u16, 2, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut dec_dd = vec![0u16; dd_u16.len()];
    decode(&blob_dd, 2, 16, 16, 1, 0, None, &mut dec_dd).unwrap();
    assert_eq!(dec_dd, dd_u16);

    let mut sparse_m = vec![0u8; 256 * 256];
    let mut sparse_v = vec![0u8; 256 * 256];
    for c in 0..8 {
        sparse_m[c] = 1;
        sparse_v[c] = c as u8;
    }
    let blob_sp = encode(
        &sparse_v,
        1,
        256,
        256,
        1,
        1,
        Some(&sparse_m),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut dec_sp_m = vec![0u8; 256 * 256];
    let mut dec_sp_v = vec![0u8; 256 * 256];
    decode(
        &blob_sp,
        1,
        256,
        256,
        1,
        1,
        Some(&mut dec_sp_m),
        &mut dec_sp_v,
    )
    .unwrap();
    assert_eq!(&dec_sp_v[..8], &sparse_v[..8]);

    // 10. Mirror bitstuffer pack_u8 + n=80 LUT hash collision in integration rlib, compression n_masks=1,
    //     huffman n_depth=5 V3 check_mode2==false, noData float/u8 branches, and decode_to_f64 error.
    let h1_c = (1u32.wrapping_mul(0x9E37_79B9) >> 26) & 63;
    let collider_c = (2u32..1000)
        .find(|&v| ((v.wrapping_mul(0x9E37_79B9) >> 26) & 63) == h1_c)
        .unwrap();
    let mut vals_col_64 = vec![0u32; 64];
    vals_col_64[0] = 1;
    vals_col_64[1] = collider_c;
    vals_col_64[2] = 0x1000;
    let mut vals_col_80 = vec![0u32; 80];
    vals_col_80[0] = 1;
    vals_col_80[1] = collider_c;
    vals_col_80[2] = 0x1000;
    for (vals, name) in [
        (vals_col_64, "col64"),
        (vals_col_80, "col80"),
        (
            vec![0u32, 0xfff, 0xffe, 1, 0, 0xfff, 0xffe, 1, 0, 0xfff],
            "nb2_rem",
        ),
        (
            vec![0u32, 0xfff, 0xffe, 1, 2, 3, 0, 0xfff, 0xffe, 1, 3],
            "nb3_odd",
        ),
    ] {
        let mut pk = Vec::new();
        bitstuff_encode(&vals, BitStuffFlavor::V3Plus, &mut pk).unwrap();
        let (dec_v, _) =
            bitstuff_decode(&pk, BitStuffFlavor::V3Plus, Some(vals.len()), vals.len()).expect(name);
        assert_eq!(dec_v, vals);
    }

    let c4d_in = [10u8, 20, 30, 40];
    let c4d_m = [1u8, 0, 1, 1];
    let c4d_blob = compress_tiff_lerc_4d(
        &c4d_in,
        1,
        2,
        2,
        1,
        1,
        Some(&c4d_m),
        LercParameters::default(),
        &[false],
        &[0.0],
    )
    .unwrap();
    let mut c4d_out = [0u8; 4];
    let mut c4d_m_out = [0u8; 4];
    let mut c4d_und = [false];
    let mut c4d_ndv = [0.0];
    decompress_tiff_lerc_4d(
        &c4d_blob,
        AddCompression::None,
        1,
        2,
        2,
        1,
        1,
        Some(&mut c4d_m_out),
        &mut c4d_out,
        &mut c4d_und,
        &mut c4d_ndv,
    )
    .unwrap();
    assert_eq!(c4d_m_out, c4d_m);

    let nd5_v3: Vec<u8> = (0..(16 * 16 * 5))
        .map(|i| ((i * 37) ^ (i >> 2)) as u8)
        .collect();
    let b_nd5_v3 = try_encode_huffman_u8(
        &nd5_v3,
        16,
        16,
        5,
        None,
        CodecVersion::Lerc2V3,
        usize::MAX,
        false,
    )
    .unwrap();
    assert!(b_nd5_v3.is_some());

    // f32 all-int with noData + partial mask (hits L1932) + u8 valid_min==0 forcing above temp noData (L1998).
    let nd_4d_m = [1u8, 1, 0, 1];
    let nd_f32 = [1.0f32, 999.0, 2.0, 3.0, 999.0, 999.0, 4.0, 5.0];
    let b_nd_f32 = encode_4d(
        &nd_f32,
        2,
        2,
        2,
        1,
        1,
        Some(&nd_4d_m),
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[999.0],
    )
    .unwrap();
    assert!(!b_nd_f32.is_empty());

    let nd_u8 = [0u8, 200, 1, 2, 200, 200, 4, 5];
    let b_nd_u8 = encode_4d(
        &nd_u8,
        2,
        2,
        2,
        1,
        1,
        Some(&nd_4d_m),
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[200.0],
    )
    .unwrap();
    let mut dec_nd_u8 = [0u8; 8];
    let mut dec_nd_m = [0u8; 4];
    let mut dec_nd_u = [false];
    let mut dec_nd_v = [0.0];
    decode_4d(
        &b_nd_u8,
        2,
        2,
        2,
        1,
        1,
        Some(&mut dec_nd_m),
        &mut dec_nd_u8,
        &mut dec_nd_u,
        &mut dec_nd_v,
    )
    .unwrap();
    assert!(dec_nd_u[0]);

    // Empty second 8x8 tile in 16x8 u8 triggers can_8bit_beat_const_depth cnt==0 lb >= byte_limit (L2054).
    let mut m_empty_tile = vec![0u8; 16 * 8];
    let mut d_empty_tile = vec![0u8; 16 * 8];
    for r in 0..8 {
        for c in 0..8 {
            m_empty_tile[r * 16 + c] = 1;
            d_empty_tile[r * 16 + c] = ((r * 17 + c * 31) ^ (r * c * 7)) as u8;
        }
    }
    let b_et = encode(
        &d_empty_tile,
        1,
        16,
        8,
        1,
        1,
        Some(&m_empty_tile),
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    assert!(!b_et.is_empty());

    assert!(decode_to_f64(&[0u8; 4], 1, 1, 1, 1, 0, None, &mut [0.0]).is_err());

    // 2x1 f32 v6 BitPlane blob with flg=5 skips byte-delta loops when k >= plane.len() (L6369).
    let bp_tiny = encode(
        &[1.25f32, -2.5],
        1,
        2,
        1,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    if let Ok(hdr_bt) = Lerc2Header::parse(&bp_tiny, false) {
        let mut mod_bp = Vec::new();
        let pay_off = hdr_bt.mask_offset + hdr_bt.num_bytes_mask;
        mod_bp.extend_from_slice(&bp_tiny[..pay_off]);
        // band_mode=0, sub_mode=3 (BitPlane), pred=0, 4 planes each [idx, flg=5, n_bytes=3, cm=2 (raw), 2 bytes]
        mod_bp.extend_from_slice(&[0, 3, 0]);
        for idx in 0..4u8 {
            mod_bp.extend_from_slice(&[idx, 5, 3, 0, 0, 0, 2, 0, 0]);
        }
        Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut mod_bp).unwrap();
        let mut out_bt = [0.0f32; 2];
        decode(&mod_bp, 1, 2, 1, 1, 0, None, &mut out_bt).unwrap();
    }

    // 11. Mirror Huffman & LERC1 chunked error paths + choose_temp_no_data None + cross-type decodes into integration rlib.
    let empty_ht = HuffmanTable {
        size: 2,
        code_lengths: vec![0, 0],
        codes: vec![0, 0],
    };
    assert!(
        empty_ht
            .write_to_memory(BitStuffFlavor::V3Plus, &mut Vec::new())
            .is_err()
    );
    for bad_ht in [
        HuffmanTable {
            size: 2,
            code_lengths: vec![1, 13],
            codes: vec![0, 0],
        },
        HuffmanTable {
            size: 2,
            code_lengths: vec![13, 13],
            codes: vec![0, 0],
        },
    ] {
        let mut b = Vec::new();
        bad_ht
            .write_to_memory(BitStuffFlavor::V3Plus, &mut b)
            .unwrap();
        assert!(decode_huffman_raw(&b, 4, BitStuffFlavor::V3Plus).is_err());
        assert!(decode_huffman_u8(&b, 2, 2, 2, 1, None, BitStuffFlavor::V3Plus, false).is_err());
    }
    let inc_ht = HuffmanTable {
        size: 2,
        code_lengths: vec![1, 13],
        codes: vec![0, 1u32 << 12],
    };
    let mut inc_tbl = Vec::new();
    inc_ht
        .write_to_memory(BitStuffFlavor::V3Plus, &mut inc_tbl)
        .unwrap();
    for word in [0xC000_0000u32, 0x6000_0000, 0x3000_0000] {
        let mut bs = inc_tbl.clone();
        bs.extend_from_slice(&word.to_le_bytes());
        bs.extend_from_slice(&[0u8; 16]);
        assert!(decode_huffman_raw(&bs, 8, BitStuffFlavor::V3Plus).is_err());
        assert!(decode_huffman_u8(&bs, 1, 8, 1, 1, None, BitStuffFlavor::V3Plus, false).is_err());
        assert!(decode_huffman_u8(&bs, 1, 8, 1, 1, None, BitStuffFlavor::V3Plus, true).is_err());
        assert!(decode_huffman_u8(&bs, 1, 8, 1, 3, None, BitStuffFlavor::V3Plus, false).is_err());
        assert!(decode_huffman_u8(&bs, 1, 8, 1, 2, None, BitStuffFlavor::V3Plus, false).is_err());
    }
    let mut eof_bs = inc_tbl.clone();
    eof_bs.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert!(decode_huffman_raw(&eof_bs, 8, BitStuffFlavor::V3Plus).is_err());
    assert!(compute_u8_deltas(&[], 0, 1, 1, None).is_empty());
    assert!(compute_u8_deltas(&[1], 1, 1, 1, Some(&[1, 1])).is_empty());

    // LERC1 malformed BitStuffer2 chunked error paths via decode_lerc1.
    for z_pay in [
        vec![0x81, 0, 0x80, 1],
        vec![0x81, 0, 0x80 | 0x20 | 0x0c, 4, 1, 0xff, 0],
        vec![0x81, 0, 0x80 | 0x20 | 0x0c, 4, 3, 0xff],
        vec![0x81, 0, 0x80 | 0x20 | 0x0c, 4, 3, 0xff, 0x1f, 0x00, 0xff],
        vec![0x81, 0, 0x80 | 0x04, 2, 0],
    ] {
        let mut l1b = Vec::new();
        l1b.extend_from_slice(LERC1_MAGIC);
        l1b.extend_from_slice(&LERC1_VERSION.to_le_bytes());
        l1b.extend_from_slice(&LERC1_IMAGE_TYPE_CNT_Z.to_le_bytes());
        l1b.extend_from_slice(&1i32.to_le_bytes());
        l1b.extend_from_slice(&4i32.to_le_bytes());
        l1b.extend_from_slice(&0.0f64.to_le_bytes());
        Lerc1Header::write_part_header(&mut l1b, 0, 0, 0, 1.0).unwrap();
        Lerc1Header::write_part_header(&mut l1b, 1, 1, z_pay.len(), 100.0).unwrap();
        l1b.extend_from_slice(&z_pay);
        assert!(decode_lerc1(&l1b, DEFAULT_MAX_ALLOC_BYTES).is_err());
    }

    assert_eq!(i32::from_f64(1e30), i32::MAX);
    assert_eq!(u32::from_f64(1e30), u32::MAX);
    let mut big_f64_out = [0.0f64; 4];
    decode_to_f64(&blob_big, 1, 2, 2, 1, 0, None, &mut big_f64_out).unwrap();
    assert_eq!(big_f64_out, big_f64);

    // u8 valid_min==0 and valid_max==255 forces choose_temp_no_data -> None fallback (L1998, L1671).
    let nd_u8_full = [0u8, 200, 255, 2, 200, 200, 4, 5];
    let nd_4d_m2 = [1u8, 1, 0, 1];
    let b_u8_full = encode_4d(
        &nd_u8_full,
        2,
        2,
        2,
        1,
        1,
        Some(&nd_4d_m2),
        0.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[200.0],
    )
    .unwrap();
    let mut d_u8_full = [0u8; 8];
    let mut d_m_full = [0u8; 4];
    let mut d_und_full = [false];
    let mut d_ndv_full = [0.0];
    decode_4d(
        &b_u8_full,
        2,
        2,
        2,
        1,
        1,
        Some(&mut d_m_full),
        &mut d_u8_full,
        &mut d_und_full,
        &mut d_ndv_full,
    )
    .unwrap();
    assert_eq!(d_u8_full[0], 0);

    // Trigger integer `try_decode_bitplane -> Ok(false)` fallback in decode_band_mode0 across integer types.
    macro_rules! test_fake_bp {
        ($t:ty) => {{
            let b_t = encode(
                &[
                    <$t>::zero(),
                    <$t>::from_f64(1.0),
                    <$t>::from_f64(2.0),
                    <$t>::from_f64(3.0),
                ],
                1,
                2,
                2,
                1,
                0,
                None,
                0.0,
                CodecVersion::Lerc2V6,
            )
            .unwrap();
            let hdr_t = Lerc2Header::parse(&b_t, false).unwrap();
            let mut fake_bp = b_t[..(hdr_t.mask_offset + hdr_t.num_bytes_mask)].to_vec();
            fake_bp.extend_from_slice(&[0, 3, 0xff]);
            Lerc2Header::patch_size_and_checksum(CodecVersion::Lerc2V6, &mut fake_bp).unwrap();
            assert!(decode(&fake_bp, 1, 2, 2, 1, 0, None, &mut [<$t>::zero(); 4]).is_err());
        }};
    }
    test_fake_bp!(i16);
    test_fake_bp!(u16);
    test_fake_bp!(i32);
    test_fake_bp!(u32);

    // f32 choose_temp_no_data above rounding fallback (L1998) + budget-exceeded raw block (L3280).
    let nd_f32_big = [-3.0e38f32, 999.0, 1.0e9, 2.0, 999.0, 999.0, 3.0, 4.0];
    assert!(
        encode_4d(
            &nd_f32_big,
            2,
            2,
            2,
            1,
            1,
            Some(&[1, 1, 0, 1]),
            0.0,
            CodecVersion::Lerc2V6,
            &[true],
            &[999.0],
        )
        .is_ok()
    );
    let mut raw_force = vec![1i32; 64];
    raw_force[63] = 1_000_000_000;
    assert!(encode(&raw_force, 1, 8, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V6).is_ok());
    let mut edge_qf = [0.0f64; 4];
    edge_qf[1] = 2_147_483_647.9;
    assert!(encode(&edge_qf, 1, 2, 2, 1, 0, None, 0.5, CodecVersion::Lerc2V6).is_ok());

    // Cross-type decode coverage across all 6 paired signed<->unsigned combinations (17x17: interior + partial scatter,
    // masks, lossy, depth 1..4, n_bands=2) plus native f32/f64 depth 1..4, n_bands=2.
    let mask_17: Vec<u8> = (0..(17 * 17)).map(|i| u8::from(i % 7 != 0)).collect();
    macro_rules! cross_dec_pair {
        ($src_t:ty, $dst_t:ty, $err:expr) => {{
            let s1: Vec<$src_t> = (0..(17 * 17))
                .map(|i| <$src_t>::from_f64((i % 100) as f64))
                .collect();
            let b1 = encode(&s1, 1, 17, 17, 1, 0, None, $err, CodecVersion::Lerc2V6).unwrap();
            let b1m = encode(
                &s1,
                1,
                17,
                17,
                1,
                1,
                Some(&mask_17),
                $err,
                CodecVersion::Lerc2V6,
            )
            .unwrap();
            let s2b: Vec<$src_t> = [0, 1, 2, 3, 4, 5, 6, 7]
                .into_iter()
                .map(|v| <$src_t>::from_f64(f64::from(v)))
                .collect();
            let b2b = encode(&s2b, 1, 2, 2, 2, 0, None, $err, CodecVersion::Lerc2V6).unwrap();
            decode(&b2b, 1, 2, 2, 2, 0, None, &mut [<$src_t>::zero(); 8]).unwrap();
            let mut d1 = vec![<$dst_t>::zero(); 17 * 17];
            let mut m_out = vec![0u8; 17 * 17];
            decode(&b1, 1, 17, 17, 1, 0, None, &mut d1).unwrap();
            decode(&b1m, 1, 17, 17, 1, 1, Some(&mut m_out), &mut d1).unwrap();
            decode(
                &b1,
                1,
                17,
                17,
                1,
                0,
                None,
                &mut vec![<$src_t>::zero(); 17 * 17],
            )
            .unwrap();
            decode(
                &b1m,
                1,
                17,
                17,
                1,
                1,
                Some(&mut m_out),
                &mut vec![<$src_t>::zero(); 17 * 17],
            )
            .unwrap();
            for depth in [2usize, 3, 4] {
                let sd: Vec<$src_t> = (0..(17 * 17 * depth))
                    .map(|i| <$src_t>::from_f64(((i * 13) % 97) as f64))
                    .collect();
                let bd =
                    encode(&sd, depth, 17, 17, 1, 0, None, $err, CodecVersion::Lerc2V6).unwrap();
                let bdm = encode(
                    &sd,
                    depth,
                    17,
                    17,
                    1,
                    1,
                    Some(&mask_17),
                    $err,
                    CodecVersion::Lerc2V6,
                )
                .unwrap();
                let mut dd = vec![<$dst_t>::zero(); 17 * 17 * depth];
                decode(&bd, depth, 17, 17, 1, 0, None, &mut dd).unwrap();
                decode(&bdm, depth, 17, 17, 1, 1, Some(&mut m_out), &mut dd).unwrap();
                decode(
                    &bd,
                    depth,
                    17,
                    17,
                    1,
                    0,
                    None,
                    &mut vec![<$src_t>::zero(); 17 * 17 * depth],
                )
                .unwrap();
                decode(
                    &bdm,
                    depth,
                    17,
                    17,
                    1,
                    1,
                    Some(&mut m_out),
                    &mut vec![<$src_t>::zero(); 17 * 17 * depth],
                )
                .unwrap();
            }
        }};
    }
    cross_dec_pair!(i8, u8, 0.0);
    cross_dec_pair!(u8, i8, 0.0);
    cross_dec_pair!(i16, u16, 2.0);
    cross_dec_pair!(u16, i16, 2.0);
    cross_dec_pair!(i32, u32, 2.0);
    cross_dec_pair!(u32, i32, 2.0);
    cross_dec_pair!(i16, u16, 0.0);
    cross_dec_pair!(u16, i16, 0.0);
    cross_dec_pair!(i32, u32, 0.0);
    cross_dec_pair!(u32, i32, 0.0);
    cross_dec_pair!(f32, f32, 0.01);
    cross_dec_pair!(f64, f64, 0.01);
}

#[test]
fn r3_lerc2_coverage_edge_cases() {
    let mut blk_zero_q = vec![0i32; 16 * 8];
    for r in 0..8 {
        for c in 0..8 {
            blk_zero_q[r * 16 + c] = i32::from((r ^ c) & 1 != 0);
            blk_zero_q[r * 16 + 8 + c] = 100 + i32::from((r ^ c) & 1 != 0);
        }
    }
    let b_zq = encode(
        &blk_zero_q,
        1,
        16,
        8,
        1,
        0,
        None,
        10.0,
        CodecVersion::Lerc2V6,
    )
    .unwrap();
    let mut dec_zq = vec![0i32; 16 * 8];
    decode(&b_zq, 1, 16, 8, 1, 0, None, &mut dec_zq).unwrap();
    for (o, d) in blk_zero_q.iter().zip(dec_zq.iter()) {
        assert!((f64::from(*o) - f64::from(*d)).abs() <= 10.0);
    }

    let blk_ovf: Vec<i32> = (0..64)
        .map(|i| if i % 2 == 0 { i32::MIN } else { i32::MAX })
        .collect();
    let b_ovf = encode(&blk_ovf, 1, 8, 8, 1, 0, None, 1.0, CodecVersion::Lerc2V6).unwrap();
    let mut dec_ovf = vec![0i32; 64];
    decode(&b_ovf, 1, 8, 8, 1, 0, None, &mut dec_ovf).unwrap();
    assert_eq!(dec_ovf, blk_ovf);

    let mut nd2_u16 = vec![0u16; 16 * 16 * 2];
    for r in 0..8 {
        for c in 0..8 {
            let idx = (r * 16 + c) * 2;
            let v0 = if r == 0 && c == 0 {
                0u16
            } else if r == 0 && c == 1 {
                65_000u16
            } else {
                (((r * 16 + c) * 40_503 + 12_345) & 0x7fff) as u16
            };
            nd2_u16[idx] = v0;
            nd2_u16[idx + 1] = v0 + 5;
        }
    }
    let b_nd2 = encode(&nd2_u16, 2, 16, 16, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut dec_nd2 = vec![0u16; 16 * 16 * 2];
    decode(&b_nd2, 2, 16, 16, 1, 0, None, &mut dec_nd2).unwrap();
    assert_eq!(dec_nd2, nd2_u16);

    let mut nd2_i32 = vec![0i32; 8 * 8 * 2];
    for i in 0..64 {
        nd2_i32[i * 2] = if i % 2 == 0 { i32::MIN } else { 0 };
        nd2_i32[i * 2 + 1] = if i % 2 == 0 { i32::MAX } else { 10 };
    }
    let b_nd2_i32 = encode(&nd2_i32, 2, 8, 8, 1, 0, None, 0.0, CodecVersion::Lerc2V6).unwrap();
    let mut dec_nd2_i32 = vec![0i32; 8 * 8 * 2];
    decode(&b_nd2_i32, 2, 8, 8, 1, 0, None, &mut dec_nd2_i32).unwrap();
    assert_eq!(dec_nd2_i32, nd2_i32);

    let nd_f64 = [-1.0e308f64, f64::NAN, 1.0e308, 0.0];
    let b_nd_f64 = encode_4d(
        &nd_f64,
        2,
        2,
        1,
        1,
        0,
        None,
        1.0,
        CodecVersion::Lerc2V6,
        &[true],
        &[f64::NAN],
    )
    .unwrap();
    let mut dec_nd_f64 = [0.0f64; 4];
    let mut und_f64 = [false];
    let mut ndv_f64 = [0.0];
    decode_4d(
        &b_nd_f64,
        2,
        2,
        1,
        1,
        0,
        None,
        &mut dec_nd_f64,
        &mut und_f64,
        &mut ndv_f64,
    )
    .unwrap();
    assert!(und_f64[0]);
    assert!(ndv_f64[0].is_nan());
}
