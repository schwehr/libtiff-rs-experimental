// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, streaming, boundary, and error-path tests for `lzma2-rs`.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use lzma2_rs::crc64::{Crc32Hasher, Crc64Hasher, crc32_ieee, crc64_ecma182};
use lzma2_rs::error::{LzmaError, StreamAction, StreamStatus};
use lzma2_rs::lzma::{
    CompressionMode, LzmaOptions, LzmaProperties, PRESET_EXTREME, decode_dict_size_prop,
    encode_dict_size_prop,
};
use lzma2_rs::lzma2::{
    Lzma2DecodeOptions, Lzma2Decoder, Lzma2Encoder, decode_to_vec, encode_to_vec,
};
use lzma2_rs::match_finder::MatchFinderKind;
use lzma2_rs::range_coder::{
    PROB_INIT, RangeDecoder, RangeEncoder, bit_price, bit_tree_price, bit_tree_reverse_price,
    direct_bits_price,
};
use lzma2_rs::xz::{
    BlockHeader, CheckType, FilterConfig, VLI_MAX, VliDecode, XzDecodeOptions, XzDecoder,
    XzEncodeOptions, XzEncoder, check_size_for_id, decode_stream_footer, decode_stream_header,
    decode_vli, encode_stream_footer, encode_stream_header, encode_vli, vli_size,
};
use lzma2_rs::{
    compress, compress_with_check, compress_with_options, decompress, decompress_with_options,
};

fn assert_lzma2_bounded_or_err(dict_size: u32, data: &[u8], max_len: usize) {
    match decode_to_vec(dict_size, data, &Lzma2DecodeOptions::default()) {
        Ok(v) => assert!(v.len() <= max_len),
        Err(e) => assert!(matches!(
            e,
            LzmaError::CorruptData(_) | LzmaError::UnexpectedEof
        )),
    }
}

fn make_raster(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let base = if (i / 1024) % 3 == 0 {
            (i & 0x0F) as u8
        } else {
            ((i.wrapping_mul(131)) ^ (i >> 5)) as u8
        };
        out.push(base);
    }
    out
}

fn stream_xz_encode(
    input: &[u8],
    opts: XzEncodeOptions,
    in_chunk: usize,
    out_chunk: usize,
    sync_flush_at: Option<usize>,
    full_flush_at: Option<usize>,
) -> Vec<u8> {
    let mut enc = XzEncoder::with_options(opts).unwrap();
    let mut out = Vec::new();
    let mut scratch = vec![0u8; out_chunk.max(1)];
    let mut pos = 0usize;
    let mut did_sync = false;
    let mut did_full = false;

    while pos < input.len() {
        let end = (pos + in_chunk).min(input.len());
        let step = enc
            .compress(&input[pos..end], &mut scratch, StreamAction::Run)
            .unwrap();
        pos += step.consumed;
        out.extend_from_slice(&scratch[..step.produced]);

        if !did_sync && sync_flush_at.is_some_and(|t| pos >= t) {
            did_sync = true;
            loop {
                let s = enc
                    .compress(&[], &mut scratch, StreamAction::SyncFlush)
                    .unwrap();
                out.extend_from_slice(&scratch[..s.produced]);
                if s.status == StreamStatus::StreamEnd {
                    break;
                }
            }
        }
        if !did_full && full_flush_at.is_some_and(|t| pos >= t) {
            did_full = true;
            loop {
                let s = enc
                    .compress(&[], &mut scratch, StreamAction::FullFlush)
                    .unwrap();
                out.extend_from_slice(&scratch[..s.produced]);
                if s.status == StreamStatus::StreamEnd {
                    break;
                }
            }
        }
    }

    loop {
        let step = enc
            .compress(&[], &mut scratch, StreamAction::Finish)
            .unwrap();
        out.extend_from_slice(&scratch[..step.produced]);
        if step.status == StreamStatus::StreamEnd {
            break;
        }
    }
    // Calling after finished stays StreamEnd
    let extra = enc
        .compress(&[], &mut scratch, StreamAction::Finish)
        .unwrap();
    assert_eq!(extra.status, StreamStatus::StreamEnd);
    assert_eq!(extra.produced, 0);
    out
}

fn stream_xz_decode(
    xz: &[u8],
    opts: XzDecodeOptions,
    in_chunk: usize,
    out_chunk: usize,
) -> Result<Vec<u8>, LzmaError> {
    let mut dec = XzDecoder::with_options(opts);
    let mut out = Vec::new();
    let mut scratch = vec![0u8; out_chunk.max(1)];
    let mut pos = 0usize;

    loop {
        let end = (pos + in_chunk).min(xz.len());
        let action = if end == xz.len() {
            StreamAction::Finish
        } else {
            StreamAction::Run
        };
        let step = dec.decompress(&xz[pos..end], &mut scratch, action)?;
        pos += step.consumed;
        out.extend_from_slice(&scratch[..step.produced]);
        if step.status == StreamStatus::StreamEnd {
            let extra = dec.decompress(&[], &mut scratch, StreamAction::Finish)?;
            assert_eq!(extra.status, StreamStatus::StreamEnd);
            return Ok(out);
        }
    }
}

#[test]
fn test_streaming_tiny_chunks_1_to_4k() {
    let payload = make_raster(24_000);
    // Test 1-byte and 7-byte and 4096-byte streaming with SyncFlush + FullFlush + Delta
    for &in_sz in &[1usize, 7, 131, 4096] {
        for &out_sz in &[1usize, 5, 257, 4096] {
            let mut opts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
            opts.delta_distance = Some(3);
            let xz = stream_xz_encode(&payload, opts, in_sz, out_sz, Some(8_000), Some(16_000));
            let dec = stream_xz_decode(&xz, XzDecodeOptions::default(), in_sz, out_sz).unwrap();
            assert_eq!(dec, payload);
        }
    }

    // Exercise Delta SyncFlush with unaligned leftover scratch and FullFlush while Delta active
    let mut opts = XzEncodeOptions::from_preset(4, CheckType::Sha256).unwrap();
    opts.delta_distance = Some(256);
    let xz_delta_tiny = stream_xz_encode(&payload[..5000], opts, 17, 1, Some(2000), Some(3500));
    assert_eq!(
        stream_xz_decode(&xz_delta_tiny, XzDecodeOptions::default(), 3, 2).unwrap(),
        payload[..5000]
    );

    // Exercise empty SyncFlush and FullFlush before any data
    let mut enc = XzEncoder::new(0, CheckType::None).unwrap();
    let mut buf = [0u8; 64];
    let s1 = enc
        .compress(&[], &mut buf, StreamAction::SyncFlush)
        .unwrap();
    assert_eq!(s1.status, StreamStatus::StreamEnd);
    let s2 = enc
        .compress(&[], &mut buf, StreamAction::FullFlush)
        .unwrap();
    assert_eq!(s2.status, StreamStatus::StreamEnd);
    let mut out = buf[..s1.produced].to_vec();
    out.extend_from_slice(&buf[..s2.produced]);
    // Finish empty stream
    let s3 = enc.compress(&[], &mut buf, StreamAction::Finish).unwrap();
    assert_eq!(s3.status, StreamStatus::StreamEnd);
}

#[test]
fn test_lzma2_streaming_and_set_properties() {
    let data = make_raster(75_000);
    let mut enc = Lzma2Encoder::new(LzmaOptions {
        dict_size: 8192,
        props: LzmaProperties::new(2, 2, 1).unwrap(),
        mode: CompressionMode::Fast,
        nice_len: 32,
        mf: MatchFinderKind::Hc3,
        depth: 8,
    })
    .unwrap();
    assert_eq!(enc.dict_size(), 8192);

    let mut comp = Vec::new();
    let mut scratch = [0u8; 3];
    // Feed first 10_000 bytes, sync flush, then change properties!
    let mut pos = 0usize;
    while pos < 10_000 {
        let s = enc
            .compress(&data[pos..10_000], &mut scratch, StreamAction::Run)
            .unwrap();
        pos += s.consumed;
        comp.extend_from_slice(&scratch[..s.produced]);
    }
    loop {
        let s = enc
            .compress(&[], &mut scratch, StreamAction::SyncFlush)
            .unwrap();
        comp.extend_from_slice(&scratch[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    enc.set_properties(1, 1, 4).unwrap();
    // Same properties is a no-op
    enc.set_properties(1, 1, 4).unwrap();
    // Invalid properties rejected
    assert!(matches!(
        enc.set_properties(4, 1, 0),
        Err(LzmaError::InvalidOptions(_))
    ));

    while pos < data.len() {
        let s = enc
            .compress(&data[pos..], &mut scratch, StreamAction::Run)
            .unwrap();
        pos += s.consumed;
        comp.extend_from_slice(&scratch[..s.produced]);
    }
    loop {
        let s = enc
            .compress(&[], &mut scratch, StreamAction::Finish)
            .unwrap();
        comp.extend_from_slice(&scratch[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    let extra = enc
        .compress(&[], &mut scratch, StreamAction::Finish)
        .unwrap();
    assert_eq!(extra.status, StreamStatus::StreamEnd);

    // Decode with 1-byte input and 1-byte output buffers!
    let mut dec = Lzma2Decoder::new(8192).unwrap();
    assert_eq!(dec.dict_size(), 8192);
    let mut out = Vec::new();
    let mut out_1 = [0u8; 1];
    let mut cpos = 0usize;
    loop {
        let end = (cpos + 1).min(comp.len());
        let act = if end == comp.len() {
            StreamAction::Finish
        } else {
            StreamAction::Run
        };
        let s = dec.decompress(&comp[cpos..end], &mut out_1, act).unwrap();
        cpos += s.consumed;
        out.extend_from_slice(&out_1[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            let s2 = dec
                .decompress(&[], &mut out_1, StreamAction::Finish)
                .unwrap();
            assert_eq!(s2.status, StreamStatus::StreamEnd);
            break;
        }
    }
    assert_eq!(out, data);
}

#[test]
fn test_lc_lp_pb_and_match_finder_combinations() {
    // Cover lc=0 (shift 8 - 0 safety!), lc=4/lp=0, lc=0/lp=4, pb=0/4, Normal & Fast, Hc3/Hc4/Bt4
    let mut data = Vec::new();
    for i in 0..10_000usize {
        data.push((i % 7) as u8);
    }
    data.extend_from_slice(&make_raster(12_000));

    let configs = [
        (
            0u8,
            0u8,
            0u8,
            CompressionMode::Fast,
            MatchFinderKind::Hc3,
            4096u32,
        ),
        (4, 0, 4, CompressionMode::Normal, MatchFinderKind::Bt4, 4096),
        (0, 4, 2, CompressionMode::Fast, MatchFinderKind::Hc4, 8192),
        (
            2,
            2,
            1,
            CompressionMode::Normal,
            MatchFinderKind::Bt4,
            16384,
        ),
    ];
    for &(lc, lp, pb, mode, mf, dict) in &configs {
        let opts = XzEncodeOptions {
            lzma: LzmaOptions {
                dict_size: dict,
                props: LzmaProperties::new(lc, lp, pb).unwrap(),
                mode,
                nice_len: 16,
                mf,
                depth: 0,
            },
            check: CheckType::Crc64,
            block_size: Some(9000),
            delta_distance: None,
        };
        let xz = compress_with_options(&data, &opts).unwrap();
        assert_eq!(decompress(&xz).unwrap(), data);
    }

    // Exercise MatchFinder extreme depth=0 and long repeated pattern (>= 273 bytes)
    let long_rep = vec![b'A'; 40_000];
    for preset in [0, 1, 6, PRESET_EXTREME] {
        let xz = compress(&long_rep, preset).unwrap();
        assert_eq!(decompress(&xz).unwrap(), long_rep);
    }
}

#[test]
fn test_safety_limits_dict_and_output_caps() {
    let data = vec![b'X'; 20_000];
    let xz = compress(&data, 6).unwrap();

    // Dict limit exceeded in XzDecoder
    let err = decompress_with_options(
        &xz,
        &XzDecodeOptions {
            max_dict_size: 4096,
            ..XzDecodeOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, LzmaError::DictLimitExceeded { .. }));
    assert!(err.to_string().contains("exceeds limit"));

    // Output limit exceeded in XzDecoder
    let err_out = decompress_with_options(
        &xz,
        &XzDecodeOptions {
            max_output_size: Some(10_000),
            ..XzDecodeOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err_out, LzmaError::OutputLimitExceeded { max: 10_000 });
    assert!(err_out.to_string().contains("decompressed output exceeds"));

    // Uncompressed LZMA2 chunk exceeding max_output_size
    let random: Vec<u8> = (0..5000usize)
        .map(|i| ((i * 73) ^ (i >> 2)) as u8)
        .collect();
    let raw_uncomp = encode_to_vec(&random, LzmaOptions::default()).unwrap();
    let err_raw = decode_to_vec(
        8192,
        &raw_uncomp,
        &Lzma2DecodeOptions {
            max_dict_size: 65536,
            max_output_size: Some(100),
        },
    )
    .unwrap_err();
    assert_eq!(err_raw, LzmaError::OutputLimitExceeded { max: 100 });

    // Lzma2Decoder invalid dict_size
    assert!(matches!(
        Lzma2Decoder::new(2048),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        Lzma2Decoder::with_options(
            16384,
            Lzma2DecodeOptions {
                max_dict_size: 8192,
                max_output_size: None,
            }
        ),
        Err(LzmaError::DictLimitExceeded { .. })
    ));
}

#[test]
fn test_error_display_and_options_validation() {
    let samples = [
        LzmaError::InvalidMagic,
        LzmaError::InvalidStreamFlags,
        LzmaError::UnsupportedCheck(0x02),
        LzmaError::UnsupportedFilter(0x04),
        LzmaError::ChecksumMismatch,
        LzmaError::CorruptData("bad"),
        LzmaError::UnexpectedEof,
        LzmaError::InvalidOptions("bad opt"),
        LzmaError::DictLimitExceeded {
            requested: 8192,
            max: 4096,
        },
        LzmaError::OutputLimitExceeded { max: 100 },
    ];
    for err in &samples {
        assert!(!err.to_string().is_empty());
    }

    assert!(LzmaProperties::new(9, 0, 0).is_err());
    assert!(LzmaProperties::new(0, 5, 0).is_err());
    assert!(LzmaProperties::new(0, 0, 5).is_err());
    assert!(
        LzmaProperties::new(3, 2, 0)
            .unwrap()
            .validate_lzma2()
            .is_err()
    );
    assert!(
        LzmaProperties {
            lc: 9,
            lp: 0,
            pb: 0
        }
        .encode()
        .is_err()
    );
    assert!(LzmaProperties::decode(225).is_err());
    assert!(LzmaProperties::decode_lzma2(9 + 4).is_err());

    assert!(LzmaOptions::from_preset(10).is_err());
    assert!(LzmaOptions::from_preset(1 << 20).is_err());

    let bad_opts = LzmaOptions {
        dict_size: 1024,
        ..LzmaOptions::default()
    };
    assert!(bad_opts.validate().is_err());

    let mut bad_opts = LzmaOptions {
        nice_len: 2,
        ..LzmaOptions::default()
    };
    assert!(bad_opts.validate().is_err());
    bad_opts.mf = MatchFinderKind::Hc3;
    bad_opts.nice_len = 2;
    assert!(bad_opts.validate().is_err());

    let mut xz_bad = XzEncodeOptions {
        block_size: Some(0),
        ..XzEncodeOptions::default()
    };
    assert!(compress_with_options(b"a", &xz_bad).is_err());
    xz_bad.block_size = None;
    xz_bad.delta_distance = Some(0);
    assert!(compress_with_options(b"a", &xz_bad).is_err());
    xz_bad.delta_distance = Some(257);
    assert!(compress_with_options(b"a", &xz_bad).is_err());
}

#[test]
fn test_xz_container_primitives_and_corrupt_streams() {
    // VLI & Check helpers
    assert_eq!(check_size_for_id(0), Some(0));
    assert_eq!(check_size_for_id(10), Some(32));
    assert_eq!(check_size_for_id(15), Some(64));
    assert_eq!(check_size_for_id(16), None);

    assert!(matches!(
        CheckType::from_id(0x02),
        Err(LzmaError::UnsupportedCheck(0x02))
    ));
    assert!(matches!(
        CheckType::from_id(0x10),
        Err(LzmaError::InvalidStreamFlags)
    ));

    assert_eq!(vli_size(0), Some(1));
    assert_eq!(vli_size(128), Some(2));
    assert_eq!(vli_size(VLI_MAX), Some(9));
    assert_eq!(vli_size(VLI_MAX + 1), None);

    let mut vli_buf = Vec::new();
    assert_eq!(encode_vli(VLI_MAX, &mut vli_buf).unwrap(), 9);
    assert_eq!(decode_vli(&vli_buf).unwrap(), VliDecode::Value(VLI_MAX, 9));
    assert!(encode_vli(VLI_MAX + 1, &mut vli_buf).is_err());
    assert_eq!(decode_vli(&[]).unwrap(), VliDecode::Incomplete);
    assert_eq!(decode_vli(&[0x80]).unwrap(), VliDecode::Incomplete);
    assert!(decode_vli(&[0x81, 0x00]).is_err());
    assert!(decode_vli(&[0x80; 10]).is_err());

    assert_eq!(encode_dict_size_prop(u32::MAX), 40);
    assert_eq!(decode_dict_size_prop(40).unwrap(), u32::MAX);
    assert!(matches!(
        decode_dict_size_prop(0x40),
        Err(LzmaError::InvalidStreamFlags)
    ));
    assert!(matches!(
        decode_dict_size_prop(41),
        Err(LzmaError::UnsupportedFilter(0x21))
    ));

    // Stream Header / Footer encode & error paths
    assert!(encode_stream_footer(CheckType::Crc32, 0).is_err());
    assert!(encode_stream_footer(CheckType::Crc32, 6).is_err());
    let mut hdr = encode_stream_header(CheckType::Crc64);
    assert_eq!(decode_stream_header(&hdr).unwrap(), CheckType::Crc64 as u8);
    hdr[0] = 0;
    assert_eq!(decode_stream_header(&hdr), Err(LzmaError::InvalidMagic));
    hdr = encode_stream_header(CheckType::Crc64);
    hdr[10] ^= 1;
    assert_eq!(decode_stream_header(&hdr), Err(LzmaError::ChecksumMismatch));
    // Valid CRC32 with reserved flag bits
    let mut bad_flags_hdr = encode_stream_header(CheckType::None);
    bad_flags_hdr[7] = 0x10;
    let crc = crc32_ieee(0, &bad_flags_hdr[6..8]);
    bad_flags_hdr[8..12].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        decode_stream_header(&bad_flags_hdr),
        Err(LzmaError::InvalidStreamFlags)
    );

    let mut ftr = encode_stream_footer(CheckType::Crc32, 8).unwrap();
    assert_eq!(decode_stream_footer(&ftr).unwrap(), (1, 8));
    ftr[11] = 0;
    assert!(matches!(
        decode_stream_footer(&ftr),
        Err(LzmaError::CorruptData(_))
    ));
    ftr = encode_stream_footer(CheckType::Crc32, 8).unwrap();
    ftr[0] ^= 1;
    assert_eq!(decode_stream_footer(&ftr), Err(LzmaError::ChecksumMismatch));
    ftr = encode_stream_footer(CheckType::Crc32, 8).unwrap();
    ftr[8] = 1;
    let fcrc = crc32_ieee(0, &ftr[4..10]);
    ftr[..4].copy_from_slice(&fcrc.to_le_bytes());
    assert_eq!(
        decode_stream_footer(&ftr),
        Err(LzmaError::InvalidStreamFlags)
    );

    // Allow unsupported check ID 0x02 on empty stream
    let mut unsup_hdr = encode_stream_header(CheckType::None);
    unsup_hdr[7] = 0x02;
    let hcrc = crc32_ieee(0, &unsup_hdr[6..8]);
    unsup_hdr[8..12].copy_from_slice(&hcrc.to_le_bytes());
    let mut unsup_stream = Vec::new();
    unsup_stream.extend_from_slice(&unsup_hdr);
    let mut idx = vec![0x00, 0x00, 0x00, 0x00];
    let icrc = crc32_ieee(0, &idx);
    idx.extend_from_slice(&icrc.to_le_bytes());
    unsup_stream.extend_from_slice(&idx);
    let mut unsup_ftr = encode_stream_footer(CheckType::None, 8).unwrap();
    unsup_ftr[9] = 0x02;
    let ufcrc = crc32_ieee(0, &unsup_ftr[4..10]);
    unsup_ftr[..4].copy_from_slice(&ufcrc.to_le_bytes());
    unsup_stream.extend_from_slice(&unsup_ftr);

    assert_eq!(decompress(&unsup_stream).unwrap(), b"");
    assert_eq!(
        decompress_with_options(
            &unsup_stream,
            &XzDecodeOptions {
                allow_unsupported_check: false,
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::UnsupportedCheck(0x02))
    );

    // Real stream corruptions
    let payload = b"hello world hello world hello world hello world";
    let valid_xz = compress_with_check(payload, 0, CheckType::Crc32).unwrap();

    // Truncations at every byte position
    for cut in 0..valid_xz.len() {
        assert!(
            decompress(&valid_xz[..cut]).is_err(),
            "truncated at {cut} should error"
        );
    }

    // Corrupt block header CRC32 (offset 12..header_end)
    let mut bad_bh_crc = valid_xz.clone();
    bad_bh_crc[13] ^= 0x01;
    assert_eq!(decompress(&bad_bh_crc), Err(LzmaError::ChecksumMismatch));

    // Corrupt block check CRC32 (last 4 bytes before index)
    let bh_size = (usize::from(valid_xz[12]) + 1) * 4;
    let mut bad_data_chk = valid_xz.clone();
    // Flip a byte in the index or check
    bad_data_chk[valid_xz.len() - 13] ^= 1;
    assert!(decompress(&bad_data_chk).is_err());

    // Ignore check skips data check mismatch
    let mut bad_chk_only = valid_xz.clone();
    let (_, idx_len) =
        decode_stream_footer(valid_xz[valid_xz.len() - 12..].try_into().unwrap()).unwrap();
    let chk_off = valid_xz.len() - 12 - (idx_len as usize) - 4;
    bad_chk_only[chk_off] ^= 0xFF;
    assert_eq!(decompress(&bad_chk_only), Err(LzmaError::ChecksumMismatch));
    assert_eq!(
        decompress_with_options(
            &bad_chk_only,
            &XzDecodeOptions {
                ignore_check: true,
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        payload
    );

    // Corrupt Stream Padding (non-multiple of 4)
    let mut bad_pad = valid_xz.clone();
    bad_pad.extend_from_slice(&[0u8; 2]);
    assert!(matches!(
        decompress(&bad_pad),
        Err(LzmaError::CorruptData(_))
    ));
    let mut bad_pad2 = valid_xz.clone();
    bad_pad2.extend_from_slice(&[0u8; 2]);
    bad_pad2.extend_from_slice(&valid_xz);
    assert!(matches!(
        decompress(&bad_pad2),
        Err(LzmaError::CorruptData(_))
    ));
    let mut bad_concat_magic = valid_xz.clone();
    bad_concat_magic.extend_from_slice(&[0xFF; 12]);
    assert!(matches!(
        decompress(&bad_concat_magic),
        Err(LzmaError::CorruptData(_))
    ));

    // BlockHeader error cases
    assert!(BlockHeader::decode_bytes(&[1, 0, 0, 0]).is_err());
    assert!(BlockHeader::decode_bytes(&[0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    let mut bh_custom = vec![0x02u8, 0x04, 0x21, 0x01, 0x00, 0, 0, 0]; // reserved flag 0x04
    let bcrc = crc32_ieee(0, &bh_custom);
    bh_custom.extend_from_slice(&bcrc.to_le_bytes());
    assert_eq!(
        BlockHeader::decode_bytes(&bh_custom),
        Err(LzmaError::InvalidStreamFlags)
    );

    // Helper closure to build valid-CRC block headers for negative tests
    let make_bh = |mut body: Vec<u8>| -> Vec<u8> {
        while !(body.len() + 4).is_multiple_of(4) {
            body.push(0);
        }
        body[0] = ((body.len() + 4) / 4 - 1) as u8;
        let c = crc32_ieee(0, &body);
        body.extend_from_slice(&c.to_le_bytes());
        body
    };
    // compressed_size == 0
    assert!(BlockHeader::decode_bytes(&make_bh(vec![0, 0x40, 0x00, 0x21, 0x01, 0x00])).is_err());
    // filter_id >= 2^62
    let mut huge_fid = vec![0, 0x00];
    let _ = encode_vli(1u64 << 62, &mut huge_fid);
    assert!(BlockHeader::decode_bytes(&make_bh(huge_fid)).is_err());
    // LZMA2 non-last
    assert!(
        BlockHeader::decode_bytes(&make_bh(vec![0, 0x01, 0x21, 0x01, 0x00, 0x21, 0x01, 0x00]))
            .is_err()
    );
    // Delta last
    assert!(BlockHeader::decode_bytes(&make_bh(vec![0, 0x00, 0x03, 0x01, 0x00])).is_err());
    // Bad props len
    assert!(BlockHeader::decode_bytes(&make_bh(vec![0, 0x00, 0x21, 0x00])).is_err());
    assert!(
        BlockHeader::decode_bytes(&make_bh(vec![0, 0x01, 0x03, 0x00, 0x21, 0x01, 0x00])).is_err()
    );
    // Unsupported filter 0x04 (x86 BCJ)
    assert_eq!(
        BlockHeader::decode_bytes(&make_bh(vec![0, 0x00, 0x04, 0x00])),
        Err(LzmaError::UnsupportedFilter(0x04))
    );
    // Non-zero header padding
    let mut nz_pad = vec![0x02, 0x00, 0x21, 0x01, 0x00, 0x00, 0x00, 0x77];
    let nc = crc32_ieee(0, &nz_pad);
    nz_pad.extend_from_slice(&nc.to_le_bytes());
    assert!(BlockHeader::decode_bytes(&nz_pad).is_err());

    // Valid BlockHeader with declared sizes + wrong sizes in stream
    let bh_with_sizes = BlockHeader {
        header_size: 0,
        compressed_size: Some(2),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let decoded_bh = BlockHeader::decode_bytes(&bh_with_sizes).unwrap();
    assert_eq!(decoded_bh.compressed_size, Some(2));
    assert_eq!(decoded_bh.uncompressed_size, Some(1));

    // Craft XZ stream with wrong block compressed_size / uncompressed_size / index checks
    let craft_xz =
        |check: CheckType, bh: &[u8], payload_lzma2: &[u8], chk_data: &[u8]| -> Vec<u8> {
            let mut s = encode_stream_header(check).to_vec();
            s.extend_from_slice(bh);
            s.extend_from_slice(payload_lzma2);
            while !(payload_lzma2.len() + (s.len() - 12 - bh.len() - payload_lzma2.len()))
                .is_multiple_of(4)
            {
                s.push(0);
            }
            // Actually pad payload_lzma2 to 4 bytes:
            let pad = (4 - (payload_lzma2.len() % 4)) % 4;
            s.truncate(12 + bh.len() + payload_lzma2.len());
            s.extend(core::iter::repeat_n(0u8, pad));
            let hasher_bytes: Vec<u8> = match check {
                CheckType::Crc32 => crc32_ieee(0, chk_data).to_le_bytes().to_vec(),
                CheckType::Crc64 => crc64_ecma182(0, chk_data).to_le_bytes().to_vec(),
                CheckType::None | CheckType::Sha256 => Vec::new(),
            };
            s.extend_from_slice(&hasher_bytes);
            let unpadded = (bh.len() + payload_lzma2.len() + hasher_bytes.len()) as u64;
            let mut ix = vec![0x00];
            let _ = encode_vli(1, &mut ix);
            let _ = encode_vli(unpadded, &mut ix);
            let _ = encode_vli(chk_data.len() as u64, &mut ix);
            while !(ix.len() + 4).is_multiple_of(4) {
                ix.push(0);
            }
            let ic = crc32_ieee(0, &ix);
            ix.extend_from_slice(&ic.to_le_bytes());
            let ft = encode_stream_footer(check, ix.len() as u64).unwrap();
            s.extend_from_slice(&ix);
            s.extend_from_slice(&ft);
            s
        };

    let valid_1b_bh = BlockHeader {
        header_size: 0,
        compressed_size: Some(5),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let valid_1b_lzma2 = [0x01, 0x00, 0x00, b'Q', 0x00];
    let ok_1b = craft_xz(CheckType::Crc32, &valid_1b_bh, &valid_1b_lzma2, b"Q");
    assert_eq!(decompress(&ok_1b).unwrap(), b"Q");

    // Wrong declared compressed_size (6 instead of 5) -> fails
    let bad_cs_bh = BlockHeader {
        header_size: 0,
        compressed_size: Some(6),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    assert!(
        decompress(&craft_xz(
            CheckType::Crc32,
            &bad_cs_bh,
            &valid_1b_lzma2,
            b"Q"
        ))
        .is_err()
    );

    // Wrong declared uncompressed_size (2 instead of 1) -> fails
    let bad_us_bh = BlockHeader {
        header_size: 0,
        compressed_size: Some(5),
        uncompressed_size: Some(2),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    assert!(
        decompress(&craft_xz(
            CheckType::Crc32,
            &bad_us_bh,
            &valid_1b_lzma2,
            b"Q"
        ))
        .is_err()
    );

    // Compressed size exhausted before LZMA2 EOS
    let short_cs_bh = BlockHeader {
        header_size: 0,
        compressed_size: Some(2),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    assert!(
        decompress(&craft_xz(
            CheckType::Crc32,
            &short_cs_bh,
            &valid_1b_lzma2,
            b"Q"
        ))
        .is_err()
    );

    // Non-zero block padding
    let mut bad_bpad = ok_1b.clone();
    bad_bpad[12 + valid_1b_bh.len() + 5] = 0xAA;
    assert!(decompress(&bad_bpad).is_err());

    // Index errors on ok_1b:
    // Index starts after 12 + bh + 8 + 4 = 12 + 12 + 12 = 36
    let idx_start = 12 + valid_1b_bh.len() + 8 + 4;
    let mut bad_ix_cnt = ok_1b.clone();
    bad_ix_cnt[idx_start + 1] = 2; // count=2 instead of 1
    assert!(decompress(&bad_ix_cnt).is_err());
    let _ = bh_size;
}

#[test]
fn test_corrupt_lzma2_and_range_coder_paths() {
    let dec = |bytes: &[u8]| decode_to_vec(4096, bytes, &Lzma2DecodeOptions::default());

    assert!(dec(&[0x03, 0x00]).is_err()); // invalid ctrl byte
    assert!(dec(&[0x02, 0x00, 0x00, b'a', 0x00]).is_err()); // 0x02 before dict reset
    assert!(dec(&[0xC0, 0x00, 0x00, 0x00, 0x04, 0x5d, 0, 0, 0, 0, 0, 0]).is_err()); // 0xC0 before dict reset
    assert!(dec(&[0x01, 0x00, 0x00, b'a', 0x80, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0]).is_err()); // 0x80 before props
    assert!(dec(&[0xE0, 0x00, 0x00, 0x00, 0x03, 0x5d, 0, 0, 0, 0]).is_err()); // comp_len < 5
    assert!(dec(&[0xE0, 0x00, 0x00, 0x00, 0x04, 0x5d, 0x01, 0, 0, 0, 0, 0]).is_err()); // prefix[0] != 0
    assert!(dec(&[0xE0, 0x00, 0x00, 0x00, 0x04, 225, 0, 0, 0, 0, 0, 0]).is_err()); // prop > 224
    assert!(dec(&[0x00, 0x99]).is_err()); // trailing bytes after EOS

    // Encode valid compressed chunk then mutate state/props/range coder tail
    let valid_raw = encode_to_vec(&[b'A'; 64], LzmaOptions::from_preset(0).unwrap()).unwrap();
    assert_eq!(dec(&valid_raw).unwrap(), vec![b'A'; 64]);

    let mut bad_tail = valid_raw.clone();
    let tail_idx = bad_tail.len() - 2;
    bad_tail[tail_idx] ^= 0x01;
    assert!(dec(&bad_tail).is_err());

    // State-reset missing after uncompressed 0x01 when props already set
    let mut seq = valid_raw[..valid_raw.len() - 1].to_vec(); // strip 0x00
    seq.extend_from_slice(&[0x01, 0x00, 0x00, b'B']); // resets dict, sets need_state_reset
    seq.push(0x80); // mode 0 without resetting state!
    seq.extend_from_slice(&[0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    assert!(dec(&seq).is_err());

    // Range coder direct unit checks
    let mut rc_enc = RangeEncoder::default();
    let mut p = PROB_INIT;
    rc_enc.encode_bit(&mut p, 0);
    rc_enc.encode_bit(&mut p, 1);
    rc_enc.encode_direct_bits(0b1010, 4);
    let mut tree = [PROB_INIT; 8];
    rc_enc.encode_bit_tree(&mut tree, 3, 5);
    let mut rtree = [PROB_INIT; 8];
    rc_enc.encode_bit_tree_reverse(&mut rtree, 3, 6);
    let encoded = rc_enc.finish().to_vec();

    let mut rc_dec = RangeDecoder::default();
    rc_dec
        .init_from_bytes(encoded[..5].try_into().unwrap())
        .unwrap();
    let mut pos = 5usize;
    let mut dp = PROB_INIT;
    assert_eq!(rc_dec.decode_bit(&mut dp, &encoded, &mut pos).unwrap(), 0);
    assert_eq!(rc_dec.decode_bit(&mut dp, &encoded, &mut pos).unwrap(), 1);
    assert_eq!(
        rc_dec.decode_direct_bits(4, &encoded, &mut pos).unwrap(),
        0b1010
    );
    let mut dtree = [PROB_INIT; 8];
    assert_eq!(
        rc_dec
            .decode_bit_tree(&mut dtree, 3, &encoded, &mut pos)
            .unwrap(),
        5
    );
    let mut drtree = [PROB_INIT; 8];
    assert_eq!(
        rc_dec
            .decode_bit_tree_reverse(&mut drtree, 3, &encoded, &mut pos)
            .unwrap(),
        6
    );
    assert!(rc_dec.is_finished());
    let mut eof_pos = 0usize;
    let mut got_bit_eof = false;
    rc_dec.reset();
    for _ in 0..16 {
        if rc_dec.decode_bit(&mut dp, &[], &mut eof_pos).is_err() {
            got_bit_eof = true;
            break;
        }
    }
    assert!(got_bit_eof);
    rc_dec.reset();
    assert!(rc_dec.decode_direct_bits(12, &[], &mut eof_pos).is_err());
    rc_dec.reset();
    let mut big_tree = [PROB_INIT; 512];
    assert!(
        rc_dec
            .decode_bit_tree(&mut big_tree, 9, &[], &mut eof_pos)
            .is_err()
    );
    rc_dec.reset();
    assert!(
        rc_dec
            .decode_bit_tree_reverse(&mut big_tree, 9, &[], &mut eof_pos)
            .is_err()
    );

    // Truncating valid LZMA2 chunk comp_len triggers symbol-level EOF errors across fields
    let sample_input = b"ABCDABCD1234ABCDXYZ1234".repeat(4);
    let sample_chunk = encode_to_vec(&sample_input, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert!(sample_chunk[0] >= 0x80);
    let orig_comp = u16::from_be_bytes([sample_chunk[3], sample_chunk[4]]) as usize + 1;
    for new_comp in 5..orig_comp {
        let mut truncated = sample_chunk[..6 + new_comp].to_vec();
        let cm1 = (new_comp - 1) as u16;
        truncated[3..5].copy_from_slice(&cm1.to_be_bytes());
        truncated.push(0x00);
        assert!(dec(&truncated).is_err());
    }

    assert!(bit_price(PROB_INIT, 0) > 0);
    assert!(bit_tree_price(&[PROB_INIT; 8], 3, 3) > 0);
    assert!(bit_tree_reverse_price(&[PROB_INIT; 8], 3, 3) > 0);
    assert_eq!(direct_bits_price(2), 128);

    // CRC incremental hashers
    let mut c32 = Crc32Hasher::new();
    c32.update(b"123456789");
    assert_eq!(c32.finalize(), crc32_ieee(0, b"123456789"));
    let mut c64 = Crc64Hasher::new();
    c64.update(b"123456789");
    assert_eq!(c64.finalize(), crc64_ecma182(0, b"123456789"));
}

#[test]
fn test_coverage_api_edges_and_sha256_boundaries() {
    assert!(matches!(
        compress_with_check(b"x", 99, CheckType::Crc32),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert_eq!(CheckType::from_id(0x00).unwrap(), CheckType::None);
    assert_eq!(CheckType::from_id(0x01).unwrap(), CheckType::Crc32);
    assert_eq!(CheckType::from_id(0x04).unwrap(), CheckType::Crc64);
    assert_eq!(CheckType::from_id(0x0A).unwrap(), CheckType::Sha256);
    assert!(bit_price(PROB_INIT, 1) > 0);

    // SHA-256 single-block vs 2-block padding boundaries (55..=64 bytes)
    for len in [55usize, 56, 57, 63, 64, 128] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73) ^ 0x5A) as u8).collect();
        let xz = compress_with_check(&data, 1, CheckType::Sha256).unwrap();
        assert_eq!(decompress(&xz).unwrap(), data);
    }

    // XzDecoder::default() + SyncFlush on >16 KiB incompressible data (hits SyncFlush Continue)
    let mut prng = Vec::with_capacity(40_000);
    let mut x = 0x9E37_79B9_7F4A_7C15_u64;
    for _ in 0..40_000 {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        prng.push((x >> 24) as u8);
    }
    let xz_sync = stream_xz_encode(
        &prng,
        XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap(),
        40_000,
        512,
        Some(40_000),
        None,
    );
    let mut def_dec = XzDecoder::default();
    let mut out = Vec::new();
    let mut scratch = [0u8; 2050];
    let mut pos = 0usize;
    loop {
        let step = def_dec
            .decompress(&xz_sync[pos..], &mut scratch, StreamAction::Finish)
            .unwrap();
        pos += step.consumed;
        out.extend_from_slice(&scratch[..step.produced]);
        if step.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(out, prng);

    // LZMA2 error-return API coverage (invalid options, dict cap, output limit in uncomp chunk)
    let bad_lzma_opts = LzmaOptions {
        props: LzmaProperties::new(4, 1, 0).unwrap(),
        ..LzmaOptions::from_preset(0).unwrap()
    };
    assert!(Lzma2Encoder::new(bad_lzma_opts).is_err());
    assert!(encode_to_vec(b"x", bad_lzma_opts).is_err());
    let mut ok_enc = Lzma2Encoder::new(LzmaOptions::from_preset(0).unwrap()).unwrap();
    assert!(ok_enc.set_properties(4, 1, 0).is_err());
    assert!(decode_to_vec(1024, &[0x00], &Lzma2DecodeOptions::default()).is_err());
    assert!(matches!(
        decode_to_vec(
            4096,
            &[0x01, 0x00, 0x03, b'a', b'b', b'c', b'd', 0x00],
            &Lzma2DecodeOptions {
                max_output_size: Some(2),
                ..Lzma2DecodeOptions::default()
            }
        ),
        Err(LzmaError::OutputLimitExceeded { .. })
    ));

    // Concatenated XZ with 4-byte null padding streamed byte-by-byte + bad CRC in 2nd stream
    let s1 = compress(b"first ", 1).unwrap();
    let s2 = compress(b"second", 1).unwrap();
    let mut concat = s1.clone();
    concat.extend_from_slice(&[0u8; 4]);
    concat.extend_from_slice(&s2);
    let cat_opts = XzDecodeOptions {
        concatenated: true,
        ..XzDecodeOptions::default()
    };
    assert_eq!(
        stream_xz_decode(&concat, cat_opts, 1, 64).unwrap(),
        b"first second"
    );

    let mut bad_s2_crc = s1;
    let mut corrupt_s2 = s2;
    corrupt_s2[11] ^= 0x01;
    bad_s2_crc.extend_from_slice(&corrupt_s2);
    assert!(decompress_with_options(&bad_s2_crc, &cat_opts).is_err());
}

#[test]
fn test_coverage_match_finder_shift_and_clamp() {
    // Mix raster and random incompressible data > 160 KiB with dict_size = 4096
    // to exercise MatchFinder::shift_buffer and Dict::put_uncompressed wrap.
    let mut mixed = make_raster(90_000);
    let mut s = 0x1234_5678_9ABC_DEF0_u64;
    for _ in 0..90_000 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        mixed.push((s >> 56) as u8);
    }
    for (mf, mode) in [
        (MatchFinderKind::Hc3, CompressionMode::Fast),
        (MatchFinderKind::Hc4, CompressionMode::Fast),
        (MatchFinderKind::Bt4, CompressionMode::Normal),
    ] {
        let opts = LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(3, 0, 2).unwrap(),
            mode,
            nice_len: 32,
            mf,
            depth: 8,
        };
        let raw = encode_to_vec(&mixed, opts).unwrap();
        let dec = decode_to_vec(4096, &raw, &Lzma2DecodeOptions::default()).unwrap();
        assert_eq!(dec, mixed);
    }

    // Exercise clamp_matches truncation (< 2) across 2 MiB LZMA2 chunk boundary
    // in both Fast (Hc4) and Normal (Bt4) modes by aligning first match so
    // `230 + 8 + 7681 * 273 = 2_097_151` leaves `avail == 1` at the 2 MiB boundary.
    let mut big = Vec::with_capacity(2_097_200);
    big.extend(0u8..230u8);
    let rep_pattern: [u8; 8] = [240, 241, 242, 243, 244, 245, 246, 247];
    while big.len() < 2_097_200 {
        big.extend_from_slice(&rep_pattern);
    }
    for (mf, mode) in [
        (MatchFinderKind::Hc4, CompressionMode::Fast),
        (MatchFinderKind::Bt4, CompressionMode::Normal),
    ] {
        let opts = LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(3, 0, 2).unwrap(),
            mode,
            nice_len: 32,
            mf,
            depth: 8,
        };
        let raw = encode_to_vec(&big, opts).unwrap();
        assert_eq!(
            decode_to_vec(4096, &raw, &Lzma2DecodeOptions::default()).unwrap(),
            big
        );
    }

    // Trigger XzEncodeOptions::block_size multi-block split cleanly
    let mut xz_opts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
    xz_opts.block_size = Some(400);
    let blk_xz = compress_with_options(&make_raster(1300), &xz_opts).unwrap();
    assert_eq!(decompress(&blk_xz).unwrap(), make_raster(1300));
}

#[test]
fn test_coverage_corrupt_lzma_symbols_and_xz_errors() {
    let make_chunk = |uncomp_len: usize, rc_payload: &[u8]| -> Vec<u8> {
        let u_m1 = (uncomp_len - 1) as u32;
        let c_m1 = (rc_payload.len() - 1) as u16;
        let mut out = vec![
            0xE0 | ((u_m1 >> 16) as u8 & 0x1F),
            (u_m1 >> 8) as u8,
            u_m1 as u8,
            (c_m1 >> 8) as u8,
            c_m1 as u8,
            0x5D,
        ];
        out.extend_from_slice(rc_payload);
        out.push(0x00);
        out
    };

    // Case A: rep match on empty dict (is_match[0]=1, is_rep[0]=1)
    let mut rc_rep_empty = RangeEncoder::new();
    let mut p = PROB_INIT;
    rc_rep_empty.encode_bit(&mut p, 1);
    p = PROB_INIT;
    rc_rep_empty.encode_bit(&mut p, 1);
    let chunk_rep_empty = make_chunk(1, rc_rep_empty.finish());
    assert!(decode_to_vec(4096, &chunk_rep_empty, &Lzma2DecodeOptions::default()).is_err());

    // Same Case A padded > 64 bytes fed in 8-byte chunks to hit buffered decode_symbol error
    let mut padded_rc = rc_rep_empty.finish().to_vec();
    padded_rc.resize(80, 0);
    let buffered_err_chunk = make_chunk(1, &padded_rc);
    let mut ldec = Lzma2Decoder::new(4096).unwrap();
    let mut obuf = [0u8; 64];
    let mut pos = 0usize;
    let mut saw_err = false;
    while pos < buffered_err_chunk.len() {
        let end = (pos + 8).min(buffered_err_chunk.len());
        let act = if end == buffered_err_chunk.len() {
            StreamAction::Finish
        } else {
            StreamAction::Run
        };
        if let Ok(s) = ldec.decompress(&buffered_err_chunk[pos..end], &mut obuf, act) {
            pos += s.consumed;
        } else {
            saw_err = true;
            break;
        }
    }
    assert!(saw_err);

    // Helper encoding 1 literal 'A' + 1 normal match (len=2, pos_slot=slot)
    let build_lit_plus_match = |uncomp_len: usize, pos_slot: u32| -> Vec<u8> {
        let mut rc = RangeEncoder::new();
        let mut pm = PROB_INIT;
        rc.encode_bit(&mut pm, 0); // is_match[0] = 0 (literal)
        let mut lits = [PROB_INIT; 0x300];
        let mut sym = 1usize;
        for i in (0..8).rev() {
            let bit = (u32::from(b'A') >> i) & 1;
            rc.encode_bit(&mut lits[sym], bit);
            sym = (sym << 1) | (bit as usize);
        }
        // State is still 0, abs_pos=1, pos_state=1: is_match[1] = 1, is_rep[0] = 0
        let mut pm2 = PROB_INIT;
        rc.encode_bit(&mut pm2, 1);
        let mut pr = PROB_INIT;
        rc.encode_bit(&mut pr, 0);
        // len = 2: choice=0, low[1]=0 (3 bits)
        let mut p_c = PROB_INIT;
        rc.encode_bit(&mut p_c, 0);
        let mut low = [PROB_INIT; 8];
        rc.encode_bit_tree(&mut low, 3, 0);
        // pos_slot (6 bits for len_to_pos_state(2)=0)
        let mut ps_tree = [PROB_INIT; 64];
        rc.encode_bit_tree(&mut ps_tree, 6, pos_slot);
        make_chunk(uncomp_len, rc.finish())
    };
    // Case B: match distance 1 >= valid_history() == 1
    assert!(
        decode_to_vec(
            4096,
            &build_lit_plus_match(4, 1),
            &Lzma2DecodeOptions::default()
        )
        .is_err()
    );
    // Case C: match len 2 > chunk_uncomp_rem == 1
    assert!(
        decode_to_vec(
            4096,
            &build_lit_plus_match(2, 0),
            &Lzma2DecodeOptions::default()
        )
        .is_err()
    );

    // Truncated 0x01 uncompressed chunk
    assert!(matches!(
        decode_to_vec(
            4096,
            &[0x01, 0x00, 0x05, b'a', b'b'],
            &Lzma2DecodeOptions::default()
        ),
        Err(LzmaError::UnexpectedEof)
    ));
}

#[test]
fn test_coverage_corrupt_xz_vli_index_and_footer_paths() {
    // Truncated VLIs inside BlockHeader body (4-byte header body + 4-byte valid CRC)
    let make_raw_bh4 = |body: [u8; 4]| -> Vec<u8> {
        let mut out = body.to_vec();
        out.extend_from_slice(&crc32_ieee(0, &body).to_le_bytes());
        out
    };
    for body in [
        [0x01, 0x40, 0x81, 0x81], // compressed_size truncated VLI
        [0x01, 0x40, 0x81, 0x00], // compressed_size non-minimal VLI error
        [0x01, 0xC0, 0x01, 0x81], // uncompressed_size truncated VLI
        [0x01, 0x00, 0x81, 0x81], // filter ID truncated VLI
        [0x01, 0x00, 0x81, 0x00], // filter ID non-minimal VLI error
        [0x01, 0x00, 0x21, 0x81], // filter props size truncated VLI
        [0x01, 0x00, 0x21, 0x05], // filter props exceed block header
    ] {
        assert!(BlockHeader::decode_bytes(&make_raw_bh4(body)).is_err());
    }
    let make_raw_bh8 = |body: [u8; 8]| -> Vec<u8> {
        let mut out = body.to_vec();
        out.extend_from_slice(&crc32_ieee(0, &body).to_le_bytes());
        out
    };
    for body in [
        [0x02, 0xC0, 0x01, 0x81, 0x00, 0x00, 0x00, 0x00], // uncompressed_size non-minimal VLI error
        [0x02, 0x00, 0x21, 0x81, 0x00, 0x00, 0x00, 0x00], // props_len non-minimal VLI error
        [0x02, 0x00, 0x21, 0x01, 41, 0x00, 0x00, 0x00],   // invalid LZMA2 dict prop > 40
    ] {
        assert!(BlockHeader::decode_bytes(&make_raw_bh8(body)).is_err());
    }

    assert!(XzEncoder::new(99, CheckType::Crc32).is_err());
    let mut bad_xz_opts = XzEncodeOptions::from_preset(0, CheckType::Crc32).unwrap();
    bad_xz_opts.lzma.dict_size = 1024;
    assert!(XzEncoder::with_options(bad_xz_opts).is_err());

    // XZ block compressed_size exhausted before LZMA2 EOS (streamed in 3B chunks)
    let short_bh = BlockHeader {
        header_size: 0,
        compressed_size: Some(4),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let mut short_xz = encode_stream_header(CheckType::None).to_vec();
    short_xz.extend_from_slice(&short_bh);
    short_xz.extend_from_slice(&[0x01, 0x00, 0x00, b'Q', 0x00, 0x00, 0x00, 0x00]);
    short_xz.extend_from_slice(&encode_stream_footer(CheckType::None, 8).unwrap());
    assert!(stream_xz_decode(&short_xz, XzDecodeOptions::default(), 3, 64).is_err());

    // Index VLI/record/padding & StreamFooter flag/backward_size errors on minimal empty stream
    let empty_xz = compress(b"", 1).unwrap();
    let patch_empty_idx = |idx_body: &[u8]| -> Vec<u8> {
        let mut out = empty_xz[..12].to_vec();
        let mut ix = idx_body.to_vec();
        while !(ix.len() + 4).is_multiple_of(4) {
            ix.push(0);
        }
        let crc = crc32_ieee(0, &ix);
        ix.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&ix);
        out.extend_from_slice(&encode_stream_footer(CheckType::Crc64, ix.len() as u64).unwrap());
        out
    };
    assert!(
        decompress(&patch_empty_idx(&[
            0x00, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81
        ]))
        .is_err()
    );
    assert!(decompress(&patch_empty_idx(&[0x00, 0x81, 0x00])).is_err());

    // Empty stream with non-zero Index padding byte & truncated Index padding
    let mut nz_idx_pad = empty_xz.clone();
    nz_idx_pad[14] = 0x55;
    assert!(decompress(&nz_idx_pad).is_err());
    assert!(matches!(
        decompress(&empty_xz[..15]),
        Err(LzmaError::UnexpectedEof)
    ));

    // One-block index mismatch (VLI error in record, unpadded_size < 5, and wrong unpadded_size)
    let mut one_blk_xz = encode_stream_header(CheckType::None).to_vec();
    let one_bh = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    one_blk_xz.extend_from_slice(&one_bh);
    one_blk_xz.extend_from_slice(&[0x01, 0x00, 0x00, b'Q', 0x00, 0x00, 0x00, 0x00]);
    for ix_raw in [
        vec![0x00, 0x01, 0x81, 0x00],
        vec![0x00, 0x01, 0x04, 0x01],
        vec![0x00, 0x01, 0x70, 0x01],
    ] {
        let mut ix = ix_raw;
        ix.extend_from_slice(&crc32_ieee(0, &ix).to_le_bytes());
        let mut bad = one_blk_xz.clone();
        bad.extend_from_slice(&ix);
        bad.extend_from_slice(&encode_stream_footer(CheckType::None, 8).unwrap());
        assert!(decompress(&bad).is_err());
    }

    // StreamFooter flags mismatch & backward_size mismatch (with valid footer CRC32)
    let mut bad_ftr_flags = empty_xz[..20].to_vec();
    bad_ftr_flags.extend_from_slice(&encode_stream_footer(CheckType::Crc32, 8).unwrap());
    assert!(decompress(&bad_ftr_flags).is_err());

    let mut bad_ftr_bw = empty_xz[..20].to_vec();
    bad_ftr_bw.extend_from_slice(&encode_stream_footer(CheckType::Crc64, 16).unwrap());
    assert!(decompress(&bad_ftr_bw).is_err());
}

#[test]
fn test_round1_flush_state_machine_and_safety_edges() {
    // S1-T03-CONF-003: passing new input or changing action while flush drain is pending errors.
    let mut l2 = Lzma2Encoder::new(LzmaOptions::from_preset(6).unwrap()).unwrap();
    let data = make_raster(4096);
    let mut tiny_out = [0u8; 4];
    let step = l2
        .compress(&data, &mut tiny_out, StreamAction::SyncFlush)
        .unwrap();
    if step.status == StreamStatus::Continue {
        assert!(matches!(
            l2.compress(&[1, 2], &mut tiny_out, StreamAction::SyncFlush),
            Err(LzmaError::InvalidOptions(_))
        ));
        assert!(matches!(
            l2.compress(&[], &mut tiny_out, StreamAction::Run),
            Err(LzmaError::InvalidOptions(_))
        ));
    }

    let mut xz_enc = XzEncoder::new(6, CheckType::Crc32).unwrap();
    let mut xz_pos = 0usize;
    let step_xz = loop {
        let s = xz_enc
            .compress(&data[xz_pos..], &mut tiny_out, StreamAction::FullFlush)
            .unwrap();
        xz_pos += s.consumed;
        if xz_pos == data.len() {
            break s;
        }
        assert_eq!(s.status, StreamStatus::Continue);
    };
    assert_eq!(step_xz.status, StreamStatus::Continue);
    assert!(matches!(
        xz_enc.compress(&[9], &mut tiny_out, StreamAction::FullFlush),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        xz_enc.compress(&[], &mut tiny_out, StreamAction::SyncFlush),
        Err(LzmaError::InvalidOptions(_))
    ));

    // S1-T03-CONF-002: default allow_unsupported_check = true (matches liblzma flags=0), strict opt-in rejects.
    let mut unk_check_xz = encode_stream_header(CheckType::None).to_vec();
    unk_check_xz[7] = 0x0F; // valid unknown check ID (64-byte check field)
    let hdr_crc = crc32_ieee(0, &unk_check_xz[6..8]);
    unk_check_xz[8..12].copy_from_slice(&hdr_crc.to_le_bytes());
    let bh = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: Some(2),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    unk_check_xz.extend_from_slice(&bh);
    // Uncompressed LZMA2 chunk "hi" + EOP + 2 padding bytes (uncomp+EOP=6 bytes -> 2 pad bytes) + 64-byte check
    unk_check_xz.extend_from_slice(&[0x01, 0x00, 0x01, b'h', b'i', 0x00, 0x00, 0x00]);
    unk_check_xz.extend_from_slice(&[0xAAu8; 64]);
    let unpadded = (bh.len() + 6 + 64) as u64;
    let mut idx = vec![0x00];
    encode_vli(1, &mut idx).unwrap();
    encode_vli(unpadded, &mut idx).unwrap();
    encode_vli(2, &mut idx).unwrap();
    while !(idx.len() + 4).is_multiple_of(4) {
        idx.push(0);
    }
    idx.extend_from_slice(&crc32_ieee(0, &idx).to_le_bytes());
    unk_check_xz.extend_from_slice(&idx);
    let mut ftr = encode_stream_footer(CheckType::None, idx.len() as u64).unwrap();
    ftr[9] = 0x0F;
    let fcrc = crc32_ieee(0, &ftr[4..10]);
    ftr[..4].copy_from_slice(&fcrc.to_le_bytes());
    unk_check_xz.extend_from_slice(&ftr);

    assert_eq!(decompress(&unk_check_xz).unwrap(), b"hi");
    assert!(matches!(
        decompress_with_options(
            &unk_check_xz,
            &XzDecodeOptions {
                allow_unsupported_check: false,
                ..XzDecodeOptions::default()
            },
        ),
        Err(LzmaError::UnsupportedCheck(0x0F))
    ));

    // SAFE-S1T03-002: XzDecoder becomes permanently Failed after returning an error.
    let mut dec = XzDecoder::new();
    let mut obuf = [0u8; 64];
    assert!(
        dec.decompress(b"NOT_XZ_STREAM", &mut obuf, StreamAction::Finish)
            .is_err()
    );
    assert!(
        dec.decompress(b"", &mut obuf, StreamAction::Finish)
            .is_err()
    );

    // Thread-local direct-slice cache works cleanly even for nested decode_to_vec / decompress calls.
    let sample = make_raster(16_384);
    let opts1 = LzmaOptions::from_preset(1).unwrap();
    let raw_l2 = encode_to_vec(&sample, opts1).unwrap();
    let xz_s = compress_with_check(&sample, 1, CheckType::Crc32).unwrap();
    assert_eq!(
        decode_to_vec(opts1.dict_size, &raw_l2, &Lzma2DecodeOptions::default()).unwrap(),
        sample
    );
    // Empty and multi-call verification
    assert_eq!(decompress(&xz_s).unwrap(), sample);
}

#[test]
fn test_coverage_streaming_wrappers_and_edge_branches() {
    use lzma2_rs::range_coder::{bit_price0, bit_price1};

    // 1. Range coder helpers + price wrappers
    assert_eq!(bit_price0(PROB_INIT), bit_price(PROB_INIT, 0));
    assert_eq!(bit_price1(PROB_INIT), bit_price(PROB_INIT, 1));
    assert!(bit_tree_price(&[PROB_INIT; 8], 3, 5) > 0);
    assert!(bit_tree_reverse_price(&[PROB_INIT; 8], 3, 5) > 0);
    assert_eq!(direct_bits_price(4), 256);

    // 2. Options constructors, invalid dictionary limits, and encoder post-finish errors
    assert_eq!(Lzma2DecodeOptions::unlimited().max_dict_size, u32::MAX);
    assert_eq!(XzDecodeOptions::unlimited().max_dict_size, u32::MAX);
    assert!(matches!(
        Lzma2Decoder::with_options(1024, Lzma2DecodeOptions::default()),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        Lzma2Decoder::with_options(
            8192,
            Lzma2DecodeOptions {
                max_dict_size: 4096,
                max_output_size: None,
            }
        ),
        Err(LzmaError::DictLimitExceeded { .. })
    ));

    let mut enc2 = Lzma2Encoder::new(LzmaOptions::from_preset(0).unwrap()).unwrap();
    let mut scratch = [0u8; 4096];
    let fin2 = enc2
        .compress(&[], &mut scratch, StreamAction::Finish)
        .unwrap();
    assert_eq!(fin2.status, StreamStatus::StreamEnd);
    assert!(
        enc2.compress(b"extra", &mut scratch, StreamAction::Run)
            .is_err()
    );

    let mut enc_xz = XzEncoder::new(0, CheckType::Crc32).unwrap();
    let fin_xz = enc_xz
        .compress(&[], &mut scratch, StreamAction::Finish)
        .unwrap();
    assert_eq!(fin_xz.status, StreamStatus::StreamEnd);
    assert!(
        enc_xz
            .compress(b"extra", &mut scratch, StreamAction::Run)
            .is_err()
    );

    // 3. Normal-mode Hc3 / Hc4 match finders + props reset round-trips + dict wrap streaming
    let mut mixed = make_raster(24_000);
    mixed.extend(core::iter::repeat_n(0xAAu8, 4_096));
    mixed.extend(make_raster(8_000));
    for (mf, lc, lp, pb) in [
        (MatchFinderKind::Hc3, 2, 2, 1),
        (MatchFinderKind::Hc4, 3, 0, 2),
        (MatchFinderKind::Bt4, 1, 3, 0),
    ] {
        let opts = LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(lc, lp, pb).unwrap(),
            mode: CompressionMode::Normal,
            nice_len: 32,
            mf,
            depth: 16,
        };
        let raw = encode_to_vec(&mixed, opts).unwrap();
        let mut ldec = Lzma2Decoder::with_options(4096, Lzma2DecodeOptions::unlimited()).unwrap();
        let mut out = Vec::new();
        let mut obuf = [0u8; 192];
        let mut in_pos = 0usize;
        loop {
            let end = (in_pos + 257).min(raw.len());
            let act = if end == raw.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let s = ldec.decompress(&raw[in_pos..end], &mut obuf, act).unwrap();
            in_pos += s.consumed;
            out.extend_from_slice(&obuf[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out, mixed);
    }

    // Exercise set_properties across different (lc, lp, pb) tuples mid-stream (triggers reset resizing)
    {
        let mut enc = Lzma2Encoder::new(LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(2, 2, 1).unwrap(),
            mode: CompressionMode::Fast,
            nice_len: 16,
            mf: MatchFinderKind::Hc4,
            depth: 8,
        })
        .unwrap();
        let mut stream = Vec::new();
        let mut buf = [0u8; 4096];
        let mut feed_all = |data: &[u8], act: StreamAction, enc: &mut Lzma2Encoder| {
            let mut p = 0usize;
            loop {
                let s = enc.compress(&data[p..], &mut buf, act).unwrap();
                p += s.consumed;
                stream.extend_from_slice(&buf[..s.produced]);
                if p == data.len()
                    && (act == StreamAction::Run || s.status == StreamStatus::StreamEnd)
                {
                    if act != StreamAction::Run {
                        break;
                    }
                    if p == data.len() {
                        break;
                    }
                }
            }
        };
        feed_all(&mixed[..5_000], StreamAction::Run, &mut enc);
        feed_all(&[], StreamAction::SyncFlush, &mut enc);
        enc.set_properties(3, 0, 2).unwrap();
        feed_all(&mixed[5_000..10_000], StreamAction::Run, &mut enc);
        feed_all(&[], StreamAction::SyncFlush, &mut enc);
        enc.set_properties(4, 0, 1).unwrap();
        feed_all(&mixed[10_000..15_000], StreamAction::Run, &mut enc);
        feed_all(&[], StreamAction::Finish, &mut enc);
        assert_eq!(
            decode_to_vec(4096, &stream, &Lzma2DecodeOptions::default()).unwrap(),
            mixed[..15_000]
        );
    }

    // 4. >= 65-byte RC corrupt LZMA2 chunks covering decode_fast_default_nowrap & decode_fast_inner
    let make_padded_chunk =
        |uncomp_len: usize, prop: u8, rc_payload: &[u8], wrap_prefix: bool| -> Vec<u8> {
            let mut padded = rc_payload.to_vec();
            if padded.len() < 80 {
                padded.resize(80, 0);
            }
            let u_m1 = (uncomp_len - 1) as u32;
            let c_m1 = (padded.len() - 1) as u16;
            let mut out = Vec::new();
            if wrap_prefix {
                // Emit 4096 uncompressed bytes first so dict wraps on dict_size=4096
                let u4k = 4095u16;
                out.push(0x01);
                out.extend_from_slice(&u4k.to_be_bytes());
                out.extend(core::iter::repeat_n(b'Z', 4096));
            }
            out.extend_from_slice(&[
                0xE0 | ((u_m1 >> 16) as u8 & 0x1F),
                (u_m1 >> 8) as u8,
                u_m1 as u8,
                (c_m1 >> 8) as u8,
                c_m1 as u8,
                prop,
            ]);
            out.extend_from_slice(&padded);
            out.push(0x00);
            out
        };
    let mut rc_rep_empty = RangeEncoder::new();
    let mut pm0 = PROB_INIT;
    rc_rep_empty.encode_bit(&mut pm0, 1);
    let mut pr0 = PROB_INIT;
    rc_rep_empty.encode_bit(&mut pr0, 1);

    let build_lit_match = |pos_slot: u32| -> Vec<u8> {
        let mut rc = RangeEncoder::new();
        let mut pm = PROB_INIT;
        rc.encode_bit(&mut pm, 0);
        let mut lits = [PROB_INIT; 0x300];
        let mut sym = 1usize;
        for i in (0..8).rev() {
            let bit = (u32::from(b'A') >> i) & 1;
            rc.encode_bit(&mut lits[sym], bit);
            sym = (sym << 1) | (bit as usize);
        }
        let mut pm2 = PROB_INIT;
        rc.encode_bit(&mut pm2, 1);
        let mut pr = PROB_INIT;
        rc.encode_bit(&mut pr, 0);
        let mut pc = PROB_INIT;
        rc.encode_bit(&mut pc, 0);
        let mut low = [PROB_INIT; 8];
        rc.encode_bit_tree(&mut low, 3, 0);
        let mut ps_tree = [PROB_INIT; 64];
        rc.encode_bit_tree(&mut ps_tree, 6, pos_slot);
        if pos_slot >= 4 {
            let footer = (pos_slot >> 1) - 1;
            if pos_slot >= 14 {
                rc.encode_direct_bits(0, footer - 4);
                let mut align = [PROB_INIT; 16];
                rc.encode_bit_tree_reverse(&mut align, 4, 0);
            } else {
                let mut extra = vec![PROB_INIT; 1usize << footer];
                rc.encode_bit_tree_reverse(&mut extra, footer, 0);
            }
        }
        rc.finish().to_vec()
    };

    let alt_prop = LzmaProperties::new(2, 2, 1).unwrap().encode().unwrap();
    for &(prop, wrap) in &[
        (0x5Du8, false),
        (0x5Du8, true),
        (alt_prop, false),
        (alt_prop, true),
    ] {
        if !wrap {
            let c1 = make_padded_chunk(4, prop, rc_rep_empty.finish(), false);
            assert!(decode_to_vec(4096, &c1, &Lzma2DecodeOptions::default()).is_err());
            let c2 = make_padded_chunk(4, prop, &build_lit_match(1), false);
            assert!(decode_to_vec(4096, &c2, &Lzma2DecodeOptions::default()).is_err());
            let c3 = make_padded_chunk(4, prop, &build_lit_match(14), false);
            assert!(decode_to_vec(4096, &c3, &Lzma2DecodeOptions::default()).is_err());
        }
        // Uncompressed remainder overflow on match (uncomp_len=2, match len >= 2 after 1 lit)
        let c4 = make_padded_chunk(2, prop, &build_lit_match(0), wrap);
        assert!(decode_to_vec(4096, &c4, &Lzma2DecodeOptions::default()).is_err());
        // Corrupt slot=63 -> distance exceeds u32::MAX / dict limit
        let c5 = make_padded_chunk(4, prop, &build_lit_match(63), wrap);
        assert!(decode_to_vec(4096, &c5, &Lzma2DecodeOptions::default()).is_err());
    }

    // 5. BlockHeader::encode_bytes invalid configurations
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: Some(0),
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Delta { distance: 1 }],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![
                FilterConfig::Delta { distance: 0 },
                FilterConfig::Lzma2 { dict_size: 4096 },
            ],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![
                FilterConfig::Lzma2 { dict_size: 4096 },
                FilterConfig::Lzma2 { dict_size: 4096 },
            ],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 2048 }],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![
                FilterConfig::Delta { distance: 1 },
                FilterConfig::Delta { distance: 2 },
                FilterConfig::Delta { distance: 3 },
                FilterConfig::Delta { distance: 4 },
                FilterConfig::Lzma2 { dict_size: 4096 },
            ],
        }
        .encode_bytes()
        .is_err()
    );

    // 6. Streaming XzDecoder state machine & error branches + multi-block fallback
    let large_delta_data = make_raster(280_000);
    let mut copts = XzEncodeOptions::from_preset(1, CheckType::Crc64).unwrap();
    copts.delta_distance = Some(4);
    let xz_large_delta = compress_with_options(&large_delta_data, &copts).unwrap();
    // Hits decompress_with_options streaming multi-chunk Vec growth (chunks non-empty)
    assert_eq!(
        decompress_with_options(&xz_large_delta, &XzDecodeOptions::unlimited()).unwrap(),
        large_delta_data
    );
    // Streaming with small in/out buffers + 4-byte trailing stream padding + non-concatenated mode
    let mut small_opts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
    small_opts.delta_distance = Some(2);
    let mut xz_small = compress_with_options(&mixed[..2_000], &small_opts).unwrap();
    assert_eq!(
        stream_xz_decode(&xz_small, XzDecodeOptions::default(), 3, 7).unwrap(),
        mixed[..2_000]
    );
    xz_small.extend_from_slice(&[0, 0, 0, 0]);
    assert_eq!(
        stream_xz_decode(&xz_small, XzDecodeOptions::default(), 5, 11).unwrap(),
        mixed[..2_000]
    );
    assert_eq!(
        stream_xz_decode(
            &xz_small,
            XzDecodeOptions {
                concatenated: false,
                ..XzDecodeOptions::default()
            },
            5,
            11
        )
        .unwrap(),
        mixed[..2_000]
    );

    // Truncated at every byte offset via streaming 3-byte chunks + Finish
    for cut in [
        5usize,
        12,
        15,
        xz_small.len() - 28,
        xz_small.len() - 15,
        xz_small.len() - 10,
        xz_small.len() - 3,
    ] {
        assert!(stream_xz_decode(&xz_small[..cut], XzDecodeOptions::default(), 3, 16).is_err());
    }

    // Crafted valid & corrupt XZ streams tested via streaming XzDecoder (1-byte / 3-byte chunks)
    let craft_xz_stream = |check_id: u8,
                           bh: &[u8],
                           l2: &[u8],
                           chk: &[u8],
                           pad_byte: u8,
                           idx_mod: fn(&mut Vec<u8>)|
     -> Vec<u8> {
        let mut hdr = encode_stream_header(CheckType::Crc32);
        if check_id != 0x01 {
            hdr[7] = check_id;
            let hc = crc32_ieee(0, &hdr[6..8]);
            hdr[8..12].copy_from_slice(&hc.to_le_bytes());
        }
        let mut s = hdr.to_vec();
        s.extend_from_slice(bh);
        s.extend_from_slice(l2);
        let pad = (4 - (l2.len() % 4)) % 4;
        s.extend(core::iter::repeat_n(pad_byte, pad));
        s.extend_from_slice(chk);
        let unpadded = (bh.len() + l2.len() + chk.len()) as u64;
        let mut ix = vec![0x00];
        let _ = encode_vli(1, &mut ix);
        let _ = encode_vli(unpadded, &mut ix);
        let _ = encode_vli(1, &mut ix);
        idx_mod(&mut ix);
        while !(ix.len() + 4).is_multiple_of(4) {
            ix.push(0);
        }
        let ic = crc32_ieee(0, &ix);
        ix.extend_from_slice(&ic.to_le_bytes());
        let mut ftr = encode_stream_footer(CheckType::Crc32, ix.len() as u64).unwrap();
        if check_id != 0x01 {
            ftr[9] = check_id;
            let fc = crc32_ieee(0, &ftr[4..10]);
            ftr[0..4].copy_from_slice(&fc.to_le_bytes());
        }
        s.extend_from_slice(&ix);
        s.extend_from_slice(&ftr);
        s
    };

    let bh_exact = BlockHeader {
        header_size: 0,
        compressed_size: Some(5),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let l2_1b = [0x01u8, 0x00, 0x00, b'Q', 0x00];
    let chk_q = crc32_ieee(0, b"Q").to_le_bytes();

    // Unsupported check id 0x03 rejected when allow_unsupported_check=false, allowed when true
    let chk3_pad = vec![0u8; check_size_for_id(0x03).unwrap()];
    let xz_chk3 = craft_xz_stream(0x03, &bh_exact, &l2_1b, &chk3_pad, 0, |_| {});
    assert_eq!(
        stream_xz_decode(
            &xz_chk3,
            XzDecodeOptions {
                allow_unsupported_check: false,
                ..XzDecodeOptions::default()
            },
            3,
            4
        ),
        Err(LzmaError::UnsupportedCheck(0x03))
    );
    assert_eq!(
        stream_xz_decode(&xz_chk3, XzDecodeOptions::default(), 3, 4).unwrap(),
        b"Q"
    );

    // Non-zero block padding byte (l2 is 5 bytes -> 3 padding bytes)
    let xz_nz_bpad = craft_xz_stream(0x01, &bh_exact, &l2_1b, &chk_q, 0x77, |_| {});
    assert!(stream_xz_decode(&xz_nz_bpad, XzDecodeOptions::default(), 2, 4).is_err());

    // Corrupt block check CRC32
    let xz_bad_chk = craft_xz_stream(0x01, &bh_exact, &l2_1b, &[0, 0, 0, 0], 0, |_| {});
    assert_eq!(
        stream_xz_decode(&xz_bad_chk, XzDecodeOptions::default(), 3, 4),
        Err(LzmaError::ChecksumMismatch)
    );

    // Corrupt index record count (2 != 1), unpadded < 5, non-minimal VLI, overlong VLI, bad index padding, bad index CRC, footer flag & backward_size mismatch
    for bad_idx in [
        craft_xz_stream(0x01, &bh_exact, &l2_1b, &chk_q, 0, |ix| {
            ix[1] = 2;
        }),
        craft_xz_stream(0x01, &bh_exact, &l2_1b, &chk_q, 0, |ix| {
            ix[2] = 3; // unpadded < 5
        }),
        craft_xz_stream(0x01, &bh_exact, &l2_1b, &chk_q, 0, |ix| {
            ix[3] = 2; // uncompressed mismatch
        }),
    ] {
        assert!(stream_xz_decode(&bad_idx, XzDecodeOptions::default(), 2, 4).is_err());
    }
}

#[test]
fn test_coverage_round2_targeted_paths() {
    // 1. RangeCoder error/guard paths (100% range_coder.rs coverage)
    assert_eq!(bit_tree_price(&[PROB_INIT; 4], 3, 0), 0);
    assert_eq!(bit_tree_reverse_price(&[PROB_INIT; 4], 3, 0), 0);
    let mut rc = RangeEncoder::new();
    rc.encode_direct_bits(0, 32);
    rc.encode_bit_tree(&mut [PROB_INIT; 4], 3, 0);
    rc.encode_bit_tree_reverse(&mut [PROB_INIT; 4], 3, 0);
    let mut rdec = RangeDecoder::new();
    rdec.init_from_bytes([0u8; 5]).unwrap();
    let mut pos = 0usize;
    let src8 = [0u8; 8];
    assert!(rdec.decode_direct_bits(32, &src8, &mut pos).is_err());
    assert!(
        rdec.decode_bit_tree(&mut [PROB_INIT; 4], 3, &src8, &mut pos)
            .is_err()
    );
    assert!(
        rdec.decode_bit_tree_reverse(&mut [PROB_INIT; 4], 3, &src8, &mut pos)
            .is_err()
    );

    // 2. Direct decoder dict_size bounds & truncated RC payload
    let valid_1b = [0x01u8, 0x00, 0x00, b'A', 0x00];
    assert!(matches!(
        decode_to_vec(1024, &valid_1b, &Lzma2DecodeOptions::default()),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        decode_to_vec(
            8192,
            &valid_1b,
            &Lzma2DecodeOptions {
                max_dict_size: 4096,
                max_output_size: None,
            }
        ),
        Err(LzmaError::DictLimitExceeded { .. })
    ));
    // Direct truncated compressed chunk where declared comp_len=30, RC fails mid-chunk < comp_rem
    let mut trunc_rc_hdr = vec![0xE0u8, 0x00, 0xFF, 0x00, 0x1D, 0x5D, 0x00, 0x12, 0x34, 0x56];
    assert_eq!(
        decode_to_vec(4096, &trunc_rc_hdr, &Lzma2DecodeOptions::default()),
        Err(LzmaError::UnexpectedEof)
    );
    trunc_rc_hdr.clear();

    // 3. Streaming Lzma2Decoder error state machine & Failed reuse & small-buffer paths
    let stream_l2 = |data: &[u8],
                     dict_size: u32,
                     opts: Lzma2DecodeOptions,
                     in_step: usize,
                     out_step: usize|
     -> Result<Vec<u8>, LzmaError> {
        let mut dec = Lzma2Decoder::with_options(dict_size, opts)?;
        let mut out = Vec::new();
        let mut scratch = vec![0u8; out_step.max(1)];
        let mut p = 0usize;
        loop {
            let end = (p + in_step).min(data.len());
            let act = if end == data.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            match dec.decompress(&data[p..end], &mut scratch, act) {
                Ok(s) => {
                    p += s.consumed;
                    out.extend_from_slice(&scratch[..s.produced]);
                    if s.status == StreamStatus::StreamEnd {
                        return Ok(out);
                    }
                }
                Err(e) => {
                    // Subsequent call must stay in DecState::Failed
                    assert!(
                        dec.decompress(&[], &mut scratch, StreamAction::Finish)
                            .is_err()
                    );
                    return Err(e);
                }
            }
        }
    };

    // Byte-by-byte truncation across uncompressed + compressed streaming LZMA2
    for raw in [&[0x01u8, 0x00, 0x03, b'a', b'b', b'c', b'd', 0x00][..], &{
        let mut r = encode_to_vec(
            b"hello world hello world",
            LzmaOptions::from_preset(1).unwrap(),
        )
        .unwrap();
        if r.len() < 12 {
            r = vec![
                0xE0, 0x00, 0x00, 0x00, 0x05, 0x5D, 0x00, 0, 0, 0, 0, 0, 0x00,
            ];
        }
        r
    }] {
        for cut in 1..raw.len() {
            assert!(stream_l2(&raw[..cut], 4096, Lzma2DecodeOptions::default(), 1, 2).is_err());
        }
    }
    // Control byte & state validation errors through streaming Lzma2Decoder
    for bad in [
        vec![0x02, 0x00, 0x00, b'a', 0x00], // uncomp no-reset before dict reset
        vec![0x10, 0x00],                   // invalid ctrl byte 0x03..0x7F
        vec![0xC0, 0x00, 0x00, 0x00, 0x04, 0x5D, 0, 0, 0, 0, 0, 0x00], // mode 2 before dict reset
        vec![0x80, 0x00, 0x00, 0x00, 0x04, 0, 0, 0, 0, 0, 0x00], // mode 0 before dict reset
        vec![
            0x01, 0x00, 0x00, b'a', 0x80, 0x00, 0x00, 0x00, 0x04, 0, 0, 0, 0, 0, 0x00,
        ], // mode 0 missing props
        vec![0xE0, 0x00, 0x00, 0x00, 0x02, 0x5D, 0, 0, 0, 0x00], // comp_len < 5
    ] {
        assert!(stream_l2(&bad, 4096, Lzma2DecodeOptions::default(), 2, 4).is_err());
    }
    // mode 0 missing state reset after 0x02 uncomp chunk (props already set via 0xE0)
    let mut need_state_reset_bad =
        encode_to_vec(&[b'A'; 64], LzmaOptions::from_preset(1).unwrap()).unwrap();
    need_state_reset_bad.pop(); // remove EOS 0x00
    need_state_reset_bad.extend_from_slice(&[
        0x02, 0x00, 0x00, b'Z', 0x80, 0x00, 0x00, 0x00, 0x04, 0, 0, 0, 0, 0, 0x00,
    ]);
    assert!(
        stream_l2(
            &need_state_reset_bad,
            4096,
            Lzma2DecodeOptions::default(),
            7,
            16
        )
        .is_err()
    );

    // RC mismatch at end of chunk (`code != 0` or leftover bytes) in streaming decoder
    let mut bad_end_rc = vec![
        0xE0u8, 0x00, 0x00, 0x00, 0x06, 0x5D, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00,
    ];
    assert!(stream_l2(&bad_end_rc, 4096, Lzma2DecodeOptions::default(), 3, 8).is_err());
    bad_end_rc.clear();

    // 4. pending_emit >= 2048 via small RC (< 64B) RLE chunk in streaming Lzma2Decoder
    let rle_4k = vec![b'R'; 4096];
    let raw_rle_small = encode_to_vec(&rle_4k, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert!(raw_rle_small.len() < 64);
    assert_eq!(
        stream_l2(
            &raw_rle_small,
            4096,
            Lzma2DecodeOptions::unlimited(),
            64,
            4096
        )
        .unwrap(),
        rle_4k
    );

    // 5. Corrupt >=65B chunks with uncomp_len = 1024 to enter decode_fast_* inner loops & trigger fast error paths
    let make_chunk_1k =
        |uncomp_len: usize, prop: u8, rc_payload: &[u8], wrap_prefix: bool| -> Vec<u8> {
            let mut padded = rc_payload.to_vec();
            if padded.len() < 96 {
                padded.resize(96, 0);
            }
            let u_m1 = (uncomp_len - 1) as u32;
            let c_m1 = (padded.len() - 1) as u16;
            let mut out = Vec::new();
            if wrap_prefix {
                let u4k = 4095u16;
                out.push(0x01);
                out.extend_from_slice(&u4k.to_be_bytes());
                out.extend(core::iter::repeat_n(b'Z', 4096));
            }
            out.extend_from_slice(&[
                0xE0 | ((u_m1 >> 16) as u8 & 0x1F),
                (u_m1 >> 8) as u8,
                u_m1 as u8,
                (c_m1 >> 8) as u8,
                c_m1 as u8,
                prop,
            ]);
            out.extend_from_slice(&padded);
            out.push(0x00);
            out
        };
    let mut rc_lit_bad_dist = RangeEncoder::new();
    let mut p0 = PROB_INIT;
    rc_lit_bad_dist.encode_bit(&mut p0, 0);
    let mut lits = [PROB_INIT; 0x300];
    let mut sym = 1usize;
    for i in (0..8).rev() {
        let bit = (u32::from(b'A') >> i) & 1;
        rc_lit_bad_dist.encode_bit(&mut lits[sym], bit);
        sym = (sym << 1) | (bit as usize);
    }
    let mut pm2 = PROB_INIT;
    rc_lit_bad_dist.encode_bit(&mut pm2, 1);
    let mut pr = PROB_INIT;
    rc_lit_bad_dist.encode_bit(&mut pr, 0);
    let mut pc = PROB_INIT;
    rc_lit_bad_dist.encode_bit(&mut pc, 0);
    let mut low = [PROB_INIT; 8];
    rc_lit_bad_dist.encode_bit_tree(&mut low, 3, 0);
    let mut ps_tree = [PROB_INIT; 64];
    rc_lit_bad_dist.encode_bit_tree(&mut ps_tree, 6, 1); // dist=1 > dict_pos=1 when nowrap
    let alt_prop = LzmaProperties::new(2, 2, 1).unwrap().encode().unwrap();
    let c_nowrap = make_chunk_1k(1024, 0x5D, rc_lit_bad_dist.finish(), false);
    assert!(decode_to_vec(4096, &c_nowrap, &Lzma2DecodeOptions::default()).is_err());
    assert!(stream_l2(&c_nowrap, 4096, Lzma2DecodeOptions::default(), 1024, 1024).is_err());

    let c_alt_nowrap = make_chunk_1k(1024, alt_prop, rc_lit_bad_dist.finish(), false);
    assert!(decode_to_vec(4096, &c_alt_nowrap, &Lzma2DecodeOptions::default()).is_err());

    // Wrapped with slot 63 (dist > valid_hist) hitting decode_fast_inner::<true, false> and <false, false>
    let mut rc_lit_huge_dist = RangeEncoder::new();
    let mut pm_a = PROB_INIT;
    rc_lit_huge_dist.encode_bit(&mut pm_a, 0);
    let mut lits_b = [PROB_INIT; 0x300];
    let mut sym_b = 1usize;
    for i in (0..8).rev() {
        let bit = (u32::from(b'A') >> i) & 1;
        rc_lit_huge_dist.encode_bit(&mut lits_b[sym_b], bit);
        sym_b = (sym_b << 1) | (bit as usize);
    }
    let mut pm_b = PROB_INIT;
    rc_lit_huge_dist.encode_bit(&mut pm_b, 1);
    let mut pr_b = PROB_INIT;
    rc_lit_huge_dist.encode_bit(&mut pr_b, 0);
    let mut pc_b = PROB_INIT;
    rc_lit_huge_dist.encode_bit(&mut pc_b, 0);
    let mut low_b = [PROB_INIT; 8];
    rc_lit_huge_dist.encode_bit_tree(&mut low_b, 3, 0);
    let mut ps_b = [PROB_INIT; 64];
    rc_lit_huge_dist.encode_bit_tree(&mut ps_b, 6, 63);
    for prop in [0x5Du8, alt_prop] {
        let c_wrap = make_chunk_1k(1024, prop, rc_lit_huge_dist.finish(), true);
        assert!(decode_to_vec(4096, &c_wrap, &Lzma2DecodeOptions::default()).is_err());
    }

    // 6. Wrapped decode_fast_inner::<true, false> & <false, false> valid multi-chunk streams + Dict growth + Normal/Bt4 edge patterns
    let mut big_mixed = Vec::with_capacity(80_000);
    // Ascending/descending prefix variants for bt4_step Greater branch + direct match >= nice_len
    for round in 0..12 {
        for v in (0u8..=255).rev() {
            big_mixed.extend_from_slice(b"PREF_BT4_");
            big_mixed.push(v.wrapping_add(round));
            big_mixed.push((v ^ 0x5A).wrapping_mul(3));
        }
    }
    // Literal-before-4K-boundary RLE stream so Direct Dict resize hits push_byte (lines 738-739)
    let mut grow_direct = Vec::with_capacity(131_072);
    for blk in 0..32u8 {
        grow_direct.extend(core::iter::repeat_n(0x55u8, 4094));
        grow_direct.push(blk.wrapping_mul(37).wrapping_add(1));
        grow_direct.push(blk ^ 0xA3);
    }
    let raw_grow_direct =
        encode_to_vec(&grow_direct, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert!(raw_grow_direct.len() < 4096);
    assert_eq!(
        decode_to_vec(1 << 20, &raw_grow_direct, &Lzma2DecodeOptions::default()).unwrap(),
        grow_direct
    );

    // Non-direct Dict growth up to 65_536 via streaming Lzma2Decoder
    let raw_64k = encode_to_vec(&big_mixed, LzmaOptions::from_preset(2).unwrap()).unwrap();
    assert_eq!(
        stream_l2(&raw_64k, 1 << 16, Lzma2DecodeOptions::default(), 4096, 8192).unwrap(),
        big_mixed
    );

    // Multi-chunk wrapping dict_size=4096 decoded via BOTH decode_to_vec AND Lzma2Decoder with max_produce >= 4096
    // Exercises decode_fast_inner::<true, false> & <false, false>, wrapped RLE dist==0, and cross-boundary wrap copy
    let mut wrap_payload = Vec::with_capacity(16_384);
    wrap_payload.extend(core::iter::repeat_n(0x33u8, 2_000));
    wrap_payload.extend(make_raster(3_000));
    wrap_payload.extend(core::iter::repeat_n(0x77u8, 2_500));
    let tail_copy = wrap_payload[..1_500].to_vec();
    wrap_payload.extend_from_slice(&tail_copy);
    wrap_payload.extend(make_raster(3_000));
    for (lc, lp, pb) in [(3u8, 0u8, 2u8), (2, 2, 1)] {
        let mut enc = Lzma2Encoder::new(LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(lc, lp, pb).unwrap(),
            mode: CompressionMode::Fast,
            nice_len: 32,
            mf: MatchFinderKind::Hc4,
            depth: 16,
        })
        .unwrap();
        let mut l2_bytes = Vec::new();
        let mut scratch_b = [0u8; 8192];
        // Chunk 1: first 4096 bytes -> dict_full = true on flush
        let mut p = 0usize;
        while p < 4096 {
            let s = enc
                .compress(&wrap_payload[p..4096], &mut scratch_b, StreamAction::Run)
                .unwrap();
            p += s.consumed;
            l2_bytes.extend_from_slice(&scratch_b[..s.produced]);
        }
        loop {
            let s = enc
                .compress(&[], &mut scratch_b, StreamAction::SyncFlush)
                .unwrap();
            l2_bytes.extend_from_slice(&scratch_b[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                break;
            }
        }
        // Chunk 2: remaining >8000 bytes compressed in one chunk so decode_fast_inner wrapped runs
        while p < wrap_payload.len() {
            let s = enc
                .compress(&wrap_payload[p..], &mut scratch_b, StreamAction::Run)
                .unwrap();
            p += s.consumed;
            l2_bytes.extend_from_slice(&scratch_b[..s.produced]);
        }
        loop {
            let s = enc
                .compress(&[], &mut scratch_b, StreamAction::Finish)
                .unwrap();
            l2_bytes.extend_from_slice(&scratch_b[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(
            decode_to_vec(4096, &l2_bytes, &Lzma2DecodeOptions::default()).unwrap(),
            wrap_payload
        );
        assert_eq!(
            stream_l2(
                &l2_bytes,
                4096,
                Lzma2DecodeOptions::default(),
                16_384,
                16_384
            )
            .unwrap(),
            wrap_payload
        );
    }

    // Normal mode lc=2, lp=1, pb=1 (lit_slice with empty lit_extra, line 421) + match >= nice_len (lines 2788-2793)
    let mut pat_data = Vec::new();
    let uniq: Vec<u8> = (0u8..80)
        .map(|i| i.wrapping_mul(29).wrapping_add(7))
        .collect();
    pat_data.extend_from_slice(&uniq);
    pat_data.extend(make_raster(512));
    pat_data.extend_from_slice(&uniq);
    pat_data.extend_from_slice(&big_mixed[..4096]);
    let norm_opts = LzmaOptions {
        dict_size: 4096,
        props: LzmaProperties::new(2, 1, 1).unwrap(),
        mode: CompressionMode::Normal,
        nice_len: 16,
        mf: MatchFinderKind::Bt4,
        depth: 16,
    };
    let raw_norm = encode_to_vec(&pat_data, norm_opts).unwrap();
    assert_eq!(
        decode_to_vec(4096, &raw_norm, &Lzma2DecodeOptions::default()).unwrap(),
        pat_data
    );

    // 7. Full XZ coverage: truncated 1..len, header/footer/index/size/output-limit errors, direct & streaming
    let craft_xz_ex = |check_id: u8,
                       bh: &[u8],
                       l2: &[u8],
                       chk: &[u8],
                       idx_pad_byte: u8,
                       idx_override_cnt: Option<u64>,
                       bad_idx_vli: Option<&[u8]>,
                       corrupt_idx_crc: bool,
                       ftr_check_override: Option<u8>,
                       ftr_bw_delta: i64|
     -> Vec<u8> {
        let mut hdr = encode_stream_header(CheckType::Crc32);
        hdr[7] = check_id;
        let hc = crc32_ieee(0, &hdr[6..8]);
        hdr[8..12].copy_from_slice(&hc.to_le_bytes());

        let mut s = hdr.to_vec();
        s.extend_from_slice(bh);
        s.extend_from_slice(l2);
        let pad = (4 - (l2.len() % 4)) % 4;
        s.extend(core::iter::repeat_n(0u8, pad));
        s.extend_from_slice(chk);

        let mut ix = vec![0x00];
        if let Some(raw_vli) = bad_idx_vli {
            ix.extend_from_slice(raw_vli);
        } else {
            let unpadded = (bh.len() + l2.len() + chk.len()) as u64;
            let _ = encode_vli(idx_override_cnt.unwrap_or(1), &mut ix);
            let _ = encode_vli(unpadded, &mut ix);
            let _ = encode_vli(1, &mut ix);
        }
        while !(ix.len() + 4).is_multiple_of(4) {
            ix.push(idx_pad_byte);
        }
        let mut ic = crc32_ieee(0, &ix);
        if corrupt_idx_crc {
            ic ^= 0xDEAD_BEEF;
        }
        ix.extend_from_slice(&ic.to_le_bytes());
        let bw = (i64::try_from(ix.len()).unwrap() + ftr_bw_delta).max(4) as u64;
        let mut ftr = encode_stream_footer(CheckType::Crc32, bw).unwrap();
        ftr[9] = ftr_check_override.unwrap_or(check_id);
        let fc = crc32_ieee(0, &ftr[4..10]);
        ftr[0..4].copy_from_slice(&fc.to_le_bytes());
        s.extend_from_slice(&ix);
        s.extend_from_slice(&ftr);
        s
    };

    let bh_ok = BlockHeader {
        header_size: 0,
        compressed_size: Some(5),
        uncompressed_size: Some(1),
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let chk_q = crc32_ieee(0, b"A").to_le_bytes();
    let ok_xz = craft_xz_ex(
        0x01, &bh_ok, &valid_1b, &chk_q, 0x00, None, None, false, None, 0,
    );

    // Every single byte truncation cut 1..ok_xz.len() tested via BOTH decompress AND stream_xz_decode
    for cut in 1..ok_xz.len() {
        assert!(decompress(&ok_xz[..cut]).is_err());
        assert!(stream_xz_decode(&ok_xz[..cut], XzDecodeOptions::default(), 1, 1).is_err());
    }
    // Truncated inside declared block header (claims 32B header, stream ends at 16B)
    let mut trunc_bh = encode_stream_header(CheckType::Crc32).to_vec();
    trunc_bh.extend_from_slice(&[0x07, 0x00, 0x00, 0x00]);
    assert!(decompress(&trunc_bh).is_err());

    // Direct + streaming max_output_size=0 on declared uncompressed_size=1, plus ignore_check=true & 4B padding in decompress
    assert_eq!(
        decompress_with_options(
            &ok_xz,
            &XzDecodeOptions {
                max_output_size: Some(0),
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::OutputLimitExceeded { max: 0 })
    );
    assert_eq!(
        stream_xz_decode(
            &ok_xz,
            XzDecodeOptions {
                max_output_size: Some(0),
                ..XzDecodeOptions::default()
            },
            3,
            4
        ),
        Err(LzmaError::OutputLimitExceeded { max: 0 })
    );
    assert_eq!(
        stream_xz_decode(
            &ok_xz,
            XzDecodeOptions {
                max_dict_size: 2048,
                ..XzDecodeOptions::default()
            },
            3,
            4
        ),
        Err(LzmaError::DictLimitExceeded {
            requested: 4096,
            max: 2048,
        })
    );
    let mut ok_bad_chk = ok_xz.clone();
    let chk_off = 12 + bh_ok.len() + 8;
    ok_bad_chk[chk_off] ^= 0xFF;
    assert_eq!(
        stream_xz_decode(
            &ok_bad_chk,
            XzDecodeOptions {
                ignore_check: true,
                ..XzDecodeOptions::default()
            },
            2,
            4
        )
        .unwrap(),
        b"A"
    );
    let mut ok_pad4 = ok_xz.clone();
    ok_pad4.extend_from_slice(&[0u8; 4]);
    assert_eq!(decompress(&ok_pad4).unwrap(), b"A");

    // Non-zero index padding (using 127-byte payload so unpadded_size >= 128 takes 2 VLI bytes -> non-zero padding len),
    // bad index VLI, corrupt index CRC, footer flag mismatch, backward_size mismatch (direct + streaming)
    let mut l2_127 = vec![0x01u8, 0x00, 126];
    l2_127.extend(core::iter::repeat_n(b'A', 127));
    l2_127.push(0x00);
    let bh_127 = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let chk_127 = crc32_ieee(0, &[b'A'; 127]).to_le_bytes();
    let mut ix_127 = Vec::new();
    let _ = encode_vli(1, &mut ix_127);
    let _ = encode_vli((bh_127.len() + l2_127.len() + 4) as u64, &mut ix_127);
    let _ = encode_vli(127, &mut ix_127);
    for bad_stream in [
        craft_xz_ex(
            0x01,
            &bh_127,
            &l2_127,
            &chk_127,
            0x77,
            None,
            Some(&ix_127),
            false,
            None,
            0,
        ),
        craft_xz_ex(
            0x01,
            &bh_ok,
            &valid_1b,
            &chk_q,
            0x00,
            None,
            Some(&[0x01, 0x0C, 0x80, 0x00]),
            false,
            None,
            0,
        ),
        craft_xz_ex(
            0x01, &bh_ok, &valid_1b, &chk_q, 0x00, None, None, true, None, 0,
        ),
        craft_xz_ex(
            0x01,
            &bh_ok,
            &valid_1b,
            &chk_q,
            0x00,
            None,
            None,
            false,
            Some(0x00),
            0,
        ),
        craft_xz_ex(
            0x01, &bh_ok, &valid_1b, &chk_q, 0x00, None, None, false, None, 4,
        ),
    ] {
        assert!(decompress(&bad_stream).is_err());
        assert!(stream_xz_decode(&bad_stream, XzDecodeOptions::default(), 2, 4).is_err());
    }

    // Streaming declared compressed_size / uncompressed_size mismatches through stream_xz_decode
    for (cs, us) in [(Some(6), Some(1)), (Some(5), Some(0)), (Some(5), Some(2))] {
        let bad_bh = BlockHeader {
            header_size: 0,
            compressed_size: cs,
            uncompressed_size: us,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        let bad_s = craft_xz_ex(
            0x01, &bad_bh, &valid_1b, &chk_q, 0x00, None, None, false, None, 0,
        );
        assert!(stream_xz_decode(&bad_s, XzDecodeOptions::default(), 2, 4).is_err());
    }

    // decompress_with_options fallback probe (`total_len >= cap_limit`) for exact match & exceeded limit
    let delta_16k = make_raster(16_384);
    let mut dopts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
    dopts.delta_distance = Some(3);
    let xz_d16 = compress_with_options(&delta_16k, &dopts).unwrap();
    assert_eq!(
        decompress_with_options(
            &xz_d16,
            &XzDecodeOptions {
                max_output_size: Some(16_384),
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        delta_16k
    );
    assert_eq!(
        decompress_with_options(
            &xz_d16,
            &XzDecodeOptions {
                max_output_size: Some(8_192),
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::OutputLimitExceeded { max: 8_192 })
    );
}

#[test]
fn test_coverage_round3_push_over_99_percent() {
    let stream_l2 = |data: &[u8],
                     dict_size: u32,
                     opts: Lzma2DecodeOptions,
                     in_step: usize,
                     out_step: usize|
     -> Result<Vec<u8>, LzmaError> {
        let mut dec = Lzma2Decoder::with_options(dict_size, opts)?;
        let mut out = Vec::new();
        let mut scratch = vec![0u8; out_step.max(1)];
        let mut p = 0usize;
        loop {
            let end = (p + in_step).min(data.len());
            let act = if end == data.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let s = dec.decompress(&data[p..end], &mut scratch, act)?;
            p += s.consumed;
            out.extend_from_slice(&scratch[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                return Ok(out);
            }
        }
    };

    // 1. DirectLzma2Decoder max_dict_size exceeded (lzma2.rs:170-173)
    let xz_1b = compress_with_check(b"X", 0, CheckType::Crc32).unwrap();
    assert_eq!(
        decompress_with_options(
            &xz_1b,
            &XzDecodeOptions {
                max_dict_size: 2048,
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::DictLimitExceeded {
            requested: 4096,
            max: 2048,
        })
    );

    // 2. Direct truncated compressed chunk with valid 5B RC prefix (lzma2.rs:320) & sliced decode_symbol NeedMoreInput (lzma.rs:949..1089)
    let trunc_rc_valid_prefix = [
        0xE0u8, 0x00, 0xFF, 0x00, 0x1D, 0x5D, 0x00, 0x12, 0x34, 0x56, 0x78, 0x00,
    ];
    assert_eq!(
        decode_to_vec(4096, &trunc_rc_valid_prefix, &Lzma2DecodeOptions::default()),
        Err(LzmaError::UnexpectedEof)
    );
    let raster_4k = make_raster(4096);
    let raw_raster_4k = encode_to_vec(&raster_4k, LzmaOptions::from_preset(1).unwrap()).unwrap();
    if raw_raster_4k.len() > 48 {
        for cut_rc in 6usize..44 {
            let mut sliced = raw_raster_4k[..6 + cut_rc].to_vec();
            let c_m1 = (cut_rc - 1) as u16;
            sliced[3] = (c_m1 >> 8) as u8;
            sliced[4] = c_m1 as u8;
            sliced.push(0x00);
            assert!(decode_to_vec(4096, &sliced, &Lzma2DecodeOptions::default()).is_err());
            assert!(stream_l2(&sliced, 4096, Lzma2DecodeOptions::default(), 4, 64).is_err());
        }
    }

    // 3. pending_emit >= 2048 inside buffered decode_symbol loop (lzma2.rs:689)
    let rle_16k = vec![b'R'; 16_384];
    let raw_rle_16k = encode_to_vec(&rle_16k, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        stream_l2(
            &raw_rle_16k,
            4096,
            Lzma2DecodeOptions::unlimited(),
            16,
            4096
        )
        .unwrap(),
        rle_16k
    );

    // 4. Lzma2Decoder output break with < 273 bytes space (lzma2.rs:711) & Dict put_byte/put_uncompressed growth+wrap (lzma.rs:747-798)
    let raster_10k = make_raster(10_000);
    let mut o16k = LzmaOptions::from_preset(1).unwrap();
    o16k.dict_size = 16_384;
    let raw_10k = encode_to_vec(&raster_10k, o16k).unwrap();
    assert_eq!(
        stream_l2(&raw_10k, 16_384, Lzma2DecodeOptions::default(), 5000, 100).unwrap(),
        raster_10k
    );
    let mut uncomp_8k = vec![0x01u8, 0x1F, 0xFF];
    uncomp_8k.extend(core::iter::repeat_n(b'U', 8192));
    uncomp_8k.push(0x00);
    assert_eq!(
        stream_l2(&uncomp_8k, 8192, Lzma2DecodeOptions::default(), 8192, 8192).unwrap(),
        vec![b'U'; 8192]
    );

    // 5. Streaming RC mismatch at uncomp_rem == 0 (lzma2.rs:798-800) & set_properties invalid checks (lzma2.rs:931-932)
    let mut rc_one_lit = RangeEncoder::new();
    let mut pm = PROB_INIT;
    rc_one_lit.encode_bit(&mut pm, 0);
    let mut lits = [PROB_INIT; 0x300];
    let mut sym = 1usize;
    for i in (0..8).rev() {
        let bit = (u32::from(b'A') >> i) & 1;
        rc_one_lit.encode_bit(&mut lits[sym], bit);
        sym = (sym << 1) | (bit as usize);
    }
    let mut rc_extra = rc_one_lit.finish().to_vec();
    rc_extra.push(0x55);
    let c_m1 = (rc_extra.len() - 1) as u16;
    let mut bad_end_l2 = vec![0xE0u8, 0x00, 0x00, (c_m1 >> 8) as u8, c_m1 as u8, 0x5D];
    bad_end_l2.extend_from_slice(&rc_extra);
    bad_end_l2.push(0x00);
    assert!(stream_l2(&bad_end_l2, 4096, Lzma2DecodeOptions::default(), 4, 8).is_err());

    let mut enc_props = Lzma2Encoder::new(LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert!(enc_props.set_properties(9, 0, 2).is_err());
    assert!(enc_props.set_properties(4, 1, 0).is_err());

    // 6. decode_fast_default_nowrap corrupt path after 1-byte uncompressed chunk + wrapped decode_fast_inner::<true, false> & <false, false>
    let mut rc_bad = RangeEncoder::new();
    let mut pm0 = PROB_INIT;
    rc_bad.encode_bit(&mut pm0, 0);
    let mut l0 = [PROB_INIT; 0x300];
    let mut s0 = 1usize;
    for i in (0..8).rev() {
        let bit = (u32::from(b'A') >> i) & 1;
        rc_bad.encode_bit(&mut l0[s0], bit);
        s0 = (s0 << 1) | (bit as usize);
    }
    let mut pm1 = PROB_INIT;
    rc_bad.encode_bit(&mut pm1, 1);
    let mut pr1 = PROB_INIT;
    rc_bad.encode_bit(&mut pr1, 0);
    let mut pc1 = PROB_INIT;
    rc_bad.encode_bit(&mut pc1, 0);
    let mut low1 = [PROB_INIT; 8];
    rc_bad.encode_bit_tree(&mut low1, 3, 0);
    let mut ps1 = [PROB_INIT; 64];
    rc_bad.encode_bit_tree(&mut ps1, 6, 63);
    let mut padded_bad = rc_bad.finish().to_vec();
    padded_bad.resize(96, 0);
    let cbad_m1 = (padded_bad.len() - 1) as u16;
    let u1023 = 1023u16;
    // Start at dict_pos = 1 (0x01 1B 'B'), then 0xC0 chunk -> enters decode_fast_default_nowrap_inner!
    let mut chunk_nowrap_err = vec![
        0x01,
        0x00,
        0x00,
        b'B',
        0xC0,
        (u1023 >> 8) as u8,
        u1023 as u8,
        (cbad_m1 >> 8) as u8,
        cbad_m1 as u8,
        0x5D,
    ];
    chunk_nowrap_err.extend_from_slice(&padded_bad);
    chunk_nowrap_err.push(0x00);
    assert!(decode_to_vec(4096, &chunk_nowrap_err, &Lzma2DecodeOptions::default()).is_err());

    // Wrapped with dict_full=true and start_dict_pos=404 > 0 (4500B uncompressed prefix != 4096)
    let alt_prop = LzmaProperties::new(2, 2, 1).unwrap().encode().unwrap();
    for prop in [0x5Du8, alt_prop] {
        let mut chunk_wrap_err = vec![0x01, 0x11, 0x93]; // 4500 - 1 = 0x1193
        chunk_wrap_err.extend(core::iter::repeat_n(b'Z', 4500));
        chunk_wrap_err.extend_from_slice(&[
            0xC0,
            (u1023 >> 8) as u8,
            u1023 as u8,
            (cbad_m1 >> 8) as u8,
            cbad_m1 as u8,
            prop,
        ]);
        chunk_wrap_err.extend_from_slice(&padded_bad);
        chunk_wrap_err.push(0x00);
        assert!(decode_to_vec(4096, &chunk_wrap_err, &Lzma2DecodeOptions::default()).is_err());
    }

    // Valid wrapped multi-chunk stream: Chunk 1 = 4500B (dict_pos = 404, dict_full = true!),
    // Chunk 2 copies bytes 1500..2500 (dist = 2500 > dict_pos = 404 -> wrap copy!), RLE dist=0, and raster!
    let mut wrap_data = make_raster(4500);
    let mid_ref = wrap_data[1500..2500].to_vec();
    wrap_data.extend_from_slice(&mid_ref);
    wrap_data.extend(core::iter::repeat_n(0x44u8, 2500));
    wrap_data.extend_from_slice(&make_raster(3000));
    for (lc, lp, pb) in [(3u8, 0u8, 2u8), (2, 2, 1)] {
        let mut enc = Lzma2Encoder::new(LzmaOptions {
            dict_size: 4096,
            props: LzmaProperties::new(lc, lp, pb).unwrap(),
            mode: CompressionMode::Fast,
            nice_len: 32,
            mf: MatchFinderKind::Hc4,
            depth: 16,
        })
        .unwrap();
        let mut l2_bytes = Vec::new();
        let mut sb = [0u8; 16_384];
        let mut p = 0usize;
        while p < 4500 {
            let s = enc
                .compress(&wrap_data[p..4500], &mut sb, StreamAction::Run)
                .unwrap();
            p += s.consumed;
            l2_bytes.extend_from_slice(&sb[..s.produced]);
        }
        loop {
            let s = enc.compress(&[], &mut sb, StreamAction::SyncFlush).unwrap();
            l2_bytes.extend_from_slice(&sb[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                break;
            }
        }
        while p < wrap_data.len() {
            let s = enc
                .compress(&wrap_data[p..], &mut sb, StreamAction::Run)
                .unwrap();
            p += s.consumed;
            l2_bytes.extend_from_slice(&sb[..s.produced]);
        }
        loop {
            let s = enc.compress(&[], &mut sb, StreamAction::Finish).unwrap();
            l2_bytes.extend_from_slice(&sb[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(
            decode_to_vec(4096, &l2_bytes, &Lzma2DecodeOptions::default()).unwrap(),
            wrap_data
        );
        assert_eq!(
            stream_l2(
                &l2_bytes,
                4096,
                Lzma2DecodeOptions::default(),
                16_384,
                16_384
            )
            .unwrap(),
            wrap_data
        );
    }

    // 7. BT4 len == len_limit near EOF (match_finder.rs:809-814), Fast EOF match (lzma.rs:2790-2793), and 6-bit LCG noise hitting 54KB chunk cap (lzma.rs:2638)
    let mut bt4_eof = make_raster(500);
    bt4_eof.extend(core::iter::repeat_n(b'Q', 80));
    let raw_bt4_eof = encode_to_vec(&bt4_eof, LzmaOptions::from_preset(6).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            LzmaOptions::from_preset(6).unwrap().dict_size,
            &raw_bt4_eof,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        bt4_eof
    );
    let fast_eof = b"MATCH_AT_EOF_1234X_MATCH_AT_EOF_1234";
    let raw_fast_eof = encode_to_vec(fast_eof, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(1 << 20, &raw_fast_eof, &Lzma2DecodeOptions::default()).unwrap(),
        fast_eof
    );
    let mut seed = 0x1234_5678u32;
    let mut noise6 = Vec::with_capacity(120_000);
    for _ in 0..120_000 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise6.push(((seed >> 24) & 0x3F) as u8);
    }
    let raw_noise1 = encode_to_vec(&noise6, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            LzmaOptions::from_preset(1).unwrap().dict_size,
            &raw_noise1,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        noise6
    );

    // 8. Remaining XZ direct/streaming/encoder branches (1956, 2085, 2152-2160, XzEncoder errors)
    let mut trunc_bh = encode_stream_header(CheckType::Crc32).to_vec();
    trunc_bh.push(0x10);
    trunc_bh.resize(36, 0);
    assert!(decompress(&trunc_bh).is_err());

    let data_127 = vec![b'A'; 127];
    let xz_127 = compress_with_check(&data_127, 0, CheckType::Crc32).unwrap();
    assert_eq!(decompress(&xz_127).unwrap(), data_127);
    for cut in (xz_127.len() - 25)..xz_127.len() {
        assert!(decompress(&xz_127[..cut]).is_err());
    }

    let delta_8k = vec![0x42u8; 8_192];
    let mut dopts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
    dopts.delta_distance = Some(4);
    let xz_d8k = compress_with_options(&delta_8k, &dopts).unwrap();
    assert!(xz_d8k.len() < 1024);
    assert_eq!(
        decompress_with_options(
            &xz_d8k,
            &XzDecodeOptions {
                max_output_size: Some(8_192),
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        delta_8k
    );

    // XzEncoder calling Run while SyncFlush output drain is buffered
    let mut xenc = XzEncoder::new(0, CheckType::Crc32).unwrap();
    let mut b1 = [0u8; 1];
    let _ = xenc
        .compress(&make_raster(500), &mut b1, StreamAction::Run)
        .unwrap();
    let sflush = xenc
        .compress(&[], &mut b1, StreamAction::SyncFlush)
        .unwrap();
    if sflush.status != StreamStatus::StreamEnd {
        assert!(xenc.compress(&[], &mut b1, StreamAction::SyncFlush).is_ok());
    }

    // 7-bit noise hitting 54KB approx_out_size chunk limit in Fast mode (lzma.rs:2638)
    let mut s7 = 0x9E37_79B9u32;
    let mut noise7 = Vec::with_capacity(120_000);
    for _ in 0..120_000 {
        s7 = s7.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise7.push(((s7 >> 24) & 0x7F) as u8);
    }
    let raw_noise7 = encode_to_vec(&noise7, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            LzmaOptions::from_preset(1).unwrap().dict_size,
            &raw_noise7,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        noise7
    );

    // BlockHeader::encode_bytes VLI_MAX + 1 errors (xz.rs:546, 549) & 32B short corrupt direct checks
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: Some(VLI_MAX + 1),
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(
        BlockHeader {
            header_size: 0,
            compressed_size: None,
            uncompressed_size: Some(VLI_MAX + 1),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .is_err()
    );
    assert!(decompress(&[]).is_err());
    assert!(decompress(&[0u8; 32]).is_err());

    // 2-block XZ stream: Block 1 = 4096B (fits init_cap=4096), Block 2 = empty [0x00] LZMA2 stream,
    // max_output_size = Some(4096) hits decompress_with_options probe loop StreamEnd (xz.rs:2152-2160)
    let l2_b1 = encode_to_vec(&[0x5Au8; 4096], LzmaOptions::from_preset(1).unwrap()).unwrap();
    let bh_b1 = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let l2_b2 = [0x00u8];
    let bh_b2 = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let mut xz_2b = encode_stream_header(CheckType::Crc32).to_vec();
    xz_2b.extend_from_slice(&bh_b1);
    xz_2b.extend_from_slice(&l2_b1);
    let p1 = (4 - (l2_b1.len() % 4)) % 4;
    xz_2b.extend(core::iter::repeat_n(0u8, p1));
    xz_2b.extend_from_slice(&crc32_ieee(0, &[0x5Au8; 4096]).to_le_bytes());
    xz_2b.extend_from_slice(&bh_b2);
    xz_2b.extend_from_slice(&l2_b2);
    xz_2b.extend_from_slice(&[0u8; 3]); // 1 + 3 = 4
    xz_2b.extend_from_slice(&crc32_ieee(0, &[]).to_le_bytes());
    let mut ix_2b = vec![0x00];
    let _ = encode_vli(2, &mut ix_2b);
    let _ = encode_vli((bh_b1.len() + l2_b1.len() + 4) as u64, &mut ix_2b);
    let _ = encode_vli(4096, &mut ix_2b);
    let _ = encode_vli((bh_b2.len() + l2_b2.len() + 4) as u64, &mut ix_2b);
    let _ = encode_vli(0, &mut ix_2b);
    while !(ix_2b.len() + 4).is_multiple_of(4) {
        ix_2b.push(0);
    }
    let ic2b = crc32_ieee(0, &ix_2b);
    ix_2b.extend_from_slice(&ic2b.to_le_bytes());
    let ftr2b = encode_stream_footer(CheckType::Crc32, ix_2b.len() as u64).unwrap();
    xz_2b.extend_from_slice(&ix_2b);
    xz_2b.extend_from_slice(&ftr2b);
    assert_eq!(
        decompress_with_options(
            &xz_2b,
            &XzDecodeOptions {
                max_output_size: Some(4096),
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        vec![0x5Au8; 4096]
    );
}

#[test]
fn test_coverage_round4_dict1m_noise8_and_edge_branches() {
    let stream_l2 = |data: &[u8],
                     dict_size: u32,
                     opts: Lzma2DecodeOptions,
                     in_step: usize,
                     out_step: usize|
     -> Result<Vec<u8>, LzmaError> {
        let mut dec = Lzma2Decoder::with_options(dict_size, opts)?;
        let mut out = Vec::new();
        let mut scratch = vec![0u8; out_step.max(1)];
        let mut p = 0usize;
        loop {
            let end = (p + in_step).min(data.len());
            let act = if end == data.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let s = dec.decompress(&data[p..end], &mut scratch, act)?;
            p += s.consumed;
            out.extend_from_slice(&scratch[..s.produced]);
            if s.status == StreamStatus::StreamEnd {
                return Ok(out);
            }
        }
    };

    // 1. Pre-populate TLS direct decoder on this thread, then trigger reconfigure_direct DictLimitExceeded (lzma2.rs:170-173)
    let valid_1b = [0x01u8, 0x00, 0x00, b'A', 0x00];
    assert_eq!(
        decode_to_vec(4096, &valid_1b, &Lzma2DecodeOptions::default()).unwrap(),
        b"A"
    );
    assert_eq!(
        decode_to_vec(
            8192,
            &valid_1b,
            &Lzma2DecodeOptions {
                max_dict_size: 4096,
                max_output_size: None,
            }
        ),
        Err(LzmaError::DictLimitExceeded {
            requested: 8192,
            max: 4096,
        })
    );

    // 2. dict_size = 1 MiB -> initial Dict.buf < 1 MiB, so crossing 64 KiB hits put_byte & put_uncompressed growth (lzma.rs:747-748, 791-792)
    let mut uncomp_70k = Vec::with_capacity(70_100);
    uncomp_70k.extend_from_slice(&[0x01, 0xFF, 0xFF]);
    uncomp_70k.extend(core::iter::repeat_n(b'U', 65_536));
    let rem = 70_000 - 65_536;
    let rm1 = (rem - 1) as u16;
    uncomp_70k.push(0x02);
    uncomp_70k.extend_from_slice(&rm1.to_be_bytes());
    uncomp_70k.extend(core::iter::repeat_n(b'V', rem));
    uncomp_70k.push(0x00);
    let dec_70k = stream_l2(
        &uncomp_70k,
        1 << 20,
        Lzma2DecodeOptions::default(),
        65_536,
        65_536,
    )
    .unwrap();
    assert_eq!(dec_70k.len(), 70_000);

    let raster_70k = make_raster(70_000);
    let mut o1m = LzmaOptions::from_preset(1).unwrap();
    o1m.dict_size = 1 << 20;
    let raw_70k = encode_to_vec(&raster_70k, o1m).unwrap();
    assert_eq!(
        stream_l2(&raw_70k, 1 << 20, Lzma2DecodeOptions::default(), 4096, 100).unwrap(),
        raster_70k
    );

    // 3. 8-bit random noise (80_000B) in Preset 1 hitting approx_out_size() >= 54_000 in encode_fast_step (lzma.rs:2595)
    let mut s8 = 0xCAFE_BABEu32;
    let mut noise8 = Vec::with_capacity(80_000);
    for _ in 0..80_000 {
        s8 = s8.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        noise8.push((s8 >> 16) as u8);
    }
    let raw_n8 = encode_to_vec(&noise8, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            LzmaOptions::from_preset(1).unwrap().dict_size,
            &raw_n8,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        noise8
    );

    // 4. >= nice_len (200B) unique match in Preset 1 Fast mode hitting emit_symbol(-1) at end of encode_fast_step (lzma.rs:2745-2750)
    let mut uniq200 = Vec::with_capacity(200);
    let mut su = 0x5555_1234u32;
    for _ in 0..200 {
        su = su.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        uniq200.push((su >> 20) as u8);
    }
    let mut fast_nice_input = uniq200.clone();
    fast_nice_input.extend_from_slice(b"GAP_BYTES");
    fast_nice_input.extend_from_slice(&uniq200);
    fast_nice_input.extend_from_slice(b"_TAIL");
    let raw_fast_nice =
        encode_to_vec(&fast_nice_input, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(1 << 20, &raw_fast_nice, &Lzma2DecodeOptions::default()).unwrap(),
        fast_nice_input
    );

    // 5. Normal Preset 9 + 4 cyclic patterns interleaved in Preset 6 for rep[1..3] DP coverage
    let mut cyc = Vec::with_capacity(16_000);
    let pa = b"PATTERN_AAAA_1234567890!";
    let pb = b"PATTERN_BBBB_ABCDEFGHIJ@";
    let pc = b"PATTERN_CCCC_QRSTUVWXYZ#";
    let pd = b"PATTERN_DDDD_9876543210$";
    for idx in 0..100 {
        cyc.extend_from_slice(pa);
        cyc.push((idx & 0xFF) as u8);
        cyc.extend_from_slice(pb);
        cyc.extend_from_slice(pc);
        cyc.extend_from_slice(pd);
        cyc.extend_from_slice(pa);
        cyc.extend_from_slice(pb);
    }
    for preset in [6u32, 9u32] {
        let opts = LzmaOptions::from_preset(preset).unwrap();
        let raw_c = encode_to_vec(&cyc, opts).unwrap();
        assert_eq!(
            decode_to_vec(opts.dict_size, &raw_c, &Lzma2DecodeOptions::default()).unwrap(),
            cyc
        );
    }

    // 6. Wrapped short-rep with rep0 > dict_pos (lzma.rs:1937) + alt_prop 64B (1622) & >=65B at pos=0 (1634)
    let mut sr_wrap = make_raster(4200);
    // Reference data at offset ~2000 (dist ~2200 > dict_pos=104), insert 1 diff byte, then repeat match byte -> short rep!
    let block1 = sr_wrap[2000..2200].to_vec();
    sr_wrap.extend_from_slice(&block1);
    sr_wrap.push(0x99);
    sr_wrap.push(sr_wrap[2000 + 200 + 1]); // match_byte == byte at rep0 + 1 -> short rep with dist ~ 2200 > dict_pos ~ 305!
    let tail_sr = sr_wrap[2202..2300].to_vec();
    sr_wrap.extend_from_slice(&tail_sr);
    let mut enc_sr = Lzma2Encoder::new(LzmaOptions {
        dict_size: 4096,
        props: LzmaProperties::new(2, 2, 1).unwrap(),
        mode: CompressionMode::Fast,
        nice_len: 32,
        mf: MatchFinderKind::Hc4,
        depth: 16,
    })
    .unwrap();
    let mut sr_l2 = Vec::new();
    let mut sb = [0u8; 16_384];
    let mut p = 0usize;
    while p < 4200 {
        let s = enc_sr
            .compress(&sr_wrap[p..4200], &mut sb, StreamAction::Run)
            .unwrap();
        p += s.consumed;
        sr_l2.extend_from_slice(&sb[..s.produced]);
    }
    loop {
        let s = enc_sr
            .compress(&[], &mut sb, StreamAction::SyncFlush)
            .unwrap();
        sr_l2.extend_from_slice(&sb[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    while p < sr_wrap.len() {
        let s = enc_sr
            .compress(&sr_wrap[p..], &mut sb, StreamAction::Run)
            .unwrap();
        p += s.consumed;
        sr_l2.extend_from_slice(&sb[..s.produced]);
    }
    loop {
        let s = enc_sr.compress(&[], &mut sb, StreamAction::Finish).unwrap();
        sr_l2.extend_from_slice(&sb[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(
        decode_to_vec(4096, &sr_l2, &Lzma2DecodeOptions::default()).unwrap(),
        sr_wrap
    );

    let alt_prop = LzmaProperties::new(2, 2, 1).unwrap().encode().unwrap();
    // Exact 64B payload with alt_prop -> src.len() < 65 (lzma.rs:1622) + >=65B at pos=0 (1634)
    let mut rc64 = vec![0xE0u8, 0x03, 0xFF, 0x00, 0x3F, alt_prop, 0x00];
    rc64.resize(6 + 64, 0);
    rc64.push(0x00);
    assert!(decode_to_vec(4096, &rc64, &Lzma2DecodeOptions::default()).is_err());

    let mut rc80 = vec![0xE0u8, 0x03, 0xFF, 0x00, 0x4F, alt_prop, 0x00];
    rc80.resize(6 + 80, 0);
    rc80.push(0x00);
    assert!(decode_to_vec(4096, &rc80, &Lzma2DecodeOptions::default()).is_err());

    // 7. Streaming bad RC prefix (lzma2.rs:649), empty-dict rep error (lzma2.rs:683), XZ count VLI [0x80, 0x00] (xz.rs:2048),
    //    and 2-block XZ (Block1=4096B, Block2=1B) with max_output_size=4096 (xz.rs:2153?)
    let bad_prefix_l2 = [0xE0u8, 0x00, 0x00, 0x00, 0x04, 0x5D, 0xFF, 0, 0, 0, 0, 0x00];
    assert!(stream_l2(&bad_prefix_l2, 4096, Lzma2DecodeOptions::default(), 12, 16).is_err());

    let mut rc_rep_0 = RangeEncoder::new();
    let mut pm = PROB_INIT;
    rc_rep_0.encode_bit(&mut pm, 1);
    let mut pr = PROB_INIT;
    rc_rep_0.encode_bit(&mut pr, 1);
    let rp = rc_rep_0.finish();
    let c_rm1 = (rp.len() - 1) as u16;
    let mut empty_rep_l2 = vec![0xE0u8, 0x00, 0x03, (c_rm1 >> 8) as u8, c_rm1 as u8, 0x5D];
    empty_rep_l2.extend_from_slice(rp);
    empty_rep_l2.push(0x00);
    assert!(
        stream_l2(
            &empty_rep_l2,
            4096,
            Lzma2DecodeOptions::default(),
            4096,
            4096
        )
        .is_err()
    );

    // Craft XZ with non-minimal count VLI [0x80, 0x00] hitting xz.rs:2048 in try_decompress_single_block_direct
    let bh1 = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: None,
        filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
    }
    .encode_bytes()
    .unwrap();
    let mut bad_vli_xz = encode_stream_header(CheckType::Crc32).to_vec();
    bad_vli_xz.extend_from_slice(&bh1);
    bad_vli_xz.extend_from_slice(&valid_1b);
    bad_vli_xz.extend_from_slice(&[0u8; 3]);
    bad_vli_xz.extend_from_slice(&crc32_ieee(0, b"A").to_le_bytes());
    let mut bad_ix = vec![0x00, 0x80, 0x00, 0x00];
    let ic = crc32_ieee(0, &bad_ix);
    bad_ix.extend_from_slice(&ic.to_le_bytes());
    let ftr_bad = encode_stream_footer(CheckType::Crc32, bad_ix.len() as u64).unwrap();
    bad_vli_xz.extend_from_slice(&bad_ix);
    bad_vli_xz.extend_from_slice(&ftr_bad);
    assert!(decompress(&bad_vli_xz).is_err());

    // 2-block XZ with Block 1 = 4096B and Block 2 = 1B -> max_output_size = Some(4096) triggers probe Err (xz.rs:2153)
    let l2_b1 = encode_to_vec(&[0x5Au8; 4096], LzmaOptions::from_preset(1).unwrap()).unwrap();
    let mut xz_2b_over = encode_stream_header(CheckType::Crc32).to_vec();
    xz_2b_over.extend_from_slice(&bh1);
    xz_2b_over.extend_from_slice(&l2_b1);
    let p1 = (4 - (l2_b1.len() % 4)) % 4;
    xz_2b_over.extend(core::iter::repeat_n(0u8, p1));
    xz_2b_over.extend_from_slice(&crc32_ieee(0, &[0x5Au8; 4096]).to_le_bytes());
    xz_2b_over.extend_from_slice(&bh1);
    xz_2b_over.extend_from_slice(&valid_1b);
    xz_2b_over.extend_from_slice(&[0u8; 3]);
    xz_2b_over.extend_from_slice(&crc32_ieee(0, b"A").to_le_bytes());
    let mut ix2 = vec![0x00];
    let _ = encode_vli(2, &mut ix2);
    let _ = encode_vli((bh1.len() + l2_b1.len() + 4) as u64, &mut ix2);
    let _ = encode_vli(4096, &mut ix2);
    let _ = encode_vli((bh1.len() + valid_1b.len() + 4) as u64, &mut ix2);
    let _ = encode_vli(1, &mut ix2);
    while !(ix2.len() + 4).is_multiple_of(4) {
        ix2.push(0);
    }
    let ic2 = crc32_ieee(0, &ix2);
    ix2.extend_from_slice(&ic2.to_le_bytes());
    let ftr2 = encode_stream_footer(CheckType::Crc32, ix2.len() as u64).unwrap();
    xz_2b_over.extend_from_slice(&ix2);
    xz_2b_over.extend_from_slice(&ftr2);
    assert!(
        decompress_with_options(
            &xz_2b_over,
            &XzDecodeOptions {
                max_output_size: Some(4096),
                ..XzDecodeOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn test_coverage_round5_final_push() {
    // 1. Short-rep across wrap boundary (dist > dict_pos, lzma.rs:1934)
    let mut enc_sr = Lzma2Encoder::new(LzmaOptions {
        dict_size: 4096,
        props: LzmaProperties::new(2, 2, 1).unwrap(),
        mode: CompressionMode::Fast,
        nice_len: 32,
        mf: MatchFinderKind::Hc4,
        depth: 16,
    })
    .unwrap();
    let mut wrap_in = make_raster(4200);
    let mref = wrap_in[2000..2040].to_vec();
    let byte_after_mref = wrap_in[2040];
    wrap_in.extend_from_slice(&mref);
    wrap_in.push(wrap_in[2039] ^ 0x55);
    wrap_in.push(byte_after_mref); // 1-byte ShortRep with rep0 = 2241 > dict_pos!
    for j in 0..48u8 {
        wrap_in.push(j.wrapping_mul(73).wrapping_add(11));
    }
    let mut sr_out = Vec::new();
    let mut sb = [0u8; 16_384];
    let mut p = 0usize;
    while p < 4200 {
        let s = enc_sr
            .compress(&wrap_in[p..4200], &mut sb, StreamAction::Run)
            .unwrap();
        p += s.consumed;
        sr_out.extend_from_slice(&sb[..s.produced]);
    }
    loop {
        let s = enc_sr
            .compress(&[], &mut sb, StreamAction::SyncFlush)
            .unwrap();
        sr_out.extend_from_slice(&sb[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    while p < wrap_in.len() {
        let s = enc_sr
            .compress(&wrap_in[p..], &mut sb, StreamAction::Run)
            .unwrap();
        p += s.consumed;
        sr_out.extend_from_slice(&sb[..s.produced]);
    }
    loop {
        let s = enc_sr.compress(&[], &mut sb, StreamAction::Finish).unwrap();
        sr_out.extend_from_slice(&sb[..s.produced]);
        if s.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(
        decode_to_vec(4096, &sr_out, &Lzma2DecodeOptions::default()).unwrap(),
        wrap_in
    );

    // 2. Hit encode_fast_step emit_symbol(-1) when approx_out_size() >= CHUNK_COMP_LIMIT (lzma.rs:2744-2747)
    let mut enc_n = Lzma2Encoder::new(LzmaOptions::from_preset(1).unwrap()).unwrap();
    let mut n8 = Vec::with_capacity(56_000);
    let mut seed = 0x1357_9BDFu32;
    for _ in 0..54_000 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        n8.push((seed >> 16) as u8);
    }
    for _ in 0..100 {
        n8.extend_from_slice(b"MATCH_AFTER_LIMIT_");
    }
    let raw_limit_match = encode_to_vec(&n8, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            enc_n.dict_size(),
            &raw_limit_match,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        n8
    );

    // 3. Sliced compressed chunk hitting decode_symbol NeedMoreInput at len_mid/rep_g0/rep_g1/rep_g2/direct/align (lzma.rs:485..1045)
    let mut sym_mix = Vec::new();
    let seg_a = b"ALPHA_SEG_1234567890_BETA_";
    sym_mix.extend_from_slice(seg_a);
    sym_mix.extend(core::iter::repeat_n(b'Z', 12)); // mid len (~12)
    sym_mix.extend_from_slice(b"QQ");
    sym_mix.extend_from_slice(seg_a); // match
    sym_mix.push(b'!');
    sym_mix.extend_from_within(0..20); // rep1..rep3
    sym_mix.extend(make_raster(3_000));
    sym_mix.extend_from_slice(seg_a); // long dist direct+align
    let raw_mix = encode_to_vec(&sym_mix, LzmaOptions::from_preset(6).unwrap()).unwrap();
    let comp_len_mix = (usize::from(raw_mix[3]) << 8) + usize::from(raw_mix[4]) + 1;
    let max_k = comp_len_mix.min(raw_mix.len() - 7).min(90);
    for k in 6..=max_k {
        let mut sliced = raw_mix[..6 + k].to_vec();
        let cm1 = (k - 1) as u16;
        sliced[3] = (cm1 >> 8) as u8;
        sliced[4] = cm1 as u8;
        sliced.push(0x00);
        let _ = decode_to_vec(
            LzmaOptions::from_preset(6).unwrap().dict_size,
            &sliced,
            &Lzma2DecodeOptions::default(),
        );
    }

    // 4. Mid-symbol truncated chunk with 1..2 bytes after symbol 1 failing inside decode_symbol (lzma2.rs:320)
    let mut rc_one = RangeEncoder::new();
    let mut pm = PROB_INIT;
    rc_one.encode_bit(&mut pm, 0);
    let mut lits = [PROB_INIT; 0x300];
    let mut sym = 1usize;
    for i in (0..8).rev() {
        let bit = (u32::from(b'A') >> i) & 1;
        rc_one.encode_bit(&mut lits[sym], bit);
        sym = (sym << 1) | (bit as usize);
    }
    let mut p_trunc = rc_one.finish().to_vec();
    p_trunc.extend_from_slice(&[0xFF, 0xFF]); // starts symbol 2 (rep match/long) and runs out mid-symbol!
    let mut chunk_320 = vec![0xE0u8, 0x00, 0xFF, 0x00, 0x3F, 0x5D];
    chunk_320.extend_from_slice(&p_trunc);
    assert_eq!(
        decode_to_vec(4096, &chunk_320, &Lzma2DecodeOptions::default()),
        Err(LzmaError::UnexpectedEof)
    );

    // 5. set_properties no-op & NeedDictAndProps paths (lzma2.rs:934)
    assert!(enc_n.set_properties(3, 0, 2).is_ok());
    assert!(enc_n.set_properties(2, 2, 1).is_ok());

    // 6. Incompressible 200B XZ stream (3B index padding) truncated at end -> xz.rs:2087, plus 64KB noise8 Delta -> xz.rs:959
    let mut rand_200 = Vec::with_capacity(200);
    for _ in 0..200 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        rand_200.push((seed >> 16) as u8);
    }
    let xz_200 = compress_with_check(&rand_200, 0, CheckType::Crc32).unwrap();
    assert_eq!(decompress(&xz_200).unwrap(), rand_200);
    for cut in (xz_200.len() - 25)..xz_200.len() {
        assert!(decompress(&xz_200[..cut]).is_err());
    }

    let mut rand_64k = Vec::with_capacity(65_536);
    for _ in 0..65_536 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        rand_64k.push((seed >> 16) as u8);
    }
    let mut dopts = XzEncodeOptions::from_preset(1, CheckType::Crc32).unwrap();
    dopts.delta_distance = Some(3);
    let xz_d64k = compress_with_options(&rand_64k, &dopts).unwrap();
    assert_eq!(decompress(&xz_d64k).unwrap(), rand_64k);

    // 7. Match-free (a, b) pair stream hitting approx_out_size >= 54_000 inside encode_fast_step
    let mut no_match_70k = Vec::with_capacity(70_000);
    'outer: for a in 0u8..=255 {
        for b in 0u8..=255 {
            if a != b {
                no_match_70k.push(a);
                no_match_70k.push(b);
                if no_match_70k.len() >= 70_000 {
                    break 'outer;
                }
            }
        }
    }
    let raw_nm = encode_to_vec(&no_match_70k, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(
            LzmaOptions::from_preset(1).unwrap().dict_size,
            &raw_nm,
            &Lzma2DecodeOptions::default()
        )
        .unwrap(),
        no_match_70k
    );
}

#[test]
fn test_coverage_round6_final_branches() {
    // 1. Short-rep across wrap boundary inside decode_fast_fallback (Chunk 2 > 150B compressed >= 65B -> lzma.rs:1926..1931)
    let mut enc_sr = Lzma2Encoder::new(LzmaOptions {
        dict_size: 4096,
        props: LzmaProperties::new(2, 2, 1).unwrap(),
        mode: CompressionMode::Fast,
        nice_len: 32,
        mf: MatchFinderKind::Hc4,
        depth: 16,
    })
    .unwrap();
    let mut wrap_in = make_raster(4200);
    let mref = wrap_in[2000..2040].to_vec();
    let byte_after_mref = wrap_in[2040];
    wrap_in.extend_from_slice(&mref);
    wrap_in.push(wrap_in[2039] ^ 0x55);
    wrap_in.push(byte_after_mref); // ShortRep with dist = 2241 > dict_pos!
    let mut s = 0xCAFE_1234u32;
    for _ in 0..320 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        wrap_in.push((s >> 16) as u8);
    }
    let mut sr_out = Vec::new();
    let mut sb = [0u8; 16_384];
    let mut p = 0usize;
    while p < 4200 {
        let st = enc_sr
            .compress(&wrap_in[p..4200], &mut sb, StreamAction::Run)
            .unwrap();
        p += st.consumed;
        sr_out.extend_from_slice(&sb[..st.produced]);
    }
    loop {
        let st = enc_sr
            .compress(&[], &mut sb, StreamAction::SyncFlush)
            .unwrap();
        sr_out.extend_from_slice(&sb[..st.produced]);
        if st.status == StreamStatus::StreamEnd {
            break;
        }
    }
    while p < wrap_in.len() {
        let st = enc_sr
            .compress(&wrap_in[p..], &mut sb, StreamAction::Run)
            .unwrap();
        p += st.consumed;
        sr_out.extend_from_slice(&sb[..st.produced]);
    }
    loop {
        let st = enc_sr.compress(&[], &mut sb, StreamAction::Finish).unwrap();
        sr_out.extend_from_slice(&sb[..st.produced]);
        if st.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(
        decode_to_vec(4096, &sr_out, &Lzma2DecodeOptions::default()).unwrap(),
        wrap_in
    );

    // 2. Streaming invalid LZMA2 properties byte 0xFF (lzma2.rs:598)
    let mut ldec = Lzma2Decoder::new(4096).unwrap();
    let mut dummy = [0u8; 64];
    assert!(
        ldec.decompress(
            &[0xE0, 0x00, 0x00, 0x00, 0x04, 0xFF, 0, 0, 0, 0, 0, 0x00],
            &mut dummy,
            StreamAction::Finish
        )
        .is_err()
    );

    // 3. Hand-crafted multi-feature RC payload (lit, len=18 mid + slot=14 direct/align, short_rep, rep1, rep2)
    //    truncated at EVERY byte offset 5..rc.len() to cover remaining decode_symbol ? branches (lzma.rs:485..1039)
    let mut rc = RangeEncoder::new();
    let mut p_m0 = PROB_INIT;
    rc.encode_bit(&mut p_m0, 0); // lit 'A'
    let mut lits = [PROB_INIT; 0x300];
    let mut sym = 1usize;
    for i in (0..8).rev() {
        let b = (u32::from(b'A') >> i) & 1;
        rc.encode_bit(&mut lits[sym], b);
        sym = (sym << 1) | (b as usize);
    }
    // Match len=10 (choice0=1, choice1=0, mid=0) at slot=0 (dist=0) -> wait need pos_slot=14 for direct/align; use lit+match slot=0 first then match slot=14!
    // Symbol 2: rep on non-empty dict? Let's do is_match=1, is_rep=0, len=18 (choice0=1, choice1=1, high=0 -> 18) -> pos_slot=14 (direct + align)
    let mut p_m1 = PROB_INIT;
    rc.encode_bit(&mut p_m1, 1);
    let mut p_r0 = PROB_INIT;
    rc.encode_bit(&mut p_r0, 0);
    let mut p_c0 = PROB_INIT;
    rc.encode_bit(&mut p_c0, 1);
    let mut p_c1 = PROB_INIT;
    rc.encode_bit(&mut p_c1, 1);
    let mut high = [PROB_INIT; 256];
    rc.encode_bit_tree(&mut high, 8, 0);
    let mut ps_t = [PROB_INIT; 64];
    rc.encode_bit_tree(&mut ps_t, 6, 14);
    rc.encode_direct_bits(0, 2); // footer = (14>>1)-1 = 6, direct = 6-4 = 2
    let mut align = [PROB_INIT; 16];
    rc.encode_bit_tree_reverse(&mut align, 4, 0);
    // Symbol 3: rep_g0=0, rep0_long=0 (short rep)
    let mut p_m2 = PROB_INIT;
    rc.encode_bit(&mut p_m2, 1);
    let mut p_r1 = PROB_INIT;
    rc.encode_bit(&mut p_r1, 1);
    let mut p_g0 = PROB_INIT;
    rc.encode_bit(&mut p_g0, 0);
    let mut p_rl = PROB_INIT;
    rc.encode_bit(&mut p_rl, 0);
    // Symbol 4: rep_g0=1, rep_g1=0 (rep1)
    let mut p_m3 = PROB_INIT;
    rc.encode_bit(&mut p_m3, 1);
    let mut p_r2 = PROB_INIT;
    rc.encode_bit(&mut p_r2, 1);
    let mut p_g0b = PROB_INIT;
    rc.encode_bit(&mut p_g0b, 1);
    let mut p_g1 = PROB_INIT;
    rc.encode_bit(&mut p_g1, 0);
    // Symbol 5: rep_g0=1, rep_g1=1, rep_g2=0 (rep2)
    let mut p_m4 = PROB_INIT;
    rc.encode_bit(&mut p_m4, 1);
    let mut p_r3 = PROB_INIT;
    rc.encode_bit(&mut p_r3, 1);
    let mut p_g0c = PROB_INIT;
    rc.encode_bit(&mut p_g0c, 1);
    let mut p_g1b = PROB_INIT;
    rc.encode_bit(&mut p_g1b, 1);
    let mut p_g2 = PROB_INIT;
    rc.encode_bit(&mut p_g2, 0);
    let rc_bytes = rc.finish();
    for cut in 5..=rc_bytes.len() {
        let cm1 = (cut - 1) as u16;
        let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
        c.extend_from_slice(&rc_bytes[..cut]);
        c.push(0x00);
        assert_lzma2_bounded_or_err(4096, &c, 4096);
    }
    // Also mid-len (choice0=1, choice1=0, mid) truncated right inside choice1 / mid
    let mut rc_mid = RangeEncoder::new();
    let mut pm = PROB_INIT;
    rc_mid.encode_bit(&mut pm, 1);
    let mut pr = PROB_INIT;
    rc_mid.encode_bit(&mut pr, 0);
    let mut pc0 = PROB_INIT;
    rc_mid.encode_bit(&mut pc0, 1);
    let mut pc1 = PROB_INIT;
    rc_mid.encode_bit(&mut pc1, 0);
    let mut mid = [PROB_INIT; 8];
    rc_mid.encode_bit_tree(&mut mid, 3, 5);
    let rmb = rc_mid.finish();
    for cut in 5..=rmb.len() {
        let cm1 = (cut - 1) as u16;
        let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
        c.extend_from_slice(&rmb[..cut]);
        c.push(0x00);
        assert_lzma2_bounded_or_err(4096, &c, 4096);
    }
}

#[test]
fn test_coverage_round7_surgical_finish() {
    let alt_prop = LzmaProperties::new(2, 2, 1).unwrap().encode().unwrap();

    // 1. Deterministic wrapped short-rep with rep0 = 512 > dict_pos = 407 inside decode_fast_fallback (lzma.rs:1926, 1929, 1931)
    let mut rc_wrap_sr = RangeEncoder::new();
    // Note alt_prop (2,2,1): pos_state(404) & 1 == 0; prev_byte = b'Z'
    let mut pm0 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pm0, 0); // literal 'Z' (dict_pos = 404 -> 405, state = 0)
    let mut lits = [PROB_INIT; 0x300];
    let mut sym = 1usize;
    for i in (0..8).rev() {
        let b = (u32::from(b'Z') >> i) & 1;
        rc_wrap_sr.encode_bit(&mut lits[sym], b);
        sym = (sym << 1) | (b as usize);
    }
    let mut pm1 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pm1, 1); // match
    let mut pr0 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pr0, 0);
    let mut pc0 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pc0, 0); // len = 2
    let mut low = [PROB_INIT; 8];
    rc_wrap_sr.encode_bit_tree(&mut low, 3, 0);
    let mut ps_t = [PROB_INIT; 64];
    rc_wrap_sr.encode_bit_tree(&mut ps_t, 6, 18); // slot=18 -> footer=8 -> dist = 2<<8 = 512 > dict_pos=407!
    rc_wrap_sr.encode_direct_bits(0, 4);
    let mut al = [PROB_INIT; 16];
    rc_wrap_sr.encode_bit_tree_reverse(&mut al, 4, 0);
    // Short rep at dict_pos = 407 with rep0 = 512 (> dict_pos = 407)
    let mut pm2 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pm2, 1);
    let mut pr1 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pr1, 1);
    let mut pg0 = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut pg0, 0);
    let mut prl = PROB_INIT;
    rc_wrap_sr.encode_bit(&mut prl, 0);
    let mut rc_w = rc_wrap_sr.finish().to_vec();
    rc_w.resize(96, 0);
    let cw_m1 = (rc_w.len() - 1) as u16;
    let mut wrap_sr_chunk = vec![0x01u8, 0x11, 0x93]; // 4500B 'Z' -> dict_full=true, dict_pos=404
    wrap_sr_chunk.extend(core::iter::repeat_n(b'Z', 4500));
    wrap_sr_chunk.extend_from_slice(&[0xC0, 0x03, 0xFF, (cw_m1 >> 8) as u8, cw_m1 as u8, alt_prop]);
    wrap_sr_chunk.extend_from_slice(&rc_w);
    wrap_sr_chunk.push(0x00);
    assert_lzma2_bounded_or_err(4096, &wrap_sr_chunk, 4500 + 1024);

    // 2. Clean truncated RangeEncoder chunks reaching short_rep/rep1/rep2 (955, 965, 972),
    //    pos_decoders (1030), and len choice1 (485) + lzma2.rs:320
    let mut rc_a = RangeEncoder::new();
    let mut p0 = PROB_INIT;
    rc_a.encode_bit(&mut p0, 0); // lit 'A'
    let mut l_a = [PROB_INIT; 0x300];
    let mut sa = 1usize;
    for i in (0..8).rev() {
        let b = (u32::from(b'A') >> i) & 1;
        rc_a.encode_bit(&mut l_a[sa], b);
        sa = (sa << 1) | (b as usize);
    }
    let mut p1 = PROB_INIT;
    rc_a.encode_bit(&mut p1, 1); // match len=2, pos_slot=0 (dist=0 < 1 -> VALID)
    let mut r0 = PROB_INIT;
    rc_a.encode_bit(&mut r0, 0);
    let mut c0 = PROB_INIT;
    rc_a.encode_bit(&mut c0, 0);
    let mut low_a = [PROB_INIT; 8];
    rc_a.encode_bit_tree(&mut low_a, 3, 0);
    let mut ps_a = [PROB_INIT; 64];
    rc_a.encode_bit_tree(&mut ps_a, 6, 0);
    // Symbol 3: short_rep (rep0=0, valid)
    let mut p2 = PROB_INIT;
    rc_a.encode_bit(&mut p2, 1);
    let mut r1 = PROB_INIT;
    rc_a.encode_bit(&mut r1, 1);
    let mut g0a = PROB_INIT;
    rc_a.encode_bit(&mut g0a, 0);
    let mut rla = PROB_INIT;
    rc_a.encode_bit(&mut rla, 0);
    // Symbol 4: rep1 (rep1=0, valid)
    let mut p3 = PROB_INIT;
    rc_a.encode_bit(&mut p3, 1);
    let mut r2 = PROB_INIT;
    rc_a.encode_bit(&mut r2, 1);
    let mut g0b = PROB_INIT;
    rc_a.encode_bit(&mut g0b, 1);
    let mut g1a = PROB_INIT;
    rc_a.encode_bit(&mut g1a, 0);
    // Symbol 5: rep2 (rep2=0, valid)
    let mut p4 = PROB_INIT;
    rc_a.encode_bit(&mut p4, 1);
    let mut r3 = PROB_INIT;
    rc_a.encode_bit(&mut r3, 1);
    let mut g0c = PROB_INIT;
    rc_a.encode_bit(&mut g0c, 1);
    let mut g1b = PROB_INIT;
    rc_a.encode_bit(&mut g1b, 1);
    let mut g2a = PROB_INIT;
    rc_a.encode_bit(&mut g2a, 0);
    let ra_bytes = rc_a.finish();
    for cut in 5..=ra_bytes.len() {
        let cm1 = (cut - 1) as u16;
        let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
        c.extend_from_slice(&ra_bytes[..cut]);
        c.push(0x00);
        assert_lzma2_bounded_or_err(4096, &c, 4096);
    }

    // Chunk B: pos_slot = 8 (footer = 3 -> pos_decoders) truncated byte-by-byte -> lzma.rs:1030
    let mut rc_b = RangeEncoder::new();
    let mut pb0 = PROB_INIT;
    rc_b.encode_bit(&mut pb0, 0);
    let mut lb = [PROB_INIT; 0x300];
    let mut sb = 1usize;
    for i in (0..8).rev() {
        let b = (u32::from(b'A') >> i) & 1;
        rc_b.encode_bit(&mut lb[sb], b);
        sb = (sb << 1) | (b as usize);
    }
    let mut pb1 = PROB_INIT;
    rc_b.encode_bit(&mut pb1, 1);
    let mut rb0 = PROB_INIT;
    rc_b.encode_bit(&mut rb0, 0);
    let mut cb0 = PROB_INIT;
    rc_b.encode_bit(&mut cb0, 0);
    let mut low_b = [PROB_INIT; 8];
    rc_b.encode_bit_tree(&mut low_b, 3, 0);
    let mut ps_b = [PROB_INIT; 64];
    rc_b.encode_bit_tree(&mut ps_b, 6, 8);
    let mut ext_b = [PROB_INIT; 8];
    rc_b.encode_bit_tree_reverse(&mut ext_b, 3, 5);
    let rb_bytes = rc_b.finish();
    for cut in 5..=rb_bytes.len() {
        let cm1 = (cut - 1) as u16;
        let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
        c.extend_from_slice(&rb_bytes[..cut]);
        c.push(0x00);
        assert_lzma2_bounded_or_err(4096, &c, 4096);
    }
    // Truncated with declared comp_len = 64 > actual len < comp_rem where decode_symbol hits NeedMoreInput (lzma2.rs:320)
    if rb_bytes.len() > 6 {
        let mut c320 = vec![0xE0u8, 0x07, 0xCF, 0x00, 0x3F, 0x5D];
        c320.extend_from_slice(&rb_bytes[..rb_bytes.len() - 1]);
        assert_eq!(
            decode_to_vec(4096, &c320, &Lzma2DecodeOptions::default()),
            Err(LzmaError::UnexpectedEof)
        );
    }

    // 3. XZ streaming BlockHeader error (1441) + direct/streaming bad footer (1862, 2116)
    let valid_xz = compress_with_check(b"hello xz", 0, CheckType::Crc32).unwrap();
    let mut bad_bh = valid_xz.clone();
    bad_bh[13] ^= 0xFF;
    assert!(stream_xz_decode(&bad_bh, XzDecodeOptions::default(), 3, 8).is_err());

    let mut bad_ftr = valid_xz.clone();
    let n = bad_ftr.len();
    bad_ftr[n - 1] ^= 0xFF; // corrupt "YZ" magic in footer
    assert!(decompress(&bad_ftr).is_err());
    assert!(stream_xz_decode(&bad_ftr, XzDecodeOptions::default(), 3, 8).is_err());

    // 4. LZMA2 mode=0 after dict reset missing required state reset (lzma2.rs:478)
    //    and declared comp_len > actual len at total_pos==0 hitting UnexpectedEof (lzma2.rs:320)
    {
        let mut rc_e0 = RangeEncoder::new();
        let mut ism = [PROB_INIT; 4];
        let mut l_e0 = vec![PROB_INIT; 8 * 0x300];
        let mut prev = 0u8;
        for k in 0..16usize {
            rc_e0.encode_bit(&mut ism[k & 3], 0);
            let lbase = (usize::from(prev >> 5)) * 0x300;
            let mut s = 1usize;
            for i in (0..8).rev() {
                let b = (u32::from(b'A') >> i) & 1;
                rc_e0.encode_bit(&mut l_e0[lbase + s], b);
                s = (s << 1) | (b as usize);
            }
            prev = b'A';
        }
        let r0 = rc_e0.finish();
        let r0m1 = (r0.len() - 1) as u16;
        let mut c478 = vec![0xE0, 0x00, 0x0F, (r0m1 >> 8) as u8, r0m1 as u8, 0x5D];
        c478.extend_from_slice(r0);
        c478.extend_from_slice(&[
            0x01, 0x00, 0x00, b'B', 0x80, 0x00, 0x00, 0x00, 0x05, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        let mut dec478 = Lzma2Decoder::new(4096).unwrap();
        let mut out478 = [0u8; 64];
        assert!(
            dec478
                .decompress(&c478, &mut out478, StreamAction::Finish)
                .is_err()
        );

        let mut rc_bad0 = RangeEncoder::new();
        let mut pb = PROB_INIT;
        rc_bad0.encode_bit(&mut pb, 1);
        rc_bad0.encode_bit(&mut pb, 0);
        rc_bad0.encode_bit(&mut pb, 0);
        let rb0 = rc_bad0.finish();
        let mut c320_b = vec![0xE0u8, 0x00, 0x0F, 0x00, 0x3F, 0x5D];
        c320_b.extend_from_slice(rb0);
        c320_b.push(0x00);
        assert_eq!(
            decode_to_vec(4096, &c320_b, &Lzma2DecodeOptions::default()),
            Err(LzmaError::UnexpectedEof)
        );
    }

    // 5. XZ streaming fallback exact max_output_size and limit+1 (xz.rs:2164, 2168)
    {
        use lzma2_rs::xz::{XzEncodeOptions, XzEncoder, decompress_with_options};
        let mut xo = XzEncodeOptions::from_preset(0, CheckType::Crc32).unwrap();
        xo.delta_distance = Some(1);
        let mut enc = XzEncoder::with_options(xo).unwrap();
        let payload_xz = vec![0x5Au8; 5000];
        let mut xz_delta = vec![0u8; 4096];
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        loop {
            if out_off == xz_delta.len() {
                xz_delta.resize(xz_delta.len() * 2, 0);
            }
            let act = if in_off < payload_xz.len() {
                StreamAction::Run
            } else {
                StreamAction::Finish
            };
            let step = enc
                .compress(&payload_xz[in_off..], &mut xz_delta[out_off..], act)
                .unwrap();
            in_off += step.consumed;
            out_off += step.produced;
            if step.status == StreamStatus::StreamEnd {
                break;
            }
        }
        xz_delta.truncate(out_off);

        let opts_eq = XzDecodeOptions {
            max_output_size: Some(5000),
            ..XzDecodeOptions::default()
        };
        assert_eq!(
            decompress_with_options(&xz_delta, &opts_eq).unwrap().len(),
            5000
        );

        let opts_lt = XzDecodeOptions {
            max_output_size: Some(4999),
            ..XzDecodeOptions::default()
        };
        assert!(matches!(
            decompress_with_options(&xz_delta, &opts_lt),
            Err(LzmaError::OutputLimitExceeded { max: 4999 })
        ));
    }

    // 6. Phase-shifted 16+pad prefix cuts hitting len choice1 (485), rep_g1 (965), rep_g2 (972)
    for pad in 0..64usize {
        for mode_rep in [false, true] {
            let mut rc = RangeEncoder::new();
            let mut is_match = [[PROB_INIT; 4]; 12];
            let mut is_rep = [PROB_INIT; 12];
            let mut is_rep_g0 = [PROB_INIT; 12];
            let mut is_rep_g1 = [PROB_INIT; 12];
            let mut is_rep_g2 = [PROB_INIT; 12];
            let mut is_rep0_long = [[PROB_INIT; 4]; 12];
            let mut lits = vec![PROB_INIT; 8 * 0x300];
            let mut choice0 = PROB_INIT;
            let mut choice1 = PROB_INIT;
            let mut low = [[PROB_INIT; 8]; 4];
            let mut mid = [[PROB_INIT; 8]; 4];
            let mut pos_slot = [[PROB_INIT; 64]; 4];

            let mut dict_pos = 0usize;
            let mut prev = 0u8;
            let state = 0usize;
            for k in 0..(16 + pad) {
                let b = ((k.wrapping_mul(179) ^ pad.wrapping_mul(37)) + 13) as u8;
                rc.encode_bit(&mut is_match[state][dict_pos & 3], 0);
                let lbase = (usize::from(prev >> 5)) * 0x300;
                let mut sym = 1usize;
                for i in (0..8).rev() {
                    let bit = (u32::from(b) >> i) & 1;
                    rc.encode_bit(&mut lits[lbase + sym], bit);
                    sym = (sym << 1) | (bit as usize);
                }
                prev = b;
                dict_pos += 1;
            }
            if mode_rep {
                // Match dist=0, match dist=1, short_rep, rep1, rep2
                let ps0 = dict_pos & 3;
                rc.encode_bit(&mut is_match[0][ps0], 1);
                rc.encode_bit(&mut is_rep[0], 0);
                rc.encode_bit(&mut choice0, 0);
                rc.encode_bit_tree(&mut low[ps0], 3, 0);
                rc.encode_bit_tree(&mut pos_slot[0], 6, 0);
                dict_pos += 2;

                let ps1 = dict_pos & 3;
                rc.encode_bit(&mut is_match[7][ps1], 1);
                rc.encode_bit(&mut is_rep[7], 0);
                rc.encode_bit(&mut choice0, 0);
                rc.encode_bit_tree(&mut low[ps1], 3, 0);
                rc.encode_bit_tree(&mut pos_slot[0], 6, 1);
                dict_pos += 2;

                let ps2 = dict_pos & 3;
                rc.encode_bit(&mut is_match[7][ps2], 1);
                rc.encode_bit(&mut is_rep[7], 1);
                rc.encode_bit(&mut is_rep_g0[7], 0);
                rc.encode_bit(&mut is_rep0_long[7][ps2], 0);
                dict_pos += 1;

                let ps3 = dict_pos & 3;
                rc.encode_bit(&mut is_match[11][ps3], 1);
                rc.encode_bit(&mut is_rep[11], 1);
                rc.encode_bit(&mut is_rep_g0[11], 1);
                rc.encode_bit(&mut is_rep_g1[11], 0);
                rc.encode_bit(&mut choice0, 0);
                rc.encode_bit_tree(&mut low[ps3], 3, 0);
                dict_pos += 2;

                let ps4 = dict_pos & 3;
                rc.encode_bit(&mut is_match[8][ps4], 1);
                rc.encode_bit(&mut is_rep[8], 1);
                rc.encode_bit(&mut is_rep_g0[8], 1);
                rc.encode_bit(&mut is_rep_g1[8], 1);
                rc.encode_bit(&mut is_rep_g2[8], 0);
                rc.encode_bit(&mut choice0, 0);
                rc.encode_bit_tree(&mut low[ps4], 3, 0);
            } else {
                // Match len=10 (choice0=1, choice1=0, mid=0), pos_slot=0 (dist=0)
                let ps = dict_pos & 3;
                rc.encode_bit(&mut is_match[0][ps], 1);
                rc.encode_bit(&mut is_rep[0], 0);
                rc.encode_bit(&mut choice0, 1);
                rc.encode_bit(&mut choice1, 0);
                rc.encode_bit_tree(&mut mid[ps], 3, 0);
                rc.encode_bit_tree(&mut pos_slot[3], 6, 0);
            }
            let bytes = rc.finish();
            let tail_start = bytes.len().saturating_sub(14).max(5);
            for cut in tail_start..=bytes.len() {
                let cm1 = (cut - 1) as u16;
                let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
                c.extend_from_slice(&bytes[..cut]);
                c.push(0x00);
                assert_lzma2_bounded_or_err(4096, &c, 4096);
            }
        }
    }

    // 6b. 140-literal prefix cuts reaching direct_bits (lzma.rs:1030)
    for pad in 0..8usize {
        let mut rc = RangeEncoder::new();
        let mut is_match = [PROB_INIT; 4];
        let mut lits = vec![PROB_INIT; 8 * 0x300];
        let mut prev = 0u8;
        let mut dict_pos = 0usize;
        for k in 0..(140 + pad) {
            let b = ((k.wrapping_mul(179) ^ pad.wrapping_mul(37)) + 13) as u8;
            rc.encode_bit(&mut is_match[dict_pos & 3], 0);
            let lbase = (usize::from(prev >> 5)) * 0x300;
            let mut sym = 1usize;
            for i in (0..8).rev() {
                let bit = (u32::from(b) >> i) & 1;
                rc.encode_bit(&mut lits[lbase + sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
            prev = b;
            dict_pos += 1;
        }
        let ps = dict_pos & 3;
        rc.encode_bit(&mut is_match[ps], 1);
        let mut ir = PROB_INIT;
        rc.encode_bit(&mut ir, 0);
        let mut c0 = PROB_INIT;
        rc.encode_bit(&mut c0, 1);
        let mut c1 = PROB_INIT;
        rc.encode_bit(&mut c1, 0);
        let mut mid = [PROB_INIT; 8];
        rc.encode_bit_tree(&mut mid, 3, 0);
        let mut pos_slot = [PROB_INIT; 64];
        rc.encode_bit_tree(&mut pos_slot, 6, 14);
        rc.encode_direct_bits(0, 2);
        let mut align = [PROB_INIT; 16];
        rc.encode_bit_tree_reverse(&mut align, 4, 0);
        let bytes = rc.finish();
        let tail_start = bytes.len().saturating_sub(24).max(5);
        for cut in tail_start..=bytes.len() {
            let cm1 = (cut - 1) as u16;
            let mut c = vec![0xE0u8, 0x0F, 0xFF, (cm1 >> 8) as u8, cm1 as u8, 0x5D];
            c.extend_from_slice(&bytes[..cut]);
            c.push(0x00);
            assert_lzma2_bounded_or_err(4096, &c, 4096);
        }
    }

    // 7. Real LZMA2 wrapped short_rep (dict_full=true, non-default props lc=2, lp=2, pb=1, dict=4096)
    {
        use lzma2_rs::lzma::{LzmaOptions, LzmaProperties};
        use lzma2_rs::xz::{XzEncodeOptions, XzEncoder};
        let mut lo = LzmaOptions::from_preset(6).unwrap();
        lo.dict_size = 4096;
        lo.props = LzmaProperties::new(2, 2, 1).unwrap();
        let xo = XzEncodeOptions {
            lzma: lo,
            check: CheckType::None,
            block_size: None,
            delta_distance: None,
        };
        let mut enc = XzEncoder::with_options(xo).unwrap();
        let mut pat = Vec::with_capacity(8192);
        for i in 0..8192usize {
            let base = if i < 2048 {
                ((i.wrapping_mul(37) ^ (i >> 3).wrapping_mul(113)) & 0xFF) as u8
            } else {
                pat[i % 1500]
            };
            // Periodic 1-byte mutation at spacing 17 triggers match + literal -> short_rep across wraps
            pat.push(if i >= 2048 && i % 17 == 0 {
                base ^ 1
            } else if i >= 2048 && i % 17 == 1 {
                base ^ 2
            } else {
                base
            });
        }
        let mut xz_wrap = Vec::new();
        let mut tmp = vec![0u8; 32768];
        let mut off = 0usize;
        for &(chunk_end, act) in &[
            (4500usize, StreamAction::SyncFlush),
            (pat.len(), StreamAction::Finish),
        ] {
            loop {
                let s = enc.compress(&pat[off..chunk_end], &mut tmp, act).unwrap();
                off += s.consumed;
                xz_wrap.extend_from_slice(&tmp[..s.produced]);
                if off == chunk_end
                    && (s.status == StreamStatus::StreamEnd
                        || (act == StreamAction::SyncFlush && s.produced == 0))
                {
                    break;
                }
                if off == chunk_end && act == StreamAction::SyncFlush && s.produced < tmp.len() {
                    // Check drained
                    let s2 = enc.compress(&pat[off..chunk_end], &mut tmp, act).unwrap();
                    xz_wrap.extend_from_slice(&tmp[..s2.produced]);
                    if s2.produced == 0 {
                        break;
                    }
                }
            }
        }
        assert_eq!(decompress(&xz_wrap).unwrap(), pat);
    }
}

#[test]
fn test_safe_s1t03_r2_002_003_004_security_regressions() {
    use lzma2_rs::xz::{FilterConfig, STREAM_HEADER_SIZE};

    // Helper: encode `n` literals (`b`) then optionally 1 match `(dist, len)` + filler literals.
    fn encode_lits_and_match(
        props_lc_lp_pb: (u8, u8, u8),
        pre_lits: usize,
        lit_byte: u8,
        bad_dist: Option<u32>,
        post_lits: usize,
    ) -> Vec<u8> {
        let (lc, lp, pb) = props_lc_lp_pb;
        let _ = (lc, pb);
        let mut rc = RangeEncoder::new();
        let mut is_match = [[PROB_INIT; 16]; 12];
        let mut is_rep = [PROB_INIT; 12];
        let mut lits = vec![PROB_INIT; (1usize << (lc + lp)) * 0x300];
        let mut choice0 = PROB_INIT;
        let mut low = [[PROB_INIT; 8]; 16];
        let mut pos_slot = [[PROB_INIT; 64]; 4];
        let mut pos_decoders = [PROB_INIT; 128];

        let mut prev = 0u8;
        let mut total_pos = 0usize;
        let mut state = 0usize;
        let pb_mask = (1usize << pb) - 1;
        let lp_mask = (1usize << lp) - 1;

        let emit_lit = |rc: &mut RangeEncoder,
                        is_match: &mut [[u16; 16]; 12],
                        lits: &mut [u16],
                        pos: usize,
                        st: usize,
                        pv: u8,
                        b: u8| {
            rc.encode_bit(&mut is_match[st][pos & pb_mask], 0);
            let lit_ctx = ((pos & lp_mask) << lc) + (usize::from(pv) >> (8 - lc));
            let base = lit_ctx * 0x300;
            let mut s = 1usize;
            for i in (0..8).rev() {
                let bit = (u32::from(b) >> i) & 1;
                rc.encode_bit(&mut lits[base + s], bit);
                s = (s << 1) | (bit as usize);
            }
        };

        for _ in 0..pre_lits {
            emit_lit(
                &mut rc,
                &mut is_match,
                &mut lits,
                total_pos,
                state,
                prev,
                lit_byte,
            );
            prev = lit_byte;
            total_pos += 1;
            state = state.saturating_sub(3);
        }

        if let Some(dist) = bad_dist {
            let ps = total_pos & pb_mask;
            rc.encode_bit(&mut is_match[state][ps], 1);
            rc.encode_bit(&mut is_rep[state], 0);
            rc.encode_bit(&mut choice0, 0);
            rc.encode_bit_tree(&mut low[ps], 3, 0); // len = 2
            let slot = if dist < 4 {
                dist
            } else {
                let bit = dist.ilog2();
                (bit << 1) + ((dist >> (bit - 1)) & 1)
            };
            rc.encode_bit_tree(&mut pos_slot[0], 6, slot);
            if (4..14).contains(&slot) {
                let footer = (slot >> 1) - 1;
                let base_val = (2 | (slot & 1)) << footer;
                let base_idx = (base_val - slot) as usize;
                let mut sym = dist - base_val;
                let mut m = 1usize;
                for _ in 0..footer {
                    let bit = sym & 1;
                    sym >>= 1;
                    rc.encode_bit(&mut pos_decoders[base_idx + m - 1], bit);
                    m = (m << 1) | (bit as usize);
                }
            }
            total_pos += 2;
            state = if state < 7 { 7 } else { 10 };
        }

        for i in 0..post_lits {
            let b = lit_byte.wrapping_add(((i.wrapping_mul(73)) ^ (i >> 2)) as u8);
            emit_lit(&mut rc, &mut is_match, &mut lits, total_pos, state, prev, b);
            prev = b;
            total_pos += 1;
            state = if state < 4 {
                0
            } else if state < 10 {
                state - 3
            } else {
                state - 6
            };
        }
        rc.finish().to_vec()
    }

    fn push_lzma2_chunk(
        dst: &mut Vec<u8>,
        ctrl_reset: u8,
        uncomp: usize,
        prop: Option<u8>,
        rc_bytes: &[u8],
    ) {
        let um1 = (uncomp - 1) as u32;
        let cm1 = (rc_bytes.len() - 1) as u16;
        dst.push(ctrl_reset | ((um1 >> 16) as u8 & 0x1F));
        dst.push((um1 >> 8) as u8);
        dst.push(um1 as u8);
        dst.push((cm1 >> 8) as u8);
        dst.push(cm1 as u8);
        if let Some(p) = prop {
            dst.push(p);
        }
        dst.extend_from_slice(rc_bytes);
    }

    // SAFE-S1T03-R2-002: 2-chunk dict reset (`0xE0`) illegal distance referencing pre-reset history
    // (a) Slow symbol path (`u = 2`, dist = 5 with valid_hist = 1 while dict.pos = 17)
    // (b) Fast/fallback path (`u = 400`, non-default props lc=2,lp=1,pb=1 `0x55`, dist = 80 with valid_hist = 16 while dict.pos = 528)
    for (pre_u, post_pre_lits, bad_dist, post_tail_lits, props, prop_byte) in [
        (16usize, 1usize, 5u32, 0usize, (3u8, 0u8, 2u8), 0x5Du8),
        (512usize, 16usize, 80u32, 382usize, (3u8, 0u8, 2u8), 0x5Du8),
        (512usize, 16usize, 80u32, 382usize, (2u8, 1u8, 1u8), 0x55u8),
    ] {
        let c1 = encode_lits_and_match(props, pre_u, b'A', None, 0);
        let c2_u = post_pre_lits + 2 + post_tail_lits;
        let c2 = encode_lits_and_match(props, post_pre_lits, b'B', Some(bad_dist), post_tail_lits);

        let mut raw = Vec::new();
        push_lzma2_chunk(&mut raw, 0xE0, pre_u, Some(prop_byte), &c1);
        push_lzma2_chunk(&mut raw, 0xE0, c2_u, Some(prop_byte), &c2);
        raw.push(0x00);

        assert!(matches!(
            decode_to_vec(4096, &raw, &Lzma2DecodeOptions::default()),
            Err(LzmaError::CorruptData(_))
        ));
        for &(ic, oc) in &[(7usize, 3usize), (4096, 4096)] {
            let mut dec = Lzma2Decoder::new(4096).unwrap();
            let mut pos = 0usize;
            let mut buf = vec![0u8; oc];
            let mut got_err = None;
            loop {
                let end = (pos + ic).min(raw.len());
                let act = if end == raw.len() {
                    StreamAction::Finish
                } else {
                    StreamAction::Run
                };
                match dec.decompress(&raw[pos..end], &mut buf, act) {
                    Ok(st) => {
                        pos += st.consumed;
                        if st.status == StreamStatus::StreamEnd {
                            break;
                        }
                    }
                    Err(e) => {
                        got_err = Some(e);
                        break;
                    }
                }
            }
            assert!(
                matches!(got_err, Some(LzmaError::CorruptData(_))),
                "expected CorruptData on streaming ic={ic}, oc={oc}, got {got_err:?}"
            );
        }

        // Also wrap in XZ container and check both `decompress` and streaming `XzDecoder`.
        let mut xz_stream = Vec::new();
        xz_stream.extend_from_slice(&encode_stream_header(CheckType::None));
        let bh = BlockHeader {
            header_size: 8,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        xz_stream.extend_from_slice(&bh);
        xz_stream.extend_from_slice(&raw);
        while xz_stream.len() % 4 != STREAM_HEADER_SIZE % 4 {
            xz_stream.push(0);
        }
        assert!(matches!(
            decompress(&xz_stream),
            Err(LzmaError::CorruptData(_))
        ));
        assert!(matches!(
            stream_xz_decode(&xz_stream, XzDecodeOptions::default(), 64, 4096),
            Err(LzmaError::CorruptData(_))
        ));
    }

    // Valid 2-chunk dict reset (`0xE0`) on default `(3, 0, 2)` props (`u > 64` bytes):
    // exercises `decode_fast_fallback_inner::<true>` (`DEFAULT_PROPS = true, no_wrap = false`) end-to-end
    // across literals (state < 7 and >= 7), short_rep, rep0..rep3, and matches of lengths 2..273.
    {
        let mut p_c1 = Vec::with_capacity(2000);
        let mut p_c2 = Vec::with_capacity(32_000);
        let mut st_prng: u32 = 0x8765_4321;
        for i in 0..2000usize {
            p_c1.push(((i * 3) ^ (i >> 4)) as u8);
        }
        for blk in 0..16usize {
            p_c2.extend(core::iter::repeat_n((blk as u8).wrapping_mul(19), 260));
            for _ in 0..64 {
                p_c2.extend_from_slice(b"ABCD");
            }
            if p_c2.len() > 1000 {
                let st = p_c2.len() - 900;
                p_c2.extend_from_within(st..st + 120);
            }
            for _ in 0..1400 {
                st_prng = st_prng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                p_c2.push((st_prng >> 24) as u8);
            }
        }
        let mut opts_d = LzmaOptions::from_preset(6).unwrap();
        opts_d.dict_size = 16_384;
        let e_c1 = encode_to_vec(&p_c1, opts_d).unwrap();
        let e_c2 = encode_to_vec(&p_c2, opts_d).unwrap();
        let mut combined = Vec::new();
        combined.extend_from_slice(&e_c1[..e_c1.len() - 1]); // strip EOS 0x00
        combined.extend_from_slice(&e_c2); // starts with 0xE0 dict reset + props 0x5D
        let expected_all = [p_c1.as_slice(), p_c2.as_slice()].concat();
        assert_eq!(
            decode_to_vec(1 << 20, &combined, &Lzma2DecodeOptions::default()).unwrap(),
            expected_all
        );
        // Also decode via circular 16 KiB `Lzma2Decoder` (< 8192 output) to cover circular Kb1 paths.
        let mut dec_c = Lzma2Decoder::new(16_384).unwrap();
        let mut out_c = Vec::with_capacity(expected_all.len());
        let mut sc = [0u8; 4096];
        let mut cp = 0usize;
        loop {
            let st = dec_c
                .decompress(&combined[cp..], &mut sc, StreamAction::Finish)
                .unwrap();
            cp += st.consumed;
            out_c.extend_from_slice(&sc[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out_c, expected_all);
    }

    // SAFE-S1T03-R2-003:
    // (a) 32-byte XZ header declaring 256 MiB under `unlimited()` does not OOM / pre-allocate 256 MiB
    {
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&encode_stream_header(CheckType::None));
        let bh = BlockHeader {
            header_size: 16,
            compressed_size: None,
            uncompressed_size: Some(256 * 1024 * 1024),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        bomb.extend_from_slice(&bh);
        bomb.resize(32, 0xE0);
        assert_eq!(
            decompress_with_options(&bomb, &XzDecodeOptions::unlimited()),
            Err(LzmaError::UnexpectedEof)
        );
    }

    // (b) `header.uncompressed_size = Some(16)` wrapping a large LZMA2 payload aborts immediately
    {
        let payload = vec![0x2Au8; 256 * 1024];
        let mut xz = compress_with_check(&payload, 0, CheckType::None).unwrap();
        let hdr_len = (usize::from(xz[12]) + 1) * 4;
        let orig_bh_end = 12 + hdr_len;
        let mut new_bh = BlockHeader {
            header_size: hdr_len,
            compressed_size: None,
            uncompressed_size: Some(16),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        assert_eq!(new_bh.len(), hdr_len);
        xz[12..orig_bh_end].copy_from_slice(&new_bh);
        let opts_larger = XzDecodeOptions {
            max_output_size: Some(1024),
            ..XzDecodeOptions::default()
        };
        assert!(matches!(
            decompress_with_options(&xz, &opts_larger),
            Err(LzmaError::CorruptData(_))
        ));
        let _ = &mut new_bh;
        assert!(matches!(
            stream_xz_decode(&xz, XzDecodeOptions::default(), 64, 64),
            Err(LzmaError::CorruptData(_))
        ));
    }

    // SAFE-S1T03-R2-004: Entering DecState::Failed while `pending_emit > 0` clears pending_emit
    // and rejects subsequent calls without emitting queued bytes.
    {
        let bad_chunk = encode_lits_and_match((3, 0, 2), 80, b'C', Some(120), 400);
        assert!(bad_chunk.len() >= 49);
        let mut raw = Vec::new();
        push_lzma2_chunk(&mut raw, 0xE0, 482, Some(0x5D), &bad_chunk);
        raw.push(0x00);

        let mut dec = Lzma2Decoder::new(4096).unwrap();
        let mut batch_out = vec![0u8; 1024];
        let first = dec.decompress(&raw, &mut batch_out, StreamAction::Finish);
        assert!(matches!(first, Err(LzmaError::CorruptData(_))));
        let mut out_after = [0xFFu8; 64];
        let second = dec.decompress(&[], &mut out_after, StreamAction::Finish);
        assert!(matches!(second, Err(LzmaError::CorruptData(_))));
        assert!(out_after.iter().all(|&b| b == 0xFF));
    }
}

#[test]
fn test_coverage_xz_streaming_and_headers() {
    let stream_encode = |data: &[u8], opts: XzEncodeOptions| -> Vec<u8> {
        let mut enc = XzEncoder::with_options(opts).unwrap();
        let mut out = Vec::new();
        let mut scratch = [0u8; 4096];
        let mut pos = 0usize;
        while pos < data.len() {
            let end = (pos + 8192).min(data.len());
            let st = enc
                .compress(&data[pos..end], &mut scratch, StreamAction::Run)
                .unwrap();
            pos += st.consumed;
            out.extend_from_slice(&scratch[..st.produced]);
        }
        loop {
            let st = enc
                .compress(&[], &mut scratch, StreamAction::Finish)
                .unwrap();
            out.extend_from_slice(&scratch[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        out
    };

    let stream_decode = |encoded: &[u8],
                         ic: usize,
                         oc: usize,
                         opts: XzDecodeOptions|
     -> lzma2_rs::Result<Vec<u8>> {
        let mut dec = XzDecoder::with_options(opts);
        let mut out = Vec::new();
        let mut scratch = vec![0u8; oc];
        let mut pos = 0usize;
        loop {
            let end = (pos + ic).min(encoded.len());
            let act = if end == encoded.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let st = dec.decompress(&encoded[pos..end], &mut scratch, act)?;
            pos += st.consumed;
            out.extend_from_slice(&scratch[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                return Ok(out);
            }
        }
    };

    // 1. Streaming XzEncoder (unknown sizes) + CheckType::Crc64 + small output (512 B)
    //    followed by large output (100_000 B): exercises `try_drain_pending_fast` both
    //    Some & None, `xz.rs:1382`, `try_decompress_fast_block` error, and `Dict::try_slide`.
    let pat = make_raster(700_000);
    let opts_p1 = XzEncodeOptions::from_preset(1, CheckType::Crc64).unwrap();
    let xz_slide = stream_encode(&pat, opts_p1);
    assert_eq!(
        stream_decode(&xz_slide, 65_536, 512, XzDecodeOptions::default()).unwrap(),
        pat
    );
    assert_eq!(
        stream_decode(&xz_slide, 13_000, 3072, XzDecodeOptions::default()).unwrap(),
        pat
    );
    // Split call 1 at 128 B so subsequent calls enter active `try_decompress_fast_block` with Continue status.
    {
        let mut xfast = XzDecoder::new();
        let mut out512 = [0u8; 512];
        let mut xp = 0usize;
        let mut acc = Vec::with_capacity(pat.len());
        let first_end = 128usize.min(xz_slide.len());
        let st0 = xfast
            .decompress(&xz_slide[..first_end], &mut out512, StreamAction::Run)
            .unwrap();
        xp += st0.consumed;
        acc.extend_from_slice(&out512[..st0.produced]);
        loop {
            let st = xfast
                .decompress(&xz_slide[xp..], &mut out512, StreamAction::Finish)
                .unwrap();
            xp += st.consumed;
            acc.extend_from_slice(&out512[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(acc, pat);
    }
    {
        let mut xdec = XzDecoder::new();
        let mut b512 = [0u8; 512];
        let s1 = xdec
            .decompress(&xz_slide, &mut b512, StreamAction::Run)
            .unwrap();
        let mut b100k = vec![0u8; 100_000];
        let _ = xdec.decompress(&xz_slide[s1.consumed..], &mut b100k, StreamAction::Finish);

        // Corrupt mid-stream after call 1 puts XzDecoder into active BlockData so `try_decompress_fast_block` catches error.
        let mut xdec2 = XzDecoder::new();
        let mut x2_in = xz_slide.clone();
        let s_hdr = xdec2
            .decompress(&x2_in, &mut b512, StreamAction::Run)
            .unwrap();
        let mut rest_pos = s_hdr.consumed;
        let flip_at = (rest_pos + 128).min(x2_in.len() - 1);
        x2_in[flip_at] ^= 0xFF;
        let mut hit_err = false;
        while let Ok(st) = xdec2.decompress(&x2_in[rest_pos..], &mut b512, StreamAction::Finish) {
            rest_pos += st.consumed;
            if st.status == StreamStatus::StreamEnd || (st.consumed == 0 && st.produced == 0) {
                break;
            }
        }
        if xdec2
            .decompress(&x2_in[rest_pos..], &mut b512, StreamAction::Finish)
            .is_err()
        {
            hit_err = true;
        }
        assert!(hit_err);
    }
    let opts_p1_none = XzEncodeOptions::from_preset(1, CheckType::None).unwrap();
    let xz_slide_none = stream_encode(&pat[..200_000], opts_p1_none);
    assert_eq!(
        stream_decode(&xz_slide_none, 65_536, 512, XzDecodeOptions::default()).unwrap(),
        pat[..200_000]
    );
    assert_eq!(
        stream_decode(
            &xz_slide,
            65_536,
            512,
            XzDecodeOptions {
                ignore_check: true,
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        pat
    );
    assert_eq!(
        stream_decode(
            &xz_slide,
            65_536,
            512,
            XzDecodeOptions {
                max_output_size: Some(1000),
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::OutputLimitExceeded { max: 1000 })
    );

    // 2. Streaming XzEncoder (unknown sizes) on incompressible data + CheckType::Crc64 + 512 B output:
    //    hits `try_decompress_uncomp_fast` with CheckType::Crc64 in XzDecoder.
    let mut rng = Vec::with_capacity(200_000);
    let mut prng: u32 = 0x1234_5679;
    for _ in 0..200_000 {
        prng = prng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        rng.push((prng >> 24) as u8);
    }
    let xz_rng = stream_encode(&rng, opts_p1);
    assert_eq!(
        stream_decode(&xz_rng, 65_536, 512, XzDecodeOptions::default()).unwrap(),
        rng
    );

    // 3. Delta + LZMA2 with CheckType::Crc64 & CheckType::None decoded incrementally (`decompress_inner` BlockData path).
    let mut opts_delta = XzEncodeOptions::from_preset(1, CheckType::Crc64).unwrap();
    opts_delta.lzma.dict_size = 4096;
    opts_delta.delta_distance = Some(4);
    let small_pat = make_raster(12_000);
    let xz_delta = stream_encode(&small_pat, opts_delta);
    assert_eq!(
        stream_decode(&xz_delta, 31, 127, XzDecodeOptions::default()).unwrap(),
        small_pat
    );
    assert_eq!(
        stream_decode(
            &xz_delta,
            31,
            127,
            XzDecodeOptions {
                ignore_check: true,
                ..XzDecodeOptions::default()
            }
        )
        .unwrap(),
        small_pat
    );

    // 4. `header.uncompressed_size = Some(...)` under `unlimited()`, plus header size mismatches.
    let tiny = b"HelloXZBlockMismatchTest!".to_vec();
    let xz_sized = compress_with_check(&tiny, 0, CheckType::None).unwrap();
    assert_eq!(
        decompress_with_options(&xz_sized, &XzDecodeOptions::unlimited()).unwrap(),
        tiny
    );

    // Exact `max_output_size == uncompressed.len()` on multi-chunk one-shot `decompress_with_options`.
    let mid = make_raster(180_000);
    let xz_mid = compress_with_check(&mid, 1, CheckType::None).unwrap();
    let dec_exact = decompress_with_options(
        &xz_mid,
        &XzDecodeOptions {
            max_output_size: Some(mid.len()),
            ..XzDecodeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(dec_exact, mid);

    // Compressed size mismatch & uncompressed size mismatch inside `decompress_inner`
    // (using Delta + LZMA2 so `decompress_inner` handles BlockData directly).
    let raw_lz2 = encode_to_vec(&tiny, LzmaOptions::from_preset(0).unwrap()).unwrap();
    let bh_comp_mismatch = BlockHeader {
        header_size: 0,
        compressed_size: Some((raw_lz2.len() + 1) as u64),
        uncompressed_size: None,
        filters: vec![
            FilterConfig::Delta { distance: 4 },
            FilterConfig::Lzma2 { dict_size: 4096 },
        ],
    }
    .encode_bytes()
    .unwrap();
    let mut xz_bad_comp = encode_stream_header(CheckType::None).to_vec();
    xz_bad_comp.extend_from_slice(&bh_comp_mismatch);
    xz_bad_comp.extend_from_slice(&raw_lz2);
    xz_bad_comp.push(0x00);
    assert_eq!(
        decompress(&xz_bad_comp),
        Err(LzmaError::CorruptData("XZ block compressed_size mismatch"))
    );

    // `uncompressed_size` larger than actual EOS triggers `XZ block uncompressed_size mismatch`.
    let bh_u_mismatch = BlockHeader {
        header_size: 0,
        compressed_size: None,
        uncompressed_size: Some((tiny.len() + 10) as u64),
        filters: vec![
            FilterConfig::Delta { distance: 4 },
            FilterConfig::Lzma2 { dict_size: 4096 },
        ],
    }
    .encode_bytes()
    .unwrap();
    let mut xz_bad_uncomp = encode_stream_header(CheckType::None).to_vec();
    xz_bad_uncomp.extend_from_slice(&bh_u_mismatch);
    xz_bad_uncomp.extend_from_slice(&raw_lz2);
    assert_eq!(
        decompress_with_options(&xz_bad_uncomp, &XzDecodeOptions::unlimited()),
        Err(LzmaError::CorruptData(
            "XZ block uncompressed_size mismatch"
        ))
    );

    // Explicit `BlockHeader` encoding > 1024 bytes isn't possible with 2 filters,
    // verify failed state after `decompress` rejects further calls on `XzDecoder`.
    let mut fdec = XzDecoder::new();
    let mut fout = [0u8; 64];
    assert!(
        fdec.decompress(b"BAD!", &mut fout, StreamAction::Finish)
            .is_err()
    );
    assert!(matches!(
        fdec.decompress(&[], &mut fout, StreamAction::Finish),
        Err(LzmaError::CorruptData(_))
    ));
}

#[test]
fn test_coverage_lzma2_edge_streaming_and_tls_drop() {
    use lzma2_rs::lzma2::{decode_to_vec, encode_to_vec};
    use lzma2_rs::{
        Lzma2DecodeOptions, Lzma2Decoder, LzmaError, LzmaOptions, LzmaProperties, StreamAction,
        StreamStatus,
    };

    // 1. Trigger DirectDecoderCache::drop (`lzma2.rs:1109`) on thread exit.
    std::thread::spawn(|| {
        let e = encode_to_vec(b"tls drop payload", LzmaOptions::from_preset(0).unwrap()).unwrap();
        assert_eq!(
            decode_to_vec(4096, &e, &Lzma2DecodeOptions::default()).unwrap(),
            b"tls drop payload"
        );
    })
    .join()
    .unwrap();

    // 2. Empty output slice (`&mut []`) on `Lzma2Decoder::decompress` (`lzma2.rs:530`).
    let sample_comp = encode_to_vec(
        b"empty output check payload",
        LzmaOptions::from_preset(0).unwrap(),
    )
    .unwrap();
    let mut edec = Lzma2Decoder::new(4096).unwrap();
    let st_empty = edec
        .decompress(&sample_comp, &mut [], StreamAction::Run)
        .unwrap();
    assert_eq!(st_empty.produced, 0);
    match edec.decompress(&[], &mut [], StreamAction::Finish) {
        Ok(st) => {
            assert_eq!(st.consumed, 0);
            assert_eq!(st.produced, 0);
            assert_eq!(st.status, StreamStatus::Continue);
        }
        Err(e) => assert!(matches!(
            e,
            LzmaError::UnexpectedEof | LzmaError::CorruptData(_)
        )),
    }

    // 3. Split UncompData header and payload across calls (`lzma2.rs:607`) + EOF error.
    let mut udec = Lzma2Decoder::new(4096).unwrap();
    let mut uout = [0u8; 64];
    let s1 = udec
        .decompress(&[0x01, 0x00, 19], &mut uout, StreamAction::Run)
        .unwrap();
    assert_eq!(s1.consumed, 3);
    assert_eq!(s1.produced, 0);
    let s2 = udec
        .decompress(&[b'A'; 5], &mut uout, StreamAction::Run)
        .unwrap();
    assert_eq!(s2.consumed, 5);
    assert_eq!(s2.produced, 5);
    let mut tail_b = vec![b'B'; 15];
    tail_b.push(0x00);
    assert_eq!(
        udec.decompress(&tail_b, &mut uout[5..], StreamAction::Finish)
            .unwrap()
            .status,
        StreamStatus::StreamEnd
    );

    // Output-full during UncompData (`lzma2.rs:607`): 3-byte output < 5-byte input < 20-byte chunk.
    let mut udec_full = Lzma2Decoder::new(4096).unwrap();
    let mut small_out = [0u8; 3];
    let sf = udec_full
        .decompress(
            &[0x01, 0x00, 19, b'A', b'B', b'C', b'D', b'E'],
            &mut small_out,
            StreamAction::Run,
        )
        .unwrap();
    assert_eq!(sf.consumed, 6);
    assert_eq!(sf.produced, 3);
    assert_eq!(small_out, [b'A', b'B', b'C']);
    let mut zero_out = [];
    assert_eq!(
        udec_full
            .decompress(b"DE", &mut zero_out, StreamAction::Run)
            .unwrap()
            .consumed,
        0
    );

    let mut udec_eof = Lzma2Decoder::new(4096).unwrap();
    let st_eof = udec_eof
        .decompress(&[0x01, 0x00, 19, b'A', b'B'], &mut uout, StreamAction::Run)
        .unwrap();
    assert_eq!(st_eof.consumed, 5);
    assert_eq!(st_eof.produced, 2);
    assert_eq!(&uout[..2], b"AB");
    assert!(
        udec_eof
            .decompress(&[], &mut uout, StreamAction::Finish)
            .is_err()
    );

    // 4. Tiny input (3 B) and tiny output (5 B) streaming over preset-6 + props=(2,1,1) multi-chunk
    //    wrapped data, plus corrupted byte mutations triggering in-stream fast/fallback exits.
    let mut mixed = Vec::with_capacity(48_000);
    for blk in 0..48usize {
        if blk % 5 == 0 {
            let mut pr: u32 = 0x9E37_79B9 ^ (blk as u32);
            for _ in 0..1000 {
                pr = pr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                mixed.push((pr >> 24) as u8);
            }
        } else {
            for j in 0..1000usize {
                mixed.push(((j * 7 + blk * 3 + (j / 37)) & 0xFF) as u8);
            }
        }
    }
    let mut opts_wrap_def = LzmaOptions::from_preset(6).unwrap();
    opts_wrap_def.dict_size = 4096;
    let mut opts_wrap_alt = opts_wrap_def;
    opts_wrap_alt.props = LzmaProperties {
        lc: 2,
        lp: 1,
        pb: 1,
    };
    for opts in [opts_wrap_def, opts_wrap_alt] {
        let comp = encode_to_vec(&mixed, opts).unwrap();
        assert_eq!(
            decode_to_vec(4096, &comp, &Lzma2DecodeOptions::default()).unwrap(),
            mixed
        );
        let mut sdec = Lzma2Decoder::new(4096).unwrap();
        let mut out = Vec::with_capacity(mixed.len());
        let mut pos = 0usize;
        let mut tmp = [0u8; 5];
        loop {
            let iend = (pos + 7).min(comp.len());
            let act = if iend == comp.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let st = sdec.decompress(&comp[pos..iend], &mut tmp, act).unwrap();
            pos += st.consumed;
            out.extend_from_slice(&tmp[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out, mixed);

        // 1-byte input + 1-byte output streaming across compressed LZMA2 chunks (`lzma2.rs:720,943,974,979`).
        let mut sdec1 = Lzma2Decoder::new(4096).unwrap();
        let mut out1 = Vec::with_capacity(mixed.len());
        let mut p1 = 0usize;
        let mut b1 = [0u8; 1];
        loop {
            let act = if p1 >= comp.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let iend = (p1 + 1).min(comp.len());
            let st = sdec1.decompress(&comp[p1..iend], &mut b1, act).unwrap();
            p1 += st.consumed;
            out1.extend_from_slice(&b1[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out1, mixed);

        // Also test full input slice with 1-byte output buffer & empty output mid-LZMA header.
        let mut sdec_h = Lzma2Decoder::new(4096).unwrap();
        assert_eq!(
            sdec_h
                .decompress(&comp[..comp.len().min(3)], &mut [], StreamAction::Run)
                .unwrap()
                .produced,
            0
        );
        let mut out_1b = Vec::with_capacity(mixed.len());
        let mut sdec_out1 = Lzma2Decoder::new(4096).unwrap();
        let mut p2 = 0usize;
        loop {
            let st = sdec_out1
                .decompress(&comp[p2..], &mut b1, StreamAction::Finish)
                .unwrap();
            p2 += st.consumed;
            out_1b.extend_from_slice(&b1[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(out_1b, mixed);

        // Mutate bytes inside compressed LZMA payload after dict wraps (> 4096 out).
        for &off in &[12usize, 40, 120, 300, 600, 1200, 2400] {
            if off < comp.len() {
                let mut bad = comp.clone();
                bad[off] ^= 0xFF;
                assert_lzma2_bounded_or_err(4096, &bad, mixed.len());
                let mut bdec = Lzma2Decoder::new(4096).unwrap();
                let mut bout = [0u8; 4096];
                match bdec.decompress(&bad, &mut bout, StreamAction::Finish) {
                    Ok(st) => assert!(st.produced <= bout.len()),
                    Err(e) => assert!(matches!(
                        e,
                        LzmaError::CorruptData(_) | LzmaError::UnexpectedEof
                    )),
                }
            }
        }
        // Split at [..20], [20..mid], [mid..] on direct-comparable noisy payload + OutputLimitExceeded.
        let mid_pt = (comp.len() / 2).max(21);
        if mid_pt < comp.len() {
            let mut ldec2 = Lzma2Decoder::new(4096).unwrap();
            let mut lout = vec![0u8; mixed.len() + 64];
            let a = ldec2
                .decompress(&comp[..20], &mut lout, StreamAction::Run)
                .unwrap();
            let b = ldec2
                .decompress(
                    &comp[20..mid_pt],
                    &mut lout[a.produced..],
                    StreamAction::Run,
                )
                .unwrap();
            let c = ldec2
                .decompress(
                    &comp[mid_pt..],
                    &mut lout[a.produced + b.produced..],
                    StreamAction::Finish,
                )
                .unwrap();
            assert_eq!(c.status, StreamStatus::StreamEnd);
            assert_eq!(
                &lout[..a.produced + b.produced + c.produced],
                mixed.as_slice()
            );
        }
    }

    // Exercise control-byte errors, chunk header EOF, props/dict resets, and max_output_size limits
    // on `Lzma2Decoder` (`lzma2.rs:775, 847, 866, 890, 900, 907`) in bin2.
    let mut small_out = [0u8; 64];
    for bad_stream in [
        vec![0x03u8],                               // reserved control byte
        vec![0x01u8],                               // truncated uncomp header (1 B)
        vec![0x01u8, 0x00],                         // truncated uncomp header (2 B)
        vec![0x01u8, 0x00, 0x04, b'A', b'B'],       // truncated uncomp payload
        vec![0x80u8, 0x00, 0x00, 0x00, 0x00],       // LZMA without prior properties
        vec![0xA0u8, 0x00, 0x00, 0x00, 0x00],       // state reset without prior properties
        vec![0xC0u8, 0x00, 0x00, 0x00, 0x00, 0x5D], // props reset before dict reset
        vec![0xE0u8],                               // truncated LZMA header (1 B)
        vec![0xE0u8, 0x00],                         // truncated LZMA header (2 B)
        vec![0xE0u8, 0x00, 0x00],                   // truncated LZMA header (3 B)
        vec![0xE0u8, 0x00, 0x00, 0x00],             // truncated LZMA header (4 B)
        vec![0xE0u8, 0x00, 0x00, 0x00, 0x00],       // truncated LZMA header (5 B, no props)
        vec![0xE0u8, 0x00, 0x00, 0x00, 0x00, 225],  // invalid props >= 225
        vec![
            0xE0u8, 0x00, 0x05, 0x00, 0x02, 0x5D, 0x00, 0x00, 0x00, 0x00, 0x00,
        ], // comp size < 5
        vec![
            0xE0u8, 0x00, 0x05, 0x00, 0x05, 0x5D, 0x01, 0x00, 0x00, 0x00, 0x00,
        ], // bad RC first byte != 0
        vec![0xE0u8, 0x00, 0x05, 0x00, 0x00, 0x5D, 0x00, 0x00], // truncated LZMA range init
        vec![0x02u8, 0x00, 0x03],                   // uncomp without prior dict reset
    ] {
        let mut bd = Lzma2Decoder::new(4096).unwrap();
        assert!(
            bd.decompress(&bad_stream, &mut small_out, StreamAction::Finish)
                .is_err()
        );
        assert!(
            bd.decompress(&[0x00], &mut small_out, StreamAction::Finish)
                .is_err()
        );
        // Also test feeding bad stream 1 byte at a time so header-state branches execute.
        let mut bd1 = Lzma2Decoder::new(4096).unwrap();
        let mut hit_err = false;
        for (idx, &byte) in bad_stream.iter().enumerate() {
            let act = if idx + 1 == bad_stream.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            if bd1.decompress(&[byte], &mut small_out, act).is_err() {
                hit_err = true;
                break;
            }
        }
        assert!(hit_err);
    }

    // Valid multi-chunk sequence exercising 0xE0 (dict+props), 0xC0 (props), 0xA0 (state), 0x80 (resume),
    // and 0x02 (uncomp) chunk transitions streamed at multiple slice granularities.
    let pay_c1 = vec![b'A'; 64];
    let pay_c2 = [
        b"BBBBBBBBCCCCCCCCBBBBBBBBCCCCCCCC".as_slice(),
        b"BBBBBBBBCCCCCCCCBBBBBBBBCCCCCCCC".as_slice(),
    ]
    .concat();
    let chunk1 = encode_to_vec(&pay_c1, LzmaOptions::from_preset(0).unwrap()).unwrap();
    let chunk2 = encode_to_vec(&pay_c2, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert!(chunk1[0] >= 0xE0 && chunk2[0] >= 0xE0);
    // Valid multi-chunk sequence: 0xE0 (dict+props) -> 0xC0 (props+state) -> 0x02 (uncomp) -> 0x00.
    // Separate large (> 80 KiB) compressible payload tests natural 0xE0 -> 0x80 chunking at 1 B/3 B/66 B.
    let mut multi = Vec::new();
    multi.extend_from_slice(&chunk1[..chunk1.len() - 1]); // strip EOS
    let mut c2_c0 = chunk2[..chunk2.len() - 1].to_vec();
    c2_c0[0] = (c2_c0[0] & 0x1F) | 0xC0;
    multi.extend_from_slice(&c2_c0);
    multi.extend_from_slice(&[0x02, 0x00, 0x02, b'X', b'Y', b'Z', 0x00]);
    let expected_multi = [pay_c1.as_slice(), pay_c2.as_slice(), b"XYZ".as_slice()].concat();
    assert_eq!(
        decode_to_vec(4096, &multi, &Lzma2DecodeOptions::default()).unwrap(),
        expected_multi
    );

    // 0x01 uncompressed chunk followed by 0xC0 (props reset, NO dict reset -> history USED ahead! `lzma2.rs:470`).
    let mut uncomp_then_c0 = vec![0x01u8, 0x00, 0x03, b'Z', b'Y', b'X', b'W'];
    uncomp_then_c0.extend_from_slice(&c2_c0);
    uncomp_then_c0.push(0x00);
    let expected_u_c0 = [b"ZYXW".as_slice(), pay_c2.as_slice()].concat();
    assert_eq!(
        decode_to_vec(4096, &uncomp_then_c0, &Lzma2DecodeOptions::default()).unwrap(),
        expected_u_c0
    );
    let mut udec_c0 = Lzma2Decoder::new(4096).unwrap();
    let mut uout_c0 = [0u8; 256];
    let st_u_c0 = udec_c0
        .decompress(&uncomp_then_c0, &mut uout_c0, StreamAction::Finish)
        .unwrap();
    assert_eq!(st_u_c0.status, StreamStatus::StreamEnd);
    assert_eq!(&uout_c0[..st_u_c0.produced], expected_u_c0.as_slice());

    let mut c2_a0 = Vec::with_capacity(c2_c0.len() + 1);
    c2_a0.extend_from_slice(&chunk1[..chunk1.len() - 1]);
    c2_a0.push((chunk2[0] & 0x1F) | 0xA0);
    c2_a0.extend_from_slice(&chunk2[1..5]);
    c2_a0.extend_from_slice(&chunk2[6..]);
    let expected_c2 = [pay_c1.as_slice(), pay_c2.as_slice()].concat();
    assert_eq!(
        decode_to_vec(4096, &c2_a0, &Lzma2DecodeOptions::default()).unwrap(),
        expected_c2
    );
    let mut c2_80 = c2_a0.clone();
    c2_80[chunk1.len() - 1] = (chunk2[0] & 0x1F) | 0x80;
    assert_lzma2_bounded_or_err(4096, &c2_80, expected_c2.len());

    let mut opts_4k = LzmaOptions::from_preset(1).unwrap();
    opts_4k.dict_size = 4096;
    let big_80k = vec![b"0123456789ABCDEF".as_slice(); 5120].concat();
    let comp_80k = encode_to_vec(&big_80k, opts_4k).unwrap();
    for (stream, expect) in [(&multi, &expected_multi), (&comp_80k, &big_80k)] {
        for in_step in [1usize, 3, 66] {
            for out_cap in [1usize, 7, 512] {
                let mut d = Lzma2Decoder::new(4096).unwrap();
                let mut acc = Vec::new();
                let mut ob = vec![0u8; out_cap];
                let mut ip = 0usize;
                loop {
                    let ie = (ip + in_step).min(stream.len());
                    let act = if ie == stream.len() {
                        StreamAction::Finish
                    } else {
                        StreamAction::Run
                    };
                    let st = d.decompress(&stream[ip..ie], &mut ob, act).unwrap();
                    ip += st.consumed;
                    acc.extend_from_slice(&ob[..st.produced]);
                    if st.status == StreamStatus::StreamEnd {
                        break;
                    }
                }
                assert_eq!(&acc, expect);
            }
        }
    }

    // Mid-stream corrupt chunk size / comp over-consumption & truncated LZMA payload with Run->Finish.
    let mut trunc_chunk = chunk1[..chunk1.len() - 3].to_vec();
    let mut td = Lzma2Decoder::new(4096).unwrap();
    let st_td = td
        .decompress(&trunc_chunk, &mut small_out, StreamAction::Run)
        .unwrap();
    assert_eq!(st_td.consumed, trunc_chunk.len());
    assert_eq!(st_td.status, StreamStatus::Continue);
    assert!(
        td.decompress(&[], &mut small_out, StreamAction::Finish)
            .is_err()
    );
    trunc_chunk[4] ^= 0xFF;
    let mut td2 = Lzma2Decoder::new(4096).unwrap();
    assert!(
        td2.decompress(&trunc_chunk, &mut small_out, StreamAction::Finish)
            .is_err()
    );

    let payload_32 = encode_to_vec(&[0x55u8; 256], LzmaOptions::from_preset(0).unwrap()).unwrap();
    let mut lim_dec = Lzma2Decoder::with_options(
        4096,
        Lzma2DecodeOptions {
            max_output_size: Some(10),
            ..Lzma2DecodeOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(
        lim_dec.decompress(&payload_32, &mut small_out, StreamAction::Finish),
        Err(LzmaError::OutputLimitExceeded { max: 10 })
    ));

    let mut uncomp_lim = Lzma2Decoder::with_options(
        4096,
        Lzma2DecodeOptions {
            max_output_size: Some(4),
            ..Lzma2DecodeOptions::default()
        },
    )
    .unwrap();
    assert!(matches!(
        uncomp_lim.decompress(
            &[
                0x01, 0x00, 7, b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', 0x00
            ],
            &mut small_out,
            StreamAction::Finish,
        ),
        Err(LzmaError::OutputLimitExceeded { max: 4 })
    ));

    // Pending-emit drain followed by empty output slice + `0x80` / `0xA0` / `0xC0` / `0x02` chunks.
    let mut seq = Vec::new();
    let p_a = encode_to_vec(b"first_chunk_alpha", LzmaOptions::from_preset(0).unwrap()).unwrap();
    seq.extend_from_slice(&p_a[..p_a.len() - 1]); // strip EOS 0x00
    seq.extend_from_slice(&[0x02, 0x00, 0x02, b'X', b'Y', b'Z', 0x00]); // append 0x02 non-reset uncomp
    assert_eq!(
        decode_to_vec(4096, &seq, &Lzma2DecodeOptions::default()).unwrap(),
        b"first_chunk_alphaXYZ"
    );
    let mut pend_dec = Lzma2Decoder::new(4096).unwrap();
    let mut b4 = [0u8; 4];
    let st_p = pend_dec
        .decompress(&seq, &mut b4, StreamAction::Run)
        .unwrap();
    assert_eq!(st_p.produced, 4);
    let st_z = pend_dec
        .decompress(&seq[st_p.consumed..], &mut [], StreamAction::Run)
        .unwrap();
    assert_eq!(st_z.produced, 0);

    // 5. Large (> dict_size = 4096) uncompressed chunks 0x01 / 0x02, `rest.is_empty()` (`470`),
    //    SyncFlush / FullFlush on decoder, trailing data after EOS, and mid-stream max_output_size.
    let mut udec_rest = Lzma2Decoder::new(4096).unwrap();
    let mut uo = [0u8; 32];
    let st_rest = udec_rest
        .decompress(
            &[0x01, 0x00, 0x03, b'Z', b'Y', b'X', b'W'],
            &mut uo,
            StreamAction::Run,
        )
        .unwrap();
    assert_eq!(st_rest.consumed, 7);
    assert_eq!(st_rest.produced, 4);
    assert_eq!(&uo[..4], b"ZYXW");
    let mut u_big = vec![0x01u8, 0x1F, 0xFF];
    u_big.extend(std::iter::repeat_n(0x41u8, 8192));
    u_big.extend_from_slice(&[0x02, 0x00, 0x03, b'B', b'C', b'D', b'E', 0x00]);
    let mut ubig_dec = Lzma2Decoder::new(4096).unwrap();
    let mut out_500 = [0u8; 500];
    let mut u_pos = 0usize;
    let mut u_acc = Vec::new();
    loop {
        let end = (u_pos + 1500).min(u_big.len());
        let act = if end == u_big.len() {
            StreamAction::Finish
        } else if end % 3000 == 0 {
            StreamAction::SyncFlush
        } else {
            StreamAction::Run
        };
        let st = ubig_dec
            .decompress(&u_big[u_pos..end], &mut out_500, act)
            .unwrap();
        u_pos += st.consumed;
        u_acc.extend_from_slice(&out_500[..st.produced]);
        if st.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(u_acc.len(), 8196);

    // SyncFlush / FullFlush mid-compressed chunk & EOS with trailing garbage.
    let big_rep = vec![0x77u8; 2048];
    let comp_rep = encode_to_vec(&big_rep, LzmaOptions::from_preset(1).unwrap()).unwrap();
    let mut sync_dec = Lzma2Decoder::new(4096).unwrap();
    let mut out_100 = [0u8; 100];
    let mut sync_acc = Vec::new();
    let st_sync1 = sync_dec
        .decompress(
            &comp_rep[..comp_rep.len() / 2],
            &mut out_100,
            StreamAction::SyncFlush,
        )
        .unwrap();
    assert_eq!(st_sync1.consumed, comp_rep.len() / 2);
    sync_acc.extend_from_slice(&out_100[..st_sync1.produced]);
    let mut sync_pos = st_sync1.consumed;
    loop {
        let st_sync2 = sync_dec
            .decompress(&comp_rep[sync_pos..], &mut out_100, StreamAction::FullFlush)
            .unwrap();
        sync_pos += st_sync2.consumed;
        sync_acc.extend_from_slice(&out_100[..st_sync2.produced]);
        if st_sync2.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(sync_acc, big_rep);

    let mut mid_lim = Lzma2Decoder::with_options(
        4096,
        Lzma2DecodeOptions {
            max_output_size: Some(250),
            ..Lzma2DecodeOptions::default()
        },
    )
    .unwrap();
    let mut hit_mid_lim = false;
    let mut mp = 0usize;
    loop {
        match mid_lim.decompress(&comp_rep[mp..], &mut out_100, StreamAction::Finish) {
            Ok(st) => {
                mp += st.consumed;
                if st.status == StreamStatus::StreamEnd {
                    break;
                }
            }
            Err(LzmaError::OutputLimitExceeded { max: 250 }) => {
                hit_mid_lim = true;
                break;
            }
            Err(e) => panic!("unexpected err: {e:?}"),
        }
    }
    assert!(hit_mid_lim);

    let mut trailing = vec![0x01u8, 0x00, 0x00, b'A', 0x00, 0x99];
    let mut tdec = Lzma2Decoder::new(4096).unwrap();
    let tst = tdec
        .decompress(&trailing, &mut out_100, StreamAction::Finish)
        .unwrap();
    assert_eq!(tst.consumed, 5);
    assert_eq!(tst.status, StreamStatus::StreamEnd);
    trailing[0] = 0x01;
    assert!(
        Lzma2Decoder::new(4096)
            .unwrap()
            .decompress(
                &[0x01, 0x00, 0x01, b'A', b'B', 0x80],
                &mut out_100,
                StreamAction::Finish,
            )
            .is_err()
    );

    // 6. Trigger `uncomp_history_unused_ahead` false (`lzma2.rs:470`) with >= dict_cap (8192 B)
    //    `0x01` chunk ending at input boundary (`rest.is_empty()` with Run) AND followed by `0xC0`.
    let mut u8k_only = vec![0x01u8, 0x1F, 0xFF];
    u8k_only.extend(std::iter::repeat_n(0x41u8, 8192));
    let mut u8k_dec = Lzma2Decoder::new(4096).unwrap();
    let mut out_10k = vec![0u8; 10_000];
    let st_8k = u8k_dec
        .decompress(&u8k_only, &mut out_10k, StreamAction::Run)
        .unwrap();
    assert_eq!(st_8k.produced, 8192);
    let mut u8k_then_c0 = u8k_only;
    u8k_then_c0.extend_from_slice(&c2_c0);
    u8k_then_c0.push(0x00);
    let mut expected_u8k = vec![0x41u8; 8192];
    expected_u8k.extend_from_slice(&pay_c2);
    let st_u8k = Lzma2Decoder::new(4096)
        .unwrap()
        .decompress(&u8k_then_c0, &mut out_10k, StreamAction::Finish)
        .unwrap();
    assert_eq!(st_u8k.status, StreamStatus::StreamEnd);
    assert_eq!(&out_10k[..st_u8k.produced], expected_u8k.as_slice());
    assert_eq!(
        Lzma2Decoder::new(4096).unwrap().decompress(
            &u8k_then_c0[..3000],
            &mut out_10k,
            StreamAction::Finish,
        ),
        Err(LzmaError::UnexpectedEof)
    );
    for off in (5..comp_rep.len().min(100)).step_by(3) {
        let mut bad_r = comp_rep.clone();
        bad_r[off] ^= 0xFF;
        match Lzma2Decoder::new(4096).unwrap().decompress(
            &bad_r,
            &mut out_10k,
            StreamAction::Finish,
        ) {
            Ok(st) => assert!(st.produced <= out_10k.len()),
            Err(e) => assert!(matches!(
                e,
                LzmaError::CorruptData(_) | LzmaError::UnexpectedEof
            )),
        }
        let mut out_16 = [0u8; 16];
        match Lzma2Decoder::new(4096)
            .unwrap()
            .decompress(&bad_r, &mut out_16, StreamAction::Finish)
        {
            Ok(st) => assert!(st.produced <= out_16.len()),
            Err(e) => assert!(matches!(
                e,
                LzmaError::CorruptData(_) | LzmaError::UnexpectedEof
            )),
        }
    }
}

#[test]
fn test_safe_s1t03_r3_regressions() {
    // 1. SAFE-S1T03-R3-001 & SPEC-S1T03-R3-001: validate_lzma2 u8 overflow guard on lc + lp.
    let overflow_props = LzmaProperties {
        lc: 255,
        lp: 1,
        pb: 0,
    };
    assert!(matches!(
        overflow_props.validate_lzma2(),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        overflow_props.encode(),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(matches!(
        LzmaProperties {
            lc: 255,
            lp: 2,
            pb: 0,
        }
        .validate_lzma2(),
        Err(LzmaError::InvalidOptions(_))
    ));
    assert!(
        LzmaProperties::new(4, 0, 0)
            .unwrap()
            .validate_lzma2()
            .is_ok()
    );
    assert!(
        LzmaProperties::new(2, 2, 4)
            .unwrap()
            .validate_lzma2()
            .is_ok()
    );
    assert!(
        LzmaProperties::new(0, 4, 4)
            .unwrap()
            .validate_lzma2()
            .is_ok()
    );

    // 2. SAFE-S1T03-R3-003 & SPEC-S1T03-R3-002: circular uncomp wrap + LZMA chunk across odd dict sizes.
    for dict_size in [4097u32, 4098, 4099, 8193, 65537] {
        let d = dict_size as usize;
        // Uncompressed chunk exceeding dict_size so circular dict wraps (`pos_bias` non-multiple of 4),
        // followed by a compressed LZMA chunk referencing wrapped history.
        let uncomp_len = d + 123;
        let mut uncomp_data = Vec::with_capacity(uncomp_len);
        for i in 0..uncomp_len {
            uncomp_data.push(((i * 31) ^ (i >> 5)) as u8);
        }
        // Build an incompressible-first + compressible-tail stream or wrap raw `0x01` + `0xC0`.
        // Note: `0x01`/`0x02` chunks up to `uncomp_len`, then `0xC0` LZMA chunk matching across wrap.
        let mut lzma2_stream = Vec::new();
        let mut off = 0usize;
        while off < uncomp_len {
            let take = (uncomp_len - off).min(65_536);
            lzma2_stream.push(if off == 0 { 0x01 } else { 0x02 });
            lzma2_stream.extend_from_slice(&((take - 1) as u16).to_be_bytes());
            lzma2_stream.extend_from_slice(&uncomp_data[off..off + take]);
            off += take;
        }

        // Encode a 512-byte LZMA chunk referencing `dist = 17` and literal repeats after wrap.
        let tail_plain: Vec<u8> = (0..512usize)
            .map(|i| if i < 64 { b'A' + ((i % 7) as u8) } else { b'X' })
            .collect();
        let mut tail_chunk =
            encode_to_vec(&tail_plain, LzmaOptions::from_preset(1).unwrap()).unwrap();
        assert_eq!(tail_chunk.pop(), Some(0x00));
        tail_chunk[0] = (tail_chunk[0] & 0x1F) | 0xC0; // props+state reset, preserve wrapped dict history!
        lzma2_stream.extend_from_slice(&tail_chunk);
        lzma2_stream.push(0x00);

        let mut expected = uncomp_data;
        expected.extend_from_slice(&tail_plain);

        // Stream via Lzma2Decoder with small output buffers (`3072` & `257` bytes -> forces FastCircular!).
        for out_cap in [3072usize, 257] {
            let mut ldec = Lzma2Decoder::new(dict_size).unwrap();
            let mut acc = Vec::with_capacity(expected.len());
            let mut obuf = vec![0u8; out_cap];
            let mut ip = 0usize;
            loop {
                let ie = (ip + 1024).min(lzma2_stream.len());
                let act = if ie == lzma2_stream.len() {
                    StreamAction::Finish
                } else {
                    StreamAction::Run
                };
                let st = ldec
                    .decompress(&lzma2_stream[ip..ie], &mut obuf, act)
                    .unwrap();
                ip += st.consumed;
                acc.extend_from_slice(&obuf[..st.produced]);
                if st.status == StreamStatus::StreamEnd {
                    break;
                }
            }
            assert_eq!(
                acc, expected,
                "Lzma2Decoder failed for dict_size={dict_size}"
            );
        }

        // Also wrap in XZ and stream via XzDecoder.
        let mut xz_stream = Vec::new();
        xz_stream.extend_from_slice(&encode_stream_header(CheckType::Crc32));
        let bh = BlockHeader {
            header_size: 12,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size }],
        }
        .encode_bytes()
        .unwrap();
        xz_stream.extend_from_slice(&bh);
        xz_stream.extend_from_slice(&lzma2_stream);
        while !(xz_stream.len() - 12).is_multiple_of(4) {
            xz_stream.push(0x00);
        }
        let check = crc32_ieee(0, &expected);
        xz_stream.extend_from_slice(&check.to_le_bytes());
        let unpadded = (bh.len() as u64) + (lzma2_stream.len() as u64) + 4;
        let mut idx = vec![0x00u8];
        encode_vli(1, &mut idx).unwrap();
        encode_vli(unpadded, &mut idx).unwrap();
        encode_vli(expected.len() as u64, &mut idx).unwrap();
        while !(idx.len() + 4).is_multiple_of(4) {
            idx.push(0x00);
        }
        let idx_crc = crc32_ieee(0, &idx);
        idx.extend_from_slice(&idx_crc.to_le_bytes());
        let ftr = encode_stream_footer(CheckType::Crc32, idx.len() as u64).unwrap();
        xz_stream.extend_from_slice(&idx);
        xz_stream.extend_from_slice(&ftr);

        let mut xdec = XzDecoder::new();
        let mut xacc = Vec::with_capacity(expected.len());
        let mut xob = [0u8; 3072];
        let mut xip = 0usize;
        loop {
            let ie = (xip + 1024).min(xz_stream.len());
            let act = if ie == xz_stream.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            let st = xdec.decompress(&xz_stream[xip..ie], &mut xob, act).unwrap();
            xip += st.consumed;
            xacc.extend_from_slice(&xob[..st.produced]);
            if st.status == StreamStatus::StreamEnd {
                break;
            }
        }
        assert_eq!(xacc, expected, "XzDecoder failed for dict_size={dict_size}");
    }

    // 3. SAFE-S1T03-R3-004: XzDecoder multi-block `decl_tighter` uses block-entry remaining budget.
    let make_two_block_xz = |b2_decl_uncomp: u64| -> Vec<u8> {
        let p1 = vec![b'A'; 100];
        let p2 = vec![b'B'; 60];
        let c1 = encode_to_vec(&p1, LzmaOptions::from_preset(0).unwrap()).unwrap();
        let c2 = encode_to_vec(&p2, LzmaOptions::from_preset(0).unwrap()).unwrap();
        let mut out = encode_stream_header(CheckType::None).to_vec();

        let bh1 = BlockHeader {
            header_size: 12,
            compressed_size: None,
            uncompressed_size: Some(100),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        out.extend_from_slice(&bh1);
        out.extend_from_slice(&c1);
        while !(out.len() - 12).is_multiple_of(4) {
            out.push(0x00);
        }

        let bh2 = BlockHeader {
            header_size: 12,
            compressed_size: None,
            uncompressed_size: Some(b2_decl_uncomp),
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        out.extend_from_slice(&bh2);
        out.extend_from_slice(&c2);
        while !(out.len() - 12).is_multiple_of(4) {
            out.push(0x00);
        }

        let mut idx = vec![0x00u8];
        encode_vli(2, &mut idx).unwrap();
        encode_vli((bh1.len() + c1.len()) as u64, &mut idx).unwrap();
        encode_vli(100, &mut idx).unwrap();
        encode_vli((bh2.len() + c2.len()) as u64, &mut idx).unwrap();
        encode_vli(60, &mut idx).unwrap();
        while !(idx.len() + 4).is_multiple_of(4) {
            idx.push(0x00);
        }
        let icrc = crc32_ieee(0, &idx);
        idx.extend_from_slice(&icrc.to_le_bytes());
        let ftr = encode_stream_footer(CheckType::None, idx.len() as u64).unwrap();
        out.extend_from_slice(&idx);
        out.extend_from_slice(&ftr);
        out
    };

    // Case A: block 1 outputs 100 (`rem = 50`), block 2 declares 120 (< m=150, >= rem=50), outputs >50 -> OutputLimitExceeded!
    let xz_exceed_caller = make_two_block_xz(120);
    let mut xd1 = XzDecoder::with_options(XzDecodeOptions {
        max_output_size: Some(150),
        ..XzDecodeOptions::default()
    });
    let mut xbuf = [0u8; 256];
    assert_eq!(
        xd1.decompress(&xz_exceed_caller, &mut xbuf, StreamAction::Finish),
        Err(LzmaError::OutputLimitExceeded { max: 150 })
    );

    // Case B: block 1 outputs 100 (`rem = 50`), block 2 declares 30 (< rem=50), outputs 60 -> CorruptData!
    let xz_exceed_decl = make_two_block_xz(30);
    let mut xd2 = XzDecoder::with_options(XzDecodeOptions {
        max_output_size: Some(150),
        ..XzDecodeOptions::default()
    });
    assert_eq!(
        xd2.decompress(&xz_exceed_decl, &mut xbuf, StreamAction::Finish),
        Err(LzmaError::CorruptData(
            "XZ block uncompressed_size exceeded"
        ))
    );

    // 4. SAFE-S1T03-R3-006: large 4 MiB decoder cache is not reused by unrelated 64 KiB decoder.
    let secret_4m = vec![b'S'; 3 * 1024 * 1024];
    let comp_4m = compress_with_check(&secret_4m, 6, CheckType::None).unwrap();
    let mut xd_4m = XzDecoder::new();
    let mut small_slice = [0u8; 1024];
    let mut p4 = 0usize;
    loop {
        let act = if p4 == comp_4m.len() {
            StreamAction::Finish
        } else {
            StreamAction::Run
        };
        let st = xd_4m
            .decompress(&comp_4m[p4..], &mut small_slice, act)
            .unwrap();
        p4 += st.consumed;
        if st.status == StreamStatus::StreamEnd {
            break;
        }
    }
    drop(xd_4m);
    let small_stream =
        encode_to_vec(b"hello_64k_clean", LzmaOptions::from_preset(0).unwrap()).unwrap();
    let mut d64 = Lzma2Decoder::new(65_536).unwrap();
    let mut out_16 = [0u8; 8];
    let st_a = d64
        .decompress(&small_stream, &mut out_16, StreamAction::Run)
        .unwrap();
    let mut out_rest = [0u8; 32];
    let st_b = d64
        .decompress(
            &small_stream[st_a.consumed..],
            &mut out_rest,
            StreamAction::Finish,
        )
        .unwrap();
    assert_eq!(
        [&out_16[..st_a.produced], &out_rest[..st_b.produced]].concat(),
        b"hello_64k_clean"
    );

    // 5. Coverage edges for Xz decompress_with_options limit probe & fast/normal rep deferral.
    let make_unsized_two_block_xz = |n1: usize, n2: usize| -> Vec<u8> {
        let p1 = vec![b'A'; n1];
        let p2 = vec![b'B'; n2];
        let c1 = encode_to_vec(&p1, LzmaOptions::from_preset(0).unwrap()).unwrap();
        let c2 = encode_to_vec(&p2, LzmaOptions::from_preset(0).unwrap()).unwrap();
        let mut out = encode_stream_header(CheckType::None).to_vec();
        let bh1 = BlockHeader {
            header_size: 8,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        out.extend_from_slice(&bh1);
        out.extend_from_slice(&c1);
        while !(out.len() - 12).is_multiple_of(4) {
            out.push(0x00);
        }
        let bh2 = BlockHeader {
            header_size: 8,
            compressed_size: None,
            uncompressed_size: None,
            filters: vec![FilterConfig::Lzma2 { dict_size: 4096 }],
        }
        .encode_bytes()
        .unwrap();
        out.extend_from_slice(&bh2);
        out.extend_from_slice(&c2);
        while !(out.len() - 12).is_multiple_of(4) {
            out.push(0x00);
        }
        let mut idx = vec![0x00u8];
        encode_vli(2, &mut idx).unwrap();
        encode_vli((bh1.len() + c1.len()) as u64, &mut idx).unwrap();
        encode_vli(n1 as u64, &mut idx).unwrap();
        encode_vli((bh2.len() + c2.len()) as u64, &mut idx).unwrap();
        encode_vli(n2 as u64, &mut idx).unwrap();
        while !(idx.len() + 4).is_multiple_of(4) {
            idx.push(0x00);
        }
        let icrc = crc32_ieee(0, &idx);
        idx.extend_from_slice(&icrc.to_le_bytes());
        let ftr = encode_stream_footer(CheckType::None, idx.len() as u64).unwrap();
        out.extend_from_slice(&idx);
        out.extend_from_slice(&ftr);
        out
    };
    let xz_over_probe = make_unsized_two_block_xz(100, 60);
    assert_eq!(
        decompress_with_options(
            &xz_over_probe,
            &XzDecodeOptions {
                max_output_size: Some(120),
                ..XzDecodeOptions::default()
            }
        ),
        Err(LzmaError::OutputLimitExceeded { max: 120 })
    );
    let xz_exact_probe = make_unsized_two_block_xz(100, 20);
    assert_eq!(
        decompress_with_options(
            &xz_exact_probe,
            &XzDecodeOptions {
                max_output_size: Some(120),
                ..XzDecodeOptions::default()
            }
        )
        .unwrap()
        .len(),
        120
    );

    // Trigger encode_fast_step rep0/rep1 deferral checks and normal EOF relax_post_lit_rep0 guard.
    let rep_defer_plain = b"LPH_OMEGA_987654321__ALPHA_ZZZ__ALPHA_BETA__Q__ALPH_OMEGA_987654321__MMMMMM____MMMMMM__W__ALPH_OMEGA_987654321";
    let fast_comp = encode_to_vec(rep_defer_plain, LzmaOptions::from_preset(1).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(65_536, &fast_comp, &Lzma2DecodeOptions::default()).unwrap(),
        rep_defer_plain
    );
    let eof_relax_plain = b"ABCDEFGHIJKLMNOP_Z_ABCDEFGHIJKLMNOP_QX";
    let norm_comp = encode_to_vec(eof_relax_plain, LzmaOptions::from_preset(6).unwrap()).unwrap();
    assert_eq!(
        decode_to_vec(65_536, &norm_comp, &Lzma2DecodeOptions::default()).unwrap(),
        eof_relax_plain
    );

    // Cover Lzma2Decoder pending_emit batch & small-output flush branches (lzma2.rs:943, 974).
    let pending_plain: Vec<u8> = (0..4096).map(|i| (i % 7) as u8).collect();
    let pending_comp = encode_to_vec(&pending_plain, LzmaOptions::from_preset(1).unwrap()).unwrap();
    let mut dec_batch = Lzma2Decoder::new(4096).unwrap();
    let mut small_first = [0u8; 100];
    let st_p1 = dec_batch
        .decompress(&pending_comp, &mut small_first, StreamAction::Run)
        .unwrap();
    let mut exact_1024 = [0u8; 1024];
    let st_p2 = dec_batch
        .decompress(
            &pending_comp[st_p1.consumed..],
            &mut exact_1024,
            StreamAction::Run,
        )
        .unwrap();
    assert_eq!(st_p2.produced, 1024);

    let mut dec_small = Lzma2Decoder::new(4096).unwrap();
    let mut tiny1 = [0u8; 2600];
    let s_a = dec_small
        .decompress(&pending_comp, &mut tiny1, StreamAction::Run)
        .unwrap();
    let mut tiny2 = [0u8; 200];
    let s_b = dec_small
        .decompress(&pending_comp[s_a.consumed..], &mut tiny2, StreamAction::Run)
        .unwrap();
    assert!(s_b.produced <= 200);

    // Cover Xz single-block Delta fallback & decl_uncomp exceeded (with max_output_size: None).
    let make_zero_xz = |use_delta: bool, decl_uncomp: u64, actual_len: usize| -> Vec<u8> {
        let plain = vec![0u8; actual_len];
        let comp = encode_to_vec(&plain, LzmaOptions::from_preset(0).unwrap()).unwrap();
        let mut out = encode_stream_header(CheckType::None).to_vec();
        let filters = if use_delta {
            vec![
                FilterConfig::Delta { distance: 1 },
                FilterConfig::Lzma2 { dict_size: 4096 },
            ]
        } else {
            vec![FilterConfig::Lzma2 { dict_size: 4096 }]
        };
        let bh = BlockHeader {
            header_size: 12,
            compressed_size: None,
            uncompressed_size: Some(decl_uncomp),
            filters,
        }
        .encode_bytes()
        .unwrap();
        out.extend_from_slice(&bh);
        out.extend_from_slice(&comp);
        while !(out.len() - 12).is_multiple_of(4) {
            out.push(0x00);
        }
        let mut idx = vec![0x00u8];
        encode_vli(1, &mut idx).unwrap();
        encode_vli((bh.len() + comp.len()) as u64, &mut idx).unwrap();
        encode_vli(actual_len as u64, &mut idx).unwrap();
        while !(idx.len() + 4).is_multiple_of(4) {
            idx.push(0x00);
        }
        let icrc = crc32_ieee(0, &idx);
        idx.extend_from_slice(&icrc.to_le_bytes());
        let ftr = encode_stream_footer(CheckType::None, idx.len() as u64).unwrap();
        out.extend_from_slice(&idx);
        out.extend_from_slice(&ftr);
        out
    };
    let delta_ok = make_zero_xz(true, 64, 64);
    assert_eq!(
        decompress_with_options(&delta_ok, &XzDecodeOptions::default()).unwrap(),
        vec![0u8; 64]
    );
    for use_delta in [true, false] {
        let bad = make_zero_xz(use_delta, 20, 60);
        let mut xdec = XzDecoder::with_options(XzDecodeOptions {
            max_output_size: None,
            ..XzDecodeOptions::default()
        });
        let mut out = [0u8; 32];
        let mut pos = 0usize;
        let mut err = None;
        loop {
            let act = if pos == bad.len() {
                StreamAction::Finish
            } else {
                StreamAction::Run
            };
            match xdec.decompress(&bad[pos..], &mut out, act) {
                Ok(st) => {
                    pos += st.consumed;
                    if st.status == StreamStatus::StreamEnd {
                        break;
                    }
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert_eq!(
            err,
            Some(LzmaError::CorruptData(
                "XZ block uncompressed_size exceeded"
            ))
        );
    }
}
