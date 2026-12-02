// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, streaming boundary, adversarial, and coverage tests for `deflate-rs`.

#![allow(clippy::cast_possible_truncation)]

use core::error::Error as _;
use deflate_rs::deflate::{BitWriter, BlockEmitScratch, DeflateEngine, decode_token, match_length};
use deflate_rs::gzip::{GzipHeader, encode_gzip_header, parse_gzip_header_slice};
use deflate_rs::huffman::{
    CL_ORDER, DecodeTable, FIXED_DIST_LENS, FIXED_LITLEN_LENS, HuffmanScratch, TableKind,
    build_canonical_codes, build_fast_litlen, compute_huffman_lengths, reverse_bits,
};
use deflate_rs::inflate::{InflateEngine, InflateTables};
use deflate_rs::zlib::{encode_zlib_header, parse_zlib_header};
use deflate_rs::{
    DEFAULT_MAX_OUTPUT_BYTES, DecoderFormat, DecompressResult, DeflateError, Flush,
    LibdeflateCompressor, LibdeflateDecompressor, Strategy, StreamProgress, StreamStatus,
    WrapperFormat, Z_BEST_COMPRESSION, Z_BEST_SPEED, Z_DEFAULT_COMPRESSION, Z_NO_COMPRESSION,
    ZlibDecoder, ZlibEncoder, adler32, compress_bound, crc32, deflate_compress, deflate_decompress,
    deflate_decompress_with_limit, gzip_compress, gzip_compress_with_header, gzip_decompress,
    gzip_decompress_with_limit, raw_compress_bound, zlib_compress, zlib_decompress,
    zlib_decompress_with_limit,
};

fn make_raster(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let row = i / 256;
        let col = i % 256;
        let v = if (i / 4096) % 3 == 0 {
            ((row * 3 + col) & 0xFF) as u8
        } else if (i / 4096) % 3 == 1 {
            ((col / 8) * 17) as u8
        } else {
            let mut x = (i as u32).wrapping_mul(0x9E37_79B1);
            x ^= x >> 13;
            ((x >> 24) & 0x3F) as u8
        };
        out.push(v);
    }
    out
}

fn make_fibonacci_payload() -> Vec<u8> {
    // Construct skewed symbol weights to force >11-bit canonical Huffman codes (secondary tables).
    let mut data = Vec::new();
    let mut a = 1usize;
    let mut b = 1usize;
    for sym in 0u8..18 {
        let count = a.min(1800);
        for _ in 0..count {
            data.push(sym);
        }
        let next = a + b;
        a = b;
        b = next;
    }
    data
}

#[test]
fn test_error_and_enum_traits() {
    let errors = [
        DeflateError::InvalidLevel(99),
        DeflateError::InvalidWindowBits(7),
        DeflateError::InvalidParameter("bad arg"),
        DeflateError::InvalidStreamState("bad state"),
        DeflateError::OutputBufferTooSmall,
        DeflateError::OutputLimitExceeded {
            produced: 100,
            limit: 64,
        },
        DeflateError::ShortOutput {
            expected: 10,
            actual: 5,
        },
        DeflateError::CorruptStream("bad data"),
        DeflateError::NeedDictionary { adler32: 0x1234 },
        DeflateError::DictionaryMismatch {
            expected: 1,
            actual: 2,
        },
    ];
    for err in &errors {
        let cloned = err.clone();
        assert_eq!(err, &cloned);
        assert!(!format!("{err:?}").is_empty());
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
    }

    assert_eq!(Z_DEFAULT_COMPRESSION, -1);
    assert_eq!(Z_NO_COMPRESSION, 0);
    assert_eq!(Z_BEST_SPEED, 1);
    assert_eq!(Z_BEST_COMPRESSION, 9);
    assert_eq!(DEFAULT_MAX_OUTPUT_BYTES, 256 * 1024 * 1024);

    assert_eq!(Flush::default(), Flush::None);
    assert_eq!(Strategy::default(), Strategy::Default);
    assert_eq!(WrapperFormat::default(), WrapperFormat::Zlib);
    assert_eq!(DecoderFormat::default(), DecoderFormat::Zlib);

    let sp = StreamProgress {
        consumed: 1,
        produced: 2,
        status: StreamStatus::Ok,
    };
    assert_eq!(sp.clone(), sp);
    assert!(!format!("{sp:?}").is_empty());

    let dr = DecompressResult {
        bytes_read: 3,
        bytes_written: 4,
    };
    assert_eq!(dr.clone(), dr);
    assert!(!format!("{dr:?}").is_empty());

    let gh = GzipHeader::default();
    assert_eq!(gh.clone(), gh);
    assert!(!format!("{gh:?}").is_empty());

    let _ = HuffmanScratch::default();
    let _ = BlockEmitScratch::default();
    let _ = BitWriter::default();
    let _ = InflateTables::default();
    let _ = DecodeTable::<11, 2048>::default();
    let _ = LibdeflateCompressor::default();
    let _ = LibdeflateDecompressor::default();
    let _ = ZlibDecoder::default();
}

#[test]
fn test_checksums_and_bounds() {
    assert_eq!(adler32(1, b""), 1);
    assert_eq!(adler32(1, b"Wikipedia"), 0x11E6_0398);
    assert_eq!(crc32(0, b""), 0);
    assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);

    assert!(compress_bound(0) >= 8);
    assert!(raw_compress_bound(0) >= 5);
    assert!(raw_compress_bound(70000) >= 70010);
    assert!(LibdeflateCompressor::deflate_bound(0) >= 5);
    assert!(LibdeflateCompressor::deflate_bound(100_000) >= 100_010);
    assert_eq!(
        LibdeflateCompressor::zlib_bound(100),
        LibdeflateCompressor::deflate_bound(100) + 6
    );
    assert_eq!(
        LibdeflateCompressor::gzip_bound(100),
        LibdeflateCompressor::deflate_bound(100) + 18
    );

    let c = LibdeflateCompressor::new(6).unwrap();
    assert_eq!(c.level(), 6);
    assert_eq!(
        c.compress_bound(123),
        LibdeflateCompressor::deflate_bound(123)
    );
    assert_eq!(
        c.deflate_compress_bound(123),
        LibdeflateCompressor::deflate_bound(123)
    );
    assert_eq!(
        c.zlib_compress_bound(123),
        LibdeflateCompressor::zlib_bound(123)
    );
    assert_eq!(
        c.gzip_compress_bound(123),
        LibdeflateCompressor::gzip_bound(123)
    );
}

#[test]
fn test_huffman_edge_cases() {
    let mut scratch = HuffmanScratch::new();
    let mut lens = [0u8; 4];
    compute_huffman_lengths(&[0, 0, 0, 0], 15, &mut lens, &mut scratch);
    assert_eq!(lens, [0, 0, 0, 0]);

    compute_huffman_lengths(&[10, 0, 0, 0], 15, &mut lens, &mut scratch);
    assert_eq!(lens, [1, 0, 0, 0]);

    compute_huffman_lengths(&[10, 20, 0, 0], 15, &mut lens, &mut scratch);
    assert_eq!(lens, [1, 1, 0, 0]);

    assert_eq!(reverse_bits(0b1011, 4), 0b1101);

    // Secondary table (>=12-bit code) via Fibonacci weights.
    let fib = make_fibonacci_payload();
    let mut comp = LibdeflateCompressor::new(12).unwrap();
    let compressed = comp.zlib_compress_to_vec(&fib);
    let decompressed = zlib_decompress(&compressed).unwrap();
    assert_eq!(decompressed, fib);

    // Same skewed payload through streaming 1-byte-at-a-time decoder.
    let mut dec = ZlibDecoder::new();
    let mut out = Vec::new();
    let mut tmp = [0u8; 1];
    for &b in &compressed {
        loop {
            let p = dec.decompress(&[b], &mut tmp).unwrap();
            out.extend_from_slice(&tmp[..p.produced]);
            if p.consumed == 1 {
                break;
            }
        }
    }
    while dec.total_out() < fib.len() as u64 {
        let p = dec.decompress(&[], &mut tmp).unwrap();
        out.extend_from_slice(&tmp[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(out, fib);
}

#[test]
fn test_huffman_decode_table_validation_errors() {
    let mut dt = DecodeTable::<11, 3072>::new();
    assert_eq!(
        dt.build(&[16], TableKind::LitLen),
        Err(DeflateError::CorruptStream("code length exceeds limit"))
    );
    assert_eq!(
        dt.build(&[1; 256], TableKind::LitLen),
        Err(DeflateError::CorruptStream("missing end-of-block code"))
    );
    assert_eq!(
        dt.build(&[0; 19], TableKind::CodeLen),
        Err(DeflateError::CorruptStream("empty code-length tree"))
    );
    assert_eq!(
        dt.build(&[1, 1, 1], TableKind::CodeLen),
        Err(DeflateError::CorruptStream("oversubscribed huffman tree"))
    );
    assert_eq!(
        dt.build(&[2, 2], TableKind::CodeLen),
        Err(DeflateError::CorruptStream("incomplete huffman tree"))
    );
    assert_eq!(
        dt.build(&[1], TableKind::CodeLen),
        Err(DeflateError::CorruptStream("incomplete huffman tree"))
    );

    // Valid empty dist table and single-symbol dist table (`len = 1`).
    assert!(dt.build(&[0; 30], TableKind::Dist).is_ok());
    assert!(dt.build(&[1], TableKind::Dist).is_ok());

    // Overflow subtable capacity in tiny `DecodeTable`.
    let mut tiny = DecodeTable::<11, 2048>::new();
    let mut long_lens = vec![0u8; 257];
    for l in long_lens.iter_mut().take(15) {
        *l = 12;
    }
    // Construct valid complete 12-bit/shorter tree: 2047 11-bit + 2 12-bit doesn't fit in 257 syms;
    // instead 12 symbols: make a complete tree reaching depth 12:
    // 1 at len 1, 1 at len 2, ..., 1 at len 11, 2 at len 12 -> 13 symbols!
    let mut l12 = vec![0u8; 257];
    for (idx, val) in l12.iter_mut().enumerate().take(11) {
        *val = (idx + 1) as u8;
    }
    l12[11] = 12;
    l12[256] = 12;
    assert!(matches!(
        tiny.build(&l12, TableKind::LitLen),
        Err(DeflateError::CorruptStream("huffman table overflow"))
    ));

    // Exercise runtime `encode_entry` `KIND_INVALID` arms for 286..=287 (LitLen) and 30..=31 (Dist).
    let mut full_ll = DecodeTable::<11, 3072>::new();
    assert!(full_ll.build(&FIXED_LITLEN_LENS, TableKind::LitLen).is_ok());
    let mut full_d = DecodeTable::<9, 1024>::new();
    assert!(full_d.build(&FIXED_DIST_LENS, TableKind::Dist).is_ok());
}

#[test]
fn test_all_levels_strategies_and_streaming_chunks() {
    let mut payload = make_raster(80_000);
    // Include long run > 258 bytes and overlapping distance > 1 RLE patterns.
    payload.extend_from_slice(&vec![0xAA; 1200]);
    for _ in 0..400 {
        payload.extend_from_slice(b"ABCD");
    }

    for level in [Z_DEFAULT_COMPRESSION, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
        for strategy in [
            Strategy::Default,
            Strategy::Filtered,
            Strategy::HuffmanOnly,
            Strategy::Rle,
            Strategy::Fixed,
        ] {
            let mut enc = ZlibEncoder::with_strategy(level, strategy).unwrap();
            assert_eq!(enc.strategy(), strategy);
            assert_eq!(
                enc.level(),
                if level == Z_DEFAULT_COMPRESSION {
                    6
                } else {
                    level
                }
            );
            let mut compressed = Vec::new();
            let mut in_off = 0usize;
            let mut out_chunk = [0u8; 97];
            while in_off < payload.len() {
                let end = (in_off + 113).min(payload.len());
                let p = enc
                    .compress(&payload[in_off..end], &mut out_chunk, Flush::None)
                    .unwrap();
                in_off += p.consumed;
                compressed.extend_from_slice(&out_chunk[..p.produced]);
            }
            loop {
                let p = enc.compress(&[], &mut out_chunk, Flush::Finish).unwrap();
                compressed.extend_from_slice(&out_chunk[..p.produced]);
                if p.status == StreamStatus::StreamEnd {
                    break;
                }
            }
            assert_eq!(enc.total_in(), payload.len() as u64);
            assert_eq!(enc.total_out(), compressed.len() as u64);
            assert_eq!(enc.checksum(), adler32(1, &payload));
            assert_eq!(enc.pending(), (0, 0));

            // Decode with partial slices.
            let mut dec = ZlibDecoder::new();
            let mut out = Vec::new();
            let mut dec_off = 0usize;
            let mut dec_chunk = [0u8; 73];
            loop {
                let end = (dec_off + 53).min(compressed.len());
                let p = dec
                    .decompress(&compressed[dec_off..end], &mut dec_chunk)
                    .unwrap();
                dec_off += p.consumed;
                out.extend_from_slice(&dec_chunk[..p.produced]);
                if p.status == StreamStatus::StreamEnd {
                    break;
                }
            }
            assert_eq!(out, payload);
            assert_eq!(dec.total_in(), compressed.len() as u64);
            assert_eq!(dec.total_out(), payload.len() as u64);
            assert_eq!(dec.checksum(), adler32(1, &payload));
            assert!(dec.unused_bits() < 8);
            assert!(dec.gzip_header().is_none());

            // Calling decompress again after StreamEnd is safe and returns StreamEnd.
            let extra = dec.decompress(&[], &mut dec_chunk).unwrap();
            assert_eq!(extra.status, StreamStatus::StreamEnd);
        }
    }
}

#[test]
fn test_one_byte_streaming_inflate_and_window_boundary() {
    // Data > 64 KiB so streaming decoder crosses sliding window boundaries.
    let data = make_raster(90_000);
    let comp = zlib_compress(&data, 6).unwrap();

    let mut dec = ZlibDecoder::new();
    let mut out = Vec::with_capacity(data.len());
    let mut in_off = 0usize;
    let mut one_out = [0u8; 1];
    loop {
        let in_slice = if in_off < comp.len() {
            &comp[in_off..=in_off]
        } else {
            &[]
        };
        let p = dec.decompress(in_slice, &mut one_out).unwrap();
        in_off += p.consumed;
        out.extend_from_slice(&one_out[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
        assert!(p.consumed > 0 || p.produced > 0);
    }
    assert_eq!(out, data);

    // Reset and decode raw stream with 1-byte output slices as well.
    let raw = deflate_compress(&data[..1024], 0).unwrap();
    let mut rdec = ZlibDecoder::new_raw().unwrap();
    let mut rout = Vec::new();
    for &b in &raw {
        loop {
            let p = rdec.decompress(&[b], &mut one_out).unwrap();
            rout.extend_from_slice(&one_out[..p.produced]);
            if p.status == StreamStatus::StreamEnd || p.consumed == 1 {
                break;
            }
        }
    }
    while rout.len() < 1024 {
        let p = rdec.decompress(&[], &mut one_out).unwrap();
        rout.extend_from_slice(&one_out[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(rout, &data[..1024]);
}

#[test]
fn test_flushes_deflate_params_dictionary_and_resets() {
    // Exercise Sync, Full, Partial, Block flushes and deflate_params.
    let mut enc = ZlibEncoder::new(6).unwrap();
    let mut out = vec![0u8; 16384];
    let mut total = Vec::new();

    let p1 = enc
        .compress(b"hello world ", &mut out, Flush::Partial)
        .unwrap();
    total.extend_from_slice(&out[..p1.produced]);

    let p2 = enc
        .compress(b"hello world ", &mut out, Flush::Sync)
        .unwrap();
    total.extend_from_slice(&out[..p2.produced]);

    let p3 = enc
        .compress(b"hello world ", &mut out, Flush::Full)
        .unwrap();
    total.extend_from_slice(&out[..p3.produced]);

    let p4 = enc
        .compress(b"block flush ", &mut out, Flush::Block)
        .unwrap();
    total.extend_from_slice(&out[..p4.produced]);

    // Trigger BufError in deflate_params when output is empty after feeding data.
    let _ = enc
        .compress(b"more buffered input", &mut out, Flush::None)
        .unwrap();
    let p_buf = enc.deflate_params(0, Strategy::Default, &mut []).unwrap();
    assert_eq!(p_buf.status, StreamStatus::BufError);

    // Retry deflate_params with ample output space.
    let p_ok = enc.deflate_params(0, Strategy::Default, &mut out).unwrap();
    assert_eq!(p_ok.status, StreamStatus::Ok);
    total.extend_from_slice(&out[..p_ok.produced]);

    // Switch back from stored (0) to compressed (9, Rle), then Finish.
    let p_back = enc.deflate_params(9, Strategy::Rle, &mut out).unwrap();
    assert_eq!(p_back.status, StreamStatus::Ok);
    total.extend_from_slice(&out[..p_back.produced]);

    let p_end = enc
        .compress(b"zzzzzzzzzz", &mut out, Flush::Finish)
        .unwrap();
    assert_eq!(p_end.status, StreamStatus::StreamEnd);
    total.extend_from_slice(&out[..p_end.produced]);

    let decoded = zlib_decompress(&total).unwrap();
    assert_eq!(
        decoded,
        b"hello world hello world hello world block flush more buffered inputzzzzzzzzzz"
    );

    // Calling compress after StreamEnd fails.
    assert_eq!(
        enc.compress(b"x", &mut out, Flush::None),
        Err(DeflateError::InvalidStreamState(
            "compress called after StreamEnd"
        ))
    );
    assert_eq!(
        enc.deflate_params(1, Strategy::Default, &mut out),
        Err(DeflateError::InvalidStreamState(
            "cannot change parameters on finished stream"
        ))
    );

    // Reset and reuse encoder.
    enc.reset();
    let second = enc.compress_to_vec(b"reused stream").unwrap();
    assert_eq!(zlib_decompress(&second).unwrap(), b"reused stream");

    // Preset dictionary round-trip in zlib format.
    let dict = b"common TIFF header and dictionary bytes 1234567890";
    let mut dict_enc = ZlibEncoder::new(6).unwrap();
    let dict_id = dict_enc.set_dictionary(dict).unwrap();
    assert_eq!(dict_id, adler32(1, dict));
    let dict_comp = dict_enc
        .compress_to_vec(b"common TIFF header and dictionary bytes payload")
        .unwrap();

    let mut dict_dec = ZlibDecoder::new();
    let mut d_out = [0u8; 256];
    let step1 = dict_dec.decompress(&dict_comp, &mut d_out).unwrap();
    assert_eq!(step1.status, StreamStatus::NeedDict(dict_id));
    assert_eq!(
        dict_dec.set_dictionary(b"wrong dictionary"),
        Err(DeflateError::DictionaryMismatch {
            expected: dict_id,
            actual: adler32(1, b"wrong dictionary"),
        })
    );
    dict_dec.set_dictionary(dict).unwrap();
    let step2 = dict_dec
        .decompress(&dict_comp[step1.consumed..], &mut d_out)
        .unwrap();
    assert_eq!(step2.status, StreamStatus::StreamEnd);
    assert_eq!(
        &d_out[..step2.produced],
        b"common TIFF header and dictionary bytes payload"
    );

    // Raw format preset dictionary.
    let mut raw_enc = ZlibEncoder::new_raw(6).unwrap();
    raw_enc.set_dictionary(dict).unwrap();
    let raw_comp = raw_enc
        .compress_to_vec(b"common TIFF header and dictionary bytes payload")
        .unwrap();
    let mut raw_dec = ZlibDecoder::new_raw().unwrap();
    raw_dec.set_dictionary(dict).unwrap();
    let raw_out = raw_dec.decompress_to_vec(&raw_comp).unwrap();
    assert_eq!(raw_out, b"common TIFF header and dictionary bytes payload");
}

#[test]
fn test_gzip_headers_auto_detect_and_errors() {
    let hdr = GzipHeader {
        text: true,
        mtime: 1_700_000_000,
        xfl: 0,
        os: 3,
        extra: Some(vec![1, 2, 3, 4]),
        name: Some(b"raster.tif".to_vec()),
        comment: Some(b"test comment".to_vec()),
        hcrc: true,
    };
    let payload = make_raster(2048);
    let gz = gzip_compress_with_header(&payload, 9, &hdr).unwrap();
    assert_eq!(gzip_decompress(&gz).unwrap(), payload);
    assert!(matches!(
        gzip_decompress_with_limit(&gz, 100),
        Err(DeflateError::OutputLimitExceeded { limit: 100, .. })
    ));

    // Streaming auto-detect + 1-byte input chunks to exercise every header state.
    let mut auto_dec = ZlibDecoder::new_auto().unwrap();
    let mut out = Vec::new();
    let mut buf = [0u8; 64];
    for &b in &gz {
        loop {
            let p = auto_dec.decompress(&[b], &mut buf).unwrap();
            out.extend_from_slice(&buf[..p.produced]);
            if p.consumed == 1 || p.status == StreamStatus::StreamEnd {
                break;
            }
        }
    }
    assert_eq!(out, payload);
    let parsed = auto_dec.gzip_header().unwrap();
    assert!(parsed.text);
    assert_eq!(parsed.mtime, 1_700_000_000);
    assert_eq!(parsed.os, 3);
    assert_eq!(parsed.extra.as_deref(), Some(&[1u8, 2, 3, 4][..]));
    assert_eq!(parsed.name.as_deref(), Some(&b"raster.tif"[..]));
    assert_eq!(parsed.comment.as_deref(), Some(&b"test comment"[..]));
    assert!(parsed.hcrc);

    // Auto-detect zlib too + reset().
    auto_dec.reset();
    let zl = zlib_compress(&payload, 1).unwrap();
    assert_eq!(auto_dec.decompress_to_vec(&zl).unwrap(), payload);

    // Invalid gzip header encoding checks.
    let bad_extra = GzipHeader {
        extra: Some(vec![0u8; 65536]),
        ..GzipHeader::default()
    };
    let mut tmp = Vec::new();
    assert!(encode_gzip_header(&bad_extra, 6, &mut tmp).is_err());
    let bad_name = GzipHeader {
        name: Some(b"a\0b".to_vec()),
        ..GzipHeader::default()
    };
    assert!(encode_gzip_header(&bad_name, 6, &mut tmp).is_err());
    let bad_comment = GzipHeader {
        comment: Some(b"a\0b".to_vec()),
        ..GzipHeader::default()
    };
    assert!(encode_gzip_header(&bad_comment, 6, &mut tmp).is_err());

    // Corrupt gzip header slice checks.
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B]).is_err());
    assert!(parse_gzip_header_slice(&[0x00, 0x8B, 8, 0, 0, 0, 0, 0, 0, 0]).is_err());
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 9, 0, 0, 0, 0, 0, 0, 0]).is_err());
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0xE0, 0, 0, 0, 0, 0, 0]).is_err());
    // Corrupt FHCRC.
    let mut bad_hcrc = gz.clone();
    let hcrc_pos = 10 + 2 + 4 + b"raster.tif".len() + 1 + b"test comment".len() + 1;
    bad_hcrc[hcrc_pos] ^= 0xFF;
    assert!(parse_gzip_header_slice(&bad_hcrc).is_err());
    assert!(gzip_decompress(&bad_hcrc).is_err());

    // Corrupt gzip CRC-32 and ISIZE trailers.
    let mut bad_crc = gz.clone();
    let n = bad_crc.len();
    bad_crc[n - 8] ^= 1;
    assert!(gzip_decompress(&bad_crc).is_err());
    let mut bad_isize = gz.clone();
    bad_isize[n - 1] ^= 1;
    assert!(gzip_decompress(&bad_isize).is_err());
}

#[test]
fn test_libdeflate_all_levels_formats_and_dos_bounds() {
    let mut data = make_raster(90_000);
    // Append repetitive zeros + distinct text segment to exercise block splitting & DP jumps.
    data.extend_from_slice(&vec![0u8; 40_000]);
    data.extend_from_slice(
        b"TIFFTAG_LERC_PARAMETERS and text data "
            .repeat(200)
            .as_slice(),
    );

    let mut decomp = LibdeflateDecompressor::new();
    let mut out = vec![0u8; data.len()];

    for level in 0..=12 {
        let mut comp = LibdeflateCompressor::new(level).unwrap();
        assert_eq!(comp.level(), level);

        let raw = comp.deflate_compress_to_vec(&data);
        let zl = comp.zlib_compress_to_vec(&data);
        let gz = comp.gzip_compress_to_vec(&data);

        assert_eq!(
            decomp.deflate_decompress(&raw, &mut out).unwrap(),
            data.len()
        );
        assert_eq!(out, data);
        assert_eq!(
            decomp.deflate_decompress_exact(&raw, &mut out).unwrap(),
            raw.len()
        );

        assert_eq!(decomp.zlib_decompress(&zl, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
        assert_eq!(
            decomp.zlib_decompress_exact(&zl, &mut out).unwrap(),
            zl.len()
        );

        assert_eq!(decomp.gzip_decompress(&gz, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
        assert_eq!(
            decomp.gzip_decompress_exact(&gz, &mut out).unwrap(),
            gz.len()
        );

        // Also test empty input across all levels.
        let empty_raw = comp.deflate_compress_to_vec(&[]);
        assert_eq!(decomp.deflate_decompress(&empty_raw, &mut []).unwrap(), 0);
        let empty_zl = comp.zlib_compress_to_vec(&[]);
        assert_eq!(decomp.zlib_decompress(&empty_zl, &mut []).unwrap(), 0);
        let empty_gz = comp.gzip_compress_to_vec(&[]);
        assert_eq!(decomp.gzip_decompress(&empty_gz, &mut []).unwrap(), 0);
    }

    // Small output buffer rejection on compress and decompress.
    let mut comp6 = LibdeflateCompressor::new(6).unwrap();
    let mut tiny = [0u8; 2];
    assert_eq!(
        comp6.deflate_compress(&data, &mut tiny),
        Err(DeflateError::OutputBufferTooSmall)
    );
    assert_eq!(
        comp6.zlib_compress(&data, &mut tiny),
        Err(DeflateError::OutputBufferTooSmall)
    );
    assert_eq!(
        comp6.gzip_compress(&data, &mut tiny),
        Err(DeflateError::OutputBufferTooSmall)
    );

    let zl_small = comp6.zlib_compress_to_vec(b"hello world hello world");
    let mut oversized = [0u8; 64];
    assert_eq!(
        decomp.zlib_decompress_exact(&zl_small, &mut oversized),
        Err(DeflateError::ShortOutput {
            expected: 64,
            actual: 23,
        })
    );
    assert_eq!(
        decomp.zlib_decompress(&zl_small, &mut tiny),
        Err(DeflateError::OutputBufferTooSmall)
    );

    // Vec helpers with DoS limit.
    let raw_small = comp6.deflate_compress_to_vec(b"hello world hello world");
    let gz_small = comp6.gzip_compress_to_vec(b"hello world hello world");
    assert_eq!(
        decomp.deflate_decompress_to_vec(&raw_small, 1024).unwrap(),
        b"hello world hello world"
    );
    assert_eq!(
        decomp.zlib_decompress_to_vec(&zl_small, 1024).unwrap(),
        b"hello world hello world"
    );
    assert_eq!(
        decomp.gzip_decompress_to_vec(&gz_small, 1024).unwrap(),
        b"hello world hello world"
    );
    assert!(decomp.zlib_decompress_to_vec(&zl_small, 4).is_err());

    // Deflate bomb test: 1 MiB of zeros compressed into tiny stream, capped at 1024 bytes.
    let zeros = vec![0u8; 1024 * 1024];
    let bomb = zlib_compress(&zeros, 9).unwrap();
    assert!(bomb.len() < 2048);
    assert!(zlib_decompress_with_limit(&bomb, 1024).is_err());
    assert!(deflate_decompress_with_limit(&deflate_compress(&zeros, 9).unwrap(), 1024).is_err());
    assert!(decomp.zlib_decompress(&bomb, &mut [0u8; 1024]).is_err());
}

#[test]
fn test_parameter_validation_and_corrupt_streams() {
    assert_eq!(
        ZlibEncoder::new(10).err(),
        Some(DeflateError::InvalidLevel(10))
    );
    assert_eq!(
        ZlibEncoder::new(-2).err(),
        Some(DeflateError::InvalidLevel(-2))
    );
    assert_eq!(
        LibdeflateCompressor::new(-1).err(),
        Some(DeflateError::InvalidLevel(-1))
    );
    assert_eq!(
        LibdeflateCompressor::new(13).err(),
        Some(DeflateError::InvalidLevel(13))
    );
    assert_eq!(
        DeflateEngine::new(6, 7, Strategy::Default).err(),
        Some(DeflateError::InvalidWindowBits(7))
    );
    assert_eq!(
        InflateEngine::new(16).err(),
        Some(DeflateError::InvalidWindowBits(16))
    );
    assert_eq!(
        ZlibDecoder::with_options(DecoderFormat::Raw, 0).err(),
        Some(DeflateError::InvalidWindowBits(0))
    );

    // Zlib header parsing errors.
    assert!(parse_zlib_header(0x79, 0x00, None).is_err()); // CM != 8
    assert!(parse_zlib_header(0x88, 0x00, None).is_err()); // CINFO > 7
    assert!(parse_zlib_header(0x78, 0x00, Some(14)).is_err()); // window > limit
    assert!(parse_zlib_header(0x78, 0x9D, None).is_err()); // bad FCHECK
    let hdr = encode_zlib_header(12, 1, Strategy::Default, true);
    assert_eq!(
        parse_zlib_header(hdr[0], hdr[1], Some(15)).unwrap(),
        (12, true)
    );

    // WindowBits = 0 auto-window in ZlibDecoder.
    let mut enc10 =
        ZlibEncoder::with_options(6, WrapperFormat::Zlib, 10, Strategy::Default).unwrap();
    let comp10 = enc10.compress_to_vec(&make_raster(4096)).unwrap();
    let mut dec0 = ZlibDecoder::with_options(DecoderFormat::Zlib, 0).unwrap();
    assert_eq!(dec0.decompress_to_vec(&comp10).unwrap(), make_raster(4096));

    // Corrupt DEFLATE streams: BTYPE=3, stored mismatch, invalid distance, truncated streams.
    assert!(deflate_decompress(&[0b0000_0111]).is_err()); // BFINAL=1, BTYPE=3
    assert!(deflate_decompress(&[0x01, 0x04, 0x00, 0x00, 0x00]).is_err()); // stored len != !nlen
    assert!(deflate_decompress(&[]).is_err()); // empty raw stream

    let mut ld = LibdeflateDecompressor::new();
    assert!(
        ld.deflate_decompress(&[0b0000_0111], &mut [0u8; 16])
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&[0x01, 0x04, 0x00, 0x00, 0x00], &mut [0u8; 16])
            .is_err()
    );
    assert!(ld.zlib_decompress(&[0x78, 0x9c], &mut [0u8; 16]).is_err());
    assert!(ld.gzip_decompress(&[0x1f, 0x8b], &mut [0u8; 16]).is_err());

    // Invalid state calls on ZlibEncoder / ZlibDecoder.
    let mut zenc = ZlibEncoder::new(6).unwrap();
    assert!(zenc.set_gzip_header(GzipHeader::default()).is_err());
    let mut genc = ZlibEncoder::new_gzip(6).unwrap();
    assert!(genc.set_dictionary(b"abc").is_err());
    let mut zdec = ZlibDecoder::new();
    assert!(zdec.set_dictionary(b"abc").is_err());

    // Corrupted Adler-32 in zlib stream.
    let mut bad_zl = zlib_compress(b"hello world", 6).unwrap();
    let last = bad_zl.len() - 1;
    bad_zl[last] ^= 0x55;
    assert!(zlib_decompress(&bad_zl).is_err());
    assert!(ld.zlib_decompress(&bad_zl, &mut [0u8; 32]).is_err());

    // Gzip compress/decompress convenience.
    let gz = gzip_compress(b"gzip test payload", 6).unwrap();
    assert_eq!(gzip_decompress(&gz).unwrap(), b"gzip test payload");
}

#[test]
fn test_block_splitting_and_heterogeneous_libdeflate() {
    // Construct > 64 KiB heterogeneous payload (> 4096 tokens) to trigger `emit_split_blocks`
    // and `estimate_dynamic_bits`, exercising both merge and split branches.
    let mut data = Vec::with_capacity(96 * 1024);
    let mut state = 0x1234_5678_u32;
    for _ in 0..32_768 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        data.push((state >> 24) as u8);
    }
    for _ in 0..32_768 {
        data.extend_from_slice(b"ABCD");
    }
    for i in 0..32_768usize {
        data.push(((i * 7) & 0x1F) as u8);
    }

    let mut decomp = LibdeflateDecompressor::new();
    let mut out = vec![0u8; data.len()];
    for level in [5, 6, 9, 10, 11, 12] {
        let mut comp = LibdeflateCompressor::new(level).unwrap();
        let zl = comp.zlib_compress_to_vec(&data);
        assert_eq!(decomp.zlib_decompress(&zl, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
    }

    // Trigger `prepare_tables` base_pos wrap reset (> 1_000_000).
    let mut comp = LibdeflateCompressor::new(1).unwrap();
    let chunk = vec![0x42u8; 100_000];
    let mut cbuf = vec![0u8; comp.deflate_compress_bound(chunk.len())];
    for _ in 0..12 {
        let n = comp.deflate_compress(&chunk, &mut cbuf).unwrap();
        assert_eq!(
            decomp
                .deflate_decompress(&cbuf[..n], &mut out[..chunk.len()])
                .unwrap(),
            chunk.len()
        );
    }
}

#[test]
fn test_malformed_deflate_bitstreams_and_fast_subtables() {
    // Helper: encode a bit sequence LSB-first into bytes.
    fn pack_bits(bits_seq: &[(u32, u8)]) -> Vec<u8> {
        let mut bw = BitWriter::new();
        for &(val, n) in bits_seq {
            bw.write_bits(val, n);
        }
        bw.align_to_byte();
        bw.buf
    }

    let mut ld = LibdeflateDecompressor::new();

    // 1. Fixed block hitting invalid symbol 286 (0b1100_0110 reversed 8-bit) and dist 30 (0b01111 reversed 5-bit).
    let sym286_rev = u32::from(reverse_bits(0b1100_0110, 8)); // 286 = 192 + 6 = 198? Wait: 280..287 start at 0b11000000 (192), so 286 = 198 = 0b11000110.
    let bad_lit_slow = pack_bits(&[(0b011, 3), (sym286_rev, 8)]);
    assert!(deflate_decompress(&bad_lit_slow).is_err());
    assert!(
        ld.deflate_decompress(&bad_lit_slow, &mut [0u8; 16])
            .is_err()
    );
    // Same in fast path (`>= 8` bytes in, `>= 258` bytes out).
    let mut bad_lit_fast = bad_lit_slow.clone();
    bad_lit_fast.extend_from_slice(&[0u8; 16]);
    assert!(deflate_decompress(&bad_lit_fast).is_err());
    assert!(
        ld.deflate_decompress(&bad_lit_fast, &mut [0u8; 512])
            .is_err()
    );

    // Invalid distance symbol 30 in fixed block: literal 'A', len 3 (sym 257 = 7-bit 0b0000001 -> rev 0b1000000), dist 30 (5-bit 30 -> rev 0b01111).
    let lit_a = u32::from(reverse_bits(u32::from(0x30 + b'A'), 8));
    let sym257 = u32::from(reverse_bits(1, 7));
    let dist30 = u32::from(reverse_bits(30, 5));
    let bad_dist_slow = pack_bits(&[(0b011, 3), (lit_a, 8), (sym257, 7), (dist30, 5)]);
    assert!(deflate_decompress(&bad_dist_slow).is_err());
    assert!(
        ld.deflate_decompress(&bad_dist_slow, &mut [0u8; 16])
            .is_err()
    );
    let mut bad_dist_fast = bad_dist_slow.clone();
    bad_dist_fast.extend_from_slice(&[0u8; 16]);
    assert!(deflate_decompress(&bad_dist_fast).is_err());
    assert!(
        ld.deflate_decompress(&bad_dist_fast, &mut [0u8; 512])
            .is_err()
    );

    // Valid dist exceeding decoded output (`dist = 1` before any output!).
    let dist0 = 0u32;
    let bad_oob_dist = pack_bits(&[(0b011, 3), (sym257, 7), (dist0, 5)]);
    assert!(deflate_decompress(&bad_oob_dist).is_err());
    assert!(
        ld.deflate_decompress(&bad_oob_dist, &mut [0u8; 16])
            .is_err()
    );
    let mut bad_oob_fast = bad_oob_dist.clone();
    bad_oob_fast.extend_from_slice(&[0u8; 16]);
    assert!(deflate_decompress(&bad_oob_fast).is_err());
    assert!(
        ld.deflate_decompress(&bad_oob_fast, &mut [0u8; 512])
            .is_err()
    );

    // Dynamic block errors: HLIT > 286 (`hlit_bits = 30`).
    let bad_hlit = pack_bits(&[(0b101, 3), (30, 5), (0, 5), (0, 4)]);
    assert!(deflate_decompress(&bad_hlit).is_err());
    assert!(ld.deflate_decompress(&bad_hlit, &mut [0u8; 16]).is_err());

    // Truncated dynamic header / code lengths / repeat extra bits / repeat overflow / repeat at 0.
    assert!(ld.deflate_decompress(&[0b101], &mut [0u8; 16]).is_err()); // truncated dyn hdr
    assert!(
        ld.deflate_decompress(&[0b101, 0x00, 0x00], &mut [0u8; 16])
            .is_err()
    ); // truncated cl_lens

    // Dynamic block with code-length `16` at index 0:
    // CL_ORDER[0..4] = [16, 17, 18, 0]; set len[16]=1, len[17]=1, others=0 -> valid 2-symbol CL tree (16->0, 17->1).
    let repeat_at_0 = pack_bits(&[
        (0b101, 3),
        (0, 5),
        (0, 5),
        (0, 4), // hclen = 4
        (1, 3),
        (1, 3),
        (0, 3),
        (0, 3),
        (0, 1), // cl sym 16 at idx 0!
    ]);
    assert!(deflate_decompress(&repeat_at_0).is_err());
    assert!(ld.deflate_decompress(&repeat_at_0, &mut [0u8; 16]).is_err());

    // Truncated repeat extra bits for 16, 17, 18 and overflow for 16, 17, 18.
    // CL tree with 4 symbols: len[0]=2, len[16]=2, len[17]=2, len[18]=2 (codes: 0->00, 16->01, 17->10, 18->11 -> rev: 0->00, 16->10, 17->01, 18->11).
    // Wait: canonical order for [0, 16, 17, 18] (sorted by sym: 0, 16, 17, 18): 0->00, 16->01(rev 10), 17->10(rev 01), 18->11(rev 11).
    let cl_setup = [
        (0b101, 3),
        (0, 5), // hlit = 257
        (0, 5), // hdist = 1 (total = 258)
        (0, 4), // hclen = 4 -> CL_ORDER[0..4] = [16, 17, 18, 0]
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3),
    ];
    // Overflow using sym 18 (`11` + 7 bits = 138 zeros twice -> 276 > 258).
    let mut ovf18 = cl_setup.to_vec();
    ovf18.extend_from_slice(&[(0b11, 2), (127, 7), (0b11, 2), (127, 7)]);
    let ovf18_bytes = pack_bits(&ovf18);
    assert!(deflate_decompress(&ovf18_bytes).is_err());
    assert!(ld.deflate_decompress(&ovf18_bytes, &mut [0u8; 16]).is_err());

    // Overflow using sym 17 near end (`255` zeros + repeat 10 -> 265 > 258).
    let mut ovf17 = cl_setup.to_vec();
    ovf17.extend_from_slice(&[(0b11, 2), (127, 7), (0b11, 2), (106, 7), (0b01, 2), (7, 3)]);
    let ovf17_bytes = pack_bits(&ovf17);
    assert!(deflate_decompress(&ovf17_bytes).is_err());
    assert!(ld.deflate_decompress(&ovf17_bytes, &mut [0u8; 16]).is_err());

    // Overflow using sym 16 near end (one literal length `0` or wait: copy `8` across boundary).
    let mut ovf16 = cl_setup.to_vec();
    ovf16.extend_from_slice(&[
        (0b11, 2),
        (127, 7), // 138
        (0b11, 2),
        (106, 7),  // + 117 = 255
        (0b00, 2), // idx 256 (0)
        (0b10, 2),
        (3, 2), // repeat 6 -> 262 > 258!
    ]);
    let ovf16_bytes = pack_bits(&ovf16);
    assert!(deflate_decompress(&ovf16_bytes).is_err());
    assert!(ld.deflate_decompress(&ovf16_bytes, &mut [0u8; 16]).is_err());

    // Truncated extra bits for 16, 17, 18 in LibdeflateDecompressor (only 1 bit available).
    // Feed exact bytes with missing extra bits (`ovf16` truncated right before the 2-bit extra!).
    assert!(
        ld.deflate_decompress(&[0b101, 0, 0, 0x48, 0x92, 0x02], &mut [0u8; 16])
            .is_err()
    );
    let mut trunc16 = cl_setup.to_vec();
    trunc16.push((0b00, 2)); // 1 sym (idx 0)
    trunc16.push((0b10, 2)); // sym 16 without 2 extra bits (Wait: align_to_byte pads 0 bits into byte!).
    // Ensure byte ends with sym 16 having <2 bits left in the byte (bit 7 = bit 0 of sym 16, next byte missing!):
    // Total bits before sym 16: 3 + 5 + 5 + 4 + 12 + 2 = 31 bits -> 1 bit left in byte 3!
    // Wait: align_to_byte will pad to 32 bits leaving 1 bit of sym 16, or 30 bits -> 2 bits left for sym 16 and 0 bits for extra!
    let trunc16_bits = [
        (0b101, 3),
        (0, 5),
        (0, 5),
        (0, 4),
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3), // = 29 bits
        (0, 1), // 30 bits -> 1 bit of sym 0? No, wait: 29 + 2 (sym 0) = 31; wait: 29 + 3 = 32!
    ];
    let _ = trunc16_bits;
    let exact_trunc16 = pack_bits(&[
        (0b101, 3),
        (0, 5),
        (0, 5),
        (0, 4),
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3), // 29 bits
        (0, 2), // 31 bits (sym 0)
        (0, 1), // dummy 1 bit -> wait: we want sym 16 (`0b10`) ending at bit 32:
    ]);
    let _ = exact_trunc16;
    // Simpler: CL_ORDER[0..5] = [16, 17, 18, 0, 8], set len[16]=2, len[17]=2, len[18]=2, len[0]=2, len[8]=0 -> 3+14+15=32 bits!
    // Wait: 3 + 14 + 5*3 = 32 bits! Then next byte is 2 bits sym 0 (`00`), 2 bits sym 16 (`10`) -> only 4 bits left -> 4 bits pads 0s!
    // To truly run out of bits after sym 16 (`len=2`), put 3 symbols of len 2 before it: 2+2+2+2 = 8 bits -> aligned at byte end!
    let trunc16_exact = pack_bits(&[
        (0b101, 3),
        (0, 5),
        (0, 5),
        (1, 4), // hclen = 5 -> 3+14+15 = 32 bits!
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3),
        (0, 3),
        (0b00, 2),
        (0b00, 2),
        (0b00, 2),
        (0b10, 2), // sym 16 ends exact at bit 8 of byte 4!
    ]);
    assert!(
        ld.deflate_decompress(&trunc16_exact, &mut [0u8; 16])
            .is_err()
    );

    let trunc17_exact = pack_bits(&[
        (0b101, 3),
        (0, 5),
        (0, 5),
        (1, 4),
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3),
        (0, 3),
        (0b00, 2),
        (0b00, 2),
        (0b00, 2),
        (0b01, 2), // sym 17 ends exact at bit 8!
    ]);
    assert!(
        ld.deflate_decompress(&trunc17_exact, &mut [0u8; 16])
            .is_err()
    );

    let trunc18_exact = pack_bits(&[
        (0b101, 3),
        (0, 5),
        (0, 5),
        (1, 4),
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3),
        (0, 3),
        (0b00, 2),
        (0b00, 2),
        (0b00, 2),
        (0b11, 2), // sym 18 ends exact at bit 8!
    ]);
    assert!(
        ld.deflate_decompress(&trunc18_exact, &mut [0u8; 16])
            .is_err()
    );

    // Truncated length extra bits, distance symbol, and distance extra bits in fixed block.
    // Fixed len 265 (`265-256 = 9` -> 7-bit 0b0001001 rev = `0b1001000`, has 1 extra bit).
    let sym265 = u32::from(reverse_bits(9, 7));
    // 3 (hdr) + 8 ('A') + 7 (sym265) = 18 bits -> padded in 3 bytes; to truncate before extra bit, pad 6 bits before?
    // Put 2 literals (16 bits) + hdr (3 bits) + sym265 (7 bits) = 26 bits (still 6 bits left in byte).
    // 3 + 3*8 + 7 = 34 -> 3 + 2*8? 3 + 8*2 + 7 = 26. Need total % 8 == 0: 3 + 7*8 + 7 = 66? 3 + 4*8 + 7 = 42. 3 + 5*8 + 7 = 50. 3 + 6*8 + 7 = 58. 3 + 3*8 + 7 = 34.
    // Use 7-bit sym 257 (length 3, 0 extra) to shift parity: 3 + 8 + 7 + 7? No, 3 + 7 + 5 + 7 + 7? Wait: 3 + 7(sym257) + 5(dist0) + 7(sym265) = 22 + 8*...; 3 + 5*8(5 lits) + 7 + 5 + 7 = 62 + ...; 3 + 8(1 lit) + 7(sym265) + ... = 18;
    // Wait: 3 + 10(8+2? no) -> 3 + 7 (257) + 5 (dist0) + 8 ('A') + 7 (265) = 30 bits. Add 2 more (257+dist0 = 12 -> 42; 7+5=12 -> 3+12*...):
    // 3 + 8(lit) + 7(257) + 5(dist0) + 7(257) + 5(dist0) + 7(257) + 5(dist0) + 7(265) = 54... wait: 3 + 7*5 + 5*5?
    // Even simpler: 3 (hdr) + 8 (lit) + 7 (sym265 -> needs 1 extra bit): wait, 3 + 8 + 5? Use `sym 285`? No, 9-bit literal (sym 200 -> 9 bits) gives +1 mod 8!
    // 3 (hdr) + 9 (sym 200) + 9 (sym 200) + 9 (sym 200) + 9 (sym 200) + 7 (sym265) = 46...
    // Solve `3 + 9*a + 8*b + 7 = 8*k`: `10 + 9*a + 8*b ≡ 0 mod 8` => `a = 6` (`64` bits -> wait: `10 + 54 = 64` = exact 8 bytes!!)!
    let lit200 = u32::from(reverse_bits(0x190 + (200 - 144), 9));
    let mut trunc_lextra = vec![(0b011, 3)];
    for _ in 0..6 {
        trunc_lextra.push((lit200, 9));
    }
    trunc_lextra.push((sym265, 7)); // total = 3 + 54 + 7 = 64 bits exact!
    assert!(
        ld.deflate_decompress(&pack_bits(&trunc_lextra), &mut [0u8; 64])
            .is_err()
    );

    // Truncated distance symbol: `3 + 9*a + 7(sym257) = 8*k` -> `10 + 9*a ≡ 0 mod 8` -> `a = 6` -> 64 bits exact!
    let mut trunc_dist = vec![(0b011, 3)];
    for _ in 0..6 {
        trunc_dist.push((lit200, 9));
    }
    trunc_dist.push((sym257, 7)); // total = 64 bits exact!
    assert!(
        ld.deflate_decompress(&pack_bits(&trunc_dist), &mut [0u8; 64])
            .is_err()
    );

    // Truncated distance extra bits: `dist 4` (5-bit 4 -> rev 0b00100, 1 extra bit) -> `3 + 9*a + 7 + 5 = 15 + 9*a ≡ 0 mod 8` -> `a = 1` -> `24` bits exact!
    let dist4 = u32::from(reverse_bits(4, 5));
    let trunc_dextra = pack_bits(&[(0b011, 3), (lit200, 9), (sym257, 7), (dist4, 5)]);
    assert!(
        ld.deflate_decompress(&trunc_dextra, &mut [0u8; 64])
            .is_err()
    );

    // Stored block following a dynamic/fixed block (bits >= 8 left in bitbuf of LibdeflateDecompressor),
    // plus stored block overflowing output buffer, plus truncated stored block.
    let mut bw = BitWriter::new();
    bw.write_bits(0b010, 3); // non-final fixed block
    bw.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'X'), 8)), 8);
    bw.write_bits(0, 7); // EOB -> total 18 bits
    bw.write_stored_block(b"STORED_TAIL", true);
    let fixed_then_stored = bw.buf;
    let mut tail_out = [0u8; 12];
    assert_eq!(
        ld.deflate_decompress(&fixed_then_stored, &mut tail_out)
            .unwrap(),
        12
    );
    assert_eq!(&tail_out, b"XSTORED_TAIL");
    assert_eq!(
        ld.deflate_decompress(&fixed_then_stored, &mut [0u8; 4]),
        Err(DeflateError::OutputBufferTooSmall)
    );
    assert!(
        ld.deflate_decompress(&fixed_then_stored[..5], &mut tail_out)
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&fixed_then_stored[..9], &mut tail_out)
            .is_err()
    );

    // Stored block exceeding max_output_bytes in InflateEngine (`StoredCopy`).
    let stored_big = deflate_compress(b"0123456789ABCDEF", 0).unwrap();
    assert!(matches!(
        deflate_decompress_with_limit(&stored_big, 5),
        Err(DeflateError::OutputLimitExceeded { limit: 5, .. })
    ));

    // Exact-output error checks on LibdeflateDecompressor + zlib FDICT + gzip trailer errors.
    let mut comp = LibdeflateCompressor::new(6).unwrap();
    let raw_hello = comp.deflate_compress_to_vec(b"hello");
    assert!(matches!(
        ld.deflate_decompress_exact(&raw_hello, &mut [0u8; 16]),
        Err(DeflateError::ShortOutput { .. })
    ));
    let gz_hello = comp.gzip_compress_to_vec(b"hello");
    assert!(matches!(
        ld.gzip_decompress_exact(&gz_hello, &mut [0u8; 16]),
        Err(DeflateError::ShortOutput { .. })
    ));
    assert!(
        ld.gzip_decompress(&gz_hello[..gz_hello.len() - 1], &mut [0u8; 16])
            .is_err()
    );
    let mut gz_bad_crc = gz_hello.clone();
    let gl = gz_bad_crc.len();
    gz_bad_crc[gl - 7] ^= 1;
    assert!(ld.gzip_decompress(&gz_bad_crc, &mut [0u8; 16]).is_err());
    let mut gz_bad_isize = gz_hello.clone();
    gz_bad_isize[gl - 1] ^= 1;
    assert!(ld.gzip_decompress(&gz_bad_isize, &mut [0u8; 16]).is_err());

    let mut enc_dict = ZlibEncoder::new(6).unwrap();
    enc_dict.set_dictionary(b"my_dict").unwrap();
    let zl_dict = enc_dict.compress_to_vec(b"my_dict payload").unwrap();
    assert!(matches!(
        ld.zlib_decompress(&zl_dict, &mut [0u8; 32]),
        Err(DeflateError::NeedDictionary { .. })
    ));
    let zl_hello = comp.zlib_compress_to_vec(b"hello");
    assert!(
        ld.zlib_decompress(&zl_hello[..zl_hello.len() - 1], &mut [0u8; 16])
            .is_err()
    );

    // Skewed payload exercising secondary subtable lookups in BOTH litlen (>11b) AND dist (>9b)
    // inside `decode_fast` (output >= 1024).
    let mut fib_dist = make_fibonacci_payload();
    // Append matches across wide distances to also exercise distance subtables/fast paths.
    for d_step in 0..10 {
        let len = (1usize << d_step).min(fib_dist.len());
        let slice = fib_dist[..len].to_vec();
        fib_dist.extend_from_slice(&slice);
    }
    let zl_fib = comp.zlib_compress_to_vec(&fib_dist);
    let mut dec_fast_out = vec![0u8; fib_dist.len()];
    let mut zdec = ZlibDecoder::new();
    let p_fast = zdec.decompress(&zl_fib, &mut dec_fast_out).unwrap();
    assert_eq!(p_fast.status, StreamStatus::StreamEnd);
    assert_eq!(dec_fast_out, fib_dist);

    // Pause `InflateEngine` mid-match (`MatchCopy` when output buffer fills mid-match).
    let run_data = vec![b'R'; 200];
    let zl_run = zlib_compress(&run_data, 6).unwrap();
    let mut run_dec = ZlibDecoder::new();
    let mut small_out = [0u8; 7];
    let mut collected = Vec::new();
    let mut roff = 0usize;
    loop {
        let p = run_dec.decompress(&zl_run[roff..], &mut small_out).unwrap();
        roff += p.consumed;
        collected.extend_from_slice(&small_out[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(collected, run_data);

    // Truncated 12-bit code (`try_read_huffman` returning `None` inside secondary subtable).
    let mut sub_bits_only = zl_fib[..zl_fib.len() - 4].to_vec();
    for cut in 3..sub_bits_only.len().min(60) {
        let mut tdec = ZlibDecoder::new();
        let mut tbuf = [0u8; 64];
        let _ = tdec.decompress(&sub_bits_only[..cut], &mut tbuf);
    }
    sub_bits_only.clear();
}

#[test]
fn test_streaming_state_boundaries_and_errors() {
    // `InflateEngine::reset_window_bits` invalid and resize up.
    let mut inf = InflateEngine::new(8).unwrap();
    assert_eq!(
        inf.reset_window_bits(7),
        Err(DeflateError::InvalidWindowBits(7))
    );
    assert!(inf.reset_window_bits(15).is_ok());

    // `DeflateEngine::set_dictionary` empty & oversized, `feed_input` empty/finished, `set_params` 0->6.
    let mut de = DeflateEngine::new(0, 8, Strategy::Default).unwrap();
    de.set_dictionary(&[]);
    de.set_dictionary(&[b'A'; 512]);
    assert!(de.set_params(6, Strategy::Default).is_ok());
    de.reset();
    assert!(de.set_params(0, Strategy::Default).is_ok());
    assert_eq!(de.feed_input(&[]), 0);
    let mut bw = BitWriter::new();
    de.compress_step(&mut bw, true, true);
    assert_eq!(de.feed_input(b"after finish"), 0);

    // Incompressible payload with `Strategy::Fixed` -> falls back to stored block (`use_dynamic == false`).
    let mut rand_buf = Vec::with_capacity(2048);
    let mut s = 0xDEAD_BEEFu32;
    for _ in 0..2048 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        rand_buf.push((s >> 24) as u8);
    }
    let mut fixed_enc = ZlibEncoder::with_strategy(6, Strategy::Fixed).unwrap();
    let fixed_comp = fixed_enc.compress_to_vec(&rand_buf).unwrap();
    assert_eq!(zlib_decompress(&fixed_comp).unwrap(), rand_buf);

    // Flush `compress_fast` (L1) and `compress_lazy` (L6) right at block boundary with `Finish`.
    let mut enc1 = ZlibEncoder::new(1).unwrap();
    let mut big_out = vec![0u8; 200_000];
    let p1 = enc1
        .compress(&rand_buf, &mut big_out, Flush::Finish)
        .unwrap();
    assert_eq!(p1.status, StreamStatus::StreamEnd);
    assert_eq!(zlib_decompress(&big_out[..p1.produced]).unwrap(), rand_buf);

    // `ZlibEncoder` error/BufError transitions and 1-byte trailer drain.
    let mut zenc = ZlibEncoder::new_gzip(6).unwrap();
    // First call emits the 10-byte gzip header even with empty input.
    let p_hdr = zenc.compress(&[], &mut big_out, Flush::None).unwrap();
    assert_eq!(p_hdr.status, StreamStatus::Ok);
    assert!(p_hdr.produced >= 10);
    // Subsequent Flush::None with no input produces BufError.
    assert_eq!(
        zenc.compress(&[], &mut big_out, Flush::None)
            .unwrap()
            .status,
        StreamStatus::BufError
    );
    assert!(zenc.set_gzip_header(GzipHeader::default()).is_err());

    // Exercise `PendingLiteral` in `InflateEngine` with zero-length output after buffer fills.
    let zl_ab = zlib_compress(b"AB", 6).unwrap();
    let mut dec_p = ZlibDecoder::new();
    let mut b1 = [0u8; 1];
    let pa = dec_p.decompress(&zl_ab, &mut b1).unwrap();
    assert_eq!(pa.status, StreamStatus::Ok);
    assert_eq!(pa.produced, 1);
    assert_eq!(b1[0], b'A');
    assert_eq!(
        dec_p
            .decompress(&zl_ab[pa.consumed..], &mut [])
            .unwrap()
            .status,
        StreamStatus::BufError
    );
    let pb = dec_p.decompress(&zl_ab[pa.consumed..], &mut b1).unwrap();
    assert_eq!(pb.status, StreamStatus::StreamEnd);
    assert_eq!(b1[0], b'B');
    let mut tiny_out = [0u8; 1];
    let mut z_bytes = big_out[..p_hdr.produced].to_vec();
    let p_in = zenc
        .compress(b"hello trailer", &mut tiny_out, Flush::Finish)
        .unwrap();
    z_bytes.extend_from_slice(&tiny_out[..p_in.produced]);
    assert_eq!(
        zenc.compress(&[], &mut [], Flush::Finish).unwrap().status,
        StreamStatus::BufError
    );
    loop {
        let p = zenc.compress(&[], &mut tiny_out, Flush::Finish).unwrap();
        z_bytes.extend_from_slice(&tiny_out[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(gzip_decompress(&z_bytes).unwrap(), b"hello trailer");

    // `set_dictionary` after compression started -> error.
    let mut zenc2 = ZlibEncoder::new(6).unwrap();
    let _ = zenc2
        .compress(b"started", &mut big_out, Flush::None)
        .unwrap();
    assert!(zenc2.set_dictionary(b"late").is_err());
    assert_eq!(
        zenc2
            .deflate_params(1, Strategy::Rle, &mut [])
            .unwrap()
            .status,
        StreamStatus::BufError
    );
    // While buffered output remains in writer, `compress` with 0-byte output returns `BufError`.
    assert_eq!(
        zenc2
            .compress(b"more", &mut [], Flush::None)
            .unwrap()
            .status,
        StreamStatus::BufError
    );
    // And with a 1-byte output buffer, draining pending bytes returns `Ok`.
    assert_eq!(
        zenc2
            .compress(b"more", &mut tiny_out, Flush::None)
            .unwrap()
            .status,
        StreamStatus::Ok
    );
    let _ = zenc2
        .deflate_params(1, Strategy::Rle, &mut big_out)
        .unwrap();

    // `ZlibDecoder` invalid windowBits, reset on Raw/Gzip, 1-byte dict header, NeedDict repeat, decompress_to_vec NeedDict.
    assert!(ZlibDecoder::with_options(DecoderFormat::Zlib, 7).is_err());
    let mut rdec = ZlibDecoder::new_raw().unwrap();
    rdec.reset();
    let mut gdec = ZlibDecoder::new_gzip().unwrap();
    gdec.reset();

    let mut denc = ZlibEncoder::new(6).unwrap();
    let did = denc.set_dictionary(b"dict").unwrap();
    let dcomp = denc.compress_to_vec(b"dict data").unwrap();
    let mut ddec = ZlibDecoder::new();
    assert!(matches!(
        ddec.decompress_to_vec(&dcomp),
        Err(DeflateError::NeedDictionary { .. })
    ));
    ddec.reset();
    let mut out1 = [0u8; 32];
    for i in 0..6 {
        let p = ddec.decompress(&dcomp[i..=i], &mut out1).unwrap();
        if i == 5 {
            assert_eq!(p.status, StreamStatus::NeedDict(did));
        }
    }
    assert_eq!(
        ddec.decompress(&dcomp[6..], &mut out1).unwrap().status,
        StreamStatus::NeedDict(did)
    );
    ddec.set_dictionary(b"dict").unwrap();
    let pend = ddec.decompress(&dcomp[6..], &mut out1).unwrap();
    assert_eq!(pend.status, StreamStatus::StreamEnd);
    assert_eq!(&out1[..pend.produced], b"dict data");

    // Gzip header edge cases: non-zero `xfl`, empty `extra`, terminate after extra/name/comment,
    // streaming invalid ID1/ID2/CM/reserved/FNAME>65535/FCOMMENT>65535, slice truncated FEXTRA/FHCRC/oversized FNAME/FCOMMENT.
    for h in [
        GzipHeader {
            xfl: 2,
            extra: Some(Vec::new()),
            ..GzipHeader::default()
        },
        GzipHeader {
            name: Some(b"only_name".to_vec()),
            ..GzipHeader::default()
        },
        GzipHeader {
            comment: Some(b"only_comment".to_vec()),
            ..GzipHeader::default()
        },
    ] {
        let b = gzip_compress_with_header(b"hdr test", 6, &h).unwrap();
        assert_eq!(gzip_decompress(&b).unwrap(), b"hdr test");
        let mut gd = ZlibDecoder::new_gzip().unwrap();
        let mut dec_b = Vec::new();
        let mut ch = [0u8; 8];
        for &byte in &b {
            let p = gd.decompress(&[byte], &mut ch).unwrap();
            dec_b.extend_from_slice(&ch[..p.produced]);
        }
        assert_eq!(dec_b, b"hdr test");
        assert_eq!(gd.gzip_header().unwrap(), &h);
    }

    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0x04, 0, 0, 0, 0, 0, 3, 1]).is_err()); // trunc FEXTRA len
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0x04, 0, 0, 0, 0, 0, 3, 5, 0, 1, 2]).is_err()); // trunc FEXTRA data
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0x02, 0, 0, 0, 0, 0, 3, 0]).is_err()); // trunc FHCRC

    let mut huge_name = vec![0x1F, 0x8B, 8, 0x08, 0, 0, 0, 0, 0, 3];
    huge_name.extend_from_slice(&vec![b'a'; 65536]);
    huge_name.push(0);
    assert!(parse_gzip_header_slice(&huge_name).is_err());
    assert!(gzip_decompress(&huge_name).is_err());

    let mut huge_comment = vec![0x1F, 0x8B, 8, 0x10, 0, 0, 0, 0, 0, 3];
    huge_comment.extend_from_slice(&vec![b'c'; 65536]);
    huge_comment.push(0);
    assert!(parse_gzip_header_slice(&huge_comment).is_err());
    assert!(gzip_decompress(&huge_comment).is_err());

    // Streaming gzip header bad fixed bytes.
    assert!(gzip_decompress(&[0x00, 0x8B]).is_err());
    assert!(gzip_decompress(&[0x1F, 0x00]).is_err());
    assert!(gzip_decompress(&[0x1F, 0x8B, 9]).is_err());
    assert!(gzip_decompress(&[0x1F, 0x8B, 8, 0xE0]).is_err());
}

#[test]
fn test_deep_subtables_split_and_error_coverage() {
    // 1. Construct a valid synthetic dynamic DEFLATE block with >11-bit litlen (12b/15b)
    // and >9-bit dist (11b) codes to hit secondary subtables in BOTH fast paths and slow 1-byte streaming.
    let cl_lens: [u8; 19] = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5];
    let mut cl_codes = [0u16; 19];
    build_canonical_codes(&cl_lens, &mut cl_codes);

    let mut ll_lens = [0u8; 258];
    ll_lens[257] = 1; // match length 3
    for (idx, l) in ll_lens[0..=10].iter_mut().enumerate() {
        *l = (idx + 2) as u8; // lengths 2..=12 (sym 10 = 12b > 11b)
    }
    ll_lens[11] = 13;
    ll_lens[12] = 14;
    ll_lens[13] = 15; // 15b literal
    ll_lens[256] = 15; // EOB
    let mut ll_codes = [0u16; 258];
    build_canonical_codes(&ll_lens, &mut ll_codes);

    let dist_lens: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
    let mut d_codes = [0u16; 16];
    build_canonical_codes(&dist_lens, &mut d_codes);

    let mut bw = BitWriter::new();
    bw.write_bits(0b101, 3); // BFINAL=1, BTYPE=2 (dynamic)
    bw.write_bits(258 - 257, 5); // HLIT = 258
    bw.write_bits(16 - 1, 5); // HDIST = 16
    bw.write_bits(19 - 4, 4); // HCLEN = 19
    for &cl_sym in &CL_ORDER {
        bw.write_bits(u32::from(cl_lens[cl_sym]), 3);
    }
    for &l in &ll_lens {
        let s = usize::from(l);
        bw.write_bits(u32::from(cl_codes[s]), cl_lens[s]);
    }
    for &l in &dist_lens {
        let s = usize::from(l);
        bw.write_bits(u32::from(cl_codes[s]), cl_lens[s]);
    }

    for _ in 0..80 {
        bw.write_bits(u32::from(ll_codes[0]), ll_lens[0]);
    }
    let mut expected = vec![0u8; 80];
    for _ in 0..160 {
        bw.write_bits(u32::from(ll_codes[10]), ll_lens[10]); // 12-bit literal -> litlen subtable
        expected.push(10u8);
        bw.write_bits(u32::from(ll_codes[13]), ll_lens[13]); // 15-bit literal -> litlen subtable
        expected.push(13u8);
        bw.write_bits(u32::from(ll_codes[257]), ll_lens[257]); // match len = 3
        bw.write_bits(u32::from(d_codes[10]), dist_lens[10]); // 11-bit dist code 10 (base 33, 4 extra bits)
        bw.write_bits(0, 4);
        for _ in 0..3 {
            let b = expected[expected.len() - 33];
            expected.push(b);
        }
    }
    bw.write_bits(u32::from(ll_codes[256]), ll_lens[256]);
    bw.align_to_byte();
    let deep_deflate = bw.buf;

    // InflateEngine / ZlibDecoder whole-slice (hits `decode_fast` litlen+dist subtables) & 1-byte streaming (hits `try_read_huffman` subtable slow refill).
    let dec_all = deflate_decompress(&deep_deflate).unwrap();
    assert_eq!(dec_all, expected);

    let mut zraw = ZlibDecoder::new_raw().unwrap();
    let mut dec_stream = Vec::new();
    let mut one_out = [0u8; 3];
    let mut off = 0usize;
    loop {
        let end = (off + 1).min(deep_deflate.len());
        let p = zraw
            .decompress(&deep_deflate[off..end], &mut one_out)
            .unwrap();
        off += p.consumed;
        dec_stream.extend_from_slice(&one_out[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(dec_stream, expected);

    // LibdeflateDecompressor fastloop litlen+dist subtables (with extra slack output space so fastloop stays active to the end).
    let mut ld = LibdeflateDecompressor::new();
    let mut ld_out = vec![0u8; expected.len() + 512];
    let ld_res = ld
        .deflate_decompress_ex(&deep_deflate, &mut ld_out)
        .unwrap();
    assert_eq!(&ld_out[..ld_res.bytes_written], &expected);

    // 2. Fastloop EOB leaving >= 40 bits in `bitbuf` followed by a Stored block (hits `libdeflate.rs` `bits >= 8` stored header+payload path).
    let mut bw2 = BitWriter::new();
    bw2.write_bits(0b010, 3); // non-final fixed block
    let lit0 = u32::from(reverse_bits(0x30, 8));
    for _ in 0..400 {
        bw2.write_bits(lit0, 8);
    }
    bw2.write_bits(0, 7); // EOB inside fastloop
    bw2.write_stored_block(b"STORED_AFTER_FAST_LOOP_BLOCK_TAIL!", true);
    let fast_then_stored = bw2.buf;
    let mut fts_out = vec![0u8; 400 + 34 + 512];
    let fts_res = ld
        .deflate_decompress_ex(&fast_then_stored, &mut fts_out)
        .unwrap();
    let mut expected_fts = vec![0u8; 400];
    expected_fts.extend_from_slice(b"STORED_AFTER_FAST_LOOP_BLOCK_TAIL!");
    assert_eq!(&fts_out[..fts_res.bytes_written], &expected_fts);

    // 3. Multi-chunk (> 128 KiB) heterogeneous block splitting at L9 + 5-byte greedy tail at L1..=4.
    let mut multi_data = Vec::with_capacity(192 * 1024);
    let mut rstate = 0xCAFE_BABEu32;
    for chunk in 0..3 {
        for j in 0..65_536usize {
            match chunk {
                0 => {
                    rstate = rstate.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    multi_data.push((rstate >> 24) as u8);
                }
                1 => multi_data.push(b"TIFF_DEFLATE_BLOCK"[j % 18]),
                _ => multi_data.push(((j * 13) & 0x3F) as u8),
            }
        }
    }
    let mut comp9 = LibdeflateCompressor::new(9).unwrap();
    let multi_zl = comp9.zlib_compress_to_vec(&multi_data);
    let mut multi_dec = vec![0u8; multi_data.len()];
    assert_eq!(
        ld.zlib_decompress(&multi_zl, &mut multi_dec).unwrap(),
        multi_data.len()
    );
    assert_eq!(multi_dec, multi_data);

    for lvl in 1..=4 {
        let mut c = LibdeflateCompressor::new(lvl).unwrap();
        let raw = c.deflate_compress_to_vec(b"ABCDE");
        let mut b5 = [0u8; 5];
        assert_eq!(ld.deflate_decompress(&raw, &mut b5).unwrap(), 5);
        assert_eq!(&b5, b"ABCDE");
    }

    // 4. Exact/header/truncation error paths across `libdeflate.rs`, `gzip.rs`, `deflate.rs`, `inflate.rs`, `zlib.rs`.
    assert!(ld.deflate_decompress_exact(&[], &mut [0u8; 4]).is_err());
    assert!(ld.zlib_decompress_exact(&[], &mut [0u8; 4]).is_err());
    assert!(ld.gzip_decompress_exact(&[], &mut [0u8; 4]).is_err());
    assert!(
        ld.zlib_decompress_ex(&[0x78, 0x00, 0, 0, 0, 0, 0, 0], &mut [0u8; 8])
            .is_err()
    );
    assert!(
        ld.gzip_decompress_ex(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 3, 0x06], &mut [0u8; 8])
            .is_err()
    );
    assert!(ld.deflate_decompress(&[], &mut [0u8; 8]).is_err());

    // Truncated dynamic code lengths (CL header ok, stops mid tree-lengths) and truncated slow tail.
    let mut bw_t = BitWriter::new();
    bw_t.write_bits(0b101, 3);
    bw_t.write_bits(0, 5); // HLIT = 257
    bw_t.write_bits(0, 5); // HDIST = 1
    bw_t.write_bits(0, 4); // HCLEN = 4
    // CL symbols 16, 17, 18, 0 -> assign 1-bit for 0, 2-bit for 16, 3-bit for 17, 3-bit for 18 (Wait: 1/2 + 1/4 + 1/8 + 1/8 = 1!)
    // Actually CL_ORDER = [16, 17, 18, 0, ...]: write len=2,3,3,1 -> then omit tree lengths so `try_read_huffman` fails at tree-lens!
    bw_t.write_bits(2, 3);
    bw_t.write_bits(3, 3);
    bw_t.write_bits(3, 3);
    bw_t.write_bits(1, 3);
    bw_t.align_to_byte();
    assert!(ld.deflate_decompress(&bw_t.buf, &mut [0u8; 8]).is_err());
    // Truncated slow tail (`< 8` bytes, partial fixed literal).
    assert!(ld.deflate_decompress(&[0b011], &mut [0u8; 8]).is_err());

    // `gzip.rs` unterminated FNAME / FCOMMENT, valid+bad FHCRC via `parse_gzip_header_slice`/`LibdeflateDecompressor`, streaming ExtraData paths.
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0x08, 0, 0, 0, 0, 0, 3, b'a']).is_err());
    assert!(parse_gzip_header_slice(&[0x1F, 0x8B, 8, 0x10, 0, 0, 0, 0, 0, 3, b'c']).is_err());
    let h_hcrc = GzipHeader {
        hcrc: true,
        extra: Some(vec![1, 2, 3]),
        ..GzipHeader::default()
    };
    let gz_hcrc = gzip_compress_with_header(b"hcrc slice", 6, &h_hcrc).unwrap();
    let mut gh_out = [0u8; 16];
    assert_eq!(ld.gzip_decompress(&gz_hcrc, &mut gh_out).unwrap(), 10);
    let mut bad_hcrc = gz_hcrc.clone();
    // Corrupt the 2-byte FHCRC right before the deflate stream (10 fixed + 2 xlen + 3 extra = offset 15).
    bad_hcrc[15] ^= 0xFF;
    assert!(parse_gzip_header_slice(&bad_hcrc).is_err());

    for extra_hdr in [
        GzipHeader {
            extra: Some(Vec::new()),
            name: Some(b"after_empty".to_vec()),
            hcrc: true,
            ..GzipHeader::default()
        },
        GzipHeader {
            extra: Some(vec![1, 2]),
            ..GzipHeader::default()
        },
    ] {
        let g = gzip_compress_with_header(b"extra test", 6, &extra_hdr).unwrap();
        let mut gd = ZlibDecoder::new_gzip().unwrap();
        let mut out_g = Vec::new();
        let mut ch = [0u8; 4];
        for &byte in &g {
            let p = gd.decompress(&[byte], &mut ch).unwrap();
            out_g.extend_from_slice(&ch[..p.produced]);
        }
        assert_eq!(out_g, b"extra test");
        assert_eq!(gd.gzip_header().unwrap(), &extra_hdr);
    }

    assert!(gzip_compress_with_header(b"x", 99, &GzipHeader::default()).is_err());
    let bad_hdr_nul = GzipHeader {
        name: Some(b"bad\0name".to_vec()),
        ..GzipHeader::default()
    };
    assert!(gzip_compress_with_header(b"x", 6, &bad_hdr_nul).is_err());

    // `inflate.rs` remaining paths: `push_window_slice(&[])`, `PendingLiteral` budget overflow, `DistExtra` window overflow.
    let mut raw_d = ZlibDecoder::new_raw().unwrap();
    raw_d.set_dictionary(&[]).unwrap();

    let zl_ab = zlib_compress(b"AB", 6).unwrap();
    let mut d_budget = ZlibDecoder::new();
    d_budget.set_max_output_bytes(Some(1));
    let mut b1 = [0u8; 1];
    let p_a = d_budget.decompress(&zl_ab, &mut b1).unwrap();
    assert_eq!(p_a.produced, 1);
    assert!(matches!(
        d_budget.decompress(&zl_ab[p_a.consumed..], &mut b1),
        Err(DeflateError::OutputLimitExceeded { .. })
    ));

    // Fixed block with literal 'A', len 3 (`sym 257`), dist 4 (`base 5`, 1 extra bit) -> `DistExtra` window error.
    let mut bw_de = BitWriter::new();
    bw_de.write_bits(0b011, 3);
    bw_de.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'A'), 8)), 8);
    bw_de.write_bits(u32::from(reverse_bits(1, 7)), 7);
    bw_de.write_bits(u32::from(reverse_bits(4, 5)), 5);
    bw_de.write_bits(0, 1);
    bw_de.align_to_byte();
    assert!(deflate_decompress(&bw_de.buf).is_err());

    // `deflate.rs` & `zlib.rs` remaining paths.
    assert_eq!(match_length(b"ABCDEF", 0, 0, 3, 3), 0);
    let mut de0 = DeflateEngine::new(0, 8, Strategy::Default).unwrap();
    de0.set_dictionary(b"abcd");
    de0.set_dictionary(b"xy");
    assert!(de0.set_params(99, Strategy::Default).is_err());
    let mut bw_done = BitWriter::new();
    de0.compress_step(&mut bw_done, true, true);
    de0.compress_step(&mut bw_done, true, true);

    assert_eq!(
        encode_zlib_header(15, 0, Strategy::Default, true),
        [0x78, 0x20]
    );

    let mut enc_p = ZlibEncoder::new(6).unwrap();
    let mut big_p = vec![0u8; 4096];
    assert!(
        enc_p
            .deflate_params(99, Strategy::Default, &mut big_p)
            .is_err()
    );
    // Unchanged level & strategy -> early Ok return without flushing.
    assert_eq!(
        enc_p
            .deflate_params(6, Strategy::Default, &mut big_p)
            .unwrap()
            .status,
        StreamStatus::Ok
    );
    // Repeated Block/Partial/Sync/Full flushes back-to-back hitting `!last_flushed || has_buffered_data()` == false.
    let _ = enc_p
        .compress(b"flush twice", &mut big_p, Flush::None)
        .unwrap();
    for fl in [Flush::Block, Flush::Partial, Flush::Sync, Flush::Full] {
        let _ = enc_p.compress(&[], &mut big_p, fl).unwrap();
        let _ = enc_p.compress(&[], &mut big_p, fl).unwrap();
    }
    // Invalid gzip header fails cleanly inside `compress`'s `ensure_header()?`.
    let mut enc_gz_err = ZlibEncoder::new_gzip(6).unwrap();
    enc_gz_err.set_gzip_header(bad_hdr_nul).unwrap();
    assert!(enc_gz_err.compress(b"x", &mut [], Flush::None).is_err());

    // `ZlibDecoder` Auto/Zlib empty initial input + `auto_window_bits` (`window_bits == 0`).
    let mut dec_auto = ZlibDecoder::with_options(DecoderFormat::Auto, 0).unwrap();
    assert_eq!(
        dec_auto.decompress(&[], &mut big_p).unwrap().status,
        StreamStatus::BufError
    );
    let mut dec_z0 = ZlibDecoder::with_options(DecoderFormat::Zlib, 0).unwrap();
    assert_eq!(
        dec_z0.decompress(&[], &mut big_p).unwrap().status,
        StreamStatus::BufError
    );
    let zl_hi = zlib_compress(b"auto window bits payload", 6).unwrap();
    assert_eq!(
        dec_z0.decompress(&zl_hi, &mut big_p).unwrap().status,
        StreamStatus::StreamEnd
    );

    assert!(zlib_compress(b"x", 99).is_err());
    assert!(deflate_compress(b"x", 99).is_err());
}

#[test]
fn test_round1_conformance_safety_spec_and_coverage() {
    // 1. `DecodeTable::build` & `build_const` validation bounds (`SAFE-S1T01-003`).
    assert!(
        DecodeTable::<0, 16>::new()
            .build(&[1], TableKind::CodeLen)
            .is_err()
    );
    assert!(
        DecodeTable::<12, 4096>::new()
            .build_const(&[1], TableKind::CodeLen)
            .is_err()
    );
    assert!(
        DecodeTable::<8, 128>::new()
            .build(&[1], TableKind::CodeLen)
            .is_err()
    );
    assert!(
        DecodeTable::<9, 512>::new()
            .build(&[1; 20], TableKind::CodeLen)
            .is_err()
    );
    assert!(
        DecodeTable::<11, 2048>::new()
            .build(&[1; 289], TableKind::LitLen)
            .is_err()
    );
    assert!(
        DecodeTable::<9, 512>::new()
            .build(&[1; 33], TableKind::Dist)
            .is_err()
    );
    assert!(
        DecodeTable::<7, 128>::new()
            .build(&[8], TableKind::CodeLen)
            .is_err()
    );

    // 2. `ZlibEncoder::compress_bound` saturation, FDICT, GzipHeader, and wbits < 15 (`SAFE-S1T01-002`, `SPEC-S1T01-001`).
    let enc_z_plain =
        ZlibEncoder::with_options(6, WrapperFormat::Zlib, 15, Strategy::Default).unwrap();
    let mut enc_z_dict =
        ZlibEncoder::with_options(6, WrapperFormat::Zlib, 15, Strategy::Default).unwrap();
    enc_z_dict.set_dictionary(b"PRESET_DICT").unwrap();
    assert_eq!(enc_z_plain.compress_bound(usize::MAX), usize::MAX);
    assert_eq!(enc_z_dict.compress_bound(usize::MAX), usize::MAX);
    assert_eq!(
        enc_z_dict.compress_bound(4096),
        enc_z_plain.compress_bound(4096) + 4
    );

    let mut enc_gz_full =
        ZlibEncoder::with_options(6, WrapperFormat::Gzip, 15, Strategy::Default).unwrap();
    let hdr_full = GzipHeader {
        extra: Some(vec![1u8; 12]),
        name: Some(b"frame.tiff".to_vec()),
        comment: Some(b"predictor-2".to_vec()),
        hcrc: true,
        ..GzipHeader::default()
    };
    enc_gz_full.set_gzip_header(hdr_full.clone()).unwrap();
    let enc_gz_plain =
        ZlibEncoder::with_options(6, WrapperFormat::Gzip, 15, Strategy::Default).unwrap();
    let expected_hdr_extra = (2 + 12) + (b"frame.tiff".len() + 1) + (b"predictor-2".len() + 1) + 2;
    assert_eq!(
        enc_gz_full.compress_bound(4096),
        enc_gz_plain.compress_bound(4096) + expected_hdr_extra
    );
    assert_eq!(enc_gz_full.compress_bound(usize::MAX), usize::MAX);
    let mut rng_4096 = vec![0u8; 4096];
    let mut seed_x = 0xDEAD_BEEFu64;
    for b in &mut rng_4096 {
        seed_x ^= seed_x << 13;
        seed_x ^= seed_x >> 7;
        seed_x ^= seed_x << 17;
        *b = (seed_x >> 24) as u8;
    }
    let mut gz_bound_out = vec![0u8; enc_gz_full.compress_bound(rng_4096.len())];
    let p_gz = enc_gz_full
        .compress(&rng_4096, &mut gz_bound_out, Flush::Finish)
        .unwrap();
    assert_eq!(p_gz.status, StreamStatus::StreamEnd);
    assert_eq!(
        gzip_decompress(&gz_bound_out[..p_gz.produced]).unwrap(),
        rng_4096
    );

    let mut enc_wb11 =
        ZlibEncoder::with_options(0, WrapperFormat::Zlib, 11, Strategy::Default).unwrap();
    assert!(enc_wb11.compress_bound(2432) > enc_z_plain.compress_bound(2432));
    let mut wb11_out = vec![0u8; enc_wb11.compress_bound(2432)];
    let p_wb11 = enc_wb11
        .compress(&rng_4096[..2432], &mut wb11_out, Flush::Finish)
        .unwrap();
    assert_eq!(p_wb11.status, StreamStatus::StreamEnd);
    assert_eq!(
        zlib_decompress(&wb11_out[..p_wb11.produced]).unwrap(),
        rng_4096[..2432]
    );

    // 3. Truncation / InsufficientSpace error-check ordering (`S1-T01-CONF-002`, `S1-T01-CONF-003`).
    let mut ld = LibdeflateDecompressor::new();
    let sample_z: [u8; 11] = [
        0x78, 0x01, 0x63, 0x18, 0x3d, 0x00, 0x00, 0x00, 0xec, 0x00, 0x01,
    ];
    assert_eq!(
        ld.zlib_decompress_ex(&sample_z, &mut vec![0u8; 256]),
        Err(DeflateError::OutputBufferTooSmall)
    );
    assert!(matches!(
        ld.zlib_decompress_ex(&sample_z, &mut vec![0u8; 4096]),
        Err(DeflateError::CorruptStream(_))
    ));

    let valid_zeros = LibdeflateCompressor::new(6)
        .unwrap()
        .zlib_compress_to_vec(&vec![0u8; 235]);
    let mut bad_adler = valid_zeros.clone();
    *bad_adler.last_mut().unwrap() ^= 0xFF;
    assert_eq!(
        ld.zlib_decompress_exact(&bad_adler, &mut vec![0u8; 240]),
        Err(DeflateError::ShortOutput {
            expected: 240,
            actual: 235,
        })
    );
    assert_eq!(
        ld.zlib_decompress_ex(&bad_adler, &mut vec![0u8; 235]),
        Err(DeflateError::CorruptStream(
            "zlib Adler-32 checksum mismatch"
        ))
    );
    assert_eq!(
        ld.zlib_decompress_ex(&bad_adler, &mut vec![0u8; 234]),
        Err(DeflateError::OutputBufferTooSmall)
    );

    let mut_1: [u8; 12] = [
        0x78, 0x5e, 0x4b, 0x1c, 0x05, 0xb4, 0x08, 0x01, 0x58, 0x64, 0x81, 0xf8,
    ];
    let mut zdec1 = ZlibDecoder::new();
    let mut out343 = vec![0u8; 343];
    let p343 = zdec1.decompress(&mut_1, &mut out343).unwrap();
    assert_eq!(p343.status, StreamStatus::Ok);
    assert_eq!(p343.produced, 343);
    assert!(matches!(
        zdec1.decompress(&mut_1[p343.consumed..], &mut [0u8; 16]),
        Err(DeflateError::CorruptStream(_))
    ));

    let mut_2: [u8; 13] = [
        0x78, 0x01, 0x00, 0x02, 0x00, 0xfd, 0xff, 0xf3, 0xf3, 0x02, 0xdb, 0x01, 0xe7,
    ];
    let mut zdec2 = ZlibDecoder::new();
    let mut out2 = [0u8; 2];
    let p2 = zdec2.decompress(&mut_2, &mut out2).unwrap();
    assert_eq!(p2.status, StreamStatus::Ok);
    assert_eq!(p2.produced, 2);
    assert!(matches!(
        zdec2.decompress(&mut_2[p2.consumed..], &mut [0u8; 16]),
        Err(DeflateError::CorruptStream(_))
    ));

    // 4. Explicit `256 MiB` limit & `> 256 MiB` support (`SAFE-S1T01-001`, `SPEC-S1T01-002`).
    let mut bw_big = BitWriter::new();
    bw_big.write_bits(0b011, 3); // BFINAL=1, fixed Huffman
    bw_big.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'A'), 8)), 8); // literal 'A'
    // Symbol 285 (len=258, 0 extra) = 8-bit 1100_0101; dist=1 (code 0, 5 bits of 0).
    let sym285 = u32::from(reverse_bits(0b1100_0101, 8));
    let match_bits = sym285; // upper 5 bits for dist=0 are all zero -> total 13 bits!
    for _ in 0..1_040_448usize {
        bw_big.write_bits(match_bits, 13);
    }
    bw_big.write_bits(0, 7); // EOB
    bw_big.align_to_byte();
    let big_raw = bw_big.buf;
    let big_expected_len = 1usize + 1_040_448 * 258; // 268_435_585 = 256 MiB + 129 B
    assert_eq!(big_expected_len, DEFAULT_MAX_OUTPUT_BYTES + 129);

    let a_chunk = vec![b'A'; 65_536];
    let mut a_adler = 1u32;
    let mut a_crc = 0u32;
    let mut rem = big_expected_len;
    while rem >= a_chunk.len() {
        a_adler = adler32(a_adler, &a_chunk);
        a_crc = crc32(a_crc, &a_chunk);
        rem -= a_chunk.len();
    }
    if rem > 0 {
        a_adler = adler32(a_adler, &a_chunk[..rem]);
        a_crc = crc32(a_crc, &a_chunk[..rem]);
    }

    let mut big_zlib = Vec::with_capacity(2 + big_raw.len() + 4);
    big_zlib.extend_from_slice(&encode_zlib_header(15, 6, Strategy::Default, false));
    big_zlib.extend_from_slice(&big_raw);
    big_zlib.extend_from_slice(&a_adler.to_be_bytes());

    let mut big_gzip = Vec::with_capacity(10 + big_raw.len() + 8);
    big_gzip.extend_from_slice(&[0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 3]);
    big_gzip.extend_from_slice(&big_raw);
    big_gzip.extend_from_slice(&a_crc.to_le_bytes());
    big_gzip.extend_from_slice(&(big_expected_len as u32).to_le_bytes());

    assert!(matches!(
        ZlibDecoder::new().decompress_to_vec(&big_zlib),
        Err(DeflateError::OutputLimitExceeded {
            limit: DEFAULT_MAX_OUTPUT_BYTES,
            ..
        })
    ));
    {
        let dec_v = ZlibDecoder::new()
            .decompress_to_vec_with_limit(&big_zlib, Some(DEFAULT_MAX_OUTPUT_BYTES + 4096))
            .unwrap();
        assert_eq!(dec_v.len(), big_expected_len);
        assert_eq!(dec_v[0], b'A');
        assert_eq!(dec_v[big_expected_len - 1], b'A');
    }
    {
        let dec_unlim = ZlibDecoder::new_raw()
            .unwrap()
            .decompress_to_vec_with_limit(&big_raw, None)
            .unwrap();
        assert_eq!(dec_unlim.len(), big_expected_len);
    }
    assert!(matches!(
        ld.deflate_decompress_to_vec(&big_raw, DEFAULT_MAX_OUTPUT_BYTES),
        Err(DeflateError::OutputLimitExceeded { .. })
    ));
    for decoded in [
        ld.deflate_decompress_to_vec(&big_raw, DEFAULT_MAX_OUTPUT_BYTES + 4096)
            .unwrap(),
        ld.zlib_decompress_to_vec(&big_zlib, DEFAULT_MAX_OUTPUT_BYTES + 4096)
            .unwrap(),
        ld.gzip_decompress_to_vec(&big_gzip, DEFAULT_MAX_OUTPUT_BYTES + 4096)
            .unwrap(),
    ] {
        assert_eq!(decoded.len(), big_expected_len);
        assert_eq!(decoded[0], b'A');
        assert_eq!(decoded[big_expected_len - 1], b'A');
    }

    // 5. `LibdeflateCompressor` bounds on incompressible data (`S1-T01-CONF-001`) + slow/fast coverage targets.
    for &n in &[0usize, 1, 5000, 5001, 65_535, 70_000] {
        let mut inc = vec![0u8; n];
        let mut xs = 0x1234_5678_9ABC_DEF0u64 ^ (n as u64);
        for b in &mut inc {
            xs ^= xs << 13;
            xs ^= xs >> 7;
            xs ^= xs << 17;
            *b = (xs >> 24) as u8;
        }
        for lvl in [0, 1, 6, 9, 12] {
            let mut comp = LibdeflateCompressor::new(lvl).unwrap();
            let db = LibdeflateCompressor::deflate_bound(n);
            let mut out = vec![0u8; db];
            let written = comp.deflate_compress(&inc, &mut out).unwrap();
            assert!(written <= db);
            let mut rt = vec![0u8; n];
            assert_eq!(ld.deflate_decompress(&out[..written], &mut rt).unwrap(), n);
            assert_eq!(rt, inc);

            // Hit `emit_sequences_slow` / writer overflow checks via undersized buffer.
            if written > 8 {
                let mut tight = vec![0u8; written - 2];
                assert_eq!(
                    comp.deflate_compress(&inc, &mut tight),
                    Err(DeflateError::OutputBufferTooSmall)
                );
            }
        }
    }

    // Dynamic single-active distance code (`active_max <= 1`), short distances (3, 5, 6, 7), and mlen > 40.
    let mut comp9 = LibdeflateCompressor::new(9).unwrap();
    for unit_len in [1usize, 2, 3, 5, 6, 7] {
        let mut rep = Vec::with_capacity(8192);
        for i in 0..8192 {
            rep.push(b"ABCDEFG"[i % unit_len]);
        }
        let c_rep = comp9.deflate_compress_to_vec(&rep);
        if c_rep.len() > 8 {
            assert_eq!(
                comp9.deflate_compress(&rep, &mut vec![0u8; c_rep.len() - 1]),
                Err(DeflateError::OutputBufferTooSmall)
            );
        }
        let mut out_rep = vec![0u8; rep.len()];
        assert_eq!(
            ld.deflate_decompress(&c_rep, &mut out_rep).unwrap(),
            rep.len()
        );
        assert_eq!(out_rep, rep);
    }

    // >96 KiB raster at L6, L9, L12 to cover `tokenize_lazy_hc_tail`, `rebase_hc_tables`, and `NearOptBt`.
    let big_raster = make_raster(192 * 1024);
    for lvl in [6, 9, 12] {
        let mut c = LibdeflateCompressor::new(lvl).unwrap();
        let zl = c.zlib_compress_to_vec(&big_raster);
        let mut out_r = vec![0u8; big_raster.len()];
        assert_eq!(
            ld.zlib_decompress(&zl, &mut out_r).unwrap(),
            big_raster.len()
        );
        assert_eq!(out_r, big_raster);
    }
}

fn build_dynamic_raw_with_trees(
    ll_lens: &[u8],
    dist_lens: &[u8],
    write_payload: impl FnOnce(&mut BitWriter, &[u16], &[u16]),
) -> Vec<u8> {
    let cl_lens: [u8; 19] = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5];
    let mut cl_codes = [0u16; 19];
    build_canonical_codes(&cl_lens, &mut cl_codes);
    let mut ll_codes = vec![0u16; ll_lens.len()];
    if ll_lens.len() <= 288 {
        build_canonical_codes(ll_lens, &mut ll_codes);
    }
    let mut d_codes = vec![0u16; dist_lens.len()];
    if dist_lens.len() <= 32 {
        build_canonical_codes(dist_lens, &mut d_codes);
    }

    let mut bw = BitWriter::new();
    bw.write_bits(0b101, 3);
    bw.write_bits((ll_lens.len() - 257) as u32, 5);
    bw.write_bits((dist_lens.len() - 1) as u32, 5);
    bw.write_bits(19 - 4, 4);
    for &cl_sym in &CL_ORDER {
        bw.write_bits(u32::from(cl_lens[cl_sym]), 3);
    }
    for &l in ll_lens {
        let s = usize::from(l);
        bw.write_bits(u32::from(cl_codes[s]), cl_lens[s]);
    }
    for &l in dist_lens {
        let s = usize::from(l);
        bw.write_bits(u32::from(cl_codes[s]), cl_lens[s]);
    }
    write_payload(&mut bw, &ll_codes, &d_codes);
    bw.align_to_byte();
    bw.buf
}

#[test]
fn test_exhaustive_branch_and_fastloop_coverage() {
    let mut ld = LibdeflateDecompressor::new();

    // 1. `zlib.rs`: gzip reset, Raw format, deflate_params BufError, compress_to_vec after StreamEnd,
    // `decompress_to_vec_with_limit` at exact output limit (`Some(0)` and `Some(exact)` + NeedDict/Corrupt).
    let mut enc_gz = ZlibEncoder::new_gzip(6).unwrap();
    let _ = enc_gz
        .compress(b"gz", &mut [0u8; 64], Flush::Finish)
        .unwrap();
    enc_gz.reset();
    let mut enc_raw = ZlibEncoder::new_raw(6).unwrap();
    let mut raw_out = [0u8; 64];
    let p_raw = enc_raw
        .compress(b"raw!", &mut raw_out, Flush::Finish)
        .unwrap();
    assert_eq!(p_raw.status, StreamStatus::StreamEnd);
    assert_eq!(
        deflate_decompress(&raw_out[..p_raw.produced]).unwrap(),
        b"raw!"
    );

    let mut enc_pbuf = ZlibEncoder::new(6).unwrap();
    let _ = enc_pbuf
        .compress(b"pending", &mut [0u8; 1], Flush::None)
        .unwrap();
    assert_eq!(
        enc_pbuf
            .deflate_params(1, Strategy::Rle, &mut [])
            .unwrap()
            .status,
        StreamStatus::BufError
    );
    let mut out_fin = vec![0u8; 256];
    let _ = enc_pbuf
        .compress(b"done", &mut out_fin, Flush::Finish)
        .unwrap();
    assert!(matches!(
        enc_pbuf.compress_to_vec(b"more"),
        Err(DeflateError::InvalidStreamState(_))
    ));

    let zl_empty = zlib_compress(&[], 6).unwrap();
    assert_eq!(
        ZlibDecoder::new()
            .decompress_to_vec_with_limit(&zl_empty, Some(0))
            .unwrap(),
        b""
    );
    let zl_ten = zlib_compress(b"0123456789", 6).unwrap();
    assert_eq!(
        ZlibDecoder::new()
            .decompress_to_vec_with_limit(&zl_ten, Some(10))
            .unwrap(),
        b"0123456789"
    );
    let mut enc_d = ZlibEncoder::new(6).unwrap();
    let _ = enc_d.set_dictionary(b"DICT").unwrap();
    let zl_need_dict = enc_d.compress_to_vec(b"DICT payload").unwrap();
    assert!(matches!(
        ZlibDecoder::new().decompress_to_vec_with_limit(&zl_need_dict, Some(0)),
        Err(DeflateError::NeedDictionary { .. })
    ));
    assert!(
        ZlibDecoder::new()
            .decompress_to_vec_with_limit(&[0x78, 0x9C, 0x03], Some(0))
            .is_err()
    );
    // `dist in 8..16` with `mlen = 20` and `mlen = 36` inside `decode_block_symbols_fast` (`out_len - op >= 320`).
    let mut bw_d10 = BitWriter::new();
    bw_d10.write_bits(0b011, 3);
    for c in b'A'..=b'J' {
        bw_d10.write_bits((0x30u32 + u32::from(c)).reverse_bits() >> 24, 8);
    }
    bw_d10.write_bits(0b101_1000, 7); // sym 269 (len base 19, 2 extra bits)
    bw_d10.write_bits(1, 2); // len = 20
    bw_d10.write_bits(0b0_1100, 5); // dist sym 6 (base 9, 2 extra bits)
    bw_d10.write_bits(1, 2); // dist = 10
    bw_d10.write_bits(0b100_0100, 7); // sym 273 (len base 35, 3 extra bits)
    bw_d10.write_bits(1, 3); // len = 36
    bw_d10.write_bits(0b0_1100, 5); // dist sym 6
    bw_d10.write_bits(1, 2); // dist = 10
    for _ in 0..360 {
        bw_d10.write_bits((0x30u32 + u32::from(b'A')).reverse_bits() >> 24, 8);
    }
    bw_d10.write_bits(0, 7);
    bw_d10.align_to_byte();
    let expected_d10: Vec<u8> = (b'A'..=b'J')
        .cycle()
        .take(10 + 20 + 36)
        .chain(std::iter::repeat_n(b'A', 360))
        .collect();
    let mut out_d10 = vec![0u8; expected_d10.len()];
    assert_eq!(
        ld.deflate_decompress(&bw_d10.buf, &mut out_d10).unwrap(),
        expected_d10.len()
    );
    assert_eq!(out_d10, expected_d10);

    let large_z_zeros = vec![0u8; 40_000];
    let mut enc_lz = ZlibEncoder::new(6).unwrap();
    assert_eq!(
        zlib_decompress(&enc_lz.compress_to_vec(&large_z_zeros).unwrap())
            .unwrap()
            .len(),
        40_000
    );
    enc_lz.reset();
    let mut lz_out = vec![0u8; 2048];
    assert!(
        enc_lz
            .compress(&large_z_zeros, &mut lz_out, Flush::Finish)
            .is_ok()
    );

    // 2. `huffman.rs`: >288 alphabet `compute_huffman_lengths` with depth > 15 + `build_fast_litlen` <256 & invalid tag.
    let mut big_freqs = vec![0u32; 300];
    let mut fib_a = 1u32;
    let mut fib_b = 1u32;
    for f in big_freqs.iter_mut().take(20) {
        *f = fib_a;
        let next = fib_a.saturating_add(fib_b);
        fib_a = fib_b;
        fib_b = next;
    }
    let mut big_lens = vec![0u8; 300];
    let mut scratch = HuffmanScratch::new();
    compute_huffman_lengths(&big_freqs, 15, &mut big_lens, &mut scratch);
    assert!(big_lens[..20].iter().all(|&l| (1..=15).contains(&l)));
    compute_huffman_lengths(&vec![0u32; 300], 15, &mut big_lens, &mut scratch);
    let mut f2_big = vec![0u32; 300];
    f2_big[0] = 5;
    f2_big[299] = 3;
    compute_huffman_lengths(&f2_big, 15, &mut big_lens, &mut scratch);
    assert_eq!(big_lens[0], 1);
    assert_eq!(big_lens[299], 1);
    let mut skew_odd = vec![0u32; 300];
    for x in &mut skew_odd[..18] {
        *x = 1;
    }
    skew_odd[299] = 1_000_000;
    compute_huffman_lengths(&skew_odd, 7, &mut big_lens, &mut scratch);
    assert_eq!(big_lens[299], 1);

    let mut fake_base = [0u32; 2048];
    fake_base[0] = 0xFFFF_FFFF;
    let mut fake_fast = [0u32; 2048];
    build_fast_litlen(&[0, 1, 2], &fake_base, &mut fake_fast);
    assert_ne!(fake_fast[0], 0);

    // 3. `deflate.rs`: `decode_token`, `match_length` mismatch/long tail, `DeflateEngine` short dict (`< 3`) & L6 edge.
    assert_eq!(decode_token(0x41), Ok(b'A'));
    assert_eq!(decode_token(0x8002_0005), Err((5, 5)));
    let m_buf = b"ABCDEFGHIJKLMNOP_123_ABCDEFGHIJKLMNOP_XYZ";
    assert_eq!(match_length(m_buf, 21, 0, 20, 18), 0); // mismatch at cand+best_len
    assert_eq!(match_length(b"ABCDEF", 3, 0, 3, 0), 0); // mismatch at byte 0
    assert_eq!(match_length(m_buf, 21, 0, 20, 0), 17); // >16B match + tail
    assert_eq!(match_length(b"1234567890_1234567890", 11, 0, 10, 0), 10); // remainder byte loop (`615-618`)

    let mut de6 = DeflateEngine::new(6, 15, Strategy::Default).unwrap();
    de6.set_dictionary(b"AB");
    de6.reset();
    let _ = de6.feed_input(b"ABABABABABABABAB_tail_end");
    let mut bw6 = BitWriter::new();
    de6.compress_step(&mut bw6, true, true);
    assert!(bw6.buf.len() > 2);

    // 4. `inflate.rs`: `decode_fast` (`out >= 8192`) and `decode_fast_to_window` (`out = 4096`) with deep subtables & errors.
    let mut ll_deep = vec![0u8; 258];
    ll_deep[257] = 1;
    for (idx, l) in ll_deep[0..=10].iter_mut().enumerate() {
        *l = (idx + 2) as u8;
    }
    ll_deep[11] = 13;
    ll_deep[12] = 14;
    ll_deep[13] = 15;
    ll_deep[256] = 15;
    let d_deep: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
    let mut expected_deep = Vec::new();
    let big_deep = build_dynamic_raw_with_trees(&ll_deep, &d_deep, |bw, ll_c, d_c| {
        for _ in 0..80 {
            bw.write_bits(u32::from(ll_c[0]), ll_deep[0]);
        }
        expected_deep.extend(std::iter::repeat_n(0, 80));
        for _ in 0..3200 {
            bw.write_bits(u32::from(ll_c[10]), ll_deep[10]); // 12b lit
            expected_deep.push(10);
            bw.write_bits(u32::from(ll_c[13]), ll_deep[13]); // 15b lit
            expected_deep.push(13);
            bw.write_bits(u32::from(ll_c[257]), ll_deep[257]); // len 3
            bw.write_bits(u32::from(d_c[10]), d_deep[10]); // 11b dist 33
            bw.write_bits(0, 4);
            for _ in 0..3 {
                let v = expected_deep[expected_deep.len() - 33];
                expected_deep.push(v);
            }
        }
        bw.write_bits(u32::from(ll_c[256]), ll_deep[256]);
    });

    let mut dec_fast_raw = ZlibDecoder::new_raw().unwrap();
    let mut big_fast_out = vec![0u8; expected_deep.len() + 2048];
    let pf = dec_fast_raw
        .decompress(&big_deep, &mut big_fast_out)
        .unwrap();
    assert_eq!(pf.status, StreamStatus::StreamEnd);
    assert_eq!(&big_fast_out[..pf.produced], &expected_deep);

    let mut dec_win_raw = ZlibDecoder::new_raw().unwrap();
    let mut win_out_all = Vec::new();
    let mut win_chunk = vec![0u8; 4096];
    let mut in_off = 0usize;
    loop {
        let end = (in_off + 256).min(big_deep.len());
        let p = dec_win_raw
            .decompress(&big_deep[in_off..end], &mut win_chunk)
            .unwrap();
        in_off += p.consumed;
        win_out_all.extend_from_slice(&win_chunk[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(win_out_all, expected_deep);

    let mut ld_deep_out = vec![0u8; expected_deep.len() + 2048];
    assert_eq!(
        ld.deflate_decompress(&big_deep, &mut ld_deep_out).unwrap(),
        expected_deep.len()
    );
    assert_eq!(&ld_deep_out[..expected_deep.len()], &expected_deep);

    let mut big_deep_pad = big_deep.clone();
    big_deep_pad.extend_from_slice(&[0u8; 64]);
    let mut dec_pad_fast = ZlibDecoder::new_raw().unwrap();
    let p_pad = dec_pad_fast
        .decompress(&big_deep_pad, &mut big_fast_out)
        .unwrap();
    assert_eq!(p_pad.status, StreamStatus::StreamEnd);
    assert_eq!(&big_fast_out[..p_pad.produced], &expected_deep);

    let mut dec_pad_win = ZlibDecoder::new_raw().unwrap();
    let mut win_pad_all = Vec::new();
    let mut in_p_off = 0usize;
    loop {
        let end = (in_p_off + 256).min(big_deep_pad.len());
        let p = dec_pad_win
            .decompress(&big_deep_pad[in_p_off..end], &mut win_chunk)
            .unwrap();
        in_p_off += p.consumed;
        win_pad_all.extend_from_slice(&win_chunk[..p.produced]);
        if p.status == StreamStatus::StreamEnd {
            break;
        }
    }
    assert_eq!(win_pad_all, expected_deep);
    assert_eq!(
        ld.deflate_decompress(&big_deep_pad, &mut ld_deep_out)
            .unwrap(),
        expected_deep.len()
    );

    // Packed lit followed directly by 12-bit SUBTABLE literal (`0x4000_0000`) inside fastloop (`642-648`)
    // plus `decode_fast` hitting `in_q2` break when `< 8` bytes remain (`1018`).
    let mut packed_sub_raw = build_dynamic_raw_with_trees(&ll_deep, &d_deep, |bw, ll_c, _| {
        for _ in 0..40 {
            bw.write_bits(u32::from(ll_c[0]), ll_deep[0]);
            bw.write_bits(u32::from(ll_c[0]), ll_deep[0]);
            bw.write_bits(u32::from(ll_c[10]), ll_deep[10]); // 12-bit subtable literal
        }
        bw.write_bits(u32::from(ll_c[256]), ll_deep[256]);
    });
    packed_sub_raw.extend_from_slice(&[0u8; 64]);
    let mut ps_out = vec![0u8; 1024];
    assert_eq!(
        ld.deflate_decompress(&packed_sub_raw, &mut ps_out).unwrap(),
        120
    );

    let mut fixed_fast_mix = BitWriter::new();
    fixed_fast_mix.write_bits(0b011, 3);
    for idx in 0..350 {
        fixed_fast_mix.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'A'), 8)), 8);
        fixed_fast_mix.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'B'), 8)), 8);
        fixed_fast_mix.write_bits(u32::from(reverse_bits(1, 7)), 7); // len 3
        fixed_fast_mix.write_bits(u32::from(reverse_bits(1, 5)), 5); // dist 2
        if idx % 2 == 0 {
            // Odd bit count so every bit-phase mod 8 occurs (hits `b >= 45` `709-711`).
            fixed_fast_mix.write_bits(u32::from(reverse_bits(1, 7)), 7); // len 3
            fixed_fast_mix.write_bits(0, 5); // dist 1
        }
    }
    // `mlen = 42 > 40`, `dist = 3` inside BTYPE=1 (`3963-3971` pending_len).
    fixed_fast_mix.write_bits(u32::from(reverse_bits(17, 7)), 7); // sym 273 = len 35..42
    fixed_fast_mix.write_bits(7, 3); // +7 = 42
    fixed_fast_mix.write_bits(u32::from(reverse_bits(2, 5)), 5); // dist 3
    for _ in 0..40 {
        fixed_fast_mix.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'A'), 8)), 8);
    }
    fixed_fast_mix.write_bits(0, 7);
    fixed_fast_mix.align_to_byte();
    fixed_fast_mix.buf.extend_from_slice(&[0u8; 64]);
    let mut ff_out = vec![0u8; 8192];
    assert_eq!(
        ld.deflate_decompress(&fixed_fast_mix.buf, &mut ff_out)
            .unwrap(),
        2357
    );

    let mut brk_ll = vec![0u8; 257];
    brk_ll[0] = 4;
    brk_ll[1] = 4;
    brk_ll[2] = 4;
    brk_ll[3] = 4;
    brk_ll[4] = 4;
    brk_ll[5] = 4;
    brk_ll[6] = 4;
    brk_ll[7] = 4;
    brk_ll[8] = 4;
    brk_ll[9] = 4;
    brk_ll[10] = 4;
    brk_ll[11] = 4;
    brk_ll[12] = 4;
    brk_ll[13] = 4;
    brk_ll[14] = 4;
    brk_ll[256] = 4;
    for count_lits in 36usize..=52 {
        let brk_stream = build_dynamic_raw_with_trees(&brk_ll, &[1u8], |bw, ll_c, _| {
            for _ in 0..count_lits {
                bw.write_bits(u32::from(ll_c[0]), 4);
            }
            bw.write_bits(u32::from(ll_c[256]), 4);
        });
        assert_eq!(
            ZlibDecoder::new_raw()
                .unwrap()
                .decompress(&brk_stream, &mut vec![0u8; 16_384])
                .unwrap()
                .produced,
            count_lits
        );
    }

    // Distance subtable `KIND_INVALID` (`d_sym 30` at length `11` > `10` primary bits -> `inflate.rs:1104` & `libdeflate.rs:783`).
    let mut d_inv_sub = vec![0u8; 31];
    for (idx, slot) in d_inv_sub[..9].iter_mut().enumerate() {
        *slot = (idx + 1) as u8;
    }
    d_inv_sub[9] = 10;
    d_inv_sub[10] = 11;
    d_inv_sub[30] = 11;
    let mut ll_dis = vec![0u8; 258];
    ll_dis[b'A' as usize] = 2;
    ll_dis[256] = 2;
    ll_dis[257] = 1;
    let mut dis_stream = build_dynamic_raw_with_trees(&ll_dis, &d_inv_sub, |bw, ll_c, d_c| {
        bw.write_bits(u32::from(ll_c[b'A' as usize]), 2);
        bw.write_bits(u32::from(ll_c[257]), 1);
        bw.write_bits(u32::from(d_c[30]), 11);
    });
    dis_stream.extend_from_slice(&[0u8; 64]);
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&dis_stream, &mut vec![0u8; 16_384])
            .is_err()
    );
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&dis_stream, &mut vec![0u8; 4096])
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&dis_stream, &mut vec![0u8; 16_384])
            .is_err()
    );

    // Invalid literal/length symbol (`286`) inside fixed fastloop (`decode_fast`, `decode_fast_to_window`, `fast_loop_err`).
    let mut bw_inv_ll = BitWriter::new();
    bw_inv_ll.write_bits(0b011, 3);
    bw_inv_ll.write_bits(u32::from(reverse_bits(0b1100_0110, 8)), 8); // sym 286 invalid
    for _ in 0..64 {
        bw_inv_ll.write_bits(0, 8);
    }
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&bw_inv_ll.buf, &mut vec![0u8; 16_384])
            .is_err()
    );
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&bw_inv_ll.buf, &mut vec![0u8; 4096])
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&bw_inv_ll.buf, &mut vec![0u8; 16_384])
            .is_err()
    );

    // Invalid distance code (`active_max == 1` dist `[1]` with bit 1) + out-of-window dist inside fastloop.
    let mut ll_invd = vec![0u8; 258];
    ll_invd[b'A' as usize] = 2;
    ll_invd[256] = 2;
    ll_invd[257] = 1;
    let inv_d_stream = build_dynamic_raw_with_trees(&ll_invd, &[1u8], |bw, ll_c, _| {
        bw.write_bits(u32::from(ll_c[b'A' as usize]), 2);
        bw.write_bits(u32::from(ll_c[257]), 1);
        bw.write_bits(1, 1); // invalid dist code (only code 0 exists)
        for _ in 0..64 {
            bw.write_bits(0, 8);
        }
    });
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&inv_d_stream, &mut vec![0u8; 16_384])
            .is_err()
    );
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&inv_d_stream, &mut vec![0u8; 4096])
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&inv_d_stream, &mut vec![0u8; 16_384])
            .is_err()
    );

    let mut bw_ood = BitWriter::new();
    bw_ood.write_bits(0b011, 3);
    bw_ood.write_bits(u32::from(reverse_bits(u32::from(0x30 + b'A'), 8)), 8);
    bw_ood.write_bits(u32::from(reverse_bits(1, 7)), 7); // len 3
    bw_ood.write_bits(u32::from(reverse_bits(1, 5)), 5); // dist 2 (> op=1)
    for _ in 0..64 {
        bw_ood.write_bits(0, 8);
    }
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&bw_ood.buf, &mut vec![0u8; 16_384])
            .is_err()
    );
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&bw_ood.buf, &mut vec![0u8; 4096])
            .is_err()
    );
    assert!(
        ld.deflate_decompress(&bw_ood.buf, &mut vec![0u8; 16_384])
            .is_err()
    );

    // 5. `libdeflate.rs`: non-packed `<false, true>` dynamic fastloop, `dist==1` mlen>32 & `dist==3` `pending_len`,
    // `dist==5` overlaps, tree errors, `zlib/gzip_decompress_exact` checksum/isize errors.
    // Non-packed (`min_lit_len = 7 > 5`): 64 literals at len 7 (`64 * 1/128 = 1/2`), `257` len 2 (`1/4`), `258` len 3 (`1/8`), `256` len 3 (`1/8`).
    let mut ll_np = vec![0u8; 259];
    for slot in &mut ll_np[..64] {
        *slot = 7;
    }
    ll_np[256] = 3;
    ll_np[257] = 2;
    ll_np[258] = 3;
    let mut expected_np = Vec::new();
    let stream_np = build_dynamic_raw_with_trees(&ll_np, &[1u8], |bw, ll_c, d_c| {
        for sym in 0..64u8 {
            bw.write_bits(u32::from(ll_c[usize::from(sym)]), 7);
            expected_np.push(sym);
        }
        for _ in 0..200 {
            bw.write_bits(u32::from(ll_c[0]), 7);
            bw.write_bits(u32::from(ll_c[1]), 7);
            bw.write_bits(u32::from(ll_c[2]), 7);
            expected_np.extend_from_slice(&[0, 1, 2]);
            bw.write_bits(u32::from(ll_c[257]), 2);
            bw.write_bits(u32::from(d_c[0]), 1);
            for _ in 0..3 {
                let v = *expected_np.last().unwrap();
                expected_np.push(v);
            }
        }
        bw.write_bits(u32::from(ll_c[256]), 3);
    });
    let mut np_out = vec![0u8; expected_np.len() + 1024];
    assert_eq!(
        ld.deflate_decompress(&stream_np, &mut np_out).unwrap(),
        expected_np.len()
    );
    assert_eq!(&np_out[..expected_np.len()], &expected_np);

    // `PACK_LITS` mixed literal+match (`654-660`), `dist==1 && mlen=45`, `dist==3 && mlen=45` (`pending_len`), `dist==5 && mlen=14`.
    let mut ll_mix = vec![0u8; 286];
    ll_mix[b'A' as usize] = 3;
    ll_mix[b'B' as usize] = 3;
    ll_mix[b'C' as usize] = 3;
    ll_mix[b'D' as usize] = 3;
    ll_mix[b'E' as usize] = 4;
    ll_mix[256] = 3;
    ll_mix[266] = 4; // len 13..14 (extra 1)
    ll_mix[273] = 2; // len 35..42 (extra 3)
    let mut d_mix = [0u8; 6];
    d_mix[0] = 2; // dist 1
    d_mix[2] = 2; // dist 3
    d_mix[4] = 1; // dist 5..6
    let mut exp_mix = Vec::new();
    let stream_mix = build_dynamic_raw_with_trees(&ll_mix, &d_mix, |bw, ll_c, d_c| {
        for &ch in b"ABCDEABCDE" {
            bw.write_bits(u32::from(ll_c[usize::from(ch)]), ll_mix[usize::from(ch)]);
            exp_mix.push(ch);
        }
        // Single lit 'A' followed by dist=1, len=36 (<= 40, > 32 -> covers `840-843`).
        bw.write_bits(u32::from(ll_c[b'A' as usize]), 3);
        exp_mix.push(b'A');
        bw.write_bits(u32::from(ll_c[273]), 2);
        bw.write_bits(1, 3); // len 36
        bw.write_bits(u32::from(d_c[0]), 2); // dist 1
        exp_mix.extend(std::iter::repeat_n(b'A', 36));

        // Triple lit then dist=3, len=39 (`<= 40`, `> dist*3` -> covers `846-849` `pending_len`!).
        bw.write_bits(u32::from(ll_c[b'B' as usize]), 3);
        bw.write_bits(u32::from(ll_c[b'C' as usize]), 3);
        bw.write_bits(u32::from(ll_c[b'D' as usize]), 3);
        exp_mix.extend_from_slice(b"BCD");
        bw.write_bits(u32::from(ll_c[273]), 2);
        bw.write_bits(4, 3); // len 39
        bw.write_bits(u32::from(d_c[2]), 2); // dist 3
        for _ in 0..39 {
            let v = exp_mix[exp_mix.len() - 3];
            exp_mix.push(v);
        }
        // dist=5, len=14 (`<= dist*3`, `> dist*2` -> covers `854-857`).
        bw.write_bits(u32::from(ll_c[266]), 4);
        bw.write_bits(1, 1); // len 14
        bw.write_bits(u32::from(d_c[4]), 1);
        bw.write_bits(0, 1); // dist 5
        for _ in 0..14 {
            let v = exp_mix[exp_mix.len() - 5];
            exp_mix.push(v);
        }
        for _ in 0..600 {
            bw.write_bits(u32::from(ll_c[b'E' as usize]), 4);
        }
        exp_mix.extend(std::iter::repeat_n(b'E', 600));
        bw.write_bits(u32::from(ll_c[256]), 3);
    });
    let mut stream_mix_pad = stream_mix;
    stream_mix_pad.extend_from_slice(&[0u8; 64]);
    let mut mix_out = vec![0u8; exp_mix.len() + 1024];
    assert_eq!(
        ld.deflate_decompress(&stream_mix_pad, &mut mix_out)
            .unwrap(),
        exp_mix.len()
    );
    assert_eq!(&mix_out[..exp_mix.len()], &exp_mix);

    // Tree with `active_max == 14` and `count[13] == 0` (`383, 404` continue branches in `build_fast_table`).
    let mut gap14_ll = vec![0u8; 257];
    gap14_ll[0] = 1;
    gap14_ll[1] = 2;
    gap14_ll[2] = 3;
    for (i, slot) in gap14_ll[3..=10].iter_mut().enumerate() {
        *slot = (4 + i) as u8;
    }
    gap14_ll[11] = 12;
    gap14_ll[12] = 14;
    gap14_ll[13] = 14;
    gap14_ll[14] = 14;
    gap14_ll[256] = 14;
    let gap14_raw = build_dynamic_raw_with_trees(&gap14_ll, &[1u8], |bw, ll_c, _| {
        bw.write_bits(u32::from(ll_c[12]), 14);
        bw.write_bits(u32::from(ll_c[256]), 14);
    });
    let mut g14_out = [0u8; 8];
    assert_eq!(ld.deflate_decompress(&gap14_raw, &mut g14_out).unwrap(), 1);
    assert_eq!(g14_out[0], 12);

    // Malformed dynamic tree headers (`build_cl_fast7` & `build_fast_table`).
    let mut bw_cl0 = BitWriter::new();
    bw_cl0.write_bits(0b101, 3);
    bw_cl0.write_bits(0, 5);
    bw_cl0.write_bits(0, 5);
    bw_cl0.write_bits(0, 4);
    bw_cl0.write_bits(0, 12); // all-zero CL lens
    bw_cl0.align_to_byte();
    assert!(ld.deflate_decompress(&bw_cl0.buf, &mut [0u8; 64]).is_err());

    let mut bw_clo = BitWriter::new();
    bw_clo.write_bits(0b101, 3);
    bw_clo.write_bits(0, 5);
    bw_clo.write_bits(0, 5);
    bw_clo.write_bits(0, 4);
    bw_clo.write_bits(1, 3);
    bw_clo.write_bits(1, 3);
    bw_clo.write_bits(1, 3); // oversubscribed 3x len=1
    bw_clo.write_bits(0, 3);
    bw_clo.align_to_byte();
    assert!(ld.deflate_decompress(&bw_clo.buf, &mut [0u8; 64]).is_err());

    // Missing EOB (`ll[256] == 0`), incomplete litlen, oversubscribed litlen, single-code EOB + zero dist.
    let no_eob = build_dynamic_raw_with_trees(
        &vec![1u8; 257]
            .into_iter()
            .enumerate()
            .map(|(i, _)| u8::from(i == 0))
            .collect::<Vec<_>>(),
        &[1u8],
        |_, _, _| {},
    );
    assert!(ld.deflate_decompress(&no_eob, &mut [0u8; 64]).is_err());
    let mut inc_ll = vec![0u8; 257];
    inc_ll[256] = 2; // incomplete (`left > 0`)
    assert!(
        ld.deflate_decompress(
            &build_dynamic_raw_with_trees(&inc_ll, &[1u8], |_, _, _| {}),
            &mut [0u8; 64]
        )
        .is_err()
    );
    let mut ov_ll = vec![0u8; 257];
    ov_ll[0] = 1;
    ov_ll[1] = 1;
    ov_ll[256] = 1; // oversubscribed
    assert!(
        ld.deflate_decompress(
            &build_dynamic_raw_with_trees(&ov_ll, &[1u8], |_, _, _| {}),
            &mut [0u8; 64]
        )
        .is_err()
    );
    let mut eob_only = vec![0u8; 257];
    eob_only[256] = 1;
    let eob_only_raw = build_dynamic_raw_with_trees(&eob_only, &[0u8], |bw, ll_c, _| {
        bw.write_bits(u32::from(ll_c[256]), 1);
    });
    assert_eq!(
        ld.deflate_decompress(&eob_only_raw, &mut [0u8; 64])
            .unwrap(),
        0
    );
    let mut dist_inv_s = vec![0u8; 32];
    dist_inv_s[30] = 1;
    let bad_dsym_only = build_dynamic_raw_with_trees(&eob_only, &dist_inv_s, |bw, ll_c, _| {
        bw.write_bits(u32::from(ll_c[256]), 1);
    });
    assert_eq!(
        ld.deflate_decompress(&bad_dsym_only, &mut [0u8; 64])
            .unwrap(),
        0
    );

    // Truncated RLE extra bits (`16`, `17`, `18`) with `bits < needed` and `in_pos < input.len()` (`4084, 4118, 4139`).
    let mut cl_rle = [0u8; 19];
    cl_rle[0] = 2;
    cl_rle[18] = 2;
    cl_rle[8] = 2;
    cl_rle[7] = 3;
    cl_rle[6] = 4;
    cl_rle[17] = 5;
    cl_rle[16] = 6;
    cl_rle[9] = 6;
    let mut cl_rle_codes = [0u16; 19];
    build_canonical_codes(&cl_rle, &mut cl_rle_codes);
    for (rle_sym, rle_bits) in [(16usize, 6u8), (17, 5), (18, 2)] {
        let mut bw_rle = BitWriter::new();
        bw_rle.write_bits(0b101, 3);
        bw_rle.write_bits(0, 5);
        bw_rle.write_bits(0, 5);
        bw_rle.write_bits(7 - 4, 4); // hclen = 7 (`CL_ORDER[0..7]` ends at `9`)
        for &c_idx in &CL_ORDER[..7] {
            bw_rle.write_bits(u32::from(cl_rle[c_idx]), 3);
        }
        // `38` header bits + `3` bits (`sym 7`) = `41` (`bits == 7` remaining in byte 5!).
        bw_rle.write_bits(u32::from(cl_rle_codes[7]), 3);
        bw_rle.write_bits(u32::from(cl_rle_codes[rle_sym]), rle_bits);
        bw_rle.align_to_byte();
        // Keep `len == 7 < 8` so the 8-byte bulk load cannot fire and RLE extra-bit refill reads byte 6.
        bw_rle.buf.push(0);
        assert!(ld.deflate_decompress(&bw_rle.buf, &mut [0u8; 64]).is_err());
    }

    // `zlib_decompress_exact` & `gzip_decompress_exact` bad trailer checks.
    let mut c6 = LibdeflateCompressor::new(6).unwrap();
    let mut bad_zl = c6.zlib_compress_to_vec(b"exact trailer");
    *bad_zl.last_mut().unwrap() ^= 0xFF;
    assert!(ld.zlib_decompress_exact(&bad_zl, &mut [0u8; 13]).is_err());
    let valid_gz = c6.gzip_compress_to_vec(b"exact trailer");
    let mut bad_gz_crc = valid_gz.clone();
    bad_gz_crc[valid_gz.len() - 6] ^= 0xFF;
    assert!(
        ld.gzip_decompress_exact(&bad_gz_crc, &mut [0u8; 13])
            .is_err()
    );
    let mut bad_gz_isize = valid_gz;
    *bad_gz_isize.last_mut().unwrap() ^= 0xFF;
    assert!(
        ld.gzip_decompress_exact(&bad_gz_isize, &mut [0u8; 13])
            .is_err()
    );

    // 6. Block splitting (`emit_split_blocks`, `chunk_l1_divergence`, `fast_entropy_q4`, `fast_entropy_q4_merged`, `log2_q4`),
    // `tokenize_lazy_hc::<false>` + `tokenize_lazy_hc_tail` rebase, and L12 BT splice.
    // Heterogeneous 65_536-byte input with 64 distinct bytes per half (`distinct >= 64` -> `min_len = 3`),
    // 16_384 dense 3-byte-match + 1-literal groups (`nseqs > 10_240` & `div > 480`).
    let mut split_64k = Vec::with_capacity(65_536);
    let mut xs = 0xCAFE_1234u32;
    for half in 0..2 {
        let base = if half == 0 { 0x00u8 } else { 0xC0u8 };
        for g in 0usize..8192 {
            xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            split_64k.push(base + ((g & 63) as u8));
            split_64k.push(base + (((g + 1) & 63) as u8));
            split_64k.push(base + (((g + 2) & 63) as u8));
            split_64k.push(base + (((xs >> 24) as u8) & 0x3F));
        }
    }
    let mut comp6 = LibdeflateCompressor::new(6).unwrap();
    let c6_split = comp6.deflate_compress_to_vec(&split_64k);
    assert_eq!(
        comp6.deflate_compress(&split_64k, &mut vec![0u8; c6_split.len() / 2]),
        Err(DeflateError::OutputBufferTooSmall)
    );
    let mut out_s64 = vec![0u8; split_64k.len()];
    assert_eq!(
        ld.deflate_decompress(&c6_split, &mut out_s64).unwrap(),
        split_64k.len()
    );
    assert_eq!(out_s64, split_64k);

    // L1 `FAST_SKIP=false` (`split_64k` has `min_len=3`) + L2 `< 512` & `1025` odd length.
    assert_eq!(
        ld.deflate_decompress(
            &LibdeflateCompressor::new(1)
                .unwrap()
                .deflate_compress_to_vec(&split_64k),
            &mut out_s64
        )
        .unwrap(),
        split_64k.len()
    );
    let mut comp2 = LibdeflateCompressor::new(2).unwrap();
    let c2_s = comp2.deflate_compress_to_vec(&split_64k[..100]);
    assert_eq!(ld.deflate_decompress(&c2_s, &mut [0u8; 100]).unwrap(), 100);
    let c2_odd = comp2.deflate_compress_to_vec(&split_64k[..1025]);
    assert_eq!(
        ld.deflate_decompress(&c2_odd, &mut vec![0u8; 1025])
            .unwrap(),
        1025
    );

    // `NearOptBt` L10 multi-segment (`290_000` < `OPT_CHUNK_SIZE = 300_000`, `> 24_576` seqs -> `emit_split_blocks` at `2489`).
    let mut big_bt = Vec::with_capacity(290_000);
    for seg_i in 0usize..3 {
        let base = match seg_i {
            0 => 0x00u8,
            1 => 0x60u8,
            _ => 0xC0u8,
        };
        let groups = 24_000usize;
        for g in 0usize..groups {
            xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            big_bt.push(base + ((g & 31) as u8));
            big_bt.push(base + (((g + 1) & 31) as u8));
            big_bt.push(base + (((g + 2) & 31) as u8));
            big_bt.push(base + (((xs >> 24) as u8) & 0x3F));
        }
    }
    let mut comp10 = LibdeflateCompressor::new(10).unwrap();
    let c10_split = comp10.deflate_compress_to_vec(&big_bt);
    let mut out_bt = vec![0u8; big_bt.len()];
    assert_eq!(
        ld.deflate_decompress(&c10_split, &mut out_bt).unwrap(),
        big_bt.len()
    );
    assert_eq!(out_bt, big_bt);

    // L6 `emit_split_blocks` hitting both `prev` tail-merge (`< 16_384` tail), block merge, and `segments.swap` (`keep != next_idx`).
    let mut split6_all = Vec::with_capacity(62_000);
    for k in 0..9_000usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let idx = (k & 31) as u8;
        let sep = 32u8 + (((xs >> 24) as u8) & 31);
        split6_all.push(idx);
        split6_all.push(32u8 + (idx.wrapping_mul(3).wrapping_add(1) & 31));
        split6_all.push(idx.wrapping_mul(7).wrapping_add(5) & 31);
        split6_all.push(sep);
    }
    for k in 0..6_500usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let idx = (k & 31) as u8;
        let sep = 224u8 + (((xs >> 24) as u8) & 31);
        split6_all.push(192u8 + idx);
        split6_all.push(224u8 + (idx.wrapping_mul(3).wrapping_add(1) & 31));
        split6_all.push(192u8 + (idx.wrapping_mul(7).wrapping_add(5) & 31));
        split6_all.push(sep);
    }
    let c6_seg = comp6.deflate_compress_to_vec(&split6_all);
    let mut out_s6_seg = vec![0u8; split6_all.len()];
    assert_eq!(
        ld.deflate_decompress(&c6_seg, &mut out_s6_seg).unwrap(),
        split6_all.len()
    );
    assert_eq!(out_s6_seg, split6_all);

    // `emit_sequences_slow` with matches + overflow at tight capacity boundaries (literal loop, match loop, & EOB flush).
    let slow_match_data: Vec<u8> = (0..16_384usize)
        .map(|i| ((i % 29) as u8).wrapping_add(if i < 8192 { 1 } else { 3 }))
        .collect();
    let exact_slow = comp6.deflate_compress_to_vec(&slow_match_data);
    for slack in 0usize..=10 {
        let mut exact_buf = vec![0u8; exact_slow.len() + slack];
        let n = comp6
            .deflate_compress(&slow_match_data, &mut exact_buf)
            .unwrap();
        assert_eq!(n, exact_slow.len());
    }
    for cut in [1usize, 2, 4, 8, 16]
        .into_iter()
        .chain(exact_slow.len().saturating_sub(12)..exact_slow.len())
    {
        let mut short_buf = vec![0u8; cut];
        assert_eq!(
            comp6.deflate_compress(&slow_match_data, &mut short_buf),
            Err(DeflateError::OutputBufferTooSmall)
        );
    }
    let rle_tight = vec![b'A'; 400];
    let exact_rle = comp6.deflate_compress_to_vec(&rle_tight);
    for cut in 1..exact_rle.len() {
        let mut sb = vec![0u8; cut];
        assert_eq!(
            comp6.deflate_compress(&rle_tight, &mut sb),
            Err(DeflateError::OutputBufferTooSmall)
        );
    }
    let mixed_lits: Vec<u8> = (0..400usize)
        .map(|i| {
            xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i < 200 {
                (xs >> 24) as u8
            } else {
                b'A' + ((i % 5) as u8)
            }
        })
        .collect();
    let exact_mix = comp6.deflate_compress_to_vec(&mixed_lits);
    for cut in [
        1usize,
        exact_mix.len() / 2,
        exact_mix.len().saturating_sub(8),
        exact_mix.len().saturating_sub(3),
        exact_mix.len().saturating_sub(2),
        exact_mix.len().saturating_sub(1),
    ] {
        let mut sb = vec![0u8; cut];
        assert_eq!(
            comp6.deflate_compress(&mixed_lits, &mut sb),
            Err(DeflateError::OutputBufferTooSmall)
        );
    }

    // `tokenize_lazy_hc_tail` rebase (`next_pos >= REBASE_STEP` entering tail) and `have_prev` (`lazy_wins` & `!lazy_wins`).
    // 1) Rebase on tail entry (`len = 32_261`, 5-byte match at `32_254..32_259` -> `pos = 32_259 >= REBASE_STEP`).
    let mut tail_rebase = vec![0x20u8; 32_261];
    for (i, b) in tail_rebase[..32_250].iter_mut().enumerate() {
        *b = ((i * 17) & 0x3F) as u8;
    }
    let m5 = *<&[u8; 5]>::try_from(&tail_rebase[32_000..32_005]).unwrap();
    tail_rebase[32_254..32_259].copy_from_slice(&m5);
    let mut comp8 = LibdeflateCompressor::new(8).unwrap();
    let c8_rb = comp8.deflate_compress_to_vec(&tail_rebase);
    let mut rt_rb = vec![0u8; tail_rebase.len()];
    assert_eq!(
        ld.deflate_decompress(&c8_rb, &mut rt_rb).unwrap(),
        tail_rebase.len()
    );
    assert_eq!(rt_rb, tail_rebase);

    // 2) `have_prev` entering `tokenize_lazy_hc_tail` (match at `pos = hash_limit - 1` defers, then tail hits `!lazy_wins` + `lazy_wins`).
    // Use local (< 8192) distance inside `split_64k[..32_266]` at L6..L9:
    let mut tail_prev = split_64k[..32_266].to_vec();
    let local_far_m3 = [tail_prev[25_000], tail_prev[25_001], tail_prev[25_002]];
    // Force `hash_limit - 1` (`32_262`) to start a len-3 far match deferred into tail (`pos = 32_263`, `limit = 3`),
    // while `32_263` finds NO match (`!lazy_wins`).
    tail_prev[32_255..32_262].copy_from_slice(&[0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7]);
    tail_prev[32_262..32_265].copy_from_slice(&local_far_m3);
    tail_prev[32_265] = 0xEE;
    for lvl in [6, 7, 8, 9] {
        let mut c = LibdeflateCompressor::new(lvl).unwrap();
        let cz = c.deflate_compress_to_vec(&tail_prev);
        let mut rt = vec![0u8; tail_prev.len()];
        assert_eq!(
            ld.deflate_decompress(&cz, &mut rt).unwrap(),
            tail_prev.len()
        );
        assert_eq!(rt, tail_prev);
    }
    // Second tail: `len - 4` (`hash_limit - 1`) finds far len-3 (`dist > 2048`), `len - 3` (`pos = hash_limit`) finds closer len-3 (`dist <= 64`, `leading_zeros` diff > 2 -> `lazy_wins`!).
    let mut tail_win = split_64k[..32_267].to_vec();
    for b in &mut tail_win[..32_255] {
        if *b >= 0xF0 {
            *b &= 0x7F;
        }
    }
    tail_win[25_097..25_105].copy_from_slice(&[0xC1, 0xC2, 0xC3, 0xFA, 0xFB, 0xFC, 0xC4, 0xC5]);
    tail_win[32_218..32_225].copy_from_slice(&[0xE1, 0xE2, 0xFB, 0xFC, 0xFD, 0xE3, 0xE4]);
    tail_win[32_255..32_263].copy_from_slice(&[0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8]);
    tail_win[32_263] = 0xFA;
    tail_win[32_264] = 0xFB;
    tail_win[32_265] = 0xFC;
    tail_win[32_266] = 0xFD;
    let mut comp9 = LibdeflateCompressor::new(9).unwrap();
    let c9_tw = comp9.deflate_compress_to_vec(&tail_win);
    let mut rt_tw = vec![0u8; tail_win.len()];
    assert_eq!(
        ld.deflate_decompress(&c9_tw, &mut rt_tw).unwrap(),
        tail_win.len()
    );
    assert_eq!(rt_tw, tail_win);
    // Also small `< 32 B` match+tail with literals before match in `tokenize_lazy_hc_tail` (`2930-2932`).
    let small_tail = b"XYZXYZ_UNIQUE_12_34_ABCD__ABCD_QWE_QWE_9";
    let c9_st = comp9.deflate_compress_to_vec(small_tail);
    let mut rt_st = vec![0u8; small_tail.len()];
    assert_eq!(
        ld.deflate_decompress(&c9_st, &mut rt_st).unwrap(),
        small_tail.len()
    );
    assert_eq!(rt_st, small_tail);

    // `DecodeTable::build` sym `286` (`huffman.rs:487`), `inflate.rs` subtable length (`1063-1067`), and `1018` `break 'fast`.
    let mut ll_286 = vec![0u8; 288];
    ll_286[256] = 1;
    ll_286[286] = 2;
    ll_286[287] = 2;
    let mut dt_286 = DecodeTable::<9, 800>::new();
    dt_286.build(&ll_286, TableKind::LitLen).unwrap();

    let mut ll_sub = vec![0u8; 286];
    ll_sub[b'A' as usize] = 1; // 1/2
    ll_sub[256] = 2; // 1/4
    for s in 0..7usize {
        ll_sub[100 + s] = 5; // 7/32
    }
    ll_sub[107] = 6; // 1/64
    ll_sub[108] = 7; // 1/128
    ll_sub[109] = 8; // 1/256
    ll_sub[110] = 9; // 1/512
    ll_sub[111] = 10; // 1/1024
    ll_sub[112] = 11; // 1/2048
    ll_sub[270] = 12; // 1/4096 (len 23..26, lextra=2, in >11-bit subtable!)
    ll_sub[113] = 12; // 1/4096

    // 1) Valid stream decoding 350 'A's + subtable match sym 270 (lextra=2) + EOB (hits `inflate.rs:1063-1067`).
    let sub_match_stream = build_dynamic_raw_with_trees(&ll_sub, &[1u8], |bw, ll_c, d_c| {
        for _ in 0..350 {
            bw.write_bits(u32::from(ll_c[b'A' as usize]), 1);
        }
        bw.write_bits(u32::from(ll_c[270]), 12);
        bw.write_bits(2, 2); // len 25
        bw.write_bits(u32::from(d_c[0]), 1); // dist 1
        for _ in 0..360 {
            bw.write_bits(u32::from(ll_c[b'A' as usize]), 1);
        }
        bw.write_bits(u32::from(ll_c[256]), 2);
    });
    let mut dec_sub = ZlibDecoder::new_raw().unwrap();
    let rt_sub = dec_sub.decompress_to_vec(&sub_match_stream).unwrap();
    assert_eq!(rt_sub.len(), 735);
    assert_eq!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&sub_match_stream, &mut vec![0u8; 20_000])
            .unwrap()
            .produced,
        735
    );
    assert_eq!(
        ld.deflate_decompress(&sub_match_stream, &mut [0u8; 800])
            .unwrap(),
        735
    );

    // 2) Hit `inflate.rs:1018` (`bits < 48` then `input.get(ip..ip+8)` returns `None` inside `decode_fast` >16KiB buffer):
    // 11-bit literal + EOB at tight trailing `< 8` bytes after refill.
    let mut ll_9 = vec![0u8; 272];
    ll_9[..240].fill(8);
    ll_9[240..272].fill(9);
    let lit9_raw = build_dynamic_raw_with_trees(&ll_9, &[1u8], |bw, ll_c, _| {
        bw.write_bits(u32::from(ll_c[241]), 9);
        bw.write_bits(u32::from(ll_c[256]), 9);
    });
    assert_eq!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress(&lit9_raw, &mut vec![0u8; 20_000])
            .unwrap()
            .produced,
        1
    );
    // Also hit `decode_fast` with 11-bit literal followed by EOB where remaining bytes drop `< 8` after the refill.
    let mut ll_11_full = vec![0u8; 272];
    ll_11_full[b'A' as usize] = 1; // 1/2
    for i in 0..7usize {
        ll_11_full[100 + i] = 4; // 7/16
    }
    for i in 0..7usize {
        ll_11_full[110 + i] = 7; // 7/128
    }
    ll_11_full[117] = 8; // 1/256
    ll_11_full[118] = 9; // 1/512
    ll_11_full[119] = 10; // 1/1024
    ll_11_full[120] = 11; // 1/2048
    ll_11_full[256] = 11; // EOB = 11-bit
    let mut big_out_11 = vec![0u8; 20_000];
    for pad_bits in 0..=8usize {
        let lit11_raw = build_dynamic_raw_with_trees(&ll_11_full, &[1u8], |bw, ll_c, _| {
            for _ in 0..(48 + pad_bits) {
                bw.write_bits(u32::from(ll_c[b'A' as usize]), 1);
            }
            bw.write_bits(u32::from(ll_c[120]), 11);
            bw.write_bits(u32::from(ll_c[256]), 11);
        });
        assert_eq!(
            ZlibDecoder::new_raw()
                .unwrap()
                .decompress(&lit11_raw, &mut big_out_11)
                .unwrap()
                .produced,
            49 + pad_bits
        );
    }

    // 3) Hit `inflate.rs:185, 186, 627, 721, 816`: oversubscribed CodeLen / LitLen / Dist dynamic trees and `max_output_bytes` after `decode_fast`.
    let mut bw_cl_bad = BitWriter::new();
    bw_cl_bad.write_bits(0b101, 3);
    bw_cl_bad.write_bits(0, 5);
    bw_cl_bad.write_bits(0, 5);
    bw_cl_bad.write_bits(0, 4); // hclen = 4
    for _ in 0..4 {
        bw_cl_bad.write_bits(1, 3); // 4 codes of len 1 -> oversubscribed CodeLen!
    }
    bw_cl_bad.align_to_byte();
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress_to_vec(&bw_cl_bad.buf)
            .is_err()
    );
    let mut ll_oversub = vec![1u8; 257];
    let bad_ll_stream = build_dynamic_raw_with_trees(&ll_oversub, &[1u8], |_, _, _| {});
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress_to_vec(&bad_ll_stream)
            .is_err()
    );
    ll_oversub.fill(0);
    ll_oversub[256] = 1;
    let bad_d_stream = build_dynamic_raw_with_trees(&ll_oversub, &[1u8, 1, 1], |_, _, _| {});
    assert!(
        ZlibDecoder::new_raw()
            .unwrap()
            .decompress_to_vec(&bad_d_stream)
            .is_err()
    );
    let big_exact = comp6.deflate_compress_to_vec(&vec![b'Z'; 25_000]);
    let mut lim_dec = ZlibDecoder::new_raw().unwrap();
    lim_dec.set_max_output_bytes(Some(1_000));
    assert!(matches!(
        lim_dec.decompress(&big_exact, &mut vec![0u8; 25_000]),
        Err(DeflateError::OutputLimitExceeded { .. })
    ));
    let mut bw_fixed = BitWriter::new();
    bw_fixed.write_bits(0b011, 3);
    for _ in 0..17_000 {
        bw_fixed.write_bits(0b0111_0010u32.reverse_bits() >> 24, 8);
    }
    bw_fixed.write_bits(0, 7);
    bw_fixed.align_to_byte();
    let mut lim_dec2 = ZlibDecoder::new_raw().unwrap();
    lim_dec2.set_max_output_bytes(Some(16_500));
    assert!(matches!(
        lim_dec2.decompress(&bw_fixed.buf, &mut vec![0u8; 20_000]),
        Err(DeflateError::OutputLimitExceeded { .. })
    ));

    // 4) Hit `libdeflate.rs:3049` (`prev_dist <= 128 && best_dist > prev_dist << 5`) & near-EOF RLE 16/17/18 (`ensure_hdr_bits`).
    let mut p3049 = vec![0xAAu8; 9_000];
    for (i, b) in p3049.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    // 5-byte match at dist 4200 starting at pos 8101, overlapping a 4-byte match at dist 8 starting at pos 8100.
    let far5 = [0x11u8, 0x22, 0x33, 0x44, 0x55];
    p3049[3900..3905].copy_from_slice(&far5);
    p3049[8092..8096].copy_from_slice(&[0x77, far5[0], far5[1], far5[2]]);
    p3049[8100..8106].copy_from_slice(&[0x77, far5[0], far5[1], far5[2], far5[3], far5[4]]);
    let c9_3049 = comp9.deflate_compress_to_vec(&p3049);
    let mut rt_3049 = vec![0u8; p3049.len()];
    assert_eq!(
        ld.deflate_decompress(&c9_3049, &mut rt_3049).unwrap(),
        p3049.len()
    );
    assert_eq!(rt_3049, p3049);

    // `tokenize_lazy_hc::<false>` + `tokenize_lazy_hc_tail` rebase & `have_prev` lazy defer/emit.
    let mut u16_like = Vec::with_capacity(32_268);
    for i in 0..16_134usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let even = (i % 4) as u8;
        let odd = if i < 2000 {
            ((i * 13) & 0x7F) as u8 | 0x80
        } else {
            0x80 + ((i % 7) as u8)
        };
        u16_like.push(even);
        u16_like.push(odd);
    }
    // At tail (`32_256..32_268`), place a 3-byte match at `pos=32_259` followed by mismatch & 3-byte match.
    u16_like[32_254..32_259].copy_from_slice(&[0xFA, 0xFB, 0xFC, 0xFD, 0xFE]);
    let m3: [u8; 3] = [u16_like[100], u16_like[101], u16_like[102]];
    u16_like[32_259..32_262].copy_from_slice(&m3);
    u16_like[32_262..32_265].copy_from_slice(&[0xF1, 0xF2, 0xF3]);
    u16_like[32_265..32_268].copy_from_slice(&m3);
    for lvl in [7, 8, 9] {
        let mut cl = LibdeflateCompressor::new(lvl).unwrap();
        let cz = cl.zlib_compress_to_vec(&u16_like);
        let mut rt = vec![0u8; u16_like.len()];
        assert_eq!(ld.zlib_decompress(&cz, &mut rt).unwrap(), u16_like.len());
        assert_eq!(rt, u16_like);
    }
    // Also hit `allow_len3 == true` in `tokenize_lazy_hc_tail` (`split_64k[..32_266]` at L6!).
    let mut t6 = split_64k[..32_266].to_vec();
    let t6_m3 = [t6[200], t6[201], t6[202]];
    t6[32_254..32_259].copy_from_slice(&[0x91, 0x92, 0x93, 0x94, 0x95]);
    t6[32_259..32_262].copy_from_slice(&t6_m3);
    t6[32_262..32_266].copy_from_slice(&[t6_m3[0], t6_m3[1], t6_m3[2], 0x96]);
    let c6_t = comp6.deflate_compress_to_vec(&t6);
    let mut rt_t6 = vec![0u8; t6.len()];
    assert_eq!(ld.deflate_decompress(&c6_t, &mut rt_t6).unwrap(), t6.len());
    assert_eq!(rt_t6, t6);

    // L12 `max_l` BT splice (`100` overlapping copies of a 258-byte block ending identically).
    let mut splice_in = Vec::with_capacity(100 * 300);
    for i in 0..100usize {
        splice_in.extend_from_slice(b"BT_SPLICE_HEAD_");
        splice_in.push(b'0' + ((i % 10) as u8));
        splice_in.extend(std::iter::repeat_n(b'X', 260));
    }
    let mut comp12 = LibdeflateCompressor::new(12).unwrap();
    let c12_sp = comp12.deflate_compress_to_vec(&splice_in);
    let mut rt12 = vec![0u8; splice_in.len()];
    assert_eq!(
        ld.deflate_decompress(&c12_sp, &mut rt12).unwrap(),
        splice_in.len()
    );
    assert_eq!(rt12, splice_in);
}

#[test]
fn test_round2_conformance_safety_and_spec() {
    let mut ld = LibdeflateDecompressor::new();

    // 1. `S1-T01-CONF-R2-001` / `SAFE-S1T01-R2-001`: `copy_match_fast` with `2 <= dist <= 7`, `op < period`.
    let rgb_strip = [200u8, 100, 50].repeat(4096);
    let mut periodic_ab = b"ab".repeat(40);
    let mut xs = 0x1357_9BDF_u32;
    for _ in 0..3000 {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        periodic_ab.push((xs >> 24) as u8);
    }
    for payload in [&rgb_strip, &periodic_ab] {
        let z = zlib_compress(payload, 6).unwrap();
        assert_eq!(zlib_decompress(&z).unwrap(), *payload);
        let raw_end = z.len() - 4;
        let mut eng = InflateEngine::new(15).unwrap();
        let mut out_inf = vec![0u8; payload.len()];
        let (cons, prod, done) = eng.decompress(&z[2..raw_end], &mut out_inf).unwrap();
        assert!(done);
        assert_eq!(cons, raw_end - 2);
        assert_eq!(prod, payload.len());
        assert_eq!(out_inf, *payload);
        let mut out_ld = vec![0u8; payload.len()];
        assert_eq!(ld.zlib_decompress(&z, &mut out_ld).unwrap(), payload.len());
        assert_eq!(out_ld, *payload);
    }
    // Crafted dynamic stream with `op = dist < period` (`dist = 2, 3, 7`) + >16 KiB trailing output.
    for dist in [2usize, 3, 7] {
        let mut ll_lens = [0u8; 286];
        ll_lens[b'A' as usize] = 2;
        ll_lens[b'B' as usize] = 3;
        ll_lens[b'C' as usize] = 3;
        ll_lens[256] = 3; // EOB
        ll_lens[283] = 3; // len base 195, 5 extra bits -> +5 = 200
        ll_lens[285] = 2; // len 258, 0 extra bits
        // Kraft sum: 1/4 ('A') + 1/4 (285) + 4*(1/8) = 1 exact!
        let mut d_lens = [0u8; 30];
        d_lens[0] = 1; // dist 1
        d_lens[1] = 2; // dist 2
        d_lens[2] = 3; // dist 3
        d_lens[5] = 3; // dist 7 (base 7, 1 extra = 0)
        // Kraft sum: 1/2 + 1/4 + 1/8 + 1/8 = 1 exact.
        let raw = build_dynamic_raw_with_trees(&ll_lens, &d_lens, |bw, ll_c, d_c| {
            // Write `dist` literals so `op == dist < period`, then a 200-byte match at `dist`.
            for k in 0..dist {
                let sym = if k % 2 == 0 {
                    b'A' as usize
                } else {
                    b'B' as usize
                };
                bw.write_bits(u32::from(ll_c[sym]), ll_lens[sym]);
            }
            bw.write_bits(u32::from(ll_c[283]), ll_lens[283]);
            bw.write_bits(5, 5); // 195 + 5 = 200
            let dsym = match dist {
                2 => 1,
                3 => 2,
                _ => 5,
            };
            bw.write_bits(u32::from(d_c[dsym]), d_lens[dsym]);
            if dsym == 5 {
                bw.write_bits(0, 1);
            }
            // Append >20 KiB so `InflateEngine::inflate_fast` triggers well past the `op < period` match.
            bw.write_bits(u32::from(ll_c[b'C' as usize]), ll_lens[b'C' as usize]);
            for _ in 0..80 {
                bw.write_bits(u32::from(ll_c[285]), ll_lens[285]);
                bw.write_bits(u32::from(d_c[0]), d_lens[0]);
            }
            bw.write_bits(u32::from(ll_c[256]), ll_lens[256]);
        });
        let expected_len = dist + 200 + 1 + 80 * 258;
        let mut expected = Vec::with_capacity(expected_len);
        for k in 0..dist {
            expected.push(if k % 2 == 0 { b'A' } else { b'B' });
        }
        for k in 0..200 {
            expected.push(expected[k]);
        }
        expected.resize(expected_len, b'C');

        let mut eng = InflateEngine::new(15).unwrap();
        let mut out_inf = vec![0u8; expected_len];
        let (_, prod, done) = eng.decompress(&raw, &mut out_inf).unwrap();
        assert!(done);
        assert_eq!(prod, expected_len);
        assert_eq!(out_inf, expected);
        let mut out_ld = vec![0u8; expected_len];
        assert_eq!(
            ld.deflate_decompress(&raw, &mut out_ld).unwrap(),
            expected_len
        );
        assert_eq!(out_ld, expected);
    }

    // 2. `SAFE-S1T01-R2-002`: `emit_sequences_slow` tight-buffer & `deflate_compress_to_vec` across 1..=2000, L0..=12.
    let mut seq_src = vec![0u8; 2000];
    for (i, b) in seq_src.iter_mut().enumerate() {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = if (i % 37) < 20 {
            b'A' + ((i % 7) as u8)
        } else {
            (xs >> 24) as u8
        };
    }
    for level in 0..=12 {
        let mut comp = LibdeflateCompressor::new(level).unwrap();
        let lengths: Vec<usize> = if matches!(level, 1 | 6 | 12) {
            (1..=2000).collect()
        } else {
            let mut v: Vec<usize> = (1..=160).chain((161..=2000).step_by(11)).collect();
            if !v.contains(&2000) {
                v.push(2000);
            }
            v
        };
        for &len in &lengths {
            let slice = &seq_src[..len];
            let exact = comp.deflate_compress_to_vec(slice);
            assert!(!exact.is_empty());
            if exact.len() > 1 {
                let mut too_small = vec![0u8; exact.len() - 1];
                assert_eq!(
                    comp.deflate_compress(slice, &mut too_small),
                    Err(DeflateError::OutputBufferTooSmall),
                    "level={level} len={len}"
                );
            }
            let mut tight = vec![0u8; exact.len()];
            let n_written = comp.deflate_compress(slice, &mut tight).unwrap();
            assert_eq!(n_written, exact.len());
            assert_eq!(tight, exact);
            let dec = deflate_decompress(&exact).unwrap();
            assert_eq!(dec, slice);
            let mut dec_ld = vec![0u8; len];
            assert_eq!(ld.deflate_decompress(&exact, &mut dec_ld).unwrap(), len);
            assert_eq!(dec_ld, slice);
        }
    }

    // 3. `SAFE-S1T01-R2-003` / `SPEC-S1T01-R2-001`: distance sym 30/31 in `d_lut` subtable (len 11..=15) rejected; 28/29 accepted.
    let mut ll_sub = [0u8; 286];
    ll_sub[b'A' as usize] = 1;
    ll_sub[b'B' as usize] = 2;
    ll_sub[256] = 3; // EOB
    ll_sub[257] = 3; // mlen=3, extra=0
    for target_len in 11u8..=15 {
        let tl = usize::from(target_len);
        for sym in [30usize, 31, 28, 29] {
            let mut d_lens = [0u8; 32];
            for (s, slot) in d_lens[..(tl - 1)].iter_mut().enumerate() {
                *slot = (s + 1) as u8;
            }
            d_lens[tl - 1] = target_len;
            d_lens[sym] = target_len;
            let raw = build_dynamic_raw_with_trees(&ll_sub, &d_lens, |bw, ll_c, d_c| {
                // Prefix >= 32768 bytes for valid 28/29 check, >= 64 bytes for 30/31; trailing > 400 bytes keeps `rem.len() >= 24 && op <= out_safe` so fastloop hits `d_lut` subtable.
                let prefix_count = if sym >= 30 { 128 } else { 32_768 };
                for k in 0..prefix_count {
                    let lit = if (k & 1) == 0 { b'A' } else { b'B' } as usize;
                    bw.write_bits(u32::from(ll_c[lit]), ll_sub[lit]);
                }
                bw.write_bits(u32::from(ll_c[257]), ll_sub[257]);
                bw.write_bits(u32::from(d_c[sym]), target_len);
                if sym < 30 {
                    bw.write_bits(0, 13); // extra bits for dist sym 28/29 -> 16385 / 24577
                } else {
                    bw.write_bits(0, 14);
                }
                for k in 0..400 {
                    let lit = if (k & 1) == 0 { b'A' } else { b'B' } as usize;
                    bw.write_bits(u32::from(ll_c[lit]), ll_sub[lit]);
                }
                bw.write_bits(u32::from(ll_c[256]), ll_sub[256]);
            });
            if sym >= 30 {
                let mut out = vec![0u8; 4096];
                assert!(matches!(
                    ld.deflate_decompress(&raw, &mut out),
                    Err(DeflateError::CorruptStream(_))
                ));
                let mut eng = InflateEngine::new(15).unwrap();
                assert!(matches!(
                    eng.decompress(&raw, &mut out),
                    Err(DeflateError::CorruptStream(_))
                ));
            } else {
                let expected_total = 32_768 + 3 + 400;
                let mut out_ld = vec![0u8; expected_total];
                let n = ld.deflate_decompress(&raw, &mut out_ld).unwrap();
                assert_eq!(n, expected_total);
                let mut out_inf = vec![0u8; expected_total];
                let mut eng = InflateEngine::new(15).unwrap();
                let (_, prod, done) = eng.decompress(&raw, &mut out_inf).unwrap();
                assert!(done);
                assert_eq!(prod, expected_total);
                assert_eq!(out_ld, out_inf);
            }
        }
    }

    // 4. `S1-T01-CONF-R2-002`: `set_dictionary(&[])` leaves FDICT=0; L0 `compress_bound` with `wbits < 15`.
    let mut enc_ed = ZlibEncoder::new(6).unwrap();
    let empty_dict_id = enc_ed.set_dictionary(&[]).unwrap();
    assert_eq!(empty_dict_id, 1);
    let mut out_ed = [0u8; 64];
    let p_ed = enc_ed
        .compress(b"empty-dict-check", &mut out_ed, Flush::Finish)
        .unwrap();
    assert_eq!(p_ed.status, StreamStatus::StreamEnd);
    assert_eq!(
        out_ed[1] & 0x20,
        0,
        "FDICT must remain unset for empty dictionary"
    );
    assert_eq!(
        zlib_decompress(&out_ed[..p_ed.produced]).unwrap(),
        b"empty-dict-check"
    );
    assert_eq!(
        ZlibDecoder::new()
            .decompress_to_vec(&out_ed[..p_ed.produced])
            .unwrap(),
        b"empty-dict-check"
    );

    let mut rand_20k = vec![0u8; 20_000];
    for b in &mut rand_20k {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (xs >> 24) as u8;
    }
    for wb in 9u8..=15 {
        for len in [2432usize, 2445, 17_917, 17_935] {
            let mut enc0 =
                ZlibEncoder::with_options(0, WrapperFormat::Zlib, wb, Strategy::Default).unwrap();
            let bound = enc0.compress_bound(len);
            let mut out = vec![0u8; bound];
            let p = enc0
                .compress(&rand_20k[..len], &mut out, Flush::Finish)
                .unwrap();
            assert_eq!(p.status, StreamStatus::StreamEnd, "wb={wb} len={len}");
            assert_eq!(p.consumed, len);
            assert!(
                p.produced <= bound,
                "wb={wb} len={len}: {} > {bound}",
                p.produced
            );
            assert_eq!(
                zlib_decompress(&out[..p.produced]).unwrap(),
                rand_20k[..len]
            );
        }
    }

    // 5. Coverage for `ZlibEncoder` L0 exact block limit (`65_535`), L1/L6 incompressible shortcut + anchor match,
    // and `LibdeflateCompressor` L6 heterogeneous multi-segment `chunk_l1_divergence` block splitting.
    let mut rand_48k = vec![0u8; 65_535];
    for b in &mut rand_48k {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = ((xs >> 24) ^ (xs >> 16)) as u8;
    }
    let enc0_exact = zlib_compress(&rand_48k, 0).unwrap();
    assert_eq!(zlib_decompress(&enc0_exact).unwrap(), rand_48k);
    for lvl in [1i32, 6] {
        let mut enc_inc = ZlibEncoder::new(lvl).unwrap();
        let out_inc = enc_inc.compress_to_vec(&rand_48k[..48_000]).unwrap();
        assert_eq!(zlib_decompress(&out_inc).unwrap(), rand_48k[..48_000]);

        let mut anchored = rand_48k[..48_000].to_vec();
        let anchor_off = 24_000usize;
        anchored.copy_within(0..12, anchor_off);
        let mut enc_anch = ZlibEncoder::new(lvl).unwrap();
        let out_anch = enc_anch.compress_to_vec(&anchored).unwrap();
        assert_eq!(zlib_decompress(&out_anch).unwrap(), anchored);
    }

    // High-sequence-density (>10,240 seqs / 65 KiB chunk) heterogeneous multi-regime input
    // triggering `chunk_l1_divergence > 480`, `LazyHc` `emit_split_blocks`, segment merge/keep, `GreedyHc` L4/L5,
    // `tokenize_lazy_hc_tail`, `dom_byte` filtering, and every `emit_sequences_slow` / `gzip_compress` overflow offset.
    let mut split_src = Vec::with_capacity(65_536 + 38_000);
    // Regime 1 (0..32_768): 3-byte trigram in `0..8` + 1 distinct nibble in `8..16` -> `nseqs ~ 8,192`.
    for i in 0..8192usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let a = (i & 7) as u8;
        let b = ((i >> 3) & 7) as u8;
        let c = ((i >> 6) & 7) as u8;
        split_src.extend_from_slice(&[a, b, c, 8 + ((xs >> 28) as u8 & 7)]);
    }
    // Regime 2 (32_768..65_536): 3-byte trigram in `0xF0..0xF7` + 1 nibble in `0xF8..0xFF` -> `nseqs > 10,240` + L1=2048!
    for i in 0..8192usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let a = 0xF0 + (i & 7) as u8;
        let b = 0xF0 + ((i >> 3) & 7) as u8;
        let c = 0xF0 + ((i >> 6) & 7) as u8;
        split_src.extend_from_slice(&[a, b, c, 0xF8 + ((xs >> 28) as u8 & 7)]);
    }
    // Regime 3 (65_536..103_536): second chunk with short tail segment (< min_block_bytes) + incompressible subslice.
    for i in 0..8192usize {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        split_src.extend_from_slice(&[
            0x40 + (i & 7) as u8,
            0x40 + ((i >> 3) & 7) as u8,
            0x40 + ((i >> 6) & 7) as u8,
            0x48 + ((xs >> 28) as u8 & 7),
        ]);
    }
    split_src.extend_from_slice(&rand_48k[..5_000]);
    for lvl in [4i32, 5, 6, 8, 9] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let z = comp.zlib_compress_to_vec(&split_src);
        let mut dec = vec![0u8; split_src.len()];
        assert_eq!(ld.zlib_decompress(&z, &mut dec).unwrap(), split_src.len());
        assert_eq!(dec, split_src);
    }

    // `emit_sequences_slow` and `gzip_compress` byte-by-byte tight-buffer overflow paths + `LazyHc` tail/dom_byte.
    let slow_src = &split_src[..1_600];
    let mut c6 = LibdeflateCompressor::new(6).unwrap();
    let d_full = c6.deflate_compress_to_vec(slow_src);
    for cap in 0..d_full.len() {
        let mut small = vec![0u8; cap];
        assert_eq!(
            c6.deflate_compress(slow_src, &mut small),
            Err(DeflateError::OutputBufferTooSmall)
        );
    }
    let g_full = c6.gzip_compress_to_vec(slow_src);
    for cap in [0usize, 1, 5, 10, g_full.len() - 1] {
        let mut small = vec![0u8; cap];
        assert_eq!(
            c6.gzip_compress(slow_src, &mut small),
            Err(DeflateError::OutputBufferTooSmall)
        );
    }
    let mut gz_out = vec![0u8; g_full.len()];
    assert_eq!(
        c6.gzip_compress(slow_src, &mut gz_out).unwrap(),
        g_full.len()
    );
    assert_eq!(gz_out, g_full);

    // `dom_byte` filtering, `use_full_ht3` (`emit_dist == 1, emit_mlen > 6`), and `tokenize_lazy_hc_tail` (`<= 8` bytes).
    let mut dom_buf = vec![0xAAu8; 16_384];
    for i in (0..16_384).step_by(31) {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        dom_buf[i] = (xs >> 24) as u8;
    }
    dom_buf[2000..2006].copy_from_slice(b"XYZQRS");
    dom_buf[4000..4006].copy_from_slice(b"XYZQRS");
    for d in 0..10usize {
        dom_buf[6000 + d] = b'M' + (d as u8);
        dom_buf[6100 + d] = b'M' + (d as u8);
    }
    dom_buf[6100 + 4] = b'Z';
    let mut c9 = LibdeflateCompressor::new(9).unwrap();
    for trim in 0..=10usize {
        let sub = &dom_buf[..dom_buf.len() - trim];
        let c = c9.deflate_compress_to_vec(sub);
        let mut d = vec![0u8; sub.len()];
        assert_eq!(ld.deflate_decompress(&c, &mut d).unwrap(), sub.len());
        assert_eq!(d, sub);
    }
}

#[test]
fn test_coverage_round2_libdeflate_paths() {
    use deflate_rs::huffman::{DIST_EXTRA, LENGTH_EXTRA};

    struct Bw {
        buf: Vec<u8>,
        bb: u64,
        b: u8,
    }
    impl Bw {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                bb: 0,
                b: 0,
            }
        }
        fn push(&mut self, val: u32, len: u8) {
            self.bb |= u64::from(val) << self.b;
            self.b += len;
            while self.b >= 8 {
                self.buf.push(self.bb as u8);
                self.bb >>= 8;
                self.b -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.b > 0 {
                self.buf.push(self.bb as u8);
            }
            self.buf
        }
    }

    fn build_dyn_raw(
        ll_lens: &[u8],
        d_lens: &[u8],
        emit: impl FnOnce(&mut Bw, &[u16], &[u16]),
    ) -> Vec<u8> {
        let cl_lens: [u8; 19] = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5];
        let mut cl_c = [0u16; 19];
        build_canonical_codes(&cl_lens, &mut cl_c);
        let mut lc = vec![0u16; ll_lens.len()];
        build_canonical_codes(ll_lens, &mut lc);
        let mut dc = vec![0u16; d_lens.len()];
        build_canonical_codes(d_lens, &mut dc);
        let mut bw = Bw::new();
        bw.push(0b101, 3);
        bw.push((ll_lens.len() - 257) as u32, 5);
        bw.push((d_lens.len() - 1) as u32, 5);
        bw.push(19 - 4, 4);
        for &s in &CL_ORDER {
            bw.push(u32::from(cl_lens[s]), 3);
        }
        for &l in ll_lens {
            bw.push(u32::from(cl_c[usize::from(l)]), cl_lens[usize::from(l)]);
        }
        for &l in d_lens {
            bw.push(u32::from(cl_c[usize::from(l)]), cl_lens[usize::from(l)]);
        }
        emit(&mut bw, &lc, &dc);
        bw.finish()
    }

    let mut ld = LibdeflateDecompressor::new();

    // 1. `PackTwo + CopyMed32` + `PackOne + CopyShort16` + `PackTwo + CopyShort16` via public `deflate_decompress`.
    let mut ll_a = [0u8; 286];
    for s in [b'A' as usize, b'B' as usize, b'C' as usize, 257, 265] {
        ll_a[s] = 3;
    }
    for s in [
        b'D' as usize,
        b'E' as usize,
        b'F' as usize,
        b'G' as usize,
        256,
        285,
    ] {
        ll_a[s] = 4;
    }
    let mut d_a = [0u8; 30];
    d_a[0] = 2;
    d_a[4] = 2;
    d_a[8] = 3;
    d_a[10] = 3;
    d_a[1] = 3;
    d_a[2] = 3;
    let alpha = b"ABCDEFG";
    let mut exp_a = Vec::new();
    let raw_a = build_dyn_raw(&ll_a, &d_a, |bw, lc, dc| {
        let mut tmp = Vec::new();
        for k in 0..64usize {
            let b = alpha[k % alpha.len()];
            tmp.push(b);
            bw.push(u32::from(lc[usize::from(b)]), ll_a[usize::from(b)]);
        }
        for &(sym, dsym, ddist, mlen) in &[
            (285usize, 10usize, 33usize, 258usize),
            (285, 8, 17, 258),
            (285, 0, 1, 258),
            (265, 4, 5, 11),
            (265, 2, 3, 11),
        ] {
            bw.push(u32::from(lc[sym]), ll_a[sym]);
            if LENGTH_EXTRA[sym - 257] > 0 {
                bw.push(0, LENGTH_EXTRA[sym - 257]);
            }
            bw.push(u32::from(dc[dsym]), d_a[dsym]);
            if DIST_EXTRA[dsym] > 0 {
                bw.push(0, DIST_EXTRA[dsym]);
            }
            for _ in 0..mlen {
                let b = tmp[tmp.len() - ddist];
                tmp.push(b);
            }
        }
        for k in 0..620usize {
            let b = alpha[k % alpha.len()];
            tmp.push(b);
            bw.push(u32::from(lc[usize::from(b)]), ll_a[usize::from(b)]);
        }
        bw.push(u32::from(lc[256]), ll_a[256]);
        let _ = &tmp;
    });
    for k in 0..64usize {
        exp_a.push(alpha[k % alpha.len()]);
    }
    for &(_sym, ddist, mlen) in &[
        (285usize, 33usize, 258usize),
        (285, 17, 258),
        (285, 1, 258),
        (265, 5, 11),
        (265, 3, 11),
    ] {
        for _ in 0..mlen {
            let b = exp_a[exp_a.len() - ddist];
            exp_a.push(b);
        }
    }
    for k in 0..620usize {
        exp_a.push(alpha[k % alpha.len()]);
    }
    let mut out_a = vec![0u8; exp_a.len()];
    assert_eq!(
        ld.deflate_decompress(&raw_a, &mut out_a).unwrap(),
        exp_a.len()
    );
    assert_eq!(out_a, exp_a);

    // `PackOne + CopyShort16`: `dist == 1, mlen = 64` + trailing lits > 528 so `copy_d1_tail` executes inside `uac`.
    let mut ll_s = [0u8; 286];
    for slot in &mut ll_s[b'A' as usize..b'A' as usize + 28] {
        *slot = 5;
    }
    for s in [256usize, 257, 277, 285] {
        ll_s[s] = 5;
    }
    let mut exp_s = Vec::new();
    let raw_s = build_dyn_raw(&ll_s, &d_a, |bw, lc, dc| {
        for k in 0..64usize {
            let s = b'A' as usize + (k % 28);
            bw.push(u32::from(lc[s]), 5);
        }
        // `sym = 277` -> mlen 67, dist = 1; plus `sym = 257` -> keeps `wl / wm < 26%` => `CopyShort16`.
        bw.push(u32::from(lc[277]), 5);
        bw.push(0, LENGTH_EXTRA[277 - 257]);
        bw.push(u32::from(dc[0]), d_a[0]);
        for _ in 0..6 {
            bw.push(u32::from(lc[257]), 5);
            bw.push(u32::from(dc[0]), d_a[0]);
        }
        for k in 0..620usize {
            let s = b'A' as usize + (k % 28);
            bw.push(u32::from(lc[s]), 5);
        }
        bw.push(u32::from(lc[256]), 5);
    });
    for k in 0..64usize {
        exp_s.push(b'A' + (k % 28) as u8);
    }
    let last_ch = *exp_s.last().unwrap();
    exp_s.resize(exp_s.len() + 67 + 18, last_ch);
    for k in 0..620usize {
        exp_s.push(b'A' + (k % 28) as u8);
    }
    let mut out_s = vec![0u8; exp_s.len()];
    assert_eq!(
        ld.deflate_decompress(&raw_s, &mut out_s).unwrap(),
        exp_s.len()
    );
    assert_eq!(out_s, exp_s);

    // 2. Hit `d_lut` primary invalid (`0xFE` with `dl[30] <= 8`), `d_lut` subtable invalid (`dl[30] = 12`),
    //    and `b_low` re-entry inside `PackOne + CopyShort16` (`output.len() >= 1024`, `rem.len() >= 24`).
    let mut ll_short = [0u8; 286];
    for slot in &mut ll_short[b'A' as usize..b'A' as usize + 31] {
        *slot = 5;
    }
    ll_short[256] = 6;
    ll_short[257] = 6;

    // Primary `d_lut` dist symbol 30 (`<= 8` bits) with `PackOne + CopyShort16`:
    let mut dl_p30 = [0u8; 32];
    dl_p30[0] = 1;
    dl_p30[30] = 2;
    dl_p30[31] = 2;
    let raw_p30 = build_dyn_raw(&ll_short, &dl_p30, |bw, lc, dc| {
        for k in 0..64usize {
            bw.push(u32::from(lc[b'A' as usize + (k % 31)]), 5);
        }
        bw.push(u32::from(lc[257]), 6);
        bw.push(u32::from(dc[30]), 2);
        for _ in 0..200 {
            bw.push(u32::from(lc[b'A' as usize]), 5);
        }
        bw.push(u32::from(lc[256]), 6);
    });
    assert!(matches!(
        ld.deflate_decompress(&raw_p30, &mut vec![0u8; 2048]),
        Err(DeflateError::CorruptStream(_))
    ));

    // Subtable `d_lut` dist symbol 30 (`12` bits) inside fast loop with `PackOne + CopyShort16`:
    let mut dl_s30 = [0u8; 32];
    dl_s30[0] = 2;
    dl_s30[1] = 2;
    dl_s30[2] = 2;
    dl_s30[3] = 3;
    dl_s30[4] = 4;
    dl_s30[5] = 5;
    dl_s30[6] = 6;
    dl_s30[7] = 7;
    dl_s30[8] = 8;
    dl_s30[9] = 9;
    dl_s30[10] = 10;
    dl_s30[11] = 11;
    dl_s30[30] = 12;
    dl_s30[31] = 12;
    let raw_s30 = build_dyn_raw(&ll_short, &dl_s30, |bw, lc, dc| {
        for k in 0..64usize {
            bw.push(u32::from(lc[b'A' as usize + (k % 31)]), 5);
        }
        bw.push(u32::from(lc[257]), 6);
        bw.push(u32::from(dc[30]), 12);
        for _ in 0..200 {
            bw.push(u32::from(lc[b'A' as usize]), 5);
        }
        bw.push(u32::from(lc[256]), 6);
    });
    assert!(matches!(
        ld.deflate_decompress(&raw_s30, &mut vec![0u8; 2048]),
        Err(DeflateError::CorruptStream(_))
    ));

    // `b_low` re-entry in `PackOne + CopyShort16` + subtable lits + subtable EOB via `deflate_decompress`:
    let mut ll_bl = [0u8; 286];
    ll_bl[b'0' as usize] = 4;
    ll_bl[b'A' as usize] = 4;
    ll_bl[b'B' as usize] = 4;
    ll_bl[b'C' as usize] = 4;
    ll_bl[b'D' as usize] = 4;
    ll_bl[b'E' as usize] = 4;
    ll_bl[b'F' as usize] = 4;
    ll_bl[b'G' as usize] = 4;
    ll_bl[b'H' as usize] = 4;
    ll_bl[b'I' as usize] = 4;
    ll_bl[b'J' as usize] = 4;
    ll_bl[b'K' as usize] = 4;
    ll_bl[b'O' as usize] = 5;
    ll_bl[b'P' as usize] = 5;
    ll_bl[b'Q' as usize] = 5;
    ll_bl[b'R' as usize] = 5;
    ll_bl[b'S' as usize] = 5;
    ll_bl[b'T' as usize] = 5;
    ll_bl[257] = 5; // keeps `wl / wm < 26%` -> selects `CopyShort16`
    ll_bl[b'V' as usize] = 6;
    ll_bl[b'W' as usize] = 7;
    ll_bl[b'X' as usize] = 8;
    ll_bl[b'Y' as usize] = 9;
    ll_bl[b'Z' as usize] = 10;
    ll_bl[b'L' as usize] = 11;
    ll_bl[b'M' as usize] = 12;
    ll_bl[b'N' as usize] = 13;
    ll_bl[256] = 14;
    ll_bl[284] = 15;
    ll_bl[285] = 15;
    let mut dl_bl = [0u8; 30];
    dl_bl[0] = 2;
    dl_bl[9] = 2;
    dl_bl[1] = 3;
    dl_bl[2] = 3;
    dl_bl[3] = 3;
    dl_bl[4] = 4;
    dl_bl[5] = 5;
    dl_bl[6] = 6;
    dl_bl[7] = 7;
    dl_bl[28] = 8;
    dl_bl[29] = 8;
    for pad in 0..8usize {
        let mut exp_bl = Vec::new();
        let raw_bl = build_dyn_raw(&ll_bl, &dl_bl, |bw, lc, dc| {
            for k in 0..33_000usize {
                let s = b'A' as usize + (k % 11);
                bw.push(u32::from(lc[s]), 4);
            }
            for _ in 0..pad {
                bw.push(u32::from(lc[b'A' as usize]), 4);
            }
            bw.push(u32::from(lc[b'L' as usize]), 11);
            bw.push(u32::from(lc[284]), 15);
            bw.push(0, 5);
            bw.push(u32::from(dc[29]), 8);
            bw.push(0, 13);
            bw.push(u32::from(lc[b'M' as usize]), 12);
            bw.push(u32::from(lc[b'N' as usize]), 13);
            for k in 0..600usize {
                let s = b'A' as usize + (k % 11);
                bw.push(u32::from(lc[s]), 4);
            }
            bw.push(u32::from(lc[256]), 14);
        });
        for k in 0..33_000usize {
            exp_bl.push(b'A' + (k % 11) as u8);
        }
        exp_bl.resize(exp_bl.len() + pad, b'A');
        exp_bl.push(b'L');
        for _ in 0..227 {
            let b = exp_bl[exp_bl.len() - 24_577];
            exp_bl.push(b);
        }
        exp_bl.push(b'M');
        exp_bl.push(b'N');
        for k in 0..600usize {
            exp_bl.push(b'A' + (k % 11) as u8);
        }
        let mut out_bl = vec![0u8; exp_bl.len()];
        assert_eq!(
            ld.deflate_decompress(&raw_bl, &mut out_bl).unwrap(),
            exp_bl.len()
        );
        assert_eq!(out_bl, exp_bl);
    }

    // 3. `emit_split_blocks` merge (`keep_seg += next_seg`) AND `segments.swap(keep, next_idx)`.
    let mut merge_swap = Vec::with_capacity(224 * 1024);
    let mut xs = 0x9E37_79B9u32;
    for k in 0usize..(128 * 1024 / 4) {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        merge_swap.extend_from_slice(&[
            b'a' + (k & 7) as u8,
            b'a' + ((k >> 3) & 7) as u8,
            b'a' + ((k >> 6) & 7) as u8,
            b'i' + ((xs >> 28) as u8 & 7),
        ]);
    }
    for k in 0usize..(96 * 1024 / 4) {
        xs = xs.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        merge_swap.extend_from_slice(&[
            0xE0 + (k & 7) as u8,
            0xE0 + ((k >> 3) & 7) as u8,
            0xE0 + ((k >> 6) & 7) as u8,
            0xE8 + ((xs >> 28) as u8 & 7),
        ]);
    }
    let mut c9 = LibdeflateCompressor::new(9).unwrap();
    let ms_comp = c9.deflate_compress_to_vec(&merge_swap);
    let mut ms_dec = vec![0u8; merge_swap.len()];
    assert_eq!(
        ld.deflate_decompress(&ms_comp, &mut ms_dec).unwrap(),
        merge_swap.len()
    );
    assert_eq!(ms_dec, merge_swap);

    // 4. `GreedyHc` (`level = 4`) 3-byte hash hit & `LazyHc` tail (`tokenize_lazy_hc_tail` closer match + !lazy_wins).
    let mut c4 = LibdeflateCompressor::new(4).unwrap();
    let mut greedy3 = Vec::new();
    for i in 0..400usize {
        greedy3.push(b'a' + (i % 19) as u8);
    }
    greedy3.extend_from_slice(b"QXZ_");
    for i in 0..40usize {
        greedy3.push(b'A' + (i % 13) as u8);
    }
    greedy3.extend_from_slice(b"QXZ");
    let g4 = c4.deflate_compress_to_vec(&greedy3);
    let mut gd = vec![0u8; greedy3.len()];
    assert_eq!(ld.deflate_decompress(&g4, &mut gd).unwrap(), greedy3.len());
    assert_eq!(gd, greedy3);

    // `tokenize_lazy_hc_tail` deferred `prev` match ending in final 3 bytes (`!lazy_wins` and `leading_zeros diff > 2`),
    // plus `emit_dist == 1, emit_mlen > 6` ending before `hash_limit` (`use_full_ht3`).
    let mut c6 = LibdeflateCompressor::new(6).unwrap();
    // Case A (`!lazy_wins`): match `"PQR"` at distance 100 deferred at `end - 4`, no closer match at `end - 3`.
    let mut tail_a = Vec::new();
    for i in 0..80usize {
        tail_a.push(b'a' + (i % 19) as u8);
    }
    tail_a.extend_from_slice(b"PQR");
    for i in 0..97usize {
        tail_a.push(b'A' + (i % 19) as u8);
    }
    tail_a.extend_from_slice(b"PQR@");
    let ta_c = c6.deflate_compress_to_vec(&tail_a);
    let mut ta_d = vec![0u8; tail_a.len()];
    assert_eq!(
        ld.deflate_decompress(&ta_c, &mut ta_d).unwrap(),
        tail_a.len()
    );
    assert_eq!(ta_d, tail_a);

    // Case B (`lazy_wins` via `leading_zeros` > 2): `"PQR"` at `dist ~100` deferred at `end - 4`, `"QR@"` at `dist = 5` at `end - 3`.
    let mut tail_b = Vec::new();
    for i in 0..80usize {
        tail_b.push(b'a' + (i % 19) as u8);
    }
    tail_b.extend_from_slice(b"PQR");
    for i in 0..92usize {
        tail_b.push(b'A' + (i % 19) as u8);
    }
    tail_b.extend_from_slice(b"QR@xy");
    tail_b.extend_from_slice(b"PQR@");
    let tb_c = c6.deflate_compress_to_vec(&tail_b);
    let mut tb_d = vec![0u8; tail_b.len()];
    assert_eq!(
        ld.deflate_decompress(&tb_c, &mut tb_d).unwrap(),
        tail_b.len()
    );
    assert_eq!(tb_d, tail_b);

    // Case C: `emit_dist == 1, emit_mlen > 6` followed by varied bytes with `use_full_ht3` (`level = 6`).
    let mut rle_mix = Vec::new();
    for i in 0..300usize {
        rle_mix.push(b'a' + (i % 23) as u8);
    }
    rle_mix.extend_from_slice(&[b'Z'; 12]);
    rle_mix.extend_from_slice(b"AbCdEfGh");
    let rc_c = c6.deflate_compress_to_vec(&rle_mix);
    let mut rc_d = vec![0u8; rle_mix.len()];
    assert_eq!(
        ld.deflate_decompress(&rc_c, &mut rc_d).unwrap(),
        rle_mix.len()
    );
    assert_eq!(rc_d, rle_mix);
}

#[test]
fn test_copy_inline_all_short_dists_and_lengths() {
    use deflate_rs::{LibdeflateDecompressor, zlib_decompress};

    // Build dynamic-Huffman DEFLATE streams containing >2KB data so the fast x86 loop runs,
    // exercising PackOne (high-alpha / <=256) and PackTwo (short literal + match) paths across
    // dist 1..=35 and lengths 3..=258.
    let mut dec = LibdeflateDecompressor::new();
    for dist in 1usize..=35 {
        for &mlen in &[
            3usize, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 31, 32, 33, 34, 63, 64, 65, 128, 257, 258,
        ] {
            let mut raw = Vec::with_capacity(4096);
            // Non-trivial dynamic prefix (> 1200 bytes) so zlib emits dynamic Huffman blocks
            // and leaves >= FAST_SLOP bytes after the target match.
            for i in 0..1536usize {
                raw.push(((i * 73 + (i >> 3) * 19 + dist) & 0xff) as u8);
            }
            for k in 0..dist {
                raw.push(((k * 37 + mlen + 11) & 0xff) as u8);
            }
            let base = raw.len() - dist;
            for j in 0..mlen {
                let b = raw[base + (j % dist)];
                raw.push(b);
            }
            for i in 0..1024usize {
                raw.push(((i * 41 + mlen + dist) & 0xff) as u8);
            }
            let z = deflate_rs::zlib_compress(&raw, 6).unwrap();
            let mut out = vec![0u8; raw.len() + 64];
            let out_len = dec.zlib_decompress(&z, &mut out).unwrap_or_else(|e| {
                panic!("dist={dist} mlen={mlen} failed: {e:?}");
            });
            assert_eq!(out_len, raw.len(), "len mismatch dist={dist} mlen={mlen}");
            assert_eq!(
                &out[..out_len],
                &raw[..],
                "byte mismatch dist={dist} mlen={mlen}"
            );
            let ref_out = zlib_decompress(&z).unwrap();
            assert_eq!(ref_out, raw);
        }
    }
}

#[test]
fn test_huffman_fast_builders_and_dyn_cl_repeat_errors() {
    use deflate_rs::huffman::{
        DecodeTable, MAX_BITS, TableKind, build_fast_dist, build_fast_litlen,
    };
    use deflate_rs::{DeflateError, LibdeflateDecompressor, deflate_decompress};

    // Helper bit-packer for crafting malformed dynamic-Huffman headers.
    fn pack_bits(bits: &[(u32, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur = 0u64;
        let mut nb = 0u8;
        for &(val, len) in bits {
            cur |= u64::from(val) << nb;
            nb += len;
            while nb >= 8 {
                out.push((cur & 0xFF) as u8);
                cur >>= 8;
                nb -= 8;
            }
        }
        if nb > 0 {
            out.push((cur & 0xFF) as u8);
        }
        out
    }

    // 1. Runtime coverage for `build_fast_litlen` and `build_fast_dist`, including
    //    subtables (>11 / >9 bits), EOB, VALUE_EXTRA, short slice (`< 256`), and `min_lit_len > 5`.
    let mut lit_lens = [0u8; 286];
    lit_lens[0] = 2;
    lit_lens[1] = 2;
    lit_lens[256] = 2;
    lit_lens[257] = 3;
    lit_lens[258] = 5;
    lit_lens[259] = 5;
    lit_lens[260] = 5;
    lit_lens[261] = 6;
    lit_lens[262] = 7;
    lit_lens[263] = 8;
    lit_lens[264] = 9;
    lit_lens[265] = 10;
    lit_lens[266] = 11;
    lit_lens[267] = 12;
    lit_lens[268] = 12;
    let mut base_lit = DecodeTable::<11, 4096>::new();
    base_lit.build(&lit_lens, TableKind::LitLen).unwrap();
    let mut fast_lit = [0u32; 2048];
    build_fast_litlen(&lit_lens, &base_lit.entries, &mut fast_lit);
    // Short slice (< 256) and min_lit_len > 5 early-return branch:
    let short_lens = [8u8; 128];
    build_fast_litlen(&short_lens, &base_lit.entries, &mut fast_lit);
    // Also hit `KIND_INVALID` fallback arm inside `build_fast_litlen`:
    let mut with_invalid = base_lit.entries;
    with_invalid[2047] = 0xFFFF_FFFF;
    build_fast_litlen(&lit_lens, &with_invalid, &mut fast_lit);

    let mut dist_lens = [0u8; 30];
    dist_lens[0] = 1;
    dist_lens[1] = 2;
    dist_lens[2] = 3;
    dist_lens[3] = 4;
    dist_lens[4] = 5;
    dist_lens[5] = 6;
    dist_lens[6] = 7;
    dist_lens[7] = 8;
    dist_lens[8] = 9;
    dist_lens[9] = 10;
    dist_lens[10] = 11;
    dist_lens[11] = 12;
    dist_lens[12] = 12;
    let mut base_dist = DecodeTable::<9, 1024>::new();
    base_dist.build(&dist_lens, TableKind::Dist).unwrap();
    let mut fast_dist = [0u32; 512];
    build_fast_dist(&base_dist.entries, &mut fast_dist);
    let mut dist_invalid = base_dist.entries;
    dist_invalid[511] = 0xFFFF_FFFF;
    build_fast_dist(&dist_invalid, &mut fast_dist);

    // 2a. Dynamic code-length repeat symbol `16` at index 0 (4 CL codes in order 16,17,18,0).
    let mut bad_idx0 = pack_bits(&[
        (1, 1), // BFINAL = 1
        (2, 2), // BTYPE = dynamic (2)
        (0, 5), // HLIT = 257
        (0, 5), // HDIST = 1
        (0, 4), // HCLEN = 4 (symbols 16, 17, 18, 0)
        (1, 3), // cl_len[16] = 1 -> canonical code 0
        (0, 3), // cl_len[17] = 0
        (0, 3), // cl_len[18] = 0
        (1, 3), // cl_len[0] = 1 -> canonical code 1
        (0, 1), // sym 16 at index 0!
        (0, 2), // repeat count extra
    ]);
    bad_idx0.extend(core::iter::repeat_n(0u8, 64));
    assert!(matches!(
        deflate_decompress(&bad_idx0),
        Err(DeflateError::CorruptStream(_))
    ));
    let mut ld = LibdeflateDecompressor::new();
    let mut out = vec![0u8; 4096];
    assert!(ld.deflate_decompress(&bad_idx0, &mut out).is_err());

    // 2b. Dynamic code-length repeat symbol `16` overflowing `HLIT + HDIST` (total = 258).
    let mut seq = vec![
        (1u32, 1u8),
        (2, 2),
        (0, 5),
        (0, 5),
        (0, 4),
        (1, 3), // cl_len[16] = 1 (code 0)
        (0, 3),
        (0, 3),
        (1, 3), // cl_len[0] = 1 (code 1)
        (1, 1), // idx 0: lit code len 0
    ];
    // 42 repeats of (sym 16, count 6) = 1 + 252 = 253, then repeat 6 -> 259 > 258.
    for _ in 0..43 {
        seq.push((0, 1));
        seq.push((3, 2));
    }
    let mut bad_ovf = pack_bits(&seq);
    bad_ovf.extend(core::iter::repeat_n(0u8, 64));
    assert!(matches!(
        deflate_decompress(&bad_ovf),
        Err(DeflateError::CorruptStream(_))
    ));
    assert!(ld.deflate_decompress(&bad_ovf, &mut out).is_err());

    // 3. Valid dynamic stream with >= 20 code lengths + >= 64 bytes payload so `DynHeader`
    //    hits its 8-byte refill path (`in_pos + 8 <= input.len()`).
    let mut rich = Vec::with_capacity(8192);
    for i in 0..8192usize {
        rich.push(((i * 29) ^ (i >> 4)) as u8);
    }
    let gz = deflate_rs::gzip_compress(&rich, 6).unwrap();
    let mut gz_pad = gz.clone();
    gz_pad.extend(core::iter::repeat_n(0u8, 64));
    let mut dec_rich = vec![0u8; rich.len()];
    let used = ld.gzip_decompress(&gz, &mut dec_rich).unwrap();
    assert_eq!(used, rich.len());
    assert_eq!(dec_rich, rich);
    let _ = MAX_BITS;
}

#[test]
fn test_libdeflate_edge_paths_overflow_tail_and_fast_copy() {
    use deflate_rs::{DeflateError, LibdeflateCompressor, LibdeflateDecompressor, zlib_compress};

    // 1. Trigger `FastBitWriter::overflow` across levels and container formats.
    let mut text = Vec::with_capacity(48_000);
    for i in 0..48_000usize {
        let pat = b"the quick brown fox jumps over the lazy dog; 0123456789abcdef\n";
        text.push(pat[(i + (i >> 9)) % pat.len()]);
    }
    let mut rand_data = Vec::with_capacity(48_000);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..48_000usize {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rand_data.push((x >> 32) as u8);
    }
    for &lvl in &[0i32, 1, 2, 4, 6, 9, 11] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let d_full = comp
            .deflate_compress(&text, &mut vec![0u8; 64_000])
            .unwrap();
        let full = comp.zlib_compress(&text, &mut vec![0u8; 64_000]).unwrap();
        let g_full = comp.gzip_compress(&text, &mut vec![0u8; 64_000]).unwrap();
        for &cap in &[
            0usize,
            1,
            7,
            d_full / 4,
            d_full / 2,
            d_full.saturating_sub(1),
        ] {
            let mut small = vec![0u8; cap];
            assert!(matches!(
                comp.deflate_compress(&text, &mut small),
                Err(DeflateError::OutputBufferTooSmall)
            ));
        }
        for &cap in &[0usize, 1, 7, full / 4, full / 2, full.saturating_sub(1)] {
            let mut small = vec![0u8; cap];
            assert!(matches!(
                comp.zlib_compress(&text, &mut small),
                Err(DeflateError::OutputBufferTooSmall)
            ));
        }
        for &cap in &[
            0usize,
            1,
            7,
            g_full / 4,
            g_full / 2,
            g_full.saturating_sub(1),
        ] {
            let mut small = vec![0u8; cap];
            assert!(matches!(
                comp.gzip_compress(&text, &mut small),
                Err(DeflateError::OutputBufferTooSmall)
            ));
        }
        let rfull = comp
            .deflate_compress(&rand_data, &mut vec![0u8; 64_000])
            .unwrap();
        let mut rsmall = vec![0u8; rfull.saturating_sub(1)];
        assert!(matches!(
            comp.deflate_compress(&rand_data, &mut rsmall),
            Err(DeflateError::OutputBufferTooSmall)
        ));
    }

    // 2. Force distance-subtable (>9-bit distance code) + `dist == 1` RLE match in the
    //    `decode_block_symbols_tail` region (last 250 bytes of output).
    let mut tail_case = Vec::with_capacity(40_000);
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..24_000usize {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        tail_case.push((s >> 40) as u8);
    }
    // Many frequent short-distance matches so short distance codes get 3-5 bit codes.
    for d in 1usize..=24 {
        for _ in 0..60 {
            let len_before = tail_case.len();
            for j in 0..6 {
                let b = tail_case[len_before - d + (j % d)];
                tail_case.push(b);
            }
        }
    }
    // Emit one rare long-distance (~20_000) match + a dist=1 run right in the final 200 bytes.
    let far_slice: [u8; 16] = tail_case[4_000..4_016].try_into().unwrap();
    tail_case.extend_from_slice(&far_slice);
    tail_case.extend(core::iter::repeat_n(0xAAu8, 64));
    for i in 0..48usize {
        tail_case.push((i as u8).wrapping_mul(3).wrapping_add(1));
    }
    let z = zlib_compress(&tail_case, 9).unwrap();
    let mut ld = LibdeflateDecompressor::new();
    let mut out = vec![0u8; tail_case.len()];
    let got = ld.zlib_decompress(&z, &mut out).unwrap();
    assert_eq!(got, tail_case.len());
    assert_eq!(out, tail_case);
    // Also test OutputBufferTooSmall during tail decoding:
    let mut tiny_out = vec![0u8; tail_case.len() - 80];
    assert!(matches!(
        ld.zlib_decompress(&z, &mut tiny_out),
        Err(DeflateError::OutputBufferTooSmall)
    ));
}

#[test]
fn test_libdeflate_all_levels_and_archetypes_coverage() {
    use deflate_rs::{LibdeflateCompressor, LibdeflateDecompressor, zlib_decompress};

    fn make_archetype(kind: usize, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n);
        let mut rng = 0x517C_C1B7_2722_0A95u64 ^ (kind as u64).wrapping_mul(0x9E37_79B9);
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };
        match kind {
            // 0: incompressible flat random
            0 => {
                for _ in 0..n {
                    out.push((next_u64() >> 32) as u8);
                }
            }
            // 1: 3-byte RGB photo-raw (flat entropy, len-3 pixel repeats + noise)
            1 => {
                for i in 0..n {
                    let px = i / 3;
                    let ch = i % 3;
                    let base = (((px / 64) * 19 + ch * 53) & 0xFF) as u8;
                    let noise = ((next_u64() >> 58) as u8) & 7;
                    out.push(base.wrapping_add(noise));
                }
            }
            // 2: 16-bit strided LE gradient + jitter (NoLen3 / fast_delta)
            2 => {
                for i in 0..(n / 2) {
                    let v = ((i * 5 + (i >> 8) * 17) as u16)
                        .wrapping_add(((next_u64() >> 56) as u16) & 3);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                while out.len() < n {
                    out.push(0);
                }
            }
            // 3: 16-bit noisy elevation DEM (NoLen3 + flat)
            3 => {
                for i in 0..(n / 2) {
                    let v =
                        (((i / 32) * 11) as u16).wrapping_add(((next_u64() >> 50) as u16) & 0x1FF);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                while out.len() < n {
                    out.push(0);
                }
            }
            // 4: 4-byte float planar strided (AllowLen3/NoLen3 + stride 4)
            4 => {
                for i in 0..(n / 4) {
                    let f = 0x3F80_0000u32.wrapping_add(((i & 0xFFF) as u32) << 11)
                        ^ ((next_u64() as u32) & 0x3F);
                    out.extend_from_slice(&f.to_le_bytes());
                }
                while out.len() < n {
                    out.push(0x3F);
                }
            }
            // 5: quantized smooth waves (skewed + dense_ema >= 88)
            5 => {
                for i in 0..n {
                    let b = (((i / 12) + ((i >> 10) * 3)) & 0x1F) as u8;
                    out.push(b);
                }
            }
            // 6: UI/art8 with dominant zero byte, RLE runs, and sharp 4/8-byte repeats
            6 => {
                while out.len() < n {
                    let r = (next_u64() >> 48) as usize;
                    if r.is_multiple_of(5) {
                        out.extend(core::iter::repeat_n(0u8, 40.min(n - out.len())));
                    } else if r % 5 == 1 {
                        let pat = [(r & 0x7F) as u8, 0xFF, 0x10, 0x20];
                        for &b in &pat {
                            if out.len() < n {
                                out.push(b);
                            }
                        }
                    } else {
                        out.push(((r >> 4) & 3) as u8);
                    }
                }
            }
            // 7: repetitive ASCII code/prose (`match_ema >= 176..224`)
            7 => {
                let dict = [
                    b"fn compress_block(input: &[u8], out: &mut [u8]) -> usize {\n".as_slice(),
                    b"    let mut acc = 0usize;\n".as_slice(),
                    b"    for &byte in input { acc = acc.wrapping_add(usize::from(byte)); }\n"
                        .as_slice(),
                    b"    acc\n}\n".as_slice(),
                ];
                let mut k = 0usize;
                while out.len() < n {
                    let s = dict[(k ^ (k >> 3)) % dict.len()];
                    let take = s.len().min(n - out.len());
                    out.extend_from_slice(&s[..take]);
                    k += 1;
                }
            }
            // 8: heterogeneous multi-segment + 258-byte tail splice test
            _ => {
                let seg = (n / 8).max(1);
                for s_idx in 0..8usize {
                    let sub_kind = s_idx % 8;
                    let sub = make_archetype(sub_kind, seg.min(n - out.len()));
                    out.extend_from_slice(&sub);
                }
                while out.len() < n {
                    out.push(0x20);
                }
            }
        }
        out
    }

    let mut ld = LibdeflateDecompressor::new();
    // 1. Exercise L1 across all 9 archetypes at 290 KB (exceeds REBASE_STEP_L1 = 262_144).
    let mut comp1 = LibdeflateCompressor::new(1).unwrap();
    let mut cbuf = vec![0u8; 400_000];
    let mut dbuf = vec![0u8; 320_000];
    for kind in 0..9usize {
        let data = make_archetype(kind, 290_000);
        let zlen = comp1.zlib_compress(&data, &mut cbuf).unwrap();
        let dlen = ld.zlib_decompress(&cbuf[..zlen], &mut dbuf).unwrap();
        assert_eq!(dlen, data.len(), "L1 kind={kind} len mismatch");
        assert_eq!(&dbuf[..dlen], &data[..], "L1 kind={kind} byte mismatch");
    }

    // 2. Exercise L2..=L9 across all 9 archetypes (145 KB on L2/L5/L7/L9 for rebase, 48 KB on L3/L4/L6/L8).
    for &lvl in &[2i32, 3, 4, 5, 6, 7, 8, 9] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let sz = if matches!(lvl, 2 | 5 | 7 | 9) {
            145_000
        } else {
            48_000
        };
        for kind in 0..9usize {
            let data = make_archetype(kind, sz);
            let zlen = comp.zlib_compress(&data, &mut cbuf).unwrap();
            let dlen = ld.zlib_decompress(&cbuf[..zlen], &mut dbuf).unwrap();
            assert_eq!(dlen, data.len(), "L{lvl} kind={kind} len mismatch");
            assert_eq!(&dbuf[..dlen], &data[..], "L{lvl} kind={kind} byte mismatch");
        }
    }

    // 3. Exercise L10..=L12 across skewed, non-skewed, NoLen3, multi-pass DP, and BT tail-258 splice.
    let mut tail_bt = make_archetype(7, 68_000);
    // Keep all matches within MAX_WINDOW_SIZE (32_768) and inside `fast_span_limit` (< t_end - 300) so
    // `bt_collect_matches` visits `l >= MAX_MATCH` splice, `l == best_l >= max_l` break, and `nice` splice.
    let block258: Vec<u8> = (0..258usize).map(|i| ((i * 13 + 7) & 0x7F) as u8).collect();
    let t_end = tail_bt.len();
    tail_bt[t_end - 25_000..t_end - 25_000 + 258].copy_from_slice(&block258);
    tail_bt[t_end - 15_000..t_end - 15_000 + 258].copy_from_slice(&block258);
    tail_bt[t_end - 5_000..t_end - 5_000 + 258].copy_from_slice(&block258);
    tail_bt[t_end - 20_000..t_end - 20_000 + 258].copy_from_slice(&block258);
    tail_bt[t_end - 12_000..t_end - 12_000 + 40].copy_from_slice(&block258[..40]);
    tail_bt[t_end - 12_000 + 40] = 0; // w[cand + l] < w[pos + l]
    tail_bt[t_end - 4_000..t_end - 4_000 + 40].copy_from_slice(&block258[..40]);
    tail_bt[t_end - 4_000 + 40] = 250; // w[cand + l] > w[pos + l]
    // Place exact 258B copy at `t_end - 258..t_end` so `bt_collect_matches` tail loop hits `l >= MAX_MATCH`.
    tail_bt[t_end - 258..t_end].copy_from_slice(&block258);
    // Also place a 90B match starting at `t_end - 290` against `t_end - 25_000` so `L10` (`nice = 64`)
    // sets `skip_left > 0` into the final `<= 258 B` tail (`bt_collect_matches` tail `skip_left > 0`).
    let m90: Vec<u8> = (0..90usize)
        .map(|i| ((i * 29 + 3) ^ (i >> 2)) as u8)
        .collect();
    tail_bt[t_end - 22_000..t_end - 22_000 + 90].copy_from_slice(&m90);
    tail_bt[t_end - 290..t_end - 200].copy_from_slice(&m90);

    for &lvl in &[10i32, 11, 12] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        for data in [
            make_archetype(1, 68_000),
            make_archetype(5, 68_000),
            make_archetype(6, 68_000),
            make_archetype(7, 68_000),
            make_archetype(3, 68_000),
            tail_bt.clone(),
        ] {
            let zlen = comp.zlib_compress(&data, &mut cbuf).unwrap();
            let dlen = ld.zlib_decompress(&cbuf[..zlen], &mut dbuf).unwrap();
            assert_eq!(dlen, data.len(), "L{lvl} len mismatch");
            assert_eq!(&dbuf[..dlen], &data[..], "L{lvl} byte mismatch");
            let v = zlib_decompress(&cbuf[..zlen]).unwrap();
            assert_eq!(v, data);
        }
    }
}

#[test]
fn test_l1_modes_and_greedy_tail_paths_coverage() {
    use deflate_rs::libdeflate::{LibdeflateCompressor, LibdeflateDecompressor};
    use deflate_rs::zlib_decompress;

    let roundtrip =
        |comp: &mut LibdeflateCompressor, ld: &mut LibdeflateDecompressor, data: &[u8]| {
            let bound = LibdeflateCompressor::zlib_bound(data.len());
            let mut cbuf = vec![0u8; bound];
            let mut dbuf = vec![0u8; data.len() + 64];
            let zlen = comp.zlib_compress(data, &mut cbuf).unwrap();
            let dlen = ld.zlib_decompress(&cbuf[..zlen], &mut dbuf).unwrap();
            assert_eq!(&dbuf[..dlen], data);
            assert_eq!(zlib_decompress(&cbuf[..zlen]).unwrap(), data);
        };

    let mut comp = LibdeflateCompressor::new(1).unwrap();
    let mut ld = LibdeflateDecompressor::new();

    // 1. MODE = 2 (`distinct > 24` and `max_c >= 55%` across >2 chunks of 131_072 B),
    // mixing short matches (len 4..7), long matches, far 4B matches, long literal gaps,
    // and incompressible tail bytes.
    let mut mode2 = vec![0u8; 280_000];
    let mut x = 0x1357_9BDFu32;
    let mut i = 0usize;
    while i < mode2.len() {
        // Long incompressible literal gap (> 96 non-matching bytes) twice per chunk.
        if (i % 65_536) < 160 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            mode2[i] = 1 + (x % 60) as u8;
            i += 1;
            continue;
        }
        // ~60% dominant 0x00, ~40% structured >24 distinct symbols with short/long matches.
        if (i % 10) < 6 {
            mode2[i] = 0x00;
        } else {
            mode2[i] = 1 + ((i / 10 + (i % 40)) % 48) as u8;
        }
        i += 1;
    }
    // Inject explicit 5-byte matches (far > 4KB and near) + RLE + tail matches.
    let pat5 = [31u8, 32, 33, 34, 35];
    mode2[1_000..1_005].copy_from_slice(&pat5);
    mode2[8_000..8_005].copy_from_slice(&pat5);
    mode2[135_000..135_005].copy_from_slice(&pat5);
    mode2[265_000..265_005].copy_from_slice(&pat5);
    // Incompressible tail > 40 bytes at end of last chunk so MODE=2 tail search runs.
    for (k, b) in mode2[279_930..].iter_mut().enumerate() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *b = 10 + ((x as usize + k) % 45) as u8;
    }
    mode2[279_900..279_906].copy_from_slice(&[7, 8, 9, 10, 11, 12]);
    mode2[279_950..279_956].copy_from_slice(&[7, 8, 9, 10, 11, 12]);
    roundtrip(&mut comp, &mut ld, &mode2);

    // 2. MODE = 4 (`distinct > 96`, `max_c in [40%, 55%)`, `near_zero >= 50%`),
    // targeting ~45% 0x00 + ~12% in 1..=16 + ~43% across 17..=239 across >2 chunks.
    let mut mode4 = vec![0u8; 280_000];
    let mut y = 0x2468_ACE1u32;
    for (idx, b) in mode4.iter_mut().enumerate() {
        let slot = idx % 20;
        *b = if slot < 9 {
            0x00 // 45% peak
        } else if slot < 12 {
            1 + ((idx / 20) % 15) as u8 // 15% near-zero => total near_zero = 60% >= 50%
        } else {
            y ^= y << 13;
            y ^= y >> 17;
            y ^= y << 5;
            17 + (y % 200) as u8 // > 96 distinct symbols
        };
    }
    // Repeating patterns + near-end tail matches
    for base in [2_000usize, 14_000, 140_000, 270_000, 279_940] {
        mode4[base..base + 12].copy_from_slice(b"M4PAT_123456");
    }
    roundtrip(&mut comp, &mut ld, &mode4);

    // 3. MODE = 1 (`280 KB`) and MODE = 3 (`280 KB`) multi-chunk + tail + matches + literal gaps.
    let mut mode3 = vec![0u8; 280_000];
    for (idx, b) in mode3.iter_mut().enumerate() {
        *b = if idx % 2 == 0 {
            0x00
        } else if (idx % 200) < 40 {
            ((idx / 2) % 18 + 1) as u8
        } else {
            ((idx % 12) + 1) as u8
        };
    }
    mode3[279_920..279_928].copy_from_slice(&[3, 4, 5, 6, 7, 8, 9, 10]);
    mode3[279_960..279_968].copy_from_slice(&[3, 4, 5, 6, 7, 8, 9, 10]);
    roundtrip(&mut comp, &mut ld, &mode3);
}

#[test]
fn test_lazy_ht_and_hc_skew_nolen3_fast_delta_and_tails() {
    use deflate_rs::libdeflate::{LibdeflateCompressor, LibdeflateDecompressor};
    use deflate_rs::zlib_decompress;

    let mut ld = LibdeflateDecompressor::new();
    let mut check_rt = |lvl: i32, data: &[u8]| {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let mut cbuf = vec![0u8; LibdeflateCompressor::zlib_bound(data.len())];
        let mut dbuf = vec![0u8; data.len() + 64];
        let zlen = comp.zlib_compress(data, &mut cbuf).unwrap();
        let dlen = ld.zlib_decompress(&cbuf[..zlen], &mut dbuf).unwrap();
        assert_eq!(&dbuf[..dlen], data, "level {lvl}");
        assert_eq!(zlib_decompress(&cbuf[..zlen]).unwrap(), data);
    };

    // A. LazyHt (`div > 800 && nseqs >= 12_000` -> large block split arm):
    // 88 KB alphabet [0..48] + 88 KB alphabet [160..220], alternating 6-byte copies & gaps.
    let mut split_big = vec![0u8; 180_000];
    let mut rng = 0xCAFE_BABEu32;
    for (idx, b) in split_big.iter_mut().enumerate() {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let in_match = (idx % 12) < 6;
        if idx < 90_000 {
            *b = if in_match {
                (idx % 6) as u8
            } else {
                (rng % 48) as u8
            };
        } else {
            *b = if in_match {
                160 + (idx % 6) as u8
            } else {
                160 + (rng % 60) as u8
            };
        }
    }
    check_rt(3, &split_big);
    check_rt(4, &split_big);

    // B. NoLen3 + HasSkew (`L5..L9`): alternate `0x00` on even indices (`50%` dominant => HasSkew)
    // with random `1..=255` on odd indices (`d_even=1 <= 56`, `d_odd >= 4*d_even` => `NoLen3`)!
    // Inject explicit 4..9B matches starting with `0x00` at near and far (>4KB, >16KB) distances.
    let mut skew_nolen3 = vec![0u8; 72_000];
    let mut s = 0x9E37_79B9u32;
    for (idx, b) in skew_nolen3.iter_mut().enumerate() {
        if idx % 2 == 0 {
            *b = 0x00;
        } else {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *b = 1 + (s % 255) as u8;
        }
    }
    let n = skew_nolen3.len();
    let m9 = [0x00, 11, 22, 33, 44, 55, 66, 77, 88];
    let m5 = [0x00, 91, 92, 93, 94];
    let m4 = [0x00, 141, 142, 143];
    // Distant copy (> 16KB) and medium copy (> 4KB) + close copy for `dom_suppress` `!allow_len3`.
    skew_nolen3[8_000..8_005].copy_from_slice(&m5);
    skew_nolen3[10_000..10_009].copy_from_slice(&m9);
    skew_nolen3[26_000..26_005].copy_from_slice(&m5);
    skew_nolen3[40_000..40_004].copy_from_slice(&m4);
    skew_nolen3[46_000..46_004].copy_from_slice(&m4);
    skew_nolen3[n - 34_000..n - 34_000 + 9].copy_from_slice(&m9);
    for lvl in 2..=9 {
        check_rt(lvl, &skew_nolen3);
    }

    // C. `fast_delta_hc` (`!allow_len3 && !skewed && far4_max == 2048 < MAX_WINDOW_SIZE`),
    // plus `choose_match_min_length` L1251 (`max_search_depth <= 2`) & L1267 (`distinct 52`):
    // Restrict values to `0..=16` (`17 <= 48` distinct, `100% >= 95%` near_zero, ~6% peak < 25%)
    // so `far4_max = 2048` on BOTH `L2..4` (`LazyHt` tail L5451..5454) and `L5..9` (`fast_delta_hc`).
    let mut delta_small = vec![0u8; 70_000];
    let mut d = 0x55AA_3311u32;
    for b in &mut delta_small {
        d ^= d << 13;
        d ^= d >> 17;
        d ^= d << 5;
        *b = (d % 17) as u8;
    }
    // Inject near 5B matches and far (>1024 / >8192) 4B/5B matches inside span & tail.
    let dn = delta_small.len();
    delta_small[10_000..10_005].copy_from_slice(&[0, 5, 10, 15, 3]);
    delta_small[12_500..12_504].copy_from_slice(&[0, 5, 10, 15]);
    delta_small[dn - 12_000..dn - 12_000 + 5].copy_from_slice(&[1, 6, 11, 16, 2]);
    delta_small[dn - 3_000..dn - 3_000 + 4].copy_from_slice(&[1, 6, 11, 16]);
    delta_small[dn - 2_000..dn - 2_000 + 5].copy_from_slice(&[2, 7, 12, 4, 9]);
    delta_small[dn - 180..dn - 180 + 4].copy_from_slice(&[1, 6, 11, 16]); // dist > 1024 in tail
    delta_small[dn - 90..dn - 90 + 5].copy_from_slice(&[1, 6, 11, 16, 2]); // dist > 8192 in tail
    for &lvl in &[2, 3, 4, 5, 6, 7, 8, 9] {
        check_rt(lvl, &delta_small);
    }

    // Exercise `choose_match_min_length` L1251 (L2, distinct=12, near_zero>=95%, peak ~40% in [33%,50%))
    // and L1267 (distinct=50, near_zero>=90%, peak<33%, not satisfying <=48/95%).
    let mut cml_1251 = vec![0u8; 4_000];
    for (idx, b) in cml_1251.iter_mut().enumerate() {
        *b = if (idx % 5) < 2 {
            0
        } else {
            (1 + (idx % 11)) as u8
        };
    }
    check_rt(2, &cml_1251);
    let mut cml_1267 = vec![0u8; 4_000];
    for (idx, b) in cml_1267.iter_mut().enumerate() {
        *b = if (idx % 10) == 0 {
            40 + ((idx / 10) % 20) as u8 // 10% non-near-zero pushing distinct to 52 > 48
        } else {
            (idx % 32) as u8 // 90% in 0..=15 & 240..=255 -> 32? Wait: make it 0..=15 & 240..=255:
        };
        if (idx % 10) != 0 {
            let v = idx % 32;
            *b = if v < 16 {
                v as u8
            } else {
                (240 + (v - 16)) as u8
            };
        }
    }
    check_rt(6, &cml_1267);

    // Sweep chunk sizes near span_end boundary (`end - 266`) preceded by a match-rich compressible
    // zone (`misses == 0`) so `prev_len = 4` is deferred across `fast_limit` into `tokenize_lazy_ht_tail`
    // and `tokenize_lazy_hc_tail` (`have_prev && !lazy_win_better`), plus `extend_match_fast4_slim` `< 12`.
    for extra in 0..16usize {
        let sz = 16_000 + extra;
        let mut tbuf = vec![0u8; sz];
        // Dense structured 0..255 records keep misses == 0 and flat_entropy == true (`distinct >= 160`, max_c < 10%)
        for (idx, b) in tbuf.iter_mut().enumerate() {
            *b = ((idx * 37) ^ (idx >> 5)) as u8;
        }
        // Plant repeating 16B blocks up to `sz - 270` so `eff_lazy > 4`, then 4B match at `sz - 270..sz - 266`
        // followed by unique random bytes from `sz - 266` onward (except a 5B match at `sz - 8..sz - 3`).
        for off in (2_000..sz - 270).step_by(32) {
            tbuf.copy_within(off - 512..off - 512 + 16, off);
        }
        let mut r = 0x1234_ABCDu32.wrapping_add(extra as u32 * 97);
        for b in &mut tbuf[sz - 266..] {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            *b = (r & 0xFF) as u8;
        }
        tbuf[4_000..4_004].copy_from_slice(b"TAIL");
        tbuf[sz - 270..sz - 266].copy_from_slice(b"TAIL");
        tbuf[4_200..4_204].copy_from_slice(b"TAIL");
        tbuf[sz - 267..sz - 263].copy_from_slice(b"TAIL");
        // Match in last 8 bytes (`limit < 12`) to hit `extend_match_fast4_slim` `< 12` tail:
        tbuf[sz - 1_500..sz - 1_495].copy_from_slice(b"SLIM5");
        tbuf[sz - 8..sz - 3].copy_from_slice(b"SLIM5");
        check_rt(2, &tbuf);
        check_rt(3, &tbuf);
        check_rt(4, &tbuf);
        check_rt(6, &tbuf);
        check_rt(7, &tbuf);
    }

    // Also test flat_entropy (`distinct >= 160`, `max_c < 10%`) + `WithLen3` compressible 24KB stream on L2/L4/L7:
    let mut flat_comp = vec![0u8; 24_000];
    for (idx, b) in flat_comp.iter_mut().enumerate() {
        *b = (idx % 256) as u8;
    }
    check_rt(2, &flat_comp);
    check_rt(4, &flat_comp);
    check_rt(7, &flat_comp);

    // D. Trigger L11..12 `bt_collect_span` `skip_left > 0` prefix divergence (`cw[m] < pw[m]` and `>`):
    let mut bt_big = vec![0u8; 180_000];
    let mut z = 0xF00D_1234u32;
    for b in &mut bt_big {
        z ^= z << 13;
        z ^= z >> 17;
        z ^= z << 5;
        *b = (z & 0xFF) as u8;
    }
    // Insert 24-byte matches every 700 bytes, with random interiors on first occurrences.
    for pos in (1_000..179_000).step_by(700) {
        if pos > 10_000 {
            let src = pos - 6_300;
            bt_big.copy_within(src..src + 24, pos);
        }
    }
    check_rt(11, &bt_big);
    check_rt(12, &bt_big);
}

#[test]
fn test_dyn_cl_refill_19syms_copy_match_full_rle_and_streaming_cl_err() {
    use deflate_rs::inflate::InflateEngine;
    use deflate_rs::libdeflate::LibdeflateDecompressor;

    struct BitWriter(Vec<u8>, u64, u32);
    impl BitWriter {
        fn push(&mut self, v: u64, n: u32) {
            self.1 |= v << self.2;
            self.2 += n;
            while self.2 >= 8 {
                self.0.push((self.1 & 0xFF) as u8);
                self.1 >>= 8;
                self.2 -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.2 > 0 {
                self.0.push((self.1 & 0xFF) as u8);
            }
            self.0
        }
    }
    let rev = |code: u32, len: u32| -> u64 {
        let mut r = 0u64;
        for i in 0..len {
            if (code >> (len - 1 - i)) & 1 != 0 {
                r |= 1u64 << i;
            }
        }
        r
    };

    // 1. Dynamic CL loop 8B refill (`bits == 2 < 3` on 19th CL symbol with `>= 8` bytes remaining):
    // Start with a non-final fixed block whose EOB ends at 17 bits written (`bits_left = 7`),
    // so after reading dynamic `3 + 5 + 5 + 4 = 17` bits, `bits` is `(7 - 1) ?` -> adjust literals:
    // Actually: fixed block header (3) + EOB (7) = 10 bits => in next byte 2 bits used (6 left).
    // Next dynamic block reads 17 bits -> `6 - 17` across refilled u64 leaves `bits % 8 == 0` when starting
    // the 17 bits from `bits == 1` (`24` -> wait: `7` mod 8 remaining -> `7 + 56 - 17 = 46`, not 56)!
    // Wait: we want `(bits_at_dyn_cl_start) % 8 == 0`! After `ensure_hdr_bits(..., 17)` at start of dyn
    // block + `17` bits consumed, `(initial_rem - 17) % 8 == 0` <=> `initial_rem % 8 == 1`!
    // In fixed Huffman: literal `'A'` (65) = 8 bits! Header (3) + `'A'` (8) + EOB (7) = 18 bits ->
    // 2 full bytes + 2 bits used => `6` bits left (`initial_rem % 8 == 6`). To get `initial_rem % 8 == 1`,
    // emit 7 bits total before dynamic block, or 3 + 8*k + 12 (literal 200 is 9 bits!) + 7 = 31 bits =>
    // 3 bytes + 7 bits used => **`initial_rem % 8 == 1`**!!
    // Check: dyn block at bit 31: byte 3 has 1 bit left (`bits` starts 1, ensures >=17 => reads bytes 4..=6 =>
    // `bits = 25`, reads 17 bits => `bits = 8` (`8 % 8 == 0`!), then `if bits < 57` refills 6 bytes => `bits = 56`!
    // Then 19 CL symbols consume 19 * 3 = 57 bits, so 19th symbol sees `bits == 2 < 3`!
    let mut bw = BitWriter(Vec::new(), 0, 0);
    // Block 1 (bfinal=0, fixed): lit 200 (9 bits: code 0x190 + 56 = 0x1C8) + EOB (7 bits: 0) -> 3+9+7 = 19? Wait:
    // 3 + 9 + 7 = 19 bits = 2*8 + 3 (5 bits left). Add 1x 8-bit lit + 1x 9-bit lit? 3 + 9 + 9 + 7 = 28 (4 left).
    // Need total % 8 == 7 => 3 + 9*3 + 7 = 37 bits (3 left); 3 + 9*2 + 8*2 + 7 = 44 (4 left);
    // Wait: 3 + 9*k + 7 = 10 + 9k. `10 + 9k == 7 (mod 8)` => `k == 5 (mod 8)` => `10 + 45 = 55 bits = 6*8 + 7` (1 bit left!).
    bw.push(0b010, 3); // bfinal=0, btype=01 (fixed)
    for _ in 0..5 {
        bw.push(rev(0b1_1001_0000, 9), 9); // sym 144 (9 bits)
    }
    bw.push(0, 7); // EOB -> total 55 bits, 1 bit left in byte 6!
    // Block 2 (bfinal=1, dynamic): hlit=257 (0), hdist=1 (0), hclen=19 (15)
    bw.push(0b101, 3); // bfinal=1, btype=10 (dynamic)
    bw.push(0, 5); // HLIT - 257 = 0
    bw.push(0, 5); // HDIST - 1 = 0
    bw.push(15, 4); // HCLEN - 4 = 15 (=> hclen = 19)
    // CL lengths for CL_ORDER[0..19] = [16,17,18,0, 8,7,9,6, 10,5,11,4, 12,3,13,2, 14,1,15]:
    // Give code length 1 to CL=17, CL=16 -> Wait: valid complete CL code: two syms len 1 (`17`, `2`)
    // plus rest 0? Let's give CL syms [17, 16, 0, 1] or simple: CL[0]=1 (`16`), CL[3]=1 (`0`)? No, lit 0..256:
    // Use 4 CL symbols of length 2: syms `18` (`CL_ORDER[2]=18`), `17` (`CL_ORDER[1]=17`), `8` (`CL_ORDER[4]=8`), `1` (`CL_ORDER[17]=1`).
    // Wait: let CL len=2 for positions `2, 4, 17, 18` (`18`, `8`, `1`, `15`) — complete code (4 * 2^-2 = 1)!
    for idx in 0..19usize {
        let len = if matches!(idx, 2 | 4 | 17 | 18) { 2 } else { 0 };
        bw.push(len, 3);
    }
    // Canonical CL codes of len 2 in sym order [1, 8, 15, 18]: 00 (sym1), 01 (sym8), 10 (sym15), 11 (sym18).
    // Encode 257 litlen lengths: 256x len=8 (repeated via 18+18 -> 138+118 zeros), plus 1x len=8 for EOB, NO:
    // Let's encode 256 zeros? No, lit=0..255 + EOB(256) need a valid Huffman code: give sym 65 ('A') len 1, sym 256 (EOB) len 1!
    // Litlen[0..258]: 0..65 (65 zeros via sym18(11) + extra(54=65-11)), sym 65 = len 1 (sym1), 66..256 (190 zeros via 138+52), EOB(256) = len 1 (sym1), Dist[0] = len 1 (sym1).
    bw.push(rev(0b11, 2), 2); // sym 18
    bw.push(54, 7); // 11 + 54 = 65 zeros
    bw.push(rev(0b00, 2), 2); // sym 1 => lit 65 len=1
    bw.push(rev(0b11, 2), 2); // sym 18
    bw.push(138 - 11, 7); // 138 zeros (66..204)
    bw.push(rev(0b11, 2), 2); // sym 18
    bw.push(52 - 11, 7); // 52 zeros (204..256)
    bw.push(rev(0b00, 2), 2); // sym 1 => EOB len=1
    bw.push(rev(0b00, 2), 2); // sym 1 => dist 0 len=1
    // Codes: sym 65 = 0, sym 256 (EOB) = 1. Emit 64x 'A' so >= 8 compressed bytes remain during CL loop!
    for _ in 0..80 {
        bw.push(0, 1);
    }
    bw.push(1, 1); // EOB
    let stream = bw.finish();
    let mut ld = LibdeflateDecompressor::new();
    let mut out = vec![0u8; 256];
    let n = ld.deflate_decompress(&stream, &mut out).unwrap();
    assert_eq!(n, 85);
    assert_eq!(&out[..5], &[144u8; 5]);
    assert_eq!(&out[5..n], &[b'A'; 80]);

    // 2. `copy_match_full` `dist == 1` (`mlen > 32`) inside tail (< 8 input bytes remaining):
    // Fixed Huffman block: 3b header + 8b lit 'B' + 7b len 50 (sym 275 = len 43..50: 8 bits code `0010011`?
    // Actually use sym 277 = base 59, 3 extra bits: fixed len 8! Code = `0010101` (277-256=21 -> 0b0010101 in 7b) +
    // wait: syms 256..279 are 7 bits (`0000000`..`0010111`). Sym 276 = 256+20 = base 51, 3 extra bits! + dist 1 (5b 0) + EOB (7b 0) =
    // 3 + 8 + 7 + 3 + 5 + 7 = 33 bits = 5 bytes total (< 8 bytes in whole stream => fast loop skipped, tail executes!).
    let mut bw2 = BitWriter(Vec::new(), 0, 0);
    bw2.push(0b011, 3); // bfinal=1, fixed
    bw2.push(rev(0x30 + u32::from(b'B'), 8), 8); // lit 'B'
    bw2.push(rev(276 - 256, 7), 7); // sym 276 (base 59, 3 extra bits)
    bw2.push(0, 3); // len = 59 > 32
    bw2.push(0, 5); // dist = 1
    bw2.push(0, 7); // EOB
    let rle_tail = bw2.finish();
    assert!(rle_tail.len() < 8);
    let mut rle_out = vec![0u8; 128];
    let rn = ld.deflate_decompress(&rle_tail, &mut rle_out).unwrap();
    assert_eq!(rn, 60);
    assert_eq!(&rle_out[..rn], &[b'B'; 60]);

    // 3. `inflate.rs:665..667`: byte-by-byte streaming into corrupt CL repeat overflow.
    let mut bw3 = BitWriter(Vec::new(), 0, 0);
    bw3.push(0b101, 3);
    bw3.push(0, 5);
    bw3.push(0, 5);
    bw3.push(0, 4); // hclen = 4
    // CL_ORDER[0..4] = [16, 17, 18, 0] -> set len=2 on all 4 -> codes 00, 01, 10, 11 for syms 0, 16, 17, 18!
    for _ in 0..4 {
        bw3.push(2, 3);
    }
    bw3.push(rev(0b11, 2), 2); // sym 18
    bw3.push(127, 7); // repeat 138 zeros
    bw3.push(rev(0b11, 2), 2); // sym 18 again
    bw3.push(127, 7); // repeat 138 -> total 276 > 258 (overflows!)
    let bad = bw3.finish();
    let mut eng = InflateEngine::new(15).unwrap();
    let mut tmp = [0u8; 256];
    let mut got_err = None;
    for byte in bad.chunks(1) {
        match eng.decompress(byte, &mut tmp) {
            Ok(_) => {}
            Err(e) => {
                got_err = Some(e);
                break;
            }
        }
    }
    assert!(got_err.is_some());

    // 4. `libdeflate.rs:7447` (`try_read_fast_dist` invalid subtable entry `0xC000_0000` in tail)
    // and `d_lut` error.
    // Build a COMPLETE dynamic distance tree (`dist[0]=1, 1=2..8=9, dist[9]=10, dist[30]=10`, Kraft=1.0),
    // where `dist[30]` (`0xC000_0000`) sits in >9-bit subtable slot `0x3FF`, then read it in tail (< 8B remaining).
    let mut bw5 = BitWriter(Vec::new(), 0, 0);
    bw5.push(0b101, 3);
    bw5.push(1, 5); // hlit=258 (0..=257)
    bw5.push(30, 5); // hdist=31 (0..=30, includes invalid dist 30!)
    bw5.push(15, 4); // hclen=19
    // CL syms needed: 0(0), 1(1), 2(2), 3(3), 4(4), 5(5), 6(6), 7(7), 8(8), 9(9), 10(10), 18(18)?
    // Wait: use 12 CL codes (`4` len-3 + `8` len-4? No: 16 codes of len 4: all 0..10 + 17 + 18 in indices! Simplest: 16 CL syms of len 4!).
    // CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    // Give len=4 to the 16 indices excluding 11(4? wait), we need syms 0..=10 AND 17, 18 (`13` syms) -> give len=4 to indices:
    // 0(16),1(17),2(18),3(0),4(8),5(7),6(9),7(6),8(10),9(5),11(4),13(3),15(2),16(14),17(1),18(15) = 16 syms!
    for idx in 0..19usize {
        let l = if matches!(idx, 10 | 12 | 14) { 0 } else { 4 };
        bw5.push(l, 3);
    }
    // Canonical codes of len 4 for syms [0,1,2,3,4,5,6,7,8,9,10,14,15,16,17,18] are 0..=15!
    // Litlen[0..258]: 0..65 (65x len0 via sym18=15 + 54), 65(len2 via sym2=2), 66..256 (190 zeros via sym18=15 +127, sym18 +41),
    // 256 (len2 via sym2=2), 257 (len1 via sym1=1).
    bw5.push(rev(15, 4), 4);
    bw5.push(54, 7);
    bw5.push(rev(2, 4), 4); // lit 65 len=2
    bw5.push(rev(15, 4), 4);
    bw5.push(138 - 11, 7);
    bw5.push(rev(15, 4), 4);
    bw5.push(52 - 11, 7);
    bw5.push(rev(2, 4), 4); // EOB len=2
    bw5.push(rev(1, 4), 4); // match 257 len=1
    // Dist[0..31]: dist 0..=9 have lens 1..=10 (syms 1..=10 -> CL codes 1..=10),
    // dist 10..=29 (20 zeros via sym18=15 + 9), dist 30 has len 10 (sym 10 -> CL code 10).
    for cl_s in 1..=10u32 {
        bw5.push(rev(cl_s, 4), 4);
    }
    bw5.push(rev(15, 4), 4);
    bw5.push(20 - 11, 7);
    bw5.push(rev(10, 4), 4); // dist 30 len=10 -> code 0b1111111111 = 0x3FF!
    // Emit 0..=7 'A' literals (2b each) to sweep initial `*bits` phase > 9 in tail, then match 257 (code `0`), dist 30 (`0x3FF`).
    let mut bw5_hdr = BitWriter(Vec::new(), 0, 0);
    std::mem::swap(&mut bw5_hdr.0, &mut bw5.0);
    bw5_hdr.1 = bw5.1;
    bw5_hdr.2 = bw5.2;
    for lits in [1usize, 2, 3, 4, 24, 25, 26, 27] {
        let mut bw_p = BitWriter(bw5_hdr.0.clone(), bw5_hdr.1, bw5_hdr.2);
        for _ in 0..lits {
            bw_p.push(rev(0b01, 2), 2);
        }
        bw_p.push(0, 1);
        bw_p.push(0x3FF, 10);
        bw_p.push(0, 16);
        let s_p = bw_p.finish();
        assert!(ld.deflate_decompress(&s_p, &mut out).is_err());
    }
    bw5.0 = bw5_hdr.0;
    bw5.1 = bw5_hdr.1;
    bw5.2 = bw5_hdr.2;
    bw5.push(rev(0b01, 2), 2);
    bw5.push(0, 1);
    bw5.push(0x3FF, 10);
    let bad_dist_sub = bw5.finish();
    assert!(ld.deflate_decompress(&bad_dist_sub, &mut out).is_err());

    // Oversubscribed distance Huffman lengths to hit `L7829` (`d_lut` error).
    let mut bw6 = BitWriter(Vec::new(), 0, 0);
    bw6.push(0b101, 3);
    bw6.push(0, 5); // hlit=257
    bw6.push(2, 5); // hdist=3 (dist 0..2)
    bw6.push(15, 4); // hclen=19
    for idx in 0..19usize {
        let l = if matches!(idx, 2 | 3 | 15 | 17) { 2 } else { 0 }; // syms [0,1,2,18] len=2 -> 00,01,10,11
        bw6.push(l, 3);
    }
    bw6.push(rev(0b11, 2), 2); // 18
    bw6.push(138 - 11, 7);
    bw6.push(rev(0b11, 2), 2); // 18
    bw6.push(118 - 11, 7); // 256 zeros
    bw6.push(rev(0b01, 2), 2); // EOB len=1
    // Oversubscribed dist: dist 0, 1, 2 ALL len=1 (`3 * 1/2 > 1`)!
    bw6.push(rev(0b01, 2), 2);
    bw6.push(rev(0b01, 2), 2);
    bw6.push(rev(0b01, 2), 2);
    let bad_dlut = bw6.finish();
    assert!(ld.deflate_decompress(&bad_dlut, &mut out).is_err());

    // 5. `build_packed_lit4` (`min_lit > 5`): dynamic block with all literals len >= 6 and len257=2, len258=2.
    let mut bw7 = BitWriter(Vec::new(), 0, 0);
    bw7.push(0b101, 3);
    bw7.push(259 - 257, 5); // hlit = 259 (0..=258)
    bw7.push(0, 5); // hdist = 1
    bw7.push(15, 4); // hclen = 19
    // CL syms used: 0, 2, 6, 18 -> set len=2 on positions for [18, 0, 2, 6] => indices [2, 3, 6, 9].
    for idx in 0..19usize {
        let l = if matches!(idx, 2 | 3 | 6 | 9) { 2 } else { 0 };
        bw7.push(l, 3);
    }
    // Canonical CL codes in sym order [0, 2, 6, 18]: 00(0), 01(2), 10(6), 11(18).
    // Litlen[0..259]: 0..65 (65x len0 via sym18+54), 65..96 (31x len6 via sym6), 96..256 (160x len0 via 138+22),
    // 256 (len6 via sym6), 257 (len2 via sym2), 258 (len2 via sym2). Total = 32*2^-6 + 2*2^-2 = 1.0!
    bw7.push(rev(0b11, 2), 2);
    bw7.push(54, 7); // 65 zeros
    for _ in 0..31 {
        bw7.push(rev(0b10, 2), 2); // len 6
    }
    bw7.push(rev(0b11, 2), 2);
    bw7.push(138 - 11, 7);
    bw7.push(rev(0b11, 2), 2);
    bw7.push(22 - 11, 7); // 160 zeros
    bw7.push(rev(0b10, 2), 2); // 256 len 6
    bw7.push(rev(0b01, 2), 2); // 257 len 2
    bw7.push(rev(0b01, 2), 2); // 258 len 2
    bw7.push(rev(0b00, 2), 2); // dist[0] = 0? Wait: dist tree needs >= 1 code -> use fixed single dist code len 1?
    // Oops: sym 1 isn't in CL! Use sym 0, 1, 6, 18 instead? No, we don't need 257/258 if we just have 64 literals of len 6!
    // Better: 63 literals (65..=127) + EOB(256) = 64 symbols ALL len 6 (`64 * 2^-6 = 1.0`)!
    // Wait: we only need CL syms [1, 6, 17, 18] (indices [1, 2, 9, 17]) -> then dist[0] can be len 1!
    let _ = bw7;
    let mut bw7b = BitWriter(Vec::new(), 0, 0);
    bw7b.push(0b101, 3);
    bw7b.push(0, 5); // hlit = 257
    bw7b.push(0, 5); // hdist = 1
    bw7b.push(15, 4); // hclen = 19
    // CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
    // Set len=2 at indices [1(17), 2(18), 7(6), 17(1)]: syms [1, 6, 17, 18] => 00, 01, 10, 11!
    for idx in 0..19usize {
        let l = if matches!(idx, 1 | 2 | 7 | 17) { 2 } else { 0 };
        bw7b.push(l, 3);
    }
    // 0..64: 64 zeros (sym 18 + 53).
    bw7b.push(rev(0b11, 2), 2);
    bw7b.push(53, 7);
    // 64..=126 (63 literals) + EOB? Wait 257 total: 64..127 (63x len6), 127..256 (129 zeros via sym18+118), 256 (len6)!
    for _ in 0..63 {
        bw7b.push(rev(0b01, 2), 2); // len 6
    }
    bw7b.push(rev(0b11, 2), 2);
    bw7b.push(129 - 11, 7);
    bw7b.push(rev(0b01, 2), 2); // EOB len 6
    bw7b.push(rev(0b00, 2), 2); // dist[0] = len 1
    // Canonical codes for syms 64..=126 + 256 (64 codes of len 6: 0..63).
    let mut exp7 = Vec::with_capacity(600);
    for i in 0..600usize {
        let sym = i % 63;
        exp7.push((64 + sym) as u8);
        bw7b.push(rev(sym as u32, 6), 6);
    }
    bw7b.push(rev(63, 6), 6); // EOB
    let s7 = bw7b.finish();
    let mut out7 = vec![0u8; 640];
    let n7 = ld.deflate_decompress(&s7, &mut out7).unwrap();
    assert_eq!(&out7[..n7], &exp7[..]);
}

#[test]
fn test_compressor_remaining_branches_coverage() {
    let mut scratch = vec![0u8; 1 << 20];

    // 1. `dominant_literal_stats`: max_c * 9 >= n * 4 (between 44.5% and 49%) with distinct <= 96.
    let mut mid_skew = vec![0u8; 32_768];
    for (i, b) in mid_skew.iter_mut().enumerate() {
        *b = if i % 9 < 4 { 0x40 } else { (i % 60) as u8 };
    }
    for lvl in [4i32, 6, 7] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(&mid_skew);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, &mut scratch)
            .unwrap();
        assert_eq!(&scratch[..n], &mid_skew);
    }

    // 2. `tokenize_lazy_ht_inner` tail `have_prev && !lazy_win_better` (`L5161..5176`)
    // and `fast_delta` 5B dist > 8192 in tail (`L5151`).
    let mut tail_prev = Vec::with_capacity(600);
    for i in 0..600usize {
        tail_prev.push(((i * 37 + (i >> 3) * 19) & 0x7F) as u8);
    }
    // Emit a 16B match ending right at pos=328 (`misses=0` so `step=1` lands on `fast_end - 1 = 333`).
    let reset_pat: [u8; 16] = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x12, 0x23, 0x34, 0x45, 0x56, 0x67, 0x78, 0x19,
        0x2A,
    ];
    tail_prev[100..116].copy_from_slice(&reset_pat);
    tail_prev[312..328].copy_from_slice(&reset_pat);
    // Match of exact length 4 at `pos = 333 = fast_end - 1` (`L4` eff_lazy=7 defers into tail!).
    tail_prev[50..55].copy_from_slice(&[0x01, 0x7E, 0x02, 0x7D, 0x03]);
    tail_prev[333..338].copy_from_slice(&[0x01, 0x7E, 0x02, 0x7D, 0x04]);
    for lvl in [3i32, 4, 6] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(&tail_prev);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, &mut scratch)
            .unwrap();
        assert_eq!(&scratch[..n], &tail_prev);
    }

    // `fast_delta` 5B match dist > 8192 inside tail (`pos >= fast_limit`), plus dense delta at L6 (`hc_pick_req_chain`).
    let mut fd_tail = vec![0u8; 16_384];
    for (i, slot) in fd_tail.iter_mut().enumerate() {
        *slot = ((i.wrapping_mul(3) ^ (i >> 6)) & 0xFF) as u8;
    }
    for chunk in fd_tail.chunks_exact_mut(4) {
        chunk[0] = 0x10;
        chunk[1] = 0x20;
    }
    // Insert delta-friendly repeated 16B & 8B blocks in [1000..12000] to drive dense_ema through 64..128.
    let mut d_blk = [0u8; 24];
    for (j, b) in d_blk.iter_mut().enumerate() {
        *b = if j % 4 < 2 {
            0x10 + (j as u8 & 1) * 0x10
        } else {
            (j * 11 + 5) as u8
        };
    }
    for off in (1_000..6_000).step_by(48) {
        fd_tail[off..off + 24].copy_from_slice(&d_blk);
    }
    for off in (6_000..12_000).step_by(24) {
        fd_tail[off..off + 24].copy_from_slice(&d_blk);
    }
    let tail_off = fd_tail.len() - 200; // inside tail (> fast_limit = len - 266)
    fd_tail[100..105].copy_from_slice(&[0xF1, 0xF2, 0xF3, 0xF4, 0xF5]);
    fd_tail[tail_off..tail_off + 5].copy_from_slice(&[0xF1, 0xF2, 0xF3, 0xF4, 0xF5]);
    for lvl in [2i32, 4, 6] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(&fd_tail);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, &mut scratch)
            .unwrap();
        assert_eq!(&scratch[..n], &fd_tail);
    }

    // 3. `LazyHc` `mild_skew` (`ema_floor = 176`) at L7/L8/L9, `low_peak_norm` at L5..L9.
    let mut mild_78 = Vec::with_capacity(65_536);
    for i in 0..65_536usize {
        if (i % 100) < 55 {
            mild_78.push(0x4D);
        } else {
            mild_78.push(((i * 13) % 79) as u8);
        }
    }
    for k in (500..60_000).step_by(400) {
        for j in 0..24 {
            mild_78[k + j] = (j * 7 + 3) as u8;
        }
    }
    for lvl in [5i32, 6, 7, 8, 9] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(&mild_78);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, &mut scratch)
            .unwrap();
        assert_eq!(&scratch[..n], &mild_78);
    }

    // `low_peak_norm` (`130` distinct bytes, `!flat`) ramping match_ema/dense_ema slowly across L6 lazy steps.
    let mut low_peak = Vec::with_capacity(65_536);
    for i in 0..65_536usize {
        low_peak.push(((i * 29 + (i >> 6) * 17) % 132) as u8);
    }
    let mut lp_rep = [0u8; 16];
    for (j, b) in lp_rep.iter_mut().enumerate() {
        *b = ((j * 7 + 3) % 130) as u8;
    }
    low_peak[200..216].copy_from_slice(&lp_rep);
    // Mix 4B lazy matches (`[0..4]`) with 12B matches at increasing density so dense_ema traverses 72..88..112.
    for pos in (1_000..25_000).step_by(60) {
        low_peak[pos..pos + 12].copy_from_slice(&lp_rep[..12]);
        low_peak[pos + 24..pos + 28].copy_from_slice(&lp_rep[..4]);
        low_peak[pos + 25..pos + 33].copy_from_slice(&lp_rep[4..12]);
    }
    for pos in (25_000..55_000).step_by(28) {
        low_peak[pos..pos + 14].copy_from_slice(&lp_rep[..14]);
        low_peak[pos + 16..pos + 20].copy_from_slice(&lp_rep[..4]);
        low_peak[pos + 17..pos + 25].copy_from_slice(&lp_rep[4..12]);
    }
    for lvl in [5i32, 6, 7, 8, 9] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(&low_peak);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, &mut scratch)
            .unwrap();
        assert_eq!(&scratch[..n], &low_peak);
    }

    // 4. `L10..L12` BT paths: `bt_collect_matches` tail (`pos >= len - 262`):
    // (a) `l >= MAX_MATCH` non-RLE at `pos = len - 259`; (b) `l >= nice` with `w[cand+l] < w[pos+l]` in tail!
    let mut bt_cov = Vec::with_capacity(8_192);
    for i in 0..8_192usize {
        bt_cov.push(((i * 17 + (i >> 5) * 29) & 0xFF) as u8);
    }
    let mut block260 = [0u8; 260];
    for (j, b) in block260.iter_mut().enumerate() {
        *b = ((j * 31 + 11) & 0xFF) as u8;
    }
    bt_cov[200..460].copy_from_slice(&block260);
    let tail_259 = bt_cov.len() - 259; // inside bt_collect_matches tail (> fast_span_limit = len - 262), rem = 259!
    bt_cov[tail_259..tail_259 + 259].copy_from_slice(&block260[..259]);

    let mut bt_cov2 = Vec::with_capacity(4_096);
    for i in 0..4_096usize {
        bt_cov2.push(((i * 23 + (i >> 4) * 37) & 0xFF) as u8);
    }
    let mut blk100_lo = [0u8; 100];
    for (j, b) in blk100_lo.iter_mut().enumerate() {
        *b = ((j * 13 + 7) & 0xFF) as u8;
    }
    let mut blk100_hi = blk100_lo;
    blk100_hi[85] = blk100_lo[85].wrapping_add(20);
    bt_cov2[200..300].copy_from_slice(&blk100_lo);
    let tail_150 = bt_cov2.len() - 150; // inside tail, rem = 150 (< MAX_MATCH), nice = 64!
    bt_cov2[tail_150..tail_150 + 100].copy_from_slice(&blk100_hi);
    for lvl in [10i32, 11, 12] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        for buf in [&bt_cov, &bt_cov2] {
            let c = comp.deflate_compress_to_vec(buf);
            let n = LibdeflateDecompressor::new()
                .deflate_decompress(&c, &mut scratch)
                .unwrap();
            assert_eq!(&scratch[..n], &buf[..]);
        }
    }

    // 5. `L1` mode 3 (`distinct <= 24 && max_c * 2 >= n`) with >= 160 unmatchable bytes (`gap >= 96`).
    let mut m3_gap = vec![0u8; 4_096];
    for p in 0..100usize {
        m3_gap[p * 3] = 19;
        m3_gap[p * 3 + 1] = ((p / 18) + 1) as u8;
        m3_gap[p * 3 + 2] = ((p % 18) + 1) as u8;
    }
    let mut comp1 = LibdeflateCompressor::new(1).unwrap();
    let c1 = comp1.deflate_compress_to_vec(&m3_gap);
    let n1 = LibdeflateDecompressor::new()
        .deflate_decompress(&c1, &mut scratch)
        .unwrap();
    assert_eq!(&scratch[..n1], &m3_gap);
}

#[test]
fn test_round3_remaining_compressor_coverage() {
    let mut scratch = vec![0u8; 1 << 20];
    let roundtrip = |lvl: i32, data: &[u8], buf: &mut [u8]| {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let c = comp.deflate_compress_to_vec(data);
        let n = LibdeflateDecompressor::new()
            .deflate_decompress(&c, buf)
            .unwrap();
        assert_eq!(&buf[..n], data);
    };

    // 1. L1 mode 1 (`tokenize_greedy_ht_span_m1`) and mode 4 (`tokenize_greedy_ht_span_m4`).
    let mut m1 = vec![0u8; 40_960];
    let mut m4 = vec![0u8; 40_960];
    for i in 0..m1.len() {
        let r = i % 9;
        if r == 0 || r == 2 || r == 4 || r == 6 {
            m1[i] = 0xAA;
            m4[i] = 0x00;
        } else if r == 1 {
            m1[i] = 0x20 + ((i * 7 + (i >> 5)) % 130) as u8;
            m4[i] = 0x01;
        } else {
            m1[i] = 0x20 + ((i * 7 + (i >> 5)) % 130) as u8;
            m4[i] = 0x20 + ((i * 11 + (i >> 5)) % 130) as u8;
        }
    }
    for off in (400..16_000).step_by(300) {
        let pat5 = [0xAA, 0x31, 0xAA, 0x32, 0xAA, 0x33];
        m1[off..off + 6].copy_from_slice(&pat5);
        m1[off + 90..off + 95].copy_from_slice(&pat5[..5]);
        let pat5b = [0x00, 0x01, 0x00, 0x33, 0x00, 0x34];
        m4[off..off + 6].copy_from_slice(&pat5b);
        m4[off + 90..off + 95].copy_from_slice(&pat5b[..5]);
    }
    roundtrip(1, &m1, &mut scratch);
    roundtrip(1, &m4, &mut scratch);

    // 2. `tokenize_lazy_ht_span_text` (`alpha_mode == 2`, L2..L4): RLE >= 7 & > 260 (`rle_cont` + `next_pos > pos+2`) + 3B match.
    let mut text_cov = Vec::with_capacity(40_960);
    let tmpl = b"static inline int compute_val(int a, int b) { return (a ^ b) + 17; }\n";
    let mut added_long_rle = false;
    while text_cov.len() + 512 < 40_960 {
        text_cov.extend_from_slice(tmpl);
        if !added_long_rle && text_cov.len() >= 4_096 {
            text_cov.extend(std::iter::repeat_n(b'a', 320));
            added_long_rle = true;
        }
        if text_cov.len() % 512 < 80 {
            text_cov.extend_from_slice(b"aaaaaaaaaa");
            text_cov.extend_from_slice(b"qxz");
            for k in 0..48u8 {
                text_cov.push(b'A' + (k % 26));
            }
            text_cov.extend_from_slice(b"qxz!");
        }
    }
    for lvl in [2, 3, 4] {
        roundtrip(lvl, &text_cov, &mut scratch);
    }

    // 3. `tokenize_lazy_ht_span_2way`: non-ASCII narrow alphabet, near-zero !flat, fast_delta filter, and delta_flat across L2..L6.
    let mut narrow_nonascii = vec![0u8; 32_768];
    for (i, b) in narrow_nonascii.iter_mut().enumerate() {
        *b = if i % 8 == 0 {
            0x80
        } else {
            0x81 + ((i * 5 + (i >> 4)) % 27) as u8
        };
    }
    let mut dflat = vec![0u8; 32_768];
    for (i, b) in dflat.iter_mut().enumerate() {
        let s = ((i * 13 + (i >> 3) * 7) & 31) as i8 - 16;
        *b = s.cast_unsigned();
    }
    let mut nz_nonflat = vec![0u8; 40_000];
    for (i, b) in nz_nonflat.iter_mut().enumerate() {
        *b = if i % 9 == 0 {
            0x00
        } else if i % 10 == 0 {
            0x40 + ((i / 10) % 24) as u8
        } else {
            let v = (i * 7 + (i >> 4)) % 32;
            if v < 16 {
                v as u8
            } else {
                (240 + (v - 16)) as u8
            }
        };
    }
    let mut fd_filter = vec![0u8; 48_000];
    let mut fd_rng = 0x7711_5533u32;
    for b in &mut fd_filter {
        fd_rng ^= fd_rng << 13;
        fd_rng ^= fd_rng >> 17;
        fd_rng ^= fd_rng << 5;
        *b = (fd_rng % 17) as u8;
    }
    for off in (500..24_000).step_by(96) {
        for j in 0..8 {
            narrow_nonascii[off + j] = 0x80 + (j as u8 % 14);
            dflat[off + j] = (j as i8 - 4).cast_unsigned();
        }
    }
    // Anchor match right before a dist > 1024 4B match and dist > 8192 5B match so misses == 0 guarantees step == 1.
    fd_filter[13_800..13_810].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    fd_filter[14_000..14_010].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    fd_filter[14_010..14_012].copy_from_slice(&[12, 11]);
    fd_filter[14_012..14_017].copy_from_slice(&[0, 5, 10, 15, 1]);
    fd_filter[15_200..15_210].copy_from_slice(&[7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    fd_filter[15_400..15_410].copy_from_slice(&[7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    fd_filter[15_410..15_412].copy_from_slice(&[14, 13]);
    fd_filter[15_412..15_417].copy_from_slice(&[0, 5, 10, 15, 2]); // dist = 1400 in (1024, 2048]
    fd_filter[29_000..29_012].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    fd_filter[29_012..29_017].copy_from_slice(&[2, 7, 12, 4, 9]);
    fd_filter[30_600..30_610].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    fd_filter[30_610..30_612].copy_from_slice(&[14, 13]);
    fd_filter[30_612..30_617].copy_from_slice(&[2, 7, 12, 4, 9]); // dist = 1600 in (1024, 2048]
    for lvl in [2, 3, 4, 5, 6] {
        roundtrip(lvl, &narrow_nonascii, &mut scratch);
        roundtrip(lvl, &dflat, &mut scratch);
        roundtrip(lvl, &nz_nonflat, &mut scratch);
        roundtrip(lvl, &fd_filter, &mut scratch);
    }

    // 4. `hc_pick_req_chain` (L5..L9): dense_ema >= 88 && match_ema >= 56 with !skewed & allow_len3.
    let mut hc_dense = vec![0u8; 65_536];
    for (i, b) in hc_dense.iter_mut().enumerate() {
        *b = ((i * 37 + (i >> 6) * 23) % 140) as u8;
    }
    let seed_hc: [u8; 20] = core::array::from_fn(|j| ((j * 11 + 5) % 140) as u8);
    hc_dense[200..220].copy_from_slice(&seed_hc);
    for off in (1_000..60_000).step_by(24) {
        hc_dense[off..off + 18].copy_from_slice(&seed_hc[..18]);
    }
    let mut hc_lowpeak = vec![0u8; 65_536];
    for (i, b) in hc_lowpeak.iter_mut().enumerate() {
        *b = if i % 8 == 0 {
            0x80
        } else {
            0x81 + ((i * 31 + (i >> 5) * 19) % 85) as u8
        };
    }
    let seed_lp: [u8; 18] = core::array::from_fn(|j| 0x81 + ((j * 13 + 3) % 85) as u8);
    hc_lowpeak[200..218].copy_from_slice(&seed_lp);
    for off in (1_200..60_000).step_by(28) {
        hc_lowpeak[off..off + 16].copy_from_slice(&seed_lp[..16]);
    }
    for lvl in [5, 6, 7, 8, 9] {
        roundtrip(lvl, &hc_dense, &mut scratch);
        roundtrip(lvl, &hc_lowpeak, &mut scratch);
    }

    // 4b. `hc_pick_req_chain` with deferred short matches (`4..=5` bytes so `have_prev == true` at L5/L6)
    // and L6 `fast_delta_hc` dense clusters (`2952`).
    let mut hc_prev45 = vec![0u8; 48_000];
    for (i, b) in hc_prev45.iter_mut().enumerate() {
        *b = if i % 8 == 0 {
            0x80
        } else {
            0x81 + ((i * 29 + (i >> 4) * 17) % 85) as u8
        };
    }
    let seed8 = [0x80u8, 0x91, 0xA2, 0xB3, 0xC4, 0x85, 0x96, 0xA7];
    let seed4 = [0x83u8, 0x94, 0xA5, 0xB6];
    for off in (800..44_000).step_by(18) {
        hc_prev45[off..off + 8].copy_from_slice(&seed8);
        hc_prev45[off + 9..off + 13].copy_from_slice(&seed4);
    }
    let mut hc_fd6 = vec![0u8; 48_000];
    for (i, b) in hc_fd6.iter_mut().enumerate() {
        *b = ((i * 19 + (i >> 3) * 11) % 17) as u8;
    }
    let fd_seed9 = [0u8, 3, 6, 9, 12, 15, 2, 7, 11];
    for off in (600..44_000).step_by(36) {
        hc_fd6[off..off + 9].copy_from_slice(&fd_seed9);
    }
    let mut hc_mid = vec![0u8; 48_000];
    for (i, b) in hc_mid.iter_mut().enumerate() {
        *b = if i % 8 == 0 {
            0x80
        } else {
            0x81 + ((i * 31 + (i >> 4) * 17) % 85) as u8
        };
    }
    let mid_seed9 = [0x80u8, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0x82, 0x92, 0xA2];
    for off in (800..3_200).step_by(32) {
        hc_mid[off..off + 9].copy_from_slice(&mid_seed9);
    }
    let mid_seed7 = [0x80u8, 0x95, 0xA5, 0xB5, 0xC5, 0xD5, 0x85];
    for off in (3_400..36_000).step_by(40) {
        hc_mid[off..off + 7].copy_from_slice(&mid_seed7);
        hc_mid[off + 8..off + 12].copy_from_slice(&seed4);
    }
    for lvl in [5, 6] {
        roundtrip(lvl, &hc_prev45, &mut scratch);
        roundtrip(lvl, &hc_fd6, &mut scratch);
        roundtrip(lvl, &hc_mid, &mut scratch);
    }

    // 5. `L10..L12` BT: `skip_left > 0` with both `cw[m] < pw[m]` and `>` (`xor4 != 0`) and tail `pos = len - 258` with `l >= MAX_MATCH`.
    let mut bt_extra = vec![0u8; 8_192];
    for (i, b) in bt_extra.iter_mut().enumerate() {
        *b = ((i * 29 + (i >> 3) * 17) & 0xFF) as u8;
    }
    let long258: [u8; 258] = core::array::from_fn(|j| ((j * 41 + 9) & 0xFF) as u8);
    bt_extra[200..458].copy_from_slice(&long258);
    let tail_258 = bt_extra.len() - 258;
    bt_extra[tail_258..].copy_from_slice(&long258);
    let mut bt_big2 = vec![0u8; 192_000];
    let mut bz = 0xCAFE_1235u32;
    for b in &mut bt_big2 {
        bz ^= bz << 13;
        bz ^= bz >> 17;
        bz ^= bz << 5;
        *b = (bz & 0xFF) as u8;
    }
    for pos in (1_000..190_000).step_by(650) {
        if pos > 9_000 {
            let src = pos - 5_700;
            bt_big2.copy_within(src..src + 24, pos);
        }
    }
    for lvl in [10, 11, 12] {
        roundtrip(lvl, &bt_extra, &mut scratch);
        roundtrip(lvl, &bt_big2, &mut scratch);
    }

    // 6. Exercise `emit_sequences_slow` / `emit_sequences_fast` buffer-overflow boundaries (`OutputBufferTooSmall`).
    let mut ovf_in = Vec::with_capacity(2_048);
    let mut orng = 0xDEAD_BEEFu32;
    for k in 0..2_048usize {
        orng ^= orng << 13;
        orng ^= orng >> 17;
        orng ^= orng << 5;
        if (k % 128) >= 64 {
            ovf_in.push(ovf_in[k - 64]);
        } else {
            ovf_in.push((orng & 0xFF) as u8);
        }
    }
    let mut tiny_out = vec![0u8; 4_096];
    for lvl in [2, 6, 9, 12] {
        let mut comp = LibdeflateCompressor::new(lvl).unwrap();
        let exact = comp.deflate_compress(&ovf_in, &mut tiny_out).unwrap();
        for cap in 0..exact {
            assert!(
                comp.deflate_compress(&ovf_in, &mut tiny_out[..cap])
                    .is_err()
            );
        }
    }

    // 7. `deflate.rs` `slide_window` early return (`feed_input` while `strstart <= buf_half`),
    // `walk_match_chain` exhaustion + growing match `scan_end` update (`L721, L725`), and lazy `best_start >= max_len`.
    {
        use deflate_rs::deflate::{BitWriter, DeflateEngine};
        use deflate_rs::{Flush, Strategy, ZlibEncoder, zlib_decompress};

        let mut eng = DeflateEngine::new(4, 15, Strategy::Default).unwrap();
        let full_w = vec![0x5Au8; 65_536];
        assert_eq!(eng.feed_input(&full_w), 65_536);
        assert_eq!(eng.feed_input(&full_w[..128]), 0);

        let mut chain_in = Vec::with_capacity(8_192);
        let mut k = 0u8;
        while chain_in.len() + 32 < 8_192 {
            chain_in.extend_from_slice(&[1, 2, 3]);
            for j in 0..8u8 {
                chain_in.push(10u8.wrapping_add(k.wrapping_mul(7)).wrapping_add(j));
            }
            if k % 16 == 14 {
                chain_in.extend_from_slice(&[1, 2, 3, 11, 12, 13, 14, 15]);
            }
            k = k.wrapping_add(1);
        }
        let mut eng2 = DeflateEngine::new(4, 15, Strategy::Default).unwrap();
        let mut bw = BitWriter::new();
        eng2.feed_input(&chain_in);
        eng2.compress_step(&mut bw, true, true);
        bw.align_to_byte();
        assert_eq!(
            LibdeflateDecompressor::new()
                .deflate_decompress_to_vec(&bw.buf, chain_in.len())
                .unwrap(),
            chain_in
        );

        let mut tail3 = vec![0u8; 512];
        for (i, b) in tail3.iter_mut().enumerate() {
            *b = ((i * 53 + (i >> 3) * 19) & 0xFF) as u8;
        }
        tail3[100..104].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        tail3[508..511].copy_from_slice(&[0xAA, 0xBB, 0xCC]);
        let mut zenc = ZlibEncoder::new(6).unwrap();
        let mut zout = vec![0u8; 1024];
        let p = zenc.compress(&tail3, &mut zout, Flush::Finish).unwrap();
        assert_eq!(zlib_decompress(&zout[..p.produced]).unwrap(), tail3);

        // `inflate.rs:870` (`decode_fast` exiting with `finished_block == false` while `*out_pos + margin <= fast_limit`).
        let mut comp6 = LibdeflateCompressor::new(6).unwrap();
        let dyn_in: Vec<u8> = (0..8_192usize)
            .map(|i| ((i % 47) ^ (i >> 6)) as u8)
            .collect();
        let dyn_c = comp6.deflate_compress_to_vec(&dyn_in);
        let mut inf = deflate_rs::inflate::InflateEngine::new(15).unwrap();
        let mut inf_out = vec![0u8; 16_384];
        let mut ipos = 0usize;
        let mut opos = 0usize;
        while ipos < dyn_c.len() {
            let end = (ipos + 64).min(dyn_c.len());
            let (c, p, done) = inf
                .decompress(&dyn_c[ipos..end], &mut inf_out[opos..])
                .unwrap();
            ipos += c;
            opos += p;
            if done {
                break;
            }
            assert!(c > 0 || p > 0);
        }
        assert_eq!(&inf_out[..opos], &dyn_in[..]);
    }

    // 8. Additional Round-3 branch coverage:
    // `CopyInline` dist 8..=31 (`m > 112`), `chunk_has_skewed_window` (false & true at L2),
    // `LazyHt` `delta_flat + allow_len3` & `alpha_mode` variants across L2..L4,
    // and L11/L12 BT `skip_depth` hash4 collisions (`cw[m] < pw[m]`).
    {
        // CopyInline dist=16 len=120 (> 112) with large incompressible tail so `fast_loop` stays active.
        let mut ci120 = Vec::with_capacity(2_048);
        let mut cr = 0x9182_7364u32;
        let mut next_rand = || -> u8 {
            cr ^= cr << 13;
            cr ^= cr >> 17;
            cr ^= cr << 5;
            (cr & 0xFF) as u8
        };
        for _ in 0..128 {
            ci120.push(next_rand());
        }
        let blk16: [u8; 16] = core::array::from_fn(|j| 0xA0 + j as u8);
        for _ in 0..9 {
            ci120.extend_from_slice(&blk16);
        }
        ci120.extend_from_slice(&blk16[..8]); // match len = 136 (clamped/120+ at dist = 16)
        for _ in 0..1_024 {
            ci120.push(next_rand());
        }
        roundtrip(6, &ci120, &mut scratch);

        // Deterministic `chunk_has_skewed_window`: 12 distinct bytes (`min_len == 3` at L2),
        // nibble L1 divergence ~1024 (`800 < div <= 1400`), both non-skewed & skewed window.
        for skewed in [false, true] {
            let mut dv = vec![0u8; 49_152];
            for (i, b) in dv.iter_mut().enumerate() {
                let half2 = i >= 24_576;
                *b = if skewed && (30_720..32_768).contains(&i) {
                    0x81 + (i % 4) as u8
                } else if half2 && (i & 1) == 1 {
                    0x81 + (((i >> 1) % 4) << 4) as u8
                } else {
                    0x01 + (((i + (i >> 5)) % 8) << 4) as u8
                };
            }
            for off in (128..24_000).step_by(14) {
                dv[off..off + 8].copy_from_slice(&[0x01, 0x11, 0x21, 0x31, 0x41, 0x51, 0x61, 0x71]);
            }
            for off in (25_000..48_800).step_by(14) {
                if !skewed || !(30_700..32_800).contains(&off) {
                    dv[off..off + 8]
                        .copy_from_slice(&[0x01, 0x81, 0x21, 0x91, 0x41, 0xA1, 0x61, 0xB1]);
                }
            }
            roundtrip(2, &dv, &mut scratch);
        }

        // Near-zero flat with narrow alphabet (`delta_flat && allow_len3`) across L2..L4,
        // plus high-peak variants at L2 (`alpha_mode` 1, 3, 4, 5 coverage).
        for k in [8u32, 10, 12] {
            let mut df = vec![0u8; 32_768];
            let mut rng = 0x55AA_1234u32 ^ k;
            for b in &mut df {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *b = ((rng % (2 * k)) as u8).wrapping_sub(k as u8);
            }
            for off in (512..30_000).step_by(48) {
                for j in 0..8usize {
                    df[off + j] = (j as u8).wrapping_sub(4);
                }
            }
            for lvl in [2, 3, 4] {
                roundtrip(lvl, &df, &mut scratch);
            }
        }
        let mut skew_nz = vec![0u8; 32_768];
        let mut skew_mid = vec![0u8; 32_768];
        let mut skew_16 = vec![0u8; 32_768];
        for i in 0..32_768usize {
            let dom = (i % 5) < 2; // 40% peak
            skew_nz[i] = if dom {
                0x00
            } else {
                (((i * 7 + (i >> 5)) % 28) as u8).wrapping_sub(14)
            };
            skew_mid[i] = if dom {
                0x42
            } else {
                0x10 + ((i * 11 + (i >> 4)) % 12) as u8
            };
            skew_16[i] = if dom {
                0x80
            } else {
                0x81 + ((i * 7 + (i >> 5)) % 12) as u8
            };
        }
        roundtrip(2, &skew_nz, &mut scratch);
        roundtrip(2, &skew_mid, &mut scratch);
        roundtrip(2, &skew_16, &mut scratch);

        // Deterministic hash4_bt_u32 collision in `bt_collect_span` `skip_depth` (`cw[m] < pw[m]`).
        let mut p_lo = 0u32;
        let mut p_hi = 0u32;
        let mut seen_by_h = vec![0u32; 1 << 16];
        'find_coll: for a in 0x10u32..=0x1Fu32 {
            for b in 0u32..=0xFF {
                for c in 0u32..=0xFF {
                    let v = a | (b << 8) | (c << 16) | (0x44u32 << 24);
                    let h = ((v.wrapping_mul(0x1E35_A7BD)) >> 16) as usize;
                    let prev = seen_by_h[h];
                    if prev != 0 && (prev & 0xFF) < (v & 0xFF) {
                        p_lo = prev;
                        p_hi = v;
                        break 'find_coll;
                    }
                    seen_by_h[h] = v;
                }
            }
        }
        assert_ne!(p_lo, 0);
        let lo_bytes = p_lo.to_le_bytes();
        let hi_bytes = p_hi.to_le_bytes();
        let mut bt_coll = vec![0u8; 65_536];
        let mut br = 0xCAFE_BABEu32;
        for b in &mut bt_coll {
            br ^= br << 13;
            br ^= br >> 17;
            br ^= br << 5;
            *b = (br & 0xFF) as u8;
        }
        bt_coll[3_000..3_004].copy_from_slice(&lo_bytes);
        let mut blk_hi = [0u8; 258];
        for (j, ch) in blk_hi.chunks_exact_mut(4).enumerate() {
            if j == 2 {
                ch.copy_from_slice(&hi_bytes);
            } else {
                ch.copy_from_slice(&[0x22u8.wrapping_add(j as u8), 0xA1, 0xB2, 0xC3]);
            }
        }
        bt_coll[1_000..1_258].copy_from_slice(&blk_hi);
        bt_coll[5_000..5_258].copy_from_slice(&blk_hi);
        for lvl in [11, 12] {
            roundtrip(lvl, &bt_coll, &mut scratch);
        }

        // `chunk_has_skewed_window` true (`div <= 1400`, window `w=5` covers `34_377..35_401`, `nib[8] == 512 >= 420`).
        let mut dv_true = vec![0u8; 49_152];
        for (i, b) in dv_true.iter_mut().enumerate() {
            let half2 = i >= 24_576;
            *b = if (34_000..36_000).contains(&i) {
                if (i & 1) == 0 {
                    0x81 + ((i >> 1) % 4) as u8
                } else {
                    0x01 + (((i >> 1) % 8) << 4) as u8
                }
            } else if half2 && (i & 1) == 1 {
                0x81 + (((i >> 1) % 4) << 4) as u8
            } else {
                0x01 + (((i + (i >> 5)) % 8) << 4) as u8
            };
        }
        for off in (128..24_000).step_by(14) {
            dv_true[off..off + 8]
                .copy_from_slice(&[0x01, 0x11, 0x21, 0x31, 0x41, 0x51, 0x61, 0x71]);
        }
        for off in (25_000..48_800).step_by(14) {
            if !(33_980..36_020).contains(&off) {
                dv_true[off..off + 8]
                    .copy_from_slice(&[0x01, 0x81, 0x21, 0x91, 0x41, 0xA1, 0x61, 0xB1]);
            }
        }
        roundtrip(2, &dv_true, &mut scratch);

        // `emit_sequences_slow` literal-loop & bit-flush overflow boundaries (`2544, 2579, 2596`).
        let mut ovf_lit = Vec::with_capacity(2_048);
        for _ in 0..16 {
            ovf_lit.extend_from_slice(
                b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n",
            );
        }
        let mut or2 = 0x517C_C1B7u32;
        while ovf_lit.len() < 2_048 {
            or2 ^= or2 << 13;
            or2 ^= or2 >> 17;
            or2 ^= or2 << 5;
            ovf_lit.push((or2 & 0xFF) as u8);
        }
        let mut obuf = vec![0u8; 4_096];
        for lvl in [2, 6, 9, 12] {
            let mut comp = LibdeflateCompressor::new(lvl).unwrap();
            let exact = comp.deflate_compress(&ovf_lit, &mut obuf).unwrap();
            for cap in exact.saturating_sub(96)..exact {
                assert!(comp.deflate_compress(&ovf_lit, &mut obuf[..cap]).is_err());
            }
        }

        // `hc_pick_req_chain` intermediate `dense_ema in 88..111` at L5 & `fast_delta_hc` at L5.
        let mut hc_mid2 = vec![0u8; 48_000];
        for (i, b) in hc_mid2.iter_mut().enumerate() {
            *b = if i % 8 == 0 {
                0x80
            } else {
                0x81 + ((i * 31 + (i >> 4) * 19) % 85) as u8
            };
        }
        let seed8b = [0x80u8, 0x91, 0xA2, 0xB3, 0xC4, 0x85, 0x96, 0xA7];
        let seed4b = [0x83u8, 0x94, 0xA5, 0xB6];
        for off in (800..44_000).step_by(24) {
            hc_mid2[off..off + 8].copy_from_slice(&seed8b);
            hc_mid2[off + 11..off + 15].copy_from_slice(&seed4b);
        }
        let mut fd5 = vec![0u8; 48_000];
        for (i, ch) in fd5.chunks_exact_mut(4).enumerate() {
            ch[0] = 0x10;
            ch[1] = 0x20;
            ch[2] = ((i * 19) & 0xFF) as u8;
            ch[3] = ((i * 37 + (i >> 5)) & 0xFF) as u8;
        }
        for off in (800..44_000).step_by(32) {
            let blk = [0x10u8, 0x20, 0x33, 0x44, 0x10, 0x20, 0x55, 0x66];
            fd5[off..off + 8].copy_from_slice(&blk);
        }
        for lvl in [5, 6] {
            roundtrip(lvl, &hc_mid2, &mut scratch);
            roundtrip(lvl, &fd5, &mut scratch);
        }
    }
}
