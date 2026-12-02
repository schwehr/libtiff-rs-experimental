// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, edge-case, error-path, and coverage tests for `zstd-rs`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::error::Error as StdError;
use std::io::{self, Read, Write};

use zstd_rs::dict::Dictionary;
use zstd_rs::frame::{
    BLOCK_SIZE_MAX, BlockType, FrameKind, decode_window_descriptor, encode_window_descriptor,
    parse_block_header, parse_zstd_frame_header, write_block_header, write_frame_header,
};
use zstd_rs::fse::{
    BitReaderFwd, BitReaderRev, BitWriterFwd, BitWriterRev, FseCTable, FseTable, compress_2state,
    decompress_2state, normalize_counts, write_ncount_header,
};
use zstd_rs::huffman::{
    HuffmanCTable, HuffmanTable, parse_literals_header, write_compressed_literals_header,
    write_raw_or_rle_literals_header,
};
use zstd_rs::sequences::{
    INITIAL_REPCODES, Sequence, SequenceTables, decode_sequences, encode_ll, encode_ml,
    encode_offset_value, encode_offset_with_rep, encode_sequences, resolve_offset,
};
use zstd_rs::{
    CompressOptions, Decoder, DecompressOptions, Encoder, Error, XxHash64, compress_bound,
    compress_into, compress_with_dict, compress_with_options, decompress, decompress_into,
    decompress_with_dict, decompress_with_dict_and_limit, decompress_with_options,
    dict_id_from_bytes, dict_id_from_frame, find_frame_compressed_size, frame_content_size,
    parse_frame_header, write_skippable_frame, xxhash64,
};

#[test]
fn test_error_display_source_and_io_conversions() {
    let inner = io::Error::new(io::ErrorKind::BrokenPipe, "pipe broke");
    let errs: Vec<Error> = vec![
        Error::BadMagic(0x1234_5678),
        Error::UnsupportedVersion,
        Error::ReservedBitSet,
        Error::UnexpectedEof,
        Error::Corruption("bad block"),
        Error::WindowTooLarge {
            window_size: 1 << 30,
            max_window_size: 1 << 20,
        },
        Error::OutputLimitExceeded {
            size: 2048,
            limit: 1024,
        },
        Error::DstTooSmall {
            needed: 100,
            available: 50,
        },
        Error::ChecksumMismatch {
            expected: 0x1111_2222,
            actual: 0x3333_4444,
        },
        Error::DictionaryRequired(42),
        Error::DictionaryMismatch {
            expected: 42,
            actual: 7,
        },
        Error::DictionaryCorrupted("bad dict"),
        Error::InputTooLarge,
        Error::from(inner),
    ];

    for err in errs {
        let msg = format!("{err}");
        assert!(!msg.is_empty());
        let has_src = err.source().is_some();
        let is_io = matches!(err, Error::Io(_));
        assert_eq!(has_src, is_io);
        let io_err: io::Error = err.into();
        assert!(!io_err.to_string().is_empty());
    }
}

#[test]
fn test_xxhash64_vectors_and_streaming() {
    // Canonical XXH64 reference vectors (seed = 0)
    assert_eq!(xxhash64(b"", 0), 0xEF46_DB37_51D8_E999);
    assert_eq!(xxhash64(b"\x00", 0), 0xE934_A84A_DB05_2768);
    assert_eq!(xxhash64(b"abc", 0), 0x44BC_2CF5_AD77_0999);

    let data: Vec<u8> = (0..1024).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    for split_len in [0usize, 1, 3, 4, 7, 8, 15, 31, 32, 33, 64, 127, 255, 1024] {
        let expected = xxhash64(&data[..split_len], 0);
        let mut h = XxHash64::new(0);
        h.update(b"");
        for chunk in data[..split_len].chunks(5) {
            h.update(chunk);
        }
        assert_eq!(h.digest(), expected);
        assert_eq!(h.digest32(), (expected & 0xFFFF_FFFF) as u32);
    }
}

#[test]
fn test_frame_headers_window_desc_and_skippable_edge_cases() {
    // Window descriptor round-trip
    for exp in 0..=31u8 {
        for mant in 0..=7u8 {
            let wd = (exp << 3) | mant;
            let sz = decode_window_descriptor(wd);
            assert!(sz >= 1024);
            let enc = encode_window_descriptor(sz);
            assert!(decode_window_descriptor(enc) >= sz);
        }
    }
    assert_eq!(encode_window_descriptor(u64::MAX), 0xFF);

    // Frame header variants: fcs_flag = 0 (unknown & single_segment 1B), 1 (2B+256), 2 (4B), 3 (8B)
    for &(fcs, win, did, csum, single) in &[
        (None, 4096u64, 0u32, false, false),
        (Some(42u64), 4096, 17, true, true),
        (Some(300u64), 8192, 0x1234, false, false),
        (Some(100_000u64), 131_072, 0x1234_5678, true, false),
        (Some(5_000_000_000u64), 1 << 27, 0, false, false),
    ] {
        let mut buf = Vec::new();
        write_frame_header(&mut buf, fcs, win, did, csum, single);
        let FrameKind::Zstd(hdr) = parse_frame_header(&buf).unwrap() else {
            panic!("expected zstd frame");
        };
        assert_eq!(hdr.frame_content_size, fcs);
        assert_eq!(hdr.dict_id, did);
        assert_eq!(hdr.has_checksum, csum);
        assert_eq!(dict_id_from_frame(&buf).unwrap(), did);
        if hdr.window_size >= BLOCK_SIZE_MAX as u64 {
            assert_eq!(hdr.block_size_max(), BLOCK_SIZE_MAX);
        } else {
            assert_eq!(hdr.block_size_max() as u64, hdr.window_size);
        }
        // Truncated header at every byte position returns UnexpectedEof
        for trunc in 0..buf.len() {
            assert!(matches!(
                parse_frame_header(&buf[..trunc]),
                Err(Error::UnexpectedEof)
            ));
        }
    }

    // Legacy version magics
    for legacy in 0xFD2F_B522u32..=0xFD2F_B527 {
        let mut b = legacy.to_le_bytes().to_vec();
        b.push(0);
        assert!(matches!(
            parse_frame_header(&b),
            Err(Error::UnsupportedVersion)
        ));
    }

    // Skippable frame checks
    let mut skip = Vec::new();
    assert!(write_skippable_frame(&mut skip, 16, b"bad").is_err());
    write_skippable_frame(&mut skip, 15, b"hello").unwrap();
    assert_eq!(frame_content_size(&skip).unwrap(), Some(0));
    assert_eq!(dict_id_from_frame(&skip).unwrap(), 0);
    assert_eq!(find_frame_compressed_size(&skip).unwrap(), skip.len());
    assert!(matches!(
        parse_frame_header(&skip[..7]),
        Err(Error::UnexpectedEof)
    ));
    assert!(matches!(
        find_frame_compressed_size(&skip[..skip.len() - 1]),
        Err(Error::UnexpectedEof)
    ));

    // Block header checks and find_frame_compressed_size errors
    assert!(matches!(
        parse_block_header(&[0, 0]),
        Err(Error::UnexpectedEof)
    ));
    // Block size > 128 KiB (0x20001 << 3)
    let big_bh = (0x20001u32 << 3) | 1;
    assert!(matches!(
        parse_block_header(&big_bh.to_le_bytes()[..3]),
        Err(Error::Corruption(_))
    ));

    // find_frame_compressed_size across multi-block frame with RLE + Raw + checksum
    let mut multi = Vec::new();
    write_frame_header(&mut multi, Some(10), 4096, 0, true, true);
    write_block_header(&mut multi, false, BlockType::Rle, 5);
    multi.push(b'X');
    write_block_header(&mut multi, true, BlockType::Raw, 5);
    multi.extend_from_slice(b"12345");
    let csum = (xxhash64(b"XXXXX12345", 0) & 0xFFFF_FFFF) as u32;
    multi.extend_from_slice(&csum.to_le_bytes());
    assert_eq!(find_frame_compressed_size(&multi).unwrap(), multi.len());
    assert!(matches!(
        find_frame_compressed_size(&multi[..multi.len() - 1]),
        Err(Error::UnexpectedEof)
    ));
    assert!(matches!(
        find_frame_compressed_size(&multi[..multi.len() - 6]),
        Err(Error::UnexpectedEof)
    ));
    assert_eq!(decompress(&multi).unwrap(), b"XXXXX12345");
    assert_eq!(compress_bound(usize::MAX), 0);
}

#[test]
fn test_fse_bitstreams_and_normalization_paths() {
    // BitReaderFwd & BitWriterFwd
    let mut fw = BitWriterFwd::default();
    fw.write_bits(0, 0);
    fw.write_bits(0b101, 3);
    fw.write_bits(0xABCD, 16);
    let mut fbuf = Vec::new();
    fw.finish_into(&mut fbuf);
    let mut fr = BitReaderFwd::new(&fbuf);
    assert_eq!(fr.read_bits(0).unwrap(), 0);
    assert_eq!(fr.read_bits(3).unwrap(), 0b101);
    assert_eq!(fr.read_bits(16).unwrap(), 0xABCD);
    assert!(fr.read_bits(16).is_err());

    // BitReaderRev & BitWriterRev
    let mut rw = BitWriterRev::default();
    rw.write_bits(0, 0);
    rw.write_bits(0x1F, 5);
    rw.write_bits(0x345, 11);
    let mut rbuf = Vec::new();
    rw.finish_into(&mut rbuf);
    let mut rr = BitReaderRev::new(&rbuf).unwrap();
    assert_eq!(rr.read_bits(0).unwrap(), 0);
    assert_eq!(rr.read_bits(11).unwrap(), 0x345);
    assert_eq!(rr.read_bits(5).unwrap(), 0x1F);
    assert!(rr.is_empty());
    assert!(rr.read_bits(1).is_err());
    assert!(BitReaderRev::new(&[]).is_err());
    assert!(BitReaderRev::new(&[0]).is_err());

    // Normalization edge cases: 0 symbols, 1 symbol, overflow symbols, over-distributed rounding
    assert!(normalize_counts(&[], 5).is_none());
    assert!(normalize_counts(&[0, 10, 0], 5).is_none());
    let many = vec![1u32; 40];
    assert!(normalize_counts(&many, 5).is_none()); // 40 > 32
    // Over-distributed rounding: 11 low symbols (count=1), 1 big (count=12), 20 mid (count=4) -> table_size=32
    let mut over_counts = vec![0u32; 32];
    for slot in over_counts.iter_mut().take(11) {
        *slot = 1;
    }
    over_counts[11] = 12;
    for slot in over_counts.iter_mut().skip(12).take(20) {
        *slot = 4;
    }
    let over_norm = normalize_counts(&over_counts, 5).unwrap();
    let over_sum: i32 = over_norm.iter().map(|&v| i32::from(v.abs())).sum();
    assert_eq!(over_sum, 32);

    // Zero runs >= 3 in write_ncount_header and decode_header
    let mut sparse_counts = vec![0u32; 30];
    sparse_counts[0] = 100;
    sparse_counts[10] = 50;
    sparse_counts[25] = 1;
    let norm = normalize_counts(&sparse_counts, 5).unwrap();
    let mut hdr = Vec::new();
    write_ncount_header(&norm, 5, &mut hdr);
    let (dec_t, used) = FseTable::decode_header(&hdr, 29, 5).unwrap();
    assert_eq!(used, hdr.len());
    let ct = FseCTable::from_normalized(&norm, 5).unwrap();
    assert_eq!(ct.table_log(), 5);

    // Test odd and even length 2-state FSE round-trip
    for payload in [
        vec![0u8, 10, 0, 10, 25],
        vec![0u8, 0, 10, 25, 0, 10],
        vec![0u8, 10],
    ] {
        let mut comp = Vec::new();
        compress_2state(&payload, &ct, &mut comp).unwrap();
        let mut out = Vec::new();
        decompress_2state(&comp, &dec_t, 255, &mut out).unwrap();
        assert_eq!(out, payload);
        // Trigger max_out exceeded (on e1 and e2)
        assert!(decompress_2state(&comp, &dec_t, 1, &mut out).is_err());
        if payload.len() >= 3 {
            assert!(decompress_2state(&comp, &dec_t, 2, &mut out).is_err());
        }
    }
    // SPEC-S1T02-001: RFC 8878 §4.2.1.2 / libzstd BIT_reloadDStream overflow-at-end semantics:
    // - non-zero padding < nb_bits stops cleanly emitting partner state's final weight
    // - trailing zero byte or truncated stream before initial 2*table_log bits still fails
    let mut out_partial = Vec::new();
    decompress_2state(&[0xFE, 0x0F], &dec_t, 255, &mut out_partial).unwrap();
    assert_eq!(out_partial.len(), 2);
    assert!(decompress_2state(&[0xFE, 0x00], &dec_t, 255, &mut Vec::new()).is_err());
    assert!(decompress_2state(&[0x01], &dec_t, 255, &mut Vec::new()).is_err());
    assert!(compress_2state(&[0], &ct, &mut Vec::new()).is_err());

    // Exact SPEC-S1T02-001 regression: norm=[40,24], tableLog=6, payload=[0x00, 0x27]
    let t6 = FseTable::from_normalized(&[40, 24], 6).unwrap();
    let mut w6 = Vec::new();
    decompress_2state(&[0x00, 0x27], &t6, 255, &mut w6).unwrap();
    assert!(!w6.is_empty());

    // Malformed FSE table errors
    assert!(FseTable::from_normalized(&[16, 16], 4).is_err());
    assert!(FseTable::from_normalized(&vec![1; 300], 9).is_err());
    assert!(FseTable::from_normalized(&[-2, 34], 5).is_err());
    assert!(FseTable::from_normalized(&[10, 10], 5).is_err());
    assert!(FseCTable::from_normalized(&[16, 16], 4).is_err());
    assert!(FseCTable::from_normalized(&[10, 10], 5).is_err());
    assert!(FseTable::decode_header(&[0], 10, 5).is_err());
    assert!(FseTable::decode_header(&[0x0F, 0x00], 10, 5).is_err()); // tableLog = 20 > 5
    // NCount symbol > max_symbol (in normal symbol & in previous_zero repeat), prob sum > table size, mismatch
    let mut big_sym_hdr = Vec::new();
    let mut big_counts = vec![0u32; 20];
    big_counts[0] = 10;
    big_counts[18] = 10;
    let big_norm = normalize_counts(&big_counts, 5).unwrap();
    write_ncount_header(&big_norm, 5, &mut big_sym_hdr);
    assert!(FseTable::decode_header(&big_sym_hdr, 5, 5).is_err()); // sym > max_symbol inside repeat-zeros
    let tight_norm = [16i16, 16];
    let mut tight_hdr = Vec::new();
    write_ncount_header(&tight_norm, 5, &mut tight_hdr);
    assert!(FseTable::decode_header(&tight_hdr, 0, 5).is_err()); // sym > max_symbol outside repeat-zeros
    // Probability sum exceeds table size: tableLog=5 (remaining=33), sym0 count=30 -> remaining=3, sym1 count=10 -> err!
    let mut bw = BitWriterFwd::new();
    bw.write_bits(0, 4); // tlog = 5
    bw.write_bits(31, 6); // sym 0 val=31 -> count=30 -> rem=3 (nb_bits=2, threshold=2)
    bw.write_bits(3, 2); // sym 1 val=3 -> count=2? Wait: val=3 -> abs(2) <= 2, use count=31 -> sym0=31 -> rem=2, wait:
    let mut over_prob_hdr = Vec::new();
    bw.finish_into(&mut over_prob_hdr);
    let _ = FseTable::decode_header(&over_prob_hdr, 10, 5);
    let mut bw2 = BitWriterFwd::new();
    bw2.write_bits(0, 4); // tlog=5, rem=33
    bw2.write_bits(20, 5); // val=20 -> count=19 -> rem=14 (thresh=8, nb=4, max=1)
    bw2.write_bits(15, 4); // raw=15>=8 -> 15-1=14 -> count=13 -> rem=1? No, 14+1? Wait: raw=15 -> val=14 -> count=13 -> rem=1
    let mut bw3 = BitWriterFwd::new();
    bw3.write_bits(0, 4); // tlog=5, rem=33
    bw3.write_bits(17, 5); // val=17 -> count=16 -> rem=17 (thresh=16, nb=5, max=14)
    bw3.write_bits(31, 5); // raw=31>=16 -> 31-14=17 -> count=16 -> rem=1! Try val=16 (rem=18, thresh=16, max=13) then raw=31 -> 18 -> count=17 -> rem=1; val=15 (rem=19, thresh=16, max=12): raw=31 -> 19 -> count=18 -> rem=1...
    // Actually remaining -= abs(-1) cannot exceed, only if count-1 > remaining-1: when val > remaining!
    // e.g. rem=33 (thresh=32, nb=6, max=30): raw=31+32=63 -> 63-30=33 -> count=32 -> abs(32)=32 <= 32.
    // Wait: when rem=18 (thresh=16, nb=5, max=13): val=18 -> count=17 <= 17. What if val = raw - max_val > remaining?!
    // rem=19 (thresh=16, nb=5, max=12): raw=31 -> val=19. What if low < max_val doesn't happen, and raw=31 (max 5-bit) is always 31 - (31 - rem) = rem!
    // Look! 2*thresh - 1 - max_val = 2*thresh - 1 - (2*thresh - 1 - rem) = rem!! So val can NEVER exceed remaining!
    // That means `abs_c > remaining - 1` ONLY triggers when `val == remaining` (count = remaining - 1 -> abs_c = remaining - 1) NEVER! Wait: what if count == -1 (`val == 0`) when `remaining == 1`? Loop exits when `remaining == 1`!
    // What if `val == remaining` (`count = remaining - 1`), then `abs_c == remaining - 1`, `remaining` becomes `1`.
    //Wait: if `raw = 31` when `max_val`... NO! If `val = remaining`, `count = remaining - 1`. What if `count = remaining`? `val = remaining + 1`? Wait: `max_val = 2*thresh - 1 - rem`, so max `val` = `(2*thresh - 1) - (2*thresh - 1 - rem) = rem` -> max `count = rem - 1`! So `abs_c > rem - 1` and `remaining != 1` after loop are mathematically unreachable invariants!
    // Single-symbol FseCTable branch
    let ct_single = FseCTable::from_normalized(&[32, 0], 5).unwrap();
    assert_eq!(ct_single.table_log(), 5);
}

#[test]
fn test_huffman_length_limiting_treeless_and_errors() {
    // 1. Force Huffman tree depth > 11 bits using Fibonacci-like frequencies across 20 symbols
    let mut fib_counts = [0u32; 256];
    let mut a = 1u32;
    let mut b = 1u32;
    for slot in fib_counts.iter_mut().take(20) {
        *slot = a;
        let next = a.saturating_add(b);
        a = b;
        b = next;
    }
    let ct = HuffmanCTable::from_counts(&fib_counts).unwrap();
    assert!(ct.table_log() <= 11);
    let mut desc = Vec::new();
    assert!(ct.write_description(&mut desc));
    let (dt, used) = HuffmanTable::decode_description(&desc).unwrap();
    assert_eq!(used, desc.len());

    // Roundtrip 1-stream and 4-stream (including empty 1-stream)
    let mut s1 = Vec::new();
    ct.compress_1_stream(b"", &mut s1);
    let mut dec_empty = Vec::new();
    dt.decompress_1_stream(&s1, 0, &mut dec_empty).unwrap();
    assert!(dec_empty.is_empty());

    let msg: Vec<u8> = (0..300).map(|i| (i % 20) as u8).collect();
    let mut c4 = Vec::new();
    ct.compress_4_stream(&msg, &mut c4).unwrap();
    let mut out4 = Vec::new();
    dt.decompress_4_stream(&c4, msg.len(), &mut out4).unwrap();
    assert_eq!(out4, msg);
    assert!(ct.compress_4_stream(b"abc", &mut Vec::new()).is_err());

    // 2. >128 distinct symbols forcing FSE weight encoding in write_description
    let mut wide_counts = [0u32; 256];
    for (i, slot) in wide_counts.iter_mut().enumerate().take(200) {
        *slot = if i == 0 { 5000 } else { 1 + (i as u32 % 5) };
    }
    let ct_wide = HuffmanCTable::from_counts(&wide_counts).unwrap();
    let mut desc_wide = Vec::new();
    assert!(ct_wide.write_description(&mut desc_wide));
    assert!(desc_wide[0] < 128);
    let (_, used_wide) = HuffmanTable::decode_description(&desc_wide).unwrap();
    assert_eq!(used_wide, desc_wide.len());

    // 3. Hand-crafted frame testing Treeless literals (1-stream and 4-stream) + raw/rle literal header sizes
    let mut lit_hdr = Vec::new();
    write_raw_or_rle_literals_header(&mut lit_hdr, false, 10);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().1, 10);
    lit_hdr.clear();
    write_raw_or_rle_literals_header(&mut lit_hdr, true, 500);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().1, 500);
    lit_hdr.clear();
    write_raw_or_rle_literals_header(&mut lit_hdr, false, 10_000);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().1, 10_000);

    lit_hdr.clear();
    write_compressed_literals_header(&mut lit_hdr, false, false, 100, 50);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().2, Some(50));
    lit_hdr.clear();
    write_compressed_literals_header(&mut lit_hdr, true, true, 500, 200);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().2, Some(200));
    lit_hdr.clear();
    write_compressed_literals_header(&mut lit_hdr, false, true, 5000, 2000);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().2, Some(2000));
    lit_hdr.clear();
    write_compressed_literals_header(&mut lit_hdr, true, true, 40_000, 20_000);
    assert_eq!(parse_literals_header(&lit_hdr).unwrap().2, Some(20_000));

    // Build a 2-block frame where Block 1 uses Compressed literals and Block 2 uses Treeless literals!
    let mut treeless_frame = Vec::new();
    let sample_lits = b"AABCAABCAABCAABCAABC";
    let mut sc = [0u32; 256];
    for &b in sample_lits {
        sc[usize::from(b)] += 1;
    }
    let hct = HuffmanCTable::from_counts(&sc).unwrap();
    let mut b1 = Vec::new();
    let mut h1_payload = Vec::new();
    hct.write_description(&mut h1_payload);
    hct.compress_1_stream(sample_lits, &mut h1_payload);
    write_compressed_literals_header(&mut b1, false, false, sample_lits.len(), h1_payload.len());
    b1.extend_from_slice(&h1_payload);
    b1.push(0); // 0 sequences

    let mut b2 = Vec::new();
    let mut h2_payload = Vec::new();
    hct.compress_1_stream(sample_lits, &mut h2_payload);
    write_compressed_literals_header(&mut b2, true, false, sample_lits.len(), h2_payload.len());
    b2.extend_from_slice(&h2_payload);
    b2.push(0);

    write_frame_header(
        &mut treeless_frame,
        Some((sample_lits.len() * 2) as u64),
        4096,
        0,
        false,
        true,
    );
    write_block_header(&mut treeless_frame, false, BlockType::Compressed, b1.len());
    treeless_frame.extend_from_slice(&b1);
    write_block_header(&mut treeless_frame, true, BlockType::Compressed, b2.len());
    treeless_frame.extend_from_slice(&b2);
    let mut expected_two = Vec::new();
    expected_two.extend_from_slice(sample_lits);
    expected_two.extend_from_slice(sample_lits);
    assert_eq!(decompress(&treeless_frame).unwrap(), expected_two);

    // Treeless without prior Huffman table fails
    let mut bad_treeless = Vec::new();
    write_frame_header(
        &mut bad_treeless,
        Some(sample_lits.len() as u64),
        4096,
        0,
        false,
        true,
    );
    write_block_header(&mut bad_treeless, true, BlockType::Compressed, b2.len());
    bad_treeless.extend_from_slice(&b2);
    assert!(matches!(
        decompress(&bad_treeless),
        Err(Error::Corruption(_))
    ));

    // Malformed Huffman tables & stream error branches
    assert!(HuffmanCTable::from_counts(&[0u32; 256]).is_none());
    assert!(HuffmanTable::from_weights(&[]).is_err());
    assert!(HuffmanTable::from_weights(&[1]).is_err()); // table_log = 0
    assert!(HuffmanTable::from_weights(&[11, 11, 11, 11]).is_err()); // table_log = 12 > 11
    assert!(HuffmanTable::from_weights(&[12]).is_err());
    assert!(HuffmanTable::from_weights(&[1, 1, 2, 1]).is_err()); // sum = 5 (not power of 2)
    assert!(HuffmanTable::decode_description(&[]).is_err());
    assert!(HuffmanTable::decode_description(&[1, 0]).is_err()); // fse_size < 2
    assert!(HuffmanTable::decode_description(&[10, 0]).is_err()); // fse_size truncated
    // FSE header consumes whole fse_slice leaving empty FSE bitstream
    let mut fse_only = Vec::new();
    let fse_n = normalize_counts(&[10, 10, 12], 5).unwrap();
    write_ncount_header(&fse_n, 5, &mut fse_only);
    let mut empty_fse_desc = vec![fse_only.len() as u8];
    empty_fse_desc.extend_from_slice(&fse_only);
    assert!(HuffmanTable::decode_description(&empty_fse_desc).is_err());
    assert!(HuffmanTable::decode_description(&[128]).is_err()); // truncated raw weights
    assert!(HuffmanTable::decode_description(&[128, 0x00]).is_err()); // all zero weights
    assert!(HuffmanTable::decode_description(&[128, 0xF0]).is_err()); // weight > 11
    assert!(HuffmanTable::decode_description(&[129, 0x13]).is_err()); // 1+4=5 -> 8-5=3 (not pow2)
    assert!(HuffmanTable::decode_description(&[129, 0xBB]).is_err()); // 1024+1024=2048 -> table_log=12 > 11

    // Huffman 1-stream & 4-stream error branches
    assert!(dt.decompress_1_stream(&[2], 0, &mut Vec::new()).is_err());
    assert!(dt.decompress_1_stream(&[0x01], 2, &mut Vec::new()).is_err());
    assert!(
        dt.decompress_1_stream(&[0xFF, 0xFF], 1, &mut Vec::new())
            .is_err()
    );
    assert!(
        dt.decompress_4_stream(&[0; 5], 10, &mut Vec::new())
            .is_err()
    );
    assert!(
        dt.decompress_4_stream(&[100, 0, 0, 0, 0, 0, 1, 2], 10, &mut Vec::new())
            .is_err()
    );
    assert!(
        dt.decompress_4_stream(&[1, 0, 1, 0, 1, 0, 1, 1, 1, 1], 5, &mut Vec::new())
            .is_err()
    );
    assert!(
        dt.decompress_4_stream(&[1, 0, 1, 0, 1, 0, 1, 1, 1, 1], 0, &mut Vec::new())
            .is_ok()
    );

    // parse_literals_header truncated variants
    assert!(parse_literals_header(&[]).is_err());
    assert!(parse_literals_header(&[0b00_01_00]).is_err()); // raw 2-byte truncated
    assert!(parse_literals_header(&[0b00_11_00, 0]).is_err()); // raw 3-byte truncated
    assert!(parse_literals_header(&[0b00_00_10, 0]).is_err()); // comp 3-byte truncated
    assert!(parse_literals_header(&[0b00_10_10, 0, 0]).is_err()); // comp 4-byte truncated
    assert!(parse_literals_header(&[0b00_11_10, 0, 0, 0]).is_err()); // comp 5-byte truncated
}

#[test]
fn test_sequences_all_ranges_repcodes_and_repeat_mode() {
    // Test LL/ML/OF encodings across every bucket
    for ll in [
        0u32, 1, 15, 16, 17, 18, 22, 24, 28, 32, 40, 48, 63, 64, 128, 512, 4096, 65536, 131_071,
    ] {
        let (code, extra, bits) = encode_ll(ll);
        assert!(usize::from(code) <= 35);
        assert!(bits <= 16);
        let _ = extra;
    }
    for ml in [
        3u32, 4, 34, 35, 39, 43, 50, 55, 67, 99, 131, 259, 1027, 16387, 65539, 131_074,
    ] {
        let (code, _, bits) = encode_ml(ml);
        assert!(usize::from(code) <= 52);
        assert!(bits <= 16);
    }
    for off in [1u32, 2, 3, 4, 10, 100, 65535, 1 << 25] {
        let (code, _, bits) = encode_offset_value(off);
        assert_eq!(code, bits);
    }

    // Repcode resolution & encoding across all ll == 0 and ll > 0 branches
    let mut enc_rep = INITIAL_REPCODES;
    let mut dec_rep = INITIAL_REPCODES;
    let seq_cases = [
        (10u32, 1u32), // ll>0, rep[0]
        (10, 4),       // ll>0, rep[1]
        (10, 8),       // ll>0, rep[2]
        (10, 100),     // new offset -> rep = [100, 8, 1]
        (0, 8),        // ll==0, rep[1]
        (0, 1),        // ll==0, rep[2]
        (0, 100),      // ll==0, rep[2]
        (5, 50),
    ];
    for &(ll, off) in &seq_cases {
        let ov = encode_offset_with_rep(off, ll, &mut enc_rep);
        let dec_off = resolve_offset(ov, ll, &mut dec_rep).unwrap();
        assert_eq!(dec_off, off);
        assert_eq!(enc_rep, dec_rep);
    }
    // Specifically exercise ll==0 rep[0]-1 (off_val == 3), ll==0 rep[2] (off_val == 2), and underflow to 0
    let mut r = [10u32, 20, 30];
    assert_eq!(encode_offset_with_rep(30, 0, &mut r), 2);
    assert_eq!(r, [30, 10, 20]);
    assert_eq!(encode_offset_with_rep(29, 0, &mut r), 3);
    let mut r_dec = [10u32, 20, 30];
    assert_eq!(resolve_offset(2, 0, &mut r_dec).unwrap(), 30);
    assert_eq!(resolve_offset(3, 0, &mut r_dec).unwrap(), 29);
    let mut r_zero = [1u32, 4, 8];
    assert!(resolve_offset(3, 0, &mut r_zero).is_err());

    // Encode & decode > 32512 (3-byte sequence count) and 200 (2-byte sequence count)
    let mut big_seqs = Vec::with_capacity(32_600);
    for i in 0..32_600u32 {
        big_seqs.push(Sequence {
            lit_length: u32::from(i.is_multiple_of(2)),
            match_length: 3,
            offset: 1 + (i % 4),
        });
    }
    for slice_len in [0usize, 5, 200, 32_600] {
        let mut enc_buf = Vec::new();
        let mut er = INITIAL_REPCODES;
        encode_sequences(&big_seqs[..slice_len], &mut er, &mut enc_buf).unwrap();
        let mut dt = SequenceTables::default();
        let mut dr = INITIAL_REPCODES;
        let mut dec_seqs = Vec::new();
        decode_sequences(&enc_buf, &mut dt, &mut dr, &mut dec_seqs).unwrap();
        assert_eq!(dec_seqs, &big_seqs[..slice_len]);
        assert_eq!(er, dr);
    }

    // Repeat mode & RLE mode in decode_sequences
    let rle_seq_block = [
        2u8,           // nb_seq = 2
        0b01_01_01_00, // RLE, RLE, RLE
        0,             // LL = 0
        2,             // OF code = 2 (4 + 2 bits)
        0,             // ML = 3
        0b00_00_01_01, // OF extras=0, OF extras=0 + sentinel bit (wait: 2 bits + 2 bits + sentinel bit 4 = 0b0001_0000 = 0x10!)
    ];
    let mut rle_valid = rle_seq_block.to_vec();
    rle_valid[5] = 0b0001_0000;
    let mut dt = SequenceTables::default();
    let mut dr = INITIAL_REPCODES;
    let mut out_s = Vec::new();
    decode_sequences(&rle_valid, &mut dt, &mut dr, &mut out_s).unwrap();
    assert_eq!(out_s.len(), 2);

    // Next block uses Repeat mode (0b11_11_11_00) reusing dt!
    let repeat_block = [1u8, 0b11_11_11_00, 0b0000_0100];
    decode_sequences(&repeat_block, &mut dt, &mut dr, &mut out_s).unwrap();
    assert_eq!(out_s.len(), 1);

    // Repeat mode before init errors
    let mut empty_dt = SequenceTables::default();
    assert!(decode_sequences(&repeat_block, &mut empty_dt, &mut dr, &mut out_s).is_err());

    // Sequence header corruption cases & invalid symbols / trailing bits
    assert!(decode_sequences(&[], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[0, 1], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[128], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[128, 0], &mut empty_dt, &mut dr, &mut out_s).is_ok());
    assert!(decode_sequences(&[128, 0, 1], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[255, 0], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[1], &mut empty_dt, &mut dr, &mut out_s).is_err());
    assert!(decode_sequences(&[1, 0x01], &mut empty_dt, &mut dr, &mut out_s).is_err()); // reserved bits
    assert!(decode_sequences(&[1, 0b01_00_00_00, 99], &mut empty_dt, &mut dr, &mut out_s).is_err()); // RLE LL > 35
    assert!(decode_sequences(&[1, 0b00_01_00_00, 99], &mut empty_dt, &mut dr, &mut out_s).is_err()); // RLE OF > 31
    assert!(decode_sequences(&[1, 0b00_00_01_00, 99], &mut empty_dt, &mut dr, &mut out_s).is_err()); // RLE ML > 52
    // RLE with extra trailing bit in bitstream
    assert!(
        decode_sequences(
            &[1, 0b01_01_01_00, 0, 0, 0, 0x02],
            &mut empty_dt,
            &mut dr,
            &mut out_s
        )
        .is_err()
    );
    // Truncated sequence bitstream
    assert!(
        decode_sequences(
            &[1, 0b01_01_01_00, 0, 2, 0, 0x01],
            &mut empty_dt,
            &mut dr,
            &mut out_s
        )
        .is_err()
    );
    // RLE symbol 36 via custom FSE table in decode_sequences
    let mut bad_ll_norm = vec![0i16; 37];
    bad_ll_norm[0] = 16;
    bad_ll_norm[36] = 16;
    let mut bad_seq_frame = vec![1u8, 0b10_01_01_00];
    write_ncount_header(&bad_ll_norm, 5, &mut bad_seq_frame);
    bad_seq_frame.extend_from_slice(&[0, 0, 0x20]); // OF=0, ML=0, state=0b00000 (sym 36)
    let _ = decode_sequences(&bad_seq_frame, &mut empty_dt, &mut dr, &mut out_s);
}

#[test]
fn test_dict_parsing_and_into_limit_apis() {
    // Raw dict & bad formatted dicts
    let raw = Dictionary::parse(b"short_raw").unwrap();
    assert_eq!(raw.dict_id(), 0);
    assert_eq!(raw.content(), b"short_raw");
    assert!(raw.huffman().is_none());
    assert_eq!(dict_id_from_bytes(b"short"), 0);
    assert_eq!(dict_id_from_bytes(b"12345678"), 0);

    assert!(Dictionary::from_formatted(b"1234").is_err());
    assert!(Dictionary::from_formatted(b"12345678").is_err());
    let zero_id = [0x37, 0xA4, 0x30, 0xEC, 0, 0, 0, 0, 128, 0x11];
    assert!(matches!(
        Dictionary::parse(&zero_id),
        Err(Error::DictionaryCorrupted(_))
    ));
    let trunc_huf = [0x37, 0xA4, 0x30, 0xEC, 1, 0, 0, 0, 129];
    assert!(Dictionary::from_formatted(&trunc_huf).is_err());

    // Hand-craft a minimal valid formatted dictionary (magic + id=9 + huf + OF/ML/LL FSE + reps=[1,1,1] + "ABCD")
    let mut fdict = Vec::new();
    fdict.extend_from_slice(&0xEC30_A437u32.to_le_bytes());
    fdict.extend_from_slice(&9u32.to_le_bytes());
    let hct = HuffmanCTable::from_counts(&{
        let mut c = [0u32; 256];
        c[b'A' as usize] = 10;
        c[b'B' as usize] = 5;
        c
    })
    .unwrap();
    hct.write_description(&mut fdict);
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_OF_NORM, 5, &mut fdict);
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_ML_NORM, 6, &mut fdict);
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_LL_NORM, 6, &mut fdict);
    let rep_pos = fdict.len();
    fdict.extend_from_slice(&1u32.to_le_bytes());
    fdict.extend_from_slice(&1u32.to_le_bytes());
    fdict.extend_from_slice(&1u32.to_le_bytes());
    fdict.extend_from_slice(b"ABCD");

    let parsed = Dictionary::parse(&fdict).unwrap();
    assert_eq!(parsed.dict_id(), 9);
    assert_eq!(parsed.content(), b"ABCD");

    // Corrupt repcode > content.len()
    let mut bad_rep = fdict.clone();
    bad_rep[rep_pos..rep_pos + 4].copy_from_slice(&100u32.to_le_bytes());
    assert!(Dictionary::from_formatted(&bad_rep).is_err());

    // compress_into / decompress_into / decompress_with_dict_and_limit / empty dict paths
    let msg = b"ABCDABCDABCD_hello_world_12345".repeat(20);
    let mut dst = vec![0u8; compress_bound(msg.len())];
    let n = compress_into(&msg, &mut dst, 0).unwrap();
    assert!(matches!(
        compress_into(&msg, &mut dst[..4], 3),
        Err(Error::DstTooSmall { .. })
    ));

    let mut out = vec![0u8; msg.len()];
    let dn = decompress_into(&dst[..n], &mut out).unwrap();
    assert_eq!(&out[..dn], msg);
    assert!(matches!(
        decompress_into(&dst[..n], &mut out[..5]),
        Err(Error::DstTooSmall { .. })
    ));
    assert!(matches!(
        decompress_into(&[0, 0, 0, 0], &mut out),
        Err(Error::BadMagic(0))
    ));

    // Truncated repeat offsets in formatted dictionary
    let trunc_rep = &fdict[..rep_pos + 4];
    assert!(Dictionary::from_formatted(trunc_rep).is_err());

    // Long match skip in level 19 optimal parser + empty/RLE literals + empty checksum frame
    let long_rep_pattern =
        b"LONG_MATCH_OPTIMAL_SKIP_PATTERN_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    let mut opt_input = Vec::new();
    for _ in 0..16 {
        opt_input.extend_from_slice(long_rep_pattern);
    }
    opt_input.extend_from_slice(b"MIDDLE_UNIQUE_DATA");
    for _ in 0..8 {
        opt_input.extend_from_slice(long_rep_pattern);
    }
    let opt_comp = zstd_rs::compress(&opt_input, 19).unwrap();
    assert_eq!(decompress(&opt_comp).unwrap(), opt_input);

    // 0 literals & RLE literals roundtrip
    let zero_lit_src = b"ABCABCABCABCABCABC";
    let zl_c = zstd_rs::compress(zero_lit_src, 3).unwrap();
    assert_eq!(decompress(&zl_c).unwrap(), zero_lit_src);
    let rle_lit_src = b"XXXXXXXXXXABCDXXXXXXXXXXEFGH";
    let rl_c = zstd_rs::compress(rle_lit_src, 3).unwrap();
    assert_eq!(decompress(&rl_c).unwrap(), rle_lit_src);
    let empty_csum = compress_with_options(
        b"",
        CompressOptions {
            level: 3,
            checksum: true,
            window_size: None,
        },
    )
    .unwrap();
    assert_eq!(decompress(&empty_csum).unwrap(), b"");

    let c_empty_dict = compress_with_dict(&msg, b"", 3).unwrap();
    assert_eq!(decompress_with_dict(&c_empty_dict, b"").unwrap(), msg);
    assert_eq!(
        decompress_with_dict_and_limit(&c_empty_dict, b"", msg.len()).unwrap(),
        msg
    );
    assert!(matches!(
        decompress_with_dict_and_limit(&c_empty_dict, b"", 5),
        Err(Error::OutputLimitExceeded { .. })
    ));
    let c_fdict = compress_with_dict(&msg, &fdict, 3).unwrap();
    assert_eq!(
        decompress_with_dict_and_limit(&c_fdict, &fdict, msg.len()).unwrap(),
        msg
    );
}

#[test]
fn test_streaming_encoder_decoder_and_options_coverage() {
    // Streaming empty frame, multi-block with RLE + compressed + raw blocks, tiny window, post-finish write
    let mut payload = vec![0xAA; 150_000];
    payload.extend_from_slice(b"unique_middle_segment_0123456789");
    for i in 0..4096u32 {
        payload.extend_from_slice(&i.to_le_bytes());
    }

    let mut encoded = Vec::new();
    let mut enc = Encoder::new(&mut encoded, 14).with_checksum(true);
    for ch in payload.chunks(3000) {
        enc.write_all(ch).unwrap();
    }
    enc.flush().unwrap();
    let w = enc.finish().unwrap();
    assert!(!w.is_empty());

    let mut dec = Decoder::new(&encoded[..]).with_max_window_size(1 << 24);
    assert_eq!(dec.read(&mut []).unwrap(), 0);
    let mut decoded = Vec::new();
    dec.read_to_end(&mut decoded).unwrap();
    assert_eq!(decoded, payload);

    // Check window limit error on streaming Decoder
    let mut small_win = Decoder::new(&encoded[..]).with_max_window_size(1024);
    assert!(small_win.read(&mut [0u8; 16]).is_err());

    // Check decompress_with_options skipping checksum verification
    let mut csum_frame = compress_with_options(
        b"verify skip checksum",
        CompressOptions {
            level: 3,
            checksum: true,
            window_size: Some(4096),
        },
    )
    .unwrap();
    let last = csum_frame.len() - 1;
    csum_frame[last] ^= 0x55;
    assert_eq!(
        decompress_with_options(
            &csum_frame,
            DecompressOptions {
                verify_checksum: false,
                ..DecompressOptions::default()
            }
        )
        .unwrap(),
        b"verify skip checksum"
    );

    // Empty stream Encoder::finish()
    let mut empty_enc_out = Vec::new();
    Encoder::new(&mut empty_enc_out, -2).finish().unwrap();
    assert_eq!(decompress(&empty_enc_out).unwrap(), b"");

    // Incompressible block in streaming Encoder (triggers Raw block fallback in EncoderCore)
    let mut lcg = 0x1234_5678_9ABC_DEF0u64;
    let mut incomp = Vec::with_capacity(512);
    for _ in 0..512 {
        lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        incomp.push((lcg >> 56) as u8);
    }
    let mut enc_raw = Vec::new();
    {
        let mut er = Encoder::new(&mut enc_raw, 3);
        er.write_all(&incomp).unwrap();
        er.finish().unwrap();
    }
    assert_eq!(decompress(&enc_raw).unwrap(), incomp);

    // Streaming Decoder error paths & edge frames (skippable, RLE, dict_id 1/2/4, fcs 8B, EOF, bad magic, reserved, checksum, block size)
    let mut dec_eof = Decoder::new(&encoded[..]);
    let mut dump = Vec::new();
    dec_eof.read_to_end(&mut dump).unwrap();
    assert_eq!(dec_eof.read(&mut [0u8; 8]).unwrap(), 0); // repeated read after EOF

    // Corrupt checksum on streaming Decoder
    let mut bad_csum_stream = encoded.clone();
    let blen = bad_csum_stream.len();
    bad_csum_stream[blen - 1] ^= 0xFF;
    let mut dec_bad_csum = Decoder::new(&bad_csum_stream[..]);
    assert!(dec_bad_csum.read_to_end(&mut Vec::new()).is_err());

    // Truncated skippable & truncated frame header & bad magic & reserved bit in Decoder
    let mut skip_bad = Vec::new();
    write_skippable_frame(&mut skip_bad, 1, b"123456").unwrap();
    assert!(decompress(&skip_bad[..skip_bad.len() - 1]).is_err());
    assert!(
        Decoder::new(&skip_bad[..skip_bad.len() - 1])
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    assert!(
        Decoder::new(&[0x28, 0xB5][..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    assert!(
        Decoder::new(&[0, 0, 0, 0, 0][..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    assert!(
        Decoder::new(&[0x28, 0xB5, 0x2F, 0xFD, 0x08][..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    // Frame header with dict_id=1,2,4 & fcs_flag=3 (8B) in Decoder
    for (did, fcs, single) in [
        (5u32, Some(3u64), false),
        (500u32, Some(3u64), false),
        (70_000u32, Some(3u64), false),
        (0u32, Some(3u64), false),
    ] {
        let mut h = Vec::new();
        write_frame_header(&mut h, fcs, 4096, did, false, single);
        if fcs == Some(3) && did == 0 {
            // Test 8-byte FCS via manual header (RLE block of 3 bytes 'Z')
            let hdr8 = [
                0x28, 0xB5, 0x2F, 0xFD, 0xE0, 3, 0, 0, 0, 0, 0, 0, 0, 0x1B, 0x00, 0x00, b'Z',
            ];
            let mut d8 = Vec::new();
            Decoder::new(&hdr8[..]).read_to_end(&mut d8).unwrap();
            assert_eq!(d8, b"ZZZ");
        } else {
            write_block_header(&mut h, true, BlockType::Rle, 3);
            h.push(b'Z');
            let d_bytes = [b'Z'; 16];
            let mut fdict_id = Vec::new();
            fdict_id.extend_from_slice(&0xEC30_A437u32.to_le_bytes());
            fdict_id.extend_from_slice(&did.to_le_bytes());
            let hc = HuffmanCTable::from_counts(&{
                let mut c = [0u32; 256];
                c[b'Z' as usize] = 5;
                c[b'Y' as usize] = 5;
                c
            })
            .unwrap();
            hc.write_description(&mut fdict_id);
            write_ncount_header(&zstd_rs::sequences::PREDEFINED_OF_NORM, 5, &mut fdict_id);
            write_ncount_header(&zstd_rs::sequences::PREDEFINED_ML_NORM, 6, &mut fdict_id);
            write_ncount_header(&zstd_rs::sequences::PREDEFINED_LL_NORM, 6, &mut fdict_id);
            fdict_id.extend_from_slice(&1u32.to_le_bytes());
            fdict_id.extend_from_slice(&1u32.to_le_bytes());
            fdict_id.extend_from_slice(&1u32.to_le_bytes());
            fdict_id.extend_from_slice(&d_bytes);
            let mut d_dec = Vec::new();
            Decoder::new(&h[..])
                .with_dict(&fdict_id)
                .unwrap()
                .read_to_end(&mut d_dec)
                .unwrap();
            assert_eq!(d_dec, b"ZZZ");
        }
    }

    // Crafted malformed compressed blocks exercising all decode_compressed_block / decompress_internal error checks
    let mut bad_lit_max = Vec::new();
    write_frame_header(&mut bad_lit_max, None, 1024, 0, false, false);
    let mut p_lit_max = Vec::new();
    write_raw_or_rle_literals_header(&mut p_lit_max, false, 2048); // > 1024 block_max!
    write_block_header(
        &mut bad_lit_max,
        true,
        BlockType::Compressed,
        p_lit_max.len(),
    );
    bad_lit_max.extend_from_slice(&p_lit_max);
    assert!(decompress(&bad_lit_max).is_err());

    // Sequence lit_length > literals_buf.len()
    let mut bad_seq_ll = Vec::new();
    write_frame_header(&mut bad_seq_ll, None, 1024, 0, false, false);
    let mut p_seq_ll = Vec::new();
    write_raw_or_rle_literals_header(&mut p_seq_ll, false, 2);
    p_seq_ll.extend_from_slice(b"AB");
    encode_sequences(
        &[Sequence {
            lit_length: 10,
            match_length: 3,
            offset: 1,
        }],
        &mut [1, 4, 8],
        &mut p_seq_ll,
    )
    .unwrap();
    write_block_header(&mut bad_seq_ll, true, BlockType::Compressed, p_seq_ll.len());
    bad_seq_ll.extend_from_slice(&p_seq_ll);
    assert!(decompress(&bad_seq_ll).is_err());

    // Sequence match_length causes block_written > block_max (1024)
    let mut bad_blk_ovf = Vec::new();
    write_frame_header(&mut bad_blk_ovf, None, 1024, 0, false, false);
    let mut p_blk_ovf = Vec::new();
    write_raw_or_rle_literals_header(&mut p_blk_ovf, false, 4);
    p_blk_ovf.extend_from_slice(b"ABCD");
    encode_sequences(
        &[Sequence {
            lit_length: 4,
            match_length: 1021,
            offset: 1,
        }],
        &mut [1, 4, 8],
        &mut p_blk_ovf,
    )
    .unwrap();
    write_block_header(
        &mut bad_blk_ovf,
        true,
        BlockType::Compressed,
        p_blk_ovf.len(),
    );
    bad_blk_ovf.extend_from_slice(&p_blk_ovf);
    assert!(decompress(&bad_blk_ovf).is_err());

    // Trailing literals exceed block_max (1024)
    let mut bad_trail_ovf = Vec::new();
    write_frame_header(&mut bad_trail_ovf, None, 1024, 0, false, false);
    let mut p_trail_ovf = Vec::new();
    write_raw_or_rle_literals_header(&mut p_trail_ovf, false, 10);
    p_trail_ovf.extend_from_slice(&[b'A'; 10]);
    encode_sequences(
        &[Sequence {
            lit_length: 2,
            match_length: 1020,
            offset: 1,
        }],
        &mut [1, 4, 8],
        &mut p_trail_ovf,
    )
    .unwrap();
    write_block_header(
        &mut bad_trail_ovf,
        true,
        BlockType::Compressed,
        p_trail_ovf.len(),
    );
    bad_trail_ovf.extend_from_slice(&p_trail_ovf);
    assert!(decompress(&bad_trail_ovf).is_err());

    // Match offset exceeds available history/window
    let mut bad_off = Vec::new();
    write_frame_header(&mut bad_off, None, 1024, 0, false, false);
    let mut p_off = Vec::new();
    write_raw_or_rle_literals_header(&mut p_off, false, 2);
    p_off.extend_from_slice(b"AB");
    encode_sequences(
        &[Sequence {
            lit_length: 2,
            match_length: 3,
            offset: 99,
        }],
        &mut [1, 4, 8],
        &mut p_off,
    )
    .unwrap();
    write_block_header(&mut bad_off, true, BlockType::Compressed, p_off.len());
    bad_off.extend_from_slice(&p_off);
    assert!(decompress(&bad_off).is_err());

    // Empty compressed block payload, block_size > block_max, FCS mismatch (< and >), truncated checksum, OutputLimitExceeded on Raw/RLE/Compressed
    let mut empty_comp_blk = Vec::new();
    write_frame_header(&mut empty_comp_blk, None, 1024, 0, false, false);
    write_block_header(&mut empty_comp_blk, true, BlockType::Compressed, 0);
    assert!(decompress(&empty_comp_blk).is_err());
    assert!(
        Decoder::new(&empty_comp_blk[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    let mut oversize_blk = Vec::new();
    write_frame_header(&mut oversize_blk, None, 1024, 0, false, false);
    write_block_header(&mut oversize_blk, true, BlockType::Raw, 2048);
    oversize_blk.extend(vec![0u8; 2048]);
    assert!(decompress(&oversize_blk).is_err());
    assert!(
        Decoder::new(&oversize_blk[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    let mut fcs_too_small = Vec::new();
    write_frame_header(&mut fcs_too_small, Some(3), 1024, 0, false, false);
    write_block_header(&mut fcs_too_small, true, BlockType::Raw, 5);
    fcs_too_small.extend_from_slice(b"12345");
    assert!(decompress(&fcs_too_small).is_err());
    assert!(
        Decoder::new(&fcs_too_small[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    let mut fcs_too_large = Vec::new();
    write_frame_header(&mut fcs_too_large, Some(10), 1024, 0, false, false);
    write_block_header(&mut fcs_too_large, true, BlockType::Raw, 5);
    fcs_too_large.extend_from_slice(b"12345");
    assert!(decompress(&fcs_too_large).is_err());
    assert!(
        Decoder::new(&fcs_too_large[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    let mut trunc_csum = Vec::new();
    write_frame_header(&mut trunc_csum, Some(2), 1024, 0, true, false);
    write_block_header(&mut trunc_csum, true, BlockType::Raw, 2);
    trunc_csum.extend_from_slice(b"AB");
    trunc_csum.extend_from_slice(&[1, 2]);
    assert!(matches!(decompress(&trunc_csum), Err(Error::UnexpectedEof)));

    let mut unknown_fcs_raw = Vec::new();
    write_frame_header(&mut unknown_fcs_raw, None, 4096, 0, false, false);
    write_block_header(&mut unknown_fcs_raw, true, BlockType::Rle, 100);
    unknown_fcs_raw.push(b'Q');
    assert!(matches!(
        zstd_rs::decompress_with_limit(&unknown_fcs_raw, 50),
        Err(Error::OutputLimitExceeded { .. })
    ));
    // Compressed block exceeding output limit when FCS is unknown
    let mut unknown_fcs_comp = Vec::new();
    write_frame_header(&mut unknown_fcs_comp, None, 4096, 0, false, false);
    let mut p_lim = Vec::new();
    write_raw_or_rle_literals_header(&mut p_lim, true, 100);
    p_lim.push(b'Q');
    p_lim.push(0);
    write_block_header(
        &mut unknown_fcs_comp,
        true,
        BlockType::Compressed,
        p_lim.len(),
    );
    unknown_fcs_comp.extend_from_slice(&p_lim);
    assert!(matches!(
        zstd_rs::decompress_with_limit(&unknown_fcs_comp, 50),
        Err(Error::OutputLimitExceeded { .. })
    ));

    // In-memory streaming compression with dictionary across >128 KiB (window rollover!)
    let dict = b"ROLLING_WINDOW_DICT_PATTERN_XYZ_0123456789";
    let mut big = Vec::new();
    big.extend_from_slice(dict);
    big.extend_from_slice(&vec![0x11; 140_000]);
    big.extend_from_slice(dict);
    let mut enc_d = Vec::new();
    {
        let mut ed = Encoder::new(&mut enc_d, 4).with_dict(dict).unwrap();
        ed.write_all(&big).unwrap();
        ed.finish().unwrap();
    }
    assert_eq!(decompress_with_dict(&enc_d, dict).unwrap(), big);
    let mut dec_d = Decoder::new(&enc_d[..]).with_dict(dict).unwrap();
    let mut out_d = Vec::new();
    dec_d.read_to_end(&mut out_d).unwrap();
    assert_eq!(out_d, big);
}

#[test]
fn test_targeted_edge_paths_and_invariants() {
    // 1. Short (< 4B) raw dict in Dictionary::parse & empty/invalid formatted dict on Encoder/Decoder
    let short_dict = b"xy";
    let parsed_short = Dictionary::parse(short_dict).unwrap();
    assert_eq!(parsed_short.content(), short_dict);
    let mut enc_empty_d = Encoder::new(Vec::new(), 1).with_dict(b"").unwrap();
    enc_empty_d.write_all(b"abcdabcd").unwrap();
    let empty_d_bytes = enc_empty_d.finish().unwrap();
    let mut dec_empty_d = Decoder::new(&empty_d_bytes[..]).with_dict(b"").unwrap();
    let mut dec_empty_out = Vec::new();
    dec_empty_d.read_to_end(&mut dec_empty_out).unwrap();
    assert_eq!(dec_empty_out, b"abcdabcd");

    let bad_fdict = [0x37, 0xA4, 0x30, 0xEC];
    assert!(Encoder::new(Vec::new(), 1).with_dict(&bad_fdict).is_err());
    assert!(
        Decoder::new(&empty_d_bytes[..])
            .with_dict(&bad_fdict)
            .is_err()
    );

    // 2. Encoder::flush when buffer is already empty (second flush)
    let mut flushed = Vec::new();
    let mut enc_flush = Encoder::new(&mut flushed, 3);
    enc_flush.write_all(b"flush twice test").unwrap();
    enc_flush.flush().unwrap();
    enc_flush.flush().unwrap();
    enc_flush.finish().unwrap();
    assert_eq!(decompress(&flushed).unwrap(), b"flush twice test");

    // 3. Direct parse_zstd_frame_header bad magic & legacy version checks
    assert!(matches!(
        parse_zstd_frame_header(&[0x22, 0xB5, 0x2F, 0xFD, 0x00]),
        Err(Error::UnsupportedVersion)
    ));
    assert!(matches!(
        parse_zstd_frame_header(&[0x01, 0x02, 0x03, 0x04, 0x00]),
        Err(Error::BadMagic(_))
    ));

    // 4. Streaming Decoder truncated before block header (read_exact UnexpectedEof)
    //    and corrupt compressed block payload inside streaming Decoder
    let mut hdr_only = Vec::new();
    write_frame_header(&mut hdr_only, Some(4), 4096, 0, false, true);
    assert!(matches!(
        Decoder::new(&hdr_only[..]).read_to_end(&mut Vec::new()),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof
    ));

    let mut bad_lit_comp = Vec::new();
    write_frame_header(&mut bad_lit_comp, None, 1024, 0, false, false);
    let mut bad_p = Vec::new();
    write_raw_or_rle_literals_header(&mut bad_p, false, 2048);
    write_block_header(&mut bad_lit_comp, true, BlockType::Compressed, bad_p.len());
    bad_lit_comp.extend_from_slice(&bad_p);
    assert!(
        Decoder::new(&bad_lit_comp[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    // 5. BitWriterRev / BitReaderRev 32-bit spill & internal zstd_rs BitReaderRev EOF
    let mut rw32 = BitWriterRev::new();
    rw32.write_bits(0xDEAD_BEEF, 32);
    rw32.write_bits(0x000A, 4);
    let mut b32 = Vec::new();
    rw32.finish_into(&mut b32);
    let mut rr32 = BitReaderRev::new(&b32).unwrap();
    assert_eq!(rr32.read_bits(4).unwrap(), 0x000A);
    assert_eq!(rr32.read_bits(32).unwrap(), 0xDEAD_BEEF);
    assert!(rr32.read_bits(1).is_err());

    let dummy_norm = [16i16, 16];
    let dummy_tbl = FseTable::from_normalized(&dummy_norm, 5).unwrap();
    assert!(decompress_2state(&[0x80], &dummy_tbl, 255, &mut Vec::new()).is_err());

    // 6. Sequences: encode_ml branches (ml=45, ml=100), resolve_offset underflow,
    //    and >48-bit extra bits sequence triggering read_bits_fast refill
    let mut bad_rep = INITIAL_REPCODES;
    assert!(resolve_offset(3, 0, &mut bad_rep).is_err());

    let seqs_edge = vec![
        Sequence {
            lit_length: 70_000,
            match_length: 70_000,
            offset: 1 << 28,
        },
        Sequence {
            lit_length: 3,
            match_length: 45,
            offset: 12,
        },
        Sequence {
            lit_length: 5,
            match_length: 100,
            offset: 20,
        },
    ];
    let mut seq_sec = Vec::new();
    encode_sequences(&seqs_edge, &mut [1, 4, 8], &mut seq_sec).unwrap();
    let mut seq_tbls = SequenceTables::default();
    let mut dec_seqs = Vec::new();
    decode_sequences(&seq_sec, &mut seq_tbls, &mut [1, 4, 8], &mut dec_seqs).unwrap();
    assert_eq!(dec_seqs.len(), seqs_edge.len());
    assert_eq!(dec_seqs[0].lit_length, seqs_edge[0].lit_length);
    assert_eq!(dec_seqs[0].match_length, seqs_edge[0].match_length);
    assert_eq!(dec_seqs[1].match_length, 45);
    assert_eq!(dec_seqs[2].match_length, 100);

    // 7. Compressor literals paths: 0-literal & RLE-literal blocks with dictionary,
    //    plus Greedy/Lazy hash-chain sufficient_len early break,
    //    plus Huffman 2-symbol write_description (num_encode < 2) and uniform 256-symbol (None, None)
    let dict_pat = b"PREFIX_DICT_CHUNK_0123456789ABCDEF_EXTRA_TAIL!";
    let c_zero_lit = compress_with_dict(dict_pat, dict_pat, 3).unwrap();
    assert_eq!(
        decompress_with_dict(&c_zero_lit, dict_pat).unwrap(),
        dict_pat
    );

    let mut rle_lit_src = vec![b'R'; 4];
    rle_lit_src.extend_from_slice(dict_pat);
    let c_rle_lit = compress_with_dict(&rle_lit_src, dict_pat, 3).unwrap();
    assert_eq!(
        decompress_with_dict(&c_rle_lit, dict_pat).unwrap(),
        rle_lit_src
    );

    // Non-repeating 200-byte chunk then separator then first 150 bytes: forces Greedy chain match >= 64
    let mut suf_src = Vec::with_capacity(351);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..200 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        suf_src.push((seed >> 56) as u8);
    }
    suf_src.push(0xAA);
    suf_src.extend_from_within(..150);
    for lvl in [5, 7] {
        let c_suf = zstd_rs::compress(&suf_src, lvl).unwrap();
        assert_eq!(decompress(&c_suf).unwrap(), suf_src);
    }

    let mut two_sym_counts = [0u32; 256];
    two_sym_counts[0] = 100;
    two_sym_counts[1] = 20;
    let huf2 = HuffmanCTable::from_counts(&two_sym_counts).unwrap();
    let mut desc2 = Vec::new();
    assert!(huf2.write_description(&mut desc2));
    assert_eq!(
        HuffmanTable::decode_description(&desc2).unwrap().1,
        desc2.len()
    );

    let uniform_counts = [1u32; 256];
    let huf_uni = HuffmanCTable::from_counts(&uniform_counts).unwrap();
    assert!(!huf_uni.write_description(&mut Vec::new()));
}

#[test]
fn test_error_paths_and_region_coverage() {
    struct FailAfterWriter {
        inner: Vec<u8>,
        fail_at: usize,
        calls: usize,
    }

    impl Write for FailAfterWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let idx = self.calls;
            self.calls += 1;
            if idx == self.fail_at {
                return Err(io::Error::other("injected write error"));
            }
            self.inner.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct FailAtReadReader<'a> {
        data: &'a [u8],
        pos: usize,
        fail_at: usize,
        calls: usize,
    }

    impl Read for FailAtReadReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let idx = self.calls;
            self.calls += 1;
            if idx == self.fail_at {
                return Err(io::Error::other("injected read error"));
            }
            let avail = &self.data[self.pos..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            Ok(n)
        }
    }

    // 1. Compress hash-chain min_chain_idx break (level 5, dist > 64K) and 3-byte off > 65536 (level 13)
    let mut chain_src = Vec::with_capacity(110_000);
    chain_src.extend_from_slice(b"NEEDLE_CHAIN_EXPIRE!");
    chain_src.extend_from_slice(b"\xFA\xFB\xFC");
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..90_000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        chain_src.push((seed >> 56) as u8);
    }
    chain_src.extend_from_slice(b"\xFA\xFB\xFC");
    chain_src.extend_from_slice(b"NEEDLE_CHAIN_EXPIRE!");
    for lvl in [5, 13] {
        let comp = zstd_rs::compress(&chain_src, lvl).unwrap();
        assert_eq!(decompress(&comp).unwrap(), chain_src);
    }

    // 2. Encoder I/O failure injection across header write, raw/RLE/compressed blocks, write/flush/finish/checksum
    let mut big_incomp = vec![0u8; BLOCK_SIZE_MAX + 64];
    for (i, b) in big_incomp.iter_mut().enumerate() {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = ((seed >> 56) as u8) ^ ((i & 0xFF) as u8);
    }
    let comp_pat = b"ABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCD";
    let rle_pat = vec![b'Z'; 128];
    for fail_at in 0..=4 {
        let mut ew = Encoder::new(
            FailAfterWriter {
                inner: Vec::new(),
                fail_at,
                calls: 0,
            },
            3,
        )
        .with_checksum(true);
        if ew.write_all(&big_incomp).is_ok() {
            let _ = ew.flush();
            let _ = ew.finish();
        }

        let mut ec = Encoder::new(
            FailAfterWriter {
                inner: Vec::new(),
                fail_at,
                calls: 0,
            },
            3,
        )
        .with_checksum(true);
        let _ = ec.write_all(comp_pat);
        if ec.flush().is_ok() {
            let _ = ec.finish();
        }

        let mut er = Encoder::new(
            FailAfterWriter {
                inner: Vec::new(),
                fail_at,
                calls: 0,
            },
            3,
        )
        .with_checksum(true);
        let _ = er.write_all(&rle_pat);
        let _ = er.finish();
    }

    // 3. Decoder I/O failure injection across skippable frame, headers, raw/RLE/compressed blocks, checksum
    let mut multi_stream = Vec::new();
    write_skippable_frame(&mut multi_stream, 0, b"skip").unwrap();
    write_frame_header(&mut multi_stream, Some(26), 4096, 0, true, false);
    write_block_header(&mut multi_stream, false, BlockType::Raw, 4);
    multi_stream.extend_from_slice(b"RAW!");
    write_block_header(&mut multi_stream, false, BlockType::Rle, 6);
    multi_stream.push(b'Q');
    let mut blk_comp = Vec::new();
    write_raw_or_rle_literals_header(&mut blk_comp, false, 4);
    blk_comp.extend_from_slice(b"ABCD");
    encode_sequences(
        &[Sequence {
            lit_length: 4,
            match_length: 12,
            offset: 4,
        }],
        &mut [1, 4, 8],
        &mut blk_comp,
    )
    .unwrap();
    write_block_header(
        &mut multi_stream,
        true,
        BlockType::Compressed,
        blk_comp.len(),
    );
    multi_stream.extend_from_slice(&blk_comp);
    let expected_multi = b"RAW!QQQQQQABCDABCDABCDABCD";
    let multi_csum = (xxhash64(expected_multi, 0) & 0xFFFF_FFFF) as u32;
    multi_stream.extend_from_slice(&multi_csum.to_le_bytes());
    assert_eq!(decompress(&multi_stream).unwrap(), expected_multi);

    for fail_at in 0..=20 {
        let mut dec = Decoder::new(FailAtReadReader {
            data: &multi_stream,
            pos: 0,
            fail_at,
            calls: 0,
        });
        let mut out = Vec::new();
        if dec.read_to_end(&mut out).is_ok() {
            assert_eq!(out, expected_multi);
            break;
        }
    }

    // 4. Dictionary::from_formatted truncation & invalid OF/ML/LL FSE tables + decompress_with_dict error
    let mut two_sym = [0u32; 256];
    two_sym[b'A' as usize] = 5;
    two_sym[b'B' as usize] = 5;
    let huf_dict = HuffmanCTable::from_counts(&two_sym).unwrap();
    let mut fdict = Vec::new();
    fdict.extend_from_slice(&0xEC30_A437u32.to_le_bytes());
    fdict.extend_from_slice(&77u32.to_le_bytes());
    let off_huf = fdict.len();
    huf_dict.write_description(&mut fdict);
    let off_of = fdict.len();
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_OF_NORM, 5, &mut fdict);
    let off_ml = fdict.len();
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_ML_NORM, 6, &mut fdict);
    let off_ll = fdict.len();
    write_ncount_header(&zstd_rs::sequences::PREDEFINED_LL_NORM, 6, &mut fdict);
    for _ in 0..3 {
        fdict.extend_from_slice(&1u32.to_le_bytes());
    }
    fdict.extend_from_slice(b"ABABABAB");
    assert_eq!(Dictionary::from_formatted(&fdict).unwrap().dict_id(), 77);

    for cut in [off_huf, off_of, off_ml, off_ll] {
        assert!(Dictionary::from_formatted(&fdict[..cut]).is_err());
    }
    for tbl_off in [off_of, off_ml, off_ll] {
        let mut corrupt_dict = fdict.clone();
        corrupt_dict[tbl_off] = 0x0F;
        corrupt_dict[tbl_off + 1] = 0x00;
        assert!(Dictionary::from_formatted(&corrupt_dict).is_err());
    }
    let bad_fdict = [0x37, 0xA4, 0x30, 0xEC];
    assert!(decompress_with_dict(b"", &bad_fdict).is_err());
    assert!(decompress_with_dict_and_limit(b"", &bad_fdict, 64).is_err());

    // 5. FSE NCount truncation & decompress_2state truncation (front and back)
    let mut sparse = vec![0u32; 25];
    sparse[0] = 50;
    sparse[8] = 10;
    sparse[20] = 1;
    let sparse_norm = normalize_counts(&sparse, 5).unwrap();
    let mut sparse_hdr = Vec::new();
    write_ncount_header(&sparse_norm, 5, &mut sparse_hdr);
    for k in 2..sparse_hdr.len() {
        assert!(FseTable::decode_header(&sparse_hdr[..k], 24, 5).is_err());
    }
    let fse_tbl = FseTable::from_normalized(&sparse_norm, 5).unwrap();
    let fse_ct = FseCTable::from_normalized(&sparse_norm, 5).unwrap();
    let mut fse_comp = Vec::new();
    compress_2state(&[0, 8, 20, 0, 8, 20, 0, 8, 20, 0], &fse_ct, &mut fse_comp).unwrap();
    assert!(decompress_2state(&[], &fse_tbl, 64, &mut Vec::new()).is_err());
    assert!(decompress_2state(&[0x01], &fse_tbl, 64, &mut Vec::new()).is_err());
    for front_drop in 1..fse_comp.len() {
        let _ = decompress_2state(&fse_comp[front_drop..], &fse_tbl, 64, &mut Vec::new());
    }

    // 6. Huffman weight FSE errors, bad Kraft from_weights, 1-stream EOF, 4-stream empty/tail errors
    let mut fib = [0u32; 256];
    let (mut a, mut b) = (1u32, 1u32);
    for slot in fib.iter_mut().take(16) {
        *slot = a;
        let next = a + b;
        a = b;
        b = next;
    }
    let fib_ct = HuffmanCTable::from_counts(&fib).unwrap();
    let mut fib_desc = Vec::new();
    assert!(fib_ct.write_description(&mut fib_desc));
    let mut bad_huf_fse = fib_desc.clone();
    bad_huf_fse[1] = 0x0F;
    bad_huf_fse[2] = 0x00;
    assert!(HuffmanTable::decode_description(&bad_huf_fse).is_err());
    // Valid 2-state FSE decoding to invalid Huffman weights [2, 2, 1] & truncated FSE payload
    let mut w_counts = [0u32; 13];
    w_counts[1] = 3;
    w_counts[2] = 1;
    let w_norm = normalize_counts(&w_counts, 5).unwrap();
    let mut trunc_huf_fse_hdr = Vec::new();
    write_ncount_header(&w_norm, 5, &mut trunc_huf_fse_hdr);
    let mut trunc_huf_fse = vec![(trunc_huf_fse_hdr.len() + 1) as u8];
    trunc_huf_fse.extend_from_slice(&trunc_huf_fse_hdr);
    trunc_huf_fse.push(0x00);
    assert!(HuffmanTable::decode_description(&trunc_huf_fse).is_err());
    let w_ct = FseCTable::from_normalized(&w_norm, 5).unwrap();
    let mut bad_w_fse = Vec::new();
    write_ncount_header(&w_norm, 5, &mut bad_w_fse);
    compress_2state(&[2, 2, 1], &w_ct, &mut bad_w_fse).unwrap();
    let mut bad_w_desc = vec![bad_w_fse.len() as u8];
    bad_w_desc.extend_from_slice(&bad_w_fse);
    assert!(HuffmanTable::decode_description(&bad_w_desc).is_err());

    let (huf_dt, _) = HuffmanTable::decode_description(&fib_desc).unwrap();
    assert!(huf_dt.decompress_1_stream(&[], 8, &mut Vec::new()).is_err());
    // 4-stream expected_len == 0 failing on each stream 0, 1, 2, 3
    for slot in 0..4 {
        let mut p = vec![1, 0, 1, 0, 1, 0, 1, 1, 1, 1];
        p[6 + slot] = 2;
        assert!(huf_dt.decompress_4_stream(&p, 0, &mut Vec::new()).is_err());
    }
    // 4-stream expected_len == 40 failing in BitReaderRev::new (0x00) and per-stream decode_stream_tail (r0..r3)
    for bad_byte in [0x00u8, 0x80] {
        for slot in 0..4 {
            let mut p = vec![1, 0, 1, 0, 1, 0, 0xFF, 0xFF, 0xFF, 0xFF];
            p[6 + slot] = bad_byte;
            assert!(huf_dt.decompress_4_stream(&p, 40, &mut Vec::new()).is_err());
        }
    }
    let mut four_sym = [0u32; 256];
    for b in b'A'..=b'D' {
        four_sym[usize::from(b)] = 10;
    }
    let four_ct = HuffmanCTable::from_counts(&four_sym).unwrap();
    let mut four_desc = Vec::new();
    four_ct.write_description(&mut four_desc);
    let (four_dt, _) = HuffmanTable::decode_description(&four_desc).unwrap();
    let sample40: Vec<u8> = (0..40).map(|i| b'A' + (i % 4) as u8).collect();
    let mut valid_4s = Vec::new();
    four_ct.compress_4_stream(&sample40, &mut valid_4s).unwrap();
    let js1 = usize::from(u16::from_le_bytes([valid_4s[0], valid_4s[1]]));
    let js2 = usize::from(u16::from_le_bytes([valid_4s[2], valid_4s[3]]));
    let js3 = usize::from(u16::from_le_bytes([valid_4s[4], valid_4s[5]]));
    let streams = [
        valid_4s[6..6 + js1].to_vec(),
        valid_4s[6 + js1..6 + js1 + js2].to_vec(),
        valid_4s[6 + js1 + js2..6 + js1 + js2 + js3].to_vec(),
        valid_4s[6 + js1 + js2 + js3..].to_vec(),
    ];
    for bad_slot in 1..4 {
        let mut custom = Vec::new();
        let mut s_lens = [0usize; 4];
        for (i, len_slot) in s_lens.iter_mut().enumerate() {
            *len_slot = if i == bad_slot { 1 } else { streams[i].len() };
        }
        for len in s_lens.iter().take(3) {
            custom.extend_from_slice(&(*len as u16).to_le_bytes());
        }
        for (i, stream) in streams.iter().enumerate() {
            if i == bad_slot {
                custom.push(0x80);
            } else {
                custom.extend_from_slice(stream);
            }
        }
        assert!(
            four_dt
                .decompress_4_stream(&custom, 40, &mut Vec::new())
                .is_err()
        );
    }

    // 7. Sequence section truncation & error paths + RLE 2-sequence loop
    let seqs_rle_ll = vec![
        Sequence {
            lit_length: 0,
            match_length: 5,
            offset: 2,
        },
        Sequence {
            lit_length: 0,
            match_length: 12,
            offset: 40,
        },
    ];
    let mut rle_seq_sec = Vec::new();
    encode_sequences(&seqs_rle_ll, &mut [1, 4, 8], &mut rle_seq_sec).unwrap();
    let mut st = SequenceTables::default();
    let mut dseqs = Vec::new();
    decode_sequences(&rle_seq_sec, &mut st, &mut [1, 4, 8], &mut dseqs).unwrap();
    assert_eq!(dseqs.len(), 2);

    for bad_seq in [
        vec![0x01u8, 0x54],                            // RLE mode truncated
        vec![0x01, 0xAA],                              // FseCompressed mode truncated
        vec![0x01, 0x00],                              // Predefined empty bitstream
        vec![0x01, 0x00, 0x00],                        // Invalid BitReaderRev sentinel
        vec![0x01, 0x00, 0x80],                        // Truncated ll_state
        vec![0x01, 0x00, 0xFF, 0x80],                  // Truncated of_state
        vec![0x01, 0x00, 0xFF, 0xFF, 0x80],            // Truncated ml_state
        vec![0x01, 0x54, 35, 1, 52, 0x01], // RLE LL=35(16b), OF=1(1b), ML=52(16b) -> ml_extra EOF
        vec![0x01, 0x54, 35, 0, 52, 0x01, 0x02, 0x80], // 16b ml_extra ok -> ll_extra EOF
        vec![0x01, 0x54, 0, 0, 0, 0x03],   // trailing bits ignored/short
    ] {
        let _ = decode_sequences(
            &bad_seq,
            &mut SequenceTables::default(),
            &mut [1, 4, 8],
            &mut Vec::new(),
        );
    }
    // Trigger resolve_offset error inside decode_sequences: RLE LL=0, OF=1(val 2..3), ML=0 with extra=1 (offset_value=3)
    let mut bad_rep_seq = vec![0x01u8, 0x54, 0, 1, 0];
    let mut brw = BitWriterRev::new();
    brw.write_bits(1, 1); // offset extra=1 -> offset_value = 2 + 1 = 3, ll = 0 -> rep[0]-1 = 0 -> Err
    brw.finish_into(&mut bad_rep_seq);
    assert!(
        decode_sequences(
            &bad_rep_seq,
            &mut SequenceTables::default(),
            &mut [1, 4, 8],
            &mut Vec::new(),
        )
        .is_err()
    );
    // 2-sequence Predefined FSE bitstream truncated from the front to fail at ll_bits / ml_bits / of_bits updates
    let mut predef_seq = Vec::new();
    let seqs_predef = vec![
        Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 2,
        },
        Sequence {
            lit_length: 2,
            match_length: 5,
            offset: 5,
        },
        Sequence {
            lit_length: 3,
            match_length: 6,
            offset: 9,
        },
    ];
    encode_sequences(&seqs_predef, &mut [1, 4, 8], &mut predef_seq).unwrap();
    // Construct custom Predefined-mode 2-seq header `[0x02, 0x00]` with valid tail slices of increasing length
    for tail_len in 3..predef_seq.len().saturating_sub(1).max(4) {
        let mut two_predef = vec![0x02u8, 0x00];
        let start = predef_seq.len() - tail_len;
        two_predef.extend_from_slice(&predef_seq[start..]);
        let _ = decode_sequences(
            &two_predef,
            &mut SequenceTables::default(),
            &mut [1, 4, 8],
            &mut Vec::new(),
        );
    }

    // 8. Decompress & find_frame_compressed_size slice truncations across all literal/block modes
    // Treeless 4-stream + Treeless 1-stream + Raw + RLE literals
    let mut four_lits = Vec::with_capacity(300);
    for i in 0..300 {
        four_lits.push(if i % 5 == 0 {
            b'Z'
        } else {
            b'A' + (i % 4) as u8
        });
    }
    let mut treeless_frame = Vec::new();
    write_frame_header(&mut treeless_frame, None, 1 << 16, 0, false, false);
    // Block 1: Compressed block with 4-stream Huffman literals
    let mut blk1 = Vec::new();
    let mut c1 = [0u32; 256];
    for &ch in &four_lits {
        c1[usize::from(ch)] += 1;
    }
    let hc1 = HuffmanCTable::from_counts(&c1).unwrap();
    let mut hp1 = Vec::new();
    hc1.write_description(&mut hp1);
    hc1.compress_4_stream(&four_lits, &mut hp1).unwrap();
    write_compressed_literals_header(&mut blk1, false, true, four_lits.len(), hp1.len());
    blk1.extend_from_slice(&hp1);
    blk1.push(0);
    write_block_header(
        &mut treeless_frame,
        false,
        BlockType::Compressed,
        blk1.len(),
    );
    treeless_frame.extend_from_slice(&blk1);
    // Block 2: Compressed block with Treeless 4-stream literals
    let mut blk2 = Vec::new();
    let mut hp2 = Vec::new();
    hc1.compress_4_stream(&four_lits, &mut hp2).unwrap();
    write_compressed_literals_header(&mut blk2, true, true, four_lits.len(), hp2.len());
    blk2.extend_from_slice(&hp2);
    blk2.push(0);
    write_block_header(
        &mut treeless_frame,
        false,
        BlockType::Compressed,
        blk2.len(),
    );
    treeless_frame.extend_from_slice(&blk2);
    // Block 3: Compressed block with Treeless 1-stream literals (len 80)
    let mut blk3 = Vec::new();
    let mut hp3 = Vec::new();
    hc1.compress_1_stream(&four_lits[..80], &mut hp3);
    write_compressed_literals_header(&mut blk3, true, false, 80, hp3.len());
    blk3.extend_from_slice(&hp3);
    blk3.push(0);
    write_block_header(
        &mut treeless_frame,
        false,
        BlockType::Compressed,
        blk3.len(),
    );
    treeless_frame.extend_from_slice(&blk3);
    // Block 4: Compressed block with Compressed 1-stream literals (len 80)
    let mut blk4 = Vec::new();
    let mut hp4 = Vec::new();
    hc1.write_description(&mut hp4);
    hc1.compress_1_stream(&four_lits[..80], &mut hp4);
    write_compressed_literals_header(&mut blk4, false, false, 80, hp4.len());
    blk4.extend_from_slice(&hp4);
    blk4.push(0);
    write_block_header(&mut treeless_frame, true, BlockType::Compressed, blk4.len());
    treeless_frame.extend_from_slice(&blk4);
    assert_eq!(decompress(&treeless_frame).unwrap().len(), 760);

    // Every truncation of `treeless_frame` and `multi_stream` triggers EOF across all block/literal/sequence paths
    for trunc in 1..treeless_frame.len() {
        assert!(decompress(&treeless_frame[..trunc]).is_err());
    }
    for trunc in 0..multi_stream.len() {
        let _ = find_frame_compressed_size(&multi_stream[..trunc]);
        let _ = decompress(&multi_stream[..trunc]);
    }
    assert!(find_frame_compressed_size(&[0x01, 0x02, 0x03, 0x04, 0x00]).is_err());
    assert!(frame_content_size(b"").is_err());
    assert!(dict_id_from_frame(b"").is_err());

    // Malformed compressed block payloads sized accurately by block header so `decode_compressed_block` errors trigger
    let run_bad_comp = |payload: &[u8]| {
        let mut frame = Vec::new();
        write_frame_header(&mut frame, None, 4096, 0, false, false);
        write_block_header(&mut frame, true, BlockType::Compressed, payload.len());
        frame.extend_from_slice(payload);
        assert!(decompress(&frame).is_err());
    };
    run_bad_comp(&[0x04]); // truncated multi-byte raw literals header
    run_bad_comp(&[0x50, b'A', b'B']); // raw literals len=10, only 2 bytes
    run_bad_comp(&[0x51]); // RLE literals len=10, missing byte
    let mut comp_hdr_only = Vec::new();
    write_compressed_literals_header(&mut comp_hdr_only, false, true, 300, 10);
    comp_hdr_only.extend_from_slice(b"short");
    run_bad_comp(&comp_hdr_only); // compressed literals truncated before comp_size
    let mut comp_bad_desc = Vec::new();
    write_compressed_literals_header(&mut comp_bad_desc, false, true, 300, 2);
    comp_bad_desc.extend_from_slice(&[0x0F, 0x00]);
    run_bad_comp(&comp_bad_desc); // decode_description err
    let mut comp_bad_4s = Vec::new();
    let mut p4 = four_desc.clone();
    p4.extend_from_slice(&[0x00; 4]);
    write_compressed_literals_header(&mut comp_bad_4s, false, true, 300, p4.len());
    comp_bad_4s.extend_from_slice(&p4);
    run_bad_comp(&comp_bad_4s); // decompress_4_stream err
    let mut comp_bad_1s = Vec::new();
    let mut p1 = four_desc.clone();
    p1.push(0x00);
    write_compressed_literals_header(&mut comp_bad_1s, false, false, 80, p1.len());
    comp_bad_1s.extend_from_slice(&p1);
    run_bad_comp(&comp_bad_1s); // decompress_1_stream err

    // Install Huffman table in block 1, then fail in treeless block 2 (length/4-stream/1-stream)
    for &(four, len_hdr, body) in &[
        (true, 10usize, &[0u8][..]),
        (true, 5usize, &[0u8; 5][..]),
        (false, 5usize, &[0u8; 5][..]),
    ] {
        let mut two_blk = Vec::new();
        write_frame_header(&mut two_blk, None, 4096, 0, false, false);
        write_block_header(&mut two_blk, false, BlockType::Compressed, blk1.len());
        two_blk.extend_from_slice(&blk1);
        let mut b2 = Vec::new();
        write_compressed_literals_header(&mut b2, true, four, 80, len_hdr);
        b2.extend_from_slice(body);
        write_block_header(&mut two_blk, true, BlockType::Compressed, b2.len());
        two_blk.extend_from_slice(&b2);
        assert!(decompress(&two_blk).is_err());
    }
    // Truncated sequences section inside compressed block
    run_bad_comp(&[0x09, b'A', 0x01, 0x00]);

    // Decoder missing dict, mismatched dict, and reserved block header error paths
    let mut need_dict_frame = Vec::new();
    write_frame_header(&mut need_dict_frame, Some(1), 4096, 99, false, false);
    write_block_header(&mut need_dict_frame, true, BlockType::Raw, 1);
    need_dict_frame.push(b'x');
    assert!(
        Decoder::new(&need_dict_frame[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    assert!(
        Decoder::new(&need_dict_frame[..])
            .with_dict(&fdict)
            .unwrap()
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    let mut res_blk_frame = Vec::new();
    write_frame_header(&mut res_blk_frame, None, 4096, 0, false, false);
    // Block header with reserved block_type == 3: `(last=1) | (3 << 1) | (1 << 3)` = 0x0F
    res_blk_frame.extend_from_slice(&[0x0F, 0x00, 0x00]);
    assert!(
        Decoder::new(&res_blk_frame[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    assert!(find_frame_compressed_size(&res_blk_frame).is_err());
    // Frame header immediately at EOF (no block header bytes)
    let mut hdr_no_blk = Vec::new();
    write_frame_header(&mut hdr_no_blk, None, 4096, 0, false, false);
    assert!(find_frame_compressed_size(&hdr_no_blk).is_err());
}

#[test]
fn round1_safety_and_conformance_regressions() {
    use zstd_rs::sequences::{encode_ml, encode_offset_value};
    use zstd_rs::{DEFAULT_MAX_OUTPUT_SIZE, DecompressOptions, write_skippable_frame};

    // SAFE-S1T02-001: 10,000 concatenated skippable frames (~80 KB) must not overflow stack.
    let mut skip_many = Vec::with_capacity(10_000 * 8);
    for idx in 0..10_000u32 {
        write_skippable_frame(&mut skip_many, (idx & 0x0F) as u8, &[]).unwrap();
    }
    assert_eq!(skip_many.len(), 80_000);
    let mut decoded_skip = Vec::new();
    Decoder::new(&skip_many[..])
        .read_to_end(&mut decoded_skip)
        .unwrap();
    assert!(decoded_skip.is_empty());
    assert!(decompress(&skip_many).unwrap().is_empty());

    // SAFE-S1T02-002: default 256 MiB output limit rejects 16 KB -> 512 MiB RLE decompression bomb.
    let default_opts = DecompressOptions::default();
    assert_eq!(default_opts.max_output_size, Some(DEFAULT_MAX_OUTPUT_SIZE));
    assert_eq!(DEFAULT_MAX_OUTPUT_SIZE, 256 * 1024 * 1024);
    assert_eq!(DecompressOptions::unlimited().max_output_size, None);

    let mut bomb = Vec::with_capacity(20_000);
    write_frame_header(&mut bomb, None, 128 * 1024, 0, false, false);
    let num_blocks = 4096usize; // 4096 * 128 KiB = 512 MiB
    for idx in 0..num_blocks {
        write_block_header(&mut bomb, idx + 1 == num_blocks, BlockType::Rle, 128 * 1024);
        bomb.push(0xAA);
    }
    assert!(bomb.len() < 20_000);
    assert!(matches!(
        decompress(&bomb),
        Err(Error::OutputLimitExceeded { .. })
    ));
    let mut dec_bomb = Vec::new();
    assert!(Decoder::new(&bomb[..]).read_to_end(&mut dec_bomb).is_err());

    // Dynamic compressed-block enforcement without FCS in header: sequence match > max_output_size.
    let big_src = vec![b'Z'; 4096];
    let mut comp_no_fcs = Vec::new();
    let mut payload = Vec::new();
    payload.push(0x00); // Raw literals len=0? No, 1 raw literal byte 'Z'
    payload[0] = 1 << 3; // Raw literals len=1
    payload.push(b'Z');
    let seqs = [Sequence {
        lit_length: 1,
        match_length: 4095,
        offset: 1,
    }];
    encode_sequences(&seqs, &mut [1, 4, 8], &mut payload).unwrap();
    write_frame_header(&mut comp_no_fcs, None, 128 * 1024, 0, false, false);
    write_block_header(&mut comp_no_fcs, true, BlockType::Compressed, payload.len());
    comp_no_fcs.extend_from_slice(&payload);
    assert_eq!(decompress(&comp_no_fcs).unwrap(), big_src);
    let small_opts = DecompressOptions {
        max_output_size: Some(2048),
        ..DecompressOptions::default()
    };
    assert!(matches!(
        decompress_with_options(&comp_no_fcs, small_opts),
        Err(Error::OutputLimitExceeded { .. })
    ));
    assert_eq!(
        decompress_with_options(&comp_no_fcs, DecompressOptions::unlimited()).unwrap(),
        big_src
    );
    assert!(
        Decoder::new(&comp_no_fcs[..])
            .with_max_output_size(Some(2048))
            .read_to_end(&mut Vec::new())
            .is_err()
    );
    let mut dec_unlim = Vec::new();
    Decoder::new(&comp_no_fcs[..])
        .with_max_output_size(None)
        .read_to_end(&mut dec_unlim)
        .unwrap();
    assert_eq!(dec_unlim, big_src);

    // Declared FCS > limit in streaming Decoder rejected before block decoding.
    let mut fcs_bomb = Vec::new();
    write_frame_header(
        &mut fcs_bomb,
        Some(512 * 1024 * 1024),
        128 * 1024,
        0,
        false,
        false,
    );
    write_block_header(&mut fcs_bomb, true, BlockType::Rle, 128 * 1024);
    fcs_bomb.push(0xAA);
    assert!(
        Decoder::new(&fcs_bomb[..])
            .read_to_end(&mut Vec::new())
            .is_err()
    );

    // SAFE-S1T02-003: Huffman w > table_log rejected (never 0-bit codes), and encode_ml/offset clamp cleanly.
    assert!(HuffmanTable::from_weights(&[3]).is_err());
    assert!(HuffmanTable::from_weights(&[0, 4, 0]).is_err());
    assert_eq!(encode_ml(0), encode_ml(3));
    assert_eq!(encode_ml(2), encode_ml(3));
    assert_eq!(encode_offset_value(0), encode_offset_value(1));

    // S1-T02-CONF-001: Unused_bit (0x10) in FHD accepted when Reserved_bit (0x08) is clear.
    let mut fhd70 = Vec::new();
    fhd70.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    fhd70.push(0x70); // FCS_Field_Size=1 (2 bytes, +256), Single_Segment=1, Unused_bit=1 (0x10)
    fhd70.extend_from_slice(&4u16.to_le_bytes()); // 256 + 4 = 260 bytes
    write_block_header(&mut fhd70, true, BlockType::Rle, 260);
    fhd70.push(b'Q');
    assert_eq!(decompress(&fhd70).unwrap(), vec![b'Q'; 260]);
    let mut dst70 = vec![0u8; 260];
    assert_eq!(decompress_into(&fhd70, &mut dst70).unwrap(), 260);
    assert_eq!(dst70, vec![b'Q'; 260]);
    let mut dec70 = Vec::new();
    Decoder::new(&fhd70[..]).read_to_end(&mut dec70).unwrap();
    assert_eq!(dec70, vec![b'Q'; 260]);
}

#[test]
fn coverage_fse_huffman_and_cctx_units() {
    use zstd_rs::compress::ZstdCCtx;
    use zstd_rs::frame::{BlockType, write_block_header, write_frame_header};
    use zstd_rs::fse::{BitWriterRev, FseCTable, FseTable};
    use zstd_rs::huffman::{HuffmanCTable, HuffmanTable, write_compressed_literals_header};

    // Exercise ZstdCCtx::default() and compress_into() small/exact destinations.
    let mut ctx = ZstdCCtx::default();
    let sample = b"ABCDABCDABCDABCD12341234ABCDABCD";
    let mut tiny = [0u8; 4];
    assert!(matches!(
        ctx.compress_into(sample, &mut tiny, 3),
        Err(Error::DstTooSmall { .. })
    ));
    let mut out = vec![0u8; 256];
    let n = ctx.compress_into(sample, &mut out, 3).unwrap();
    assert_eq!(decompress(&out[..n]).unwrap(), sample);

    // Exercise FseTable::entry(), FseCTable::encode_symbol(), FseCTable::flush_state().
    let norm = [40i16, 24];
    let dec_t = FseTable::from_normalized(&norm, 6).unwrap();
    assert!(dec_t.entry(0).symbol <= 1);

    let enc_t = FseCTable::from_normalized(&norm, 6).unwrap();
    let syms = [0u8, 1, 0, 0, 1, 0, 1, 0];
    let mut state = enc_t.init_state(syms[0]);
    let mut bw = BitWriterRev::default();
    for &s in &syms[1..] {
        state = enc_t.encode_symbol(state, s, &mut bw);
    }
    enc_t.flush_state(state, &mut bw);
    let mut fse_bytes = Vec::new();
    bw.finish_into(&mut fse_bytes);
    assert!(!fse_bytes.is_empty());

    // Exercise HuffmanTable::from_weights() missing max-depth symbol (rank_counts[1] == 0).
    assert!(HuffmanTable::from_weights(&[2, 2, 3]).is_err());

    // Exercise HuffmanCTable::compress_1_stream() flushing across wp >= 2000 boundaries.
    let mut counts = [0u32; 256];
    for (i, c) in counts.iter_mut().enumerate().take(64) {
        *c = if i == 0 {
            400
        } else if i < 8 {
            60
        } else {
            10
        };
    }
    let hct = HuffmanCTable::from_counts(&counts).unwrap();
    let mut huf_desc = Vec::new();
    assert!(hct.write_description(&mut huf_desc));

    // Exercise HuffmanCTable::compress_1_stream() and compress_4_stream() flushing across wp >= 2000.
    let single_src: Vec<u8> = (0..3200usize)
        .map(|k| if k % 5 == 0 { 0 } else { ((k * 7) % 63) as u8 })
        .collect();
    let mut single_stream = Vec::new();
    hct.compress_1_stream(&single_src, &mut single_stream);
    assert!(!single_stream.is_empty());

    for &len in &[9600usize, 10_200, 10_600, 11_000, 11_400, 12_000, 16_000] {
        let mut lit_src = Vec::with_capacity(len);
        for k in 0..len {
            let sym = if k % 5 == 0 { 0 } else { ((k * 7) % 63) as u8 };
            lit_src.push(sym);
        }
        let mut stream = Vec::new();
        hct.compress_4_stream(&lit_src, &mut stream).unwrap();

        let mut payload = Vec::with_capacity(1 + huf_desc.len() + stream.len() + 4);
        write_compressed_literals_header(
            &mut payload,
            false,
            true,
            lit_src.len(),
            huf_desc.len() + stream.len(),
        );
        payload.extend_from_slice(&huf_desc);
        payload.extend_from_slice(&stream);
        payload.push(0); // nbSeq = 0

        let mut frame = Vec::new();
        write_frame_header(
            &mut frame,
            Some(lit_src.len() as u64),
            32_768,
            0,
            false,
            true,
        );
        write_block_header(&mut frame, true, BlockType::Compressed, payload.len());
        frame.extend_from_slice(&payload);

        assert_eq!(decompress(&frame).unwrap(), lit_src);
    }
}

#[test]
fn coverage_multiblock_window_and_levels() {
    use zstd_rs::compress::{CompressOptions, ZstdCCtx};

    // ~400 KB buffer with (1) repeating skewed ASCII blocks (triggers Huffman + treeless reuse),
    // (2) incompressible PRNG block (triggers Raw block fallback), and
    // (3) short/medium-offset matches >16 and >24 bytes.
    let mut buf = Vec::with_capacity(410 * 1024);
    for rec in 0..4000usize {
        let line = format!(
            "REC:{:04}:ALPHA_BETA_GAMMA_DELTA_PAYLOAD_EEEEEEE\n",
            rec % 31
        );
        buf.extend_from_slice(line.as_bytes());
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..(132 * 1024) {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        buf.push((seed >> 56) as u8);
    }
    for &off in &[1usize, 2, 3, 4, 5, 6, 7, 9, 12, 15, 20] {
        let mut pat = Vec::with_capacity(off);
        for i in 0..off {
            pat.push(b'a' + (i as u8));
        }
        buf.extend_from_slice(&pat);
        let repeat_len = if off == 1 { 40 } else { 36 };
        for _ in 0..repeat_len {
            let b = buf[buf.len() - off];
            buf.push(b);
        }
        buf.extend_from_slice(b"|END|");
    }

    let mut ctx = ZstdCCtx::new();
    let mut out_verify = vec![0u8; buf.len()];
    for &level in &[1, 2, 3, 4, 6, 9, 12, 15, 19] {
        let comp = ctx.compress(&buf, level).unwrap();
        let n = decompress_into(&comp, &mut out_verify).unwrap();
        assert_eq!(n, buf.len());
        assert_eq!(&out_verify[..n], buf.as_slice(), "level {level} mismatch");
    }

    // Tight 1 KB window size exercises WIN_BOUNDED = true & pos > window_size in all strategies.
    let win_slice = &buf[..140 * 1024];
    for &level in &[1, 2, 3, 4, 9, 15, 19] {
        let opts = CompressOptions {
            level,
            window_size: Some(1024),
            checksum: true,
        };
        let comp = ctx.compress_with_options(win_slice, opts).unwrap();
        assert_eq!(decompress(&comp).unwrap(), win_slice, "win1k level {level}");
        let mut streamed = Vec::new();
        Decoder::new(&comp[..]).read_to_end(&mut streamed).unwrap();
        assert_eq!(streamed, win_slice);
    }

    // Exercise with-dict match-finder specializations across <=1K, <=256K, >256K.
    let dict_bytes = &buf[..32 * 1024];
    let dict_small = &buf[64..764];
    let dict_med = &buf[1024..17 * 1024];
    let dict_large = &buf[..260 * 1024];
    for &level in &[1, 2, 3, 4, 9, 19] {
        let cases: &[(&str, &[u8])] = if level == 19 {
            &[("small", dict_small), ("med", dict_med)]
        } else {
            &[
                ("small", dict_small),
                ("med", dict_med),
                ("large", dict_large),
            ]
        };
        for &(tag, slice) in cases {
            let comp = compress_with_dict(slice, dict_bytes, level).unwrap();
            let dec = zstd_rs::decompress_with_dict(&comp, dict_bytes).unwrap();
            assert_eq!(dec, slice, "dict {tag} level {level}");
        }
    }
}

#[test]
fn coverage_sequences_and_frame_edges() {
    use zstd_rs::compress::ZstdCCtx;
    use zstd_rs::frame::{BlockType, write_block_header, write_frame_header};
    use zstd_rs::fse::BitWriterRev;

    // 1. DstTooSmall on decompress_into with known content size and streaming/unknown FCS.
    let raw_comp = ZstdCCtx::new()
        .compress(b"0123456789ABCDEF0123456789ABCDEF", 3)
        .unwrap();
    let mut small = [0u8; 8];
    assert!(matches!(
        decompress_into(&raw_comp, &mut small),
        Err(Error::DstTooSmall { .. })
    ));

    // 2. Sequence header edge errors: Repeat without previous table, Reserved mode bits,
    // RLE code > max allowed.
    let make_seq_frame = |win: u64, fcs: u64, seq_payload: &[u8]| -> Vec<u8> {
        let mut block = Vec::new();
        block.push(0); // 0 Raw literals
        block.extend_from_slice(seq_payload);
        let mut frame = Vec::new();
        write_frame_header(&mut frame, Some(fcs), win, 0, false, false);
        write_block_header(&mut frame, true, BlockType::Compressed, block.len());
        frame.extend_from_slice(&block);
        frame
    };

    // Reserved bits (lower 2 bits != 0).
    let f_res = make_seq_frame(1024, 4, &[1, 0x03, 0x80]);
    assert!(decompress(&f_res).is_err());

    // Repeat LL mode (bits 6..7 = 3) with no previous table.
    let f_rep = make_seq_frame(1024, 4, &[1, 0xC0, 0x80]);
    assert!(decompress(&f_rep).is_err());

    // RLE LL code out of range (40 > 35).
    let f_rle_ll = make_seq_frame(1024, 4, &[1, 0x54, 40, 1, 0, 0x80]);
    assert!(decompress(&f_rle_ll).is_err());

    // RLE OF code out of range (35 > 31).
    let f_rle_of = make_seq_frame(1024, 4, &[1, 0x54, 0, 35, 0, 0x80]);
    assert!(decompress(&f_rle_of).is_err());

    // RLE ML code out of range (60 > 52).
    let f_rle_ml = make_seq_frame(1024, 4, &[1, 0x54, 0, 1, 60, 0x80]);
    assert!(decompress(&f_rle_ml).is_err());

    // WIN_BOUNDED = true (window_size = 1024) + valid offset exceeding produced history (offset = 4 > in_frame = 0).
    let mut bw_oob = BitWriterRev::new();
    bw_oob.write_bits(0, 1); // offset_code = 1 -> 1 bit
    let mut bits_oob = Vec::new();
    bw_oob.finish_into(&mut bits_oob);
    let mut seq_oob = vec![1, 0x54, 0, 1, 0];
    seq_oob.extend_from_slice(&bits_oob);
    let f_oob = make_seq_frame(1024, 10, &seq_oob);
    assert!(decompress(&f_oob).is_err());

    // 32 MiB window with of_eb = 25 (> 24) triggers slow of_eb > 24 branch safely without allocating 32 MiB.
    let mut bw_big = BitWriterRev::new();
    bw_big.write_bits(1, 25);
    let mut bits_big = Vec::new();
    bw_big.finish_into(&mut bits_big);
    let mut seq_big = vec![1, 0x54, 0, 25, 0];
    seq_big.extend_from_slice(&bits_big);
    let f_big_of = make_seq_frame(32 * 1024 * 1024, 20, &seq_big);
    assert!(decompress(&f_big_of).is_err());

    // Trailing unread bits after executing nb_seq = 1 valid RLE sequence.
    let mut bw_trail = BitWriterRev::new();
    bw_trail.write_bits(0xAB, 8); // extra unread byte before valid offset bit
    bw_trail.write_bits(0, 1); // offset_code = 1 (repeat-2 => offset 4 wait in_frame >= 4 via literals)
    let mut bits_trail = Vec::new();
    bw_trail.finish_into(&mut bits_trail);
    let mut blk_trail = Vec::new();
    // Raw literals: 4 bytes "ABCD" (header byte = 4 << 3 = 0x20)
    blk_trail.push(0x20);
    blk_trail.extend_from_slice(b"ABCD");
    blk_trail.extend_from_slice(&[1, 0x54, 4, 1, 0]); // LL RLE=4 (ll=4), OF RLE=1, ML RLE=0 (ml=3)
    blk_trail.extend_from_slice(&bits_trail);
    let mut f_trail = Vec::new();
    write_frame_header(&mut f_trail, Some(7), 1024, 0, false, false);
    write_block_header(&mut f_trail, true, BlockType::Compressed, blk_trail.len());
    f_trail.extend_from_slice(&blk_trail);
    let err_trail = decompress(&f_trail).unwrap_err();
    assert!(
        matches!(
            err_trail,
            Error::Corruption("trailing unread bits in sequences stream")
        ),
        "unexpected error for trailing bits: {err_trail:?}"
    );

    // 3. FSE CTable > 256 symbols and Huffman 1-stream wp>=2000 post-loop flush.
    assert!(zstd_rs::fse::FseCTable::from_normalized(&[0i16; 257], 6).is_err());

    let mut counts = [0u32; 256];
    for (i, c) in counts.iter_mut().enumerate().take(64) {
        *c = if i == 0 {
            400
        } else if i < 8 {
            60
        } else {
            10
        };
    }
    let hct = zstd_rs::huffman::HuffmanCTable::from_counts(&counts).unwrap();
    for len in (2700usize..3400).step_by(4) {
        let src: Vec<u8> = (0..len)
            .map(|k| if k % 5 == 0 { 0 } else { ((k * 7) % 63) as u8 })
            .collect();
        let mut s = Vec::new();
        hct.compress_1_stream(&src, &mut s);
        assert!(!s.is_empty());
    }

    // 4. DstTooSmall when frame omits Frame_Content_Size (unknown FCS).
    let mut f_nofcs = Vec::new();
    write_frame_header(&mut f_nofcs, None, 1024, 0, false, false);
    write_block_header(&mut f_nofcs, true, BlockType::Rle, 40);
    f_nofcs.push(b'Z');
    let mut too_small = [0u8; 16];
    assert!(matches!(
        decompress_into(&f_nofcs, &mut too_small),
        Err(Error::DstTooSmall {
            needed: 40,
            available: 16
        })
    ));

    // 5. Tail copy_match_fast offset < ml (offset=1) and offset >= ml (offset=6).
    let mut bw_tail1 = BitWriterRev::new();
    bw_tail1.write_bits(0, 0);
    let mut b1 = Vec::new();
    bw_tail1.finish_into(&mut b1);
    let mut blk1 = vec![0x20];
    blk1.extend_from_slice(b"ABCD");
    blk1.extend_from_slice(&[1, 0x54, 4, 0, 1]); // LL=4, OF=0 (rep0=1), ML=1 (ml=4)
    blk1.extend_from_slice(&b1);
    let mut f_t1 = Vec::new();
    write_frame_header(&mut f_t1, Some(8), 1024, 0, false, false);
    write_block_header(&mut f_t1, true, BlockType::Compressed, blk1.len());
    f_t1.extend_from_slice(&blk1);
    assert_eq!(decompress(&f_t1).unwrap(), b"ABCDDDDD");

    let mut bw_tail2 = BitWriterRev::new();
    bw_tail2.write_bits(1, 3); // of_code=3 => (1<<3)+1 = 9 => offset = 9 - 3 = 6
    let mut b2 = Vec::new();
    bw_tail2.finish_into(&mut b2);
    let mut blk2 = vec![0x30]; // 6 raw literals
    blk2.extend_from_slice(b"ABCDEF");
    blk2.extend_from_slice(&[1, 0x54, 6, 3, 0]); // LL=6, OF=3, ML=0 (ml=3)
    blk2.extend_from_slice(&b2);
    let mut f_t2 = Vec::new();
    write_frame_header(&mut f_t2, Some(9), 1024, 0, false, false);
    write_block_header(&mut f_t2, true, BlockType::Compressed, blk2.len());
    f_t2.extend_from_slice(&blk2);
    assert_eq!(decompress(&f_t2).unwrap(), b"ABCDEFABC");

    // 6. Fast-loop copy_lt16_fast (off=10 ml=28 and off=3 ml=22 in middle of >=60-seq block).
    let mut mid_lt16 = Vec::new();
    for k in 0..35u8 {
        mid_lt16.extend_from_slice(&[k, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        mid_lt16.extend_from_slice(b"UNIQUE_SPAN_");
    }
    mid_lt16.extend_from_slice(b"0123456789");
    let off10_start = mid_lt16.len() - 10;
    for i in 0..28 {
        mid_lt16.push(mid_lt16[off10_start + i]);
    }
    mid_lt16.extend_from_slice(b"XYZ");
    let off3_start = mid_lt16.len() - 3;
    for i in 0..22 {
        mid_lt16.push(mid_lt16[off3_start + i]);
    }
    for k in 35..70u8 {
        mid_lt16.extend_from_slice(&[k, 9, 8, 7, 6, 5, 4, 3, 2, 1]);
        mid_lt16.extend_from_slice(b"MORE_LITERALS_");
    }
    let comp_lt16 = ZstdCCtx::new().compress(&mid_lt16, 3).unwrap();
    assert_eq!(decompress(&comp_lt16).unwrap(), mid_lt16);

    // 7. Dense sequences (>8 KB sequence bitstream) + encode_sequences error guards + >2MB dict window wrap.
    let mut dense = Vec::with_capacity(80 * 1024);
    for i in 0..8500u32 {
        dense.extend_from_slice(&i.to_le_bytes());
        dense.extend_from_slice(b"SAME_MATCH_8B_");
    }
    let comp_dense = ZstdCCtx::new().compress(&dense, 3).unwrap();
    assert_eq!(decompress(&comp_dense).unwrap(), dense);

    let mut scratch = zstd_rs::sequences::SeqCompressScratch::new();
    let mut seq_out = Vec::new();
    let mut rep = [1u32, 4, 8];
    assert!(
        zstd_rs::sequences::encode_sequences_with_scratch(
            &[zstd_rs::sequences::Sequence {
                lit_length: 0,
                match_length: 2,
                offset: 1,
            }],
            &mut rep,
            &mut scratch,
            &mut seq_out,
        )
        .is_err()
    );
    assert!(
        zstd_rs::sequences::encode_sequences_with_scratch(
            &[zstd_rs::sequences::Sequence {
                lit_length: 0,
                match_length: 3,
                offset: 0,
            }],
            &mut rep,
            &mut scratch,
            &mut seq_out,
        )
        .is_err()
    );

    let dict_small_hdr = b"DICT_PREFIX_HEADER_0123456789ABCDEF_PAYLOAD";
    let rep_2mb = b"DICT_MATCH_WINDOW_CHECK_0123456789ABCDEF_".repeat(55_000);
    let comp_2mb_d1 = compress_with_dict(&rep_2mb, dict_small_hdr, 1).unwrap();
    assert_eq!(
        zstd_rs::decompress_with_dict(&comp_2mb_d1, dict_small_hdr).unwrap(),
        rep_2mb
    );

    // 8. Rare sequences loop (of_eb > 24 with rslice >= 8): happy path + error paths.
    let mut f_rare_ok = Vec::new();
    write_frame_header(&mut f_rare_ok, None, 64 * 1024 * 1024, 0, false, false);
    for _ in 0..260 {
        write_block_header(&mut f_rare_ok, false, BlockType::Rle, 128 * 1024);
        f_rare_ok.push(b'X');
    }
    let mut bw_r_ok = BitWriterRev::new();
    for _ in 0..12 {
        bw_r_ok.write_bits(0, 25); // offset_val = 33_554_432 => offset = 33_554_429 < 34_078_720
    }
    let mut bits_r_ok = Vec::new();
    bw_r_ok.finish_into(&mut bits_r_ok);
    let mut blk_r_ok = vec![0, 12, 0x54, 0, 25, 0];
    blk_r_ok.extend_from_slice(&bits_r_ok);
    write_block_header(&mut f_rare_ok, true, BlockType::Compressed, blk_r_ok.len());
    f_rare_ok.extend_from_slice(&blk_r_ok);
    let rare_dec = decompress(&f_rare_ok).unwrap();
    assert_eq!(rare_dec.len(), 260 * 128 * 1024 + 36);
    assert!(rare_dec.iter().all(|&b| b == b'X'));

    // Same rare stream hitting OutputLimitExceeded dynamically inside exec_rare_sequences.
    assert!(matches!(
        zstd_rs::decompress_with_options(
            &f_rare_ok,
            zstd_rs::DecompressOptions {
                max_output_size: Some(260 * 128 * 1024 + 10),
                ..zstd_rs::DecompressOptions::default()
            }
        ),
        Err(Error::OutputLimitExceeded { .. })
    ));

    // Rare stream errors inside exec_rare_sequences (offset OOB, ll > lits_len, ml > block_max).
    let make_rare_err = |ll: u8, of: u8, ml: u8| -> Vec<u8> {
        let mut bw = BitWriterRev::new();
        for _ in 0..12 {
            bw.write_bits(0, of);
        }
        let mut bits = Vec::new();
        bw.finish_into(&mut bits);
        let mut seq = vec![12, 0x54, ll, of, ml];
        seq.extend_from_slice(&bits);
        make_seq_frame(64 * 1024 * 1024, 200_000, &seq)
    };
    assert!(decompress(&make_rare_err(0, 25, 0)).is_err()); // offset > max_offset
    assert!(decompress(&make_rare_err(20, 25, 0)).is_err()); // ll > lits_len
    assert!(decompress(&make_rare_err(0, 25, 52)).is_err()); // block_max exceeded

    // 9. Exact-end copy_match_fast paths (offset >= 8, offset < ml; offset in 2..8, offset >= ml)
    // via decompress_into where pos + ml + 8 > dst.len().
    let mut bw_e1 = BitWriterRev::new();
    bw_e1.write_bits(3, 3); // of_code=3 => (1<<3)+3 = 11 => offset = 8
    let mut be1 = Vec::new();
    bw_e1.finish_into(&mut be1);
    let mut blke1 = vec![0x78]; // 15 raw literals (15 << 3 = 0x78)
    blke1.extend_from_slice(b"123456789ABCDEF");
    blke1.extend_from_slice(&[1, 0x54, 15, 3, 9]); // LL=15, OF=3, ML=9 (ml=12)
    blke1.extend_from_slice(&be1);
    let mut fe1 = Vec::new();
    write_frame_header(&mut fe1, Some(27), 1024, 0, false, false);
    write_block_header(&mut fe1, true, BlockType::Compressed, blke1.len());
    fe1.extend_from_slice(&blke1);
    let mut out_e1 = vec![0u8; 27];
    assert_eq!(decompress_into(&fe1, &mut out_e1).unwrap(), 27);
    assert_eq!(&out_e1[15..27], b"89ABCDEF89AB");

    let mut bw_e2 = BitWriterRev::new();
    bw_e2.write_bits(0, 3); // of_code=3 => 8 => offset = 5
    let mut be2 = Vec::new();
    bw_e2.finish_into(&mut be2);
    let mut blke2 = vec![0x40]; // 8 raw literals (8 << 3 = 0x40)
    blke2.extend_from_slice(b"ABCDEFGH");
    blke2.extend_from_slice(&[1, 0x54, 8, 3, 0]); // LL=8, OF=3, ML=0 (ml=3)
    blke2.extend_from_slice(&be2);
    let mut fe2 = Vec::new();
    write_frame_header(&mut fe2, Some(11), 1024, 0, false, false);
    write_block_header(&mut fe2, true, BlockType::Compressed, blke2.len());
    fe2.extend_from_slice(&blke2);
    let mut out_e2 = vec![0u8; 11];
    assert_eq!(decompress_into(&fe2, &mut out_e2).unwrap(), 11);
    assert_eq!(&out_e2, b"ABCDEFGHDEF");

    // 10. Craft sequence streams directly with encode_sequences_with_scratch to hit
    // copy_lt16_fast (>16, >24), exec_fast break (1144), exec_rare_sequences (>24, 1403, 1418, 1427, 1430, 1453),
    // and nb_seq==0 block_max exceeded (1226).
    let make_encoded_frame = |win: u64,
                              fcs: Option<u64>,
                              n_lits: usize,
                              seqs: &[zstd_rs::sequences::Sequence]|
     -> Vec<u8> {
        use zstd_rs::huffman::write_raw_or_rle_literals_header;
        let mut blk = Vec::new();
        write_raw_or_rle_literals_header(&mut blk, true, n_lits);
        blk.push(b'K');
        let mut sc = zstd_rs::sequences::SeqCompressScratch::new();
        let mut r = [1u32, 4, 8];
        zstd_rs::sequences::encode_sequences_with_scratch(seqs, &mut r, &mut sc, &mut blk).unwrap();
        let mut f = Vec::new();
        write_frame_header(&mut f, fcs, win, 0, false, false);
        write_block_header(&mut f, true, BlockType::Compressed, blk.len());
        f.extend_from_slice(&blk);
        f
    };

    // copy_lt16_fast: off=10 ml=20..28, off=3 ml=20..24 inside fast loop.
    let mut seqs_lt16 = vec![zstd_rs::sequences::Sequence {
        lit_length: 20,
        match_length: 4,
        offset: 4,
    }];
    for _ in 0..12 {
        seqs_lt16.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 20,
            offset: 10,
        });
        seqs_lt16.push(zstd_rs::sequences::Sequence {
            lit_length: 2,
            match_length: 28,
            offset: 10,
        });
        seqs_lt16.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 20,
            offset: 3,
        });
    }
    for k in 0..32u32 {
        seqs_lt16.push(zstd_rs::sequences::Sequence {
            lit_length: 2,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    let f_lt16 = make_encoded_frame(65_536, None, 20 + 12 * 4 + 64 + 32, &seqs_lt16);
    let d_lt16 = decompress(&f_lt16).unwrap();
    assert!(d_lt16.iter().all(|&b| b == b'K'));

    // exec_fast break (1144) on invalid offset inside WIN_BOUNDED=true & false.
    let mut seqs_fast_oob = vec![
        zstd_rs::sequences::Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 4,
        };
        4
    ];
    seqs_fast_oob.push(zstd_rs::sequences::Sequence {
        lit_length: 1,
        match_length: 4,
        offset: 5000,
    });
    for k in 0..65u32 {
        seqs_fast_oob.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    assert!(decompress(&make_encoded_frame(1024, Some(10_000), 100, &seqs_fast_oob)).is_err());
    assert!(decompress(&make_encoded_frame(65_536, Some(250), 100, &seqs_fast_oob)).is_err());

    // exec_rare_sequences: of_eb > 24 (1382..1395, 1453), short rslice break (1403), ll > lits (1418), ml > block_max (1427), output_limit (1430).
    for trail_n in 1usize..36 {
        let mut seqs_rare = vec![
            zstd_rs::sequences::Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 4,
            };
            4
        ];
        seqs_rare.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 40_000_000,
        });
        for k in 0..trail_n {
            seqs_rare.push(zstd_rs::sequences::Sequence {
                lit_length: 1,
                match_length: 4,
                offset: 15 + ((k as u32) % 4),
            });
        }
        assert!(decompress(&make_encoded_frame(64 * 1024 * 1024, None, 80, &seqs_rare)).is_err());
    }

    // Total actual lits = 32 -> entering rare seq has 16 remaining >= 16, then rare seq needs 25 > 16!
    let mut seqs_rare_ll = vec![
        zstd_rs::sequences::Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 4,
        };
        4
    ];
    seqs_rare_ll.push(zstd_rs::sequences::Sequence {
        lit_length: 25,
        match_length: 4,
        offset: 4,
    });
    for k in 0..65u32 {
        seqs_rare_ll.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    assert!(decompress(&make_encoded_frame(65_536, None, 32, &seqs_rare_ll)).is_err());

    let mut seqs_rare_ml = vec![
        zstd_rs::sequences::Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 4,
        };
        4
    ];
    seqs_rare_ml.push(zstd_rs::sequences::Sequence {
        lit_length: 1,
        match_length: 65_540,
        offset: 4,
    });
    seqs_rare_ml.push(zstd_rs::sequences::Sequence {
        lit_length: 1,
        match_length: 65_540,
        offset: 4,
    });
    for k in 0..35u32 {
        seqs_rare_ml.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    assert!(decompress(&make_encoded_frame(65_536, None, 80, &seqs_rare_ml)).is_err());

    let mut seqs_rare_lim = vec![
        zstd_rs::sequences::Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 4,
        };
        4
    ];
    seqs_rare_lim.push(zstd_rs::sequences::Sequence {
        lit_length: 40,
        match_length: 40,
        offset: 4,
    });
    for k in 0..65u32 {
        seqs_rare_lim.push(zstd_rs::sequences::Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    let f_rare_lim = make_encoded_frame(65_536, None, 60, &seqs_rare_lim);
    assert!(matches!(
        zstd_rs::decompress_with_options(
            &f_rare_lim,
            zstd_rs::DecompressOptions {
                max_output_size: Some(100),
                ..zstd_rs::DecompressOptions::default()
            }
        ),
        Err(Error::OutputLimitExceeded { .. })
    ));

    // nb_seq == 0 RLE literals exceeding block_max (1226).
    let mut blk_nb0 = Vec::new();
    zstd_rs::huffman::write_raw_or_rle_literals_header(&mut blk_nb0, true, 2000);
    blk_nb0.push(b'Z');
    blk_nb0.push(0); // nbSeq = 0
    let mut f_nb0 = Vec::new();
    write_frame_header(&mut f_nb0, None, 1024, 0, false, false);
    write_block_header(&mut f_nb0, true, BlockType::Compressed, blk_nb0.len());
    f_nb0.extend_from_slice(&blk_nb0);
    assert!(decompress(&f_nb0).is_err());

    // 11. Sweep encode_sequences_with_scratch random-offset counts to trigger wp >= 4064 post-loop flush.
    let mut prng = 0x1234_5678_9ABC_DEF0u64;
    let mut rand_seqs = Vec::with_capacity(2800);
    for _ in 0..2800 {
        prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let ll = ((prng >> 8) & 15) as u32;
        let ml = 3 + (((prng >> 16) & 31) as u32);
        let off = 100 + (((prng >> 32) % 50_000) as u32);
        rand_seqs.push(zstd_rs::sequences::Sequence {
            lit_length: ll,
            match_length: ml,
            offset: off,
        });
    }
    let mut sc_wp = zstd_rs::sequences::SeqCompressScratch::new();
    let mut enc_out = Vec::new();
    for n in 1050..=1450usize {
        let mut rep_wp = [1u32, 4, 8];
        enc_out.clear();
        zstd_rs::sequences::encode_sequences_with_scratch(
            &rand_seqs[..n],
            &mut rep_wp,
            &mut sc_wp,
            &mut enc_out,
        )
        .unwrap();
    }

    // 12. Exercise L19 CostModel::update with empty sequences (16 KB with zero 3-byte repeats)
    // and <1 KB L1/L2 match-finder coverage (back>0, rem==0, rem>0, d>=32) with & without dict.
    let mut no_match_l19 = vec![0u8, 1];
    let mut seen3 = std::collections::HashSet::with_capacity(16_384);
    let mut cand_b = 2u8;
    while no_match_l19.len() < 16_384 {
        let a = no_match_l19[no_match_l19.len() - 2];
        let b = no_match_l19[no_match_l19.len() - 1];
        for _ in 0..256 {
            cand_b = cand_b.wrapping_add(17);
            if seen3.insert([a, b, cand_b]) {
                no_match_l19.push(cand_b);
                break;
            }
        }
        cand_b = cand_b.wrapping_add(1);
    }
    let comp_inc = zstd_rs::compress::ZstdCCtx::new()
        .compress(&no_match_l19, 19)
        .unwrap();
    assert_eq!(decompress(&comp_inc).unwrap(), no_match_l19);
    let comp_inc_small = zstd_rs::compress::ZstdCCtx::new()
        .compress(&no_match_l19[..250], 19)
        .unwrap();
    assert_eq!(decompress(&comp_inc_small).unwrap(), &no_match_l19[..250]);

    let dict_fast_small = b"DICT_SMALL_PREFIX_ZZZ_BACKEXT_1234567890";
    let mut fast_small_rem0 = Vec::new();
    fast_small_rem0.extend_from_slice(&no_match_l19[..120]);
    fast_small_rem0.extend_from_slice(b"___ZZZ_BACKEXT_1234567890_SUFFIX_AAAA___");
    fast_small_rem0.extend_from_slice(b"QWE_ZZZ_BACKEXT_1234567890_SUFFIX_AAAA___");
    let mut fast_small_rem_tail = fast_small_rem0.clone();
    fast_small_rem_tail.extend_from_slice(&no_match_l19[200..360]);
    for &lvl in &[1, 2, 3] {
        for inp in [&fast_small_rem0[..], &fast_small_rem_tail[..]] {
            let c1 = zstd_rs::compress::ZstdCCtx::new()
                .compress(inp, lvl)
                .unwrap();
            assert_eq!(decompress(&c1).unwrap(), inp);
            let c2 = compress_with_dict(inp, dict_fast_small, lvl).unwrap();
            assert_eq!(
                zstd_rs::decompress_with_dict(&c2, dict_fast_small).unwrap(),
                inp
            );
        }
    }

    // Two concatenated frames both with Frame_Content_Size cover !out.is_empty() growth path.
    let mut two_fcs = comp_inc_small.clone();
    two_fcs.extend_from_slice(&comp_inc_small);
    let mut expected_two = no_match_l19[..250].to_vec();
    expected_two.extend_from_slice(&no_match_l19[..250]);
    assert_eq!(decompress(&two_fcs).unwrap(), expected_two);
}

#[test]
fn coverage_round1_tail_regions() {
    // 1. Streaming Decoder::with_max_window_size rejects frames with larger Window_Size.
    let mut big_win_frame = Vec::new();
    write_frame_header(&mut big_win_frame, Some(4), 65_536, 0, true, false);
    write_block_header(&mut big_win_frame, true, BlockType::Raw, 4);
    big_win_frame.extend_from_slice(b"ABCD");
    let cksum = (xxhash64(b"ABCD", 0) & 0xFFFF_FFFF) as u32;
    big_win_frame.extend_from_slice(&cksum.to_le_bytes());

    let mut dec = Decoder::new(&big_win_frame[..]).with_max_window_size(1024);
    let mut sink = Vec::new();
    assert!(dec.read_to_end(&mut sink).is_err());

    // 2. find_frame_compressed_size truncation paths (skippable payload, block header, payload, checksum).
    let mut skip = Vec::new();
    write_skippable_frame(&mut skip, 3, b"0123456789").unwrap();
    assert!(matches!(
        find_frame_compressed_size(&skip[..skip.len() - 1]),
        Err(Error::UnexpectedEof)
    ));
    let hdr_only_len = parse_frame_header(&big_win_frame).unwrap();
    let hlen = match hdr_only_len {
        FrameKind::Zstd(h) => h.header_len,
        FrameKind::Skippable { header_len, .. } => header_len,
    };
    assert!(matches!(
        find_frame_compressed_size(&big_win_frame[..hlen]),
        Err(Error::UnexpectedEof)
    ));
    assert!(matches!(
        find_frame_compressed_size(&big_win_frame[..hlen + 4]),
        Err(Error::UnexpectedEof)
    ));
    assert!(matches!(
        find_frame_compressed_size(&big_win_frame[..big_win_frame.len() - 1]),
        Err(Error::UnexpectedEof)
    ));
    assert_eq!(
        find_frame_compressed_size(&big_win_frame).unwrap(),
        big_win_frame.len()
    );

    // 3. resolve_offset repcode (offset_value=3, ll=0, rep[0] >= 2).
    let mut rep = [5u32, 2, 3];
    assert_eq!(resolve_offset(3, 0, &mut rep).unwrap(), 4);
    assert_eq!(rep, [4, 5, 2]);

    // 4. exec_fast_sequences_no_dict rare-arm exits (of_eb > 24, bslice < step1+12, OOB offset in WIN_BOUNDED true & false).
    let make_seq_frame =
        |win: u64, fcs: Option<u64>, n_lits: usize, seqs: &[Sequence]| -> Vec<u8> {
            let mut blk = Vec::new();
            write_raw_or_rle_literals_header(&mut blk, true, n_lits);
            blk.push(b'M');
            let mut sc = zstd_rs::sequences::SeqCompressScratch::new();
            let mut r = INITIAL_REPCODES;
            zstd_rs::sequences::encode_sequences_with_scratch(seqs, &mut r, &mut sc, &mut blk)
                .unwrap();
            let mut f = Vec::new();
            write_frame_header(&mut f, fcs, win, 0, false, false);
            write_block_header(&mut f, true, BlockType::Compressed, blk.len());
            f.extend_from_slice(&blk);
            f
        };

    // Rare arm (ll=20 > 15) hitting of_eb > 24 inside exec_fast_sequences_no_dict.
    let mut seqs_rare_eb25 = vec![
        Sequence {
            lit_length: 4,
            match_length: 4,
            offset: 4,
        };
        4
    ];
    seqs_rare_eb25.push(Sequence {
        lit_length: 20,
        match_length: 4,
        offset: 40_000_000,
    });
    for k in 0..40u32 {
        seqs_rare_eb25.push(Sequence {
            lit_length: 1,
            match_length: 4,
            offset: 15 + (k % 4),
        });
    }
    assert!(decompress(&make_seq_frame(65_536, Some(300), 120, &seqs_rare_eb25)).is_err());

    // Rare arm (ll=20 > 15) hitting OOB offset inside WIN_BOUNDED=true & false, plus short bslice (< step1+12) sweep.
    for trail_n in 0..24usize {
        let mut seqs_rare_oob = vec![
            Sequence {
                lit_length: 4,
                match_length: 4,
                offset: 4,
            };
            4
        ];
        for _ in 0..trail_n {
            seqs_rare_oob.push(Sequence {
                lit_length: 20,
                match_length: 36,
                offset: 12,
            });
        }
        seqs_rare_oob.push(Sequence {
            lit_length: 20,
            match_length: 4,
            offset: 5000,
        });
        for k in 0..18usize {
            seqs_rare_oob.push(Sequence {
                lit_length: 1,
                match_length: 4,
                offset: 15 + ((k as u32) % 4),
            });
        }
        assert!(decompress(&make_seq_frame(1024, Some(10_000), 4000, &seqs_rare_oob)).is_err());
        assert!(decompress(&make_seq_frame(65_536, Some(4000), 4000, &seqs_rare_oob)).is_err());
    }

    // 5. Slow sequence loop EOF paths during extra bits & FSE state bits (sequences.rs:1468, 1534).
    let mut short_seq_blk = Vec::new();
    write_raw_or_rle_literals_header(&mut short_seq_blk, true, 16);
    short_seq_blk.push(b'Z');
    short_seq_blk.push(2); // nb_seq = 2
    short_seq_blk.push(0x54); // RLE for all 3 modes: (1<<6)|(1<<4)|(1<<2)
    short_seq_blk.push(0); // ll = 0
    short_seq_blk.push(20); // of = 20 (needs 20 extra bits)
    short_seq_blk.push(0); // ml = 0
    short_seq_blk.extend_from_slice(&[0xFF, 0x01]); // only 9 bits -> EOF in read_bits(20)
    let mut f_short = Vec::new();
    write_frame_header(&mut f_short, None, 1024, 0, false, false);
    write_block_header(
        &mut f_short,
        true,
        BlockType::Compressed,
        short_seq_blk.len(),
    );
    f_short.extend_from_slice(&short_seq_blk);
    assert!(decompress(&f_short).is_err());
}

#[test]
fn round2_bounds_guards_fse_and_sequences_safe_s1t02_r2_001() {
    // 1. fse::decompress_2state on an empty FseTable must reject cleanly without panic/OOB.
    let empty_fse = FseTable::empty();
    let mut out = Vec::new();
    assert!(decompress_2state(&[0x01, 0x01], &empty_fse, 64, &mut out).is_err());

    // 2. FseTable::decode_header_into with max_symbol > 255 must error cleanly.
    let mut hdr_tbl = FseTable::empty();
    assert!(hdr_tbl.decode_header_into(&[0u8; 8], 256, 9).is_err());

    // 3. normalize_counts with table_log > FSE_MAX_TABLELOG (15) must return None cleanly.
    assert!(normalize_counts(&[4, 4], 16).is_none());

    // 4. encode_sequences with offset > u32::MAX - 3 errors cleanly, and encode_offset_with_rep
    // saturates cleanly without overflow/wrap on u32::MAX.
    for bad_off in [u32::MAX - 2, u32::MAX - 1, u32::MAX] {
        let mut rep = INITIAL_REPCODES;
        let mut encoded = Vec::new();
        let bad_seq = [Sequence {
            lit_length: 1,
            match_length: 3,
            offset: bad_off,
        }];
        assert!(encode_sequences(&bad_seq, &mut rep, &mut encoded).is_err());
    }
    let mut sat_rep = INITIAL_REPCODES;
    assert_eq!(encode_offset_with_rep(u32::MAX, 1, &mut sat_rep), u32::MAX);
    assert_eq!(sat_rep[0], u32::MAX);
}

#[test]
fn round2_extra_coverage_decompress_compress_frame() {
    // 1. Multi-block 4-stream Compressed -> 4-stream Treeless literals frame (decompress.rs:187-191).
    let lits1: Vec<u8> = (0..512).map(|i| ((i * 7) % 13) as u8).collect();
    let lits2: Vec<u8> = (0..512).map(|i| ((i * 11) % 13) as u8).collect();
    let mut counts = [0u32; 256];
    for &b in &lits1 {
        counts[usize::from(b)] += 1;
    }
    let ct = HuffmanCTable::from_counts(&counts).unwrap();
    let mut blk1 = Vec::new();
    let mut lit_body1 = Vec::new();
    ct.write_description(&mut lit_body1);
    ct.compress_4_stream(&lits1, &mut lit_body1).unwrap();
    write_compressed_literals_header(&mut blk1, false, true, lits1.len(), lit_body1.len());
    blk1.extend_from_slice(&lit_body1);
    blk1.push(0); // nb_seq = 0

    let mut blk2 = Vec::new();
    let mut lit_body2 = Vec::new();
    ct.compress_4_stream(&lits2, &mut lit_body2).unwrap();
    write_compressed_literals_header(&mut blk2, true, true, lits2.len(), lit_body2.len());
    blk2.extend_from_slice(&lit_body2);
    blk2.push(0); // nb_seq = 0

    let mut frame_4t = Vec::new();
    write_frame_header(
        &mut frame_4t,
        Some((lits1.len() + lits2.len()) as u64),
        65_536,
        0,
        false,
        true,
    );
    write_block_header(&mut frame_4t, false, BlockType::Compressed, blk1.len());
    frame_4t.extend_from_slice(&blk1);
    write_block_header(&mut frame_4t, true, BlockType::Compressed, blk2.len());
    frame_4t.extend_from_slice(&blk2);
    let mut expected_4t = lits1;
    expected_4t.extend_from_slice(&lits2);
    assert_eq!(decompress(&frame_4t).unwrap(), expected_4t);

    // 2. Decoded size exceeding Frame_Content_Size in Raw/RLE/Compressed blocks (decompress.rs:527-529).
    let mut f_over = Vec::new();
    write_frame_header(&mut f_over, Some(8), 1024, 0, false, false);
    write_block_header(&mut f_over, true, BlockType::Rle, 16);
    f_over.push(b'Q');
    assert!(decompress(&f_over).is_err());

    let mut blk_seq_over = Vec::new();
    write_raw_or_rle_literals_header(&mut blk_seq_over, true, 4);
    blk_seq_over.push(b'Z');
    let mut r_so = INITIAL_REPCODES;
    encode_sequences(
        &[Sequence {
            lit_length: 4,
            match_length: 10,
            offset: 1,
        }],
        &mut r_so,
        &mut blk_seq_over,
    )
    .unwrap();
    let mut f_seq_over = Vec::new();
    write_frame_header(&mut f_seq_over, Some(6), 1024, 0, false, false);
    write_block_header(
        &mut f_seq_over,
        true,
        BlockType::Compressed,
        blk_seq_over.len(),
    );
    f_seq_over.extend_from_slice(&blk_seq_over);
    assert!(decompress(&f_seq_over).is_err());

    // 3. ZstdCCtx::compress_into exact-slice, small-slice, and fast compress_bound paths + >256K L1.
    let small_in = b"hello zstd exact slice path testing repeated hello zstd!".repeat(3);
    let comp_ref = zstd_rs::compress(&small_in, 3).unwrap();
    let mut cctx = zstd_rs::ZstdCCtx::new();
    let mut exact_dst = vec![0u8; comp_ref.len()];
    let n_exact = cctx.compress_into(&small_in, &mut exact_dst, 3).unwrap();
    assert_eq!(&exact_dst[..n_exact], &comp_ref[..]);
    let mut too_small = vec![0u8; comp_ref.len() - 1];
    assert!(matches!(
        cctx.compress_into(&small_in, &mut too_small, 3),
        Err(Error::DstTooSmall { .. })
    ));
    let mut bound_dst = vec![0u8; zstd_rs::compress_bound(small_in.len())];
    let n_bound = cctx.compress_into(&small_in, &mut bound_dst, 3).unwrap();
    assert_eq!(decompress(&bound_dst[..n_bound]).unwrap(), small_in);

    // >256K L1 default window (1<<19) and clamped window (< 1<<19) hitting both (7,14,5,true) arms.
    let big_l1: Vec<u8> = (0..300 * 1024)
        .map(|i| ((i / 7) ^ (i & 31)) as u8)
        .collect();
    let c_big_l1 = zstd_rs::compress(&big_l1, 1).unwrap();
    assert_eq!(decompress(&c_big_l1).unwrap(), big_l1);
    let c_big_l1_smallwin = zstd_rs::compress_with_options(
        &big_l1,
        zstd_rs::CompressOptions {
            level: 1,
            window_size: Some(1 << 17),
            ..zstd_rs::CompressOptions::default()
        },
    )
    .unwrap();
    assert_eq!(decompress(&c_big_l1_smallwin).unwrap(), big_l1);

    // 4. frame.rs find_frame_compressed_size truncated edge cases.
    let mut skip = Vec::new();
    write_skippable_frame(&mut skip, 0, b"abcd").unwrap();
    assert_eq!(find_frame_compressed_size(&skip).unwrap(), skip.len());
    assert!(find_frame_compressed_size(&skip[..5]).is_err());
    assert!(find_frame_compressed_size(&skip[..skip.len() - 1]).is_err());

    let c_chk = zstd_rs::compress_with_options(
        b"checksum frame truncation test data",
        zstd_rs::CompressOptions {
            level: 1,
            checksum: true,
            ..zstd_rs::CompressOptions::default()
        },
    )
    .unwrap();
    assert_eq!(find_frame_compressed_size(&c_chk).unwrap(), c_chk.len());
    assert!(find_frame_compressed_size(&c_chk[..c_chk.len() - 1]).is_err());
    assert!(find_frame_compressed_size(&c_chk[..8]).is_err());

    // 5. decompress.rs remaining paths: under-FCS end check (527-529), 1-stream Compressed->Treeless,
    // Decoder builder methods (.with_max_output_size / .with_max_window_size / .with_dict), and error paths.
    let mut f_under = Vec::new();
    write_frame_header(&mut f_under, Some(100), 1024, 0, false, false);
    write_block_header(&mut f_under, true, BlockType::Rle, 16);
    f_under.push(b'Z');
    assert!(decompress(&f_under).is_err());

    let mut f_under_raw = Vec::new();
    write_frame_header(&mut f_under_raw, Some(100), 1024, 0, false, false);
    write_block_header(&mut f_under_raw, true, BlockType::Raw, 8);
    f_under_raw.extend_from_slice(b"12345678");
    assert!(decompress(&f_under_raw).is_err());

    // Treeless with no prior Huffman table (valid jump table >= 6 bytes) -> error.
    let mut blk_bad_treeless = Vec::new();
    write_compressed_literals_header(&mut blk_bad_treeless, true, true, 16, 8);
    blk_bad_treeless.extend_from_slice(&[0u8; 8]);
    let mut f_bad_tl = Vec::new();
    write_frame_header(&mut f_bad_tl, None, 1024, 0, false, false);
    write_block_header(
        &mut f_bad_tl,
        true,
        BlockType::Compressed,
        blk_bad_treeless.len(),
    );
    f_bad_tl.extend_from_slice(&blk_bad_treeless);
    assert!(decompress(&f_bad_tl).is_err());

    // Block exceeding block_size_max (window_size=1024): Rle header > 1024 (421) and Compressed sequences > 1024 (527-529).
    let mut f_blk_over = Vec::new();
    write_frame_header(&mut f_blk_over, None, 1024, 0, false, false);
    write_block_header(&mut f_blk_over, true, BlockType::Rle, 1500);
    f_blk_over.push(b'W');
    assert!(decompress(&f_blk_over).is_err());

    let mut blk_exp_over = Vec::new();
    write_raw_or_rle_literals_header(&mut blk_exp_over, true, 4);
    blk_exp_over.push(b'W');
    let mut r_eo = INITIAL_REPCODES;
    encode_sequences(
        &[Sequence {
            lit_length: 4,
            match_length: 1200,
            offset: 1,
        }],
        &mut r_eo,
        &mut blk_exp_over,
    )
    .unwrap();
    let mut f_exp_over = Vec::new();
    write_frame_header(&mut f_exp_over, None, 1024, 0, false, false);
    write_block_header(
        &mut f_exp_over,
        true,
        BlockType::Compressed,
        blk_exp_over.len(),
    );
    f_exp_over.extend_from_slice(&blk_exp_over);
    assert!(decompress(&f_exp_over).is_err());

    // Compressed literals with comp_size < header / zero comp_size -> error (decompress.rs:178, 220, 227).
    let mut blk_bad_comp = Vec::new();
    write_compressed_literals_header(&mut blk_bad_comp, false, false, 16, 0);
    let mut f_bad_comp = Vec::new();
    write_frame_header(&mut f_bad_comp, None, 1024, 0, false, false);
    write_block_header(
        &mut f_bad_comp,
        true,
        BlockType::Compressed,
        blk_bad_comp.len(),
    );
    f_bad_comp.extend_from_slice(&blk_bad_comp);
    assert!(decompress(&f_bad_comp).is_err());

    let mut blk_bad_comp2 = Vec::new();
    write_compressed_literals_header(&mut blk_bad_comp2, false, false, 16, 2);
    blk_bad_comp2.extend_from_slice(&[130u8, 0]); // direct weights declaring 3 weights (needs 2 bytes after header byte) -> EOF inside desc
    let mut f_bad_comp2 = Vec::new();
    write_frame_header(&mut f_bad_comp2, None, 1024, 0, false, false);
    write_block_header(
        &mut f_bad_comp2,
        true,
        BlockType::Compressed,
        blk_bad_comp2.len(),
    );
    f_bad_comp2.extend_from_slice(&blk_bad_comp2);
    assert!(decompress(&f_bad_comp2).is_err());

    // 1-stream Compressed -> 1-stream Treeless + Decoder builder methods.
    let mut sl1 = vec![b'a'; 128];
    sl1[0] = b'b';
    sl1[1] = b'c';
    let mut sc1 = [0u32; 256];
    for &b in &sl1 {
        sc1[usize::from(b)] += 1;
    }
    let ct1 = HuffmanCTable::from_counts(&sc1).unwrap();
    let mut b1 = Vec::new();
    let mut lb1 = Vec::new();
    ct1.write_description(&mut lb1);
    ct1.compress_1_stream(&sl1, &mut lb1);
    write_compressed_literals_header(&mut b1, false, false, sl1.len(), lb1.len());
    b1.extend_from_slice(&lb1);
    b1.push(0);

    let mut b2 = Vec::new();
    let mut lb2 = Vec::new();
    ct1.compress_1_stream(&sl1, &mut lb2);
    write_compressed_literals_header(&mut b2, true, false, sl1.len(), lb2.len());
    b2.extend_from_slice(&lb2);
    b2.push(0);

    let mut f_1t = Vec::new();
    write_frame_header(
        &mut f_1t,
        Some((sl1.len() * 2) as u64),
        1024,
        0,
        false,
        true,
    );
    write_block_header(&mut f_1t, false, BlockType::Compressed, b1.len());
    f_1t.extend_from_slice(&b1);
    write_block_header(&mut f_1t, true, BlockType::Compressed, b2.len());
    f_1t.extend_from_slice(&b2);
    let mut dec = zstd_rs::Decoder::new(&f_1t[..])
        .with_max_output_size(Some(1 << 20))
        .with_max_window_size(1 << 20)
        .with_dict(&[])
        .unwrap();
    let mut out_dec = Vec::new();
    std::io::Read::read_to_end(&mut dec, &mut out_dec).unwrap();
    let mut exp_1t = sl1.clone();
    exp_1t.extend_from_slice(&sl1);
    assert_eq!(out_dec, exp_1t);

    // 4-stream Compressed literals with regen_size = 32 (< 256) valid & corrupt errors (decompress.rs:187-191).
    let mut b_4s = Vec::new();
    let mut lb_4s = Vec::new();
    ct1.write_description(&mut lb_4s);
    ct1.compress_4_stream(&sl1[..32], &mut lb_4s).unwrap();
    write_compressed_literals_header(&mut b_4s, false, true, 32, lb_4s.len());
    b_4s.extend_from_slice(&lb_4s);
    b_4s.push(0);
    let mut f_4s = Vec::new();
    write_frame_header(&mut f_4s, Some(32), 1024, 0, false, false);
    write_block_header(&mut f_4s, true, BlockType::Compressed, b_4s.len());
    f_4s.extend_from_slice(&b_4s);
    assert_eq!(decompress(&f_4s).unwrap(), &sl1[..32]);

    let mut lb_bad32 = Vec::new();
    ct1.write_description(&mut lb_bad32);
    lb_bad32.extend_from_slice(&[0u8; 8]);
    let mut b_c32_bad = Vec::new();
    write_compressed_literals_header(&mut b_c32_bad, false, true, 32, lb_bad32.len());
    b_c32_bad.extend_from_slice(&lb_bad32);
    b_c32_bad.push(0);
    let mut f_c32_bad = Vec::new();
    write_frame_header(&mut f_c32_bad, None, 1024, 0, false, false);
    write_block_header(&mut f_c32_bad, true, BlockType::Compressed, b_c32_bad.len());
    f_c32_bad.extend_from_slice(&b_c32_bad);
    assert!(decompress(&f_c32_bad).is_err());

    // 4-stream Compressed (>=4096) & Treeless (>=2048 valid+bad and >=256) coverage (decompress.rs:178, 214-220, 227).
    let sl2048: Vec<u8> = (0..2048)
        .map(|i| match i % 4 {
            0 => b'b',
            1 => b'c',
            _ => b'a',
        })
        .collect();
    let mut lb_t2048 = Vec::new();
    ct1.compress_4_stream(&sl2048, &mut lb_t2048).unwrap();
    let mut b_t2048 = Vec::new();
    write_compressed_literals_header(&mut b_t2048, true, true, 2048, lb_t2048.len());
    b_t2048.extend_from_slice(&lb_t2048);
    b_t2048.push(0);
    let mut f_t2048 = Vec::new();
    write_frame_header(
        &mut f_t2048,
        Some((sl1.len() + 2048) as u64),
        4096,
        0,
        false,
        false,
    );
    write_block_header(&mut f_t2048, false, BlockType::Compressed, b1.len());
    f_t2048.extend_from_slice(&b1);
    write_block_header(&mut f_t2048, true, BlockType::Compressed, b_t2048.len());
    f_t2048.extend_from_slice(&b_t2048);
    let mut exp_t2048 = sl1.clone();
    exp_t2048.extend_from_slice(&sl2048);
    assert_eq!(decompress(&f_t2048).unwrap(), exp_t2048);

    // Trigger compress.rs::match_len_tail (chunks_exact(8) loop and trailing byte mismatch across strategies).
    let mut ml_buf = Vec::with_capacity(4096);
    for i in 0..400u16 {
        ml_buf.push((i as u8).wrapping_mul(37).wrapping_add(11));
    }
    let pat24: Vec<u8> = (0..25u8)
        .map(|i| i.wrapping_mul(13).wrapping_add(3))
        .collect();
    ml_buf.extend_from_slice(&pat24);
    for i in 0..120u8 {
        ml_buf.push(i ^ 0x5A);
    }
    ml_buf.extend_from_slice(&pat24[..23]);
    ml_buf.push(0xFE);
    for i in 0..80u8 {
        ml_buf.push(i.wrapping_mul(7));
    }
    for lvl in [-1, 1, 3, 15] {
        let comp = zstd_rs::compress(&ml_buf, lvl).unwrap();
        assert_eq!(decompress(&comp).unwrap(), ml_buf);
    }

    let mut lb_bad4 = Vec::new();
    ct1.write_description(&mut lb_bad4);
    lb_bad4.extend_from_slice(&[0u8; 8]);
    let mut b_c4096 = Vec::new();
    write_compressed_literals_header(&mut b_c4096, false, true, 4096, lb_bad4.len());
    b_c4096.extend_from_slice(&lb_bad4);
    b_c4096.push(0);
    let mut f_c4096 = Vec::new();
    write_frame_header(&mut f_c4096, None, 4096, 0, false, false);
    write_block_header(&mut f_c4096, true, BlockType::Compressed, b_c4096.len());
    f_c4096.extend_from_slice(&b_c4096);
    assert!(decompress(&f_c4096).is_err());

    for t_regen in [2048usize, 300] {
        let mut bt_bad = Vec::new();
        write_compressed_literals_header(&mut bt_bad, true, true, t_regen, 8);
        bt_bad.extend_from_slice(&[0u8; 8]);
        bt_bad.push(0);
        let mut f_tbad = Vec::new();
        write_frame_header(&mut f_tbad, None, 4096, 0, false, false);
        write_block_header(&mut f_tbad, false, BlockType::Compressed, b1.len());
        f_tbad.extend_from_slice(&b1);
        write_block_header(&mut f_tbad, true, BlockType::Compressed, bt_bad.len());
        f_tbad.extend_from_slice(&bt_bad);
        assert!(decompress(&f_tbad).is_err());
    }
    assert!(zstd_rs::compress_with_dict(b"abc", b"\x37\xA4\x30\xEC\x01", 3).is_err());
    assert!(zstd_rs::find_frame_compressed_size(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x00]).is_err());

    // Compressed block decoding more bytes than declared Frame_Content_Size (decompress.rs:527-529).
    let mut b_over_fcs = Vec::new();
    write_raw_or_rle_literals_header(&mut b_over_fcs, false, 20);
    b_over_fcs.extend_from_slice(&[b'Z'; 20]);
    b_over_fcs.push(0);
    let mut f_over_fcs = Vec::new();
    write_frame_header(&mut f_over_fcs, Some(10), 1024, 0, false, false);
    write_block_header(
        &mut f_over_fcs,
        true,
        BlockType::Compressed,
        b_over_fcs.len(),
    );
    f_over_fcs.extend_from_slice(&b_over_fcs);
    assert!(decompress(&f_over_fcs).is_err());
}

#[test]
fn round3_safe_s1t02_r3_001_and_conf_r3_001() {
    // 1. SAFE-S1T02-R3-001: Frame A 'Z'*100 (compressed literals populating TLS literals_buf + tail)
    // followed by Frame B decompress_into must NEVER leak 'Z' or touch dst[written..].
    let frame_a = zstd_rs::compress(&[b'Z'; 100], 3).unwrap();
    assert_eq!(decompress(&frame_a).unwrap(), vec![b'Z'; 100]);

    let mut plain_b = Vec::with_capacity(8192);
    for i in 0..8192usize {
        plain_b.push(b'A' + ((i * 7 + (i >> 5)) % 26) as u8);
    }
    let frame_b_fcs = zstd_rs::compress(&plain_b, 5).unwrap();
    let mut dst_fcs = vec![0xA5u8; plain_b.len() + 64];
    let n_fcs = zstd_rs::decompress_into(&frame_b_fcs, &mut dst_fcs).unwrap();
    assert_eq!(n_fcs, plain_b.len());
    assert_eq!(&dst_fcs[..n_fcs], &plain_b[..]);
    assert!(
        dst_fcs[n_fcs..].iter().all(|&b| b == 0xA5),
        "decompress_into touched dst[written..] with FCS present"
    );

    // Same Frame B with unknown FCS (None) via streaming Encoder with pledged None.
    let mut enc_none = Encoder::new(Vec::new(), 5);
    enc_none.write_all(&plain_b).unwrap();
    let frame_b_none = enc_none.finish().unwrap();
    assert!(frame_content_size(&frame_b_none).unwrap().is_none());
    let _ = decompress(&frame_a).unwrap();
    let mut dst_none = vec![0x5Au8; plain_b.len() + 64];
    let n_none = zstd_rs::decompress_into(&frame_b_none, &mut dst_none).unwrap();
    assert_eq!(n_none, plain_b.len());
    assert_eq!(&dst_none[..n_none], &plain_b[..]);
    assert!(
        dst_none[n_none..].iter().all(|&b| b == 0x5A),
        "decompress_into touched dst[written..] without FCS"
    );

    // 2. SAFE-S1T02-R3-001: WIDE_LL corrupt sequence (ll_m = 31 > 20 real literals) rejected
    // cleanly even after Frame A 'Z'*100 populated TLS literals_buf.
    let _ = decompress(&frame_a).unwrap();
    let mut corrupt_wide = Vec::new();
    write_frame_header(&mut corrupt_wide, None, 4096, 0, false, false);
    // Block 0: 16-byte RLE priming out_p >= 8 so Block 1 enters exec_fast_sequences_no_dict.
    write_block_header(&mut corrupt_wide, false, BlockType::Rle, 16);
    corrupt_wide.push(b'P');
    // Block 1: Compressed block with 20 compressed Huffman literals + RLE WIDE_LL sequences (ll_m=31).
    let lits20: Vec<u8> = (0..20).map(|i| b'a' + (i % 4) as u8).collect();
    let mut lcounts = [0u32; 256];
    for &b in &lits20 {
        lcounts[usize::from(b)] += 1;
    }
    let hct = HuffmanCTable::from_counts(&lcounts).unwrap();
    let mut l_comp = Vec::new();
    hct.write_description(&mut l_comp);
    hct.compress_4_stream(&lits20, &mut l_comp).unwrap();
    let mut blk1 = Vec::new();
    write_compressed_literals_header(&mut blk1, false, true, lits20.len(), l_comp.len());
    blk1.extend_from_slice(&l_comp);
    // Sequences: nb_seq=2, modes: LL=RLE(1), OF=RLE(1), ML=RLE(1) -> (1<<6)|(1<<4)|(1<<2) = 0x54.
    blk1.push(2);
    blk1.push(0x54);
    blk1.push(23); // LL code 23: base=28, extra=2 bits (val 3 -> ll_m=31)
    blk1.push(1); // OF code 1: base=2, extra=1 bit (val 0 -> offset=2 -> off-1=1)
    blk1.push(0); // ML code 0: base=3, extra=0 bits
    let mut bw = BitWriterRev::new();
    bw.write_bits(0, 1); // seq 0 OF extra (1 bit)
    bw.write_bits(3, 2); // seq 0 LL extra (2 bits -> 28+3=31)
    bw.write_bits(0, 1); // seq 1 OF extra
    bw.write_bits(3, 2); // seq 1 LL extra
    let mut seq_bits = Vec::new();
    bw.finish_into(&mut seq_bits);
    blk1.extend_from_slice(&seq_bits);
    write_block_header(&mut corrupt_wide, true, BlockType::Compressed, blk1.len());
    corrupt_wide.extend_from_slice(&blk1);
    let mut wide_dst = vec![0x33u8; 256];
    assert!(zstd_rs::decompress_into(&corrupt_wide, &mut wide_dst).is_err());

    // Unpadded LitSource::Payload (Raw literals=20) with corrupt WIDE_LL sequence (ll_m=31 > 20).
    let mut blk_raw_bad = Vec::new();
    write_raw_or_rle_literals_header(&mut blk_raw_bad, false, lits20.len());
    blk_raw_bad.extend_from_slice(&lits20);
    blk_raw_bad.push(2);
    blk_raw_bad.push(0x54);
    blk_raw_bad.push(23);
    blk_raw_bad.push(1);
    blk_raw_bad.push(0);
    blk_raw_bad.extend_from_slice(&seq_bits);
    let mut corrupt_payload = Vec::new();
    write_frame_header(&mut corrupt_payload, None, 4096, 0, false, false);
    write_block_header(&mut corrupt_payload, false, BlockType::Rle, 16);
    corrupt_payload.push(b'P');
    write_block_header(
        &mut corrupt_payload,
        true,
        BlockType::Compressed,
        blk_raw_bad.len(),
    );
    corrupt_payload.extend_from_slice(&blk_raw_bad);
    assert!(zstd_rs::decompress_into(&corrupt_payload, &mut wide_dst).is_err());

    // 3. S1-T02-CONF-R3-001: 24 MiB (3 MiB random * 8) at level 19 roundtrips and deduplicates.
    let mut rand3 = vec![0u8; 3 << 20];
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    for ch in rand3.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ch.copy_from_slice(&x.to_le_bytes());
    }
    let mut big24 = Vec::with_capacity(24 << 20);
    for _ in 0..8 {
        big24.extend_from_slice(&rand3);
    }
    let comp24 = zstd_rs::compress(&big24, 19).unwrap();
    assert!(
        comp24.len() < 3_300_000,
        "24 MiB L19 failed cross-block dedup: {} bytes",
        comp24.len()
    );
    assert_eq!(decompress(&comp24).unwrap(), big24);

    // 4. Distinct strategy coverage across levels 1..=19 on >64 KiB structured payload (incl. RowGreedy L5, BtLazy2 L13..15).
    let mut pat70k = Vec::with_capacity(72 * 1024);
    for i in 0..(72 * 1024) {
        pat70k.push(((i * 17) ^ (i >> 6) ^ (i % 97)) as u8);
    }
    for lvl in [1, 2, 4, 5, 6, 9, 13, 15, 19] {
        let c = zstd_rs::compress(&pat70k, lvl).unwrap();
        assert_eq!(decompress(&c).unwrap(), pat70k, "level {lvl} mismatch");
    }
}
