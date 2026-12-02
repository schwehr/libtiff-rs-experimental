// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Wave 3A Re-Review #2 remediation regression tests for `PackBits`, `LZW`, and `SGILog`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use libtiff_core::codecs::lzw::{LzwCodec, LzwDecodeMode};
use libtiff_core::codecs::packbits::{decode_packbits, encode_packbits_row};
use libtiff_core::codecs::sgilog::{
    SgiLogCodec, SgiLogDataFmt, SgiLogEncode, SgiLogOptions, SgiLogScheme, log_luv32_from_xyz,
};
use libtiff_core::codecs::{Codec, CodecParams, PackBitsCodec};
use libtiff_core::common::{
    AllocTracker, ByteOrder, OpenOptions, Photometric, Result, TiffError, compression,
};
use libtiff_core::{ContainerFormat, MemIo, TiffFile, tag_ids};

fn assert_alloc_limit<T>(res: Result<T>) {
    match res {
        Err(TiffError::AllocationLimitExceeded { .. }) => {}
        Err(other) => panic!("expected AllocationLimitExceeded, got {other:?}"),
        Ok(_) => panic!("expected AllocationLimitExceeded, got Ok"),
    }
}

fn prng_bytes(mut seed: u32, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        out.push((seed & 0xFF) as u8);
    }
    out
}

fn pack_codes_msb(codes: &[(u16, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = 0u64;
    let mut bits = 0u8;
    for &(code, nbits) in codes {
        buf = (buf << nbits) | u64::from(code);
        bits += nbits;
        while bits >= 8 {
            bits -= 8;
            out.push(u8::try_from(buf >> bits).unwrap());
            buf &= (1u64 << bits) - 1;
        }
    }
    if bits > 0 {
        out.push(u8::try_from(buf << (8 - bits)).unwrap());
    }
    out
}

fn pack_codes_lsb(codes: &[(u16, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = 0u64;
    let mut bits = 0u8;
    for &(code, nbits) in codes {
        buf |= u64::from(code) << bits;
        bits += nbits;
        while bits >= 8 {
            out.push((buf & 0xFF) as u8);
            buf >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((buf & 0xFF) as u8);
    }
    out
}

fn setup_stripped_tiff(
    dims: (u32, u32),
    bps: u16,
    spp: u16,
    photo: Photometric,
    comp: u16,
    rps: u32,
    opts: OpenOptions,
) -> TiffFile<MemIo> {
    let (w, h) = dims;
    let mut tf = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts).unwrap();
    tf.set_field_u32(tag_ids::IMAGEWIDTH, w).unwrap();
    tf.set_field_u32(tag_ids::IMAGELENGTH, h).unwrap();
    tf.set_field_u16(tag_ids::BITSPERSAMPLE, bps).unwrap();
    tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, spp).unwrap();
    tf.set_field_u16(tag_ids::PHOTOMETRIC, photo as u16)
        .unwrap();
    tf.set_field_u16(tag_ids::COMPRESSION, comp).unwrap();
    tf.set_field_u16(tag_ids::PLANARCONFIG, 1).unwrap();
    tf.set_field_u32(tag_ids::ROWSPERSTRIP, rps).unwrap();
    tf
}

// ---------------------------------------------------------------------------
// 1. PackBits S1-T15 fast stack/uncapped encode + budget & state-machine parity
// ---------------------------------------------------------------------------

#[test]
fn packbits_short_stack_path_matches_incremental_guard_and_edges() {
    // Exercise every state transition in `encode_packbits_row_short_stack` (`len <= 512`)
    // and compare byte-for-byte against `OutputBudgetGuard` incremental encoding.
    let mut edge_rows: Vec<Vec<u8>> = vec![
        vec![],
        vec![0xAA],
        vec![0xAA, 0xAA],
        vec![0xAA; 128],
        vec![0xAA; 129],
        vec![1, 2, 2],
        vec![1, 2, 2, 2],
        vec![1, 2, 2, 2, 2, 3],
        vec![1, 2, 2, 3, 4],
        vec![1, 2, 2, 3, 3],
        (0u8..=126).chain([0x7F, 0x7F]).collect(),
        (0u8..=126).chain([0x7F, 0x80]).collect(),
        (0u8..=125).chain([0x7E, 0x7E, 0x55]).collect(),
        (0u8..=125).chain([0x7E, 0x7E, 0x55, 0x55]).collect(),
        vec![0x01].into_iter().chain([0x77; 130]).collect(),
    ];
    for len in [1usize, 7, 15, 64, 127, 128, 129, 256, 310, 511, 512] {
        let mut row = prng_bytes(0xCAFE_0000 ^ u32::try_from(len).unwrap(), len);
        for chunk in row.chunks_mut(19) {
            if chunk.len() >= 4 && (chunk[0] & 1) == 0 {
                chunk[1] = chunk[0];
                chunk[2] = chunk[0];
            }
        }
        edge_rows.push(row);
    }

    let mut adv_512 = Vec::with_capacity(512);
    for idx in 0usize..512 {
        let block = idx / 5;
        let v = match idx % 5 {
            0 => u8::try_from((block * 3 + 1) & 0xFF).unwrap(),
            1 | 2 => u8::try_from((block * 3 + 2) & 0xFF).unwrap(),
            _ => u8::try_from((block * 3 + 3) & 0xFF).unwrap(),
        };
        adv_512.push(v);
    }
    edge_rows.push(adv_512);
    let mut pb = PackBitsCodec::new();
    for row in &edge_rows {
        let mut via_fn = Vec::new();
        encode_packbits_row(row, &mut via_fn);

        let mut dec = vec![0u8; row.len()];
        assert_eq!(decode_packbits(&via_fn, &mut dec).unwrap(), row.len());
        assert_eq!(&dec, row);

        // Compare against incremental `OutputBudgetGuard` path on a 2-row strip where
        // total worst_case exceeds `max_cumulated` when input is compressible, or single-row
        // via multi-row chunking under a sufficient incremental budget.
        let mut two_rows = Vec::with_capacity(row.len() * 2);
        two_rows.extend_from_slice(row);
        two_rows.extend_from_slice(row);

        let uncapped_p = CodecParams::for_strip(
            compression::PACKBITS,
            u32::try_from(row.len()).unwrap(),
            2,
            8,
            1,
        )
        .unwrap();
        pb.setup_encode(&uncapped_p).unwrap();
        let mut via_codec = Vec::new();
        pb.encode_strip_or_tile(&uncapped_p, &two_rows, &mut via_codec)
            .unwrap();
        let mut expected_two = via_fn.clone();
        expected_two.extend_from_slice(&via_fn);
        assert_eq!(via_codec, expected_two);

        // Also test attached uncapped tracker, ratio-only tracker (`!is_capped()`), and pre-sized output reuse.
        let mut ext_uncapped = uncapped_p.clone();
        ext_uncapped.alloc_tracker = Some(Arc::new(AllocTracker::new(&OpenOptions::default())));
        via_codec.clear();
        pb.encode_strip_or_tile(&ext_uncapped, &two_rows, &mut via_codec)
            .unwrap();
        assert_eq!(via_codec, expected_two);

        let mut ratio_only = uncapped_p.clone();
        ratio_only.open_options.max_compression_ratio = Some(4.0);
        let mut ratio_out = Vec::with_capacity(two_rows.len() + 64);
        pb.encode_strip_or_tile(&ratio_only, &two_rows, &mut ratio_out)
            .unwrap();
        assert_eq!(ratio_out, expected_two);

        // Adversarial worst-case (`[a, b, b, c, c, ...]` > 512 bytes output for `<= 512` input)
        // respects tight cap instead of pre-reserving an underestimated buffer.
        if row.len() == 512 && via_fn.len() > 520 {
            let mut tight_single = uncapped_p.clone();
            tight_single.row_bytes = 512;
            tight_single.open_options.max_single_mem_alloc = Some(520);
            pb.setup_encode(&tight_single).unwrap();
            assert_alloc_limit(pb.encode_strip_or_tile(&tight_single, row, &mut Vec::new()));
            let mut single_enc = Vec::new();
            pb.encode_strip_or_tile(&uncapped_p, row, &mut single_enc)
                .unwrap();
            assert_eq!(single_enc, via_fn);
        }

        let mut single_cap = uncapped_p.clone();
        single_cap.open_options.max_single_mem_alloc = Some(4096);
        let mut cap_out = Vec::new();
        pb.encode_strip_or_tile(&single_cap, &two_rows, &mut cap_out)
            .unwrap();
        assert_eq!(cap_out, expected_two);
    }

    // Exercise `encode_packbits_row_impl` (>512 B) `run == 128` reset and `merged_n == 127` literal-run merge.
    let mut long_128_merge = vec![7u8; 128];
    let lit_len_before = long_128_merge.len();
    for i in 0u8..126u8 {
        long_128_merge.push((i % 17).wrapping_add(1));
    }
    long_128_merge[lit_len_before + 124] = 99;
    long_128_merge[lit_len_before + 125] = 99;
    long_128_merge.push(77);
    long_128_merge.push(55);
    long_128_merge.resize(650, 0x33);
    let mut long_enc = Vec::new();
    encode_packbits_row(&long_128_merge, &mut long_enc);
    let mut long_dec = vec![0u8; long_128_merge.len()];
    assert_eq!(
        decode_packbits(&long_enc, &mut long_dec).unwrap(),
        long_128_merge.len()
    );
    assert_eq!(long_dec, long_128_merge);

    // Exercise `can_prealloc_worst == false` (OutputBudgetGuard incremental path) on compressible 310B rows
    // vs incompressible failure, plus exact output parity with stack fast path.
    let mut comp_row = vec![0x00u8; 100];
    comp_row.extend_from_slice(&[1, 2, 3, 4, 4, 5, 6, 6, 7]);
    comp_row.resize(310, 0xFF);
    let mut multi = Vec::with_capacity(310 * 4);
    for _ in 0..4 {
        multi.extend_from_slice(&comp_row);
    }
    let mut fast_multi = Vec::new();
    let p_multi = CodecParams::for_strip(compression::PACKBITS, 310, 4, 8, 1).unwrap();
    pb.setup_encode(&p_multi).unwrap();
    pb.encode_strip_or_tile(&p_multi, &multi, &mut fast_multi)
        .unwrap();

    // `worst_case` is 4 * 313 = 1252; set max_cumulated = 256 so `rem_ok == false`, forcing `Some(guard)`.
    let mut inc_p = p_multi.clone();
    inc_p.open_options.max_cumulated_mem_alloc = Some(256);
    let mut inc_multi = Vec::new();
    pb.encode_strip_or_tile(&inc_p, &multi, &mut inc_multi)
        .unwrap();
    assert_eq!(inc_multi, fast_multi);

    // Same cap with incompressible multi-row strip hits `AllocationLimitExceeded` in incremental guard.
    let noisy_multi = prng_bytes(0x5555_1234, 310 * 4);
    assert_alloc_limit(pb.encode_strip_or_tile(&inc_p, &noisy_multi, &mut Vec::new()));

    // Whole-image TiffFile MemIo PackBits 1-bit text-like (310B x 256 strips, rps=1) and RGB8 (rps=1 & rps=16).
    let mut text1 = vec![0u8; 310 * 256];
    for y in 0..256usize {
        if (y % 16) < 10 {
            let row = &mut text1[y * 310..(y + 1) * 310];
            let seg = prng_bytes(0x1111 + u32::try_from(y).unwrap(), 60);
            row[40..100].copy_from_slice(&seg);
            row[150..180].fill(0xFF);
        }
    }
    let mut tf_pb = setup_stripped_tiff(
        (2480, 256),
        1,
        1,
        Photometric::MinIsWhite,
        compression::PACKBITS,
        1,
        OpenOptions::default(),
    );
    for s in 0..256u32 {
        let start = s as usize * 310;
        assert_eq!(
            tf_pb
                .write_encoded_strip(s, &text1[start..start + 310])
                .unwrap(),
            310
        );
    }
    let bytes = tf_pb.close().unwrap().into_vec();
    let mut tf_r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
    let mut row_out = [0u8; 310];
    for s in 0..256u32 {
        assert_eq!(tf_r.read_encoded_strip(s, &mut row_out).unwrap(), 310);
        let start = s as usize * 310;
        assert_eq!(&row_out[..], &text1[start..start + 310]);
    }

    let rgb = prng_bytes(0x7777, 64 * 32 * 3);
    for rps in [1u32, 16] {
        let mut tf_rgb = setup_stripped_tiff(
            (64, 32),
            8,
            3,
            Photometric::Rgb,
            compression::PACKBITS,
            rps,
            OpenOptions::default(),
        );
        let nstrips = 32u32.div_ceil(rps);
        for s in 0..nstrips {
            let start = (s * rps) as usize * 64 * 3;
            let end = ((s + 1) * rps).min(32) as usize * 64 * 3;
            assert_eq!(
                tf_rgb.write_encoded_strip(s, &rgb[start..end]).unwrap(),
                end - start
            );
        }
        let b = tf_rgb.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(b), "r").unwrap();
        let mut dec_rgb = vec![0u8; rgb.len()];
        for s in 0..nstrips {
            let start = (s * rps) as usize * 64 * 3;
            let end = ((s + 1) * rps).min(32) as usize * 64 * 3;
            assert_eq!(
                r.read_encoded_strip(s, &mut dec_rgb[start..end]).unwrap(),
                end - start
            );
        }
        assert_eq!(dec_rgb, rgb);
    }
}

// ---------------------------------------------------------------------------
// 2 & 5. LZW hash mixing (PERF-S1T16-W3R2-001) & decode fast paths (PERF-002)
// ---------------------------------------------------------------------------

#[test]
fn lzw_knuth_hash_rgb_strips_and_decode_fast_paths() {
    // 640x64 RGB noise/gradient strips (`rps=16`) encode + decode roundtrip.
    let mut rgb = Vec::with_capacity(640 * 64 * 3);
    let mut rng = 0x9E37_79B9_u32;
    for y in 0..64u32 {
        for x in 0..640u32 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rgb.push(((x + (rng & 7)) & 0xFF) as u8);
            rgb.push(((y * 4 + ((rng >> 3) & 7)) & 0xFF) as u8);
            rgb.push((((x ^ y) + ((rng >> 6) & 15)) & 0xFF) as u8);
        }
    }
    let mut tf = setup_stripped_tiff(
        (640, 64),
        8,
        3,
        Photometric::Rgb,
        compression::LZW,
        16,
        OpenOptions::default(),
    );
    let strip_bytes = 640 * 16 * 3;
    for s in 0..4u32 {
        let start = s as usize * strip_bytes;
        assert_eq!(
            tf.write_encoded_strip(s, &rgb[start..start + strip_bytes])
                .unwrap(),
            strip_bytes
        );
    }
    let tiff_bytes = tf.close().unwrap().into_vec();
    let mut tf_r = TiffFile::open(MemIo::read_only(tiff_bytes), "r").unwrap();
    let mut dec = vec![0u8; rgb.len()];
    for s in 0..4u32 {
        let start = s as usize * strip_bytes;
        assert_eq!(
            tf_r.read_encoded_strip(s, &mut dec[start..start + strip_bytes])
                .unwrap(),
            strip_bytes
        );
    }
    assert_eq!(dec, rgb);

    // Constant runs (`KwKwK` across <=8, <=16, >16, and >512 copy fallback).
    let const_raw = vec![0x5Au8; 150_000];
    let p_const = CodecParams::for_strip(compression::LZW, 150_000, 1, 8, 1).unwrap();
    let mut enc = LzwCodec::new();
    enc.setup_encode(&p_const).unwrap();
    let mut const_enc = Vec::new();
    enc.encode_strip_or_tile(&p_const, &const_raw, &mut const_enc)
        .unwrap();

    let mut dec_c = LzwCodec::new();
    dec_c.setup_decode(&p_const).unwrap();
    let mut const_dec = vec![0u8; const_raw.len()];
    assert_eq!(
        dec_c
            .decode_strip_or_tile(&p_const, &const_enc, &mut const_dec)
            .unwrap(),
        const_raw.len()
    );
    assert_eq!(const_dec, const_raw);

    // `< 4`-byte stream triggers `read_lzw_code_tail` on initial CLEAR and EOF.
    let p_tiny = CodecParams::for_strip(compression::LZW, 4, 1, 8, 1).unwrap();
    assert!(
        dec_c
            .decode_strip_or_tile(&p_tiny, &[0x80], &mut [0u8; 4])
            .is_err()
    );
    assert!(
        dec_c
            .decode_strip_or_tile(&p_tiny, &[0x80, 0x20], &mut [0u8; 4])
            .is_err()
    );

    // Non-constant KwKwK across `plen < 8`, `8 <= plen < 16`, and `plen >= 16` (full and truncated),
    // plus non-constant `str_len > 16` backref (full and truncated) in both MSB and LSB modes.
    for (mode, is_lsb) in [
        (LzwDecodeMode::StandardMsb, false),
        (LzwDecodeMode::LegacyMsbNoEarlyChange, false),
        (LzwDecodeMode::LegacyLsbCompat, true),
    ] {
        // Build sequence with base "AB":
        // 65 ('A'), 66 ('B') -> [258="AB"]
        // 258 ("AB") -> [259="BA"]
        // 258 ("AB") -> [260="ABA"]
        // 260 ("ABA") -> [261="ABAA"]
        // ... keep calling prev_code+1 to grow non-const chain, then repeat 260..274 and KwKwK!
        let mut codes: Vec<(u16, u8)> = vec![(256, 9), (b'A' as u16, 9), (b'B' as u16, 9)];
        let mut expected = Vec::from(*b"AB");
        let mut dict: Vec<Vec<u8>> = vec![vec![]; 258];
        let mut prev_str = vec![b'B'];
        let mut add_token =
            |c: u16, dict: &mut Vec<Vec<u8>>, prev: &mut Vec<u8>, exp: &mut Vec<u8>| {
                codes.push((c, 9));
                let tok = if c < 256 {
                    vec![u8::try_from(c).unwrap()]
                } else if (c as usize) < dict.len() {
                    dict[c as usize].clone()
                } else {
                    let mut t = prev.clone();
                    t.push(prev[0]);
                    t
                };
                let mut new_entry = prev.clone();
                new_entry.push(tok[0]);
                dict.push(new_entry);
                exp.extend_from_slice(&tok);
                *prev = tok;
            };
        dict.push(b"AB".to_vec());
        // After initial A, B: 258="AB", prev="B", free_ent=259
        // First emit 258 -> 259="BA", prev="AB"
        add_token(258, &mut dict, &mut prev_str, &mut expected);
        // KwKwK at plen=2 (< 8): emit 260 -> "ABA"
        add_token(260, &mut dict, &mut prev_str, &mut expected);
        // Grow chain length up to 10 (by always referencing the previous entry + 1 or emitting 260..):
        // Wait: `add_token(dict.len() - 1)` emits `prev` + wait: if we emit `prev_code` (which is `dict.len() - 2`),
        // `new_entry = prev + prev[0]`, then emitting `dict.len() - 1` grows length by +1!
        for _ in 0..16 {
            let last_added = u16::try_from(dict.len() - 1).unwrap();
            add_token(last_added, &mut dict, &mut prev_str, &mut expected);
        }
        assert!((8..16).contains(&prev_str.len()));
        let mid_trunc_len = expected.len() - 4;
        // Now `prev_str` has length in `8..16` (non-const `8 <= plen < 16`)! Trigger KwKwK (`c == dict.len()`):
        let kw_mid = u16::try_from(dict.len()).unwrap();
        add_token(kw_mid, &mut dict, &mut prev_str, &mut expected);
        // Grow further to plen >= 16:
        for _ in 0..14 {
            let last_added = u16::try_from(dict.len() - 1).unwrap();
            add_token(last_added, &mut dict, &mut prev_str, &mut expected);
        }
        assert!(prev_str.len() >= 16);
        // Emit >16 non-const backref:
        let big_code = u16::try_from(dict.len() - 1).unwrap();
        add_token(big_code, &mut dict, &mut prev_str, &mut expected);
        // Trigger non-const KwKwK at `plen >= 16` (`emit_kwkwk_gt16`!):
        let kw_big = u16::try_from(dict.len()).unwrap();
        add_token(kw_big, &mut dict, &mut prev_str, &mut expected);
        codes.push((257, 9));

        let stream = if is_lsb {
            pack_codes_lsb(&codes)
        } else {
            pack_codes_msb(&codes)
        };
        let p_full = CodecParams::for_strip(
            compression::LZW,
            u32::try_from(expected.len()).unwrap(),
            1,
            8,
            1,
        )
        .unwrap();
        let mut d = LzwCodec::with_decode_mode(mode);
        d.setup_decode(&p_full).unwrap();
        let mut got = vec![0u8; expected.len()];
        assert_eq!(
            d.decode_strip_or_tile(&p_full, &stream, &mut got).unwrap(),
            expected.len()
        );
        assert_eq!(got, expected);

        // Truncated right inside the final `plen >= 16` KwKwK (`expected.len() - 5`) and `8 < str_len <= 16`.
        let p_mid = CodecParams::for_strip(
            compression::LZW,
            u32::try_from(mid_trunc_len).unwrap(),
            1,
            8,
            1,
        )
        .unwrap();
        let mut got_mid = vec![0u8; mid_trunc_len];
        assert_eq!(
            d.decode_strip_or_tile(&p_mid, &stream, &mut got_mid)
                .unwrap(),
            mid_trunc_len
        );
        assert_eq!(got_mid, expected[..mid_trunc_len]);

        let trunc_len = expected.len() - 5;
        let p_trunc =
            CodecParams::for_strip(compression::LZW, u32::try_from(trunc_len).unwrap(), 1, 8, 1)
                .unwrap();
        let mut got_trunc = vec![0u8; trunc_len];
        assert_eq!(
            d.decode_strip_or_tile(&p_trunc, &stream, &mut got_trunc)
                .unwrap(),
            trunc_len
        );
        assert_eq!(got_trunc, expected[..trunc_len]);
    }

    // Exercise `is_fast_uncapped_encode` with `Some(uncapped)` matching vs mismatched external tracker.
    let ext1 = Arc::new(AllocTracker::new(&OpenOptions::default()));
    let ext2 = Arc::new(AllocTracker::new(&OpenOptions::default()));
    let mut p_ext1 = CodecParams::for_strip(compression::LZW, 64, 1, 8, 1).unwrap();
    p_ext1.alloc_tracker = Some(Arc::clone(&ext1));
    let mut c_ext = LzwCodec::new();
    c_ext.setup_encode(&p_ext1).unwrap();
    let mut out_e = Vec::new();
    c_ext
        .encode_strip_or_tile(&p_ext1, &[0x33u8; 64], &mut out_e)
        .unwrap();
    let mut p_ext2 = p_ext1.clone();
    p_ext2.alloc_tracker = Some(Arc::clone(&ext2));
    c_ext.pre_encode(&p_ext2, 0).unwrap();
    assert_eq!(ext1.used_bytes(), 0);
    assert_eq!(ext2.used_bytes(), 8192 * 8);
    c_ext.cleanup();
    assert_eq!(ext2.used_bytes(), 0);
}

// ---------------------------------------------------------------------------
// 3. LZW SAFE-S1T16-W3R2-001: OOM after dictionary clear + codec/TiffFile reuse
// ---------------------------------------------------------------------------

#[test]
fn lzw_oom_clear_reuse_all_four_scenarios() {
    // 1. Direct 1-clear OOM (`32,768 B` noisy strip) + `pre_encode` + `encode_strip_or_tile` (`4,096 B`).
    let noisy32k = prng_bytes(0x1357_9BDF, 32_768);
    let mut cap_1clear = CodecParams::for_strip(compression::LZW, 32_768, 1, 8, 1).unwrap();
    cap_1clear.open_options.max_cumulated_mem_alloc = Some(75_536);
    let mut codec = LzwCodec::new();
    codec.setup_encode(&cap_1clear).unwrap();
    assert_alloc_limit(codec.encode_strip_or_tile(&cap_1clear, &noisy32k, &mut Vec::new()));

    let reuse_src = prng_bytes(0x2468_ACE0, 4_096);
    let p_reuse = CodecParams::for_strip(compression::LZW, 4_096, 1, 8, 1).unwrap();
    codec.pre_encode(&p_reuse, 0).unwrap();
    let mut reuse_enc = Vec::new();
    codec
        .encode_strip_or_tile(&p_reuse, &reuse_src, &mut reuse_enc)
        .unwrap();
    codec.setup_decode(&p_reuse).unwrap();
    let mut reuse_dec = vec![0u8; 4_096];
    assert_eq!(
        codec
            .decode_strip_or_tile(&p_reuse, &reuse_enc, &mut reuse_dec)
            .unwrap(),
        4_096
    );
    assert_eq!(reuse_dec, reuse_src);

    // 2 & 3. `TiffFile` `32768x2` (`rps=1`) OOM on strip 0 after 1 clear (`cap=74_536`)
    // and multi-clear (`cap=79_536`), followed by strip 1 write + decode (no corruption, no hang).
    for cap in [74_536u64, 79_536u64] {
        let mut tf = setup_stripped_tiff(
            (32_768, 2),
            8,
            1,
            Photometric::MinIsBlack,
            compression::LZW,
            1,
            OpenOptions {
                max_cumulated_mem_alloc: Some(cap),
                ..OpenOptions::default()
            },
        );
        assert_alloc_limit(tf.write_encoded_strip(0, &noisy32k));

        let strip1_const = vec![0x41u8; 32_768];
        assert_eq!(tf.write_encoded_strip(1, &strip1_const).unwrap(), 32_768);
        let off1 = usize::try_from(tf.strile_offset(1).unwrap()).unwrap();
        let bc1 = usize::try_from(tf.strile_byte_count(1).unwrap()).unwrap();
        let raw_s1 = &tf.io().as_slice()[off1..off1 + bc1];
        let p_s1 = CodecParams::for_strip(compression::LZW, 32_768, 1, 8, 1).unwrap();
        let mut d_s1 = LzwCodec::new();
        d_s1.setup_decode(&p_s1).unwrap();
        let mut out1 = vec![0u8; 32_768];
        assert_eq!(
            d_s1.decode_strip_or_tile(&p_s1, raw_s1, &mut out1).unwrap(),
            32_768
        );
        assert_eq!(out1, strip1_const);
    }

    // Full `TiffFile` close + `read_encoded_strip` after multi-clear OOM on strip 0.
    {
        let mut tf = setup_stripped_tiff(
            (32_768, 2),
            8,
            1,
            Photometric::MinIsBlack,
            compression::LZW,
            1,
            OpenOptions {
                max_cumulated_mem_alloc: Some(102_000),
                ..OpenOptions::default()
            },
        );
        assert_alloc_limit(tf.write_encoded_strip(0, &noisy32k));
        let strip1_const = vec![0x41u8; 32_768];
        let strip0_const = vec![0x42u8; 32_768];
        assert_eq!(tf.write_encoded_strip(1, &strip1_const).unwrap(), 32_768);
        assert_eq!(tf.write_encoded_strip(0, &strip0_const).unwrap(), 32_768);
        let bytes = tf.close().unwrap().into_vec();
        let mut reader = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let mut out0 = vec![0u8; 32_768];
        let mut out1 = vec![0u8; 32_768];
        assert_eq!(reader.read_encoded_strip(0, &mut out0).unwrap(), 32_768);
        assert_eq!(reader.read_encoded_strip(1, &mut out1).unwrap(), 32_768);
        assert_eq!(out0, strip0_const);
        assert_eq!(out1, strip1_const);
    }

    // 4. Direct `256,000 B` noisy strip OOM under `cap=285,536` + `b"0123456789ABCDEF"` non-hang & decode.
    let noisy256k = prng_bytes(0xDEAD_BEEF, 256_000);
    let mut cap_multi = CodecParams::for_strip(compression::LZW, 256_000, 1, 8, 1).unwrap();
    cap_multi.open_options.max_cumulated_mem_alloc = Some(285_536);
    let mut c2 = LzwCodec::new();
    c2.setup_encode(&cap_multi).unwrap();
    assert_alloc_limit(c2.encode_strip_or_tile(&cap_multi, &noisy256k, &mut Vec::new()));

    let tail_src = b"0123456789ABCDEF";
    let p_tail = CodecParams::for_strip(compression::LZW, 16, 1, 8, 1).unwrap();
    c2.pre_encode(&p_tail, 0).unwrap();
    let mut tail_enc = Vec::new();
    c2.encode_strip_or_tile(&p_tail, tail_src, &mut tail_enc)
        .unwrap();
    c2.setup_decode(&p_tail).unwrap();
    let mut tail_dec = [0u8; 16];
    assert_eq!(
        c2.decode_strip_or_tile(&p_tail, &tail_enc, &mut tail_dec)
            .unwrap(),
        16
    );
    assert_eq!(&tail_dec, tail_src);
}

// ---------------------------------------------------------------------------
// 4. LZW SAFE-S1T16-W3R2-002: `post_encode` reuses anonymous tracker & transfers
// ---------------------------------------------------------------------------

#[test]
fn lzw_post_encode_anonymous_tracker_reuses_budget_and_transfers() {
    // Exact repro: `alloc_tracker = None`, `max_cumulated_mem_alloc = Some(81_920)` (`65_536 + 16_384`),
    // stream chunks until output hits `len == cap == 16_384`, then `post_encode` must fail cleanly
    // with `AllocationLimitExceeded` and NEVER double `output` to `32_768 B`.
    let mut params = CodecParams::for_strip(compression::LZW, 32_768, 1, 8, 1).unwrap();
    params.open_options.max_cumulated_mem_alloc = Some(81_920);
    let mut codec = LzwCodec::new();
    codec.setup_encode(&params).unwrap();

    let mut out = Vec::with_capacity(16_384);
    out.resize(16_380, 0xAA);
    let chunk = prng_bytes(0xCAFE_BABE, 256);
    for &b in &chunk {
        if out.len() + 8 >= 16_384 {
            break;
        }
        codec.encode_chunk(&[b], &mut out).unwrap();
    }
    // Pad output length up to near capacity while keeping capacity == 16_384, or let encode_chunk fill.
    // Better: drive fresh codec with natural chunks until `out.capacity() == 16_384` and `out.len() > 16_376`:
    let mut codec2 = LzwCodec::new();
    codec2.setup_encode(&params).unwrap();
    let mut nat_out = Vec::new();
    let stream_data = prng_bytes(0xABCD_1234, 24_000);
    for byte in stream_data.chunks(2) {
        if nat_out.capacity() == 16_384 && nat_out.len() >= 16_384 {
            break;
        }
        codec2.encode_chunk(byte, &mut nat_out).unwrap();
    }
    assert_eq!(nat_out.capacity(), 16_384);
    assert!(nat_out.len() >= 16_376);
    assert_alloc_limit(codec2.post_encode(&params, &mut nat_out));
    assert_eq!(nat_out.capacity(), 16_384);

    // Also test `post_encode` with `enc_hash_res` transfer onto a different external tracker
    // (both success and tight-cap failure) and `Ready` flush error under cumulated cap `65_536 + 16`.
    let p_uncapped = CodecParams::for_strip(compression::LZW, 32, 1, 8, 1).unwrap();
    let mut c_xfer = LzwCodec::new();
    c_xfer.setup_encode(&p_uncapped).unwrap();
    let mut xfer_out = Vec::new();
    c_xfer.encode_chunk(b"ABCDABCD", &mut xfer_out).unwrap();

    let ext_ok = Arc::new(AllocTracker::new(&OpenOptions {
        max_cumulated_mem_alloc: Some(128 * 1024),
        ..OpenOptions::default()
    }));
    let mut p_ext_ok = p_uncapped.clone();
    p_ext_ok.alloc_tracker = Some(Arc::clone(&ext_ok));
    c_xfer.post_encode(&p_ext_ok, &mut xfer_out).unwrap();
    assert_eq!(ext_ok.used_bytes(), 8192 * 8);

    let ext_tight = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(1024),
        ..OpenOptions::default()
    }));
    let mut p_ext_tight = p_uncapped.clone();
    p_ext_tight.alloc_tracker = Some(ext_tight);
    c_xfer.setup_encode(&p_uncapped).unwrap();
    assert_alloc_limit(c_xfer.post_encode(&p_ext_tight, &mut Vec::new()));

    // `Ready` flush, `Streaming` pending flush, and `CODE_EOI` flush failures when
    // `enc_hash` fits cumulated cap (`65_536 + 16`) and `almost16` has 15/15 bytes.
    let mut p_cum16 = p_uncapped;
    p_cum16.open_options.max_cumulated_mem_alloc = Some(8192 * 8 + 16);
    let mut c_flush = LzwCodec::new();
    c_flush.setup_encode(&p_cum16).unwrap();
    let mut almost16 = vec![0u8; 15];
    almost16.shrink_to_fit();
    assert_alloc_limit(c_flush.post_encode(&p_cum16, &mut almost16));

    // `Streaming` pending flush failure (`9 + 6*9 = 63` bits pending -> `+9 = 72 >= 64` flushes 8 B).
    let mut c_stream = LzwCodec::new();
    c_stream.setup_encode(&p_cum16).unwrap();
    let mut s_out = vec![0u8; 15];
    s_out.shrink_to_fit();
    c_stream.encode_chunk(b"ABCDEFG", &mut s_out).unwrap();
    assert_alloc_limit(c_stream.post_encode(&p_cum16, &mut s_out));

    // `CODE_EOI` flush failure (`9 + 5*9 = 54` bits -> pending `+9 = 63 < 64`, `EOI` `+9 = 72 >= 64`).
    let mut c_eoi = LzwCodec::new();
    c_eoi.setup_encode(&p_cum16).unwrap();
    let mut e_out = vec![0u8; 15];
    e_out.shrink_to_fit();
    c_eoi.encode_chunk(b"ABCDEF", &mut e_out).unwrap();
    assert_alloc_limit(c_eoi.post_encode(&p_cum16, &mut e_out));
}

// ---------------------------------------------------------------------------
// 6. SGILog32 S1-T18-CONF-W3A3-001: quad vs scalar parity at y_ok boundaries
// ---------------------------------------------------------------------------

#[test]
fn sgilog_luv32_quad_vs_scalar_boundary_parity() {
    let mut lower_pixels: Vec<[f32; 3]> = Vec::new();
    let lower_bits = [
        0x1F80_4000u32,
        0x1F80_4500,
        0x1F80_5000,
        0x1F80_58D7,
        0x1F80_6000,
        0x1F80_7000,
        0x1F80_8000,
        0x1F80_855B,
        0x1F80_85FF,
        0x1F80_8600,
    ];
    for &b in &lower_bits {
        lower_pixels.push([100.0, f32::from_bits(b), 10.0]);
        lower_pixels.push([100.0, -f32::from_bits(b), 10.0]);
    }
    let mut upper_pixels: Vec<[f32; 3]> = Vec::new();
    let upper_bits = [
        0x5F7E_F65Eu32,
        0x5F7E_F65F,
        0x5F7E_FA00,
        0x5F7E_FC00,
        0x5F7E_FFFF,
    ];
    for &b in &upper_bits {
        upper_pixels.push([1e19, f32::from_bits(b), 1e18]);
        upper_pixels.push([1e19, -f32::from_bits(b), 1e18]);
    }

    let mut all_pixels = Vec::new();
    all_pixels.extend_from_slice(&lower_pixels);
    all_pixels.extend_from_slice(&upper_pixels);
    // Keep odd tail pixel count (`quads + 3`) to cover both quad and scalar tail paths.
    all_pixels.push([0.2, 0.3, 0.1]);

    let width = u32::try_from(all_pixels.len()).unwrap();
    for bo in [ByteOrder::Little, ByteOrder::Big] {
        let mut raw_input = Vec::with_capacity(all_pixels.len() * 12);
        for &[x, y, z] in &all_pixels {
            for v in [x, y, z] {
                match bo {
                    ByteOrder::Little => raw_input.extend_from_slice(&v.to_le_bytes()),
                    ByteOrder::Big => raw_input.extend_from_slice(&v.to_be_bytes()),
                }
            }
        }

        // NoDither: exact 32-bit raw LogLuv32 parity between quad `SgiLogCodec` and scalar `log_luv32_from_xyz`.
        let mut opts_no = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, width, 1);
        opts_no.user_byte_order = bo;
        opts_no.encode_mode = SgiLogEncode::NoDither;
        let enc_no = SgiLogCodec::new(opts_no).encode(&raw_input).unwrap();
        let mut raw_opts = opts_no;
        raw_opts.data_fmt = SgiLogDataFmt::Raw;
        let mut raw_dec = vec![0u8; all_pixels.len() * 4];
        assert_eq!(
            SgiLogCodec::new(raw_opts)
                .decode(&enc_no, &mut raw_dec)
                .unwrap(),
            raw_dec.len()
        );
        for (idx, &xyz) in all_pixels.iter().enumerate() {
            let got = bo.read_u32(raw_dec[idx * 4..idx * 4 + 4].try_into().unwrap());
            let expected = log_luv32_from_xyz(xyz, SgiLogEncode::NoDither);
            assert_eq!(
                got,
                expected,
                "NoDither mismatch at px {idx} (y={:#010x}): got {got:#010x}, expected {expected:#010x}",
                xyz[1].to_bits()
            );
            if xyz[1].to_bits() == 0x1F80_4000 {
                assert_eq!(got, 0x0000_56C2);
            }
            if xyz[1].to_bits() == 0x5F7E_FFFF {
                assert_eq!(got, 0x7FFF_38EA);
            }
        }

        // RanDither: specifically verify `Le == 0` hits (`0x1F80_6000` etc.) ALWAYS emit neutral UV `0x56C2`
        // and upper-clamped (`0x5F7E_F65F..=0x5F7E_FFFF`) ALWAYS emit `L16 == 0x7FFF` / `0xFFFF`.
        let lower_quad = vec![[100.0f32, f32::from_bits(0x1F80_6000), 10.0]; 32];
        let mut lower_raw = Vec::with_capacity(lower_quad.len() * 12);
        for &[x, y, z] in &lower_quad {
            for v in [x, y, z] {
                match bo {
                    ByteOrder::Little => lower_raw.extend_from_slice(&v.to_le_bytes()),
                    ByteOrder::Big => lower_raw.extend_from_slice(&v.to_be_bytes()),
                }
            }
        }
        let mut opts_ran = SgiLogOptions::new(
            SgiLogScheme::SgiLog,
            Photometric::LogLuv,
            u32::try_from(lower_quad.len()).unwrap(),
            1,
        );
        opts_ran.user_byte_order = bo;
        opts_ran.encode_mode = SgiLogEncode::RanDither;
        let enc_low = SgiLogCodec::new(opts_ran).encode(&lower_raw).unwrap();
        let mut raw_low_opts = opts_ran;
        raw_low_opts.data_fmt = SgiLogDataFmt::Raw;
        let mut dec_low = vec![0u8; lower_quad.len() * 4];
        assert_eq!(
            SgiLogCodec::new(raw_low_opts)
                .decode(&enc_low, &mut dec_low)
                .unwrap(),
            dec_low.len()
        );
        let mut saw_le_zero = false;
        for px in dec_low.chunks_exact(4) {
            let v = bo.read_u32(px.try_into().unwrap());
            if (v & 0x7FFF_0000) == 0 {
                saw_le_zero = true;
                let u8_v = (v >> 8) & 0xFF;
                let v8_v = v & 0xFF;
                assert!(
                    (85..=86).contains(&u8_v) && (193..=194).contains(&v8_v),
                    "non-neutral UV at Le=0: {v:#010x}"
                );
            }
        }
        assert!(saw_le_zero, "expected RanDither to hit Le=0 at 0x1F80_6000");

        let upper_quad = vec![
            [1e19f32, f32::from_bits(0x5F7E_F65F), 1e18],
            [1e19f32, f32::from_bits(0x5F7E_FFFF), 1e18],
            [1e19f32, -f32::from_bits(0x5F7E_F65F), 1e18],
            [1e19f32, -f32::from_bits(0x5F7E_FFFF), 1e18],
        ];
        let mut upper_raw = Vec::with_capacity(upper_quad.len() * 12);
        for &[x, y, z] in &upper_quad {
            for v in [x, y, z] {
                match bo {
                    ByteOrder::Little => upper_raw.extend_from_slice(&v.to_le_bytes()),
                    ByteOrder::Big => upper_raw.extend_from_slice(&v.to_be_bytes()),
                }
            }
        }
        opts_ran.width = 4;
        let enc_hi = SgiLogCodec::new(opts_ran).encode(&upper_raw).unwrap();
        let mut raw_hi_opts = opts_ran;
        raw_hi_opts.data_fmt = SgiLogDataFmt::Raw;
        let mut dec_hi = vec![0u8; 16];
        assert_eq!(
            SgiLogCodec::new(raw_hi_opts)
                .decode(&enc_hi, &mut dec_hi)
                .unwrap(),
            16
        );
        for (k, px) in dec_hi.chunks_exact(4).enumerate() {
            let v = bo.read_u32(px.try_into().unwrap());
            let expected_l16 = if k < 2 { 0x7FFF } else { 0xFFFF };
            assert_eq!(
                v >> 16,
                expected_l16,
                "upper clamp mismatch at {k}: {v:#010x}"
            );
        }
    }
}
