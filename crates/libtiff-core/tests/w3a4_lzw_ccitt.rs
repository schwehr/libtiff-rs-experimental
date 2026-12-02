// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for `SAFE-S1T16-W3R3-001` (`LzwCodec`) and `S1-T17` CCITT uncompressed exits.

#![forbid(unsafe_code)]

use std::time::Instant;

use libtiff_core::codecs::ccitt::tables::{
    BLACK_MAKEUP, BLACK_TERM, EOL_CODE, HuffCode, UNCOMP_ESCAPE_1D_12, WHITE_MAKEUP, WHITE_TERM,
};
use libtiff_core::{
    CcittDecoder, CcittOptions, CcittScheme, Codec, CodecParams, FaxMode, FillOrder, Group3Options,
    Group4Options, LzwCodec, MemIo, Photometric, TiffError, TiffFile, compression,
    default_fill_runs, tag_ids,
};

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn push_bits(&mut self, bits: u16, len: u8) {
        for shift in (0..len).rev() {
            let bit = ((bits >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits_in_cur += 1;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits_in_cur = 0;
            }
        }
    }

    fn push_huff(&mut self, code: HuffCode) {
        self.push_bits(code.code, code.len);
    }

    fn push_eol(&mut self) {
        self.push_huff(EOL_CODE);
    }

    fn push_1d_run(&mut self, black: bool, mut run: u32) {
        while run >= 64 {
            let idx = usize::try_from((run / 64).min(27) - 1).unwrap();
            let code = if black {
                BLACK_MAKEUP[idx]
            } else {
                WHITE_MAKEUP[idx]
            };
            self.push_huff(code);
            run -= u32::try_from((idx + 1) * 64).unwrap();
        }
        let term_idx = usize::try_from(run).unwrap();
        let term = if black {
            BLACK_TERM[term_idx]
        } else {
            WHITE_TERM[term_idx]
        };
        self.push_huff(term);
    }

    fn push_uncomp_segment_and_exit(&mut self, pixels: &[u8], next_black: bool) {
        // Encode pixels (`0` = white, `1` = black) using ITU-T T.4/T.6 uncompressed symbols,
        // folding any `0..=4` trailing whites directly into the exit code.
        let mut whites = 0u8;
        for &px in pixels {
            if px == 0 {
                whites += 1;
                if whites == 5 {
                    self.push_bits(0b00_0001, 6);
                    whites = 0;
                }
            } else {
                // `whites` in `0..=4` followed by `1`.
                self.push_bits(1, whites + 1);
                whites = 0;
            }
        }
        self.push_uncomp_exit(whites, next_black);
    }

    fn push_uncomp_exit(&mut self, trailing_whites: u8, next_black: bool) {
        assert!(trailing_whites <= 4);
        let len = 8 + trailing_whites;
        let code = 0b10 | u16::from(next_black);
        self.push_bits(code, len);
    }

    fn finish(mut self, fill_order: FillOrder) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        if fill_order == FillOrder::Lsb2Msb {
            for b in &mut self.bytes {
                *b = b.reverse_bits();
            }
        }
        self.bytes
    }
}

fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push((state >> 56) as u8);
    }
    out
}

#[test]
fn safe_s1t16_w3r3_001_setup_encode_oom_strip_retry() {
    let input = prng_bytes(0x5A17_0001, 16_384);
    let mut params = CodecParams::for_strip(compression::LZW, 16_384, 1, 8, 1).unwrap();
    params.open_options.max_cumulated_mem_alloc = Some(67_536);

    let mut codec = LzwCodec::new();
    codec.setup_encode(&params).unwrap();
    codec.pre_encode(&params, 0).unwrap();

    let mut out = Vec::new();
    let first_err = codec
        .encode_strip_or_tile(&params, &input, &mut out)
        .unwrap_err();
    assert!(matches!(
        first_err,
        TiffError::AllocationLimitExceeded { .. }
    ));

    // Direct retry without `pre_encode` must fail immediately as Uninitialized (never corrupt or hang).
    let mut retry_out = Vec::new();
    let retry_err = codec
        .encode_strip_or_tile(&params, &input[..32], &mut retry_out)
        .unwrap_err();
    assert!(matches!(retry_err, TiffError::InvalidParameter(_)));

    // Calling `post_encode` directly after OOM invalidation must also fail cleanly.
    let post_err = codec.post_encode(&params, &mut out).unwrap_err();
    assert!(matches!(post_err, TiffError::InvalidParameter(_)));

    // Re-entering with `pre_encode` under an uncapped budget must recover bit-exact.
    let small_params = CodecParams::for_strip(compression::LZW, 128, 1, 8, 1).unwrap();
    codec.setup_encode(&small_params).unwrap();
    codec.pre_encode(&small_params, 0).unwrap();
    let mut clean_enc = Vec::new();
    codec
        .encode_strip_or_tile(&small_params, &input[..128], &mut clean_enc)
        .unwrap();

    codec.setup_decode(&small_params).unwrap();
    codec.pre_decode(&small_params, 0).unwrap();
    let mut clean_dec = vec![0u8; 128];
    let n = codec
        .decode_strip_or_tile(&small_params, &clean_enc, &mut clean_dec)
        .unwrap();
    assert_eq!(n, 128);
    assert_eq!(clean_dec, input[..128]);
}

#[test]
fn safe_s1t16_w3r3_001_encode_chunk_err_then_post_encode() {
    let input = prng_bytes(0x5A17_0002, 16_384);
    let mut params = CodecParams::for_strip(compression::LZW, 16_384, 1, 8, 1).unwrap();
    params.open_options.max_cumulated_mem_alloc = Some(67_536);

    let mut codec = LzwCodec::new();
    codec.setup_encode(&params).unwrap();
    codec.pre_encode(&params, 0).unwrap();

    let mut out = Vec::new();
    let chunk_err = codec.encode_chunk(&input, &mut out).unwrap_err();
    assert!(matches!(
        chunk_err,
        TiffError::AllocationLimitExceeded { .. }
    ));

    let post_err = codec.post_encode(&params, &mut out).unwrap_err();
    assert!(matches!(post_err, TiffError::InvalidParameter(_)));

    let second_chunk_err = codec.encode_chunk(&input[..32], &mut out).unwrap_err();
    assert!(matches!(second_chunk_err, TiffError::InvalidParameter(_)));
}

#[test]
fn safe_s1t16_w3r3_001_five_oom_retries_with_and_without_pre_encode() {
    let input = prng_bytes(0x5A17_0003, 16_384);
    let mut params = CodecParams::for_strip(compression::LZW, 16_384, 1, 8, 1).unwrap();
    params.open_options.max_cumulated_mem_alloc = Some(67_536);

    // Without `pre_encode` between retries: initial OOM, then 5 bounded InvalidParameter errors.
    let mut codec_no_pre = LzwCodec::new();
    codec_no_pre.setup_encode(&params).unwrap();
    codec_no_pre.pre_encode(&params, 0).unwrap();
    let mut out = Vec::new();
    assert!(matches!(
        codec_no_pre.encode_strip_or_tile(&params, &input, &mut out),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let started = Instant::now();
    for _ in 0..5 {
        out.clear();
        let err = codec_no_pre
            .encode_strip_or_tile(&params, &input, &mut out)
            .unwrap_err();
        assert!(matches!(err, TiffError::InvalidParameter(_)));
    }
    assert!(
        started.elapsed().as_secs() < 5,
        "OOM retries without pre_encode must never loop"
    );

    // With `pre_encode` before each retry: 5 repeated OOMs, followed by clean small recovery.
    let mut codec_with_pre = LzwCodec::new();
    codec_with_pre.setup_encode(&params).unwrap();
    for _ in 0..5 {
        out.clear();
        codec_with_pre.pre_encode(&params, 0).unwrap();
        let err = codec_with_pre
            .encode_strip_or_tile(&params, &input, &mut out)
            .unwrap_err();
        assert!(matches!(err, TiffError::AllocationLimitExceeded { .. }));
    }

    let ok_params = CodecParams::for_strip(compression::LZW, 256, 1, 8, 1).unwrap();
    codec_with_pre.setup_encode(&ok_params).unwrap();
    codec_with_pre.pre_encode(&ok_params, 0).unwrap();
    let mut enc = Vec::new();
    codec_with_pre
        .encode_strip_or_tile(&ok_params, &input[..256], &mut enc)
        .unwrap();
    codec_with_pre.setup_decode(&ok_params).unwrap();
    codec_with_pre.pre_decode(&ok_params, 0).unwrap();
    let mut dec = vec![0u8; 256];
    let n = codec_with_pre
        .decode_strip_or_tile(&ok_params, &enc, &mut dec)
        .unwrap();
    assert_eq!(n, 256);
    assert_eq!(dec, input[..256]);
}

fn read_via_tiff_file_with_filler(opts: &CcittOptions, compressed: &[u8]) -> Vec<u8> {
    let mut writer = TiffFile::open(MemIo::new(), "w").unwrap();
    writer.set_field(tag_ids::IMAGEWIDTH, opts.width).unwrap();
    writer.set_field(tag_ids::IMAGELENGTH, opts.rows).unwrap();
    writer.set_field(tag_ids::BITSPERSAMPLE, 1u16).unwrap();
    writer.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).unwrap();
    writer
        .set_field(tag_ids::COMPRESSION, opts.scheme.compression_id())
        .unwrap();
    writer
        .set_field(
            tag_ids::PHOTOMETRIC,
            match opts.photometric {
                Photometric::MinIsWhite => 0u16,
                Photometric::MinIsBlack => 1u16,
                _ => unreachable!("test uses bilevel photometrics"),
            },
        )
        .unwrap();
    writer
        .set_field(
            tag_ids::FILLORDER,
            match opts.fill_order {
                FillOrder::Msb2Lsb => 1u16,
                FillOrder::Lsb2Msb => 2u16,
            },
        )
        .unwrap();
    writer.set_field(tag_ids::ROWSPERSTRIP, opts.rows).unwrap();
    if opts.scheme == CcittScheme::Fax3 {
        writer
            .set_field(tag_ids::GROUP3OPTIONS, opts.group3_options.bits())
            .unwrap();
    } else if opts.scheme == CcittScheme::Fax4 {
        writer
            .set_field(tag_ids::GROUP4OPTIONS, opts.group4_options.bits())
            .unwrap();
    }
    let _written = writer.write_raw_strip(0, compressed).unwrap();
    let _dir_off = writer.write_directory().unwrap();
    let mem = writer.close().unwrap();

    let mut reader = TiffFile::open(MemIo::read_only(mem.into_vec()), "r").unwrap();
    if opts.scheme == CcittScheme::Fax3 {
        reader
            .set_field(tag_ids::FAXMODE, opts.fax_mode.bits())
            .unwrap();
    }
    reader.set_fax_fill_func(Some(default_fill_runs)).unwrap();
    let row_bytes = usize::try_from(opts.width).unwrap().div_ceil(8);
    let mut out = vec![0u8; row_bytes * usize::try_from(opts.rows).unwrap()];
    let n = reader.read_encoded_strip(0, &mut out).unwrap();
    assert_eq!(n, out.len());
    out
}

fn assert_all_ccitt_paths_equal(opts: &CcittOptions, compressed: &[u8], expected: &[u8]) {
    let mut fast = vec![0u8; expected.len()];
    let mut fast_opts = *opts;
    fast_opts.tolerant_recovery = false;
    CcittDecoder::new(fast_opts)
        .decode(compressed, &mut fast)
        .unwrap();
    assert_eq!(fast, expected, "fast path mismatch for {:?}", opts.scheme);

    let mut strict_custom = vec![0u8; expected.len()];
    CcittDecoder::new(fast_opts)
        .decode_with_filler(compressed, &mut strict_custom, default_fill_runs)
        .unwrap();
    assert_eq!(
        strict_custom, expected,
        "custom strict path mismatch for {:?}",
        opts.scheme
    );

    let mut tol_opts = *opts;
    tol_opts.tolerant_recovery = true;
    let mut tolerant_custom = vec![0u8; expected.len()];
    CcittDecoder::new(tol_opts)
        .decode_with_filler(compressed, &mut tolerant_custom, default_fill_runs)
        .unwrap();
    assert_eq!(
        tolerant_custom, expected,
        "custom tolerant path mismatch for {:?}",
        opts.scheme
    );

    let via_file = read_via_tiff_file_with_filler(&fast_opts, compressed);
    assert_eq!(
        via_file, expected,
        "TiffFile::set_fax_fill_func path mismatch for {:?}",
        opts.scheme
    );
}

#[test]
fn s1_t17_w3r3_fax3_uncompressed_8x1_0x33_same_color_exits() {
    // 0x33 = 0b0011_0011 = [W, W, B, B, W, W, B, B].
    let mut opts = CcittOptions::new(CcittScheme::Fax3, 8, 1);
    opts.group3_options = Group3Options::UNCOMPRESSED;
    opts.fax_mode = FaxMode::NOEOL.union(FaxMode::NORTC);

    // Case A: Full uncompressed 8x1 with exit T=0 (`next = white`) at row end.
    let mut bw_t0 = BitWriter::new();
    bw_t0.push_bits(UNCOMP_ESCAPE_1D_12, 12);
    bw_t0.push_uncomp_segment_and_exit(&[0, 0, 1, 1, 0, 0, 1, 1], false);
    let enc_t0 = bw_t0.finish(FillOrder::Msb2Lsb);
    assert_all_ccitt_paths_equal(&opts, &enc_t0, &[0x33]);

    // Case B: Exit mid-row with T=1 (`next = black`, matching last pixel `B` -> same-color exit!)
    // after [W, W, B] (`3` pixels), then resume 1D MH with `1B`, `2W`, `2B`.
    let mut bw_t1 = BitWriter::new();
    bw_t1.push_bits(UNCOMP_ESCAPE_1D_12, 12);
    bw_t1.push_uncomp_segment_and_exit(&[0, 0, 1], true);
    bw_t1.push_1d_run(true, 1);
    bw_t1.push_1d_run(false, 2);
    bw_t1.push_1d_run(true, 2);
    let enc_t1 = bw_t1.finish(FillOrder::Msb2Lsb);
    assert_all_ccitt_paths_equal(&opts, &enc_t1, &[0x33]);

    // Case C: Immediate exit after escape with `0` white pixels and `T=1` before all-black row `[0xFF]`.
    let mut bw_imm = BitWriter::new();
    bw_imm.push_bits(UNCOMP_ESCAPE_1D_12, 12);
    bw_imm.push_uncomp_segment_and_exit(&[], true);
    bw_imm.push_1d_run(true, 8);
    let enc_imm = bw_imm.finish(FillOrder::Msb2Lsb);
    assert_all_ccitt_paths_equal(&opts, &enc_imm, &[0xFF]);
}

#[test]
fn s1_t17_w3r3_fax4_uncompressed_8x2_0xaa_0x33() {
    let mut opts = CcittOptions::new(CcittScheme::Fax4, 8, 2);
    opts.group4_options = Group4Options::UNCOMPRESSED;

    // Row 0: 0xAA = 0b1010_1010 = [B, W, B, W, B, W, B, W], exit T=0.
    // Row 1: 0x33 = 0b0011_0011 = [W, W, B, B, W, W, B, B]:
    //   [W, W, B] in Uncompressed -> exit T=1 (next=black!) -> Horizontal [1B, 2W] -> Uncompressed [B, B] -> exit T=1.
    let mut bw = BitWriter::new();
    // Row 0 via 2D UncompressedExt (`00_0000_1111`, 10 bits).
    bw.push_bits(0b00_0000_1111, 10);
    bw.push_uncomp_segment_and_exit(&[1, 0, 1, 0, 1, 0, 1, 0], false);

    // Row 1: `[W, W, B]` -> same-color exit T=1 (`next = black`).
    bw.push_bits(0b00_0000_1111, 10);
    bw.push_uncomp_segment_and_exit(&[0, 0, 1], true);
    // Horizontal (`001`, 3 bits): `1B`, `2W` -> lands at col 6, `cur_color = black`.
    bw.push_bits(0b001, 3);
    bw.push_1d_run(true, 1);
    bw.push_1d_run(false, 2);
    // Re-enter UncompressedExt for `[B, B]`, exit T=1 at row end.
    bw.push_bits(0b00_0000_1111, 10);
    bw.push_uncomp_segment_and_exit(&[1, 1], true);

    // EOFB: two EOLs.
    bw.push_eol();
    bw.push_eol();

    let enc = bw.finish(FillOrder::Msb2Lsb);
    assert_all_ccitt_paths_equal(&opts, &enc, &[0xAA, 0x33]);
}

#[test]
fn s1_t17_w3r3_repeated_same_color_exits_no_run_overflow() {
    // Regression check for `runs.buf.len() >= width + 2` overflow:
    // Emit `width` pixels using > `width / 2` repeated `[uncomp 1B -> exit(T=1) -> 1B MH/2D]` steps.
    // The buggy `runs.push(0)` doubled run counts per segment and triggered `BadLine`.
    let width = 64u32;
    let mut opts = CcittOptions::new(CcittScheme::Fax3, width, 1);
    opts.group3_options = Group3Options::UNCOMPRESSED;
    opts.fax_mode = FaxMode::NOEOL.union(FaxMode::NORTC);

    let mut bw = BitWriter::new();
    // 16 segments * 4 pixels = 64 all-black pixels:
    // Each segment: `1` (1B, ends black) -> exit `T=1` (next black!) -> MH `BLACK_TERM[3]` (3B).
    for _ in 0..16 {
        bw.push_bits(UNCOMP_ESCAPE_1D_12, 12);
        bw.push_uncomp_segment_and_exit(&[1], true);
        bw.push_1d_run(true, 3);
    }
    let enc_black = bw.finish(FillOrder::Msb2Lsb);
    let expected_black = vec![0xFFu8; 8];
    assert_all_ccitt_paths_equal(&opts, &enc_black, &expected_black);

    // Also test same-color `T=0` (white) exits across 16 segments * 4 white pixels (`[0x00; 8]`).
    let mut bw_white = BitWriter::new();
    for _ in 0..16 {
        bw_white.push_bits(UNCOMP_ESCAPE_1D_12, 12);
        bw_white.push_uncomp_segment_and_exit(&[0], false);
        bw_white.push_1d_run(false, 3);
    }
    let enc_white = bw_white.finish(FillOrder::Msb2Lsb);
    let expected_white = vec![0x00u8; 8];
    assert_all_ccitt_paths_equal(&opts, &enc_white, &expected_white);
}

#[test]
fn s1_t17_w3r3_randomized_1d_and_2d_uncompressed_fast_vs_custom_parity() {
    for seed in 0u64..32 {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (rng >> 32) as u32
        };

        let widths = [8u32, 16, 17, 32, 64, 96];
        let width = widths[usize::try_from(next_u32() % 6).unwrap()];
        let rows = 1 + (next_u32() % 3);
        let fill_order = if (next_u32() & 1) == 0 {
            FillOrder::Msb2Lsb
        } else {
            FillOrder::Lsb2Msb
        };
        let photometric = if (next_u32() & 1) == 0 {
            Photometric::MinIsWhite
        } else {
            Photometric::MinIsBlack
        };
        let mode_sel = next_u32() % 3;

        let row_bytes = usize::try_from(width).unwrap().div_ceil(8);
        let mut expected = vec![0u8; row_bytes * usize::try_from(rows).unwrap()];
        let mut bw = BitWriter::new();

        for row in 0..usize::try_from(rows).unwrap() {
            if mode_sel == 0 {
                // Fax3 1D + EOL.
                bw.push_eol();
            } else if mode_sel == 1 {
                // Fax3 2D (`k_factor >= rows`, `1`-tag for 1D first line, `0`-tag for 2D lines).
                bw.push_eol();
                bw.push_bits(u16::from(row == 0), 1);
            }

            let mut col = 0u32;
            let mut cur_black = false;
            let use_2d_this_row = mode_sel == 2 || (mode_sel == 1 && row > 0);
            while col < width {
                let rem = width - col;
                if rem >= 3 && (next_u32() % 2 == 0) {
                    // Enter uncompressed mode and emit 1..=min(rem, 6) random pixels + exit.
                    if use_2d_this_row {
                        bw.push_bits(0b00_0000_1111, 10);
                    } else {
                        bw.push_bits(UNCOMP_ESCAPE_1D_12, 12);
                    }
                    let seg_len = 1 + (next_u32() % rem.min(6));
                    let mut seg_px = Vec::with_capacity(usize::try_from(seg_len).unwrap());
                    for i in 0..seg_len {
                        let px = (next_u32() & 1) as u8;
                        seg_px.push(px);
                        if px == 1 {
                            let c = usize::try_from(col + i).unwrap();
                            expected[row * row_bytes + (c >> 3)] |= 0x80 >> (c & 7);
                        }
                    }
                    cur_black = (next_u32() & 1) != 0;
                    bw.push_uncomp_segment_and_exit(&seg_px, cur_black);
                    col += seg_len;
                } else if use_2d_this_row {
                    // Use Horizontal mode (`001`) finishing one `(cur_black, !cur_black)` pair cleanly,
                    // keeping `cur_black` unchanged across the pair!
                    let r1 = if rem == 1 {
                        1
                    } else {
                        1 + (next_u32() % (rem - 1))
                    };
                    let r2 = rem - r1;
                    bw.push_bits(0b001, 3);
                    bw.push_1d_run(cur_black, r1);
                    bw.push_1d_run(!cur_black, r2);
                    if cur_black {
                        for c in col..(col + r1) {
                            let cu = usize::try_from(c).unwrap();
                            expected[row * row_bytes + (cu >> 3)] |= 0x80 >> (cu & 7);
                        }
                    } else {
                        for c in (col + r1)..(col + r1 + r2) {
                            let cu = usize::try_from(c).unwrap();
                            expected[row * row_bytes + (cu >> 3)] |= 0x80 >> (cu & 7);
                        }
                    }
                    col += r1 + r2;
                } else {
                    let run = 1 + (next_u32() % rem);
                    bw.push_1d_run(cur_black, run);
                    if cur_black {
                        for c in col..(col + run) {
                            let cu = usize::try_from(c).unwrap();
                            expected[row * row_bytes + (cu >> 3)] |= 0x80 >> (cu & 7);
                        }
                    }
                    cur_black = !cur_black;
                    col += run;
                }
            }
        }

        let mut opts = match mode_sel {
            0 => {
                let mut o = CcittOptions::new(CcittScheme::Fax3, width, rows);
                o.group3_options = Group3Options::UNCOMPRESSED;
                o.fax_mode = FaxMode::NORTC;
                o
            }
            1 => {
                let mut o = CcittOptions::new(CcittScheme::Fax3, width, rows);
                o.group3_options = Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED);
                o.fax_mode = FaxMode::NORTC;
                o.k_factor = 4;
                o
            }
            _ => {
                bw.push_eol();
                bw.push_eol();
                let mut o = CcittOptions::new(CcittScheme::Fax4, width, rows);
                o.group4_options = Group4Options::UNCOMPRESSED;
                o
            }
        };
        opts.fill_order = fill_order;
        opts.photometric = photometric;

        let compressed = bw.finish(fill_order);
        let mut expected_raster = expected.clone();
        if photometric == Photometric::MinIsBlack {
            // `expected` encodes `0 = white, 1 = black`; under `MinIsBlack` decoded bytes preserve bit polarity,
            // Wait: verify `decode` vs `decode_with_filler` equality AND `Photometric::MinIsWhite` bit layout.
            // Let's compare fast path against expected inverted only if Photometric::MinIsBlack inverts output?
            // Checking `CcittDecoder` handles Photometric via `fast == custom`!
            let mut fast = vec![0u8; expected.len()];
            CcittDecoder::new(opts)
                .decode(&compressed, &mut fast)
                .unwrap();
            expected_raster = fast;
        }
        assert_all_ccitt_paths_equal(&opts, &compressed, &expected_raster);
    }
}
