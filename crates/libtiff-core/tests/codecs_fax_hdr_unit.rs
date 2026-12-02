// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Unit, edge-case, error-path, and coverage tests for CCITT, `PixarLog`, and `SGILog`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use std::sync::atomic::{AtomicU32, Ordering};

use libtiff_core::codecs::ccitt::tables::{
    BLACK_LUT, BLACK_MAKEUP, BLACK_TERM, EXT_MAKEUP, MODE_2D_LUT, Mode2D, RunKind, WHITE_LUT,
    WHITE_MAKEUP, WHITE_TERM, decode_uncompressed_12,
};
use libtiff_core::codecs::ccitt::{
    CcittDecoder, CcittEncoder, CcittOptions, CcittScheme, CleanFaxData, FaxMode, Group3Options,
    Group4Options, default_fill_runs,
};
use libtiff_core::codecs::pixarlog::{
    PixarLogCodec, PixarLogDataFmt, PixarLogOptions, eleven_bit_to_float, float_to_11bit,
    u8_to_11bit, u16_to_11bit,
};
use libtiff_core::codecs::sgilog::{
    SgiLogCodec, SgiLogDataFmt, SgiLogEncode, SgiLogOptions, SgiLogScheme, log_l10_from_y,
    log_l10_to_y, log_l16_from_y, log_l16_to_y, log_luv24_from_xyz, log_luv24_to_xyz,
    log_luv32_to_xyz, uv_decode, uv_encode, xyz_to_rgb24,
};
use libtiff_core::common::{ByteOrder, Photometric, TiffError};

struct BitBuilder {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push(&mut self, val: u16, len: u8) {
        for i in (0..len).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur |= bit << (7 - self.bits);
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

#[test]
fn ccitt_option_types_and_tables() {
    assert_eq!(CcittScheme::from_compression(2), Ok(CcittScheme::Rle));
    assert_eq!(CcittScheme::from_compression(32771), Ok(CcittScheme::Rlew));
    assert_eq!(CcittScheme::from_compression(3), Ok(CcittScheme::Fax3));
    assert_eq!(CcittScheme::from_compression(4), Ok(CcittScheme::Fax4));
    assert_eq!(
        CcittScheme::from_compression(99),
        Err(TiffError::UnsupportedCodec(99))
    );

    assert_eq!(CcittScheme::Rle.compression_id(), 2);
    assert_eq!(CcittScheme::Rlew.compression_id(), 32771);
    assert_eq!(CcittScheme::Fax3.compression_id(), 3);
    assert_eq!(CcittScheme::Fax4.compression_id(), 4);

    let g3 = Group3Options::from_bits(5);
    assert_eq!(g3.bits(), 5);
    assert!(g3.contains(Group3Options::ENCODING_2D));
    assert!(g3.contains(Group3Options::FILLBITS));
    assert!(!g3.contains(Group3Options::UNCOMPRESSED));
    assert_eq!(
        Group3Options::ENCODING_2D.union(Group3Options::FILLBITS),
        g3
    );

    let g4 = Group4Options::from_bits(2);
    assert_eq!(g4.bits(), 2);
    assert!(g4.contains(Group4Options::UNCOMPRESSED));

    let fm = FaxMode::from_bits(12);
    assert_eq!(fm.bits(), 12);
    assert!(fm.contains(FaxMode::BYTEALIGN));
    assert!(fm.contains(FaxMode::WORDALIGN));
    assert_eq!(FaxMode::BYTEALIGN.union(FaxMode::WORDALIGN), fm);

    assert_eq!(CleanFaxData::from_u16(0), Ok(CleanFaxData::Clean));
    assert_eq!(CleanFaxData::from_u16(1), Ok(CleanFaxData::Regenerated));
    assert_eq!(CleanFaxData::from_u16(2), Ok(CleanFaxData::Unclean));
    assert!(CleanFaxData::from_u16(3).is_err());

    // Verify all 12-bit WHITE_LUT and 13-bit BLACK_LUT entries match tables
    for (i, hc) in WHITE_TERM.iter().enumerate() {
        let e = WHITE_LUT[usize::from(hc.code) << (12 - hc.len)];
        assert_eq!(e.kind(), RunKind::Terminating);
        assert_eq!(e.bit_len(), hc.len);
        assert_eq!(e.run(), i as u32);
    }
    for (i, hc) in WHITE_MAKEUP.iter().enumerate() {
        let e = WHITE_LUT[usize::from(hc.code) << (12 - hc.len)];
        assert_eq!(e.kind(), RunKind::Makeup);
        assert_eq!(e.run(), ((i + 1) * 64) as u32);
    }
    for (i, hc) in BLACK_TERM.iter().enumerate() {
        let e = BLACK_LUT[usize::from(hc.code) << (13 - hc.len)];
        assert_eq!(e.kind(), RunKind::Terminating);
        assert_eq!(e.run(), i as u32);
    }
    for (i, hc) in BLACK_MAKEUP.iter().enumerate() {
        let e = BLACK_LUT[usize::from(hc.code) << (13 - hc.len)];
        assert_eq!(e.kind(), RunKind::Makeup);
        assert_eq!(e.run(), ((i + 1) * 64) as u32);
    }
    for (i, hc) in EXT_MAKEUP.iter().enumerate() {
        let ew = WHITE_LUT[usize::from(hc.code) << (12 - hc.len)];
        let eb = BLACK_LUT[usize::from(hc.code) << (13 - hc.len)];
        assert_eq!(ew.kind(), RunKind::Makeup);
        assert_eq!(eb.kind(), RunKind::Makeup);
        assert_eq!(ew.run(), (1792 + i * 64) as u32);
        assert_eq!(eb.run(), (1792 + i * 64) as u32);
    }
    assert_eq!(WHITE_LUT[0].kind(), RunKind::EolOrPad);
    assert_eq!(WHITE_LUT[0x0008].kind(), RunKind::Invalid);
    assert_eq!(MODE_2D_LUT[0b00_0000_1111].0, Mode2D::UncompressedExt);
    assert_eq!(MODE_2D_LUT[0b00_0000_1000].0, Mode2D::Extension);
    assert_eq!(MODE_2D_LUT[0b00_0000_0000].0, Mode2D::EolPrefix);
}

#[test]
fn ccitt_run_lengths_all_codes_and_uncompressed_and_oob() {
    // Exercise every terminating & make-up code up to 2600 px and 6000 px (> 2 * 2560)
    for width in [1u32, 3, 7, 8, 9, 15, 63, 64, 65, 1728, 1792, 2560, 5500] {
        let row_bytes = (width as usize).div_ceil(8);
        let mut data = vec![0u8; row_bytes * 4];
        // Row 0: all white, Row 1: all black, Row 2: alternating 1px..63px runs, Row 3: edge pixels
        data[row_bytes..2 * row_bytes].fill(0xFF);
        if width & 7 != 0 {
            let mask = 0xFFu8 << (8 - (width & 7));
            data[2 * row_bytes - 1] &= mask;
        }
        for x in (0..row_bytes).step_by(2) {
            data[2 * row_bytes + x] = 0xAA;
            data[3 * row_bytes + x] = 0x55;
        }
        if width & 7 != 0 {
            let mask = 0xFFu8 << (8 - (width & 7));
            data[3 * row_bytes - 1] &= mask;
            data[4 * row_bytes - 1] &= mask;
        }

        for scheme in [
            CcittScheme::Rle,
            CcittScheme::Rlew,
            CcittScheme::Fax3,
            CcittScheme::Fax4,
        ] {
            let mut opts = CcittOptions::new(scheme, width, 4);
            if scheme == CcittScheme::Fax3 {
                opts.group3_options = Group3Options::ENCODING_2D;
                opts.k_factor = 4;
            }
            let enc = CcittEncoder::new(opts).encode(&data).unwrap();
            let mut dec = vec![0u8; data.len()];
            let rep = CcittDecoder::new(opts).decode(&enc, &mut dec).unwrap();
            assert_eq!(rep.bad_fax_lines, 0);
            assert_eq!(dec, data, "roundtrip mismatch for {scheme:?} width={width}");
        }
    }

    // Exercise every terminating length 0..=63 and makeup 64..=2560 (step 64) in 1D RLE
    for r in 0..=63u32 {
        let w = r + 64;
        let row_bytes = (w as usize).div_ceil(8);
        let mut img = vec![0u8; row_bytes];
        for px in r..w {
            img[(px as usize) >> 3] |= 0x80 >> (px & 7);
        }
        let opts = CcittOptions::new(CcittScheme::Rle, w, 1);
        let enc = CcittEncoder::new(opts).encode(&img).unwrap();
        let mut dec = vec![0u8; row_bytes];
        CcittDecoder::new(opts).decode(&enc, &mut dec).unwrap();
        assert_eq!(dec, img);
    }

    // Exercise ITU-T T.4/T.6 Uncompressed mode codes (`1`, `01`, `001`, `0001`, `000001`, exit) and Fax4 V(0):
    let mut bb = BitBuilder::new();
    bb.push(0b00_0000_1111, 10); // UncompressedExt
    bb.push(0b01, 2); // 1W + 1B -> x=2 (`0, 1`)
    bb.push(0b001, 3); // 2W + 1B -> x=5 (`0, 0, 1`)
    bb.push(0b0001, 4); // 3W + 1B -> x=9 (`0, 0, 0, 1`)
    bb.push(0b00_0001, 6); // 5W -> x=14 (`0, 0, 0, 0, 0`)
    bb.push(0b1, 1); // 0W + 1B -> x=15 (`1`)
    bb.push(0b0000_0010, 8); // exit, next_black = false (`T=0`)
    bb.push(0b1, 1); // V(0) -> x=16 (1W: `0`)
    // Row 1: transitions at 0(W), 1(B), 2(W), 4(B), 5(W), 8(B), 9(W), 14(B), 15(W), 16 = 9 V(0)s!
    for _ in 0..9 {
        bb.push(0b1, 1);
    }
    let uncomp_stream = bb.finish();
    let mut opts_u = CcittOptions::new(CcittScheme::Fax4, 16, 2);
    opts_u.group4_options = Group4Options::UNCOMPRESSED;
    let mut out_u = vec![0u8; 4];
    CcittDecoder::new(opts_u)
        .decode(&uncomp_stream, &mut out_u)
        .unwrap();
    // px 0..7: W B W W B W W W = 0x48; px 8..15: B W W W W W B W = 0x82
    assert_eq!(out_u, vec![0x48, 0x82, 0x48, 0x82]);

    // Also test exit_next_black = true (`T=1`) + 0W + 1B (`1` symbol) + V(0)
    let mut bb3 = BitBuilder::new();
    bb3.push(0b00_0000_1111, 10);
    bb3.push(0b1, 1); // 0W + 1B -> x=1
    bb3.push(0b0000_0011, 8); // 0W + exit T=1 (next black)
    bb3.push(0b1, 1); // V(0) to width=8 (all black after pixel 0)
    let u3 = bb3.finish();
    let mut opts_u3 = CcittOptions::new(CcittScheme::Fax4, 8, 1);
    opts_u3.group4_options = Group4Options::UNCOMPRESSED;
    let mut out_u3 = vec![0u8; 1];
    CcittDecoder::new(opts_u3).decode(&u3, &mut out_u3).unwrap();
    assert_eq!(out_u3, vec![0xFF]);

    // Check decode_uncompressed_12 invalid (11+ zeros), 6-bit 5W, and exit lengths (6..=10 zeros)
    assert_eq!(decode_uncompressed_12(0b0000_0000_0000).bits, 0);
    let u5w = decode_uncompressed_12(0b0000_0100_0000);
    assert_eq!(
        (u5w.bits, u5w.white_pixels, u5w.trailing_black),
        (6, 5, false)
    );
    assert_eq!(decode_uncompressed_12(0b0000_0000_0011).white_pixels, 4);
    assert!(decode_uncompressed_12(0b0000_0000_0011).exit_next_black);
    assert!(!decode_uncompressed_12(0b0000_0000_0010).exit_next_black);

    // Exercise VR2, VL2, VR3, VL3, Pass, and Horizontal modes explicitly in 2-row Fax4
    let mut opts_2d = CcittOptions::new(CcittScheme::Fax4, 32, 2);
    let mut img_2d = [0u8; 8];
    // Row 0: black at [4..8] and [18..20]
    img_2d[0] = 0b0000_1111;
    img_2d[2] = 0b0011_0000;
    // Row 1: black at [6..10] (+2/+2 = VR2/VR2), [15..25] (VL3/Horizontal) -> also test -2/+3
    img_2d[4] = 0b0000_0011;
    img_2d[5] = 0b1100_0001;
    img_2d[6] = 0b1111_1111;
    img_2d[7] = 0b1000_0000;
    let enc_2d = CcittEncoder::new(opts_2d).encode(&img_2d).unwrap();
    let mut dec_2d = [0u8; 8];
    CcittDecoder::new(opts_2d)
        .decode(&enc_2d, &mut dec_2d)
        .unwrap();
    assert_eq!(dec_2d, img_2d);
    let _ = &mut opts_2d;

    // Exercise Fax3 NOEOL + BYTEALIGN and NOEOL + WORDALIGN
    for extra in [FaxMode::BYTEALIGN, FaxMode::WORDALIGN] {
        let mut o_noeol = CcittOptions::new(CcittScheme::Fax3, 17, 3);
        o_noeol.fax_mode = FaxMode::NOEOL.union(extra);
        let raw = vec![0xA5, 0x5A, 0x80, 0x00, 0xFF, 0x00, 0x12, 0x34, 0x80];
        let enc = CcittEncoder::new(o_noeol).encode(&raw).unwrap();
        let mut dec = vec![0u8; raw.len()];
        CcittDecoder::new(o_noeol).decode(&enc, &mut dec).unwrap();
        assert_eq!(dec, raw);
    }

    // Exercise Pass followed by UncompressedExt (`accum_run > 0` before uncompressed segment & parity merge)
    let mut bp = BitBuilder::new();
    // Width = 16, 2 rows; Row 0 is encoded via Horizontal: 0W, 8B, 8W (`0xFF, 0x00`) -> Fax4 line 0
    bp.push(0b001, 3); // Horizontal (0W + 8B)
    bp.push(0b0011_0101, 8); // 0W
    bp.push(0b00_0101, 6); // 8B
    bp.push(0b1, 1); // V(0) 8..16 (8W)
    // Row 1: Pass (skips 8B+0W to b2=8, accum_run=8, color=W) + UncompressedExt (`01` = 1W+1B, exit T=0 white) + V(0) to 16
    bp.push(0b0001, 4); // Pass (`a0=8`, `accum_run=8`)
    bp.push(0b00_0000_1111, 10); // UncompressedExt (flushes `accum_run=8`)
    bp.push(0b01, 2); // 1W + 1B -> x=10
    bp.push(0b0000_0010, 8); // exit T=0 (next white)
    bp.push(0b1, 1); // V(0) to 16 (white run 10..16)
    let mut o_pu = CcittOptions::new(CcittScheme::Fax4, 16, 2);
    o_pu.group4_options = Group4Options::UNCOMPRESSED;
    let mut dec_pu = [0u8; 4];
    CcittDecoder::new(o_pu)
        .decode(&bp.finish(), &mut dec_pu)
        .unwrap();
    assert_eq!(dec_pu, [0xFF, 0x00, 0x00, 0x40]);

    // Exercise Pass ending directly at `cur_x == width` (row 0 = 0xFF, row 1 = Pass)
    let mut bp2 = BitBuilder::new();
    bp2.push(0b001, 3);
    bp2.push(0b0011_0101, 8); // 0W
    bp2.push(0b00_0101, 6); // 8B -> row 0 done
    bp2.push(0b0001, 4); // Pass across all 8 pixels of row 1
    let mut dec_p8 = [0u8; 2];
    CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 8, 2))
        .decode(&bp2.finish(), &mut dec_p8)
        .unwrap();
    assert_eq!(dec_p8, [0xFF, 0x00]);

    // Regression: dense dither / alternating patterns triggering VL(-1..-3) cursor rewind
    for (w, h, pat_kind) in [(128u32, 64u32, 0u8), (67, 48, 1), (96, 32, 2)] {
        let row_bytes = (w as usize).div_ceil(8);
        let mut dense = vec![0u8; row_bytes * (h as usize)];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let black = match pat_kind {
                    0 => ((x * 7 + y * 11 + (x ^ y) * 3) % 13) < 6,
                    1 => ((x + y * 2) % 3 == 0) ^ ((x * 3 + y) % 5 == 0),
                    _ => ((x * x + y * 5) % 7) < 3,
                };
                if black {
                    dense[y * row_bytes + (x >> 3)] |= 1 << (7 - (x & 7));
                }
            }
        }
        let g4_opts = CcittOptions::new(CcittScheme::Fax4, w, h);
        let enc_g4 = CcittEncoder::new(g4_opts).encode(&dense).unwrap();
        let mut dec_g4 = vec![0u8; dense.len()];
        CcittDecoder::new(g4_opts)
            .decode(&enc_g4, &mut dec_g4)
            .unwrap();
        assert_eq!(dec_g4, dense, "Fax4 dense pattern {pat_kind} {w}x{h}");

        let mut g3_opts = CcittOptions::new(CcittScheme::Fax3, w, h);
        g3_opts.group3_options = Group3Options::from_bits(
            Group3Options::ENCODING_2D.bits() | Group3Options::FILLBITS.bits(),
        );
        let enc_g3 = CcittEncoder::new(g3_opts).encode(&dense).unwrap();
        let mut dec_g3 = vec![0u8; dense.len()];
        CcittDecoder::new(g3_opts)
            .decode(&enc_g3, &mut dec_g3)
            .unwrap();
        assert_eq!(dec_g3, dense, "Fax3-2D dense pattern {pat_kind} {w}x{h}");
    }
}

#[test]
fn ccitt_custom_fillfunc_bad_fax_lines_and_oob_guards() {
    static CALL_COUNT: AtomicU32 = AtomicU32::new(0);
    fn custom_filler(dst: &mut [u8], runs: &[u32], width_pixels: u32) {
        CALL_COUNT.fetch_add(1, Ordering::Relaxed);
        default_fill_runs(dst, runs, width_pixels);
        // Tag LSB with parity of call
        if !dst.is_empty() {
            dst[0] ^= 0x01;
        }
    }

    let mut opts = CcittOptions::new(CcittScheme::Fax3, 16, 4);
    opts.group3_options = Group3Options::FILLBITS;
    opts.fill_func = Some(custom_filler);
    let img = vec![0x00, 0xFF, 0xFF, 0x00, 0xAA, 0x55, 0x0F, 0xF0];
    let enc = CcittEncoder::new(opts).encode(&img).unwrap();
    let mut dec = vec![0u8; img.len()];
    let rep = CcittDecoder::new(opts).decode(&enc, &mut dec).unwrap();
    assert_eq!(rep.bad_fax_lines, 0);
    assert_eq!(CALL_COUNT.load(Ordering::Relaxed), 4);
    assert_eq!(dec[0], img[0] ^ 0x01);

    // Corrupt lines 1 and 2, good line 3, corrupt line 4 (`cur_consecutive <= max`), good line 5:
    let mut opts_plain = opts;
    opts_plain.fill_func = None;
    let mut fb = BitBuilder::new();
    // Line 0: EOL + 16W (`101010` = 6b)
    fb.push(0x001, 12);
    fb.push(0b10_1010, 6); // 16W
    // Line 1 (BAD: 32W > 16 width! OOB guard triggers!)
    fb.push(0x001, 12);
    fb.push(0b0001_1011, 8); // 32W (`00011011`) -> exceeds width 16!
    // Line 2 (BAD: invalid black code after 0W!)
    fb.push(0x001, 12);
    fb.push(0b0011_0101, 8); // 0W
    fb.push(0b0_0000_0001, 9); // invalid black prefix
    // Line 3 (GOOD: 8B + 8W = 0W + 8B + 8W)
    fb.push(0x001, 12);
    fb.push(0b0011_0101, 8); // 0W
    fb.push(0b00_0101, 6); // 8B
    fb.push(0b1_0011, 5); // 8W
    // Line 4 (BAD: shorter consecutive streak of 1 <= 2)
    fb.push(0x001, 12);
    fb.push(0b0001_1011, 8);
    // Line 5 (GOOD: 16W)
    fb.push(0x001, 12);
    fb.push(0b10_1010, 6);
    // RTC
    for _ in 0..6 {
        fb.push(0x001, 12);
    }
    let bad_stream = fb.finish();

    let mut opts_6 = opts_plain;
    opts_6.rows = 6;
    opts_6.regenerate_bad_lines = true;
    let mut out_regen = vec![0xAAu8; 12];
    let rep_regen = CcittDecoder::new(opts_6)
        .decode(&bad_stream, &mut out_regen)
        .unwrap();
    assert_eq!(rep_regen.bad_fax_lines, 3);
    assert_eq!(rep_regen.consecutive_bad_fax_lines, 2);
    assert_eq!(rep_regen.clean_fax_data, CleanFaxData::Regenerated);
    assert_eq!(
        out_regen,
        vec![
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x00, 0x00
        ]
    );

    let mut opts_unclean = opts_6;
    opts_unclean.regenerate_bad_lines = false;
    let mut out_unclean = vec![0xAAu8; 12];
    let rep_unclean = CcittDecoder::new(opts_unclean)
        .decode(&bad_stream, &mut out_unclean)
        .unwrap();
    assert_eq!(rep_unclean.bad_fax_lines, 3);
    assert_eq!(rep_unclean.consecutive_bad_fax_lines, 2);
    assert_eq!(rep_unclean.clean_fax_data, CleanFaxData::Unclean);

    // 2D Fax3 bad line recovery (invalid 2D code + OOB Vl3 where b1=1 and a0=0)
    let mut fb2d = BitBuilder::new();
    fb2d.push(0x001, 12);
    fb2d.push(1, 1); // 1D tag
    fb2d.push(0b10_1010, 6); // 16W
    fb2d.push(0x001, 12);
    fb2d.push(0, 1); // 2D tag
    fb2d.push(0b00_0000_1000, 10); // Extension mode -> BadLine
    fb2d.push(0x001, 12);
    fb2d.push(0, 1); // 2D tag
    fb2d.push(0b1, 1); // V0 (all white)
    let s2d = fb2d.finish();
    let mut opts2d = CcittOptions::new(CcittScheme::Fax3, 16, 3);
    opts2d.group3_options = Group3Options::ENCODING_2D;
    let mut out2d = vec![0u8; 6];
    let rep2d = CcittDecoder::new(opts2d).decode(&s2d, &mut out2d).unwrap();
    assert_eq!(rep2d.bad_fax_lines, 1);

    // Error paths: invalid dims, tiny buffers, truncated/corrupt streams across all schemes
    let bad_dims = CcittOptions::new(CcittScheme::Rle, 0, 1);
    assert!(CcittEncoder::new(bad_dims).encode(&[]).is_err());
    assert!(CcittDecoder::new(bad_dims).decode(&[], &mut []).is_err());
    let small_opts = CcittOptions::new(CcittScheme::Rle, 16, 1);
    assert!(CcittEncoder::new(small_opts).encode(&[0]).is_err());
    assert!(
        CcittDecoder::new(small_opts)
            .decode(&[0], &mut [0])
            .is_err()
    );
    let mut out2 = [0u8; 2];
    assert!(
        CcittDecoder::new(small_opts)
            .decode(&[], &mut out2)
            .is_err()
    );
    assert!(
        CcittDecoder::new(small_opts)
            .decode(&[0xFF], &mut out2)
            .is_err()
    );
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
            .decode(&[0b0000_0010, 0x00], &mut out2)
            .is_err()
    );
    // Fax4 VL3 producing a1 < a0: ref line has b1=0? Wait ref=[1, 15], line has VR1 to 2, next b1=1? No, a0=2, ref has b1=16, width=16 -> try invalid Fax4 extension or Pass OOB
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 2))
            .decode(&[0b0000_0000], &mut [0u8; 4])
            .is_err()
    );
    // Fax3 missing initial EOL / missing 2D tag / NOEOL error / premature EOF
    let f3_opts = CcittOptions::new(CcittScheme::Fax3, 16, 2);
    assert!(
        CcittDecoder::new(f3_opts)
            .decode(&[0xFF], &mut [0u8; 4])
            .is_err()
    );
    let mut f3_2d = f3_opts;
    f3_2d.group3_options = Group3Options::ENCODING_2D;
    // EOL at bit 4..16 (15 zeros + 1), then EOF with 0 bits left before 2D tag bit
    assert!(
        CcittDecoder::new(f3_2d)
            .decode(&[0x00, 0x01], &mut [0u8; 4])
            .is_err()
    );
    // Fax3 waiting for line 1 EOL fails
    assert!(
        CcittDecoder::new(f3_opts)
            .decode(&[0x00, 0x1A, 0x80], &mut [0u8; 4])
            .is_err()
    );
    // Fax3 NOEOL corrupt
    let mut f3_noeol = f3_opts;
    f3_noeol.fax_mode = FaxMode::NOEOL;
    assert!(
        CcittDecoder::new(f3_noeol)
            .decode(&[0x00, 0x00], &mut [0u8; 4])
            .is_err()
    );
    // Premature EOF inside 1D line with Fax3 with `reader.remaining() == 0`
    assert!(
        CcittDecoder::new(f3_opts)
            .decode(&[0x00, 0x01], &mut [0u8; 4])
            .is_err()
    );

    // 1D RLE invalid prefix with `avail < 12` (`8W` = 5b + 11 bits `0000_0000_100`) and makeup OOB
    assert!(
        CcittDecoder::new(small_opts)
            .decode(&[0x98, 0x04], &mut out2)
            .is_err()
    );
    assert!(
        CcittDecoder::new(small_opts)
            .decode(&[0b1101_1000, 0x00], &mut out2)
            .is_err()
    );
    // Fax4: `avail == 0` mid-row (Row 1 truncated mid-Horizontal code before completion):
    let mut row0_bb = BitBuilder::new();
    row0_bb.push(0b001, 3); // H(0W, 8B) + V(0) -> Row 0 `[0xFF, 0x00]`
    row0_bb.push(0b0011_0101, 8);
    row0_bb.push(0b00_0101, 6);
    row0_bb.push(0b1, 1); // 18 bits total for Row 0
    row0_bb.push(0b001_001, 6); // pads to 24 bits (starts Row 1 with H prefix `001` + partial run -> truncated mid-row!)
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 2))
            .decode(&row0_bb.finish(), &mut [0u8; 4])
            .is_err()
    );
    // Horizontal r1 invalid and r2 invalid:
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
            .decode(&[0b0010_0000, 0b0000_1000], &mut out2)
            .is_err()
    );
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
            .decode(&[0b0010_1110, 0b0000_0000, 0b1000_0000], &mut out2)
            .is_err()
    );
    // Fax4 VL3 producing `a1 < cur_x` (`Row 0 = [0xF0, 0x00]` -> transitions `0, 4, 16`; Row 1 = `Vr2` (`0+2=2`), `Vl3` (`4-3=1 < 2`))
    let mut f4_vl3_oob = BitBuilder::new();
    f4_vl3_oob.push(0b001, 3); // H(0W, 4B)
    f4_vl3_oob.push(0b0011_0101, 8);
    f4_vl3_oob.push(0b011, 3); // 4B
    f4_vl3_oob.push(0b1, 1); // V0 to 16
    f4_vl3_oob.push(0b00_0011, 6); // Vr2 -> cur_x=2
    f4_vl3_oob.push(0b000_0010, 7); // Vl3 -> a1 = 4 - 3 = 1 < 2!
    assert!(
        CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 2))
            .decode(&f4_vl3_oob.finish(), &mut [0u8; 4])
            .is_err()
    );

    // Uncompressed mode `avail == 0` mid-segment & `sym.bits > avail`:
    let mut opts_u_eof = CcittOptions::new(CcittScheme::Fax4, 8, 1);
    opts_u_eof.group4_options = Group4Options::UNCOMPRESSED;
    let mut u_mid = BitBuilder::new();
    u_mid.push(0b00_0000_1111, 10);
    u_mid.push(0b01, 2); // 1B+1W = 2px
    u_mid.push(0b1, 1); // +1W = 3px
    u_mid.push(0b001, 3); // +2B+1W = 6px (< 8px), byte boundary at 16 bits!
    assert!(
        CcittDecoder::new(opts_u_eof)
            .decode(&u_mid.finish(), &mut [0u8; 1])
            .is_err()
    );
    let mut u_trunc = BitBuilder::new();
    u_trunc.push(0b00_0000_1111, 10);
    u_trunc.push(0b0001, 4); // 3B+1W
    u_trunc.push(0b001, 3); // 2B+1W (bit 17; remaining 7 bits)
    u_trunc.push(0b000_0001, 7); // exit needs 8 bits (`sym.bits = 8 > avail = 7`)!
    assert!(
        CcittDecoder::new(opts_u_eof)
            .decode(&u_trunc.finish(), &mut [0u8; 1])
            .is_err()
    );
    let _ = f4_vl3_oob;

    // default_fill_runs span > 1 byte and bit-within-same-byte
    let mut row = [0u8; 4];
    default_fill_runs(&mut row, &[1, 3, 4, 24], 32);
    assert_eq!(row, [0b0111_0000, 0xFF, 0xFF, 0xFF]);
    // Uncompressed mode OOB & invalid exit
    let mut opts_u3 = CcittOptions::new(CcittScheme::Fax4, 8, 1);
    opts_u3.group4_options = Group4Options::UNCOMPRESSED;
    let mut u_bad = BitBuilder::new();
    u_bad.push(0b00_0000_1111, 10);
    u_bad.push(0b00_0001, 6); // 5W
    u_bad.push(0b00_0001, 6); // 5W -> 10W > width 8!
    let mut out1 = [0u8; 1];
    assert!(
        CcittDecoder::new(opts_u3)
            .decode(&u_bad.finish(), &mut out1)
            .is_err()
    );

    let mut u_bad2 = BitBuilder::new();
    u_bad2.push(0b00_0000_1111, 10);
    u_bad2.push(0b0000_0000_0000, 12); // invalid 12 zeros
    assert!(
        CcittDecoder::new(opts_u3)
            .decode(&u_bad2.finish(), &mut out1)
            .is_err()
    );

    let mut u_eof = BitBuilder::new();
    u_eof.push(0b00_0000_1111, 10);
    assert!(
        CcittDecoder::new(opts_u3)
            .decode(&u_eof.finish(), &mut out1)
            .is_err()
    );
}

#[test]
fn pixarlog_all_formats_roundtrips_and_errors() {
    // Check PixarLogDataFmt helpers & conversions
    for raw in 0..=5 {
        let fmt = PixarLogDataFmt::from_i32(raw).unwrap();
        assert_eq!(fmt.as_i32(), raw);
        assert!(fmt.pixel_bytes(3).is_some());
    }
    assert!(PixarLogDataFmt::from_i32(-1).is_err());
    assert!(PixarLogDataFmt::from_i32(6).is_err());
    assert_eq!(PixarLogDataFmt::default(), PixarLogDataFmt::EightBit);

    assert_eq!(float_to_11bit(-1.0), 0);
    assert_eq!(float_to_11bit(f32::NAN), 0);
    assert_eq!(float_to_11bit(f32::INFINITY), 2047);
    assert_eq!(float_to_11bit(f32::NEG_INFINITY), 0);
    assert_eq!(float_to_11bit(100.0), 2047);
    assert_eq!(float_to_11bit(1e-12), 0);
    assert_eq!(float_to_11bit(1.0), 1250);
    assert_eq!(eleven_bit_to_float(1250), 1.0);
    assert_eq!(u8_to_11bit(0), 0);
    assert_eq!(u8_to_11bit(255), 1250);
    assert_eq!(u16_to_11bit(0), 0);
    assert_eq!(u16_to_11bit(65535), 1250);

    // Round-trip all 6 formats + BigEndian file/user byte orders + separate stride=1
    let width = 10u32;
    let rows = 3u32;
    for fmt in [
        PixarLogDataFmt::EightBit,
        PixarLogDataFmt::EightBitAbgr,
        PixarLogDataFmt::ElevenBitLog,
        PixarLogDataFmt::TwelveBitPicio,
        PixarLogDataFmt::SixteenBit,
        PixarLogDataFmt::Float,
    ] {
        for spp in [3u16, 4u16] {
            let mut opts = PixarLogOptions::new(width, rows, spp, fmt);
            opts.file_byte_order = ByteOrder::Big;
            opts.user_byte_order = ByteOrder::Big;
            opts.quality = 4;
            let codec = PixarLogCodec::new(opts);
            let nbytes = codec.expected_user_bytes().unwrap();
            let mut input = vec![0u8; nbytes];
            let n_px = (width * rows) as usize;
            match fmt {
                PixarLogDataFmt::EightBit | PixarLogDataFmt::EightBitAbgr => {
                    for (i, b) in input.iter_mut().enumerate() {
                        *b = ((i * 19) % 256) as u8;
                    }
                }
                PixarLogDataFmt::ElevenBitLog => {
                    for i in 0..(n_px * usize::from(spp)) {
                        let v = ((i * 53) % 2048) as u16;
                        input[i * 2..i * 2 + 2].copy_from_slice(&opts.user_byte_order.write_u16(v));
                    }
                }
                PixarLogDataFmt::TwelveBitPicio => {
                    for i in 0..(n_px * usize::from(spp)) {
                        let v = ((i * 97) % 3072) as u16;
                        input[i * 2..i * 2 + 2].copy_from_slice(&opts.user_byte_order.write_u16(v));
                    }
                }
                PixarLogDataFmt::SixteenBit => {
                    for i in 0..(n_px * usize::from(spp)) {
                        let v = ((i * 1711) % 65536) as u16;
                        input[i * 2..i * 2 + 2].copy_from_slice(&opts.user_byte_order.write_u16(v));
                    }
                }
                PixarLogDataFmt::Float => {
                    for i in 0..(n_px * usize::from(spp)) {
                        let v = (i as f32) * 0.02;
                        input[i * 4..i * 4 + 4]
                            .copy_from_slice(&opts.user_byte_order.write_u32(v.to_bits()));
                    }
                }
            }
            let enc = codec.encode(&input).unwrap();
            let mut dec = vec![0u8; nbytes];
            let written = codec.decode(&enc, &mut dec).unwrap();
            assert_eq!(written, nbytes);
            if fmt == PixarLogDataFmt::ElevenBitLog || fmt == PixarLogDataFmt::EightBit {
                assert_eq!(dec, input, "lossless mismatch for {fmt:?} spp={spp}");
            }
        }
    }

    // Error paths
    let bad_dim_p = PixarLogCodec::new(PixarLogOptions::new(0, 1, 3, PixarLogDataFmt::EightBit));
    assert!(bad_dim_p.expected_user_bytes().is_err());
    assert!(bad_dim_p.encode(&[]).is_err());
    assert!(bad_dim_p.decode(&[], &mut []).is_err());
    // Overflow checks: `total_samples * 2` overflow (`validate`) & `expected_user_bytes` overflow (`Float`)
    let ov_raw = PixarLogCodec::new(PixarLogOptions::new(
        u32::MAX,
        u32::MAX,
        2,
        PixarLogDataFmt::EightBit,
    ));
    assert!(ov_raw.expected_user_bytes().is_err());
    let ov_raw2 = PixarLogCodec::new(PixarLogOptions::new(
        u32::MAX,
        u32::MAX,
        1,
        PixarLogDataFmt::EightBit,
    ));
    assert!(ov_raw2.expected_user_bytes().is_err());
    let ov_flt = PixarLogCodec::new(PixarLogOptions::new(
        u32::MAX / 2,
        u32::MAX,
        1,
        PixarLogDataFmt::Float,
    ));
    assert!(ov_flt.expected_user_bytes().is_err());
    assert!(ov_flt.encode(&[]).is_err());
    assert!(ov_flt.decode(&[], &mut []).is_err());
    let mut bad_stride = PixarLogOptions::new(2, 1, 1, PixarLogDataFmt::EightBit);
    bad_stride.stride = 5;
    assert!(PixarLogCodec::new(bad_stride).encode(&[0; 2]).is_err());
    let bad_abgr = PixarLogOptions::new(2, 1, 1, PixarLogDataFmt::EightBitAbgr);
    assert!(PixarLogCodec::new(bad_abgr).encode(&[0; 8]).is_err());

    let valid_opts = PixarLogOptions::new(2, 1, 3, PixarLogDataFmt::EightBit);
    let codec = PixarLogCodec::new(valid_opts);
    assert!(codec.encode(&[0; 2]).is_err());
    assert!(codec.decode(&[0; 4], &mut [0; 2]).is_err()); // small output
    assert!(codec.decode(&[0; 4], &mut [0; 6]).is_err()); // corrupt zlib
    let short_z = deflate_rs::zlib_compress(&[0; 4], 1).unwrap();
    assert!(codec.decode(&short_z, &mut [0; 6]).is_err()); // wrong uncompressed size
    assert!(codec.encode(&[0; 6]).is_ok()); // default quality = -1
    assert!(PixarLogDataFmt::Float.pixel_bytes(usize::MAX).is_none());
    let mut bad_q = valid_opts;
    bad_q.quality = 99; // invalid zlib level rejects just like C libtiff
    assert!(PixarLogCodec::new(bad_q).encode(&[0; 6]).is_err());
}

#[test]
fn sgilog_math_dither_rle_and_errors() {
    for raw in 0..=3 {
        let fmt = SgiLogDataFmt::from_i32(raw).unwrap();
        assert_eq!(fmt.as_i32(), raw);
    }
    assert!(SgiLogDataFmt::from_i32(9).is_err());
    for raw in 0..=1 {
        let em = SgiLogEncode::from_i32(raw).unwrap();
        assert_eq!(em.as_i32(), raw);
    }
    assert!(SgiLogEncode::from_i32(2).is_err());
    assert_eq!(
        SgiLogScheme::from_compression(34676),
        Ok(SgiLogScheme::SgiLog)
    );
    assert_eq!(
        SgiLogScheme::from_compression(34677),
        Ok(SgiLogScheme::SgiLog24)
    );
    assert!(SgiLogScheme::from_compression(1).is_err());

    // LogL16 & LogL10 edge cases
    assert_eq!(log_l16_to_y(0), 0.0);
    assert_eq!(log_l16_to_y(0x8000), 0.0);
    assert!(log_l16_to_y(0xC000) < 0.0);
    assert_eq!(log_l16_from_y(0.0, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l16_from_y(f64::NAN, SgiLogEncode::NoDither), 0);
    assert_eq!(
        log_l16_from_y(f64::INFINITY, SgiLogEncode::NoDither),
        0x7FFF
    );
    assert_eq!(
        log_l16_from_y(f64::NEG_INFINITY, SgiLogEncode::NoDither),
        0xFFFF
    );
    assert_eq!(log_l16_from_y(1e-30, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l16_from_y(1e30, SgiLogEncode::NoDither), 0x7FFF);
    assert!(log_l16_from_y(-2.0, SgiLogEncode::RanDither) & 0x8000 != 0);

    assert_eq!(log_l10_to_y(0), 0.0);
    assert_eq!(log_l10_from_y(0.0, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l10_from_y(-1.0, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l10_from_y(f64::NAN, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l10_from_y(f64::INFINITY, SgiLogEncode::NoDither), 1023);
    assert_eq!(log_l10_from_y(1e-10, SgiLogEncode::NoDither), 0);
    assert_eq!(log_l10_from_y(1e10, SgiLogEncode::NoDither), 1023);
    assert!(log_l10_from_y(0.5, SgiLogEncode::RanDither) > 0);

    // uv_decode / uv_encode edge cases
    let (mut u, mut v) = (0.0, 0.0);
    assert_eq!(uv_decode(&mut u, &mut v, -1), -1);
    assert_eq!(uv_decode(&mut u, &mut v, 16289), -1);
    assert_eq!(uv_encode(f64::NAN, 0.4, SgiLogEncode::NoDither), -1);
    assert_eq!(uv_encode(0.2, -1.0, SgiLogEncode::NoDither), -1);
    assert_eq!(uv_encode(0.2, 2.0, SgiLogEncode::NoDither), -1);
    assert_eq!(uv_encode(0.99, 0.4, SgiLogEncode::NoDither), -1);
    assert!(uv_encode(0.21, 0.47, SgiLogEncode::RanDither) >= 0);

    // LogLuv24 / LogLuv32 / XYZtoRGB24 edges
    assert_eq!(log_luv24_to_xyz(0), [0.0, 0.0, 0.0]);
    assert_eq!(log_luv32_to_xyz(0), [0.0, 0.0, 0.0]);
    assert_eq!(log_luv32_to_xyz(0x8100_56c2), [0.0, 0.0, 0.0]);
    assert_eq!(
        log_luv24_from_xyz([0.0, 0.0, 0.0], SgiLogEncode::NoDither) >> 14,
        0
    );
    // Out-of-gamut chromaticity projects to nearest gamut boundary via OOG LUT (`10726`)
    let oog = log_luv24_from_xyz([10.0, 0.01, 0.0], SgiLogEncode::NoDither);
    assert_eq!(oog & 0x3FFF, 10726);
    assert_eq!(xyz_to_rgb24([0.0, 0.0, 0.0]), [0, 0, 0]);
    assert_eq!(xyz_to_rgb24([f32::NAN, 1.0, 1.0]), [0, 0, 0]);
    assert_eq!(xyz_to_rgb24([-1.0, 2.0, 0.0]), [0, 255, 0]);
    assert_eq!(xyz_to_rgb24([5.0, 5.0, 5.0]), [255, 255, 255]);

    // SgiLog RLE long run (>129 identical bytes) + literal runs + dither + BigEndian + SGILog24 16BIT
    let width = 300u32;
    let rows = 2u32;
    let mut l16_in = vec![0u8; (width * rows * 2) as usize];
    for i in 0..(width * rows) as usize {
        let v: u16 = if i < 200 {
            0x3F00
        } else {
            (0x3E00 + (i % 73)) as u16
        };
        l16_in[i * 2..i * 2 + 2].copy_from_slice(&v.to_be_bytes());
    }
    let mut opts_l16 = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, width, rows);
    opts_l16.data_fmt = SgiLogDataFmt::SixteenBit;
    opts_l16.user_byte_order = ByteOrder::Big;
    let c_l16 = SgiLogCodec::new(opts_l16);
    let enc_l16 = c_l16.encode(&l16_in).unwrap();
    let mut dec_l16 = vec![0u8; l16_in.len()];
    c_l16.decode(&enc_l16, &mut dec_l16).unwrap();
    assert_eq!(dec_l16, l16_in);

    // LogLuv 16BIT encode/decode + RAW encode/decode + RanDither FLOAT
    let mut opts_luv16 = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 4, 2);
    opts_luv16.data_fmt = SgiLogDataFmt::SixteenBit;
    let luv16_in: Vec<u8> = [0x3F00u16, 6913, 15544]
        .into_iter()
        .cycle()
        .take(8 * 3)
        .flat_map(u16::to_ne_bytes)
        .collect();
    let enc_luv16 = SgiLogCodec::new(opts_luv16).encode(&luv16_in).unwrap();
    let mut dec_luv16 = vec![0u8; luv16_in.len()];
    SgiLogCodec::new(opts_luv16)
        .decode(&enc_luv16, &mut dec_luv16)
        .unwrap();
    assert_eq!(dec_luv16, luv16_in);

    // SGILog24 16BIT & RAW & 8BIT + RanDither
    let mut opts24_16 = SgiLogOptions::new(SgiLogScheme::SgiLog24, Photometric::LogLuv, 4, 2);
    opts24_16.data_fmt = SgiLogDataFmt::SixteenBit;
    let enc24_16 = SgiLogCodec::new(opts24_16).encode(&luv16_in).unwrap();
    let mut dec24_16 = vec![0u8; luv16_in.len()];
    SgiLogCodec::new(opts24_16)
        .decode(&enc24_16, &mut dec24_16)
        .unwrap();

    // Also cover `l16 == 0` / negative `l16` in SGILog24 16BIT encode & decode (Luv24toLuv48 base 13314)
    let mut luv16_zero = vec![0u8; 6];
    luv16_zero[0..2].copy_from_slice(&0x8100u16.to_ne_bytes());
    let mut o24_one = SgiLogOptions::new(SgiLogScheme::SgiLog24, Photometric::LogLuv, 1, 1);
    o24_one.data_fmt = SgiLogDataFmt::SixteenBit;
    let e24_zero = SgiLogCodec::new(o24_one).encode(&luv16_zero).unwrap();
    let mut d24_zero = vec![0u8; 6];
    SgiLogCodec::new(o24_one)
        .decode(&e24_zero, &mut d24_zero)
        .unwrap();
    assert_eq!(&d24_zero[..2], &13314u16.to_ne_bytes());

    let mut o24_8 = o24_one;
    o24_8.data_fmt = SgiLogDataFmt::EightBit;
    let mut d24_8 = vec![0u8; 3];
    SgiLogCodec::new(o24_8)
        .decode(&e24_zero, &mut d24_8)
        .unwrap();

    let mut o24_raw = o24_one;
    o24_raw.data_fmt = SgiLogDataFmt::Raw;
    let e24_raw = SgiLogCodec::new(o24_raw)
        .encode(&0x00B0_2FEAu32.to_ne_bytes())
        .unwrap();
    let mut d24_raw = vec![0u8; 4];
    SgiLogCodec::new(o24_raw)
        .decode(&e24_raw, &mut d24_raw)
        .unwrap();
    assert_eq!(d24_raw, 0x00B0_2FEAu32.to_ne_bytes());

    // LogLuv32 RAW + RanDither
    let mut o32_raw = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 2, 1);
    o32_raw.data_fmt = SgiLogDataFmt::Raw;
    let raw_in = [0x3F00_56C2u32, 0x4000_51C0u32]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
    let e32_raw = SgiLogCodec::new(o32_raw).encode(&raw_in).unwrap();
    let mut d32_raw = vec![0u8; 8];
    SgiLogCodec::new(o32_raw)
        .decode(&e32_raw, &mut d32_raw)
        .unwrap();
    assert_eq!(d32_raw, raw_in);

    let mut o32_dith = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 2, 1);
    o32_dith.encode_mode = SgiLogEncode::RanDither;
    let f_in = [0.5f32, 0.5, 0.5, 1.0, 1.0, 1.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let e32_dith = SgiLogCodec::new(o32_dith).encode(&f_in).unwrap();
    let mut d32_dith = vec![0u8; 24];
    SgiLogCodec::new(o32_dith)
        .decode(&e32_dith, &mut d32_dith)
        .unwrap();

    // Error paths for SgiLogCodec
    assert!(
        SgiLogCodec::new(SgiLogOptions::new(
            SgiLogScheme::SgiLog,
            Photometric::LogL,
            0,
            1
        ))
        .encode(&[])
        .is_err()
    );
    assert!(
        SgiLogCodec::new(SgiLogOptions::new(
            SgiLogScheme::SgiLog24,
            Photometric::LogL,
            2,
            1
        ))
        .encode(&[0; 24])
        .is_err()
    );
    let mut o_raw_logl = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 2, 1);
    o_raw_logl.data_fmt = SgiLogDataFmt::Raw;
    assert!(SgiLogCodec::new(o_raw_logl).encode(&[0; 8]).is_err());

    let mut o_8_enc = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 2, 1);
    o_8_enc.data_fmt = SgiLogDataFmt::EightBit;
    assert!(SgiLogCodec::new(o_8_enc).encode(&[0; 6]).is_err());

    let o_valid = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 4, 1);
    let c_valid = SgiLogCodec::new(o_valid);
    assert!(c_valid.encode(&[0; 4]).is_err()); // input too small
    assert!(c_valid.decode(&[0], &mut [0; 4]).is_err()); // output too small
    let mut out16 = [0u8; 16];
    assert!(c_valid.decode(&[], &mut out16).is_err()); // truncated hdr
    assert!(c_valid.decode(&[0], &mut out16).is_err()); // zero rle hdr
    assert!(c_valid.decode(&[0x80], &mut out16).is_err()); // truncated run val
    assert!(c_valid.decode(&[0x85, 0x11], &mut out16).is_err()); // truncated before plane 1
    assert!(c_valid.decode(&[0x05, 1, 2, 3, 4, 5], &mut out16).is_err()); // truncated before plane 1
    // Zero-length packet (0x00) no-op & overrunning RLE run truncation match LibTIFF LogL16Decode:
    assert!(
        c_valid
            .decode(&[0x00, 0x85, 0x3F, 0x82, 0x00], &mut out16)
            .is_ok()
    );
    assert!(c_valid.decode(&[0x03, 1, 2], &mut out16).is_err()); // truncated literal
    // Truncated SGILog LogL after plane 1 (`rle_decode_plane` plane 2 failure)
    assert!(c_valid.decode(&[0x80 | 2, 0x3F], &mut out16).is_err());
    // Truncated SGILog LogLuv after planes 0, 1, 2, 3
    let c_luv_err = SgiLogCodec::new(SgiLogOptions::new(
        SgiLogScheme::SgiLog,
        Photometric::LogLuv,
        4,
        1,
    ));
    let mut out_luv = [0u8; 4 * 12];
    assert!(c_luv_err.decode(&[], &mut out_luv).is_err());
    assert!(c_luv_err.decode(&[0x82, 0x3F], &mut out_luv).is_err());
    assert!(
        c_luv_err
            .decode(&[0x82, 0x3F, 0x82, 0x00], &mut out_luv)
            .is_err()
    );
    assert!(
        c_luv_err
            .decode(&[0x82, 0x3F, 0x82, 0x00, 0x82, 0x56], &mut out_luv)
            .is_err()
    );
    // Overflow & invalid parameter paths on expected_user_bytes / encode / decode:
    let sgi_zero = SgiLogCodec::new(SgiLogOptions::new(
        SgiLogScheme::SgiLog,
        Photometric::LogL,
        0,
        1,
    ));
    assert!(sgi_zero.expected_user_bytes().is_err());
    assert!(sgi_zero.decode(&[], &mut []).is_err());
    let mut sgi_raw_logl = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 2, 1);
    sgi_raw_logl.data_fmt = SgiLogDataFmt::Raw;
    assert!(
        SgiLogCodec::new(sgi_raw_logl)
            .expected_user_bytes()
            .is_err()
    );
    assert!(SgiLogCodec::new(sgi_raw_logl).decode(&[], &mut []).is_err());
    let sgi_ov = SgiLogCodec::new(SgiLogOptions::new(
        SgiLogScheme::SgiLog,
        Photometric::LogLuv,
        u32::MAX,
        u32::MAX,
    ));
    assert!(sgi_ov.expected_user_bytes().is_err());
    assert!(sgi_ov.encode(&[]).is_err());
    assert!(sgi_ov.decode(&[], &mut []).is_err());
    assert!(
        SgiLogCodec::new(SgiLogOptions::new(
            SgiLogScheme::SgiLog24,
            Photometric::LogLuv,
            2,
            1
        ))
        .decode(&[0, 1], &mut [0u8; 24])
        .is_err()
    );

    // LogL 8BIT negative/zero/high luminance clamp paths
    let mut o_logl_8 = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 3, 1);
    o_logl_8.data_fmt = SgiLogDataFmt::EightBit;
    let mut o_logl_16 = o_logl_8;
    o_logl_16.data_fmt = SgiLogDataFmt::SixteenBit;
    let neg_l16: Vec<u8> = [0x8100u16, 0x0000, 0x7FFF]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let enc_neg = SgiLogCodec::new(o_logl_16).encode(&neg_l16).unwrap();
    let mut dec_neg8 = [0u8; 3];
    SgiLogCodec::new(o_logl_8)
        .decode(&enc_neg, &mut dec_neg8)
        .unwrap();
    assert_eq!(dec_neg8, [0, 0, 255]);
}

#[test]
fn wave_r1_s17_s18_regressions() {
    use libtiff_core::codec_bridge::{CcittTiffCodec, PixarLogTiffCodec, SgiLogTiffCodec};
    use libtiff_core::codecs::pixarlog::PixarLogState;
    use libtiff_core::codecs::{Codec, CodecParams, CodecRegistry};
    use libtiff_core::common::{OpenOptions, SampleFormat, compression};
    use libtiff_core::{CodecOptionValue, RasterCodec, tag_ids};

    // SAFE-S1T17-R1-001: malformed uncompressed payload `[0x04, 0x07, 0x82, 0x07]` does not overflow/panic.
    let mut unc_opts = CcittOptions::new(CcittScheme::Fax3, 16, 1);
    unc_opts.group3_options = Group3Options::UNCOMPRESSED;
    unc_opts.fax_mode = FaxMode::NOEOL.union(FaxMode::NORTC);
    let dec_unc = CcittDecoder::new(unc_opts);
    let unc_res = dec_unc.decode(&[0x04, 0x07, 0x82, 0x07], &mut [0u8; 2]);
    assert!(
        unc_res.is_err(),
        "expected malformed uncompressed Fax3 payload error, got {unc_res:?}"
    );

    // SPEC-S1T17-001: T.4/T.6 uncompressed mode pixel polarity (`1`->B, `01`->WB, `000001`->5W, `00000011`->exit B).
    let mut bb = BitBuilder::new();
    bb.push(0b00_0000_1111, 10); // Fax4 uncompressed escape (0000001111)
    bb.push(0b1, 1); // 1B
    bb.push(0b01, 2); // 1W + 1B -> B,W,B
    bb.push(0b00_0001, 6); // 5W -> B,W,B,W,W,W,W,W (8 pixels = 1 byte: 0b1010_0000 = 0xA0)
    bb.push(0b0000_0011, 8); // exit uncompressed with exit_next_black=true
    bb.push(0b0000_0000_0001, 12); // Fax4 EOFB 1/2
    bb.push(0b0000_0000_0001, 12); // Fax4 EOFB 2/2
    let bytes = bb.finish();
    let mut f4_unc = CcittOptions::new(CcittScheme::Fax4, 8, 1);
    f4_unc.group4_options = Group4Options::UNCOMPRESSED;
    assert_eq!(f4_unc.fax_mode, FaxMode::CLASSF);
    let mut out_unc = [0u8; 1];
    CcittDecoder::new(f4_unc)
        .decode(&bytes, &mut out_unc)
        .unwrap();
    assert_eq!(out_unc, [0b1010_0000]);

    // SAFE-S1T17-R1-005 & YResolution > 150 dpi k_factor=4 check + no tag mutation on corrupt lines.
    let mut ccitt = CcittTiffCodec::new(CcittScheme::Fax3);
    let mut bad_spp = CodecParams::for_strip(compression::CCITT_FAX3, 8, 1, 1, 2).unwrap();
    assert!(ccitt.setup_decode(&bad_spp).is_err());
    bad_spp = CodecParams::for_strip(compression::CCITT_FAX3, 8, 2, 1, 1).unwrap();
    ccitt
        .set_option(tag_ids::YRESOLUTION, &CodecOptionValue::F64(200.0))
        .unwrap();
    ccitt.setup_encode(&bad_spp).unwrap();
    let mut enc_fax = Vec::new();
    ccitt
        .encode_strip_or_tile(&bad_spp, &[0xFF, 0x00], &mut enc_fax)
        .unwrap();
    assert!(ccitt.take_post_encode_tags().is_empty());

    // Zero-run flood cap + Fax4 early EOFB white-fill on partial strip (1 coded row decoded as 2 rows)
    let f4_1row = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 1))
        .encode(&[0xFF, 0x00])
        .unwrap();
    let mut f4_early = [0xAAu8; 4]; // 2 rows x 2 bytes
    CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 2))
        .decode(&f4_1row, &mut f4_early)
        .unwrap();
    assert_eq!(f4_early, [0xFF, 0x00, 0x00, 0x00]);

    // PixarLog: unsupported (4, Uint), (32, Uint), (16, Int) rejected; state reuse + missing Adler32 & budget.
    for (bps, sf) in [
        (4u16, SampleFormat::Uint),
        (32, SampleFormat::Uint),
        (16, SampleFormat::Int),
    ] {
        let mut p = CodecParams::for_strip(compression::PIXARLOG, 4, 1, bps, 3).unwrap();
        p.sample_format = sf;
        let mut px = PixarLogTiffCodec::new();
        assert!(
            px.setup_decode(&p).is_err(),
            "expected error for {bps}/{sf:?}"
        );
    }
    let px_opts = PixarLogOptions::new(4, 1, 3, PixarLogDataFmt::EightBit);
    let px_raw = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let mut px_enc = Vec::new();
    let mut px_state = PixarLogState::new();
    PixarLogCodec::new(px_opts)
        .encode_into_with_state(&px_raw, &mut px_enc, &mut px_state)
        .unwrap();
    // Truncate last 4 bytes (Adler32) — must still decode cleanly!
    let px_no_adler = &px_enc[..px_enc.len() - 4];
    let mut px_dec = [0u8; 12];
    PixarLogCodec::new(px_opts)
        .decode_with_state(px_no_adler, &mut px_dec, &mut px_state)
        .unwrap();
    assert_eq!(px_dec, px_raw);

    // SGILog: 16/Int -> SixteenBit, SGILog24 default RanDither, budget cap enforced.
    let sgi24 = SgiLogTiffCodec::new(SgiLogScheme::SgiLog24);
    assert_eq!(
        sgi24.get_option(tag_ids::SGILOGENCODE),
        Some(CodecOptionValue::I32(SgiLogEncode::RanDither.as_i32()))
    );
    let mut p_sgi = CodecParams::for_strip(compression::SGILOG, 4, 1, 16, 1).unwrap();
    p_sgi.photometric = Photometric::LogL;
    p_sgi.sample_format = SampleFormat::Int;
    p_sgi.open_options = OpenOptions {
        max_single_mem_alloc: Some(2),
        ..OpenOptions::default()
    };
    let mut sgi16 = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
    sgi16.setup_decode(&p_sgi).unwrap();
    assert!(
        sgi16
            .decode_strip_or_tile(&p_sgi, &[0u8; 4], &mut [0u8; 8])
            .is_err()
    );
    let _ = CodecRegistry::with_builtins();
}
