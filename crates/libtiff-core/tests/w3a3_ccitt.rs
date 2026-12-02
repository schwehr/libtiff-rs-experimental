// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for Wave 3A Re-Review #2 `S1-T17` CCITT decoder fixes:
//! - `S1-T17-CONF-W3A3-001` / `SAFE-S1T17-W3R2-001` / `SPEC-S1T17-W3R2-001`:
//!   `decode_2d_uncomp_ext` cursor parity/rewind update via `find_b1_b2`.
//! - `SPEC-S1T17-W3R2-002`:
//!   `decode_1d_paint_uncomp` transition coalescing via `sink.toggle`.
//! - `S1-T17-CONF-W3A3-002` / `S1-T17-CONF-W3A3-003`:
//!   Fine-grained `LineOutcome` (`Ok`, `BadLine`, `BadLineHoriz`, `Eof1d`, `Eof2d`)
//!   recovery parity across Fax3 2D and Fax4 fast and custom-filler paths.

#![forbid(unsafe_code)]
#![allow(clippy::cast_possible_truncation)]

use libtiff_core::codecs::ccitt::{
    CcittDecoder, CcittEncoder, CcittOptions, CcittScheme, CleanFaxData, Group3Options,
    Group4Options, default_fill_runs,
};
use libtiff_core::common::{FillOrder, OpenOptions, Photometric, PlanarConfig};
use libtiff_core::ifd::ContainerFormat;
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::tags::{TagValue, tag_ids};

struct BitBuilder {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitBuilder {
    const fn new() -> Self {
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

fn to_lsb_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().map(|b| b.reverse_bits()).collect()
}

fn read_ccitt_via_tiff_file(
    scheme: CcittScheme,
    width: u32,
    rows: u32,
    fill_order: FillOrder,
    g3_opts: Option<Group3Options>,
    g4_opts: Option<Group4Options>,
    raw_strip: &[u8],
) -> Result<Vec<u8>, libtiff_core::TiffError> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )?;
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))?;
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![rows]))?;
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))?;
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))?;
    tf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::MinIsWhite as u16]),
    )?;
    tf.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Contig as u16]),
    )?;
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![scheme.compression_id()]),
    )?;
    tf.set_field(
        tag_ids::FILLORDER,
        TagValue::Shorts(vec![fill_order as u16]),
    )?;
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rows]))?;
    if let Some(o3) = g3_opts {
        tf.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![o3.bits()]))?;
    }
    if let Some(o4) = g4_opts {
        tf.set_field(tag_ids::GROUP4OPTIONS, TagValue::Longs(vec![o4.bits()]))?;
    }
    tf.write_raw_strip(0, raw_strip)?;
    tf.write_directory()?;
    let bytes = tf.close()?.into_vec();

    let mut rf = TiffFile::open(MemIo::read_only(bytes), "r")?;
    let expected_len = (width as usize).div_ceil(8) * (rows as usize);
    let mut out = vec![0xAAu8; expected_len];
    let got = rf.read_encoded_strip(0, &mut out)?;
    assert_eq!(got, expected_len);
    Ok(out)
}

fn push_1d_runs_row(bb: &mut BitBuilder, runs: &[u32]) {
    let mut black = false;
    for &run in runs {
        if black {
            let hc = libtiff_core::codecs::ccitt::tables::BLACK_TERM[run as usize];
            bb.push(hc.code, hc.len);
        } else {
            let hc = libtiff_core::codecs::ccitt::tables::WHITE_TERM[run as usize];
            bb.push(hc.code, hc.len);
        }
        black = !black;
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_all_decode_paths_equal(
    scheme: CcittScheme,
    width: u32,
    rows: u32,
    fill_order: FillOrder,
    g3_opts: Group3Options,
    g4_opts: Group4Options,
    raw_stream: &[u8],
    expected: &[u8],
) {
    let mut opts = CcittOptions::new(scheme, width, rows);
    opts.fill_order = fill_order;
    opts.group3_options = g3_opts;
    opts.group4_options = g4_opts;

    let mut fast_out = vec![0xAAu8; expected.len()];
    let fast_rep = CcittDecoder::new(opts)
        .decode(raw_stream, &mut fast_out)
        .expect("fast decode");
    assert_eq!(fast_rep.bad_fax_lines, 0);
    assert_eq!(fast_rep.clean_fax_data, CleanFaxData::Clean);

    let mut custom_out = vec![0xAAu8; expected.len()];
    let custom_rep = CcittDecoder::new(opts)
        .decode_with_filler(raw_stream, &mut custom_out, default_fill_runs)
        .expect("custom decode_with_filler");
    assert_eq!(custom_rep, fast_rep);

    let mut capped_opts = opts;
    capped_opts.max_cumulated_mem_alloc = Some(4096);
    let mut capped_out = vec![0xAAu8; expected.len()];
    let capped_rep = CcittDecoder::new(capped_opts)
        .decode(raw_stream, &mut capped_out)
        .expect("capped decode");
    assert_eq!(capped_rep, fast_rep);

    let tiff_out = read_ccitt_via_tiff_file(
        scheme,
        width,
        rows,
        fill_order,
        (scheme == CcittScheme::Fax3).then_some(g3_opts),
        (scheme == CcittScheme::Fax4).then_some(g4_opts),
        raw_stream,
    )
    .expect("TiffFile::read_encoded_strip");

    assert_eq!(fast_out, expected, "fast_out mismatch");
    assert_eq!(custom_out, expected, "custom_out mismatch");
    assert_eq!(capped_out, expected, "capped_out mismatch");
    assert_eq!(tiff_out, expected, "tiff_out mismatch");
}

#[test]
fn s1_t17_w3r2_uncomp_ext_color_flip_and_rewind_parity() {
    struct FlipScenario {
        name: &'static str,
        expected: [u8; 4],
        row0_runs: &'static [u32],
        row1_ops: &'static [(u16, u8)],
    }

    // All 6 requested color-flip scenarios + explicit rewind scenario across Fax4 and Fax3 2D.
    let scenarios = [
        // 1. [3F, C0, 07, C0]: uncomp advances past ref[0]=2 and flips W->B (exit T=1)
        FlipScenario {
            name: "3F_C0_07_C0",
            expected: [0x3F, 0xC0, 0x07, 0xC0],
            row0_runs: &[2, 8, 6],
            row1_ops: &[
                (0b00_0000_1111, 10), // UncompressedExt
                (0b00_0001, 6),       // 5W (x=5)
                (0b0000_0011, 8),     // exit T=1 (next black)
                (0b1, 1),             // V0 -> b1=10
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 2. [3F, C0, 7F, C0]: uncomp stops before ref[0]=2 and flips W->B (exit T=1)
        FlipScenario {
            name: "3F_C0_7F_C0",
            expected: [0x3F, 0xC0, 0x7F, 0xC0],
            row0_runs: &[2, 8, 6],
            row1_ops: &[
                (0b00_0000_1111, 10), // UncompressedExt
                (0b0_0000_0011, 9),   // 1W + exit T=1 (x=1, next black)
                (0b1, 1),             // V0 -> b1=10
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 3. [F0, 0F, 80, 0F]: row0 starts black (ref[0]=0), V0->0, uncomp flips B->W (exit T=0)
        FlipScenario {
            name: "F0_0F_80_0F",
            expected: [0xF0, 0x0F, 0x80, 0x0F],
            row0_runs: &[0, 4, 8, 4],
            row1_ops: &[
                (0b1, 1),             // V0 -> a1=0, cur_color=B, ref_cursor=1 (4)
                (0b00_0000_1111, 10), // UncompressedExt
                (0b1, 1),             // 0W + 1B (x=1)
                (0b0000_0010, 8),     // 0W + exit T=0 (next white)
                (0b1, 1),             // V0 -> b1=12
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 4. [0F, 00, 7F, 00]: uncomp stops at x=1 < ref[0]=4 and flips W->B (exit T=1)
        FlipScenario {
            name: "0F_00_7F_00",
            expected: [0x0F, 0x00, 0x7F, 0x00],
            row0_runs: &[4, 4, 8],
            row1_ops: &[
                (0b00_0000_1111, 10), // UncompressedExt
                (0b0_0000_0011, 9),   // 1W + exit T=1 (x=1, next black)
                (0b1, 1),             // V0 -> b1=8
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 5a. [3C, 3F, 0C, 3F]: uncomp advances past ref[0]=2 and flips W->B (exit T=1)
        FlipScenario {
            name: "3C_3F_0C_3F_w_to_b",
            expected: [0x3C, 0x3F, 0x0C, 0x3F],
            row0_runs: &[2, 4, 4, 6],
            row1_ops: &[
                (0b00_0000_1111, 10), // UncompressedExt
                (0b00_0000_0011, 12), // 4W + exit T=1 (x=4, next black)
                (0b1, 1),             // V0 -> b1=6
                (0b1, 1),             // V0 -> b1=10
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 5b. [3C, 3F, 0C, 3F]: Vr2 moves to x=4 (cur_color=B), uncomp flips B->W (exit T=0)
        FlipScenario {
            name: "3C_3F_0C_3F_b_to_w",
            expected: [0x3C, 0x3F, 0x0C, 0x3F],
            row0_runs: &[2, 4, 4, 6],
            row1_ops: &[
                (0b00_0011, 6),       // Vr2 -> a1=4, cur_color=B, ref_cursor=1 (6)
                (0b00_0000_1111, 10), // UncompressedExt
                (0b1, 1),             // 0W + 1B (x=5)
                (0b1, 1),             // 0W + 1B (x=6)
                (0b0000_0010, 8),     // exit T=0 (next white)
                (0b1, 1),             // V0 -> b1=10
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 6. [0F, F0, 7F, F0]: uncomp stops at x=1 < ref[0]=4 and flips W->B (exit T=1)
        FlipScenario {
            name: "0F_F0_7F_F0",
            expected: [0x0F, 0xF0, 0x7F, 0xF0],
            row0_runs: &[4, 8, 4],
            row1_ops: &[
                (0b00_0000_1111, 10), // UncompressedExt
                (0b0_0000_0011, 9),   // 1W + exit T=1 (x=1, next black)
                (0b1, 1),             // V0 -> b1=12
                (0b1, 1),             // V0 -> b1=16
            ],
        },
        // 7. Rewind case [0F, F0, 2F, F0]: Vl2 sets ref_cursor=1 (12) at x=2,
        //    then uncomp emits 1B + exit W at x=3 < ref[0]=4, forcing cursor rewind 1 -> 0!
        FlipScenario {
            name: "0F_F0_2F_F0_rewind",
            expected: [0x0F, 0xF0, 0x2F, 0xF0],
            row0_runs: &[4, 8, 4],
            row1_ops: &[
                (0b00_0010, 6),       // Vl2 -> a1=2, cur_color=B, ref_cursor=1 (12)
                (0b00_0000_1111, 10), // UncompressedExt
                (0b1, 1),             // 0W + 1B (x=3)
                (0b0000_0010, 8),     // exit T=0 (next white) -> rewinds ref_cursor to 0 (4)!
                (0b1, 1),             // V0 -> b1=4
                (0b1, 1),             // V0 -> b1=12
                (0b1, 1),             // V0 -> b1=16
            ],
        },
    ];

    for sc in &scenarios {
        // Build Fax4 stream (Row 0 via Horizontal mode, Row 1 via row1_ops).
        let mut f4 = BitBuilder::new();
        let mut r0 = sc.row0_runs;
        while r0.len() >= 2 {
            f4.push(0b001, 3);
            push_1d_runs_row(&mut f4, &r0[..2]);
            r0 = &r0[2..];
        }
        if !r0.is_empty() {
            f4.push(0b1, 1); // V0 to width=16
        }
        for &(val, len) in sc.row1_ops {
            f4.push(val, len);
        }
        let f4_msb = f4.finish();
        let f4_lsb = to_lsb_bytes(&f4_msb);
        for (fo, stream) in [(FillOrder::Msb2Lsb, &f4_msb), (FillOrder::Lsb2Msb, &f4_lsb)] {
            assert_all_decode_paths_equal(
                CcittScheme::Fax4,
                16,
                2,
                fo,
                Group3Options::NONE,
                Group4Options::UNCOMPRESSED,
                stream,
                &sc.expected,
            );
        }

        // Build Fax3 2D stream (Row 0 1D, Row 1 2D, Row 2 all-V0 to verify committed row1 transitions).
        let mut f3 = BitBuilder::new();
        f3.push(0x001, 12); // Row 0 EOL
        f3.push(1, 1); // 1D tag
        push_1d_runs_row(&mut f3, sc.row0_runs);
        f3.push(0x001, 12); // Row 1 EOL
        f3.push(0, 1); // 2D tag
        for &(val, len) in sc.row1_ops {
            f3.push(val, len);
        }
        // Row 2: pure V0s copying Row 1 (each interior transition plus the final width=16 sentinel).
        let row1_transitions = match sc.name {
            "F0_0F_80_0F" | "3C_3F_0C_3F_w_to_b" | "3C_3F_0C_3F_b_to_w" => 4,
            "0F_F0_2F_F0_rewind" => 5,
            _ => 3,
        };
        f3.push(0x001, 12); // Row 2 EOL
        f3.push(0, 1); // 2D tag
        for _ in 0..row1_transitions {
            f3.push(0b1, 1);
        }
        let f3_msb = f3.finish();
        let f3_lsb = to_lsb_bytes(&f3_msb);
        let mut expected_3 = Vec::with_capacity(6);
        expected_3.extend_from_slice(&sc.expected);
        expected_3.extend_from_slice(&sc.expected[2..4]);
        for (fo, stream) in [(FillOrder::Msb2Lsb, &f3_msb), (FillOrder::Lsb2Msb, &f3_lsb)] {
            assert_all_decode_paths_equal(
                CcittScheme::Fax3,
                16,
                3,
                fo,
                Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED),
                Group4Options::NONE,
                stream,
                &expected_3,
            );
        }
    }
}

#[test]
fn spec_s1t17_w3r2_002_decode_1d_paint_uncomp_toggle() {
    // 16x2 and 16x3 Fax3 (2DENCODING | UNCOMPRESSED):
    // Row 0 = 4W + uncompressed(1W, 1B, exit W) + 0W + 10B -> [0x07, 0xFF]
    // Rows 1.. = V0s -> [0x07, 0xFF] each (16x2 = 07ff07ff, 16x3 = 07ff07ff07ff).
    for rows in [2u32, 3u32] {
        let mut bb = BitBuilder::new();
        bb.push(0x001, 12); // Row 0 EOL
        bb.push(1, 1); // 1D tag
        bb.push(0b1011, 4); // 4W (x=4)
        bb.push(0b0000_0000_1111, 12); // UNCOMP_ESCAPE_1D_12
        bb.push(0b01, 2); // 1W + 1B (x=6)
        bb.push(0b0000_0010, 8); // exit W (T=0, x=6)
        bb.push(0b0011_0101, 8); // 0W
        bb.push(0b000_0100, 7); // 10B (x=16)

        for _ in 1..rows {
            bb.push(0x001, 12); // EOL
            bb.push(0, 1); // 2D tag
            bb.push(0b1, 1); // V0 -> b1=5
            bb.push(0b1, 1); // V0 -> b1=16
        }

        let stream_msb = bb.finish();
        let stream_lsb = to_lsb_bytes(&stream_msb);
        let expected: Vec<u8> = (0..rows).flat_map(|_| [0x07u8, 0xFFu8]).collect();
        for (fo, stream) in [
            (FillOrder::Msb2Lsb, &stream_msb),
            (FillOrder::Lsb2Msb, &stream_lsb),
        ] {
            assert_all_decode_paths_equal(
                CcittScheme::Fax3,
                16,
                rows,
                fo,
                Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED),
                Group4Options::NONE,
                stream,
                &expected,
            );
        }
    }
}

#[test]
fn s1_t17_w3a3_002_003_prefix_truncations_and_line_outcome_parity() {
    let img_16x4: [u8; 8] = [0xAA, 0x55, 0xFF, 0x00, 0x0F, 0xF0, 0x3C, 0xC3];

    // 1. Fax3 2D 16x4 ALL prefix truncations len=0..=25 (explicitly checking 18, 19, 22, 23, 24).
    let mut enc_f3_opts = CcittOptions::new(CcittScheme::Fax3, 16, 4);
    enc_f3_opts.group3_options = Group3Options::ENCODING_2D;
    let f3_stream = CcittEncoder::new(enc_f3_opts)
        .encode(&img_16x4)
        .expect("encode Fax3 2D 16x4");
    assert_eq!(f3_stream.len(), 25);

    let mut dec_f3_opts = enc_f3_opts;
    dec_f3_opts.tolerant_recovery = true;

    let expected_f3_ok = [
        false, false, false, false, false, false, false, false, false, false, false, true, true,
        false, false, false, false, true, true, true, true, false, false, true, false, true,
    ];
    for len in 0..=f3_stream.len() {
        let prefix = &f3_stream[..len];
        let mut fast_out = [0xAAu8; 8];
        let fast_res = CcittDecoder::new(dec_f3_opts).decode(prefix, &mut fast_out);
        let mut custom_out = [0xAAu8; 8];
        let custom_res = CcittDecoder::new(dec_f3_opts).decode_with_filler(
            prefix,
            &mut custom_out,
            default_fill_runs,
        );
        let mut capped_opts = dec_f3_opts;
        capped_opts.max_cumulated_mem_alloc = Some(4096);
        let mut capped_out = [0xAAu8; 8];
        let capped_res = CcittDecoder::new(capped_opts).decode(prefix, &mut capped_out);

        assert_eq!(
            fast_res.is_ok(),
            expected_f3_ok[len],
            "Fax3 2D len={len} fast_res={fast_res:?}"
        );
        assert_eq!(
            custom_res.is_ok(),
            expected_f3_ok[len],
            "Fax3 2D len={len} custom_res={custom_res:?}"
        );
        assert_eq!(
            capped_res.is_ok(),
            expected_f3_ok[len],
            "Fax3 2D len={len} capped_res={capped_res:?}"
        );
        if let (Ok(rf), Ok(rc), Ok(r_cap)) = (fast_res, custom_res, capped_res) {
            assert_eq!(rf, rc, "Fax3 2D report mismatch at len={len}");
            assert_eq!(rf, r_cap, "Fax3 2D capped report mismatch at len={len}");
            assert_eq!(fast_out, custom_out, "Fax3 2D pixels mismatch at len={len}");
            assert_eq!(
                fast_out, capped_out,
                "Fax3 2D capped pixels mismatch at len={len}"
            );
            let tiff_out = read_ccitt_via_tiff_file(
                CcittScheme::Fax3,
                16,
                4,
                FillOrder::Msb2Lsb,
                Some(Group3Options::ENCODING_2D),
                None,
                prefix,
            )
            .expect("TiffFile Fax3 2D prefix ok");
            assert_eq!(tiff_out, fast_out, "TiffFile Fax3 2D mismatch at len={len}");
        } else if len > 0 {
            // Note: StripByteCounts=0 represents a sparse zero strip in TIFF, so TiffFile codec
            // error checks apply to non-empty compressed strips (`len >= 1`).
            let tiff_err = read_ccitt_via_tiff_file(
                CcittScheme::Fax3,
                16,
                4,
                FillOrder::Msb2Lsb,
                Some(Group3Options::ENCODING_2D),
                None,
                prefix,
            );
            assert!(tiff_err.is_err(), "TiffFile Fax3 2D len={len} should fail");
        }
    }
    // Explicit assertions on 18, 19 (Row 2 1D Eof1d -> Ok), 22, 24 (Row 3 2D Eof2d -> Err), 23 (Row 3 H r2 Eof1d -> Ok).
    for ok_len in [18usize, 19, 23] {
        let mut out = [0u8; 8];
        let rep = CcittDecoder::new(dec_f3_opts)
            .decode(&f3_stream[..ok_len], &mut out)
            .unwrap_or_else(|e| panic!("expected Ok at len={ok_len}, got {e}"));
        assert_eq!(rep.bad_fax_lines, 0);
        assert_eq!(rep.clean_fax_data, CleanFaxData::Clean);
    }
    for err_len in [22usize, 24] {
        assert!(
            CcittDecoder::new(dec_f3_opts)
                .decode(&f3_stream[..err_len], &mut [0u8; 8])
                .is_err(),
            "expected Err at len={err_len}"
        );
        assert!(
            CcittDecoder::new(dec_f3_opts)
                .decode_with_filler(&f3_stream[..err_len], &mut [0u8; 8], default_fill_runs)
                .is_err(),
            "expected custom Err at len={err_len}"
        );
    }

    // 2. Fax4 16x4 ALL prefix truncations len=0..=24 (explicitly checking 1, 3, 4, 6, 7, 8).
    let enc_f4_opts = CcittOptions::new(CcittScheme::Fax4, 16, 4);
    let f4_stream = CcittEncoder::new(enc_f4_opts)
        .encode(&img_16x4)
        .expect("encode Fax4 16x4");
    assert_eq!(f4_stream.len(), 24);

    let mut dec_f4_opts = enc_f4_opts;
    dec_f4_opts.tolerant_recovery = true;

    let expected_f4_ok = [
        false, true, false, true, true, false, true, true, true, false, false, false, true, true,
        true, true, true, true, true, true, true, true, true, true, true,
    ];
    for len in 0..=f4_stream.len() {
        let prefix = &f4_stream[..len];
        let mut fast_out = [0xAAu8; 8];
        let fast_res = CcittDecoder::new(dec_f4_opts).decode(prefix, &mut fast_out);
        let mut custom_out = [0xAAu8; 8];
        let custom_res = CcittDecoder::new(dec_f4_opts).decode_with_filler(
            prefix,
            &mut custom_out,
            default_fill_runs,
        );
        let mut capped_opts = dec_f4_opts;
        capped_opts.max_cumulated_mem_alloc = Some(4096);
        let mut capped_out = [0xAAu8; 8];
        let capped_res = CcittDecoder::new(capped_opts).decode(prefix, &mut capped_out);

        assert_eq!(
            fast_res.is_ok(),
            expected_f4_ok[len],
            "Fax4 len={len} fast_res={fast_res:?}"
        );
        assert_eq!(
            custom_res.is_ok(),
            expected_f4_ok[len],
            "Fax4 len={len} custom_res={custom_res:?}"
        );
        assert_eq!(
            capped_res.is_ok(),
            expected_f4_ok[len],
            "Fax4 len={len} capped_res={capped_res:?}"
        );
        if let (Ok(rf), Ok(rc), Ok(r_cap)) = (fast_res, custom_res, capped_res) {
            assert_eq!(rf, rc, "Fax4 report mismatch at len={len}");
            assert_eq!(rf, r_cap, "Fax4 capped report mismatch at len={len}");
            assert_eq!(fast_out, custom_out, "Fax4 pixels mismatch at len={len}");
            assert_eq!(
                fast_out, capped_out,
                "Fax4 capped pixels mismatch at len={len}"
            );
            let tiff_out = read_ccitt_via_tiff_file(
                CcittScheme::Fax4,
                16,
                4,
                FillOrder::Msb2Lsb,
                None,
                Some(Group4Options::NONE),
                prefix,
            )
            .expect("TiffFile Fax4 prefix ok");
            assert_eq!(tiff_out, fast_out, "TiffFile Fax4 mismatch at len={len}");
        } else if len > 0 {
            let tiff_err = read_ccitt_via_tiff_file(
                CcittScheme::Fax4,
                16,
                4,
                FillOrder::Msb2Lsb,
                None,
                Some(Group4Options::NONE),
                prefix,
            );
            assert!(tiff_err.is_err(), "TiffFile Fax4 len={len} should fail");
        }
    }
    for ok_len in [1usize, 3, 4, 6, 7, 8] {
        let mut out = [0u8; 8];
        let rep = CcittDecoder::new(dec_f4_opts)
            .decode(&f4_stream[..ok_len], &mut out)
            .unwrap_or_else(|e| panic!("expected Fax4 Ok at len={ok_len}, got {e}"));
        assert_eq!(rep.bad_fax_lines, 0);
        assert_eq!(rep.clean_fax_data, CleanFaxData::Clean);
    }

    // 3. Fax4 [0x36, 0x00, 0x00]: Row 0 Horizontal r1=4W + invalid r2 -> BadLineHoriz!
    let b36 = [0x36u8, 0x00, 0x00];
    for rows in [1u32, 4u32] {
        let out_len = (rows as usize) * 2;
        let mut opts_tol = CcittOptions::new(CcittScheme::Fax4, 16, rows);
        opts_tol.tolerant_recovery = true;

        let mut fast_out = vec![0xAAu8; out_len];
        let fast_rep = CcittDecoder::new(opts_tol)
            .decode(&b36, &mut fast_out)
            .expect("Fax4 [36,00,00] fast tolerant");
        let mut custom_out = vec![0xAAu8; out_len];
        let custom_rep = CcittDecoder::new(opts_tol)
            .decode_with_filler(&b36, &mut custom_out, default_fill_runs)
            .expect("Fax4 [36,00,00] custom tolerant");

        assert_eq!(fast_rep.bad_fax_lines, 1);
        assert_eq!(fast_rep.consecutive_bad_fax_lines, 1);
        assert_eq!(fast_rep.clean_fax_data, CleanFaxData::Unclean);
        assert_eq!(fast_rep, custom_rep);
        assert_eq!(fast_out, vec![0u8; out_len]);
        assert_eq!(custom_out, fast_out);

        let tiff_out = read_ccitt_via_tiff_file(
            CcittScheme::Fax4,
            16,
            rows,
            FillOrder::Msb2Lsb,
            None,
            Some(Group4Options::NONE),
            &b36,
        )
        .expect("TiffFile Fax4 [36,00,00]");
        assert_eq!(tiff_out, fast_out);

        // Strict mode must reject [36, 00, 00].
        opts_tol.tolerant_recovery = false;
        assert!(
            CcittDecoder::new(opts_tol)
                .decode(&b36, &mut fast_out)
                .is_err()
        );
        assert!(
            CcittDecoder::new(opts_tol)
                .decode_with_filler(&b36, &mut custom_out, default_fill_runs)
                .is_err()
        );
    }

    // 4. Exhaustive LineOutcome coverage: row-0 non-Horizontal Eof2d/BadLine rejection vs
    //    row-0 Horizontal Eof1d/BadLineHoriz recovery in Fax4, plus row-1 BadLineHoriz/Eof1d/Eof2d
    //    and Uncompressed 2D Eof2d across both default-filler and custom-filler (MSB & LSB).
    let mut f4_tol = CcittOptions::new(CcittScheme::Fax4, 16, 2);
    f4_tol.tolerant_recovery = true;
    f4_tol.group4_options = Group4Options::UNCOMPRESSED;

    // Row-0 non-Horizontal Eof2d & BadLine must Err in both fast and custom paths.
    for (label, bad_row0) in [
        ("empty_eof2d", &[0u8; 0][..]),
        ("partial_mode_eof2d", &[0x04u8][..]),
        ("vl1_eof2d", &[0x40u8][..]),
        ("ext_badline", &[0x02u8, 0x00][..]),
        ("vr1_oob_badline", &[0x60u8][..]),
        ("uncomp_eof2d_avail0", &[0x03u8, 0xC0][..]),
        ("uncomp_eof2d_bits", &[0x03u8, 0xC1][..]),
        ("uncomp_badline", &[0x03u8, 0xC0, 0x00, 0x00][..]),
    ] {
        let mut out_f = [0xAAu8; 4];
        let mut out_c = [0xAAu8; 4];
        assert!(
            CcittDecoder::new(f4_tol)
                .decode(bad_row0, &mut out_f)
                .is_err(),
            "Fax4 row-0 {label} fast should fail"
        );
        assert!(
            CcittDecoder::new(f4_tol)
                .decode_with_filler(bad_row0, &mut out_c, default_fill_runs)
                .is_err(),
            "Fax4 row-0 {label} custom should fail"
        );
    }

    // Row-0 Horizontal partial black painted before BadLineHoriz (`V0`? Wait: start with `H(4B?)` or `H(0W, 4B)` + bad r1/r2):
    // 001 (H) + 00110101 (0W) + 011 (4B) -> completes H(0W,4B), then next H `001` + `000000000001` (BadLineHoriz on r1!):
    // bits: 001_00110101_011_001_000000000001 = 0x26, 0xAC, 0x80, 0x08
    let r0_partial_black_bad_h = [0x26u8, 0xAC, 0x80, 0x08];
    for fo in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
        let mut opts = f4_tol;
        opts.fill_order = fo;
        let stream = if fo == FillOrder::Lsb2Msb {
            to_lsb_bytes(&r0_partial_black_bad_h)
        } else {
            r0_partial_black_bad_h.to_vec()
        };
        let mut out_f = [0xAAu8; 4];
        let mut out_c = [0xAAu8; 4];
        let rf = CcittDecoder::new(opts).decode(&stream, &mut out_f).unwrap();
        let rc = CcittDecoder::new(opts)
            .decode_with_filler(&stream, &mut out_c, default_fill_runs)
            .unwrap();
        assert_eq!(rf, rc);
        assert_eq!(rf.bad_fax_lines, 1);
        assert_eq!(rf.clean_fax_data, CleanFaxData::Unclean);
        assert_eq!(out_f, [0xF0, 0x00, 0x00, 0x00]);
        assert_eq!(out_c, out_f);
    }

    // Row-1 BadLineHoriz & Eof2d & Eof1d in Fax4 (with row 0 = V0 `1` -> [0x80 | ...]):
    // Row 0 = `1` (V0), Row 1 = `001` (H) + `0111` (2W) + `000000000001` (BadLineHoriz on r2!):
    // bits: 1_001_0111_0000_0000_0001 = 0x97, 0x00, 0x10
    let f4_r1_bad_h = [0x97u8, 0x00, 0x10];
    let mut out_f = [0xAAu8; 4];
    let mut out_c = [0xAAu8; 4];
    let rf_bh = CcittDecoder::new(f4_tol)
        .decode(&f4_r1_bad_h, &mut out_f)
        .unwrap();
    let rc_bh = CcittDecoder::new(f4_tol)
        .decode_with_filler(&f4_r1_bad_h, &mut out_c, default_fill_runs)
        .unwrap();
    assert_eq!(rf_bh, rc_bh);
    assert_eq!(rf_bh.bad_fax_lines, 1);
    assert_eq!(rf_bh.clean_fax_data, CleanFaxData::Unclean);
    assert_eq!(out_f, [0u8; 4]);
    assert_eq!(out_c, [0u8; 4]);

    // Fax3 2D: row-0 1D Eof1d -> Err even under tolerant_recovery; row-1 BadLineHoriz -> Ok with bad_fax_lines=1;
    // row-1 2D UncompressedExt Eof2d -> Err under tolerant_recovery.
    let mut f3_tol = CcittOptions::new(CcittScheme::Fax3, 16, 2);
    f3_tol.group3_options = Group3Options::ENCODING_2D.union(Group3Options::UNCOMPRESSED);
    f3_tol.tolerant_recovery = true;

    // Row 0: EOL + 1(1D) + 0W + partial (Eof1d on row 0 in 2D) -> Err
    let f3_r0_eof1d = [0x00u8, 0x19, 0xA8];
    assert!(
        CcittDecoder::new(f3_tol)
            .decode(&f3_r0_eof1d, &mut [0u8; 4])
            .is_err()
    );
    assert!(
        CcittDecoder::new(f3_tol)
            .decode_with_filler(&f3_r0_eof1d, &mut [0u8; 4], default_fill_runs)
            .is_err()
    );

    // Row 0: EOL + 1(1D) + 16W (`101010`), Row 1: EOL + 0(2D) + UncompressedExt (`0000001111`) + 1 bit (`0`) -> Eof2d -> Err
    let mut bb_u_eof2d = BitBuilder::new();
    bb_u_eof2d.push(0x001, 12);
    bb_u_eof2d.push(1, 1);
    bb_u_eof2d.push(0b10_1010, 6); // 16W
    bb_u_eof2d.push(0x001, 12);
    bb_u_eof2d.push(0, 1);
    bb_u_eof2d.push(0b00_0000_1111, 10);
    bb_u_eof2d.push(0, 1);
    let f3_r1_u_eof2d = bb_u_eof2d.finish();
    assert!(
        CcittDecoder::new(f3_tol)
            .decode(&f3_r1_u_eof2d, &mut [0u8; 4])
            .is_err()
    );
    assert!(
        CcittDecoder::new(f3_tol)
            .decode_with_filler(&f3_r1_u_eof2d, &mut [0u8; 4], default_fill_runs)
            .is_err()
    );

    // Row 0: EOL + 1(1D) + 16W, Row 1: EOL + 0(2D) + H(4W, bad_black_code) -> BadLineHoriz -> Ok, bad_fax_lines=1!
    let mut bb_f3_bh = BitBuilder::new();
    bb_f3_bh.push(0x001, 12);
    bb_f3_bh.push(1, 1);
    bb_f3_bh.push(0b10_1010, 6);
    bb_f3_bh.push(0x001, 12);
    bb_f3_bh.push(0, 1);
    bb_f3_bh.push(0b001, 3); // H
    bb_f3_bh.push(0b1011, 4); // 4W
    bb_f3_bh.push(0x001, 12); // EOL inside r2 -> BadLineHoriz
    let f3_r1_bh = bb_f3_bh.finish();
    let mut f3_bh_f = [0xAAu8; 4];
    let mut f3_bh_c = [0xAAu8; 4];
    let r_f3_bh_f = CcittDecoder::new(f3_tol)
        .decode(&f3_r1_bh, &mut f3_bh_f)
        .expect("Fax3 row-1 BadLineHoriz fast");
    let r_f3_bh_c = CcittDecoder::new(f3_tol)
        .decode_with_filler(&f3_r1_bh, &mut f3_bh_c, default_fill_runs)
        .expect("Fax3 row-1 BadLineHoriz custom");
    assert_eq!(r_f3_bh_f, r_f3_bh_c);
    assert_eq!(r_f3_bh_f.bad_fax_lines, 1);
    assert_eq!(r_f3_bh_f.clean_fax_data, CleanFaxData::Unclean);
    assert_eq!(f3_bh_f, [0u8; 4]);
    assert_eq!(f3_bh_c, [0u8; 4]);
}

#[test]
fn uncompressed_1d_and_midcode_eof_custom_and_fast_parity() {
    use libtiff_core::codecs::ccitt::{FaxMode, default_fill_runs};

    // Exercise 1D uncompressed segment BadLine and Eof1d through both fast and custom paths.
    // Stream bits (MSB): 0W(00110101) + 2B(11) + 1D_UNCOMP_ESC(000000001111) + 10-bit tail `0000000001`.
    // Zero-padded to 12 bits, `000000000100` decodes to an 11-bit exit codeword (`sym.bits > avail`),
    // exercising `sym.bits > avail` inside `decode_uncompressed_into` / `decode_uncompressed_segment`
    // and the non-Ok return from `decode_1d_line`.
    let f3_mid_eof = [0x35u8, 0xC0, 0x3C, 0x01];
    let mut opts_f3 = CcittOptions::new(CcittScheme::Fax3, 32, 1);
    opts_f3.group3_options = Group3Options::UNCOMPRESSED;
    opts_f3.fax_mode = FaxMode::NOEOL;
    for tol in [false, true] {
        opts_f3.tolerant_recovery = tol;
        let mut fast_out = vec![0xCCu8; 4];
        let mut custom_out = vec![0xCCu8; 4];
        let fast_res = CcittDecoder::new(opts_f3).decode(&f3_mid_eof, &mut fast_out);
        let custom_res = CcittDecoder::new(opts_f3).decode_with_filler(
            &f3_mid_eof,
            &mut custom_out,
            default_fill_runs,
        );
        assert_eq!(fast_res.is_ok(), custom_res.is_ok(), "tol={tol}");
        if tol {
            let r_fast = fast_res.expect("Fax3 1D mid-uncomp EOF recovers with tol=true");
            let r_custom =
                custom_res.expect("Fax3 1D custom mid-uncomp EOF recovers with tol=true");
            assert_eq!(r_fast, r_custom);
            assert_eq!(fast_out, custom_out);
        } else {
            assert!(fast_res.is_err());
            assert!(custom_res.is_err());
        }
    }

    // Exercise 1D uncompressed BadLine on custom filler path as well:
    // EOL(000000000001) + 1D_UNCOMP_ESC(000000001111) + 12 invalid zero bits (000000000000).
    let f3_bad_uncomp = [0x00u8, 0x10, 0x0F, 0x00, 0x00];
    let mut opts_f3_bad = CcittOptions::new(CcittScheme::Fax3, 16, 1);
    opts_f3_bad.group3_options = Group3Options::UNCOMPRESSED;
    opts_f3_bad.tolerant_recovery = true;
    let mut fast_bad = [0xAAu8; 2];
    let mut custom_bad = [0xAAu8; 2];
    let rep_fast = CcittDecoder::new(opts_f3_bad)
        .decode(&f3_bad_uncomp, &mut fast_bad)
        .expect("Fax3 1D bad uncomp recovers cleanly when tol=true");
    let rep_custom = CcittDecoder::new(opts_f3_bad)
        .decode_with_filler(&f3_bad_uncomp, &mut custom_bad, default_fill_runs)
        .expect("Fax3 1D custom bad uncomp recovers cleanly when tol=true");
    assert_eq!(rep_fast, rep_custom);
    assert_eq!(rep_fast.bad_fax_lines, 1);
    assert_eq!(fast_bad, custom_bad);

    // Exercise 2D Fax4 mid-exit truncated uncompressed (`sym.bits > avail`):
    // 4x V0 (rows 0..3: `1111`) + 2D_UNCOMP_ESC (`0000001111`) + 10-bit tail `0000000001` (sym.bits=11 > avail=10).
    let f4_mid_eof = [0xF0u8, 0x3Cu8, 0x01u8];
    let mut opts_f4 = CcittOptions::new(CcittScheme::Fax4, 16, 5);
    opts_f4.group4_options = Group4Options::UNCOMPRESSED;
    for tol in [false, true] {
        opts_f4.tolerant_recovery = tol;
        let mut fast_out = vec![0xAAu8; 10];
        let mut custom_out = vec![0xAAu8; 10];
        let fast_res = CcittDecoder::new(opts_f4).decode(&f4_mid_eof, &mut fast_out);
        let custom_res = CcittDecoder::new(opts_f4).decode_with_filler(
            &f4_mid_eof,
            &mut custom_out,
            default_fill_runs,
        );
        assert_eq!(fast_res.is_ok(), custom_res.is_ok(), "Fax4 tol={tol}");
        if tol {
            let r_fast = fast_res.expect("Fax4 row-4 Eof2d recovers with tol=true");
            let r_custom = custom_res.expect("Fax4 custom row-4 Eof2d recovers with tol=true");
            assert_eq!(r_fast, r_custom);
            assert_eq!(fast_out, custom_out);
        } else {
            assert!(fast_res.is_err());
            assert!(custom_res.is_err());
        }
    }
}
