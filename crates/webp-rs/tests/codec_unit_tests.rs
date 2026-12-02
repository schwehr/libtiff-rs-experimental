// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit, error-path, and spec-edge-case tests for `webp-rs`.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use webp_rs::bool_coder::{Vp8BitReader, Vp8BitWriter};
use webp_rs::riff::{
    ALPH_FOURCC, ANIM_FOURCC, ANMF_FOURCC, ImagePayload, MuxOptions, RIFF_FOURCC, VP8_FOURCC,
    VP8L_FOURCC, VP8X_FOURCC, WEBP_FOURCC, demux_webp, mux_vp8, mux_vp8l,
};
use webp_rs::sharpyuv::{
    SharpYuvConfig, Yuv420Frame, YuvMatrix, rgb_to_yuv420_fast, rgb_to_yuv420_sharp,
    rgba_to_yuv420_sharp, yuv420_to_rgb, yuv420_to_rgba,
};
use webp_rs::vp8::{
    AlphaFilter, Vp8EncodeConfig, decode_alph, decode_vp8_rgb, decode_vp8_yuv, encode_alph,
    encode_vp8_rgb, encode_vp8_yuv, parse_vp8_header,
};
use webp_rs::vp8l::{
    Vp8lEncodeConfig, decode_vp8l_argb, decode_vp8l_rgb, decode_vp8l_rgba, encode_vp8l_argb,
    encode_vp8l_rgb, encode_vp8l_rgba, parse_vp8l_header,
};
use webp_rs::{
    DecodeOptions, EncodeOptions, PixelFormat, WebpError, WebpFormat, decode_rgb, decode_rgba,
    decode_with_options, encode_lossless_rgb, encode_lossy_rgba, encode_with_options, probe_info,
};

struct LsbBitPacker {
    bytes: Vec<u8>,
    buf: u64,
    bits: u8,
}

impl LsbBitPacker {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    fn push(&mut self, val: u32, n: u8) {
        self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.buf & 0xFF) as u8);
        }
        self.bytes
    }
}

fn make_chunk(fourcc: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + 1);
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if !payload.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

fn wrap_riff(chunks: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + chunks.len());
    out.extend_from_slice(&RIFF_FOURCC);
    out.extend_from_slice(&((4 + chunks.len()) as u32).to_le_bytes());
    out.extend_from_slice(&WEBP_FOURCC);
    out.extend_from_slice(chunks);
    out
}

#[test]
fn test_error_display_and_traits() {
    let variants = [
        WebpError::InvalidInput("a"),
        WebpError::InvalidContainer("b"),
        WebpError::InvalidBitstream("c"),
        WebpError::UnsupportedFeature("d"),
        WebpError::AllocationLimitExceeded("e"),
    ];
    for err in variants {
        let msg = format!("{err}");
        assert!(!msg.is_empty());
        let cloned = err;
        assert_eq!(cloned, err);
        assert!(!format!("{err:?}").is_empty());
        let std_err: &dyn std::error::Error = &err;
        assert!(std_err.source().is_none());
    }
}

#[test]
fn test_bool_coder_roundtrip_and_errors() {
    assert!(matches!(
        Vp8BitReader::new(&[]),
        Err(WebpError::InvalidBitstream(_))
    ));

    // 1-byte partition edge case + EOF overrun
    let mut r1 = Vp8BitReader::new(&[0x80]).unwrap();
    assert_eq!(r1.read_bit(128), 1);
    assert!(r1.check_eof().is_ok());
    for _ in 0..40 {
        let _ = r1.read_bit(128);
    }
    assert!(r1.is_eof());
    assert!(matches!(
        r1.check_eof(),
        Err(WebpError::InvalidBitstream(_))
    ));

    // Carry propagation test: encode many 1s at low probability then flips
    let mut writer = Vp8BitWriter::default();
    let mut seq = Vec::new();
    for i in 0..300u32 {
        let prob = ((i * 37 + 13) % 253 + 1) as u8;
        let bit = if i < 80 { 1 } else { ((i * 7) & 1) as u8 };
        seq.push((bit, prob));
        writer.write_bit(bit, prob);
    }
    writer.write_flag(true);
    writer.write_flag(false);
    writer.write_literal(0x2A, 6);
    writer.write_signed(-19, 6);
    writer.write_signed(19, 6);
    writer.write_signed(0, 4);
    let tree: [i8; 6] = [0, 2, -1, 4, -2, -3];
    let probs = [120u8, 130, 140];
    for sym in 0..4u8 {
        writer.write_tree(&tree, &probs, sym).unwrap();
    }

    let bytes = writer.finish();
    assert_eq!(bytes.last().copied(), Some(0));
    let mut reader = Vp8BitReader::new(&bytes).unwrap();
    for (bit, prob) in seq {
        assert_eq!(reader.read_bit(prob), bit);
    }
    assert!(reader.read_flag());
    assert!(!reader.read_flag());
    assert_eq!(reader.read_literal(6), 0x2A);
    assert_eq!(reader.read_signed(6), -19);
    assert_eq!(reader.read_signed(6), 19);
    assert_eq!(reader.read_signed(4), 0);
    for sym in 0..4u8 {
        assert_eq!(reader.read_tree(&tree, &probs).unwrap(), sym);
    }
    assert!(reader.check_eof().is_ok());
}

#[test]
fn test_riff_mux_demux_metadata_and_malformed_containers() {
    let vp8_dummy = [1u8, 2, 3];
    let vp8l_dummy = [0x2Fu8, 0, 0, 0, 0];
    let alph_dummy = [0u8, 255];
    let meta = MuxOptions {
        iccp: Some(&[1, 2, 3]),
        exif: Some(&[4, 5]),
        xmp: Some(&[6, 7, 8, 9, 10]),
    };

    let muxed_lossy = mux_vp8(&vp8_dummy, Some(&alph_dummy), 2, 1, &meta).unwrap();
    let demuxed = demux_webp(&muxed_lossy).unwrap();
    assert!(demuxed.vp8x.is_some());
    assert_eq!(demuxed.iccp, meta.iccp);
    assert_eq!(demuxed.exif, meta.exif);
    assert_eq!(demuxed.xmp, meta.xmp);
    assert_eq!(
        demuxed.payload,
        ImagePayload::Lossy {
            vp8: &vp8_dummy,
            alph: Some(&alph_dummy)
        }
    );

    let muxed_ll = mux_vp8l(&vp8l_dummy, 1, 1, true, &meta).unwrap();
    let demuxed_ll = demux_webp(&muxed_ll).unwrap();
    assert!(demuxed_ll.vp8x.is_some());
    assert_eq!(
        demuxed_ll.payload,
        ImagePayload::Lossless { vp8l: &vp8l_dummy }
    );

    // Unknown metadata chunk skipped cleanly inside VP8X container
    let mut vp8x_payload = [0u8; 10];
    vp8x_payload[0] = 0x3C;
    let mut ext_chunks = make_chunk(VP8X_FOURCC, &vp8x_payload);
    ext_chunks.extend_from_slice(&make_chunk(*b"UNK ", &[9, 8, 7]));
    ext_chunks.extend_from_slice(&make_chunk(VP8L_FOURCC, &vp8l_dummy));
    let ext_webp = wrap_riff(&ext_chunks);
    assert!(demux_webp(&ext_webp).is_ok());

    // Malformed RIFF containers
    assert!(demux_webp(b"RIFF").is_err());
    assert!(demux_webp(b"XXXX\x04\x00\x00\x00WEBP").is_err());
    assert!(demux_webp(b"RIFF\x04\x00\x00\x00XXXX").is_err());
    assert!(demux_webp(b"RIFF\x02\x00\x00\x00WEBP").is_err());
    assert!(demux_webp(b"RIFF\xFF\x00\x00\x00WEBP").is_err());
    assert!(demux_webp(&wrap_riff(b"ABCD")).is_err()); // truncated chunk hdr
    assert!(demux_webp(&wrap_riff(b"VP8 \x10\x00\x00\x00123")).is_err()); // payload extends past end
    assert!(demux_webp(&wrap_riff(&[])).is_err()); // no image payload

    // Unpadded odd final chunk is accepted (matching RIFF/libwebp), while truncated RIFF size
    // or non-final unpadded odd chunk still fails.
    let mut no_pad = Vec::from(*b"RIFF\x0F\x00\x00\x00WEBPVP8 \x03\x00\x00\x00abc");
    assert!(demux_webp(&no_pad).is_ok());
    no_pad[4] = 0xFF;
    assert!(demux_webp(&no_pad).is_err());
    let mut non_final_odd =
        Vec::from(*b"RIFF\x1B\x00\x00\x00WEBPJUNK\x03\x00\x00\x00abcVP8 \x04\x00\x00\x001234");
    let nf_len = (non_final_odd.len() - 8) as u32;
    non_final_odd[4..8].copy_from_slice(&nf_len.to_le_bytes());
    assert!(demux_webp(&non_final_odd).is_err());

    // Invalid VP8X variants
    assert!(demux_webp(&wrap_riff(&make_chunk(VP8X_FOURCC, &[0; 9]))).is_err());
    let mut huge_vp8x = [0xFFu8; 10];
    huge_vp8x[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert!(demux_webp(&wrap_riff(&make_chunk(VP8X_FOURCC, &huge_vp8x))).is_err());
    let mut anim_vp8x = [0u8; 10];
    anim_vp8x[0] = 0x02;
    assert!(matches!(
        demux_webp(&wrap_riff(&make_chunk(VP8X_FOURCC, &anim_vp8x))),
        Err(WebpError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        demux_webp(&wrap_riff(&make_chunk(ANIM_FOURCC, &[0; 6]))),
        Err(WebpError::UnsupportedFeature(_))
    ));
    assert!(matches!(
        demux_webp(&wrap_riff(&make_chunk(ANMF_FOURCC, &[0; 16]))),
        Err(WebpError::UnsupportedFeature(_))
    ));

    // Ordering & duplicate checks
    let vp8_c = make_chunk(VP8_FOURCC, &vp8_dummy);
    let vp8l_c = make_chunk(VP8L_FOURCC, &vp8l_dummy);
    let vp8x_c = make_chunk(VP8X_FOURCC, &[0; 10]);
    let alph_c = make_chunk(ALPH_FOURCC, &alph_dummy);
    assert!(demux_webp(&wrap_riff(&[vp8_c.clone(), vp8x_c.clone()].concat())).is_err());
    assert!(demux_webp(&wrap_riff(&[alph_c.clone(), vp8_c.clone()].concat())).is_err());
    assert!(
        demux_webp(&wrap_riff(
            &[
                vp8x_c.clone(),
                alph_c.clone(),
                alph_c.clone(),
                vp8_c.clone()
            ]
            .concat()
        ))
        .is_err()
    );
    assert!(
        demux_webp(&wrap_riff(
            &[vp8x_c.clone(), alph_c, vp8l_c.clone()].concat()
        ))
        .is_err()
    );
    assert!(demux_webp(&wrap_riff(&[vp8_c.clone(), vp8_c].concat())).is_err());
    assert!(demux_webp(&wrap_riff(&[vp8l_c.clone(), vp8l_c].concat())).is_err());
    assert!(demux_webp(&wrap_riff(&make_chunk(*b"META", &[1, 2]))).is_err());

    // Invalid mux dimensions
    assert!(
        mux_vp8(
            &vp8_dummy,
            None,
            0,
            1,
            &MuxOptions {
                iccp: Some(&[1]),
                ..MuxOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        mux_vp8l(
            &vp8l_dummy,
            1,
            16_777_217,
            false,
            &MuxOptions {
                exif: Some(&[1]),
                ..MuxOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn test_sharpyuv_matrices_and_error_paths() {
    let rgb = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    for matrix in [
        YuvMatrix::WEBP,
        YuvMatrix::BT601_LIMITED,
        YuvMatrix::BT601_FULL,
        YuvMatrix::BT709_LIMITED,
        YuvMatrix::BT709_FULL,
    ] {
        let cfg = SharpYuvConfig {
            iterations: 3,
            perceptual_luma: false,
            matrix,
        };
        let yuv = rgb_to_yuv420_sharp(&rgb, 2, 2, 6, &cfg).unwrap();
        let rec = yuv420_to_rgb(&yuv, false).unwrap();
        assert_eq!(rec.len(), 12);
    }

    // 1x1 and iterations=0 fast path
    let yuv1 = rgb_to_yuv420_sharp(&[10, 20, 30], 1, 1, 3, &SharpYuvConfig::default()).unwrap();
    let rgba1 = yuv420_to_rgba(&yuv1, Some(&[200]), true).unwrap();
    assert_eq!(rgba1.len(), 4);
    assert_eq!(rgba1[3], 200);
    let yuv0 = rgb_to_yuv420_sharp(
        &rgb,
        2,
        2,
        6,
        &SharpYuvConfig {
            iterations: 0,
            ..SharpYuvConfig::default()
        },
    )
    .unwrap();
    assert_eq!(yuv0, rgb_to_yuv420_fast(&rgb, 2, 2, 6).unwrap());

    // Validation errors
    assert!(Yuv420Frame::new(0, 4).is_err());
    assert!(Yuv420Frame::new(16_385, 4).is_err());
    assert!(rgb_to_yuv420_fast(&rgb, 0, 2, 6).is_err());
    assert!(rgb_to_yuv420_fast(&rgb, 2, 2, 3).is_err());
    assert!(rgb_to_yuv420_fast(&rgb[..6], 2, 2, 6).is_err());
    assert!(rgba_to_yuv420_sharp(&[0; 15], 2, 2, 8, &SharpYuvConfig::default()).is_err());

    let mut bad_yuv = yuv1.clone();
    bad_yuv.width = 0;
    assert!(yuv420_to_rgb(&bad_yuv, true).is_err());
    let mut bad_stride = yuv1.clone();
    bad_stride.y_stride = 0;
    assert!(yuv420_to_rgb(&bad_stride, true).is_err());
    let mut bad_buf = yuv1.clone();
    bad_buf.u.clear();
    assert!(yuv420_to_rgb(&bad_buf, true).is_err());
    assert!(yuv420_to_rgba(&yuv1, Some(&[]), false).is_err());
}

#[test]
fn test_alph_all_filters_and_errors() {
    let (w, h) = (17u32, 11u32);
    let alpha: Vec<u8> = (0..(w * h) as usize)
        .map(|i| ((i * 19 + 5) & 0xFF) as u8)
        .collect();
    for filter in [
        AlphaFilter::None,
        AlphaFilter::Horizontal,
        AlphaFilter::Vertical,
        AlphaFilter::Gradient,
    ] {
        for use_vp8l in [false, true] {
            let chunk = encode_alph(&alpha, w, h, filter, use_vp8l).unwrap();
            let dec = decode_alph(&chunk, w, h).unwrap();
            assert_eq!(dec, alpha, "ALPH mismatch for {filter:?} vp8l={use_vp8l}");
        }
    }

    assert!(decode_alph(&[], w, h).is_err());
    assert!(decode_alph(&[0], 0, h).is_err());
    assert!(decode_alph(&[0x40, 0], 1, 1).is_err()); // reserved != 0
    assert!(decode_alph(&[0x02, 0], 1, 1).is_err()); // compression == 2
    assert!(decode_alph(&[0x00, 1, 2], 1, 1).is_err()); // raw length mismatch
    assert!(encode_alph(&[0], 0, 1, AlphaFilter::None, false).is_err());
    assert!(encode_alph(&[0, 1], 1, 1, AlphaFilter::None, false).is_err());

    // VP8L ALPH dimension mismatch
    let vp8l_2x2 =
        encode_vp8l_argb(&[0xFF00_0000; 4], 2, 2, false, &Vp8lEncodeConfig::default()).unwrap();
    let mut bad_alph = vec![0x01u8];
    bad_alph.extend_from_slice(&vp8l_2x2);
    assert!(decode_alph(&bad_alph, 1, 1).is_err());
}

#[test]
fn test_vp8_header_edge_cases_and_malformed_bitstreams() {
    // Valid encode/decode edge cases: q=0, q=100, fast YUV, no loop filter, bypass loop filter
    let rgb: Vec<u8> = (0..32 * 32 * 3).map(|i| ((i * 29) & 0xFF) as u8).collect();
    for q in [0.0f32, 50.0, 100.0] {
        let vp8 = encode_vp8_rgb(
            &rgb,
            32,
            32,
            96,
            &Vp8EncodeConfig {
                quality: q,
                use_sharp_yuv: q > 10.0,
                use_loop_filter: q < 90.0,
            },
        )
        .unwrap();
        let hdr = parse_vp8_header(&vp8).unwrap();
        assert_eq!((hdr.width, hdr.height, hdr.show_frame), (32, 32, true));
        let (_, _, dec_lf) = decode_vp8_rgb(&vp8, false, true).unwrap();
        let (_, _, dec_nolf) = decode_vp8_rgb(&vp8, true, false).unwrap();
        assert_eq!(dec_lf.len(), rgb.len());
        assert_eq!(dec_nolf.len(), rgb.len());
    }

    // Flat solid image triggers `skip = true` macroblocks & loop filter skipping
    let flat_yuv = Yuv420Frame::new(32, 32).unwrap();
    let flat_vp8 = encode_vp8_yuv(&flat_yuv, &Vp8EncodeConfig::default()).unwrap();
    let dec_flat = decode_vp8_yuv(&flat_vp8, false).unwrap();
    assert_eq!(dec_flat.width, 32);

    // Synthesize a VP8 stream exercising segmentation, simple loop filter, lf_deltas, and 2 DCT partitions
    let mut p0 = Vp8BitWriter::new();
    p0.write_bit(0, 128); // color_space
    p0.write_bit(0, 128); // clamping
    p0.write_bit(1, 128); // segmentation enabled
    p0.write_bit(1, 128); // update_mb_seg_map
    p0.write_bit(1, 128); // update_seg_data
    p0.write_bit(0, 128); // delta mode
    for i in 0..4 {
        p0.write_bit(u8::from(i == 0), 128);
        if i == 0 {
            p0.write_signed(-2, 7);
        }
    }
    for i in 0..4 {
        p0.write_bit(u8::from(i == 0), 128);
        if i == 0 {
            p0.write_signed(2, 6);
        }
    }
    for _ in 0..3 {
        p0.write_bit(1, 128);
        p0.write_literal(128, 8);
    }
    p0.write_bit(1, 128); // simple loop filter!
    p0.write_literal(20, 6); // lf_level
    p0.write_literal(5, 3); // sharpness > 4
    p0.write_bit(1, 128); // mode_ref_lf_delta_enabled
    p0.write_bit(1, 128); // update
    p0.write_bit(1, 128);
    p0.write_signed(1, 6);
    for _ in 0..3 {
        p0.write_bit(0, 128);
    }
    p0.write_bit(1, 128);
    p0.write_signed(1, 6);
    for _ in 0..3 {
        p0.write_bit(0, 128);
    }
    p0.write_literal(1, 2); // log2_parts = 1 -> 2 DCT partitions!
    p0.write_literal(10, 7); // qindex
    for _ in 0..6 {
        p0.write_bit(0, 128);
    }
    for _ in 0..1056 {
        p0.write_bit(0, 255); // no coeff updates
    }
    p0.write_flag(false); // mb_no_skip_coeff = false
    // 2x2 macroblocks (32x32): MB0 B_PRED (all 10 modes!), MB1 V_PRED, MB2 H_PRED, MB3 TM_PRED
    // Seg ids + modes:
    for mb in 0..4 {
        p0.write_literal(mb as u32, 2); // seg_id in tree [128,128,128] roughly: let's write 00 -> seg 0
    }
    // Wait: let's write proper tree symbols for seg 0 (2 bits 0,0 -> wait SEGMENT_TREE: [2,4, 0,-1, -2,-3]) -> 0,0 = seg 0!
    // Rebuild cleanly with write_tree:
    let mut p0_clean = Vp8BitWriter::new();
    p0_clean.write_bit(0, 128);
    p0_clean.write_bit(0, 128);
    p0_clean.write_bit(1, 128); // seg enabled
    p0_clean.write_bit(1, 128); // update map
    p0_clean.write_bit(1, 128); // update data
    p0_clean.write_bit(1, 128); // abs mode!
    p0_clean.write_bit(1, 128);
    p0_clean.write_signed(12, 7);
    for _ in 0..3 {
        p0_clean.write_bit(0, 128);
    }
    p0_clean.write_bit(1, 128);
    p0_clean.write_signed(18, 6);
    for _ in 0..3 {
        p0_clean.write_bit(0, 128);
    }
    for _ in 0..3 {
        p0_clean.write_bit(0, 128);
    }
    p0_clean.write_bit(1, 128); // simple filter
    p0_clean.write_literal(18, 6);
    p0_clean.write_literal(5, 3);
    p0_clean.write_bit(1, 128);
    p0_clean.write_bit(1, 128);
    p0_clean.write_bit(1, 128);
    p0_clean.write_signed(1, 6);
    for _ in 0..7 {
        p0_clean.write_bit(0, 128);
    }
    p0_clean.write_literal(1, 2); // 2 DCT partitions
    p0_clean.write_literal(15, 7);
    for _ in 0..5 {
        p0_clean.write_bit(1, 128);
        p0_clean.write_signed(1, 4);
    }
    p0_clean.write_bit(0, 128); // refresh_entropy
    for _ in 0..1056 {
        p0_clean.write_bit(0, 255);
    }
    p0_clean.write_flag(false);
    // 4 MBs (32x32): write seg_id=0 (0,0), y_mode=4 (B_PRED: bit 0!) with 10 submodes cycling, uv=0 (bit 0)
    for mb in 0..4 {
        p0_clean.write_bit(0, 255);
        p0_clean.write_bit(0, 255);
        p0_clean.write_bit(0, 145); // B_PRED
        for b in 0..16 {
            // B_DC_PRED = 0 (first bit 0) vs B_HU_PRED etc: write 1s/0s via BMODE_TREE
            let bm = ((mb * 16 + b) % 10) as u8;
            // For bm=0 write 0, else write path in BMODE_TREE
            let btree: [i8; 18] = [
                0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -4, -5, -6, 14, -7, 16, -8, -9,
            ];
            p0_clean.write_tree(&btree, &[128; 9], bm).unwrap();
            let _ = bm;
        }
        p0_clean.write_bit(0, 142); // UV DC_PRED
    }
    // Note: in `p0_clean` we used `[128; 9]` for BMODE_TREE instead of KF_BMODE_PROBS, so decoder would read wrong probs unless it matches;
    // Wait: let's just write `bm = 0` (B_DC_PRED) using `KF_BMODE_PROBS[0][0][0] = 231`! Actually B_DC_PRED is 1 bit `0` in any context!
    // Even better: encode all-zero DCT partitions of EOBs!
    let mut p0_real = Vp8BitWriter::new();
    p0_real.write_bit(0, 128);
    p0_real.write_bit(0, 128);
    p0_real.write_bit(1, 128);
    p0_real.write_bit(1, 128);
    p0_real.write_bit(1, 128);
    p0_real.write_bit(1, 128); // abs
    p0_real.write_bit(1, 128);
    p0_real.write_signed(12, 7);
    for _ in 0..3 {
        p0_real.write_bit(0, 128);
    }
    p0_real.write_bit(1, 128);
    p0_real.write_signed(18, 6);
    for _ in 0..6 {
        p0_real.write_bit(0, 128);
    }
    p0_real.write_bit(1, 128); // simple filter
    p0_real.write_literal(20, 6);
    p0_real.write_literal(5, 3);
    p0_real.write_bit(1, 128); // lf_delta
    p0_real.write_bit(1, 128);
    p0_real.write_bit(1, 128);
    p0_real.write_signed(2, 6);
    for _ in 0..7 {
        p0_real.write_bit(0, 128);
    }
    p0_real.write_literal(1, 2); // 2 DCT partitions
    p0_real.write_literal(15, 7);
    for _ in 0..5 {
        p0_real.write_bit(1, 128);
        p0_real.write_signed(1, 4);
    }
    p0_real.write_bit(0, 128);
    for _ in 0..1056 {
        p0_real.write_bit(0, 255);
    }
    p0_real.write_flag(false);
    for _ in 0..4 {
        p0_real.write_bit(0, 255); // seg_id 0
        p0_real.write_bit(0, 255);
        p0_real.write_bit(0, 145); // B_PRED
        for _ in 0..16 {
            p0_real.write_bit(0, 231); // B_DC_PRED (all 0 -> B_DC_PRED)
        }
        p0_real.write_bit(0, 142); // UV DC_PRED
    }
    p0_real.write_literal(0, 32);
    let p0_b = p0_real.finish();
    let mut part1 = Vp8BitWriter::new();
    let mut part2 = Vp8BitWriter::new();
    for _ in 0..48 {
        part1.write_bit(0, 128);
        part2.write_bit(0, 128);
    }
    let d1 = part1.finish();
    let d2 = part2.finish();
    let tag = (1u32 << 4) | ((p0_b.len() as u32) << 5);
    let mut syn_vp8 = Vec::new();
    syn_vp8.extend_from_slice(&tag.to_le_bytes()[0..3]);
    syn_vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    syn_vp8.extend_from_slice(&32u16.to_le_bytes());
    syn_vp8.extend_from_slice(&32u16.to_le_bytes());
    syn_vp8.extend_from_slice(&p0_b);
    syn_vp8.extend_from_slice(&d1.len().to_le_bytes()[0..3]);
    syn_vp8.extend_from_slice(&d1);
    syn_vp8.extend_from_slice(&d2);
    let syn_yuv = decode_vp8_yuv(&syn_vp8, false).unwrap();
    assert_eq!((syn_yuv.width, syn_yuv.height), (32, 32));

    // Malformed VP8 inputs
    assert!(parse_vp8_header(&[0; 9]).is_err());
    assert!(matches!(
        parse_vp8_header(&[1, 0, 0, 0x9D, 0x01, 0x2A, 1, 0, 1, 0]),
        Err(WebpError::UnsupportedFeature(_))
    ));
    assert!(parse_vp8_header(&[0, 0, 0, 0x00, 0x01, 0x2A, 1, 0, 1, 0]).is_err());
    assert!(parse_vp8_header(&[0, 0, 0, 0x9D, 0x01, 0x2A, 0, 0, 1, 0]).is_err());
    assert!(parse_vp8_header(&[0xE0, 0, 0, 0x9D, 0x01, 0x2A, 1, 0, 1, 0]).is_err()); // first_part overflow

    // Non-zero color_space bit (color_space = 1) is accepted per RFC 6386 / libwebp.
    let mut p0_cs1 = Vp8BitWriter::new();
    p0_cs1.write_bit(1, 128); // color_space = 1
    p0_cs1.write_bit(0, 128); // clamping_type = 0
    p0_cs1.write_bit(0, 128); // segmentation = 0
    p0_cs1.write_bit(0, 128); // filter_type = 0
    p0_cs1.write_literal(0, 6); // lf_level = 0
    p0_cs1.write_literal(0, 3); // sharpness = 0
    p0_cs1.write_bit(0, 128); // lf_delta = 0
    p0_cs1.write_literal(0, 2); // 1 DCT partition
    p0_cs1.write_literal(10, 7); // qi = 10
    for _ in 0..6 {
        p0_cs1.write_bit(0, 128);
    }
    for _ in 0..1056 {
        p0_cs1.write_bit(0, 255);
    }
    p0_cs1.write_flag(false); // mb_no_skip_coeff = 0
    p0_cs1.write_bit(0, 145); // I16_DC? no, prob tree B_PRED=0 -> 4x4 submodes
    for _ in 0..16 {
        p0_cs1.write_bit(0, 231);
    }
    p0_cs1.write_bit(0, 142); // UV DC_PRED
    let p0_cs1_b = p0_cs1.finish();
    let mut part_cs1 = Vp8BitWriter::new();
    for _ in 0..24 {
        part_cs1.write_bit(0, 128);
    }
    let d_cs1 = part_cs1.finish();
    let tag_cs1 = (1u32 << 4) | ((p0_cs1_b.len() as u32) << 5);
    let mut cs1_vp8 = Vec::new();
    cs1_vp8.extend_from_slice(&tag_cs1.to_le_bytes()[0..3]);
    cs1_vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    cs1_vp8.extend_from_slice(&16u16.to_le_bytes());
    cs1_vp8.extend_from_slice(&16u16.to_le_bytes());
    cs1_vp8.extend_from_slice(&p0_cs1_b);
    cs1_vp8.extend_from_slice(&d_cs1);
    assert!(decode_vp8_yuv(&cs1_vp8, false).is_ok());

    // Invalid quality / dimensions for VP8 encoder
    assert!(
        encode_vp8_rgb(
            &rgb,
            32,
            32,
            96,
            &Vp8EncodeConfig {
                quality: -1.0,
                ..Vp8EncodeConfig::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_vp8_rgb(
            &rgb,
            32,
            32,
            96,
            &Vp8EncodeConfig {
                quality: f32::NAN,
                ..Vp8EncodeConfig::default()
            }
        )
        .is_err()
    );
    let mut bad_dim_yuv = flat_yuv.clone();
    bad_dim_yuv.width = 16_384;
    assert!(encode_vp8_yuv(&bad_dim_yuv, &Vp8EncodeConfig::default()).is_err());
}

#[test]
fn test_vp8l_transforms_codes_and_error_paths() {
    // Exercise all 14 predictor modes + 4-bit masked modes (14, 15, 16, 17, 255) via synthetic VP8L bitstream (4x3 image)
    let mut mode0_rgba = Vec::new();
    let mut mode1_rgba = Vec::new();
    for mode in [
        0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 255,
    ] {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(3, 14); // w=4
        p.push(2, 14); // h=3
        p.push(0, 1);
        p.push(0, 3);
        // Transform 0: Predictor with size_bits=2 (1x1 grid)
        p.push(1, 1);
        p.push(0, 2);
        p.push(0, 3); // size_bits = 2
        // Grid image (1x1): cache=0, simple 1-sym for G=mode, R=0, B=0, A=255, D=0
        p.push(0, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(u32::from(mode), 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(255, 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        // End of transforms
        p.push(0, 1);
        // Cache=0, Meta=0, simple 1-sym residual = (5, 7, 11, 255)
        p.push(0, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(7, 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(5, 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(11, 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        p.push(255, 8);
        p.push(1, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        let (_, _, _, rgba) = decode_vp8l_rgba(&p.finish())
            .unwrap_or_else(|e| panic!("predictor mode {mode} failed: {e:?}"));
        if mode == 0 {
            mode0_rgba = rgba;
        } else if mode == 1 {
            mode1_rgba = rgba;
        } else if (14..=16).contains(&mode) {
            assert_eq!(
                rgba, mode0_rgba,
                "predictor mode {mode} must map to ARGB_BLACK"
            );
        } else if mode == 17 {
            assert_eq!(
                rgba, mode1_rgba,
                "predictor mode 17 must mask to left (mode 1)"
            );
        }
    }

    // Exercise CrossColor transform + Meta-Huffman + ColorCache
    let mut p = LsbBitPacker::new();
    p.push(0x2F, 8);
    p.push(3, 14); // w=4
    p.push(3, 14); // h=4
    p.push(1, 1);
    p.push(0, 3);
    // Transform 1: CrossColor (size_bits=2 -> 1x1 grid)
    p.push(1, 1);
    p.push(1, 2);
    p.push(0, 3);
    // CrossColor grid pixel: green_to_red=16 (B), green_to_blue=8 (G), red_to_blue=4 (R)
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(8, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(4, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(16, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(255, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    // End transforms
    p.push(0, 1);
    // Color cache = 2 bits (size 4)
    p.push(1, 1);
    p.push(2, 4);
    // Meta-Huffman = 1, hbits = 2 -> 1x1 entropy grid with group 0
    p.push(1, 1);
    p.push(0, 3);
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(255, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    // Group 0: G=32, R=10, B=20, A=255, D=0
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(32, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(10, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(20, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(1, 1);
    p.push(255, 8);
    p.push(1, 1);
    p.push(0, 1);
    p.push(0, 1);
    p.push(0, 1);
    let (_, _, _, dec_cc) = decode_vp8l_rgba(&p.finish()).unwrap();
    // G=32 -> dR=(16*32)>>5=16 -> R=26; dB_g=(8*32)>>5=8; dB_r=(4*26)>>5=3 -> B=20+8+3=31
    assert_eq!(&dec_cc[0..4], &[26, 32, 31, 255]);

    // Deep >9-bit Huffman code (exercising second-level Huffman LUT subtables) on 520 distinct colors
    let mut deep_rgb = Vec::with_capacity(520 * 3);
    for i in 0..520usize {
        // Skewed frequencies so some symbols get lengths 10..=14
        let v = i.saturating_sub(260);
        deep_rgb.push((v & 0xFF) as u8);
        deep_rgb.push(((v * 3) & 0xFF) as u8);
        deep_rgb.push(((v * 7) & 0xFF) as u8);
    }
    let vp8l_deep = encode_vp8l_rgb(
        &deep_rgb,
        520,
        1,
        520 * 3,
        &Vp8lEncodeConfig {
            level: 9,
            exact: true,
        },
    )
    .unwrap();
    let (_, _, dec_deep) = decode_vp8l_rgb(&vp8l_deep).unwrap();
    assert_eq!(dec_deep, deep_rgb);

    // Also test a 16-level >256-color gradient triggering Predictor + SubtractGreen + ColorCache + LZ77
    let mut grad = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64u32 {
        for x in 0..64u32 {
            grad.extend_from_slice(&[((x * 4) as u8), ((y * 4) as u8), (((x + y) * 2) as u8), 200]);
        }
    }
    let vp8l_grad = encode_vp8l_rgba(
        &grad,
        64,
        64,
        64 * 4,
        &Vp8lEncodeConfig {
            level: 6,
            exact: true,
        },
    )
    .unwrap();
    let (_, _, has_a, dec_grad) = decode_vp8l_rgba(&vp8l_grad).unwrap();
    assert!(has_a);
    assert_eq!(dec_grad, grad);

    // Malformed VP8L headers & bitstreams
    assert!(parse_vp8l_header(&[0x2F; 4]).is_err());
    assert!(parse_vp8l_header(&[0x2E, 0, 0, 0, 0]).is_err());
    assert!(matches!(
        parse_vp8l_header(&[0x2F, 0, 0, 0, 0x20]),
        Err(WebpError::UnsupportedFeature(_))
    ));
    assert!(decode_vp8l_argb(&[0x2F, 0, 0, 0, 0]).is_err()); // truncated after header

    // Duplicate transform error
    let mut dup_tr = LsbBitPacker::new();
    dup_tr.push(0x2F, 8);
    dup_tr.push(0, 14);
    dup_tr.push(0, 14);
    dup_tr.push(0, 1);
    dup_tr.push(0, 3);
    dup_tr.push(1, 1);
    dup_tr.push(2, 2); // SubtractGreen
    dup_tr.push(1, 1);
    dup_tr.push(2, 2); // Duplicate SubtractGreen
    assert!(decode_vp8l_argb(&dup_tr.finish()).is_err());

    // Invalid color cache bits (0 or 12)
    for bad_cb in [0u32, 12] {
        let mut cb = LsbBitPacker::new();
        cb.push(0x2F, 8);
        cb.push(0, 14);
        cb.push(0, 14);
        cb.push(0, 1);
        cb.push(0, 3);
        cb.push(0, 1); // no transform
        cb.push(1, 1); // cache enabled
        cb.push(bad_cb, 4);
        assert!(decode_vp8l_argb(&cb.finish()).is_err());
    }

    // Invalid encoder args
    assert!(encode_vp8l_rgb(&[0; 3], 0, 1, 3, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_rgb(&[0; 3], 1, 1, 1, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_rgb(&[0; 2], 1, 1, 3, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_argb(&[0], 0, 1, false, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_argb(&[0, 1], 1, 1, false, &Vp8lEncodeConfig::default()).is_err());
}

#[test]
fn test_top_level_api_and_options() {
    let rgba_opaque = [
        10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
    ];
    let lossy_opaque = encode_lossy_rgba(&rgba_opaque, 2, 2, 80.0).unwrap();
    let info = probe_info(&lossy_opaque).unwrap();
    assert_eq!(
        (info.width, info.height, info.has_alpha, info.format),
        (2, 2, false, WebpFormat::Lossy)
    );

    let rgba_alpha = [
        10u8, 20, 30, 0, 40, 50, 60, 128, 70, 80, 90, 255, 100, 110, 120, 200,
    ];
    let lossy_alpha = encode_with_options(
        &rgba_alpha,
        2,
        2,
        8,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: false,
            quality: 75.0,
            use_sharp_yuv: false,
            alpha_compression: false,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    let info_a = probe_info(&lossy_alpha).unwrap();
    assert!(info_a.has_alpha);

    let dec_rgb_from_a = decode_rgb(&lossy_alpha).unwrap();
    assert_eq!(dec_rgb_from_a.2.len(), 12);
    let dec_img =
        decode_with_options(&lossy_alpha, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
    assert_eq!(dec_img.pixel_format, PixelFormat::Rgba);

    // Allocation limit enforcement
    let too_strict = DecodeOptions {
        max_pixels: 3,
        ..DecodeOptions::default()
    };
    assert!(matches!(
        decode_with_options(&lossy_alpha, PixelFormat::Rgba, &too_strict),
        Err(WebpError::AllocationLimitExceeded(_))
    ));

    // VP8X canvas dimension mismatch vs bitstream
    let mut bad_vp8x = lossy_alpha.clone();
    bad_vp8x[24] = 99; // alter VP8X canvas width
    assert!(matches!(
        probe_info(&bad_vp8x),
        Err(WebpError::InvalidContainer(_))
    ));

    // Lossless RGB via top-level API
    let ll = encode_lossless_rgb(&[1, 2, 3, 4, 5, 6], 2, 1, 6).unwrap();
    let ll_info = probe_info(&ll).unwrap();
    assert_eq!(ll_info.format, WebpFormat::Lossless);
    let dec_ll_rgba = decode_rgba(&ll).unwrap();
    assert_eq!(dec_ll_rgba.2, vec![1, 2, 3, 255, 4, 5, 6, 255]);

    // Invalid RGBA inputs to encode_with_options
    assert!(encode_lossy_rgba(&[0; 4], 0, 1, 75.0).is_err());
    assert!(
        encode_with_options(
            &[0; 4],
            2,
            1,
            4,
            PixelFormat::Rgba,
            &EncodeOptions::default()
        )
        .is_err()
    );
}

#[test]
fn test_coverage_completion_edge_and_error_paths() {
    // 1. bool_coder carry propagation through 0xFF bytes (`emit_byte_with_carry`)
    let mut cw = Vp8BitWriter::new();
    let carry_bits: [u8; 51] = [
        0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1,
        0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ];
    for (idx, &bit) in carry_bits.iter().enumerate() {
        let prob = if idx == 0 { 132 } else { 128 };
        cw.write_bit(bit, prob);
    }
    let cbytes = cw.finish();
    assert_eq!(cbytes[0], 0x80);
    let mut cr = Vp8BitReader::new(&cbytes).unwrap();
    for (idx, &bit) in carry_bits.iter().enumerate() {
        let prob = if idx == 0 { 132 } else { 128 };
        assert_eq!(cr.read_bit(prob), bit);
    }

    // 2. riff.rs: ICCP/EXIF/XMP without VP8X, and duplicate ICCP/EXIF/XMP inside VP8X
    let vp8_dummy = [1u8, 2, 3, 4];
    let iccp_c = make_chunk(*b"ICCP", &[1, 2]);
    let exif_c = make_chunk(*b"EXIF", &[3, 4]);
    let xmp_c = make_chunk(*b"XMP ", &[5, 6]);
    let vp8_c = make_chunk(VP8_FOURCC, &vp8_dummy);
    let no_vp8x =
        wrap_riff(&[iccp_c.clone(), exif_c.clone(), xmp_c.clone(), vp8_c.clone()].concat());
    let d_no_vp8x = demux_webp(&no_vp8x).unwrap();
    assert!(d_no_vp8x.iccp.is_none() && d_no_vp8x.exif.is_none() && d_no_vp8x.xmp.is_none());

    let mut vp8x_pl = [0u8; 10];
    vp8x_pl[0] = 0x2C;
    let vp8x_c = make_chunk(VP8X_FOURCC, &vp8x_pl);
    let dup_meta = wrap_riff(
        &[
            vp8x_c,
            iccp_c.clone(),
            iccp_c,
            exif_c.clone(),
            exif_c,
            xmp_c.clone(),
            xmp_c,
            vp8_c,
        ]
        .concat(),
    );
    let d_dup = demux_webp(&dup_meta).unwrap();
    assert_eq!(d_dup.iccp, Some(&[1u8, 2][..]));
    assert_eq!(d_dup.exif, Some(&[3u8, 4][..]));
    assert_eq!(d_dup.xmp, Some(&[5u8, 6][..]));

    // 3. lib.rs: probe_info & decode/encode error propagation (`?` branches)
    assert!(probe_info(b"BAD").is_err());
    assert!(probe_info(&mux_vp8(&[0; 3], None, 1, 1, &MuxOptions::default()).unwrap()).is_err());
    assert!(probe_info(&mux_vp8l(&[0; 3], 1, 1, false, &MuxOptions::default()).unwrap()).is_err());
    assert!(decode_rgb(b"BAD").is_err());
    assert!(decode_rgba(b"BAD").is_err());
    assert!(
        decode_with_options(
            &mux_vp8(
                &[0, 0, 0, 0x9D, 0x01, 0x2A, 1, 0, 1, 0],
                None,
                1,
                1,
                &MuxOptions::default()
            )
            .unwrap(),
            PixelFormat::Rgb,
            &DecodeOptions::default(),
        )
        .is_err()
    );
    let valid_vp8 = encode_vp8_rgb(&[10, 20, 30], 1, 1, 3, &Vp8EncodeConfig::default()).unwrap();
    let bad_alph_webp =
        mux_vp8(&valid_vp8, Some(&[0x40, 0]), 1, 1, &MuxOptions::default()).unwrap();
    assert!(decode_rgba(&bad_alph_webp).is_err());
    assert!(
        decode_rgb(&mux_vp8l(&[0x2F, 0, 0, 0, 0], 1, 1, false, &MuxOptions::default()).unwrap())
            .is_err()
    );
    assert!(
        decode_rgba(&mux_vp8l(&[0x2F, 0, 0, 0, 0], 1, 1, false, &MuxOptions::default()).unwrap())
            .is_err()
    );
    assert!(encode_lossless_rgb(&[0; 2], 1, 1, 6).is_err());
    assert!(
        encode_with_options(
            &[0; 3],
            1,
            1,
            3,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: true,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 3],
            1,
            1,
            3,
            PixelFormat::Rgb,
            &EncodeOptions {
                quality: f32::NAN,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 4],
            1,
            1,
            4,
            PixelFormat::Rgba,
            &EncodeOptions {
                quality: -5.0,
                use_sharp_yuv: false,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 4],
            1,
            1,
            4,
            PixelFormat::Rgba,
            &EncodeOptions {
                quality: -5.0,
                use_sharp_yuv: true,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );

    // 4. vp8.rs: skip=true with y_mode=4, seg_abs=false + lf_delta + sharpness 2 + truncated partitions + decode_vp8_rgb error
    let mut p0 = Vp8BitWriter::new();
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_bit(1, 128); // seg_enabled
    p0.write_bit(1, 128); // update_seg_map
    p0.write_bit(1, 128); // update_seg_data
    p0.write_bit(0, 128); // seg_abs = false (delta mode!)
    for i in 0..4 {
        p0.write_bit(u8::from(i == 0), 128);
        if i == 0 {
            p0.write_signed(-2, 7);
        }
    }
    for i in 0..4 {
        p0.write_bit(u8::from(i == 0), 128);
        if i == 0 {
            p0.write_signed(3, 6);
        }
    }
    for _ in 0..3 {
        p0.write_bit(0, 128); // default seg_probs=255
    }
    p0.write_bit(0, 128); // normal loop filter
    p0.write_literal(20, 6);
    p0.write_literal(2, 3); // sharpness = 2 (in 1..=4)
    p0.write_bit(1, 128); // lf_delta_enabled
    p0.write_bit(1, 128); // update lf_deltas
    for _ in 0..4 {
        p0.write_bit(0, 128);
    }
    p0.write_bit(1, 128); // mode_lf_deltas[0] present
    p0.write_signed(2, 6);
    for _ in 0..3 {
        p0.write_bit(0, 128);
    }
    p0.write_literal(1, 2); // 2 DCT partitions
    p0.write_literal(15, 7);
    for _ in 0..6 {
        p0.write_bit(0, 128);
    }
    let mut upd_probs = [255u8; 1056];
    for &(idx, prob) in &[
        (33, 176),
        (34, 246),
        (44, 223),
        (45, 241),
        (46, 252),
        (55, 249),
        (56, 253),
        (57, 253),
        (67, 244),
        (68, 252),
        (77, 234),
        (78, 254),
        (79, 254),
        (88, 253),
        (100, 246),
        (101, 254),
        (110, 239),
        (111, 253),
        (112, 254),
        (121, 254),
        (123, 254),
        (133, 248),
        (134, 254),
        (143, 251),
        (145, 254),
        (166, 253),
        (167, 254),
        (176, 251),
        (177, 254),
        (178, 254),
        (187, 254),
        (189, 254),
        (199, 254),
        (200, 253),
        (202, 254),
        (209, 250),
        (211, 254),
        (213, 254),
        (220, 254),
        (264, 217),
        (275, 225),
        (276, 252),
        (277, 241),
        (278, 253),
        (281, 254),
        (286, 234),
        (287, 250),
        (288, 241),
        (289, 250),
        (290, 253),
        (292, 253),
        (293, 254),
        (298, 254),
        (308, 223),
        (309, 254),
        (310, 254),
        (319, 238),
        (320, 253),
        (321, 254),
        (322, 254),
        (331, 248),
        (332, 254),
        (341, 249),
        (342, 254),
        (364, 253),
        (374, 247),
        (375, 254),
        (397, 253),
        (398, 254),
        (407, 252),
        (430, 254),
        (431, 254),
        (440, 253),
        (463, 254),
        (464, 253),
        (473, 250),
        (484, 254),
        (528, 186),
        (529, 251),
        (530, 250),
        (539, 234),
        (540, 251),
        (541, 244),
        (542, 254),
        (550, 251),
        (551, 251),
        (552, 243),
        (553, 253),
        (554, 254),
        (556, 254),
        (562, 253),
        (563, 254),
        (572, 236),
        (573, 253),
        (574, 254),
        (583, 251),
        (584, 253),
        (585, 253),
        (586, 254),
        (587, 254),
        (595, 254),
        (596, 254),
        (605, 254),
        (606, 254),
        (607, 254),
        (628, 254),
        (638, 254),
        (639, 254),
        (649, 254),
        (671, 254),
        (792, 248),
        (803, 250),
        (804, 254),
        (805, 252),
        (806, 254),
        (814, 248),
        (815, 254),
        (816, 249),
        (817, 253),
        (826, 253),
        (827, 253),
        (836, 246),
        (837, 253),
        (838, 253),
        (847, 252),
        (848, 254),
        (849, 251),
        (850, 254),
        (851, 254),
        (859, 254),
        (860, 252),
        (869, 248),
        (870, 254),
        (871, 253),
        (880, 253),
        (882, 254),
        (883, 254),
        (892, 251),
        (893, 254),
        (902, 245),
        (903, 251),
        (904, 254),
        (913, 253),
        (914, 253),
        (915, 254),
        (925, 251),
        (926, 253),
        (935, 252),
        (936, 253),
        (937, 254),
        (947, 254),
        (958, 252),
        (968, 249),
        (970, 254),
        (981, 254),
        (992, 253),
        (1001, 250),
        (1034, 254),
    ] {
        upd_probs[idx] = prob;
    }
    for &p in &upd_probs {
        p0.write_bit(0, p);
    }
    p0.write_flag(true); // mb_no_skip_coeff = true
    p0.write_literal(128, 8); // prob_skip_false = 128
    for _ in 0..4 {
        p0.write_bit(0, 255); // seg_id = 0
        p0.write_bit(0, 255);
        p0.write_bit(1, 128); // skip = true!
        p0.write_bit(0, 145); // y_mode = 4 (B_PRED) -> hits L1700-1702!
        for _ in 0..16 {
            p0.write_bit(0, 231); // B_DC_PRED
        }
        p0.write_bit(0, 142); // UV DC_PRED
    }
    p0.write_literal(0, 32);
    let p0_b = p0.finish();
    let mut part = Vp8BitWriter::new();
    for _ in 0..8 {
        part.write_bit(0, 128);
    }
    let d1 = part.finish();
    let tag = (1u32 << 4) | ((p0_b.len() as u32) << 5);
    let mut vp8_skip_bpred = Vec::new();
    vp8_skip_bpred.extend_from_slice(&tag.to_le_bytes()[0..3]);
    vp8_skip_bpred.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    vp8_skip_bpred.extend_from_slice(&32u16.to_le_bytes());
    vp8_skip_bpred.extend_from_slice(&32u16.to_le_bytes());
    vp8_skip_bpred.extend_from_slice(&p0_b);
    let mut vp8_trunc_table = vp8_skip_bpred.clone();
    vp8_skip_bpred.extend_from_slice(&d1.len().to_le_bytes()[0..3]);
    vp8_skip_bpred.extend_from_slice(&d1);
    vp8_skip_bpred.extend_from_slice(&d1);
    let dec_skip = decode_vp8_yuv(&vp8_skip_bpred, false).unwrap();
    assert_eq!((dec_skip.width, dec_skip.height), (32, 32));

    // Truncated DCT partition errors & decode_vp8_rgb error & fast YUV encode error
    assert!(decode_vp8_yuv(&vp8_trunc_table, false).is_err());
    vp8_trunc_table.extend_from_slice(&[0xFF, 0xFF, 0x00, 1]);
    assert!(decode_vp8_yuv(&vp8_trunc_table, false).is_err());
    let mut vp8_trunc_p0 = vp8_skip_bpred.clone();
    let short_tag = (1u32 << 4) | (2u32 << 5);
    vp8_trunc_p0[0..3].copy_from_slice(&short_tag.to_le_bytes()[0..3]);
    assert!(decode_vp8_yuv(&vp8_trunc_p0, false).is_err());
    assert!(decode_vp8_rgb(&vp8_trunc_p0, false, true).is_err());
    assert!(
        encode_vp8_rgb(
            &[0; 2],
            1,
            1,
            3,
            &Vp8EncodeConfig {
                use_sharp_yuv: false,
                ..Vp8EncodeConfig::default()
            }
        )
        .is_err()
    );

    // 5. vp8l.rs: level 1 & 2, 2-symbol normal tree & 1-symbol bcode, width=1 DISTANCE_MAP clamp, and malformed trees
    let mut two_sym_rgba = Vec::new();
    for i in 0..40usize {
        // 20 distinct colors (< 40/3 => no palette!) while G is constant (= 10) for SubtractGreen!
        let v = (i / 2) as u8;
        two_sym_rgba.extend_from_slice(&[v.wrapping_add(10), 10, v.wrapping_add(10), 255]);
    }
    let l1 = encode_vp8l_rgba(
        &two_sym_rgba,
        4,
        10,
        16,
        &Vp8lEncodeConfig {
            level: 1,
            exact: false,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8l_rgba(&l1).unwrap().3, two_sym_rgba);
    let l2 = encode_vp8l_rgba(
        &two_sym_rgba,
        4,
        10,
        16,
        &Vp8lEncodeConfig {
            level: 2,
            exact: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8l_rgba(&l2).unwrap().3, two_sym_rgba);

    // Distance code 4 (-1, 1) with width=1 triggers `if d < 1 { 1 }` clamp + LZ77
    let mut p_dclamp = LsbBitPacker::new();
    p_dclamp.push(0x2F, 8);
    p_dclamp.push(0, 14); // width = 1
    p_dclamp.push(1, 14); // height = 2
    p_dclamp.push(0, 1);
    p_dclamp.push(0, 3);
    p_dclamp.push(0, 1); // no transforms
    p_dclamp.push(0, 1); // no cache
    p_dclamp.push(0, 1); // no meta
    // Green tree: simple 2-sym: s0=55 (`0`), s1=256 (copy len=1 -> `1`)? Wait simple 2nd sym max is 255, so encode normal tree with len 1 for sym 55 & 256!
    p_dclamp.push(0, 1); // normal tree
    p_dclamp.push(0, 4); // num_cl = 4 ([17, 18, 0, 1])
    p_dclamp.push(0, 3); // 17 -> 0
    p_dclamp.push(0, 3); // 18 -> 0
    p_dclamp.push(1, 3); // 0 -> 1 (`0`)
    p_dclamp.push(1, 3); // 1 -> 1 (`1`)
    p_dclamp.push(0, 1); // use_max = 0
    for s in 0..280 {
        if s == 55 || s == 256 {
            p_dclamp.push(1, 1);
        } else {
            p_dclamp.push(0, 1);
        }
    }
    // Red=10, Blue=20, Alpha=255, Dist=3 (code 4 -> (-1, 1)!)
    p_dclamp.push(1, 1);
    p_dclamp.push(0, 1);
    p_dclamp.push(1, 1);
    p_dclamp.push(10, 8);
    p_dclamp.push(1, 1);
    p_dclamp.push(0, 1);
    p_dclamp.push(1, 1);
    p_dclamp.push(20, 8);
    p_dclamp.push(1, 1);
    p_dclamp.push(0, 1);
    p_dclamp.push(1, 1);
    p_dclamp.push(255, 8);
    p_dclamp.push(1, 1);
    p_dclamp.push(0, 1);
    p_dclamp.push(1, 1);
    p_dclamp.push(3, 8);
    // Pixels: pos=0 literal (`0`), pos=1 LZ77 len=1 (`1`) dist=3 -> (-1,1) on w=1 => d=0 => clamp 1!
    p_dclamp.push(0, 1);
    p_dclamp.push(1, 1);
    let (_, _, _, dc_px) = decode_vp8l_rgba(&p_dclamp.finish()).unwrap();
    assert_eq!(dc_px, vec![10, 55, 20, 255, 10, 55, 20, 255]);

    // LZ77 out of bounds (`dist > pos`)
    let mut p_oob = LsbBitPacker::new();
    p_oob.push(0x2F, 8);
    p_oob.push(0, 14);
    p_oob.push(0, 14);
    p_oob.push(0, 1);
    p_oob.push(0, 3);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 4);
    p_oob.push(0, 3);
    p_oob.push(0, 3);
    p_oob.push(1, 3);
    p_oob.push(1, 3);
    p_oob.push(0, 1);
    for s in 0..280 {
        p_oob.push(u32::from(s == 0 || s == 256), 1);
    }
    p_oob.push(1, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(1, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(1, 1);
    p_oob.push(0, 1);
    p_oob.push(1, 1);
    p_oob.push(255, 8);
    p_oob.push(1, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(0, 1);
    p_oob.push(1, 1); // pos=0 emits copy -> dist > pos=0!
    assert!(decode_vp8l_argb(&p_oob.finish()).is_err());

    // Normal prefix code edge errors: empty B-code tree, 1-sym normal tree + invalid code bit, Kraft violation, duplicate simple sym, max_sym overflow, RLE overflows
    let make_prefix_hdr = |packer: &mut LsbBitPacker| {
        packer.push(0x2F, 8);
        packer.push(0, 14);
        packer.push(0, 14);
        packer.push(0, 1);
        packer.push(0, 3);
        packer.push(0, 1);
        packer.push(0, 1);
        packer.push(0, 1);
    };
    // Empty B-code tree
    let mut p_empty = LsbBitPacker::new();
    make_prefix_hdr(&mut p_empty);
    p_empty.push(0, 1);
    p_empty.push(0, 4);
    p_empty.push(0, 3);
    p_empty.push(0, 3);
    p_empty.push(0, 3);
    p_empty.push(0, 3);
    assert!(decode_vp8l_argb(&p_empty.finish()).is_err());

    // 1-sym normal tree with use_max=1 + max_sym=2: sets len[0]=1, len[1]=0 -> consumes 0 bits per RFC 9649!
    let mut p_1norm = LsbBitPacker::new();
    make_prefix_hdr(&mut p_1norm);
    p_1norm.push(0, 1);
    p_1norm.push(0, 4);
    p_1norm.push(0, 3);
    p_1norm.push(0, 3);
    p_1norm.push(1, 3);
    p_1norm.push(1, 3);
    p_1norm.push(1, 1);
    p_1norm.push(0, 3);
    p_1norm.push(0, 2); // use_max=1, nbits=2, val=0 -> rem_tokens=2
    p_1norm.push(1, 1); // sym 0 len=1
    p_1norm.push(0, 1); // sym 1 len=0
    // R, B, A, D simple
    p_1norm.push(1, 1);
    p_1norm.push(0, 1);
    p_1norm.push(0, 1);
    p_1norm.push(1, 1);
    p_1norm.push(1, 1);
    p_1norm.push(0, 1);
    p_1norm.push(0, 1);
    p_1norm.push(1, 1);
    p_1norm.push(1, 1);
    p_1norm.push(0, 1);
    p_1norm.push(1, 1);
    p_1norm.push(255, 8);
    p_1norm.push(1, 1);
    p_1norm.push(0, 1);
    p_1norm.push(0, 1);
    p_1norm.push(0, 1);
    let (_, _, _, px_1norm) = decode_vp8l_argb(&p_1norm.finish()).unwrap();
    assert_eq!(px_1norm, vec![0xFF01_0001]);

    // Kraft violation (`[1, 1, 1]`)
    let mut p_kraft = LsbBitPacker::new();
    make_prefix_hdr(&mut p_kraft);
    p_kraft.push(0, 1);
    p_kraft.push(0, 4);
    p_kraft.push(0, 3);
    p_kraft.push(0, 3);
    p_kraft.push(1, 3);
    p_kraft.push(1, 3);
    p_kraft.push(1, 1);
    p_kraft.push(0, 3);
    p_kraft.push(1, 2); // rem_tokens=3
    p_kraft.push(1, 1);
    p_kraft.push(1, 1);
    p_kraft.push(1, 1);
    assert!(decode_vp8l_argb(&p_kraft.finish()).is_err());

    // Simple 2-sym sym0 == sym1 parses as Single(5) (fails only if trailing R/B/A/D truncated, succeeds when valid)
    let mut p_dup = LsbBitPacker::new();
    make_prefix_hdr(&mut p_dup);
    p_dup.push(1, 1);
    p_dup.push(1, 1);
    p_dup.push(1, 1);
    p_dup.push(5, 8);
    p_dup.push(5, 8);
    assert!(decode_vp8l_argb(&p_dup.finish()).is_err()); // truncated after G

    let mut p_dup_ok = LsbBitPacker::new();
    make_prefix_hdr(&mut p_dup_ok);
    p_dup_ok.push(1, 1);
    p_dup_ok.push(1, 1);
    p_dup_ok.push(1, 1);
    p_dup_ok.push(5, 8);
    p_dup_ok.push(5, 8);
    p_dup_ok.push(1, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1); // R=0
    p_dup_ok.push(1, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1); // B=0
    p_dup_ok.push(1, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(1, 1);
    p_dup_ok.push(255, 8); // A=255
    p_dup_ok.push(1, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1);
    p_dup_ok.push(0, 1); // D=0
    assert_eq!(
        decode_vp8l_argb(&p_dup_ok.finish()).unwrap().3,
        vec![0xFF00_0500]
    );

    let mut p_s_oob = LsbBitPacker::new();
    make_prefix_hdr(&mut p_s_oob);
    for _ in 0..4 {
        p_s_oob.push(1, 1);
        p_s_oob.push(0, 1);
        p_s_oob.push(0, 1);
        p_s_oob.push(0, 1);
    }
    p_s_oob.push(1, 1);
    p_s_oob.push(0, 1);
    p_s_oob.push(1, 1);
    p_s_oob.push(45, 8); // distance sym 45 >= 40
    assert!(decode_vp8l_argb(&p_s_oob.finish()).is_err());

    // max_sym > alphabet_size (distance alphabet=40, max_sym=42)
    let mut p_mxsym = LsbBitPacker::new();
    make_prefix_hdr(&mut p_mxsym);
    for _ in 0..4 {
        p_mxsym.push(1, 1);
        p_mxsym.push(0, 1);
        p_mxsym.push(0, 1);
        p_mxsym.push(0, 1);
    }
    p_mxsym.push(0, 1);
    p_mxsym.push(0, 4);
    p_mxsym.push(0, 3);
    p_mxsym.push(0, 3);
    p_mxsym.push(1, 3);
    p_mxsym.push(1, 3);
    p_mxsym.push(1, 1);
    p_mxsym.push(2, 3);
    p_mxsym.push(40, 6); // max_sym = 42 > 40
    assert!(decode_vp8l_argb(&p_mxsym.finish()).is_err());

    // Code length RLE overflow (16, 17, 18 past distance alphabet 40)
    for rle_sym in [16u32, 17, 18] {
        let mut p_ovf = LsbBitPacker::new();
        make_prefix_hdr(&mut p_ovf);
        for _ in 0..4 {
            p_ovf.push(1, 1);
            p_ovf.push(0, 1);
            p_ovf.push(0, 1);
            p_ovf.push(0, 1);
        }
        // B-code order [17, 18, 0, 1, 2, 3, 4, 5, 16, ...] -> include up to idx 8 (len 9)
        p_ovf.push(0, 1);
        p_ovf.push(5, 4); // num_cl = 9
        for idx in 0..9usize {
            let sym = [17usize, 18, 0, 1, 2, 3, 4, 5, 16][idx];
            let l = match sym {
                1 | 16 | 17 | 18 => 2,
                _ => 0,
            };
            p_ovf.push(l, 3);
        }
        p_ovf.push(0, 1); // use_max = 0
        // Canonical for 4 symbols of len 2 (`1`=`00`, `16`=`01`->rev `10`, `17`=`10`->rev `01`, `18`=`11`->rev `11`):
        let code = match rle_sym {
            16 => 2,
            17 => 1,
            _ => 3,
        };
        // Repeat enough times to cross 40!
        if rle_sym == 17 {
            p_ovf.push(code, 2);
            p_ovf.push(0, 3); // +3 -> total = 3 + 4*10 = 43 > 40
        }
        for _ in 0..16 {
            p_ovf.push(code, 2);
            match rle_sym {
                16 => p_ovf.push(3, 2),
                17 => p_ovf.push(7, 3),
                _ => p_ovf.push(127, 7),
            }
        }
        assert!(decode_vp8l_argb(&p_ovf.finish()).is_err());
    }

    // 6. Real encoder I4x4 + skip=true (`quality = 0.0` with mixed L-edges so I4x4 beats I16x16 with 0 residuals)
    let mut mix_rgb = vec![128u8; 32 * 32 * 3];
    for y in 0..32usize {
        for x in 0..32usize {
            let v = if y < 16 {
                if (x / 4) % 2 == 0 { 112 } else { 144 }
            } else if x < 16 {
                if (y / 4) % 2 == 0 { 112 } else { 144 }
            } else if (x / 4 + y / 4) % 2 == 0 {
                120
            } else {
                136
            };
            let idx = (y * 32 + x) * 3;
            mix_rgb[idx] = v;
            mix_rgb[idx + 1] = v;
            mix_rgb[idx + 2] = v;
        }
    }
    let vp8_q0 = encode_vp8_rgb(
        &mix_rgb,
        32,
        32,
        96,
        &Vp8EncodeConfig {
            quality: 0.0,
            use_sharp_yuv: false,
            use_loop_filter: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8_rgb(&vp8_q0, false, true).unwrap().0, 32);

    // 7. ALPH compression=1 max-dimension boundary checks in decode_vp8l_raw / encode_vp8l_raw
    assert!(decode_alph(&[0x01, 0], 16_385, 1).is_err());
    assert!(encode_alph(&vec![0u8; 16_385], 16_385, 1, AlphaFilter::None, true).is_err());

    // 8. Systematic truncation sweep across rich VP8L / VP8 / container streams (covers all `?` early-return paths)
    let mut grad64 = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            grad64.extend_from_slice(&[
                (x * 7 + y * 3) as u8,
                (y * 9 + x) as u8,
                ((x ^ y) * 11) as u8,
                255,
            ]);
        }
    }
    let rich_vp8l = encode_vp8l_rgba(
        &grad64,
        32,
        32,
        128,
        &Vp8lEncodeConfig {
            level: 9,
            exact: true,
        },
    )
    .unwrap();
    for k in 0..rich_vp8l.len() {
        let _ = decode_vp8l_rgba(&rich_vp8l[..k]);
    }
    let pal16_rgba: Vec<u8> = (0..64)
        .flat_map(|i| [(i % 8) as u8 * 30, 40, 200, 255])
        .collect();
    let rich_pal = encode_vp8l_rgba(
        &pal16_rgba,
        8,
        8,
        32,
        &Vp8lEncodeConfig {
            level: 6,
            exact: false,
        },
    )
    .unwrap();
    for k in 0..rich_pal.len() {
        let _ = decode_vp8l_rgba(&rich_pal[..k]);
    }
    // Deep-Huffman VP8L tail truncations (covers >9-bit subtable consume_bits truncation)
    let mut skew = Vec::with_capacity(520 * 3);
    for i in 0..520usize {
        let v = i.saturating_sub(260);
        skew.extend_from_slice(&[
            (v & 0xFF) as u8,
            ((v * 3) & 0xFF) as u8,
            ((v * 7) & 0xFF) as u8,
        ]);
    }
    let rich_deep = encode_vp8l_rgb(
        &skew,
        520,
        1,
        520 * 3,
        &Vp8lEncodeConfig {
            level: 9,
            exact: true,
        },
    )
    .unwrap();
    for k in 0..rich_deep.len() {
        let _ = decode_vp8l_rgb(&rich_deep[..k]);
    }

    // Also trigger encode_vp8_rgb SharpYUV and fast-YUV error paths & B_PRED with skip=true (`q=14.0..=24.0`)
    assert!(encode_vp8_rgb(&[0; 2], 1, 1, 3, &Vp8EncodeConfig::default()).is_err());
    assert!(
        encode_vp8_rgb(
            &[0; 2],
            1,
            1,
            3,
            &Vp8EncodeConfig {
                use_sharp_yuv: true,
                ..Vp8EncodeConfig::default()
            }
        )
        .is_err()
    );
    let mut step_rgb = vec![128u8; 32 * 32 * 3];
    for y in 0..32usize {
        for x in 0..32usize {
            let v = if y < 16 {
                if (x / 4) % 2 == 0 { 112 } else { 144 }
            } else if x < 16 {
                if (y / 4) % 2 == 0 { 112 } else { 144 }
            } else if (x / 4 + y / 4) % 2 == 0 {
                122
            } else {
                134
            };
            let idx = (y * 32 + x) * 3;
            step_rgb[idx] = v;
            step_rgb[idx + 1] = v;
            step_rgb[idx + 2] = v;
        }
    }
    for q in [14.0f32, 18.0, 24.0] {
        let vp8_b = encode_vp8_rgb(
            &step_rgb,
            32,
            32,
            96,
            &Vp8EncodeConfig {
                quality: q,
                use_sharp_yuv: false,
                use_loop_filter: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8_rgb(&vp8_b, false, true).unwrap().0, 32);
    }

    // Minimal valid meta-Huffman VP8L bitstream + prefix truncation sweep covering meta-Huffman & transforms
    let mut p_meta = LsbBitPacker::new();
    p_meta.push(0x2F, 8);
    p_meta.push(7, 14); // w=8
    p_meta.push(7, 14); // h=8
    p_meta.push(1, 1); // has_alpha=1
    p_meta.push(0, 3);
    p_meta.push(1, 1); // tr1: Predictor (size_bits=2 -> 2x2 grid)
    p_meta.push(0, 2);
    p_meta.push(0, 3);
    p_meta.push(0, 1); // grid: no cache
    for _ in 0..4 {
        p_meta.push(1, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1); // simple sym=0
    }
    p_meta.push(1, 1);
    p_meta.push(0, 1);
    p_meta.push(0, 1);
    p_meta.push(0, 1); // dist simple 0
    p_meta.push(0, 1); // end transforms
    p_meta.push(0, 1); // no cache
    p_meta.push(1, 1); // use_meta = 1
    p_meta.push(0, 3); // hbits = 2 -> 2x2 entropy img
    p_meta.push(0, 1); // entropy: no cache
    for _ in 0..5 {
        p_meta.push(1, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1); // group 0 everywhere
    }
    for _ in 0..5 {
        p_meta.push(1, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1);
        p_meta.push(0, 1);
    }
    let meta_bytes = p_meta.finish();
    assert!(decode_vp8l_rgba(&meta_bytes).is_ok());
    for k in 0..meta_bytes.len() {
        let _ = decode_vp8l_rgba(&meta_bytes[..k]);
    }

    // Also test direct encode_vp8l_argb invalid dims/len errors
    assert!(encode_vp8l_argb(&[0], 0, 1, false, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_argb(&[0, 1], 1, 1, false, &Vp8lEncodeConfig::default()).is_err());
}

const TEST_CL_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

fn test_reverse_bits(mut code: u32, len: u8) -> u32 {
    let mut out = 0u32;
    for _ in 0..len {
        out = (out << 1) | (code & 1);
        code >>= 1;
    }
    out
}

fn assign_test_codes(lengths: &[u8]) -> Vec<(u32, u8)> {
    let mut counts = [0u32; 16];
    let mut nz = 0usize;
    for &l in lengths {
        if l > 0 {
            counts[usize::from(l)] += 1;
            nz += 1;
        }
    }
    let mut out = vec![(0u32, 0u8); lengths.len()];
    if nz <= 1 {
        return out;
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..=15 {
        code = (code + counts[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let lu = usize::from(l);
            let msb = next_code[lu];
            next_code[lu] += 1;
            out[sym] = (test_reverse_bits(msb, l), l);
        }
    }
    out
}

fn pack_single_sym(p: &mut LsbBitPacker, sym: u16) {
    p.push(1, 1); // simple
    p.push(0, 1); // 1 symbol
    if sym < 2 {
        p.push(0, 1);
        p.push(u32::from(sym), 1);
    } else {
        p.push(1, 1);
        p.push(u32::from(sym), 8);
    }
}

fn pack_simple2_sym(p: &mut LsbBitPacker, s0: u16, s1: u8) {
    p.push(1, 1); // simple
    p.push(1, 1); // 2 symbols
    if s0 < 2 {
        p.push(0, 1);
        p.push(u32::from(s0), 1);
    } else {
        p.push(1, 1);
        p.push(u32::from(s0), 8);
    }
    p.push(u32::from(s1), 8);
}

/// Packs a 12-symbol deep (>9-bit `ROOT_BITS`) canonical code for symbols `0..=11`
/// with lengths `[1,2,3,4,5,6,7,8,9,10,11,11]` and returns encoding pairs for `0..=11`.
fn pack_deep_12sym_code(p: &mut LsbBitPacker) -> Vec<(u32, u8)> {
    let lens = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11];
    // Code-length alphabet uses symbols 1..=11 (11 symbols): 1..=5 at len 3 (5/8), 6..=11 at len 4 (6/16) -> 16/16.
    let mut bcode_lens = [0u8; 19];
    for l in &mut bcode_lens[1..=5] {
        *l = 3;
    }
    for l in &mut bcode_lens[6..=11] {
        *l = 4;
    }
    let bcodes = assign_test_codes(&bcode_lens);
    let mut num_cl = 4usize;
    for i in (4..19).rev() {
        if bcode_lens[TEST_CL_ORDER[i]] != 0 {
            num_cl = i + 1;
            break;
        }
    }
    p.push(0, 1); // normal prefix code
    p.push((num_cl - 4) as u32, 4);
    for &sym in &TEST_CL_ORDER[..num_cl] {
        p.push(u32::from(bcode_lens[sym]), 3);
    }
    p.push(1, 1); // use_max_sym = 1
    p.push(1, 3); // length_nbits = 2 + 2*1 = 4
    p.push((lens.len() - 2) as u32, 4); // max_symbol = 12
    for &l in &lens {
        let (c, bl) = bcodes[usize::from(l)];
        p.push(c, bl);
    }
    assign_test_codes(&lens)
}

/// Packs sparse `len=2` normal prefix code over 4 active symbols `(s0..s3)` in ascending order.
fn pack_sparse_4sym_normal(p: &mut LsbBitPacker, syms: [usize; 4]) -> Vec<(usize, u32, u8)> {
    let max_sym = syms[3] + 1;
    let mut lens = vec![0u8; max_sym];
    for &s in &syms {
        lens[s] = 2;
    }
    // Encode `lens` using symbols {0, 2, 17, 18} all of length 2 -> TEST_CL_ORDER indices 0..=4 (`num_cl = 5`).
    let mut tokens: Vec<(usize, u32, u8)> = Vec::new();
    let mut i = 0usize;
    while i < max_sym {
        if lens[i] != 0 {
            tokens.push((2, 0, 0));
            i += 1;
        } else {
            let mut z = 0usize;
            while i + z < max_sym && lens[i + z] == 0 {
                z += 1;
            }
            let mut rem = z;
            while rem > 0 {
                if rem >= 11 {
                    let take = rem.min(138);
                    tokens.push((18, (take - 11) as u32, 7));
                    rem -= take;
                } else if rem >= 3 {
                    let take = rem.min(10);
                    tokens.push((17, (take - 3) as u32, 3));
                    rem -= take;
                } else {
                    tokens.push((0, 0, 0));
                    rem -= 1;
                }
            }
            i += z;
        }
    }
    let mut bcode_lens = [0u8; 19];
    bcode_lens[0] = 2;
    bcode_lens[2] = 2;
    bcode_lens[17] = 2;
    bcode_lens[18] = 2;
    let bcodes = assign_test_codes(&bcode_lens);
    p.push(0, 1); // normal
    p.push(1, 4); // num_cl = 5 (17, 18, 0, 1, 2)
    for &sym in &TEST_CL_ORDER[..5] {
        p.push(u32::from(bcode_lens[sym]), 3);
    }
    p.push(1, 1); // use_max_sym = 1
    p.push(4, 3); // length_nbits = 2 + 2*4 = 10
    p.push((tokens.len() - 2) as u32, 10);
    for (tok, extra, eb) in tokens {
        let (c, l) = bcodes[tok];
        p.push(c, l);
        if eb > 0 {
            p.push(extra, eb);
        }
    }
    let codes = assign_test_codes(&lens);
    syms.iter().map(|&s| (s, codes[s].0, codes[s].1)).collect()
}

/// Packs uniform `num_syms` normal code of exact power-of-two `num_syms` (each bitlen = `log2(num_syms)`).
fn pack_pow2_normal(p: &mut LsbBitPacker, bitlen: u8, alphabet_size: usize) -> Vec<(u32, u8)> {
    let count = 1usize << bitlen;
    let lens = vec![bitlen; count.min(alphabet_size)];
    let mut bcode_lens = [0u8; 19];
    // Encode repeating `bitlen` using symbol `bitlen` (len 1) and `16` (len 1).
    bcode_lens[usize::from(bitlen)] = 1;
    bcode_lens[16] = 1;
    let bcodes = assign_test_codes(&bcode_lens);
    let mut num_cl = 4usize;
    for i in (4..19).rev() {
        if bcode_lens[TEST_CL_ORDER[i]] != 0 {
            num_cl = i + 1;
            break;
        }
    }
    let mut toks: Vec<(bool, u32)> = Vec::new();
    toks.push((false, 0)); // single `bitlen`
    let mut rem = lens.len() - 1;
    while rem >= 3 {
        let take = rem.min(6);
        toks.push((true, (take - 3) as u32));
        rem -= take;
    }
    while rem > 0 {
        toks.push((false, 0));
        rem -= 1;
    }
    p.push(0, 1); // normal
    p.push((num_cl - 4) as u32, 4);
    for &sym in &TEST_CL_ORDER[..num_cl] {
        p.push(u32::from(bcode_lens[sym]), 3);
    }
    p.push(1, 1); // use_max_sym = 1
    p.push(2, 3); // length_nbits = 6
    p.push((toks.len() - 2) as u32, 6);
    let (cb, lb) = bcodes[usize::from(bitlen)];
    let (c16, l16) = bcodes[16];
    for (is_rep, extra) in toks {
        if is_rep {
            p.push(c16, l16);
            p.push(extra, 2);
        } else {
            p.push(cb, lb);
        }
    }
    assign_test_codes(&lens)
}

#[test]
fn test_vp8l_coverage_lz77_driver_matrix_and_subtables() {
    // 1. Exercise ALL 12 `decode_lz77_driver<HAS_CACHE, HAS_META, LIT_KIND>` instantiations,
    //    `decode_lz77_tail_slow` across all 4 `LIT_KIND`s, subtable >9b Huffman decode,
    //    `decode_alpha_sym_cold`, dist=1 / dist>=len / overlapping LZ77, and meta tile crossings.
    const W: u32 = 16;
    const H: u32 = 16;
    for has_cache in [false, true] {
        for has_meta in [false, true] {
            for lit_kind in [0u8, 1, 2, 3] {
                for force_oob in [false, true] {
                    let mut p = LsbBitPacker::new();
                    p.push(0x2F, 8);
                    p.push(W - 1, 14);
                    p.push(H - 1, 14);
                    p.push(1, 1); // has_alpha
                    p.push(0, 3);
                    p.push(0, 1); // no transforms

                    if has_cache {
                        p.push(1, 1);
                        p.push(2, 4); // cache_bits = 2 (size 4)
                    } else {
                        p.push(0, 1);
                    }

                    let num_groups = if has_meta { 2usize } else { 1usize };
                    if has_meta {
                        p.push(1, 1);
                        p.push(0, 3); // hbits = 2 -> 4x4 entropy img
                        p.push(0, 1); // entropy: no cache
                        pack_simple2_sym(&mut p, 0, 1); // G carries low 8 bits of group id
                        pack_single_sym(&mut p, 0);
                        pack_single_sym(&mut p, 0);
                        pack_single_sym(&mut p, 0);
                        pack_single_sym(&mut p, 0);
                        // 16 entropy grid pixels alternating groups 0 and 1 across tiles
                        for gy in 0..4u32 {
                            for gx in 0..4u32 {
                                p.push((gx ^ gy) & 1, 1);
                            }
                        }
                    } else {
                        p.push(0, 1);
                    }

                    // Write prefix codes per group: green uses [0, 1, 256/257, 280/2].
                    let lz_sym = if force_oob { 257 } else { 256 };
                    let g_syms = if has_cache {
                        [0, 1, lz_sym, 280]
                    } else {
                        [0, 1, 2, lz_sym]
                    };
                    let alpha_size = if has_cache { 284 } else { 280 };
                    let mut g_codes_all = Vec::new();
                    let mut a_codes_all = Vec::new();
                    for _g in 0..num_groups {
                        let gc = pack_sparse_4sym_normal(&mut p, g_syms);
                        g_codes_all.push(gc);
                        match lit_kind {
                            0 => {
                                pack_simple2_sym(&mut p, 10, 20); // R var
                                pack_simple2_sym(&mut p, 30, 40); // B var
                                a_codes_all.push(pack_deep_12sym_code(&mut p)); // A deep >9b
                            }
                            1 => {
                                pack_simple2_sym(&mut p, 10, 20);
                                pack_simple2_sym(&mut p, 30, 40);
                                pack_single_sym(&mut p, 255); // A single
                                a_codes_all.push(Vec::new());
                            }
                            2 => {
                                pack_single_sym(&mut p, 10);
                                pack_single_sym(&mut p, 20);
                                pack_single_sym(&mut p, 255);
                                a_codes_all.push(Vec::new());
                            }
                            _ => {
                                // LIT_KIND == 3: Single R & B, var G & deep A (>9b subtable).
                                pack_single_sym(&mut p, 0);
                                pack_single_sym(&mut p, 0);
                                a_codes_all.push(pack_deep_12sym_code(&mut p));
                            }
                        }
                        pack_simple2_sym(&mut p, 1, 4); // dist sym 1 -> d=1, sym 4 (+extra 1) -> d=2
                        let _ = alpha_size;
                    }

                    // Emit 256 pixels; when `force_oob`, emit `len=2` at `pos=255` (`255 + 2 > 256` -> OOB!).
                    let mut pos = 0usize;
                    while pos < (W * H) as usize {
                        let x = pos % (W as usize);
                        let y = pos / (W as usize);
                        let grp = if has_meta {
                            ((x >> 2) ^ (y >> 2)) & 1
                        } else {
                            0
                        };
                        let gc = &g_codes_all[grp];
                        if force_oob && pos == 255 {
                            let lz = if has_cache { gc[2] } else { gc[3] };
                            p.push(lz.1, lz.2); // len = 2 -> 255 + 2 = 257 > 256!
                            p.push(0, 1); // dist = 1
                            break;
                        } else if has_cache
                            && pos >= 8
                            && pos.is_multiple_of(7)
                            && (!force_oob || pos < 254)
                        {
                            // Cache slot 0
                            p.push(gc[3].1, gc[3].2);
                            pos += 1;
                        } else if !force_oob && pos >= 4 && pos.is_multiple_of(5) {
                            // Back-reference sym 256 (length = 1) with dist_sym = 1 (dist = 1)
                            let lz = if has_cache { gc[2] } else { gc[3] };
                            p.push(lz.1, lz.2);
                            p.push(0, 1); // dist sym 1 -> dist_code = 2 ((1,0)) -> dist = 1
                            pos += 1;
                        } else {
                            let g_idx = pos & 1;
                            p.push(gc[g_idx].1, gc[g_idx].2);
                            match lit_kind {
                                0 => {
                                    p.push((pos & 1) as u32, 1); // R
                                    p.push(((pos >> 1) & 1) as u32, 1); // B
                                    let asym = if pos % 11 == 10 { 11 } else { pos % 11 };
                                    let (ac, al) = a_codes_all[grp][asym];
                                    p.push(ac, al);
                                }
                                1 => {
                                    p.push((pos & 1) as u32, 1);
                                    p.push(((pos >> 1) & 1) as u32, 1);
                                }
                                2 => {}
                                _ => {
                                    let asym = if pos % 11 == 10 { 11 } else { pos % 11 };
                                    let (ac, al) = a_codes_all[grp][asym];
                                    p.push(ac, al);
                                }
                            }
                            pos += 1;
                        }
                    }
                    let bs = p.finish();
                    if force_oob {
                        assert!(decode_vp8l_rgba(&bs).is_err());
                    } else {
                        let (dw, dh, _, rgba) = decode_vp8l_rgba(&bs).unwrap_or_else(|e| {
                            panic!(
                                "matrix cache={has_cache} meta={has_meta} lit={lit_kind} failed: {e}"
                            )
                        });
                        assert_eq!((dw, dh), (W, H));
                        assert_eq!(rgba.len(), (W * H * 4) as usize);
                    }
                }
            }
        }
    }

    // 2. Also test `HAS_META = true` where an LZ77 match crosses a meta tile boundary AND wraps across rows (`vp8l.rs:1798-1807`).
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(15, 14); // w=16
        p.push(3, 14); // h=4
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1); // no transforms
        p.push(0, 1); // no cache
        p.push(1, 1); // use_meta
        p.push(0, 3); // hbits=2 -> 4x1 grid
        p.push(0, 1); // no cache
        pack_simple2_sym(&mut p, 0, 1); // G carries group id
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        p.push(0, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(1, 1);
        for _g in 0..2 {
            // Syms [0, 1, 260 (len 5..6, 1eb -> code 260: length prefix +5), 266 (len 19..22, 2eb -> code 266)]
            pack_sparse_4sym_normal(&mut p, [0, 1, 260, 266]);
            pack_single_sym(&mut p, 50);
            pack_single_sym(&mut p, 60);
            pack_single_sym(&mut p, 255);
            pack_simple2_sym(&mut p, 1, 4); // dist sym 1 -> d=1, sym 4 (+1 eb) -> d=2
        }
        // Group 0 tokens: 4 syms = [0, 1, 260, 266] sorted -> indices 0,1,2,3 (2 bits each, rev 0->00,1->10,2->01,3->11).
        let mut codes = assign_test_codes(&{
            let mut l = vec![0u8; 267];
            l[0] = 2;
            l[1] = 2;
            l[260] = 2;
            l[266] = 2;
            l
        });
        let emit_lit = |pk: &mut LsbBitPacker, s: usize| pk.push(codes[s].0, codes[s].1);
        // pos 0..3: 3 literals (tile 0: 0..4), then pos 3 emits sym 260 (len = 5, 0 extra bits) with dist = 1 -> pos becomes 8 (crosses into tile 2! dx = 8 < 16)
        emit_lit(&mut p, 0);
        emit_lit(&mut p, 1);
        emit_lit(&mut p, 0);
        // code 260: symbol index 260-256 = 4 -> nbits=(4-2)/2=1, base=(2+(4&1))<<1 +1 = 5! Take extra bit=0 -> len=5
        emit_lit(&mut p, 260);
        p.push(0, 1); // len extra = 0
        p.push(0, 1); // dist sym 1 -> d=1
        // Now pos = 8 (tile 2). Emit sym 266 (266-256 = 10 -> nbits=4 -> len=33): 8 + 33 = 41 < 64!
        emit_lit(&mut p, 266);
        p.push(0, 4); // extra bits for code 266 -> len=33
        p.push(1, 1); // dist sym 4 (base 5)
        p.push(1, 1); // dist extra = 1 -> dist_code = 6 ((2,0) -> d=2, tests overlap!)
        // Remaining 64 - 41 = 23 pixels at pos = 41
        for i in 41..64 {
            emit_lit(&mut p, i & 1);
        }
        codes.clear();
        let bs = p.finish();
        assert_eq!(decode_vp8l_rgba(&bs).unwrap().0, 16);
    }

    // 3. Exercise `apply_predictor_mid_tile` (`decode_vp8l_rgba`) AND `decode_alpha_u8_predictor_row` (`decode_alph` with ONLY `[Predictor]`, without mode 11!).
    //    Width = 65..=68 (`size_bits = 2`, `tile_w = 4`), `17` tiles across so `tx = 1..15` hit `mid_tile` and `tx = 16` hits `x1 == n`!
    for &(w, h, last_mode) in &[(68u32, 6u32, 0u8), (65, 3, 5), (65, 3, 9), (65, 3, 10)] {
        let grid_w = w.div_ceil(4) as usize; // 17
        let grid_h = h.div_ceil(4) as usize; // 1 or 2

        let build_pred_stream = |with_hdr: bool, allow_11: bool| -> Vec<u8> {
            let mut p = LsbBitPacker::new();
            if with_hdr {
                p.push(0x2F, 8);
                p.push(w - 1, 14);
                p.push(h - 1, 14);
                p.push(0, 1);
                p.push(0, 3);
            }
            p.push(1, 1); // transform present
            p.push(0, 2); // Predictor
            p.push(0, 3); // size_bits = 2 (tile_w = 4)
            p.push(0, 1); // grid: no cache
            // Use pow2 16-sym normal code on G so modes 0..=15 all appear!
            let g_grid_codes = pack_pow2_normal(&mut p, 4, 280);
            pack_single_sym(&mut p, 0); // R
            pack_single_sym(&mut p, 0); // B
            pack_single_sym(&mut p, 255); // A
            pack_single_sym(&mut p, 1); // D
            for gy in 0..grid_h {
                for gx in 0..grid_w {
                    let mut m = if gx + 1 == grid_w {
                        last_mode
                    } else {
                        ((gx + gy * 3) % 16) as u8
                    };
                    if !allow_11 && m == 11 {
                        m = 12;
                    }
                    let (c, l) = g_grid_codes[usize::from(m)];
                    p.push(c, l);
                }
            }
            p.push(0, 1); // end transforms
            p.push(0, 1); // image: no cache
            p.push(0, 1); // no meta
            pack_simple2_sym(&mut p, 3, 7); // G
            pack_single_sym(&mut p, 1); // R
            pack_single_sym(&mut p, 2); // B
            pack_single_sym(&mut p, 255); // A
            pack_single_sym(&mut p, 1); // D
            for i in 0..(w * h) {
                p.push(i & 1, 1);
            }
            p.finish()
        };

        let full_vp8l = build_pred_stream(true, true);
        let (dw, dh, _, out) = decode_vp8l_rgba(&full_vp8l).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(out.len(), (w * h * 4) as usize);

        let raw_stream_no11 = build_pred_stream(false, false);
        let mut alph_payload = Vec::with_capacity(1 + raw_stream_no11.len());
        alph_payload.push(0x01); // method=1 (VP8L), filtering=0, preprocessing=0
        alph_payload.extend_from_slice(&raw_stream_no11);
        let a_plane = decode_alph(&alph_payload, w, h).unwrap();
        assert_eq!(a_plane.len(), (w * h) as usize);
    }

    // 4. Exercise `decode_alph` with VP8L containing `[SubtractGreen]` (fallback path in `decode_vp8l_alpha`).
    {
        let mut p = LsbBitPacker::new();
        p.push(1, 1);
        p.push(2, 2); // SubtractGreen
        p.push(0, 1); // end transforms
        p.push(0, 1);
        p.push(0, 1);
        pack_simple2_sym(&mut p, 10, 20);
        pack_simple2_sym(&mut p, 1, 2);
        pack_simple2_sym(&mut p, 3, 4);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        for _ in 0..8 {
            p.push(0, 1);
            p.push(1, 1);
            p.push(0, 1);
        }
        let mut alph = vec![0x01u8];
        alph.extend_from_slice(&p.finish());
        assert_eq!(decode_alph(&alph, 4, 2).unwrap().len(), 8);
    }
}

#[test]
fn test_vp8l_coverage_meta_encoder_large_and_palette() {
    // 1. Trigger `meta_prefix` clustering + `CrossColor` + multi-predictor + cache tokens:
    //    Heterogeneous multi-region images (256x256 RGB & RGBA at level 4, and 512x512 RGBA at level 5 -> hbits=6).
    for &(w, h, level, is_rgba) in &[
        (256u32, 256u32, 4u8, false),
        (256u32, 256u32, 4u8, true),
        (512u32, 512u32, 5u8, true),
    ] {
        let mut buf = vec![0u8; (w * h * if is_rgba { 4 } else { 3 }) as usize];
        for y in 0..h {
            for x in 0..w {
                let (cr, cg, cb, ca) = if x < w / 2 && y < h / 2 {
                    // Smooth noisy gradient (Predictor + CrossColor)
                    (
                        ((x * 3 + y * 5) & 0xFF) as u8,
                        ((x * 7 + y * 2) & 0xFF) as u8,
                        (((x * 11) ^ (y * 13)) & 0xFF) as u8,
                        255u8,
                    )
                } else if x >= w / 2 && y < h / 2 {
                    // Quantized pseudo-random palette/hashable patches (color cache friendly!)
                    let v = ((x / 3) ^ (y / 3)) % 17;
                    (
                        (v * 15) as u8,
                        ((v * 29) & 0xFF) as u8,
                        ((v * 43) & 0xFF) as u8,
                        if is_rgba {
                            200u8.wrapping_sub((v * 7) as u8)
                        } else {
                            255
                        },
                    )
                } else if x < w / 2 {
                    // High-contrast vertical stripes + translucent gradient alpha
                    let v = if x % 2 == 0 { 240u8 } else { 12u8 };
                    (v, 255 - v, ((x + y) & 0xFF) as u8, ((x ^ y) & 0xFF) as u8)
                } else {
                    // Checkerboard / diagonal edges
                    let s = (x.wrapping_mul(73) ^ y.wrapping_mul(151)) as u8;
                    (
                        s,
                        s.rotate_left(3),
                        s.rotate_left(5),
                        ((y * 5) & 0xFF) as u8,
                    )
                };
                if is_rgba {
                    let idx = ((y * w + x) * 4) as usize;
                    buf[idx] = cr;
                    buf[idx + 1] = cg;
                    buf[idx + 2] = cb;
                    buf[idx + 3] = ca;
                } else {
                    let idx = ((y * w + x) * 3) as usize;
                    buf[idx] = cr;
                    buf[idx + 1] = cg;
                    buf[idx + 2] = cb;
                }
            }
        }
        let cfg = Vp8lEncodeConfig { level, exact: true };
        if is_rgba {
            let enc = encode_vp8l_rgba(&buf, w, h, (w * 4) as usize, &cfg).unwrap();
            let (dw, dh, _, dec) = decode_vp8l_rgba(&enc).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec, buf);
        } else {
            let enc = encode_vp8l_rgb(&buf, w, h, (w * 3) as usize, &cfg).unwrap();
            let (dw, dh, dec) = decode_vp8l_rgb(&enc).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec, buf);
        }
    }

    // 2. >1MP VP8L distance frequency & roundtrip check (`1025 * 1025 = 1_050_625 > 1_048_576`).
    {
        let w = 1025u32;
        let h = 1025u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        // Put high-entropy non-repeating top and bottom rows so matches don't collapse trivially,
        // plus one exact copy of row 0..3 at row 1020..1023 (distance ~ 1,045,500 > 1,048,456 boundary test).
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                let seed = x
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(y.wrapping_mul(2_246_822_519));
                rgb[idx] = (seed >> 24) as u8;
                rgb[idx + 1] = (seed >> 16) as u8;
                rgb[idx + 2] = (seed >> 8) as u8;
            }
        }
        let row_bytes = (w * 3) as usize;
        let (head, rest) = rgb.split_at_mut(row_bytes * 2);
        let tail_start = (1022 * row_bytes) - (row_bytes * 2);
        rest[tail_start..tail_start + row_bytes * 2].copy_from_slice(head);

        let enc = encode_vp8l_rgb(
            &rgb,
            w,
            h,
            row_bytes,
            &Vp8lEncodeConfig {
                level: 2,
                exact: false,
            },
        )
        .unwrap();
        let (dw, dh, dec) = decode_vp8l_rgb(&enc).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(dec, rgb);
    }

    // 3. Unaligned 17x7 ColorIndexing (`2, 4, 16, 200` colors -> 1/2/4/8 bpp) roundtrip AND
    //    crafted `[Predictor, ColorIndexing]` / `[CrossColor, ColorIndexing]` / `[SubtractGreen, ColorIndexing]`
    //    preceding ColorIndexing (`SAFE-S1T06-001` & `SPEC-S1T06-002`).
    for pal_count in [2usize, 4, 16, 200] {
        let w = 17u32;
        let h = 7u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            let p = i % pal_count;
            rgba[i * 4] = ((p * 17) & 0xFF) as u8;
            rgba[i * 4 + 1] = ((p * 37) & 0xFF) as u8;
            rgba[i * 4 + 2] = ((p * 73) & 0xFF) as u8;
            rgba[i * 4 + 3] = 255;
        }
        let enc = encode_vp8l_rgba(
            &rgba,
            w,
            h,
            (w * 4) as usize,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        let (dw, dh, _, dec) = decode_vp8l_rgba(&enc).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(dec, rgba);
    }

    // Crafted `[Predictor(tile_w=4), ColorIndexing(1bpp -> width 17 packed to 3)]`
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(16, 14); // w=17
        p.push(2, 14); // h=3
        p.push(0, 1);
        p.push(0, 3);
        p.push(1, 1); // Transform 1: Predictor on packed_w = 3
        p.push(0, 2);
        p.push(0, 3); // size_bits = 2 -> 1x1 predictor tile!
        p.push(0, 1);
        pack_single_sym(&mut p, 1); // mode 1 (left)
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        p.push(1, 1); // Transform 2: ColorIndexing (size = 2 -> 1bpp -> packed_w = ceil(17/8) = 3)
        p.push(3, 2);
        p.push(1, 8); // color_table_size - 1 = 1 -> 2 colors
        p.push(0, 1);
        pack_simple2_sym(&mut p, 0, 10); // G palette entries (delta-coded)
        pack_single_sym(&mut p, 20);
        pack_single_sym(&mut p, 30);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        p.push(0, 1); // pal0: G=0
        p.push(1, 1); // pal1: G=10
        p.push(0, 1); // end transforms
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        pack_single_sym(&mut p, 0x01); // G residual = 1 -> triggers non-zero packed index after Predictor!
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        let bs = p.finish();
        let (dw, dh, _, dec) = decode_vp8l_rgba(&bs).unwrap();
        assert_eq!((dw, dh), (17, 3));
        assert_eq!(dec.len(), 17 * 3 * 4);
    }
}

#[test]
fn test_vp8l_coverage_validate_only_and_bitstream_errors() {
    // 1. Unreferenced Huffman group in meta-Huffman VP8L (`entropy_img` uses `Simple2([0, 2])` with all pixels=0 -> group 1 skipped/validate_only!).
    for mode in 0u8..=3 {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(7, 14); // 8x8
        p.push(7, 14);
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1); // no transforms
        p.push(0, 1); // no cache
        p.push(1, 1); // meta = 1
        p.push(0, 3); // hbits = 2 -> 2x2 grid
        p.push(0, 1); // no cache
        pack_simple2_sym(&mut p, 0, 2); // G: group 0 or 2 -> 3 groups total (group 1 unused!)
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        for i in 0..4u32 {
            p.push(u32::from(i != 0), 1); // tile 0 -> group 0, tiles 1..3 -> group 2
        }

        // Group 0 (used)
        for _ in 0..4 {
            pack_single_sym(&mut p, 10);
        }
        pack_single_sym(&mut p, 1);

        // Group 1 (UNREFERENCED -> goes through `validate_only`!)
        match mode {
            0 => {
                // Valid single-sym normal code + valid 2-sym
                pack_pow2_normal(&mut p, 2, 280);
                pack_single_sym(&mut p, 0);
                pack_single_sym(&mut p, 0);
                pack_single_sym(&mut p, 255);
                pack_single_sym(&mut p, 1);
            }
            1 => {
                // Invalid Kraft violation in unused group 1 (all len=1 across 4 symbols via 2 tokens!)
                let mut bl = [0u8; 19];
                bl[1] = 1;
                bl[16] = 1;
                let bc = assign_test_codes(&bl);
                p.push(0, 1);
                p.push(5, 4); // num_cl=9 (includes 16)
                for &s in &TEST_CL_ORDER[..9] {
                    p.push(u32::from(bl[s]), 3);
                }
                p.push(1, 1);
                p.push(0, 3);
                p.push(0, 2); // max_symbol = 2 tokens
                p.push(bc[1].0, bc[1].1);
                p.push(bc[16].0, bc[16].1);
                p.push(0, 2); // repeat len=1 x 3 -> 4 ones -> Kraft > 1!
                for _ in 0..4 {
                    pack_single_sym(&mut p, 0);
                }
            }
            2 => {
                // Invalid empty code (all 280 zeros via code 18 + 0) in unused group 1
                let mut bl = [0u8; 19];
                bl[18] = 1;
                bl[0] = 1;
                let bc = assign_test_codes(&bl);
                p.push(0, 1);
                p.push(0, 4); // num_cl = 4 (17, 18, 0, 1)
                for &s in &TEST_CL_ORDER[..4] {
                    p.push(u32::from(bl[s]), 3);
                }
                p.push(0, 1); // use_max_sym = 0
                for _ in 0..2 {
                    p.push(bc[18].0, bc[18].1);
                    p.push(127, 7); // 138 zeros x 2 = 276
                }
                for _ in 0..4 {
                    p.push(bc[0].0, bc[0].1); // + 4 = 280 zeros
                }
            }
            _ => {
                // sym1 >= alphabet_size in unused group 1
                p.push(1, 1);
                p.push(1, 1);
                p.push(0, 1);
                p.push(0, 1);
                p.push(255, 8); // sym1 = 255 >= 40 (distance alphabet!) -> test on distance code below
                for _ in 0..4 {
                    pack_single_sym(&mut p, 0);
                }
            }
        }

        // Group 2 (used)
        for _ in 0..4 {
            pack_single_sym(&mut p, 20);
        }
        pack_single_sym(&mut p, 1);

        let bs = p.finish();
        let res = decode_vp8l_rgba(&bs);
        if mode == 0 {
            assert_eq!(res.unwrap().0, 8);
            // Also test `max_pixels` limit + LUT budget exceeded via `decode_with_options`!
            let riff = wrap_riff(&make_chunk(VP8L_FOURCC, &bs));
            assert!(matches!(
                decode_with_options(
                    &riff,
                    PixelFormat::Rgba,
                    &DecodeOptions {
                        max_pixels: 4,
                        ..DecodeOptions::default()
                    }
                ),
                Err(WebpError::AllocationLimitExceeded(_))
            ));
        } else if mode == 1 || mode == 2 {
            assert!(res.is_err());
        } else {
            // For mode 3, R/B/A have alphabet_size = 256 so 255 was valid; now test sym1 = 255 on distance (alphabet 40)!
            let mut p_d = LsbBitPacker::new();
            p_d.push(0x2F, 8);
            p_d.push(0, 14);
            p_d.push(0, 14);
            p_d.push(0, 1);
            p_d.push(0, 3);
            p_d.push(0, 1);
            p_d.push(0, 1);
            p_d.push(0, 1);
            for _ in 0..4 {
                pack_single_sym(&mut p_d, 0);
            }
            pack_simple2_sym(&mut p_d, 0, 255); // dist alphabet is 40 -> 255 >= 40!
            assert!(decode_vp8l_rgba(&p_d.finish()).is_err());
        }
    }

    // 2. Direct LZ77 & prefix header error branches (`dist_code == 0`, `dist > pos`, `pos + len > total`,
    //    `dist > 1_048_456`, cache symbol without cache, cache_idx OOB, `use_max_sym` overflow).
    let make_lz_err = |cache_bits: Option<u8>, g_sym: usize, d_code_bits: Option<(u32, u8)>| {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(1, 14); // 2x2
        p.push(1, 14);
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        if let Some(cb) = cache_bits {
            p.push(1, 1);
            p.push(u32::from(cb), 4);
        } else {
            p.push(0, 1);
        }
        p.push(0, 1);
        let syms = [0, g_sym, g_sym.max(1) + 1, g_sym.max(1) + 2];
        let gc = pack_sparse_4sym_normal(&mut p, syms);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        p.push(gc[0].1, gc[0].2); // pos=0 literal
        p.push(gc[1].1, gc[1].2); // trigger g_sym at pos=1
        if let Some((dc, db)) = d_code_bits {
            p.push(dc, db);
        }
        decode_vp8l_rgba(&p.finish())
    };
    assert!(make_lz_err(None, 260, Some((0, 1))).is_err()); // pos=1 + len=5 > total_pixels=4
    // dist_code == 0 -> construct distance=0 by 2D distance map (0, 1) on pos=1 where width=10 -> d = 10 > pos(1)!
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(9, 14); // w=10
        p.push(0, 14); // h=1
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        let gc = pack_sparse_4sym_normal(&mut p, [0, 256, 260, 266]);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0); // distance code 0 -> dist_code = 1 -> 2D map (0,1) -> 10 > pos(1)!
        p.push(gc[0].1, gc[0].2);
        p.push(gc[1].1, gc[1].2); // dist = 10 > 1 -> OOB error!
        assert!(decode_vp8l_rgba(&p.finish()).is_err());
    }
    // `dist_code = 1_048_577 + 120` exceeds `1_048_456` / image size -> error!
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(1, 14);
        p.push(1, 14);
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        let gc = pack_sparse_4sym_normal(&mut p, [0, 256, 257, 258]);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 39); // dist_sym = 39 -> 18 extra bits!
        p.push(gc[0].1, gc[0].2);
        p.push(gc[1].1, gc[1].2);
        p.push(0x3_FFFF, 18); // huge dist_code > total_pixels -> OOB error!
        assert!(decode_vp8l_rgba(&p.finish()).is_err());
    }
    assert!(make_lz_err(None, 280, None).is_err()); // cache symbol without cache
    assert!(make_lz_err(Some(1), 283, None).is_err()); // cache_bits=1 (size=2), cache_idx=3 >= 2 -> OOB!

    // `use_max_sym` exceeds alphabet_size (`max_symbol = 6 > 5`)
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(0, 14);
        p.push(0, 14);
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1); // normal
        p.push(15, 4); // 19 cl
        for _ in 0..19 {
            p.push(0, 3);
        }
        p.push(1, 1); // use_max_sym = 1
        p.push(7, 3); // length_nbits = 16
        p.push(500, 16); // max_symbol = 502 > 280 -> error!
        assert!(decode_vp8l_rgba(&p.finish()).is_err());
    }
}

#[rustfmt::skip]
const TEST_COEFF_UPDATE_PROBS: [u8; 1056] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 241, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 249, 253, 253, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255, 234, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 254, 253, 255, 254, 255, 255, 255, 255, 255,
    255, 250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 217, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255, 234, 250,
    241, 250, 253, 255, 253, 254, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238,
    253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 247, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255,
    255, 255, 255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255,
    255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254, 255, 255, 255, 255,
    255, 255, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255, 248, 254,
    249, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 253, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252,
    254, 251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 254, 252, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 253, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 249, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

#[test]
fn test_round1_misc_coverage_vp8_sharpyuv_riff_lib_bool() {
    // 1. bool_coder `read_flag` across [0x00], [0x80], [0xFF] + signed/literal
    for byte in [0x00u8, 0x80, 0xFF] {
        let buf = [byte; 16];
        let mut br = Vp8BitReader::new(&buf).unwrap();
        for _ in 0..16 {
            let _ = br.read_flag();
            let _ = br.read_bit(1);
            let _ = br.read_bit(255);
        }
        let _ = br.read_signed(4);
        let _ = br.read_literal(5);
    }

    // 2. sharpyuv: invalid YuvMatrix bounds + non-fancy upsample on odd 17x13 frame (RGB & RGBA)
    let mut bad_m = YuvMatrix::WEBP;
    bad_m.y_min = 240;
    let bad_cfg = SharpYuvConfig {
        matrix: bad_m,
        ..SharpYuvConfig::default()
    };
    let rgb17 = vec![120u8; 17 * 13 * 3];
    assert!(rgb_to_yuv420_sharp(&rgb17, 17, 13, 17 * 3, &bad_cfg).is_err());
    bad_m.y_min = 16;
    bad_m.uv_min = 250;
    let bad_cfg2 = SharpYuvConfig {
        matrix: bad_m,
        ..SharpYuvConfig::default()
    };
    assert!(rgb_to_yuv420_sharp(&rgb17, 17, 13, 17 * 3, &bad_cfg2).is_err());

    let yuv17 = Yuv420Frame::new(17, 13).unwrap();
    assert_eq!(yuv420_to_rgb(&yuv17, false).unwrap().len(), 17 * 13 * 3);
    assert_eq!(
        yuv420_to_rgba(&yuv17, None, false).unwrap().len(),
        17 * 13 * 4
    );
    assert_eq!(
        yuv420_to_rgba(&yuv17, Some(&[200u8; 17 * 13]), false)
            .unwrap()
            .len(),
        17 * 13 * 4
    );

    // 3. riff: `mux_vp8` & `mux_vp8l` with odd-length `iccp`, `exif`, `xmp` + alpha
    let vp8_raw = encode_vp8_rgb(
        &vec![90u8; 16 * 16 * 3],
        16,
        16,
        48,
        &Vp8EncodeConfig::default(),
    )
    .unwrap();
    let alph_raw = encode_alph(&vec![255u8; 16 * 16], 16, 16, AlphaFilter::None, true).unwrap();
    let vp8l_raw = encode_vp8l_rgb(
        &vec![90u8; 16 * 16 * 3],
        16,
        16,
        48,
        &Vp8lEncodeConfig::default(),
    )
    .unwrap();
    let mux_opts = MuxOptions {
        iccp: Some(b"ICC"),
        exif: Some(b"EXIF1"),
        xmp: Some(b"XMP"),
    };
    let muxed_lossy = mux_vp8(&vp8_raw, Some(&alph_raw), 16, 16, &mux_opts).unwrap();
    let d_lossy = demux_webp(&muxed_lossy).unwrap();
    assert!(d_lossy.iccp.is_some() && d_lossy.exif.is_some() && d_lossy.xmp.is_some());
    assert_eq!(decode_rgba(&muxed_lossy).unwrap().0, 16);

    let muxed_lossless = mux_vp8l(&vp8l_raw, 16, 16, false, &mux_opts).unwrap();
    let d_ll = demux_webp(&muxed_lossless).unwrap();
    assert!(d_ll.iccp.is_some() && d_ll.exif.is_some() && d_ll.xmp.is_some());
    assert_eq!(decode_rgb(&muxed_lossless).unwrap().0, 16);

    // 4. lib: `encode_with_options` Rgba + SharpYUV + `encode_lossy_rgba` + error paths
    let rgba16 = vec![128u8; 16 * 16 * 4];
    let sharp_rgba_webp = encode_with_options(
        &rgba16,
        16,
        16,
        64,
        PixelFormat::Rgba,
        &EncodeOptions {
            use_sharp_yuv: true,
            quality: 80.0,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    assert!(probe_info(&sharp_rgba_webp).unwrap().has_alpha);
    assert!(encode_lossy_rgba(&[0; 3], 1, 1, 80.0).is_err());
    assert!(
        encode_with_options(
            &rgba16,
            16,
            16,
            64,
            PixelFormat::Rgba,
            &EncodeOptions {
                quality: 101.0,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        decode_with_options(
            &sharp_rgba_webp,
            PixelFormat::Rgba,
            &DecodeOptions {
                max_pixels: 8,
                ..DecodeOptions::default()
            }
        )
        .is_err()
    );

    // 5. vp8: ALPH `preprocessing > 1` (0x20, 0x30) rejection + short alpha len + truncated VP8 +
    //    B_PRED with `skip = true` (`decode_i4x4_y_mb_border`) + rightmost `sub_x == 3` with `B_LD_PRED (6)`.
    assert!(decode_alph(&[0x20, 0], 1, 1).is_err());
    assert!(decode_alph(&[0x30, 0], 1, 1).is_err());
    assert!(decode_alph(&[0x00, 1, 2], 4, 4).is_err()); // uncompressed ALPH too short

    // Crafted 32x32 (4 MBs) VP8 keyframe: `mb_no_skip_coeff = 1`, `skip = 1`, `y_mode = B_PRED`, sub_x==3 -> `B_LD_PRED (6)`.
    let mut p0 = Vp8BitWriter::new();
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_bit(1, 128); // seg_enabled=1
    p0.write_bit(1, 128); // update_seg_map=1
    p0.write_bit(0, 128); // update_data=0
    p0.write_bit(0, 128);
    p0.write_bit(0, 128);
    p0.write_bit(0, 128); // seg_probs default 255
    p0.write_bit(0, 128);
    p0.write_literal(5, 6); // lf_level = 5
    p0.write_literal(0, 3);
    p0.write_bit(1, 128); // lf_delta_enabled = 1
    p0.write_bit(1, 128); // update = 1
    p0.write_bit(1, 128);
    p0.write_signed(-10, 6); // ref_lf_deltas[0] = -10 -> eff_lf <= 0 (`vp8.rs:2029`)
    for _ in 0..7 {
        p0.write_bit(0, 128);
    }
    p0.write_literal(0, 2); // 1 DCT partition
    p0.write_literal(10, 7);
    for _ in 0..6 {
        p0.write_bit(0, 128);
    }
    for &up_prob in &TEST_COEFF_UPDATE_PROBS {
        p0.write_bit(0, up_prob);
    }
    p0.write_flag(true); // mb_no_skip_coeff = 1
    p0.write_literal(128, 8); // prob_skip_false
    let bmode_tree: [i8; 18] = [
        0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -4, -5, -6, 14, -7, 16, -8, -9,
    ];
    let bprobs_0_0: [u8; 9] = [231, 120, 48, 89, 115, 113, 120, 152, 112];
    for mb_idx in 0..4usize {
        p0.write_bit(0, 255); // seg_id = 0
        p0.write_bit(0, 255);
        p0.write_bit(1, 128); // skip = true!
        p0.write_bit(0, 145); // B_PRED (y_mode = 4)
        for sy in 0..4 {
            for sx in 0..4 {
                if mb_idx == 3 && sy == 3 && sx == 3 {
                    // `above = 0, left = 0`, `mb_x = 1 == mb_w - 1`, `sy = 3`, `sx = 3` -> `vp8.rs:1051-1052`!
                    p0.write_tree(&bmode_tree, &bprobs_0_0, 6).unwrap();
                } else {
                    p0.write_bit(0, 231);
                }
            }
        }
        p0.write_bit(0, 142); // UV DC_PRED
    }
    let p0_bytes = p0.finish();
    let tag = (1u32 << 4) | ((p0_bytes.len() as u32) << 5);
    let mut skip_bpred_vp8 = Vec::new();
    skip_bpred_vp8.extend_from_slice(&tag.to_le_bytes()[0..3]);
    skip_bpred_vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    skip_bpred_vp8.extend_from_slice(&32u16.to_le_bytes());
    skip_bpred_vp8.extend_from_slice(&32u16.to_le_bytes());
    skip_bpred_vp8.extend_from_slice(&p0_bytes);
    skip_bpred_vp8.push(0); // minimal token partition (skipped MBs read 0 bits!)
    assert_eq!(decode_vp8_yuv(&skip_bpred_vp8, false).unwrap().width, 32);

    // Truncated VP8 partition 0 & truncated token partition rejection (`SAFE-S1T06-008`)
    assert!(decode_vp8_yuv(&vp8_raw[..vp8_raw.len() - 4], false).is_err());
    assert!(decode_vp8_yuv(&skip_bpred_vp8[..12], false).is_err());
}

#[test]
fn test_vp8l_coverage_cold_tail_transforms_and_api_edges() {
    // 1. Trigger `bits < 15` (both `rpos <= fast_end` AND `decode_alpha_sym_cold<false/true>`) using
    //    5-bit prefix steps (`gcd(5, 64) == 1` visits every mod-64 bit alignment!) followed by
    //    alternating 12-bit (`sym 2` x 4) and 44-bit (`sym 10` x 4) pixels!
    for has_cache in [false, true] {
        for phase in 0..64usize {
            let mut p = LsbBitPacker::new();
            p.push(0x2F, 8);
            p.push(15, 14); // w=16
            p.push(15, 14); // h=16
            p.push(1, 1); // has_alpha
            p.push(0, 3);
            p.push(0, 1); // no transforms
            if has_cache {
                p.push(1, 1);
                p.push(2, 4);
            } else {
                p.push(0, 1);
            }
            p.push(0, 1); // no meta
            let gc = pack_deep_12sym_code(&mut p);
            let rc = pack_deep_12sym_code(&mut p);
            let bc = pack_deep_12sym_code(&mut p);
            let ac = pack_deep_12sym_code(&mut p);
            pack_single_sym(&mut p, 1);
            for px_idx in 0..256usize {
                if px_idx < phase {
                    // 1+2+1+1 = 5 bits to sweep all 64 alignments mod 64
                    p.push(gc[0].0, gc[0].1);
                    p.push(rc[1].0, rc[1].1);
                    p.push(bc[0].0, bc[0].1);
                    p.push(ac[0].0, ac[0].1);
                } else {
                    let sym = if (px_idx - phase).is_multiple_of(2) {
                        2 // 3+3+3+3 = 12 bits -> drops 57..=59 to 45..=47
                    } else {
                        10 // 11+11+11 = 33 bits on G+R+B -> drops 45..=47 to 12..=14 < 15!
                    };
                    p.push(gc[sym].0, gc[sym].1);
                    p.push(rc[sym].0, rc[sym].1);
                    p.push(bc[sym].0, bc[sym].1);
                    p.push(ac[sym].0, ac[sym].1);
                }
            }
            let bs = p.finish();
            let (dw, dh, _, out) = decode_vp8l_rgba(&bs).unwrap();
            assert_eq!((dw, dh), (16, 16));
            assert_eq!(out.len(), 16 * 16 * 4);
        }
    }

    // 2. Tiny `4x2` (`< 16` bytes -> `has_fast == false`) forcing `decode_lz77_tail_slow` across all 4 `LIT_KIND`s + cache + match!
    for has_cache in [false, true] {
        for lit_kind in [0u8, 1, 2, 3] {
            let mut p = LsbBitPacker::new();
            p.push(0x2F, 8);
            p.push(3, 14); // w=4
            p.push(1, 14); // h=2 (8 pixels)
            p.push(1, 1);
            p.push(0, 3);
            p.push(0, 1);
            if has_cache {
                p.push(1, 1);
                p.push(1, 4);
            } else {
                p.push(0, 1);
            }
            p.push(0, 1);
            let syms = if has_cache {
                [0, 1, 256, 280]
            } else {
                [0, 1, 2, 256]
            };
            let gc = pack_sparse_4sym_normal(&mut p, syms);
            match lit_kind {
                0 => {
                    pack_simple2_sym(&mut p, 1, 2);
                    pack_simple2_sym(&mut p, 3, 4);
                    pack_simple2_sym(&mut p, 5, 6);
                }
                1 => {
                    pack_simple2_sym(&mut p, 1, 2);
                    pack_simple2_sym(&mut p, 3, 4);
                    pack_single_sym(&mut p, 255);
                }
                2 => {
                    pack_single_sym(&mut p, 1);
                    pack_single_sym(&mut p, 3);
                    pack_single_sym(&mut p, 255);
                }
                _ => {
                    pack_single_sym(&mut p, 0);
                    pack_single_sym(&mut p, 0);
                    pack_simple2_sym(&mut p, 5, 6);
                }
            }
            pack_single_sym(&mut p, 1); // dist=1
            for pos in 0..8usize {
                if has_cache && pos == 6 {
                    p.push(gc[3].1, gc[3].2); // cache slot 0 in tail_slow
                } else if pos == 4 {
                    let lz = if has_cache { gc[2] } else { gc[3] };
                    p.push(lz.1, lz.2); // copy len=1 dist=1 in tail_slow
                } else {
                    p.push(gc[pos & 1].1, gc[pos & 1].2);
                    match lit_kind {
                        0 => {
                            p.push(0, 1);
                            p.push(1, 1);
                            p.push(0, 1);
                        }
                        1 => {
                            p.push(0, 1);
                            p.push(1, 1);
                        }
                        2 => {}
                        _ => p.push(1, 1),
                    }
                }
            }
            assert_eq!(decode_vp8l_rgba(&p.finish()).unwrap().0, 4);
        }
    }

    // 3. Exercise all `apply_inverse_transforms` combinations + `width == 1` predictor +
    //    `decode_vp8l_alpha` `[]` (no transforms) and `ALPH` `Predictor` `1x3` / `4x4`.
    let transform_combos: &[&[u8]] = &[
        &[1],       // CrossColor
        &[0, 1],    // Predictor + CrossColor
        &[0, 2],    // Predictor + SubtractGreen
        &[1, 2],    // CrossColor + SubtractGreen
        &[0, 1, 2], // Predictor + CrossColor + SubtractGreen
        &[2, 1, 0], // Reversed fallback
    ];
    for &combo in transform_combos {
        for &(w, h) in &[(16u32, 4u32), (1u32, 3u32)] {
            let mut p = LsbBitPacker::new();
            p.push(0x2F, 8);
            p.push(w - 1, 14);
            p.push(h - 1, 14);
            p.push(0, 1);
            p.push(0, 3);
            for &tr in combo {
                p.push(1, 1);
                p.push(u32::from(tr), 2);
                if tr == 0 || tr == 1 {
                    p.push(0, 3); // size_bits = 2 -> 4x4 tiles
                    p.push(0, 1); // no cache
                    pack_single_sym(&mut p, 2); // G=2 (mode 2 / cross green)
                    pack_single_sym(&mut p, 3);
                    pack_single_sym(&mut p, 4);
                    pack_single_sym(&mut p, 255);
                    pack_single_sym(&mut p, 1);
                }
            }
            p.push(0, 1); // end transforms
            p.push(0, 1); // no cache
            p.push(0, 1); // no meta
            pack_single_sym(&mut p, 10);
            pack_single_sym(&mut p, 20);
            pack_single_sym(&mut p, 30);
            pack_single_sym(&mut p, 255);
            pack_single_sym(&mut p, 1);
            assert_eq!(decode_vp8l_rgba(&p.finish()).unwrap().0, w);
        }
    }

    // `decode_alph` with VP8L `[]` (no transforms -> covers `vp8l.rs:2671-2673` closure!) and `1x3` / `4x4` `[Predictor]`
    {
        let mut p_empty = LsbBitPacker::new();
        p_empty.push(0, 1); // end transforms ([])
        p_empty.push(0, 1); // no cache
        p_empty.push(0, 1); // no meta
        pack_simple2_sym(&mut p_empty, 11, 22);
        pack_single_sym(&mut p_empty, 0);
        pack_single_sym(&mut p_empty, 0);
        pack_single_sym(&mut p_empty, 255);
        pack_single_sym(&mut p_empty, 1);
        for i in 0..16u32 {
            p_empty.push(i & 1, 1);
        }
        let mut alph_empty = vec![0x01u8];
        alph_empty.extend_from_slice(&p_empty.finish());
        assert_eq!(decode_alph(&alph_empty, 4, 4).unwrap().len(), 16);

        for mode in [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13] {
            for &(aw, ah) in &[(1u32, 3u32), (4u32, 4u32)] {
                let mut p_ap = LsbBitPacker::new();
                p_ap.push(1, 1);
                p_ap.push(0, 2); // Predictor
                p_ap.push(0, 3); // size_bits = 2
                p_ap.push(0, 1);
                pack_single_sym(&mut p_ap, u16::from(mode));
                pack_single_sym(&mut p_ap, 0);
                pack_single_sym(&mut p_ap, 0);
                pack_single_sym(&mut p_ap, 255);
                pack_single_sym(&mut p_ap, 1);
                p_ap.push(0, 1);
                p_ap.push(0, 1);
                p_ap.push(0, 1);
                pack_single_sym(&mut p_ap, 5);
                pack_single_sym(&mut p_ap, 0);
                pack_single_sym(&mut p_ap, 0);
                pack_single_sym(&mut p_ap, 255);
                pack_single_sym(&mut p_ap, 1);
                let mut alph_ap = vec![0x01u8];
                alph_ap.extend_from_slice(&p_ap.finish());
                assert_eq!(
                    decode_alph(&alph_ap, aw, ah).unwrap().len(),
                    (aw * ah) as usize
                );
            }
        }
    }

    // 4. Trigger ALL 14 predictor modes (`0..=13`) in encoder `apply_forward_predictor`, plus `eval_cache_bits_cost`
    //    `len == 1` cache match, and homogeneous `meta_prefix` cluster merging!
    {
        let tile_w = 64usize;
        let w = 14 * tile_w;
        let h = 64usize;
        let mut grid = vec![0u32; w * h];
        let pack_px = |ca: u8, cr: u8, cg: u8, cb: u8| -> u32 {
            (u32::from(ca) << 24) | (u32::from(cr) << 16) | (u32::from(cg) << 8) | u32::from(cb)
        };
        let avg2 = |p1: u32, p2: u32| -> u32 {
            let mut out = 0u32;
            for sh in [0u32, 8, 16, 24] {
                let c1 = (p1 >> sh) & 0xFF;
                let c2 = (p2 >> sh) & 0xFF;
                out |= ((c1 + c2) >> 1) << sh;
            }
            out
        };
        let clamp_full = |pl: u32, pt: u32, ptl: u32| -> u32 {
            let mut out = 0u32;
            for sh in [0u32, 8, 16, 24] {
                let c = i32::from(((pl >> sh) & 0xFF) as u8) + i32::from(((pt >> sh) & 0xFF) as u8)
                    - i32::from(((ptl >> sh) & 0xFF) as u8);
                out |= u32::from(c.clamp(0, 255) as u8) << sh;
            }
            out
        };
        let clamp_half = |pa: u32, ptl: u32| -> u32 {
            let mut out = 0u32;
            for sh in [0u32, 8, 16, 24] {
                let va = i32::from(((pa >> sh) & 0xFF) as u8);
                let vc = i32::from(((ptl >> sh) & 0xFF) as u8);
                out |= u32::from((va + (va - vc) / 2).clamp(0, 255) as u8) << sh;
            }
            out
        };
        let sel_pred = |pl: u32, pt: u32, ptl: u32| -> u32 {
            let mut pa = 0i32;
            let mut pb = 0i32;
            for sh in [0u32, 8, 16, 24] {
                let cl = i32::from(((pl >> sh) & 0xFF) as u8);
                let ct = i32::from(((pt >> sh) & 0xFF) as u8);
                let ctl = i32::from(((ptl >> sh) & 0xFF) as u8);
                let est = cl + ct - ctl;
                pa += (est - cl).abs();
                pb += (est - ct).abs();
            }
            if pa < pb { pl } else { pt }
        };

        for cy in 0..h {
            for mode in 0..14usize {
                let bx = mode * tile_w;
                if mode == 0 {
                    for dx in 0..tile_w {
                        grid[cy * w + bx + dx] = pack_px(255, 0, 0, 0);
                    }
                } else {
                    // Varied borders so non-matching predictor modes pay high error
                    for dx in 0..tile_w {
                        if cy == 0 || dx == 0 {
                            let gx = bx + dx;
                            let seed =
                                (gx.wrapping_mul(59) ^ cy.wrapping_mul(43)).wrapping_add(mode * 17);
                            let ca = 180 + ((seed >> 2) & 0x3F) as u8;
                            let cr = 40 + (seed & 0x7F) as u8;
                            let cg = 50 + ((seed.wrapping_mul(3)) & 0x7F) as u8;
                            let cb = 60 + ((seed.wrapping_mul(5)) & 0x7F) as u8;
                            grid[cy * w + gx] = pack_px(ca, cr, cg, cb);
                        }
                    }
                }
            }
            if cy > 0 {
                for mode in 1..14usize {
                    let bx = mode * tile_w;
                    for dx in 1..tile_w {
                        let gx = bx + dx;
                        let pl = grid[cy * w + gx - 1];
                        let pt = grid[(cy - 1) * w + gx];
                        let ptl = grid[(cy - 1) * w + gx - 1];
                        let ptr = if gx + 1 < w {
                            grid[(cy - 1) * w + gx + 1]
                        } else {
                            pt
                        };
                        grid[cy * w + gx] = match mode {
                            1 => pl,
                            2 => pt,
                            3 => ptr,
                            4 => ptl,
                            5 => avg2(avg2(pl, ptr), pt),
                            6 => avg2(pl, ptl),
                            7 => avg2(pl, pt),
                            8 => avg2(ptl, pt),
                            9 => avg2(pt, ptr),
                            10 => avg2(avg2(pl, ptl), avg2(pt, ptr)),
                            11 => sel_pred(pl, pt, ptl),
                            12 => clamp_full(pl, pt, ptl),
                            _ => clamp_half(avg2(pl, pt), ptl),
                        };
                    }
                }
            }
        }
        let mut rgba = Vec::with_capacity(w * h * 4);
        for &px in &grid {
            rgba.push((px >> 16) as u8);
            rgba.push((px >> 8) as u8);
            rgba.push(px as u8);
            rgba.push((px >> 24) as u8);
        }
        let enc = encode_vp8l_rgba(
            &rgba,
            w as u32,
            h as u32,
            w * 4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        let (dw, dh, _, dec) = decode_vp8l_rgba(&enc).unwrap();
        assert_eq!((dw, dh), (w as u32, h as u32));
        assert_eq!(dec, rgba);

        // Homogeneous 128x128 repeating small-patch RGBA triggering `eval_cache_bits_cost` `len == 1` cache match + meta cluster merge.
        let mut homo = vec![0u8; 128 * 128 * 4];
        for py in 0..128usize {
            for px_x in 0..128usize {
                let idx = (py * 128 + px_x) * 4;
                let v = (((px_x * 7) ^ (py * 13)) % 23) as u8;
                homo[idx] = v.wrapping_mul(11);
                homo[idx + 1] = if px_x % 3 == 2 {
                    v.wrapping_mul(11)
                } else {
                    v.wrapping_mul(19)
                };
                homo[idx + 2] = v.wrapping_mul(29);
                homo[idx + 3] = 200u8.wrapping_add(v);
            }
        }
        let enc_h = encode_vp8l_rgba(
            &homo,
            128,
            128,
            128 * 4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc_h).unwrap().3, homo);

        // Sparse-tile + dense-tile 128x128 triggering `ClusterHist::combined_cost` `act == 1` and `act == 2`!
        let mut mixed = vec![0u8; 128 * 128 * 4];
        for py in 0..128usize {
            for px_x in 0..128usize {
                let idx = (py * 128 + px_x) * 4;
                if py < 64 && px_x < 64 {
                    // Two distinct values across whole 64x64 quadrant (`act == 1` / `act == 2` in tile hists)
                    let v = if px_x % 2 == 0 { 10u8 } else { 200u8 };
                    mixed[idx] = v;
                    mixed[idx + 1] = 50;
                    mixed[idx + 2] = 50;
                    mixed[idx + 3] = 255;
                } else if py < 64 {
                    mixed[idx] = 77;
                    mixed[idx + 1] = 88;
                    mixed[idx + 2] = 99;
                    mixed[idx + 3] = 255;
                } else {
                    let s = ((px_x * 37) ^ (py * 91)).wrapping_add(px_x);
                    mixed[idx] = s as u8;
                    mixed[idx + 1] = (s >> 2) as u8;
                    mixed[idx + 2] = (s.wrapping_mul(3)) as u8;
                    mixed[idx + 3] = 200u8.wrapping_add((s & 0x1F) as u8);
                }
            }
        }
        let enc_m = encode_vp8l_rgba(
            &mixed,
            128,
            128,
            128 * 4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc_m).unwrap().3, mixed);
    }

    // 5. `lib.rs` & `riff.rs` remaining error branches
    let dummy_vp8 = encode_vp8_rgb(
        &vec![50u8; 16 * 16 * 3],
        16,
        16,
        48,
        &Vp8EncodeConfig::default(),
    )
    .unwrap();
    let dummy_vp8l = encode_vp8l_rgb(
        &vec![50u8; 16 * 16 * 3],
        16,
        16,
        48,
        &Vp8lEncodeConfig::default(),
    )
    .unwrap();
    let mut vp8x_p = Vec::from([0x10u8, 0, 0, 0]);
    vp8x_p.extend_from_slice(&15u32.to_le_bytes()[..3]);
    vp8x_p.extend_from_slice(&15u32.to_le_bytes()[..3]);
    let bad_alph_riff = wrap_riff(
        &[
            make_chunk(VP8X_FOURCC, &vp8x_p),
            make_chunk(ALPH_FOURCC, &[0x20, 0]),
            make_chunk(VP8_FOURCC, &dummy_vp8),
        ]
        .concat(),
    );
    assert!(
        decode_with_options(&bad_alph_riff, PixelFormat::Rgba, &DecodeOptions::default()).is_err()
    );

    assert!(encode_lossless_rgb(&[0], 1, 1, 6).is_err());
    assert!(webp_rs::encode_lossless_rgba(&[0], 1, 1, 6, false).is_err());
    assert!(webp_rs::encode_lossy_rgb(&[0], 1, 1, 75.0).is_err());
    assert!(
        encode_with_options(
            &[0; 3],
            0,
            1,
            0,
            PixelFormat::Rgb,
            &EncodeOptions {
                lossless: false,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 4],
            0,
            1,
            0,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: false,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 3],
            0,
            1,
            0,
            PixelFormat::Rgb,
            &EncodeOptions {
                lossless: true,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_with_options(
            &[0; 4],
            0,
            1,
            0,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: true,
                ..EncodeOptions::default()
            }
        )
        .is_err()
    );
    let has_meta_opts = MuxOptions {
        iccp: Some(b"a"),
        ..MuxOptions::default()
    };
    assert!(mux_vp8(&dummy_vp8, None, 0, 16, &has_meta_opts).is_err());
    assert!(mux_vp8(&dummy_vp8, None, (1 << 24) + 1, 16, &has_meta_opts).is_err());
    assert!(mux_vp8(&dummy_vp8, None, 16, 16, &MuxOptions::default()).is_ok());
    assert!(mux_vp8l(&dummy_vp8l, 0, 16, false, &has_meta_opts).is_err());
    assert!(mux_vp8l(&dummy_vp8l, (1 << 24) + 1, 16, false, &has_meta_opts).is_err());

    // 6. Standalone 32x32 mode 9 and mode 10 predictor tests (G=0, A=255 -> exact 0 residual) +
    //    VP8L invalid cache_bits (0, 12) + `lut_budget` exceeded (128x16 with 128 Huffman groups).
    for pred_mode in [9u8, 10] {
        let mut g32 = vec![0u32; 32 * 32];
        let avg2_rb = |p1: u32, p2: u32| -> u32 {
            let r = (((p1 >> 16) & 0xFF) + ((p2 >> 16) & 0xFF)) >> 1;
            let b = ((p1 & 0xFF) + (p2 & 0xFF)) >> 1;
            0xFF00_0000 | (r << 16) | b
        };
        for cy in 0..32usize {
            g32[cy * 32] = 0xFF00_0000
                | ((((cy * 97 + 13) & 0xFF) as u32) << 16)
                | (((cy * 173 + 59) & 0xFF) as u32);
            if cy == 0 {
                for (cx, cell) in g32.iter_mut().enumerate().take(32).skip(1) {
                    let cr = ((cx * 131 + 7) & 0xFF) as u32;
                    let cb = ((cx * 73 + 41) & 0xFF) as u32;
                    *cell = 0xFF00_0000 | (cr << 16) | cb;
                }
            } else {
                for cx in 1..32usize {
                    let pl = g32[cy * 32 + cx - 1];
                    let pt = g32[(cy - 1) * 32 + cx];
                    let ptl = g32[(cy - 1) * 32 + cx - 1];
                    let ptr = if cx + 1 < 32 {
                        g32[(cy - 1) * 32 + cx + 1]
                    } else {
                        g32[cy * 32]
                    };
                    g32[cy * 32 + cx] = if pred_mode == 9 {
                        avg2_rb(pt, ptr)
                    } else {
                        avg2_rb(avg2_rb(pl, ptl), avg2_rb(pt, ptr))
                    };
                }
            }
        }
        let mut rgba32 = Vec::with_capacity(32 * 32 * 4);
        for &px in &g32 {
            rgba32.push((px >> 16) as u8);
            rgba32.push((px >> 8) as u8);
            rgba32.push(px as u8);
            rgba32.push((px >> 24) as u8);
        }
        let enc32 = encode_vp8l_rgba(
            &rgba32,
            32,
            32,
            32 * 4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc32).unwrap().3, rgba32);
    }

    for bad_cb in [0u32, 12] {
        let mut pcb = LsbBitPacker::new();
        pcb.push(0x2F, 8);
        pcb.push(0, 14);
        pcb.push(0, 14);
        pcb.push(0, 1);
        pcb.push(0, 3);
        pcb.push(0, 1);
        pcb.push(1, 1);
        pcb.push(bad_cb, 4);
        assert!(decode_vp8l_rgba(&pcb.finish()).is_err());
    }

    // Trigger VP8L `lut_budget` exceeded: 128x16 (`lut_budget = 256 KiB`), `hbits = 2` -> 128 groups x 6 KiB > 256 KiB!
    {
        let mut pbud = LsbBitPacker::new();
        pbud.push(0x2F, 8);
        pbud.push(127, 14); // w=128
        pbud.push(15, 14); // h=16
        pbud.push(0, 1);
        pbud.push(0, 3);
        pbud.push(0, 1); // no transforms
        pbud.push(0, 1); // no cache
        pbud.push(1, 1); // meta = 1
        pbud.push(0, 3); // hbits = 2 -> 32x4 = 128 entropy grid pixels
        pbud.push(0, 1); // no cache
        let ec = pack_pow2_normal(&mut pbud, 7, 280); // 128 groups (0..128)
        pack_single_sym(&mut pbud, 0);
        pack_single_sym(&mut pbud, 0);
        pack_single_sym(&mut pbud, 0);
        pack_single_sym(&mut pbud, 1);
        for &(ec_c, ec_l) in ec.iter().take(128) {
            pbud.push(ec_c, ec_l);
        }
        for _gid in 0..128usize {
            pack_pow2_normal(&mut pbud, 8, 280); // 1 KiB real LUT
            pack_pow2_normal(&mut pbud, 8, 256); // 1 KiB real LUT
            pack_pow2_normal(&mut pbud, 8, 256); // 1 KiB real LUT
            pack_single_sym(&mut pbud, 255);
            pack_single_sym(&mut pbud, 1);
        }
        let pbud_riff = wrap_riff(&make_chunk(VP8L_FOURCC, &pbud.finish()));
        assert!(matches!(
            decode_with_options(
                &pbud_riff,
                PixelFormat::Rgba,
                &DecodeOptions {
                    max_pixels: 2048,
                    ..DecodeOptions::default()
                }
            ),
            Err(WebpError::AllocationLimitExceeded(_))
        ));
    }

    // 7. Remaining VP8L + VP8 branch tests:
    //    - `validate_only` with 1-symbol normal code (`vp8l.rs:370`)
    {
        let mut p1n = LsbBitPacker::new();
        p1n.push(0x2F, 8);
        p1n.push(7, 14);
        p1n.push(7, 14);
        p1n.push(0, 1);
        p1n.push(0, 3);
        p1n.push(0, 1);
        p1n.push(0, 1);
        p1n.push(1, 1);
        p1n.push(0, 3);
        p1n.push(0, 1);
        pack_simple2_sym(&mut p1n, 0, 2); // group 0 and 2 -> group 1 unreferenced
        pack_single_sym(&mut p1n, 0);
        pack_single_sym(&mut p1n, 0);
        pack_single_sym(&mut p1n, 255);
        pack_single_sym(&mut p1n, 1);
        for i in 0..4u32 {
            p1n.push(u32::from(i != 0), 1);
        }
        for _ in 0..4 {
            pack_single_sym(&mut p1n, 10);
        }
        pack_single_sym(&mut p1n, 1);
        // Group 1 (unreferenced): normal 1-symbol code (`len[0] = 1`, `len[1..280] = 0` via `code 18`)!
        let mut bl = [0u8; 19];
        bl[0] = 2;
        bl[1] = 2;
        bl[18] = 1;
        let bc = assign_test_codes(&bl);
        p1n.push(0, 1); // normal
        p1n.push(0, 4); // num_cl = 4 (17, 18, 0, 1)
        for &s in &TEST_CL_ORDER[..4] {
            p1n.push(u32::from(bl[s]), 3);
        }
        p1n.push(0, 1); // use_max_sym = 0 (reads all 280)
        p1n.push(bc[1].0, bc[1].1); // sym 0 = len 1
        p1n.push(bc[18].0, bc[18].1);
        p1n.push(127, 7); // 138 zeros
        p1n.push(bc[18].0, bc[18].1);
        p1n.push(127, 7); // + 138 = 276 zeros (total 277)
        for _ in 0..3 {
            p1n.push(bc[0].0, bc[0].1); // + 3 = 280
        }
        for _ in 0..3 {
            pack_single_sym(&mut p1n, 0);
        }
        pack_single_sym(&mut p1n, 1);
        // Group 2
        for _ in 0..4 {
            pack_single_sym(&mut p1n, 20);
        }
        pack_single_sym(&mut p1n, 1);
        assert_eq!(decode_vp8l_rgba(&p1n.finish()).unwrap().0, 8);
    }

    //    - `decode_lz77_driver` fast-loop OOB (`vp8l.rs:1717`) with 32 bytes trailing padding
    {
        let mut pf = LsbBitPacker::new();
        pf.push(0x2F, 8);
        pf.push(1, 14);
        pf.push(1, 14); // 2x2 = 4 pixels
        pf.push(0, 1);
        pf.push(0, 3);
        pf.push(0, 1);
        pf.push(0, 1);
        pf.push(0, 1);
        let gc = pack_sparse_4sym_normal(&mut pf, [0, 1, 257, 260]);
        pack_single_sym(&mut pf, 0);
        pack_single_sym(&mut pf, 0);
        pack_single_sym(&mut pf, 255);
        pack_single_sym(&mut pf, 1);
        pf.push(gc[0].1, gc[0].2);
        pf.push(gc[0].1, gc[0].2);
        pf.push(gc[0].1, gc[0].2);
        pf.push(gc[2].1, gc[2].2); // pos=3, len=2 -> 5 > 4!
        let mut bs = pf.finish();
        bs.extend_from_slice(&[0u8; 32]); // force allow_fast == true at pos=3!
        assert!(decode_vp8l_rgba(&bs).is_err());
    }

    //    - `decode_alpha_sym_cold` mid-alpha truncation (`vp8l.rs:1649`)
    {
        let mut pa = LsbBitPacker::new();
        pa.push(0x2F, 8);
        pa.push(15, 14);
        pa.push(15, 14);
        pa.push(1, 1);
        pa.push(0, 3);
        pa.push(0, 1);
        pa.push(0, 1);
        pa.push(0, 1);
        let gc = pack_deep_12sym_code(&mut pa);
        let rc = pack_deep_12sym_code(&mut pa);
        let bc = pack_deep_12sym_code(&mut pa);
        let ac = pack_deep_12sym_code(&mut pa);
        pack_single_sym(&mut pa, 1);
        for px_idx in 0..250usize {
            let sym = if px_idx.is_multiple_of(2) { 2 } else { 10 };
            pa.push(gc[sym].0, gc[sym].1);
            pa.push(rc[sym].0, rc[sym].1);
            pa.push(bc[sym].0, bc[sym].1);
            pa.push(ac[sym].0, ac[sym].1);
        }
        let bs = pa.finish();
        for trim in 1..12usize {
            let _ = decode_vp8l_rgba(&bs[..bs.len().saturating_sub(trim)]);
        }
    }

    //    - `[CrossColor]` unaligned `width = 17` (`vp8l.rs:1908`), `mode = 3` at `w = 65` (`vp8l.rs:2064, 2523`),
    //      `decode_vp8l_argb` error (`2796`), and `128x128` 2-color checkerboard (`3897`)!
    {
        let mut pcc = LsbBitPacker::new();
        pcc.push(0x2F, 8);
        pcc.push(16, 14); // w=17
        pcc.push(2, 14); // h=3
        pcc.push(0, 1);
        pcc.push(0, 3);
        pcc.push(1, 1);
        pcc.push(1, 2); // CrossColor
        pcc.push(0, 3); // size_bits = 2 -> gw=5
        pcc.push(0, 1);
        pack_single_sym(&mut pcc, 0);
        pack_single_sym(&mut pcc, 2);
        pack_single_sym(&mut pcc, 3);
        pack_single_sym(&mut pcc, 255);
        pack_single_sym(&mut pcc, 1);
        pcc.push(0, 1);
        pcc.push(0, 1);
        pcc.push(0, 1);
        for _ in 0..4 {
            pack_single_sym(&mut pcc, 1);
        }
        pack_single_sym(&mut pcc, 1);
        assert_eq!(decode_vp8l_rgba(&pcc.finish()).unwrap().0, 17);

        // `mode = 3` on `65 x 3` (`x0 = 64 == xe`, `tx = 16`)
        for with_hdr in [false, true] {
            let mut pm3 = LsbBitPacker::new();
            if with_hdr {
                pm3.push(0x2F, 8);
                pm3.push(64, 14);
                pm3.push(2, 14);
                pm3.push(0, 1);
                pm3.push(0, 3);
            }
            pm3.push(1, 1);
            pm3.push(0, 2);
            pm3.push(0, 3);
            pm3.push(0, 1);
            pack_single_sym(&mut pm3, 3); // mode 3 everywhere
            pack_single_sym(&mut pm3, 0);
            pack_single_sym(&mut pm3, 0);
            pack_single_sym(&mut pm3, 255);
            pack_single_sym(&mut pm3, 1);
            pm3.push(0, 1);
            pm3.push(0, 1);
            pm3.push(0, 1);
            for _ in 0..4 {
                pack_single_sym(&mut pm3, 7);
            }
            pack_single_sym(&mut pm3, 1);
            let bytes = pm3.finish();
            if with_hdr {
                assert_eq!(decode_vp8l_rgba(&bytes).unwrap().0, 65);
            } else {
                let mut alph_m3 = vec![0x01u8];
                alph_m3.extend_from_slice(&bytes);
                assert_eq!(decode_alph(&alph_m3, 65, 3).unwrap().len(), 65 * 3);
            }
        }

        assert!(decode_vp8l_argb(&[0]).is_err());

        // 128x128 2-color checkerboard -> `clusters.len() <= max_clusters` (`vp8l.rs:3897`)
        let mut chk = vec![0u8; 128 * 128 * 4];
        for py in 0..128usize {
            for px_x in 0..128usize {
                let idx = (py * 128 + px_x) * 4;
                if (px_x ^ py) & 1 == 0 {
                    chk[idx] = 250;
                    chk[idx + 1] = 10;
                    chk[idx + 2] = 20;
                    chk[idx + 3] = 255;
                } else {
                    chk[idx] = 15;
                    chk[idx + 1] = 240;
                    chk[idx + 2] = 220;
                    chk[idx + 3] = 180;
                }
            }
        }
        let enc_c = encode_vp8l_rgba(
            &chk,
            128,
            128,
            128 * 4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc_c).unwrap().3, chk);
    }

    //    - `vp8.rs`: `eob == 16` (`1488`), `mb_y == 1` token EOF (`2332`), and `encode_vp8_yuv` 16384 dim (`2779-2781`)
    {
        let mut hf = vec![0u8; 32 * 32 * 3];
        for py in 0..32usize {
            for px_x in 0..32usize {
                let idx = (py * 32 + px_x) * 3;
                let v = if ((px_x ^ py) & 1) == 0 { 245u8 } else { 10u8 };
                hf[idx] = v;
                hf[idx + 1] = 255 - v;
                hf[idx + 2] = v;
            }
        }
        let enc_hf = encode_vp8_rgb(
            &hf,
            32,
            32,
            96,
            &Vp8EncodeConfig {
                quality: 100.0,
                use_sharp_yuv: false,
                use_loop_filter: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8_rgb(&enc_hf, false, true).unwrap().0, 32);
        assert!(decode_vp8_yuv(&enc_hf[..enc_hf.len() - 16], false).is_err());

        let invalid_w_yuv = Yuv420Frame {
            width: 16_384,
            height: 1,
            y: vec![0; 16_384],
            y_stride: 16_384,
            u: vec![0; 8_192],
            v: vec![0; 8_192],
            uv_stride: 8_192,
        };
        assert!(encode_vp8_yuv(&invalid_w_yuv, &Vp8EncodeConfig::default()).is_err());
    }
}

#[test]
fn test_round1_full_coverage_edges() {
    use webp_rs::riff::{MuxOptions, demux_webp, mux_vp8, mux_vp8l};
    use webp_rs::vp8::{AlphaFilter, Vp8EncodeConfig, encode_alph, encode_vp8_yuv};
    use webp_rs::vp8l::{Vp8lEncodeConfig, decode_vp8l_rgba, encode_vp8l_rgb, encode_vp8l_rgba};
    use webp_rs::{
        DecodeOptions, EncodeOptions, PixelFormat, decode_rgb, decode_rgba, decode_with_options,
        encode_lossless_rgb, encode_lossless_rgba, encode_lossy_rgb, encode_lossy_rgba,
        encode_with_options, probe_info,
    };

    // 1. RIFF overflow + mux errors + lib.rs API error paths.
    let overflow_riff = b"RIFF\x14\x00\x00\x00WEBP\x56\x50\x38\x20\xff\xff\xff\xff\x00\x00\x00\x00";
    assert!(demux_webp(overflow_riff).is_err());
    assert!(probe_info(overflow_riff).is_err());
    assert!(decode_rgb(overflow_riff).is_err());
    assert!(decode_rgba(overflow_riff).is_err());

    let mux_opts = MuxOptions {
        iccp: Some(&[1, 2, 3]),
        exif: Some(&[4]),
        xmp: Some(&[5, 6, 7]),
    };
    assert!(mux_vp8(&[0u8; 16], None, 0, 4, &mux_opts).is_err());
    assert!(mux_vp8(&[0u8; 16], None, (1 << 24) + 1, 4, &mux_opts).is_err());
    let _ = mux_vp8(&[0u8; 16], Some(&[1]), 4, 4, &MuxOptions::default());
    assert!(mux_vp8(&[0u8; 16], None, 4, 4, &mux_opts).is_ok());

    assert!(mux_vp8l(&[0u8; 16], 0, 4, false, &mux_opts).is_err());
    assert!(mux_vp8l(&[0u8; 16], (1 << 24) + 1, 4, false, &mux_opts).is_err());
    assert!(mux_vp8l(&[0u8; 16], 4, 4, true, &mux_opts).is_ok());

    assert!(encode_lossy_rgb(&[0u8; 4], 4, 4, 50.0).is_err());
    assert!(encode_lossy_rgba(&[0u8; 4], 4, 4, 50.0).is_err());
    assert!(encode_lossless_rgb(&[0u8; 4], 4, 4, 4).is_err());
    assert!(encode_lossless_rgba(&[0u8; 4], 4, 4, 4, true).is_err());
    assert!(
        encode_with_options(
            &[0u8; 4],
            4,
            4,
            12,
            PixelFormat::Rgb,
            &EncodeOptions::default(),
        )
        .is_err()
    );

    let sharp_opts = EncodeOptions {
        use_sharp_yuv: true,
        ..EncodeOptions::default()
    };
    let rgb4 = vec![42u8; 4 * 4 * 3];
    let rgba4 = vec![200u8; 4 * 4 * 4];
    let w1 = encode_with_options(&rgb4, 4, 4, 12, PixelFormat::Rgb, &sharp_opts).unwrap();
    let w2 = encode_with_options(&rgba4, 4, 4, 16, PixelFormat::Rgba, &sharp_opts).unwrap();
    let max1_opts = DecodeOptions {
        max_pixels: 1,
        ..DecodeOptions::default()
    };
    assert!(decode_with_options(&w1, PixelFormat::Rgb, &max1_opts).is_err());
    assert!(decode_with_options(&w2, PixelFormat::Rgba, &max1_opts).is_err());
    let ll4 = encode_lossless_rgba(&rgba4, 4, 4, 4, true).unwrap();
    assert!(decode_with_options(&ll4, PixelFormat::Rgba, &max1_opts).is_err());

    // 2. VP8 encode_alph VP8L-compressed branch (line 245) + encode_vp8_yuv stride/skip-B_PRED.
    let alph64 = vec![128u8; 64 * 64];
    let compressed_alph = encode_alph(&alph64, 64, 64, AlphaFilter::None, true).unwrap();
    assert_eq!(compressed_alph[0] & 0x03, 1);

    let mut checker_rgb = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..64 {
            let v = if ((x >> 2) ^ (y >> 2)) & 1 != 0 {
                250
            } else {
                5
            };
            let idx = (y * 64 + x) * 3;
            checker_rgb[idx] = v;
            checker_rgb[idx + 1] = v;
            checker_rgb[idx + 2] = v;
        }
    }
    for q in [1.0f32, 5.0, 15.0] {
        let enc = encode_lossy_rgb(&checker_rgb, 64, 64, q).unwrap();
        let dec = decode_rgb(&enc).unwrap();
        assert_eq!(dec.0, 64);
    }

    let mut yuv_short = webp_rs::sharpyuv::rgb_to_yuv420_fast(&rgb4, 4, 4, 12).unwrap();
    yuv_short.y.truncate(10);
    assert!(encode_vp8_yuv(&yuv_short, &Vp8EncodeConfig::default()).is_err());

    // 3. Crafted VP8 32x32 keyframes for simple loop filter (filter_type=1) + seg_lf_deltas + mode/ref_lf_deltas clamping.
    let build_vp8_kf = |seg_on: bool, filter_type: u8, lf_level: u8, delta_on: bool| -> Vec<u8> {
        let mut p0 = Vp8BitWriter::default();
        p0.write_bit(0, 128);
        p0.write_bit(0, 128);
        p0.write_bit(u8::from(seg_on), 128);
        if seg_on {
            p0.write_bit(1, 128);
            p0.write_bit(1, 128);
            p0.write_bit(0, 128);
            for _ in 0..4 {
                p0.write_bit(0, 128);
            }
            p0.write_bit(1, 128);
            p0.write_signed(-25, 6);
            for _ in 1..4 {
                p0.write_bit(0, 128);
            }
            for _ in 0..3 {
                p0.write_bit(0, 128);
            }
        }
        p0.write_bit(filter_type, 128);
        p0.write_literal(u32::from(lf_level), 6);
        p0.write_literal(0, 3);
        p0.write_bit(u8::from(delta_on), 128);
        if delta_on {
            p0.write_bit(1, 128);
            p0.write_bit(1, 128);
            p0.write_signed(-10, 6);
            for _ in 1..4 {
                p0.write_bit(0, 128);
            }
            p0.write_bit(1, 128);
            p0.write_signed(-10, 6);
            for _ in 1..4 {
                p0.write_bit(0, 128);
            }
        }
        p0.write_literal(0, 2);
        p0.write_literal(10, 7);
        for _ in 0..5 {
            p0.write_bit(0, 128);
        }
        p0.write_bit(0, 128);
        let mut p0_bytes = p0.finish();
        p0_bytes.extend_from_slice(&[0u8; 64]);

        let tok_bytes = vec![0xFFu8; 16_384];
        let p0_len = p0_bytes.len() as u32;
        let first_tag = (p0_len << 5) | 0x10;
        let mut vp8 = Vec::with_capacity(10 + p0_bytes.len() + tok_bytes.len());
        vp8.extend_from_slice(&first_tag.to_le_bytes()[..3]);
        vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
        vp8.extend_from_slice(&32u16.to_le_bytes());
        vp8.extend_from_slice(&32u16.to_le_bytes());
        vp8.extend_from_slice(&p0_bytes);
        vp8.extend_from_slice(&tok_bytes);
        vp8
    };

    for &(seg, ft, lf, delta) in &[
        (true, 1u8, 20u8, true),
        (false, 1u8, 20u8, false),
        (false, 0u8, 5u8, true),
    ] {
        let kf = build_vp8_kf(seg, ft, lf, delta);
        let container = mux_vp8(&kf, None, 32, 32, &MuxOptions::default()).unwrap();
        let _ = decode_rgb(&container);
    }

    // 4. VP8L coverage edges: validate_packed_pixels overflow, uniform 256-green repeat-16 single-bcode,
    // 1 trailing zero use_max fallback, dist=135 INV_DIST_LUT miss, >1MP MAX_BACKWARD_LIMIT chain break, and crafted streams.
    assert!(encode_vp8l_rgb(&[0u8; 32], 4, 2, usize::MAX, &Vp8lEncodeConfig::default()).is_err());
    assert!(encode_vp8l_rgba(&[0u8; 32], 4, 2, usize::MAX, &Vp8lEncodeConfig::default()).is_err());

    let mut g256 = vec![0u8; 16 * 16 * 3];
    for i in 0..256 {
        g256[i * 3 + 1] = i as u8;
    }
    let g256_enc = encode_vp8l_rgb(
        &g256,
        16,
        16,
        16 * 3,
        &Vp8lEncodeConfig {
            level: 0,
            exact: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8l_rgba(&g256_enc).unwrap().0, 16);

    let mut r255 = vec![0u8; 16 * 16 * 3];
    for i in 0..256 {
        r255[i * 3] = i.min(254) as u8;
        r255[i * 3 + 1] = (i % 13) as u8;
        r255[i * 3 + 2] = ((i * 7) % 19) as u8;
    }
    let r255_enc = encode_vp8l_rgb(
        &r255,
        16,
        16,
        16 * 3,
        &Vp8lEncodeConfig {
            level: 0,
            exact: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8l_rgba(&r255_enc).unwrap().0, 16);

    let mut dist135_rgb = vec![0u8; 16 * 12 * 3];
    for i in 0..(16 * 12) {
        dist135_rgb[i * 3] = ((i * 73 + 17) & 0xFF) as u8;
        dist135_rgb[i * 3 + 1] = ((i * 151 + 43) & 0xFF) as u8;
        dist135_rgb[i * 3 + 2] = (((i >> 4) * 37 + (i & 15) * 19) & 0xFF) as u8;
    }
    for k in 0..8 {
        let s = k * 3;
        let d = (135 + k) * 3;
        dist135_rgb.copy_within(s..s + 3, d);
    }
    let d135_enc = encode_vp8l_rgb(
        &dist135_rgb,
        16,
        12,
        16 * 3,
        &Vp8lEncodeConfig {
            level: 5,
            exact: true,
        },
    )
    .unwrap();
    let (_, _, _, d135_dec) = decode_vp8l_rgba(&d135_enc).unwrap();
    for i in 0..(16 * 12) {
        assert_eq!(&d135_dec[i * 4..i * 4 + 3], &dist135_rgb[i * 3..i * 3 + 3]);
    }

    let big_n = 1025 * 1025;
    let mut big_rgb = vec![0u8; big_n * 3];
    for (i, ch) in big_rgb.chunks_exact_mut(3).enumerate() {
        let v = (i as u32).wrapping_mul(2_654_435_761);
        ch[0] = (v >> 16) as u8;
        ch[1] = (v >> 8) as u8;
        ch[2] = v as u8;
    }
    let pair = [12u8, 34, 56, 78, 90, 123];
    big_rgb[0..6].copy_from_slice(&pair);
    big_rgb[1_050_000 * 3..1_050_000 * 3 + 6].copy_from_slice(&pair);
    let big_encoded = encode_vp8l_rgb(
        &big_rgb,
        1025,
        1025,
        1025 * 3,
        &Vp8lEncodeConfig {
            level: 1,
            exact: true,
        },
    )
    .unwrap();
    let (dw, dh, big_dec) = decode_vp8l_rgb(&big_encoded).unwrap();
    assert_eq!((dw, dh), (1025, 1025));
    assert_eq!(big_dec, big_rgb);
}

#[test]
fn test_round1_lsb_coverage_streams() {
    use webp_rs::vp8l::{Vp8lEncodeConfig, decode_vp8l_rgba, encode_vp8l_rgb};

    struct LsbW {
        buf: u64,
        bits: u8,
        out: Vec<u8>,
    }
    impl LsbW {
        fn new(w: u32, h: u32) -> Self {
            let mut out = Vec::with_capacity(64);
            let hdr = 0x2F_u64 | (u64::from(w - 1) << 8) | (u64::from(h - 1) << 22) | (1u64 << 36);
            out.extend_from_slice(&hdr.to_le_bytes()[..5]);
            Self {
                buf: 0,
                bits: 0,
                out,
            }
        }
        fn put(&mut self, val: u32, n: u8) {
            self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }
        fn put_simple1(&mut self, sym: u32) {
            self.put(1, 1);
            self.put(0, 1);
            if sym <= 1 {
                self.put(0, 1);
                self.put(sym, 1);
            } else {
                self.put(1, 1);
                self.put(sym, 8);
            }
        }
        fn put_simple2(&mut self, s0: u32, s1: u32) {
            self.put(1, 1);
            self.put(1, 1);
            if s0 <= 1 {
                self.put(0, 1);
                self.put(s0, 1);
            } else {
                self.put(1, 1);
                self.put(s0, 8);
            }
            self.put(s1, 8);
        }
        fn put_deep15_tree(&mut self) {
            self.put(0, 1);
            self.put(15, 4);
            let cl_lens = [0u32, 0, 0, 3, 4, 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4];
            for &l in &cl_lens {
                self.put(l, 3);
            }
            self.put(1, 1);
            self.put(1, 3);
            self.put(14, 4);
            self.put(0b000, 3);
            for c in 2u32..=14 {
                self.put(c.reverse_bits() >> 28, 4);
            }
            self.put(15u32.reverse_bits() >> 28, 4);
            self.put(15u32.reverse_bits() >> 28, 4);
        }
        fn finish(mut self) -> Vec<u8> {
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
            if self.bits > 0 {
                self.out.push((self.buf & 0xFF) as u8);
            }
            self.out
        }
    }

    let mut w_deep = LsbW::new(8, 2);
    w_deep.put(0, 1);
    w_deep.put(0, 1);
    w_deep.put(0, 1);
    w_deep.put_deep15_tree();
    w_deep.put_deep15_tree();
    w_deep.put_deep15_tree();
    w_deep.put_deep15_tree();
    w_deep.put_simple1(0);
    for _ in 0..14 {
        w_deep.put(0x7FFF, 15);
        w_deep.put(0x7FFF, 15);
        w_deep.put(0x7FFF, 15);
        w_deep.put(0, 1);
    }
    w_deep.put(0x7FFF, 15);
    w_deep.put(0x7FFF, 15);
    w_deep.put(0x7FFF, 15);
    let bs_deep = w_deep.finish();
    assert!(decode_vp8l_rgba(&bs_deep).is_err());

    let write_incomplete9_tree = |w: &mut LsbW| {
        w.put(0, 1);
        w.put(10, 4);
        let cl = [0u32, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];
        for &l in &cl {
            w.put(l, 3);
        }
        w.put(1, 1);
        w.put(0, 3);
        w.put(0, 2);
        w.put(0, 1);
        w.put(1, 1);
    };

    for &(cache, payload_bits, val_len) in &[
        (false, 0b0_1111_1111_u32, 16u8),
        (false, 0b1_0000_0001_u32, 16u8),
        (true, 0b0_1111_1111_u32, 16u8),
    ] {
        let mut w = LsbW::new(8, 2);
        w.put(0, 1);
        w.put(u32::from(cache), 1);
        if cache {
            w.put(1, 4);
        }
        w.put(0, 1);
        write_incomplete9_tree(&mut w);
        w.put_simple1(1);
        w.put_simple1(2);
        w.put_simple1(3);
        w.put_simple1(0);
        w.put(payload_bits, val_len);
        w.put(0, 32);
        w.put(0, 32);
        w.put(0, 32);
        let bytes = w.finish();
        assert!(decode_vp8l_rgba(&bytes).is_err());
    }

    // LitFull invalid alpha, LitConstRb invalid alpha, LitConstAlpha invalid red/blue
    {
        let mut w = LsbW::new(8, 2);
        w.put(0, 1);
        w.put(0, 1);
        w.put(0, 1);
        w.put_simple1(0);
        w.put_simple2(1, 2);
        w.put_simple1(3);
        write_incomplete9_tree(&mut w);
        w.put_simple1(0);
        w.put(0, 1);
        w.put(0b0_1111_1111, 16);
        w.put(0, 32);
        w.put(0, 32);
        w.put(0, 32);
        assert!(decode_vp8l_rgba(&w.finish()).is_err());

        let mut w_rb = LsbW::new(8, 2);
        w_rb.put(0, 1);
        w_rb.put(0, 1);
        w_rb.put(0, 1);
        w_rb.put_simple1(0);
        w_rb.put_simple1(1);
        w_rb.put_simple1(2);
        write_incomplete9_tree(&mut w_rb);
        w_rb.put_simple1(0);
        w_rb.put(0b0_1111_1111, 16);
        w_rb.put(0, 32);
        w_rb.put(0, 32);
        w_rb.put(0, 32);
        assert!(decode_vp8l_rgba(&w_rb.finish()).is_err());

        let mut w_ca = LsbW::new(8, 2);
        w_ca.put(0, 1);
        w_ca.put(0, 1);
        w_ca.put(0, 1);
        w_ca.put_simple1(0);
        write_incomplete9_tree(&mut w_ca);
        w_ca.put_simple1(2);
        w_ca.put_simple1(255);
        w_ca.put_simple1(0);
        w_ca.put(0b0_1111_1111, 16);
        w_ca.put(0, 32);
        w_ca.put(0, 32);
        w_ca.put(0, 32);
        assert!(decode_vp8l_rgba(&w_ca.finish()).is_err());

        let mut w_cb = LsbW::new(8, 2);
        w_cb.put(0, 1);
        w_cb.put(0, 1);
        w_cb.put(0, 1);
        w_cb.put_simple1(0);
        w_cb.put_simple1(1);
        write_incomplete9_tree(&mut w_cb);
        w_cb.put_simple1(255);
        w_cb.put_simple1(0);
        w_cb.put(0b0_1111_1111, 16);
        w_cb.put(0, 32);
        w_cb.put(0, 32);
        w_cb.put(0, 32);
        assert!(decode_vp8l_rgba(&w_cb.finish()).is_err());
    }

    let mut rep = vec![0u8; 64 * 16 * 3];
    for (i, ch) in rep.chunks_exact_mut(3).enumerate() {
        ch[0] = ((i % 7) * 35) as u8;
        ch[1] = ((i % 13) * 19) as u8;
        ch[2] = ((i % 5) * 51) as u8;
    }
    let valid_lz77 = encode_vp8l_rgb(
        &rep,
        64,
        16,
        64 * 3,
        &Vp8lEncodeConfig {
            level: 4,
            exact: true,
        },
    )
    .unwrap();
    for cut in 1..=8.min(valid_lz77.len().saturating_sub(6)) {
        let _ = decode_vp8l_rgba(&valid_lz77[..valid_lz77.len() - cut]);
        let mut flipped = valid_lz77.clone();
        let idx = flipped.len() - cut;
        flipped[idx] ^= 0xFF;
        let _ = decode_vp8l_rgba(&flipped);
    }
}

#[test]
fn test_round2_vp8l_65536_meta_prefix_groups() {
    use webp_rs::vp8l::decode_vp8l_rgba;

    struct BitOut {
        buf: u64,
        bits: u8,
        out: Vec<u8>,
    }
    impl BitOut {
        fn new(w: u32, h: u32) -> Self {
            let mut out = Vec::with_capacity(512 * 1024);
            let hdr = 0x2F_u64 | (u64::from(w - 1) << 8) | (u64::from(h - 1) << 22) | (1u64 << 36);
            out.extend_from_slice(&hdr.to_le_bytes()[..5]);
            Self {
                buf: 0,
                bits: 0,
                out,
            }
        }
        fn put(&mut self, val: u32, n: u8) {
            self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }
        fn put_simple1(&mut self, sym: u32) {
            self.put(1, 1);
            self.put(0, 1);
            if sym <= 1 {
                self.put(0, 1);
                self.put(sym, 1);
            } else {
                self.put(1, 1);
                self.put(sym, 8);
            }
        }
        // Normal prefix code with 256 fixed 8-bit symbols (0..256) via single code-length symbol 8.
        fn put_uniform_256(&mut self) {
            self.put(0, 1);
            // CODE_LENGTH_CODE_ORDER[11] == 8 -> need 12 entries (num_cl - 4 = 8).
            self.put(8, 4);
            for _ in 0..11 {
                self.put(0, 3);
            }
            self.put(1, 3);
            // max_sym = 256 => k = 3 (8 bits), val = 254.
            self.put(1, 1);
            self.put(3, 3);
            self.put(254, 8);
            // bcode_tree is single-symbol 8 (0 payload bits for all 256 tokens).
        }
        fn finish(mut self) -> Vec<u8> {
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
            if self.bits > 0 {
                self.out.push((self.buf & 0xFF) as u8);
            }
            self.out
        }
    }

    let mut w = BitOut::new(1024, 1024);
    w.put(0, 1); // no transforms
    w.put(0, 1); // no color cache
    w.put(1, 1); // meta prefix present
    w.put(0, 3); // hbits = 2 (4x4 tiles -> 256x256 entropy_img = 65,536 groups)

    // 256x256 entropy_img sub-stream: no color cache, uniform 8-bit G & R, single B=0, A=255, D=0.
    w.put(0, 1);
    w.put_uniform_256();
    w.put_uniform_256();
    w.put_simple1(0);
    w.put_simple1(255);
    w.put_simple1(0);
    for y in 0u32..256 {
        let r_rev = u32::from((y as u8).reverse_bits());
        for x in 0u32..256 {
            let g_rev = u32::from((x as u8).reverse_bits());
            w.put(g_rev, 8);
            w.put(r_rev, 8);
        }
    }

    // All 65,536 Huffman groups referenced by entropy_img (forces next_dense up to 65,536).
    for gid in 0u32..65_536 {
        w.put_simple1(gid & 0xFF);
        w.put_simple1((gid >> 8) & 0xFF);
        w.put_simple1(0);
        w.put_simple1(255);
        w.put_simple1(0);
    }

    let stream = w.finish();
    let (dec_w, dec_h, has_alpha, rgba) = decode_vp8l_rgba(&stream).unwrap();
    assert_eq!((dec_w, dec_h, has_alpha), (1024, 1024, true));
    assert_eq!(rgba.len(), 1024 * 1024 * 4);
    // Spot-check first tile (gid=0), middle tile (gid=32896), and last tile (gid=65535).
    assert_eq!(&rgba[..4], &[0, 0, 0, 255]);
    let mid_off = (128 * 4 * 1024 + 128 * 4) * 4;
    assert_eq!(&rgba[mid_off..mid_off + 4], &[128, 128, 0, 255]);
    let last_off = ((1024 * 1024) - 1) * 4;
    assert_eq!(&rgba[last_off..last_off + 4], &[255, 255, 0, 255]);
}

#[test]
fn test_round2_coverage_completion() {
    use webp_rs::encode_lossless_rgba;

    // 1. Incompressible uniform noise VP8L fast-path (`encode_vp8l_raw_into`, `sample_est_lit_half_bits`).
    let mut rng: u32 = 0x1234_5678;
    let mut next_u8 = || -> u8 {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng >> 24) as u8
    };
    for &(w, h) in &[(128u32, 128u32), (256, 256)] {
        let mut rgb_noise = vec![0u8; (w * h * 3) as usize];
        for b in &mut rgb_noise {
            *b = next_u8();
        }
        let mut rgba_noise = vec![0u8; (w * h * 4) as usize];
        for b in &mut rgba_noise {
            *b = next_u8();
        }
        for level in [0u8, 4, 6] {
            let enc_rgb = encode_lossless_rgb(&rgb_noise, w, h, level).unwrap();
            let (dw, dh, dec_rgb) = decode_rgb(&enc_rgb).unwrap();
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec_rgb, rgb_noise);

            let enc_rgba = encode_lossless_rgba(&rgba_noise, w, h, level, true).unwrap();
            let (dw_a, dh_a, dec_rgba) = decode_rgba(&enc_rgba).unwrap();
            assert_eq!((dw_a, dh_a), (w, h));
            assert_eq!(dec_rgba, rgba_noise);
        }
    }

    // 2. Deep 16-symbol (15-bit) VP8L Huffman trees on G, R, B, A across all mod-64 bit alignments
    //    plus cache hits and short non-overlapping matches (`decode_blue_alpha_cold`, `LitFull::decode_lit_fast`, `WithCache`).
    let pack_deep_16sym = |p: &mut LsbBitPacker| -> Vec<(u32, u8)> {
        let lens = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
        // Code-length alphabet uses 1..=15: 1..=14 len 4 (14/16), 15 len 3 (2/16) -> 16/16.
        let mut bcode_lens = [0u8; 19];
        for l in &mut bcode_lens[1..=14] {
            *l = 4;
        }
        bcode_lens[15] = 3;
        let bcodes = assign_test_codes(&bcode_lens);
        let mut num_cl = 4usize;
        for i in (4..19).rev() {
            if bcode_lens[TEST_CL_ORDER[i]] != 0 {
                num_cl = i + 1;
                break;
            }
        }
        p.push(0, 1);
        p.push((num_cl - 4) as u32, 4);
        for &sym in &TEST_CL_ORDER[..num_cl] {
            p.push(u32::from(bcode_lens[sym]), 3);
        }
        p.push(1, 1);
        p.push(1, 3);
        p.push((lens.len() - 2) as u32, 4);
        for &l in &lens {
            let (c, bl) = bcodes[usize::from(l)];
            p.push(c, bl);
        }
        assign_test_codes(&lens)
    };
    for phase in 0..64usize {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(15, 14); // w=16
        p.push(15, 14); // h=16 -> 256 pixels
        p.push(1, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        let gc = pack_deep_16sym(&mut p);
        let rc = pack_deep_16sym(&mut p);
        let bc = pack_deep_16sym(&mut p);
        let ac = pack_deep_16sym(&mut p);
        pack_single_sym(&mut p, 1);
        for idx in 0..256usize {
            if idx < phase {
                // 1+2+1+1 = 5 bits (gcd(5, 64) == 1 sweeps every bit alignment mod 64)
                p.push(gc[0].0, gc[0].1);
                p.push(rc[1].0, rc[1].1);
                p.push(bc[0].0, bc[0].1);
                p.push(ac[0].0, ac[0].1);
            } else {
                // 15+15+15+15 = 60 bits: after refill to 56..59, G+R leaves < 30 bits -> decode_blue_alpha_cold!
                p.push(gc[14].0, gc[14].1);
                p.push(rc[14].0, rc[14].1);
                p.push(bc[14].0, bc[14].1);
                p.push(ac[14].0, ac[14].1);
            }
        }
        let bs = p.finish();
        let (dw, dh, _, dec) = decode_vp8l_rgba(&bs).unwrap();
        assert_eq!((dw, dh), (16, 16));
        assert_eq!(dec.len(), 16 * 16 * 4);
        if phase < 8 {
            for trim in 1..=8usize {
                assert!(decode_vp8l_rgba(&bs[..bs.len().saturating_sub(trim)]).is_err());
            }
        }
    }

    // Also test trailing-EOF inside `decode_lz77_match_cold<NoCache>` (`vp8l.rs:2048-2050`) + `1x4` width (`4972`).
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(31, 14); // w=32
        p.push(3, 14); // h=4 -> 128 pixels
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        let gc = pack_sparse_4sym_normal(&mut p, [0, 1, 256, 260]); // 260 has 1eb len
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_pow2_normal(&mut p, 4, 40); // 4-bit distance code!
        for pos in 0..120usize {
            p.push(gc[pos & 1].1, gc[pos & 1].2);
        }
        p.push(gc[3].1, gc[3].2); // sym 260 (1 extra bit + 4-bit dist) near EOF
        let bs = p.finish();
        for trim in 0..=2usize {
            let _ = decode_vp8l_rgba(&bs[..bs.len().saturating_sub(trim)]);
        }
        let img1x4 = vec![
            10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
        ];
        let enc1x4 = encode_vp8l_rgba(
            &img1x4,
            1,
            4,
            4,
            &Vp8lEncodeConfig {
                level: 6,
                exact: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc1x4).unwrap().3, img1x4);
    }

    // WithCache short non-overlapping LZ77 copy (`copy_short_non_overlap`, `update_one`, `update_slice`).
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(31, 14); // w=32
        p.push(3, 14); // h=4 -> 128 pixels
        p.push(1, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(1, 1);
        p.push(2, 4); // cache_bits=2
        p.push(0, 1);
        // [0, 1, 258 (len=3), 280 (cache slot 0)]
        let gc = pack_sparse_4sym_normal(&mut p, [0, 1, 258, 280]);
        pack_simple2_sym(&mut p, 10, 20);
        pack_simple2_sym(&mut p, 30, 40);
        pack_simple2_sym(&mut p, 200, 255);
        pack_single_sym(&mut p, 0); // dist sym 0 -> dist_code 1 -> (0, 1) -> dist = 32 (non-overlapping for len=3)
        let mut pos = 0usize;
        while pos < 128 {
            if (44..124).contains(&pos) && pos.is_multiple_of(11) {
                p.push(gc[2].1, gc[2].2); // len=3, dist=32
                pos += 3;
            } else if pos >= 6 && pos.is_multiple_of(7) {
                p.push(gc[3].1, gc[3].2); // cache hit!
                pos += 1;
            } else {
                p.push(gc[pos & 1].1, gc[pos & 1].2);
                p.push((pos & 1) as u32, 1);
                p.push(((pos >> 1) & 1) as u32, 1);
                p.push(((pos >> 2) & 1) as u32, 1);
                pos += 1;
            }
        }
        let bs = p.finish();
        assert_eq!(decode_vp8l_rgba(&bs).unwrap().0, 32);
    }

    // 3. Tiny/odd palette widths (w=1,2,3,5,7,9) with 2, 4, 16, 200 colors.
    for pal_count in [2usize, 4, 16, 200] {
        for &(w, h) in &[(1u32, 3u32), (2, 3), (3, 3), (5, 3), (7, 3), (9, 3)] {
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            for i in 0..(w * h) as usize {
                let idx = (i * 5 + pal_count) % pal_count;
                rgba[i * 4] = ((idx * 31) & 0xFF) as u8;
                rgba[i * 4 + 1] = ((idx * 67) & 0xFF) as u8;
                rgba[i * 4 + 2] = ((idx * 101) & 0xFF) as u8;
                rgba[i * 4 + 3] = 255;
            }
            let enc = encode_vp8l_rgba(
                &rgba,
                w,
                h,
                (w * 4) as usize,
                &Vp8lEncodeConfig {
                    level: 6,
                    exact: true,
                },
            )
            .unwrap();
            assert_eq!(decode_vp8l_rgba(&enc).unwrap().3, rgba);
        }
    }

    // 4. VP8 invalid frame version (> 3) and mixed solid/textured mb.skip + RD thresholds.
    let mut bad_ver = vec![0x18u8, 0x00, 0x00, 0x9D, 0x01, 0x2A, 16, 0, 16, 0];
    bad_ver.extend_from_slice(&[0u8; 8]);
    assert!(parse_vp8_header(&bad_ver).is_err());
    assert!(decode_vp8_yuv(&bad_ver, false).is_err());
    let bad_ver_riff = mux_vp8(&bad_ver, None, 16, 16, &MuxOptions::default()).unwrap();
    assert!(decode_rgb(&bad_ver_riff).is_err());

    let mut mixed_rgb = vec![128u8; 128 * 128 * 3];
    for y in 96..128 {
        for x in 0..128 {
            let i = (y * 128 + x) * 3;
            let v = if ((x >> 2) ^ (y >> 2)) & 1 == 0 {
                235u8
            } else {
                20u8
            };
            mixed_rgb[i] = v;
            mixed_rgb[i + 1] = 255 - v;
            mixed_rgb[i + 2] = ((x * 5 + y * 3) & 0xFF) as u8;
        }
    }
    for q in [10.0f32, 25.0, 45.0, 75.0] {
        let enc = encode_vp8_rgb(
            &mixed_rgb,
            128,
            128,
            128 * 3,
            &Vp8EncodeConfig {
                quality: q,
                use_sharp_yuv: q > 30.0,
                use_loop_filter: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8_rgb(&enc, false, true).unwrap().0, 128);
    }

    // 5. `clean_transparent_rgba` (`exact=false` lossless and lossy RGBA): all-zero alpha + edge islands.
    let all_zero_a = [11u8, 22, 33, 0].repeat(32 * 32);
    for lossless in [false, true] {
        let enc = encode_with_options(
            &all_zero_a,
            32,
            32,
            32 * 4,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless,
                quality: 75.0,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        let (_, _, dec) = decode_rgba(&enc).unwrap();
        assert_eq!(dec.len(), 32 * 32 * 4);
        assert!(dec.chunks_exact(4).all(|px| px[3] == 0));
    }

    let mut islands = vec![0u8; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            let i = (y * 32 + x) * 4;
            islands[i] = 90;
            islands[i + 1] = 140;
            islands[i + 2] = 210;
            // Opaque only at border corners & isolated 2x2 center island; rest a == 0
            islands[i + 3] = if (x == 0 && y == 0)
                || (x == 31 && y == 31)
                || ((15..=16).contains(&x) && (15..=16).contains(&y))
            {
                255
            } else {
                0
            };
        }
    }
    let lossy_islands = encode_lossy_rgba(&islands, 32, 32, 75.0).unwrap();
    let (_, _, dec_islands) = decode_rgba(&lossy_islands).unwrap();
    assert_eq!(dec_islands.len(), 32 * 32 * 4);

    // 6. `[CrossColor, SubtractGreen, ColorIndexing]` fallback in `apply_inverse_transforms`.
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(7, 14); // w=8
        p.push(1, 14); // h=2
        p.push(0, 1);
        p.push(0, 3);
        p.push(1, 1); // Transform 1: CrossColor (on packed_w = 4)
        p.push(1, 2);
        p.push(0, 3); // size_bits=2
        p.push(0, 1);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 2);
        pack_single_sym(&mut p, 3);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        p.push(1, 1); // Transform 2: SubtractGreen
        p.push(2, 2);
        p.push(1, 1); // Transform 3: ColorIndexing (4 colors -> 2bpp -> packed_w = 4)
        p.push(3, 2);
        p.push(3, 8); // color_table_size = 4
        p.push(0, 1);
        pack_simple2_sym(&mut p, 10, 20);
        pack_single_sym(&mut p, 30);
        pack_single_sym(&mut p, 40);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        for i in 0..4u32 {
            p.push(i & 1, 1);
        }
        p.push(0, 1); // end transforms
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 1);
        let bs = p.finish();
        assert_eq!(decode_vp8l_rgba(&bs).unwrap().0, 8);
    }

    // 7. Mixed 512x512 with 384 flat rows (`768` MBs skip) + 128 textured rows (`256` non-skip MBs)
    //    so `tok_savings >> 256*256` sets `use_skip = true` cleanly (`skip_eob_counts`, `prob_skip_false`, `mb.skip`, `I16` skip).
    let mut mixed_skip = vec![128u8; 512 * 512 * 3];
    for y in 384..512usize {
        for x in 0..512usize {
            let i = (y * 512 + x) * 3;
            let s = next_u8();
            let s2 = next_u8();
            let s3 = next_u8();
            mixed_skip[i] = if x < 256 {
                s
            } else {
                ((x * 13 + y * 29) & 0xFF) as u8
            };
            mixed_skip[i + 1] = s2;
            mixed_skip[i + 2] = s3;
        }
    }
    let enc_skip = encode_vp8_rgb(
        &mixed_skip,
        512,
        512,
        512 * 3,
        &Vp8EncodeConfig {
            quality: 45.0,
            use_sharp_yuv: false,
            use_loop_filter: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8_rgb(&enc_skip, false, true).unwrap().0, 512);

    // Crafted I16 skipped MB with normal/simple loop filter (`filter_inner = false`) + 2-partition error tests.
    for &(filter_type, two_parts) in &[(0u8, false), (1u8, true)] {
        let mut p0_i16 = Vp8BitWriter::new();
        p0_i16.write_bit(0, 128);
        p0_i16.write_bit(0, 128);
        p0_i16.write_bit(0, 128); // seg_enabled=0
        p0_i16.write_bit(filter_type, 128);
        p0_i16.write_literal(10, 6);
        p0_i16.write_literal(0, 3);
        p0_i16.write_bit(0, 128);
        p0_i16.write_literal(u32::from(two_parts), 2);
        p0_i16.write_literal(20, 7);
        for _ in 0..6 {
            p0_i16.write_bit(0, 128);
        }
        for &up in &TEST_COEFF_UPDATE_PROBS {
            p0_i16.write_bit(0, up);
        }
        p0_i16.write_flag(true); // mb_no_skip_coeff = true
        p0_i16.write_literal(128, 8);
        for _ in 0..4 {
            p0_i16.write_bit(1, 128); // skip = true!
            p0_i16.write_bit(1, 145); // non-B_PRED
            p0_i16.write_bit(0, 156); // node 4 (DC/V)
            p0_i16.write_bit(0, 163); // DC_PRED
            p0_i16.write_bit(0, 142); // UV DC
        }
        let p0_b = p0_i16.finish();
        let tag_b = (1u32 << 4) | ((p0_b.len() as u32) << 5);
        let mut bs = Vec::new();
        bs.extend_from_slice(&tag_b.to_le_bytes()[0..3]);
        bs.extend_from_slice(&[0x9D, 0x01, 0x2A, 32, 0, 32, 0]);
        bs.extend_from_slice(&p0_b);
        if two_parts {
            bs.extend_from_slice(&[2, 0, 0, 0, 0, 0]);
            assert_eq!(decode_vp8_yuv(&bs, false).unwrap().width, 32);
            assert!(decode_vp8_yuv(&bs[..bs.len() - 2], false).is_err());
        } else {
            bs.push(0);
            assert_eq!(decode_vp8_yuv(&bs, false).unwrap().width, 32);
        }
    }

    let mut quad4 = vec![0u8; 256 * 256 * 3];
    for y in 0..256usize {
        for x in 0..256usize {
            let i = (y * 256 + x) * 3;
            let (r, g, b) = if y < 128 && x < 128 {
                (120u8, 125u8, 130u8)
            } else if y < 128 {
                let d = ((x / 8 + y / 8) & 1) as u8 * 25;
                (100 + d, 110 + d, 120 + d)
            } else if x < 128 {
                let d = ((x / 4 + y / 4) & 1) as u8 * 70;
                (80 + d, 140 - d / 2, 100 + d)
            } else {
                let d = ((x ^ y) & 1) as u8 * 210;
                (20 + d, 230 - d, 128)
            };
            quad4[i] = r;
            quad4[i + 1] = g;
            quad4[i + 2] = b;
        }
    }
    let enc_q4 = encode_vp8_rgb(&quad4, 256, 256, 256 * 3, &Vp8EncodeConfig::default()).unwrap();
    assert_eq!(decode_vp8_rgb(&enc_q4, false, true).unwrap().0, 256);

    assert!(
        encode_with_options(
            &[0u8; 16],
            4,
            2,
            usize::MAX,
            PixelFormat::Rgba,
            &EncodeOptions::default()
        )
        .is_err()
    );

    // 8. `Yuv420Frame` 512x512 checkerboard of `16x16` MBs (`75%` exact-128 skipped MBs + `25%` textured MBs
    //    at `(mb_x & 1) == 1 && (mb_y & 1) == 1` sharing `ctx = 0` so `tok_savings >> p0_skip_cost + 65536`
    //    and `use_skip = true` reliably triggers!), plus 1 `B_PRED`-friendly vertical-split MB.
    let mut skip_yuv = Yuv420Frame::new(512, 512).unwrap();
    skip_yuv.y.fill(128);
    skip_yuv.u.fill(128);
    skip_yuv.v.fill(128);
    for mb_y in 0..32usize {
        for mb_x in 0..32usize {
            if (mb_x & 1) == 1 && (mb_y & 1) == 1 {
                for dy in 0..16usize {
                    for dx in 0..16usize {
                        let px = next_u8();
                        skip_yuv.y[(mb_y * 16 + dy) * 512 + (mb_x * 16 + dx)] = px;
                    }
                }
                for dy in 0..8usize {
                    for dx in 0..8usize {
                        let i = (mb_y * 8 + dy) * 256 + (mb_x * 8 + dx);
                        skip_yuv.u[i] = 128u8.wrapping_add(next_u8() >> 2);
                        skip_yuv.v[i] = 128u8.wrapping_sub(next_u8() >> 2);
                    }
                }
            }
        }
    }
    let enc_yuv_skip = encode_vp8_yuv(
        &skip_yuv,
        &Vp8EncodeConfig {
            quality: 25.0,
            use_sharp_yuv: false,
            use_loop_filter: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8_yuv(&enc_yuv_skip, false).unwrap().width, 512);

    // LitConstRb mid-LZ77 cold-tail truncation (`vp8l.rs:2276`).
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(31, 14);
        p.push(3, 14); // 128 pixels
        p.push(0, 1);
        p.push(0, 3);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        let gc = pack_sparse_4sym_normal(&mut p, [0, 1, 256, 260]);
        pack_single_sym(&mut p, 10); // R const
        pack_single_sym(&mut p, 20); // B const
        pack_pow2_normal(&mut p, 2, 256); // A small var (LitConstRb!)
        pack_pow2_normal(&mut p, 4, 40); // D 4-bit
        for pos in 0..120usize {
            p.push(gc[pos & 1].1, gc[pos & 1].2);
            p.push((pos & 3) as u32, 2);
        }
        p.push(gc[3].1, gc[3].2);
        let bs = p.finish();
        for trim in 0..=2usize {
            let _ = decode_vp8l_rgba(&bs[..bs.len().saturating_sub(trim)]);
        }
    }
}

#[test]
fn test_round2_repro2_conformance_regressions() {
    use webp_rs::{decode_rgb, decode_rgba};

    // S1-T06-CONF-R2-004: corrupt ALPH chunk must be rejected even in decode_rgb.
    const ALPH_CORRUPT_RGB_IGNORED: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x68, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x58, 0x0A, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x0A, 0x00, 0x00, 0x34, 0x00, 0x00,
        0x41, 0x4C, 0x50, 0x48, 0x1F, 0x00, 0x00, 0x00, 0x11, 0x0F, 0x30, 0xFF, 0x11, 0x11, 0x42,
        0x4D, 0x00, 0x10, 0x8C, 0x2D, 0x86, 0xFE, 0xAD, 0x34, 0x99, 0xAF, 0x10, 0x11, 0xFD, 0x1F,
        0x87, 0xF4, 0x53, 0x7C, 0x42, 0xCE, 0xDB, 0x89, 0x00, 0x00, 0x56, 0x50, 0x38, 0x20, 0x22,
        0x01, 0x00, 0x00, 0x72, 0x07, 0x00, 0x9D, 0x01, 0x2A, 0x0B, 0x00, 0x35, 0x00, 0x3E, 0x45,
        0x1A, 0x83, 0x48, 0xA2, 0xA1, 0x91, 0x5B, 0xFD, 0x52, 0x2B, 0x44, 0x44, 0xF6, 0x32, 0x87,
        0xE0, 0x2F, 0xD7, 0x03, 0x79, 0x16, 0x18, 0x21, 0x3C, 0x8B, 0xF1, 0x8F, 0x90, 0x33, 0x69,
        0xFB, 0x8D, 0x92, 0x4F, 0x00, 0x0C, 0x16, 0xBF, 0xD6, 0x6D, 0x60, 0x0F, 0x40, 0x0F, 0xD4,
        0x0E, 0xB7, 0x6F, 0xF8, 0x01, 0x25, 0x93, 0x21, 0x79, 0x84, 0x00, 0x00, 0x51, 0x00, 0x00,
        0x1F, 0x00, 0x00, 0x25, 0x00, 0x00, 0xFE, 0xE7, 0x19, 0xFC, 0x7F, 0xF9, 0x84, 0xB7, 0xFF,
        0x0D, 0x7E, 0x36, 0x7F, 0xD5, 0x7C, 0x9D, 0x15, 0x56, 0x15, 0x22, 0x73, 0x21, 0xBF, 0xE3,
        0xFC, 0x0A, 0x78, 0xD8, 0xD5, 0x37, 0x32, 0x58, 0x16, 0xFA, 0x8F, 0xC3, 0x0B, 0xC2, 0x47,
        0x25, 0x81, 0xE3, 0x3F, 0x27, 0x52, 0x5C, 0x5D, 0x1F, 0xDB, 0x52, 0xC4, 0xBF, 0xFF, 0xEC,
        0xC6, 0xFF, 0x59, 0xDF, 0xDE, 0x45, 0xBD, 0x60, 0x94, 0xE6, 0x1A, 0x0F, 0xFF, 0xEB, 0xDA,
        0x68, 0x93, 0xEF, 0xE6, 0x35, 0x41, 0x38, 0x0D, 0x87, 0x4E, 0x30, 0x00, 0xFA, 0x48, 0x17,
        0x1F, 0x71, 0x75, 0x2F, 0x92, 0xD0, 0xA7, 0x6B, 0xA5, 0x97, 0xF2, 0x30, 0xF7, 0x50, 0xE5,
        0xF0, 0x8D, 0x57, 0xC2, 0xC9, 0x68, 0x6A, 0x1E, 0xAE, 0x26, 0x71, 0x00, 0x00, 0xFE, 0xE6,
        0xA7, 0xF8, 0xC8, 0xC5, 0xAC, 0xF5, 0xA7, 0x2F, 0x3D, 0x49, 0x7D, 0xB0, 0xCE, 0xDF, 0x24,
        0xDB, 0x39, 0x9C, 0x06, 0xD3, 0x8A, 0xAB, 0x40, 0x84, 0xEF, 0xD9, 0x36, 0xB3, 0x8D, 0xD7,
        0xF3, 0x55, 0xD1, 0x90, 0x00, 0xFE, 0xEE, 0x13, 0xF9, 0x5F, 0x92, 0xB4, 0x3F, 0xAE, 0x06,
        0x78, 0x80, 0xB9, 0xE3, 0xE9, 0x57, 0x84, 0xB7, 0xD0, 0x93, 0x06, 0x9C, 0x80, 0xE9, 0x2A,
        0x4D, 0xD2, 0xC4, 0x09, 0xAE, 0xE5, 0x73, 0xAF, 0x9B, 0xA9, 0x3F, 0x06, 0xAE, 0x03, 0x22,
        0x57, 0x53, 0x04, 0xF9, 0x81, 0xEC, 0x70, 0x76, 0xAE, 0xA3, 0xB5, 0xAE, 0x34, 0x89, 0xD5,
        0x76, 0x27, 0xA2, 0x66, 0xDA, 0x40, 0x00, 0x00,
    ];
    // S1-T06-CONF-R2-002 / SPEC-S1T06-R2-001: truncated VP8 partition must error at exact EOF.
    const VP8_TRUNCATED_ACCEPTED: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x7E, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x71, 0x00, 0x00, 0x00, 0xB0, 0x03, 0x00, 0x9D, 0x01, 0x2A, 0x34, 0x00, 0x0C, 0x00,
        0x06, 0x68, 0x8C, 0x11, 0x95, 0x5E, 0x27, 0xF2, 0x83, 0xBC, 0xB1, 0xD2, 0x24, 0x40, 0xA1,
        0x01, 0x83, 0x1D, 0xBC, 0x01, 0xD4, 0x81, 0xE7, 0xFE, 0x10, 0x94, 0x50, 0xAC, 0x00, 0xFD,
        0x31, 0xA3, 0xEA, 0xBA, 0xC6, 0x89, 0xCA, 0x9B, 0x10, 0x27, 0x67, 0xA8, 0x28, 0xA7, 0x45,
        0x0F, 0x7B, 0x96, 0x5E, 0x08, 0xF5, 0xBA, 0xB4, 0x35, 0x80, 0x8E, 0x54, 0x7C, 0xA2, 0xFF,
        0x76, 0xFF, 0x4A, 0x7E, 0x16, 0x10, 0xBF, 0x65, 0x42, 0xA7, 0x7F, 0x54, 0x79, 0xEC, 0xFA,
        0xEE, 0x95, 0xF4, 0xB6, 0xE7, 0x9B, 0x57, 0xFE, 0x88, 0x7D, 0x0D, 0x3A, 0xFC, 0x02, 0xA7,
        0xB9, 0x67, 0xED, 0xA4, 0x27, 0xFC, 0x98, 0x8B, 0x38, 0x3E, 0x5F, 0x69, 0x16, 0x00,
    ];
    // S1-T06-CONF-R2-003: valid VP8 residual conformance cases decode cleanly.
    const VP8_RESIDUAL_DIFF_A: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x5C, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x50, 0x00, 0x00, 0x00, 0x50, 0x03, 0x00, 0x9D, 0x01, 0x2A, 0x06, 0x00, 0x1F, 0x00,
        0x3F, 0x75, 0xA0, 0xC4, 0x4F, 0x2E, 0x06, 0x01, 0x00, 0x38, 0x05, 0xD1, 0x3D, 0x80, 0x13,
        0xA5, 0xEB, 0xAD, 0x9F, 0xFB, 0xA0, 0x00, 0x73, 0x98, 0x40, 0x00, 0xFF, 0x77, 0xC2, 0xD7,
        0xD3, 0x83, 0xF1, 0x4C, 0xE7, 0xF6, 0x13, 0x0D, 0x5D, 0xDC, 0xE9, 0xD4, 0x8B, 0xC4, 0xBF,
        0x42, 0xB2, 0xBF, 0x75, 0x12, 0xB2, 0x66, 0x5E, 0xEF, 0x5C, 0xA8, 0x58, 0x0D, 0xFC, 0x83,
        0x1F, 0x92, 0x3D, 0x54, 0x0D, 0xFE, 0x81, 0xE0, 0x00, 0x00,
    ];
    const VP8_RESIDUAL_DIFF_B: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x6C, 0x02, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x60, 0x02, 0x00, 0x00, 0x10, 0x13, 0x00, 0x9D, 0x01, 0x2A, 0x2A, 0x00, 0x3E, 0x00,
        0x02, 0x00, 0x34, 0x03, 0xF8, 0x17, 0xE0, 0xD6, 0x5F, 0xD1, 0x3F, 0x80, 0xFE, 0xDC, 0x7F,
        0x55, 0xF5, 0x84, 0xE8, 0xBF, 0xA0, 0xBF, 0x8C, 0x7F, 0x01, 0xFD, 0xC1, 0xFE, 0xF7, 0xFF,
        0xFF, 0xFF, 0xFE, 0x10, 0x2F, 0xFF, 0xFE, 0x9F, 0xA8, 0x1B, 0xFE, 0x4B, 0xF8, 0x0F, 0xEF,
        0xFE, 0xE0, 0x2F, 0xC4, 0x7F, 0xD0, 0x7F, 0x58, 0xFD, 0xFF, 0xFF, 0xFF, 0xD2, 0x07, 0xF8,
        0x0F, 0xF0, 0x5F, 0xC1, 0x5F, 0x8F, 0xFC, 0x1F, 0xD9, 0xC1, 0x07, 0x81, 0xFE, 0x03, 0xA0,
        0x03, 0xF6, 0x03, 0x62, 0x03, 0xFD, 0x9B, 0x35, 0x8B, 0xF3, 0x1F, 0xCC, 0x4F, 0xE0, 0x31,
        0x6B, 0xE9, 0x06, 0x99, 0xF2, 0x3F, 0x30, 0x9A, 0x37, 0xF8, 0x0F, 0x14, 0x1C, 0xE1, 0xC5,
        0xF7, 0x66, 0xDE, 0xF9, 0x3D, 0x00, 0xF9, 0x7B, 0x7A, 0x7C, 0xF4, 0x2B, 0xCC, 0x03, 0xFE,
        0x03, 0xF8, 0x0F, 0xFF, 0xFF, 0xFF, 0xFF, 0xC0, 0x73, 0x80, 0x7F, 0x80, 0xFF, 0x7D, 0xFF,
        0xFF, 0xFC, 0x1B, 0xF8, 0x6F, 0xC7, 0xFF, 0x57, 0xF8, 0x4F, 0x90, 0x77, 0x5A, 0xF1, 0x47,
        0x60, 0x00, 0xFE, 0xF3, 0xF4, 0xF7, 0xFB, 0x6F, 0xFE, 0xD1, 0xFF, 0x95, 0x3F, 0xFF, 0xC7,
        0x97, 0x53, 0xF1, 0x6B, 0x01, 0xFE, 0x74, 0x1A, 0x1C, 0xB6, 0x73, 0xCC, 0x53, 0x54, 0x1C,
        0x89, 0x72, 0xC4, 0x90, 0x7B, 0x41, 0xF5, 0xE9, 0xDC, 0xDD, 0x2A, 0x91, 0x3F, 0x7D, 0xFB,
        0xEC, 0x7B, 0xF8, 0xD8, 0x1F, 0xEE, 0x20, 0x4F, 0xFD, 0xB4, 0x4D, 0x7F, 0xB4, 0x7F, 0xD1,
        0xAC, 0x1F, 0xA2, 0xD5, 0x14, 0x8F, 0xBA, 0x75, 0xFC, 0x57, 0xE8, 0x05, 0x22, 0x7E, 0xE0,
        0xD6, 0x5D, 0xD4, 0xDF, 0xA5, 0x2F, 0x6D, 0x8B, 0xFC, 0xEF, 0x46, 0x9D, 0xB9, 0x0A, 0xFD,
        0x61, 0x3A, 0x9B, 0xF7, 0x7D, 0xE5, 0x27, 0x5E, 0xBE, 0x97, 0xFD, 0x7C, 0xD8, 0x7E, 0x5D,
        0x6A, 0x35, 0xBC, 0xDC, 0xE1, 0x49, 0x1F, 0xFB, 0x23, 0x43, 0x63, 0x51, 0x65, 0xCD, 0x43,
        0xBD, 0xC3, 0xA1, 0xC0, 0x17, 0x90, 0x4F, 0xB6, 0x64, 0x0B, 0x4C, 0xBC, 0x91, 0x5E, 0xD7,
        0xE4, 0x30, 0x73, 0x9B, 0x7C, 0x9C, 0xB3, 0x45, 0x84, 0xEC, 0xFC, 0x76, 0xE0, 0x4D, 0xF2,
        0x85, 0x55, 0x36, 0x23, 0x6C, 0xE9, 0x2F, 0x29, 0x6B, 0x4C, 0x1D, 0x78, 0x41, 0xC0, 0x0E,
        0x23, 0xE0, 0xEC, 0x9E, 0xE3, 0xB1, 0xC2, 0x15, 0x2E, 0x66, 0x7B, 0xE6, 0x91, 0x02, 0xE5,
        0x12, 0x56, 0x8F, 0xC7, 0x13, 0x03, 0x07, 0xA0, 0x0B, 0x38, 0x16, 0x5D, 0x7E, 0x50, 0x46,
        0xD2, 0x72, 0x74, 0x94, 0xCB, 0x3D, 0x32, 0x93, 0xEF, 0xEF, 0xED, 0x3C, 0x65, 0x74, 0xB1,
        0x20, 0x8C, 0xBF, 0x80, 0x69, 0x13, 0xD0, 0x08, 0xCE, 0xCD, 0xC7, 0xA4, 0x57, 0x3D, 0x80,
        0xFB, 0x40, 0x38, 0x09, 0xF3, 0xD4, 0xE3, 0xC3, 0x45, 0xED, 0xCF, 0xFF, 0xDC, 0x21, 0x4F,
        0xAB, 0xBA, 0x9E, 0xDA, 0x0B, 0x2F, 0xDE, 0x5D, 0x9B, 0xB5, 0x0F, 0x72, 0xF8, 0x80, 0x87,
        0xA8, 0xDF, 0x62, 0x35, 0x6A, 0x40, 0x98, 0x9B, 0xAD, 0x19, 0x80, 0x61, 0x33, 0x15, 0x87,
        0xD6, 0xC5, 0xC3, 0x98, 0x40, 0x69, 0xE0, 0x7E, 0xD3, 0x42, 0x35, 0x41, 0x89, 0xC5, 0x01,
        0x72, 0xCB, 0x88, 0xE3, 0x2D, 0x93, 0xFA, 0xBE, 0x41, 0x22, 0x99, 0x3D, 0x81, 0x65, 0xBE,
        0x26, 0x88, 0xA4, 0x8A, 0xFD, 0x43, 0x06, 0xE7, 0x9A, 0x19, 0xA9, 0x74, 0xAC, 0x2F, 0xD7,
        0xD5, 0xED, 0xB7, 0x88, 0x70, 0x1B, 0x35, 0xFE, 0x7F, 0x9F, 0x8B, 0xC5, 0x9F, 0x06, 0x8F,
        0x75, 0xE3, 0xFA, 0x4A, 0xE7, 0x01, 0x71, 0xAF, 0x45, 0xDB, 0x9A, 0x69, 0x50, 0xDE, 0x83,
        0xFF, 0xFD, 0xD3, 0xE5, 0xF8, 0x87, 0x1F, 0xD3, 0xD9, 0x75, 0x2C, 0x3F, 0xA1, 0x74, 0x26,
        0x41, 0x59, 0x40, 0x82, 0xC2, 0x0A, 0x1F, 0x35, 0x7C, 0x04, 0x9F, 0x33, 0x58, 0x3A, 0xF0,
        0x83, 0x80, 0x1C, 0x31, 0x17, 0xE5, 0x83, 0xEB, 0x4A, 0xA1, 0x2C, 0x37, 0x60, 0x29, 0xD9,
        0xDC, 0xFC, 0xD8, 0x15, 0x65, 0x1B, 0x1B, 0x42, 0x21, 0x23, 0x08, 0x3A, 0x1D, 0x87, 0xD5,
        0x4C, 0xE6, 0xBF, 0x77, 0xED, 0x9A, 0x06, 0x73, 0x32, 0x31, 0x54, 0xA0, 0xB0, 0x2F, 0x35,
        0x8B, 0xBF, 0x9F, 0x7E, 0xDD, 0xB8, 0x75, 0x77, 0x8D, 0x5F, 0xE7, 0xF9, 0x90, 0x71, 0xAB,
        0xC0, 0x66, 0xC9, 0x5C, 0x66, 0x29, 0xAD, 0xBE, 0x49, 0x25, 0x65, 0xA8, 0x00,
    ];
    assert!(decode_rgb(ALPH_CORRUPT_RGB_IGNORED).is_err());
    assert!(decode_rgba(ALPH_CORRUPT_RGB_IGNORED).is_err());
    assert!(decode_rgb(VP8_TRUNCATED_ACCEPTED).is_err());
    assert!(decode_rgba(VP8_TRUNCATED_ACCEPTED).is_err());
    let (wa, ha, rgba_a) = decode_rgba(VP8_RESIDUAL_DIFF_A).unwrap();
    assert_eq!((wa, ha, rgba_a.len()), (6, 31, 6 * 31 * 4));
    let (wb, hb, rgb_b) = decode_rgb(VP8_RESIDUAL_DIFF_B).unwrap();
    assert_eq!((wb, hb, rgb_b.len()), (42, 62, 42 * 62 * 3));
}

#[test]
fn test_vp8_idct_pass1_wrap16_repro() {
    const VP8_IDCT_PASS1_WRAP16_REPRO: &[u8] = &[
        0x52, 0x49, 0x46, 0x46, 0x80, 0x08, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38,
        0x20, 0x73, 0x08, 0x00, 0x00, 0x30, 0x24, 0x00, 0x9D, 0x01, 0x2A, 0x38, 0x00, 0x33, 0x00,
        0x3E, 0x8D, 0x40, 0x9B, 0x4B, 0xA5, 0xA4, 0xAA, 0xA9, 0x08, 0x09, 0x40, 0x11, 0x8D, 0x69,
        0x3B, 0x91, 0x78, 0x6E, 0x9A, 0xC8, 0x2F, 0xAE, 0x9F, 0x15, 0xD8, 0x33, 0x40, 0xFF, 0x28,
        0xFE, 0xB1, 0xE8, 0x0B, 0xF9, 0xD7, 0xF6, 0x9E, 0xD1, 0x7E, 0x53, 0xFB, 0x0F, 0xD0, 0x43,
        0x94, 0x7F, 0x68, 0xF5, 0x03, 0xF9, 0x57, 0xF6, 0x03, 0xBB, 0x67, 0x90, 0x4F, 0x75, 0xFA,
        0x33, 0x7E, 0xB8, 0xFF, 0xB7, 0xF6, 0x77, 0xFB, 0xBF, 0xEC, 0x4F, 0xF9, 0x2F, 0x50, 0x9F,
        0x27, 0xFE, 0xF9, 0xFA, 0xD3, 0xEE, 0x07, 0xF3, 0x67, 0xA2, 0xBF, 0xD9, 0xFF, 0xF4, 0xFF,
        0x9F, 0xFF, 0x7B, 0xE8, 0x17, 0xF3, 0xBF, 0xED, 0x5F, 0xFB, 0xBF, 0xBD, 0xFB, 0x81, 0xFE,
        0x61, 0xFD, 0x9B, 0xFF, 0x57, 0xF7, 0xFF, 0xF6, 0x7F, 0xFF, 0xFF, 0xFF, 0xFC, 0x96, 0xFF,
        0xFF, 0xF7, 0x24, 0xFD, 0x53, 0xF6, 0x3A, 0xFE, 0x03, 0xFB, 0xE4, 0x39, 0x82, 0xFC, 0xD3,
        0xE6, 0x71, 0x36, 0xD9, 0x12, 0x83, 0xD9, 0x04, 0xD8, 0xDF, 0xC9, 0x6B, 0x12, 0x11, 0x7B,
        0x71, 0xFF, 0x75, 0xF5, 0x03, 0xE5, 0x57, 0xE5, 0x5F, 0xEA, 0x07, 0xFA, 0x4F, 0xFB, 0x3F,
        0x50, 0x3F, 0xB2, 0x9E, 0xB0, 0x5F, 0xE9, 0x7D, 0x40, 0xFA, 0x00, 0xFF, 0x35, 0xFF, 0x7B,
        0xEB, 0x07, 0xFF, 0x37, 0xD8, 0x17, 0xFA, 0x1F, 0xF9, 0x1F, 0x60, 0xCF, 0xD9, 0x0F, 0x4B,
        0xBF, 0xDD, 0xBF, 0x80, 0xFF, 0xEC, 0x5F, 0xF1, 0xBF, 0x74, 0x7D, 0xB2, 0x3F, 0xFF, 0xFB,
        0x00, 0xFA, 0x00, 0xDE, 0x9A, 0x17, 0xDF, 0x52, 0x74, 0x81, 0xE2, 0x83, 0xFA, 0x6F, 0x86,
        0x1F, 0xC3, 0xFC, 0xA7, 0x79, 0xD0, 0x7C, 0xBD, 0xE7, 0x13, 0xE6, 0x2F, 0x60, 0x1F, 0xD6,
        0xBF, 0x45, 0x5F, 0x54, 0xDF, 0xB2, 0xFE, 0xC6, 0xBF, 0xAD, 0x8A, 0xF2, 0xD6, 0x09, 0x18,
        0x49, 0x38, 0xAF, 0x19, 0x22, 0x51, 0xA5, 0x3C, 0x71, 0xE1, 0xCE, 0x7F, 0x85, 0x1A, 0x03,
        0x0C, 0x02, 0xA7, 0x74, 0xD5, 0xB0, 0x4D, 0x2B, 0x62, 0x28, 0xAD, 0xDD, 0x52, 0x3C, 0x89,
        0x71, 0x88, 0x09, 0xB8, 0xFE, 0x4B, 0x9F, 0x2C, 0xFE, 0x99, 0xB8, 0xF8, 0x5F, 0x07, 0x17,
        0xFE, 0x70, 0xD9, 0x08, 0x91, 0xAA, 0x83, 0x9A, 0x98, 0x6A, 0x55, 0x49, 0x4B, 0x2F, 0x5A,
        0xAC, 0x42, 0x4A, 0x93, 0x7D, 0x5C, 0xA6, 0x7A, 0x63, 0x2F, 0xF1, 0x83, 0x69, 0xE2, 0xAA,
        0x14, 0xEA, 0xE4, 0x76, 0xBF, 0x72, 0x87, 0x8F, 0xC7, 0x28, 0x19, 0x15, 0x42, 0x9A, 0xBE,
        0x17, 0xC8, 0x71, 0x0E, 0xE1, 0x9E, 0x9D, 0xD1, 0x8F, 0xB0, 0x19, 0x52, 0x14, 0x73, 0xCF,
        0x30, 0x0A, 0xCF, 0x3F, 0xD3, 0xDF, 0x21, 0xEC, 0x76, 0x34, 0xF8, 0x24, 0x82, 0x37, 0x3F,
        0x8F, 0x97, 0xF2, 0x40, 0x28, 0xB1, 0x91, 0x29, 0x83, 0xF9, 0xAF, 0x20, 0x90, 0x66, 0x20,
        0x5D, 0xA5, 0x94, 0xD3, 0x3A, 0x76, 0x23, 0xED, 0x56, 0xC1, 0xAA, 0xC6, 0x06, 0xD1, 0xED,
        0xD1, 0xAD, 0x55, 0x3E, 0xDF, 0x7B, 0x7F, 0xBE, 0x87, 0xEF, 0x22, 0x49, 0xD4, 0xB0, 0x3C,
        0x42, 0xA7, 0x65, 0xCB, 0x01, 0x7E, 0x60, 0xA8, 0x6C, 0xD5, 0x68, 0x5F, 0x32, 0xAE, 0x64,
        0x54, 0xFE, 0xD7, 0x85, 0xDE, 0xF9, 0xDC, 0x1B, 0xB8, 0x03, 0x37, 0x34, 0x9C, 0xAD, 0x32,
        0x93, 0x9F, 0xFE, 0x57, 0xF7, 0xE4, 0x69, 0x45, 0xE8, 0xD8, 0xBD, 0x19, 0x01, 0xFE, 0x96,
        0xDD, 0xA5, 0x5C, 0xB0, 0xA6, 0x39, 0xEF, 0x37, 0x19, 0xFC, 0xD2, 0xDD, 0xB8, 0xB6, 0xC9,
        0xF2, 0x48, 0xE5, 0x81, 0x73, 0x7F, 0xD0, 0x45, 0xDF, 0xC9, 0xCA, 0x34, 0xFA, 0x7D, 0x90,
        0xCE, 0xA9, 0x0D, 0xC9, 0xA8, 0x9F, 0xD8, 0x92, 0x20, 0x8F, 0x5D, 0x86, 0x0C, 0x46, 0xFD,
        0xB8, 0x8E, 0x1A, 0xF9, 0xA8, 0xBB, 0xEE, 0x58, 0x12, 0x08, 0xA8, 0x83, 0x26, 0xF5, 0x87,
        0xAB, 0x17, 0xAC, 0x91, 0x61, 0x60, 0x4B, 0x52, 0x17, 0xCE, 0xAF, 0x08, 0x89, 0x1B, 0x93,
        0x39, 0x69, 0xE3, 0x34, 0x67, 0x71, 0x85, 0x99, 0x7B, 0xC7, 0x8D, 0xD1, 0xAA, 0x34, 0x86,
        0xFE, 0xB8, 0x3D, 0xF2, 0xE6, 0x70, 0xE1, 0xAE, 0xF3, 0x4C, 0xF6, 0xCC, 0x7E, 0x9E, 0x07,
        0x98, 0x4C, 0x9D, 0x96, 0xC8, 0xB0, 0x3C, 0x17, 0x5C, 0x13, 0xDC, 0x6D, 0xE9, 0x7A, 0x95,
        0xD0, 0xAA, 0x1B, 0x5E, 0x58, 0xEA, 0x49, 0x58, 0x3D, 0x79, 0xC2, 0x7E, 0x11, 0x4C, 0xA7,
        0xAD, 0xE7, 0x8F, 0x64, 0x04, 0x09, 0x9E, 0x53, 0xBC, 0xA1, 0x07, 0x77, 0x1F, 0xD6, 0xAC,
        0xC1, 0x5F, 0x4A, 0xA1, 0xFB, 0x3A, 0xF4, 0x61, 0xFD, 0x70, 0xF4, 0x19, 0x8A, 0xC6, 0xA2,
        0x1E, 0x50, 0xF8, 0x22, 0x00, 0x9A, 0xA6, 0x30, 0x38, 0x02, 0x63, 0x1E, 0x8C, 0x42, 0x96,
        0x53, 0xF4, 0xDB, 0xFD, 0x6A, 0xB0, 0x24, 0x09, 0x98, 0x1B, 0x7D, 0x1B, 0xB9, 0x01, 0x3C,
        0x12, 0xA4, 0xA6, 0xFE, 0x1B, 0x7D, 0xBB, 0x4B, 0xD2, 0x2D, 0x95, 0xCD, 0xC2, 0xBC, 0x2B,
        0xA7, 0x1B, 0x57, 0xC0, 0xD6, 0x48, 0x0C, 0x8E, 0x5A, 0xDE, 0x9E, 0x3D, 0xDC, 0x6D, 0xE1,
        0x2D, 0xC5, 0xC4, 0xA5, 0xC6, 0xB2, 0x5A, 0x2F, 0xB2, 0xC5, 0x77, 0x76, 0xD5, 0xCB, 0x2E,
        0x33, 0x5E, 0x0F, 0x7D, 0xDA, 0x6D, 0x7C, 0x9C, 0x0D, 0xEC, 0x33, 0x61, 0xC2, 0x9D, 0xE1,
        0x10, 0x9D, 0xE9, 0xBC, 0x3F, 0xEC, 0xA9, 0x69, 0x12, 0x85, 0xC5, 0x06, 0xE3, 0xB3, 0xFF,
        0xA1, 0x7A, 0x1A, 0x16, 0xB5, 0xB5, 0xDB, 0xA1, 0x08, 0xEE, 0xA3, 0x57, 0x77, 0x5E, 0x6A,
        0xA9, 0xA0, 0x27, 0x13, 0x95, 0xC9, 0x48, 0x09, 0x7D, 0x3D, 0x82, 0xEA, 0x7F, 0x80, 0xDA,
        0x4B, 0xBF, 0x3A, 0x96, 0x7A, 0x86, 0x23, 0xE9, 0xDA, 0x8B, 0x39, 0xE6, 0x23, 0x90, 0xEB,
        0x65, 0x32, 0x8E, 0x26, 0xBA, 0x6A, 0x26, 0x6F, 0x3D, 0xD5, 0xB2, 0xE8, 0xA4, 0x9A, 0x01,
        0xBA, 0xDA, 0x27, 0x16, 0x22, 0x16, 0x0E, 0xB0, 0xBA, 0x42, 0x05, 0x74, 0x64, 0x72, 0xBB,
        0x9B, 0x73, 0x7C, 0x86, 0xAF, 0x70, 0x90, 0x1E, 0x7D, 0xF2, 0x02, 0xBF, 0xFD, 0xA3, 0x19,
        0x97, 0x6C, 0x61, 0xCC, 0xFB, 0x49, 0x31, 0xE0, 0x41, 0x47, 0x71, 0x97, 0xE2, 0xC7, 0xB7,
        0xBA, 0x50, 0x5F, 0x3F, 0xCA, 0x25, 0xDF, 0x5F, 0xE0, 0x55, 0xC2, 0x67, 0x9E, 0x21, 0x82,
        0xB6, 0x28, 0x29, 0x79, 0xB7, 0xFF, 0x81, 0x16, 0xC9, 0x38, 0x27, 0x04, 0xB8, 0x95, 0x3E,
        0xDA, 0xC2, 0x41, 0x13, 0x7F, 0x43, 0x6D, 0x4A, 0x38, 0xF6, 0xF6, 0xF8, 0xA9, 0x8A, 0x09,
        0x50, 0xCC, 0x32, 0x1A, 0x40, 0xDE, 0x9B, 0x91, 0xCD, 0x54, 0x14, 0x76, 0xCB, 0xC4, 0x63,
        0xEA, 0x23, 0x84, 0xB3, 0x63, 0x54, 0x9D, 0xDF, 0xD7, 0xFC, 0xB8, 0x7B, 0xAC, 0x25, 0x57,
        0x25, 0x3B, 0xCA, 0x46, 0x92, 0x4E, 0x27, 0x0F, 0xC7, 0xF1, 0xC9, 0x0F, 0xCA, 0x78, 0x27,
        0x9F, 0x09, 0x56, 0x48, 0x63, 0x7C, 0x4F, 0x0F, 0xC2, 0xC3, 0x83, 0x24, 0x80, 0x41, 0xB7,
        0xB2, 0xBE, 0xA0, 0x2A, 0x2E, 0x87, 0x04, 0x17, 0x66, 0x86, 0xA9, 0xDD, 0x86, 0x49, 0x54,
        0xC7, 0x42, 0x04, 0xA3, 0x47, 0x18, 0x7A, 0x8A, 0xEC, 0x24, 0x09, 0x34, 0xA4, 0xD6, 0x75,
        0xD7, 0x42, 0x76, 0x27, 0x8E, 0xDB, 0x20, 0x13, 0xCC, 0x11, 0xCB, 0x4F, 0x36, 0x29, 0x2C,
        0x68, 0x1F, 0xE7, 0x6A, 0xA7, 0xB0, 0x38, 0xF7, 0xDF, 0x76, 0x4F, 0x2A, 0xA5, 0xCA, 0xFA,
        0x4C, 0x5D, 0x29, 0xFC, 0x7C, 0x3D, 0xE4, 0x5B, 0xAC, 0x28, 0xE8, 0x61, 0xDA, 0x17, 0xFC,
        0x74, 0x6E, 0x23, 0x27, 0xB3, 0xC0, 0xCD, 0x05, 0x11, 0x74, 0x48, 0xC0, 0xA4, 0xC9, 0xAE,
        0x13, 0xE1, 0xF3, 0x2A, 0x65, 0x9B, 0x0E, 0x33, 0x71, 0x94, 0x88, 0xC3, 0x12, 0x10, 0xE2,
        0x79, 0x23, 0x86, 0x0D, 0x2C, 0x42, 0x29, 0x1B, 0x1B, 0xAB, 0xCC, 0x2D, 0x05, 0xF0, 0xCF,
        0x6E, 0xA5, 0xAF, 0x91, 0x4A, 0x26, 0x86, 0x13, 0x1E, 0x6E, 0x9F, 0x70, 0xE9, 0x3C, 0x14,
        0xBA, 0x36, 0xE2, 0x7D, 0x1E, 0xBD, 0x2A, 0x95, 0xFA, 0x7E, 0x27, 0x98, 0xE2, 0x5F, 0x28,
        0x71, 0x2E, 0x5F, 0x49, 0xE4, 0x10, 0x9C, 0xD8, 0xD7, 0x0B, 0x8C, 0x1C, 0x7A, 0xEF, 0x29,
        0x00, 0x45, 0xCD, 0xCB, 0xA2, 0xC7, 0xF0, 0x01, 0xB8, 0x66, 0x7B, 0xE9, 0x41, 0x55, 0x2D,
        0x97, 0xED, 0x41, 0x6E, 0xB1, 0x8D, 0xFB, 0xAB, 0xFD, 0x71, 0x1F, 0xCA, 0xA2, 0x35, 0x2A,
        0x1D, 0xA4, 0x05, 0x57, 0x04, 0x54, 0x58, 0x90, 0x74, 0x05, 0x03, 0x09, 0x8B, 0x78, 0x48,
        0x17, 0x56, 0xB6, 0xAC, 0x39, 0xC8, 0xA9, 0x90, 0x5B, 0x5A, 0x5B, 0x27, 0x8F, 0xF2, 0xFF,
        0x59, 0x2F, 0x81, 0x58, 0x2F, 0x0D, 0x1C, 0x26, 0xB2, 0xFC, 0xEA, 0xBE, 0xCA, 0x2E, 0xB3,
        0x55, 0xC4, 0xA6, 0xC3, 0xD9, 0x1F, 0x59, 0x45, 0x97, 0x02, 0xD7, 0x5F, 0x69, 0xEF, 0x2D,
        0x8E, 0xDE, 0x35, 0x96, 0xBB, 0x27, 0x13, 0xB5, 0xFF, 0x1E, 0xA8, 0x87, 0x0D, 0xED, 0x0D,
        0xE4, 0x3B, 0xDB, 0x92, 0xA5, 0xD0, 0x7D, 0xC9, 0xB2, 0xF7, 0xC9, 0xD4, 0x09, 0x11, 0xFA,
        0xE9, 0x9F, 0x51, 0xBB, 0x50, 0x05, 0x62, 0x17, 0x24, 0x2D, 0xFA, 0x93, 0xB2, 0xEA, 0x72,
        0xDB, 0xE5, 0xAC, 0xD6, 0x0C, 0x9C, 0x33, 0xE3, 0xE0, 0x01, 0x0A, 0x93, 0x56, 0x8A, 0xF5,
        0xA5, 0x0D, 0x54, 0x4A, 0x70, 0xD9, 0xDF, 0x0F, 0xFF, 0x94, 0x1C, 0xB8, 0x9C, 0x19, 0xA8,
        0x34, 0xA8, 0xE0, 0x80, 0x4B, 0x4C, 0x1A, 0x6A, 0x67, 0xD8, 0x0D, 0x0E, 0xBA, 0xCD, 0x80,
        0xA8, 0xBF, 0xCC, 0x6A, 0x03, 0xC4, 0xE9, 0x2E, 0xAE, 0x9A, 0x06, 0x33, 0x48, 0x2B, 0x9E,
        0x5B, 0x5A, 0x53, 0x5F, 0x22, 0x0F, 0x9A, 0x9E, 0xEA, 0xCF, 0xF9, 0x06, 0x04, 0xD4, 0x96,
        0xA8, 0xA2, 0x88, 0x6B, 0xBC, 0xF9, 0x2B, 0x40, 0x14, 0x01, 0xD8, 0xE6, 0xC3, 0x21, 0xF7,
        0xCD, 0xE4, 0x81, 0x53, 0x82, 0xFE, 0x84, 0xBA, 0x4C, 0xCD, 0xE4, 0x9B, 0x50, 0x3F, 0x46,
        0xBF, 0x78, 0x30, 0xDB, 0xF0, 0x95, 0x3A, 0x27, 0x5E, 0x4F, 0x27, 0xD7, 0x8C, 0x41, 0x80,
        0xB2, 0x84, 0x7F, 0xDC, 0xBB, 0xDF, 0x0E, 0xD6, 0x9B, 0x63, 0x82, 0x46, 0x3A, 0x98, 0xB5,
        0x52, 0x81, 0x43, 0x6B, 0xF6, 0xBE, 0x5F, 0xC9, 0x71, 0xD2, 0xD9, 0x9D, 0x64, 0x2D, 0x7E,
        0x6E, 0x33, 0x90, 0x6E, 0xCA, 0x80, 0x77, 0x43, 0x2D, 0xFD, 0x37, 0x18, 0xD8, 0xA4, 0x9D,
        0xEE, 0xDC, 0x6F, 0xF9, 0x08, 0x50, 0x67, 0xF2, 0xEC, 0x11, 0x37, 0xCD, 0x99, 0x92, 0x32,
        0x18, 0xDB, 0xE7, 0x2D, 0xAA, 0xB5, 0x81, 0xA7, 0x1A, 0x20, 0xC0, 0xF2, 0x13, 0x72, 0x22,
        0x51, 0xA4, 0xFA, 0x64, 0x56, 0x78, 0x44, 0x1F, 0xFE, 0x53, 0x7D, 0x2D, 0xAF, 0x94, 0x08,
        0x66, 0x53, 0xB4, 0x93, 0x9E, 0x58, 0xBD, 0x6A, 0xC0, 0xF3, 0x02, 0xD3, 0xA4, 0x77, 0xB2,
        0x0F, 0xB2, 0xB0, 0x47, 0xE6, 0x57, 0x05, 0xE5, 0x7F, 0xF1, 0xB4, 0xA0, 0x12, 0xBF, 0xA0,
        0x36, 0x61, 0x0B, 0xAC, 0xB8, 0x3B, 0x80, 0x04, 0x79, 0x4F, 0xDF, 0x57, 0xC8, 0x93, 0x4F,
        0x78, 0x5A, 0xBD, 0xD3, 0x03, 0x84, 0xC9, 0xFC, 0x7C, 0x88, 0x32, 0xA1, 0x28, 0x05, 0xAE,
        0xD3, 0x74, 0xBE, 0x19, 0x72, 0xDC, 0xA5, 0xA3, 0xFF, 0xE7, 0xF9, 0x86, 0x73, 0xD7, 0xEA,
        0xA1, 0x3C, 0x3C, 0x2F, 0x72, 0x3E, 0xC0, 0x39, 0x1A, 0xA8, 0x81, 0x4A, 0x75, 0x67, 0x5F,
        0x5D, 0xAB, 0x2B, 0xAB, 0xC2, 0x56, 0x6E, 0xE4, 0x2B, 0xA6, 0x5A, 0xEC, 0xCB, 0xAE, 0xCD,
        0x7D, 0xB9, 0xFD, 0xD2, 0x7E, 0x1C, 0xE0, 0x7B, 0xD2, 0xB9, 0x1A, 0xA7, 0x11, 0x00, 0x8A,
        0x6B, 0xE4, 0xE7, 0xBF, 0xD4, 0x2E, 0xAD, 0x99, 0x43, 0x11, 0x9F, 0x9B, 0xAB, 0xEE, 0x16,
        0x25, 0xCD, 0xEF, 0xD1, 0x4E, 0xD1, 0xA4, 0xAB, 0x90, 0xCC, 0x92, 0x61, 0x8E, 0x69, 0xDC,
        0x6D, 0x8E, 0xD7, 0xB9, 0x65, 0x2C, 0x7B, 0x37, 0x36, 0xB4, 0x33, 0x63, 0x9F, 0x96, 0x8E,
        0x02, 0x93, 0x77, 0x33, 0x76, 0xC0, 0xB7, 0xE7, 0x5F, 0x50, 0xD4, 0x71, 0x68, 0xD3, 0xAC,
        0xC5, 0xB7, 0x61, 0x4D, 0x09, 0x9F, 0x6F, 0x7C, 0x6D, 0xB9, 0x89, 0x7C, 0x6C, 0x5F, 0x47,
        0xD1, 0xFF, 0xBB, 0x6F, 0x35, 0xC9, 0x82, 0xD2, 0x99, 0xD7, 0xC4, 0x62, 0xBC, 0x67, 0xB1,
        0x3E, 0x82, 0xA9, 0x22, 0xD9, 0xB1, 0xBC, 0x07, 0xCB, 0xD0, 0x3D, 0xEF, 0xBA, 0x2E, 0x3C,
        0xE1, 0xBA, 0x1A, 0x1E, 0x59, 0x66, 0x89, 0x5E, 0xDB, 0x23, 0x1E, 0x8D, 0x6A, 0xBD, 0x91,
        0xEF, 0xC6, 0xCA, 0x14, 0xE1, 0xE8, 0x86, 0xD7, 0x63, 0x00, 0xC1, 0x9E, 0x93, 0x1D, 0x1A,
        0x6D, 0xB1, 0x17, 0xFD, 0xB4, 0x78, 0x2D, 0x4F, 0xEA, 0xF7, 0x8F, 0x17, 0x01, 0x8F, 0xD1,
        0xF9, 0xA9, 0xC2, 0xA9, 0x6C, 0x1A, 0xF2, 0xC1, 0x29, 0xF5, 0x5A, 0x7C, 0xB9, 0xC6, 0xAA,
        0x8E, 0xF3, 0x98, 0xFD, 0xC0, 0xA5, 0xAC, 0xFA, 0xAF, 0x09, 0xA7, 0x1D, 0x3B, 0x02, 0x56,
        0x59, 0xCC, 0xF5, 0xC4, 0x4F, 0xA9, 0x83, 0xCF, 0xAD, 0x1E, 0xF5, 0xEA, 0x6A, 0x8B, 0x03,
        0x47, 0xC6, 0xDC, 0x5B, 0xAD, 0x7C, 0x2F, 0xB1, 0xA9, 0xEF, 0xDA, 0x73, 0x16, 0x97, 0x7B,
        0xA1, 0x35, 0x92, 0x70, 0xCB, 0x7C, 0x8B, 0x9C, 0xB4, 0x63, 0xBE, 0x0D, 0x46, 0x60, 0xBB,
        0x2A, 0x5E, 0x8B, 0xE7, 0x71, 0x8B, 0x0C, 0x5E, 0xF0, 0x59, 0x54, 0xD6, 0xA6, 0xAF, 0xB9,
        0x2D, 0x08, 0xF7, 0x23, 0xCF, 0xEF, 0xA7, 0xE0, 0xF4, 0x6D, 0x7E, 0x8A, 0x53, 0x4B, 0x50,
        0xC6, 0x7E, 0xA3, 0xB9, 0xD7, 0xAA, 0x17, 0xEA, 0x22, 0x8D, 0x42, 0x3F, 0x23, 0x7D, 0xA4,
        0x4A, 0x02, 0x52, 0x7A, 0x53, 0xE0, 0xEA, 0x1E, 0x7A, 0xAA, 0x30, 0xD4, 0xFD, 0x47, 0x43,
        0x69, 0xB7, 0x37, 0x7A, 0xB9, 0x43, 0xF8, 0xF8, 0x0B, 0xC1, 0x91, 0x96, 0xBF, 0x37, 0x2C,
        0xCD, 0x76, 0xDF, 0x1D, 0x32, 0x4C, 0xC9, 0x07, 0xD4, 0xEE, 0xD7, 0xC0, 0x63, 0x03, 0xE0,
        0x60, 0x51, 0x71, 0x1C, 0x1F, 0x12, 0x7D, 0xCF, 0xCF, 0xC4, 0xB9, 0xB4, 0x72, 0xC0, 0x83,
        0xB3, 0x11, 0x91, 0x90, 0x4C, 0x32, 0xF9, 0xBE, 0x38, 0xE4, 0x91, 0x63, 0x34, 0x05, 0x85,
        0x7F, 0xAE, 0xCE, 0x98, 0xA6, 0x6F, 0x6B, 0xAF, 0x2E, 0x0A, 0x6D, 0xF3, 0x85, 0xEB, 0xD3,
        0x14, 0xA1, 0x94, 0xE4, 0x22, 0x74, 0x5F, 0x5D, 0x36, 0x9E, 0xF6, 0x0B, 0x28, 0xA8, 0x34,
        0x82, 0xE5, 0x5B, 0xAD, 0xE9, 0xF9, 0x8A, 0x90, 0x12, 0xE8, 0x11, 0xF3, 0x82, 0x19, 0xB1,
        0x5D, 0x2F, 0xCC, 0x41, 0x33, 0xD6, 0x9C, 0x72, 0x3D, 0xE8, 0x6B, 0x98, 0x81, 0xFD, 0x1D,
        0x5E, 0x6A, 0x19, 0xBE, 0x05, 0x75, 0xC6, 0x21, 0x60, 0x3A, 0xCD, 0x51, 0xCE, 0x60, 0x28,
        0xAF, 0xCA, 0x06, 0x0C, 0x22, 0xE4, 0x8F, 0xD4, 0x57, 0x50, 0x14, 0x14, 0xF3, 0xEE, 0x6C,
        0xAF, 0x58, 0x26, 0xD2, 0x7F, 0xB2, 0x1D, 0x9B, 0x37, 0x31, 0xE2, 0x4C, 0x7A, 0x9E, 0xE5,
        0x50, 0xD9, 0x3F, 0x22, 0x98, 0xCD, 0x3D, 0x58, 0xC2, 0xF3, 0x44, 0x6C, 0x18, 0xC9, 0x91,
        0xC3, 0xDD, 0x2C, 0x64, 0xBF, 0xE2, 0xB1, 0xA7, 0xF2, 0x3F, 0x55, 0xC6, 0xD3, 0x13, 0x3B,
        0x40, 0x1F, 0xF4, 0xA4, 0xEF, 0x59, 0xC0, 0xF8, 0x1F, 0x8A, 0x2D, 0x67, 0xFE, 0x3E, 0x4F,
        0xAF, 0x81, 0x99, 0x92, 0x81, 0x5F, 0x4D, 0xB1, 0x58, 0xA7, 0x8A, 0x95, 0x7F, 0x2B, 0xA1,
        0x09, 0x46, 0x5D, 0xC6, 0xC6, 0xFA, 0x9C, 0xF5, 0xB5, 0x56, 0x3C, 0x19, 0x34, 0xC8, 0x03,
        0xDD, 0x6C, 0x44, 0x76, 0x9B, 0xDD, 0x34, 0x3E, 0x26, 0xC9, 0xC8, 0xB1, 0xB1, 0x49, 0x94,
        0x63, 0xCD, 0xF0, 0x5B, 0x31, 0x20, 0x7A, 0xE1, 0x12, 0x0D, 0xC7, 0x32, 0xA0, 0x13, 0x4D,
        0x20, 0xBE, 0x5E, 0xF4, 0x11, 0x3F, 0x6C, 0x4B, 0xDE, 0x33, 0x63, 0x59, 0x26, 0xC7, 0x24,
        0x2E, 0x09, 0xAD, 0x26, 0x99, 0x25, 0x80, 0x00, 0x00,
    ];
    let (w, h, rgb) = decode_rgb(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    assert_eq!((w, h, rgb.len()), (56, 51, 56 * 51 * 3));
    let dm = webp_rs::riff::demux_webp(VP8_IDCT_PASS1_WRAP16_REPRO).unwrap();
    let webp_rs::riff::ImagePayload::Lossy { vp8: payload, .. } = dm.payload else {
        panic!("expected lossy payload");
    };
    let yuv = webp_rs::vp8::decode_vp8_yuv(payload, true).unwrap();
    let last_v_row = 25 * yuv.uv_stride;
    assert_eq!(
        &yuv.v[last_v_row..last_v_row + 8],
        &[118, 124, 115, 129, 0, 0, 255, 255]
    );
}

#[test]
fn test_bool_tree_bounds_and_depth_validation() {
    let valid = [0xAAu8; 8];
    let mut r = Vp8BitReader::new(&valid).unwrap();
    // Out-of-bounds probability index
    assert!(matches!(
        r.read_tree(&[0, -1], &[]),
        Err(WebpError::InvalidBitstream(_))
    ));
    // Out-of-bounds node index (`idx + 1 >= tree.len()`)
    assert!(matches!(
        r.read_tree(&[0], &[128]),
        Err(WebpError::InvalidBitstream(_))
    ));
    // i8::MIN leaf overflow
    assert!(matches!(
        r.read_tree(&[i8::MIN, i8::MIN], &[128]),
        Err(WebpError::InvalidBitstream(_))
    ));
    // Cyclic / depth > 16 tree (`2 -> 2 -> 2 ...`)
    assert!(matches!(
        r.read_tree(&[2, 2, 2, 2], &[128, 128]),
        Err(WebpError::InvalidBitstream(_))
    ));

    let mut w = Vp8BitWriter::new();
    // Out-of-bounds node index in write_tree
    assert!(matches!(
        w.write_tree(&[0], &[128], 0),
        Err(WebpError::InvalidInput(_))
    ));
    // Out-of-bounds probability index in write_tree
    assert!(matches!(
        w.write_tree(&[0, -1], &[], 0),
        Err(WebpError::InvalidInput(_))
    ));
    // i8::MIN leaf overflow in write_tree
    assert!(matches!(
        w.write_tree(&[i8::MIN, i8::MIN], &[128], 0),
        Err(WebpError::InvalidInput(_))
    ));
    // Cyclic / depth > 16 tree in write_tree
    assert!(matches!(
        w.write_tree(&[2, 2, 2, 2], &[128, 128], 0),
        Err(WebpError::InvalidInput(_))
    ));
    // Missing symbol in valid tree
    assert!(matches!(
        w.write_tree(&[0, -1], &[128], 9),
        Err(WebpError::InvalidInput(_))
    ));
}

#[rustfmt::skip]
const RFC_COEFF_UPDATE_PROBS: [u8; 1056] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 241, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 249, 253, 253, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255, 234, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 254, 253, 255, 254, 255, 255, 255, 255, 255,
    255, 250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 217, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255, 234, 250,
    241, 250, 253, 255, 253, 254, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238,
    253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 247, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255,
    255, 255, 255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255,
    255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254, 255, 255, 255, 255,
    255, 255, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255, 248, 254,
    249, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 253, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252,
    254, 251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 254, 252, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 253, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 249, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

fn build_synthetic_16x16_vp8(
    show_frame: bool,
    i16_mode: bool,
    lf_level: u8,
    tok_bytes: &[u8],
) -> Vec<u8> {
    let mut p0_real = Vp8BitWriter::new();
    p0_real.write_bit(0, 128);
    p0_real.write_bit(0, 128);
    p0_real.write_bit(0, 128);
    p0_real.write_bit(0, 128);
    p0_real.write_literal(u32::from(lf_level & 63), 6);
    p0_real.write_literal(0, 3);
    p0_real.write_bit(0, 128);
    p0_real.write_literal(0, 2);
    p0_real.write_literal(0, 7);
    for _ in 0..5 {
        p0_real.write_bit(0, 128);
    }
    p0_real.write_bit(0, 128);
    for &p in &RFC_COEFF_UPDATE_PROBS {
        p0_real.write_bit(0, p);
    }
    p0_real.write_bit(0, 128); // mb_no_skip_coeff = 0
    if i16_mode {
        p0_real.write_bit(1, 145);
        p0_real.write_bit(0, 156);
        p0_real.write_bit(0, 163);
    } else {
        p0_real.write_bit(0, 145); // B_PRED
        for _ in 0..16 {
            p0_real.write_bit(0, 231); // B_DC_PRED
        }
    }
    p0_real.write_bit(0, 142); // UV DC_PRED
    let p0_b = p0_real.finish();
    let tag = (u32::from(show_frame) << 4) | ((p0_b.len() as u32) << 5);
    let mut vp8 = Vec::new();
    vp8.extend_from_slice(&tag.to_le_bytes()[0..3]);
    vp8.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&16u16.to_le_bytes());
    vp8.extend_from_slice(&p0_b);
    vp8.extend_from_slice(tok_bytes);
    vp8
}

#[test]
fn test_vp8_show_frame_zero_rejected() {
    let mut tok = Vp8BitWriter::new();
    for _ in 0..32 {
        tok.write_bit(0, 128);
    }
    let vp8_hidden = build_synthetic_16x16_vp8(false, true, 0, &tok.finish());
    let hdr = parse_vp8_header(&vp8_hidden).unwrap();
    assert!(!hdr.show_frame);
    let webp_hidden = mux_vp8(&vp8_hidden, None, 16, 16, &MuxOptions::default()).unwrap();
    assert!(matches!(
        probe_info(&webp_hidden),
        Err(WebpError::InvalidBitstream(_))
    ));
    assert!(matches!(
        decode_rgb(&webp_hidden),
        Err(WebpError::InvalidBitstream(_))
    ));
    assert!(matches!(
        decode_rgba(&webp_hidden),
        Err(WebpError::InvalidBitstream(_))
    ));
    assert!(matches!(
        decode_vp8_yuv(&vp8_hidden, false),
        Err(WebpError::InvalidBitstream(_))
    ));
}

#[test]
fn test_vp8_dct0_n16_eob_preservation_unit() {
    // Verify `libwebp` `GetCoeffsFast` parity: reaching `n=16` via `DCT_0` returns `eob=16` (`nz=1`).
    const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
    let t3_dct0_ctx0: [u8; 8] = [24, 112, 52, 182, 81, 222, 121, 1];
    let t0_dct0_ctx0: [u8; 8] = [128, 136, 98, 185, 101, 204, 152, 1];

    // Case (a1) FIRST=0 (I4x4): block 0 writes EOB=1 (prob 202), then 16 DCT_0 bits to n=16;
    // block 1 reads ctx=1 (`nz` == 1, prob [126, 38, 182]) and writes DC=+1, then EOB at band1 ctx1 (166).
    let mut tok_a0 = Vp8BitWriter::new();
    tok_a0.write_bit(1, 202);
    for &b in &BANDS[0..16] {
        tok_a0.write_bit(0, t3_dct0_ctx0[b]);
    }
    tok_a0.write_bit(1, 126);
    tok_a0.write_bit(1, 38);
    tok_a0.write_bit(0, 182);
    tok_a0.write_bit(0, 128);
    tok_a0.write_bit(0, 166);
    for _ in 0..48 {
        tok_a0.write_bit(0, 128);
    }
    let vp8_a0 = build_synthetic_16x16_vp8(true, false, 0, &tok_a0.finish());
    let yuv_a0 = decode_vp8_yuv(&vp8_a0, false).unwrap();
    assert_eq!(&yuv_a0.y[0..4], &[128, 128, 128, 128]);
    assert_eq!(&yuv_a0.y[4..8], &[129, 129, 129, 129]);

    // Case (a2) FIRST=1 (I16, Y2=0): Y1 block 0 enters loop (`t0[33]=253`), 15 DCT_0s to n=16 -> nz=1;
    // block 1 reads ctx=1 (`[189, 129, 242]`) and writes AC[1]=+1, then EOB at band2 ctx1 (`181`).
    let mut tok_a1 = Vp8BitWriter::new();
    tok_a1.write_bit(0, 198); // Y2 EOB=0
    tok_a1.write_bit(1, 253); // Y1 block 0 not EOB at n=1 (t0[33]=253)
    for &b in &BANDS[1..16] {
        tok_a1.write_bit(0, t0_dct0_ctx0[b]);
    }
    tok_a1.write_bit(1, 189); // block 1 EOB=1 (ctx=1)
    tok_a1.write_bit(1, 129); // n=1 nonzero
    tok_a1.write_bit(0, 242); // lit 1 -> +4
    tok_a1.write_bit(0, 128); // +sign
    tok_a1.write_bit(0, 181); // EOB at n=2, ctx=1
    for _ in 0..48 {
        tok_a1.write_bit(0, 128);
    }
    let vp8_a1 = build_synthetic_16x16_vp8(true, true, 0, &tok_a1.finish());
    let yuv_a1 = decode_vp8_yuv(&vp8_a1, false).unwrap();
    assert_eq!(&yuv_a1.y[0..4], &[128, 128, 128, 128]);
    assert_ne!(&yuv_a1.y[4..8], &[128, 128, 128, 128]);
}

#[test]
fn test_vp8l_1024_radial_alpha_roundtrip() {
    let w = 1024usize;
    let h = 1024usize;
    let mut alpha = Vec::with_capacity(w * h);
    let half_diag = f32::from(w as u16).hypot(f32::from(h as u16)) / 2.0;
    for y in 0..h {
        for x in 0..w {
            let dx = f32::from(x as u16) - f32::from(w as u16) / 2.0;
            let dy = f32::from(y as u16) - f32::from(h as u16) / 2.0;
            let r = (dx * dx + dy * dy).sqrt() / half_diag;
            alpha.push((255.0 * (1.9 - 2.2 * r)).round().clamp(0.0, 255.0) as u8);
        }
    }
    let alph = webp_rs::vp8::encode_alph(
        &alpha,
        w as u32,
        h as u32,
        webp_rs::vp8::AlphaFilter::None,
        true,
    )
    .unwrap();
    let dec = webp_rs::vp8::decode_alph(&alph, w as u32, h as u32).unwrap();
    assert_eq!(dec, alpha);
}

#[test]
fn test_round3_coverage_completion() {
    use webp_rs::encode_lossless_rgba;

    // 1. `lib.rs` sharp-YUV RGBA + alpha compression true/false + `riff.rs` `mux_vp8l` partial metadata.
    let mut rgba32 = vec![0u8; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            let i = (y * 32 + x) * 4;
            rgba32[i] = ((x * 7 + y * 3) & 0xFF) as u8;
            rgba32[i + 1] = ((x * 5 + y * 11) & 0xFF) as u8;
            rgba32[i + 2] = ((x ^ y) * 9) as u8;
            rgba32[i + 3] = 128 + ((x + y) & 63) as u8;
        }
    }
    for alpha_compression in [false, true] {
        let enc = encode_with_options(
            &rgba32,
            32,
            32,
            32 * 4,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: false,
                quality: 75.0,
                use_sharp_yuv: true,
                alpha_compression,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(decode_rgba(&enc).unwrap().0, 32);
    }

    let tiny_vp8l =
        encode_vp8l_rgba(&rgba32, 32, 32, 32 * 4, &Vp8lEncodeConfig::default()).unwrap();
    for (iccp, exif, xmp) in [
        (Some(b"ICCP".as_slice()), None, None),
        (None, Some(b"EXIF".as_slice()), None),
        (None, None, Some(b"<xmp/>".as_slice())),
    ] {
        let muxed = mux_vp8l(&tiny_vp8l, 32, 32, true, &MuxOptions { iccp, exif, xmp }).unwrap();
        let dm = demux_webp(&muxed).unwrap();
        assert_eq!(
            (dm.iccp.is_some(), dm.exif.is_some(), dm.xmp.is_some()),
            (iccp.is_some(), exif.is_some(), xmp.is_some())
        );
    }

    // 2. `vp8l.rs` encoder: `allow_dp` (pal >= 180) lazy_dp (lvl=5), is_dp+use_tri (lvl=7/9),
    //    `use_pred_over_pal == Some` smooth 200-color, `is_pal_packed && try_rle` (`check_exact`),
    //    and `pred_est > nopred_est` fallback (`> 256` colors, exact repeating tiles).
    let mut pal200 = Vec::with_capacity(200 * 4);
    let mut prng = 0x9E37_79B9u32;
    let mut next32 = || -> u32 {
        prng ^= prng << 13;
        prng ^= prng >> 17;
        prng ^= prng << 5;
        prng
    };
    for idx in 0..200u32 {
        // Spread R/G/B sharply per index so Predictor residual entropy exceeds raw index entropy.
        let h = idx.wrapping_mul(2_654_435_761);
        pal200.push(((h >> 16) & 0xFF) as u8);
        pal200.push(((h >> 8) & 0xFF) as u8);
        pal200.push((h & 0xFF) as u8);
        pal200.push(255);
    }
    let w_dp = 160usize;
    let h_dp = 160usize;
    let mut img_dp = vec![0u8; w_dp * h_dp * 4];
    for i in 0..(w_dp * h_dp) {
        let ci = if (400..720).contains(&i) {
            // Exact 320-pixel match from top row (`dist_code == 2` & `best.len >= 256`!).
            (next32() as usize) % 10 // overwrite below
        } else {
            (next32() as usize) % 200
        };
        img_dp[i * 4..i * 4 + 4].copy_from_slice(&pal200[ci * 4..ci * 4 + 4]);
    }
    // Create exact vertical row repeat (`dist_code == 2`, `len = 320 >= 256`) and a short match (`len = 10`)!
    for y in 2..=4usize {
        let src = (y - 1) * w_dp * 4;
        let dst = y * w_dp * 4;
        img_dp.copy_within(src..src + w_dp * 4, dst);
    }
    img_dp.copy_within(10 * 4..22 * 4, 2000 * 4);
    // Horizontal constant run of 270 pixels (`dist_code == 2` and `best.len >= 256`) + non-dist1 280-px match (`skip_const`).
    for x in 0..270usize {
        let pos = (10 * w_dp + x) * 4;
        img_dp[pos..pos + 4].copy_from_slice(&pal200[5 * 4..6 * 4]);
    }
    let pat24: Vec<usize> = (0..24).map(|k| (k * 7 + 3) % 190).collect();
    let set_pat = |buf: &mut [u8], dst_start: usize, pat: &[usize]| {
        for (k, &ci) in pat.iter().enumerate() {
            let off = (dst_start + k) * 4;
            buf[off..off + 4].copy_from_slice(&pal200[ci * 4..ci * 4 + 4]);
        }
    };
    set_pat(&mut img_dp, 12 * w_dp, &pat24);
    for x in 0..256usize {
        let pos = (12 * w_dp + 24 + x) * 4;
        img_dp[pos..pos + 4].copy_from_slice(&pal200[6 * 4..7 * 4]);
    }
    set_pat(&mut img_dp, 15 * w_dp, &pat24);
    for x in 0..256usize {
        let pos = (15 * w_dp + 24 + x) * 4;
        img_dp[pos..pos + 4].copy_from_slice(&pal200[6 * 4..7 * 4]);
    }
    // Length-70 match (`48 <= len < 256`, triggers `seed_best.len >= 48` at next pos) + DP truncation (`short_cap`).
    let pat70: Vec<usize> = (0..70).map(|k| (k * 13 + 7) % 190).collect();
    set_pat(&mut img_dp, 40 * w_dp, &pat70);
    set_pat(&mut img_dp, 42 * w_dp, &pat70);
    let pat16: Vec<usize> = (0..16).map(|k| (k * 11 + 5) % 190).collect();
    let pat20: Vec<usize> = (0..20).map(|k| (k * 17 + 1) % 190).collect();
    set_pat(&mut img_dp, 45 * w_dp, &pat16);
    set_pat(&mut img_dp, 45 * w_dp + 40, &pat20);
    set_pat(&mut img_dp, 47 * w_dp, &pat16[..8]);
    set_pat(&mut img_dp, 47 * w_dp + 5, &pat20);
    // `lazy_dp` 2-step & 3-step deferred match opportunities (`pos+2` beats `pos`, `pos+3` beats `pos`).
    let p4_2 = [pat24[10], pat24[11], pat24[0], pat24[1]];
    let p4_3 = [pat24[12], pat24[13], pat24[14], pat24[0]];
    set_pat(&mut img_dp, 30 * w_dp, &pat24);
    set_pat(&mut img_dp, 30 * w_dp + 50, &p4_2);
    set_pat(&mut img_dp, 32 * w_dp, &p4_2);
    set_pat(&mut img_dp, 32 * w_dp + 2, &pat24);
    set_pat(&mut img_dp, 35 * w_dp + 50, &p4_3);
    set_pat(&mut img_dp, 38 * w_dp, &p4_3);
    set_pat(&mut img_dp, 38 * w_dp + 3, &pat24);
    for level in [5u8, 7, 9] {
        let enc = encode_vp8l_rgba(
            &img_dp,
            w_dp as u32,
            h_dp as u32,
            w_dp * 4,
            &Vp8lEncodeConfig { level, exact: true },
        )
        .unwrap();
        assert_eq!(decode_vp8l_rgba(&enc).unwrap().3, img_dp);
    }

    // Smooth 200-color palette image (`use_pred_over_pal == Some(...)`).
    let mut smooth200 = vec![0u8; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            let v = ((x * 6 + y * 6) % 200) as u8;
            let i = (y * 32 + x) * 4;
            smooth200[i] = v;
            smooth200[i + 1] = v.wrapping_mul(3);
            smooth200[i + 2] = v >> 1;
            smooth200[i + 3] = 255;
        }
    }
    let enc_s200 =
        encode_vp8l_rgba(&smooth200, 32, 32, 32 * 4, &Vp8lEncodeConfig::default()).unwrap();
    assert_eq!(decode_vp8l_rgba(&enc_s200).unwrap().3, smooth200);

    // 16-color packed (`width_bits = 1`), `packed.len() = 256*256 = 65536 >= 16384`, 4 distinct regions + RLE.
    let mut rle16 = vec![0u8; 512 * 256 * 4];
    for y in 0..256usize {
        for x in 0..512usize {
            let q = ((y >= 128) as usize) * 2 + ((x >= 256) as usize);
            let c = ((q * 4) + (((x >> 4) + (y >> 4)) & 3)) as u8;
            let i = (y * 512 + x) * 4;
            rle16[i] = c * 16;
            rle16[i + 1] = 255 - c * 16;
            rle16[i + 2] = c * 17;
            rle16[i + 3] = 255;
        }
    }
    let enc_rle = encode_lossless_rgba(&rle16, 512, 256, 5, true).unwrap();
    assert_eq!(decode_rgba(&enc_rle).unwrap().2, rle16);

    // 100-color single-channel image (`17 <= pal < 180`, `allow_dp=false`) at `level: 7` -> `hash_tri` (`use_tri`).
    let mut tri100 = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let i = (y * 64 + x) * 4;
            tri100[i] = 10;
            tri100[i + 1] = ((next32() as usize) % 100) as u8;
            tri100[i + 2] = 20;
            tri100[i + 3] = 255;
        }
    }
    let enc_tri100 = encode_vp8l_rgba(
        &tri100,
        64,
        64,
        64 * 4,
        &Vp8lEncodeConfig {
            level: 7,
            exact: true,
        },
    )
    .unwrap();
    assert_eq!(decode_vp8l_rgba(&enc_tri100).unwrap().3, tri100);

    // Non-palette (`300` colors) 2-region 128x128 RLE image + 2-region `512x256` 4-color packed meta-RLE
    // + `cb=4` refinement (`level: 7`) + `use_subg` 200-color smooth + zero-lit estimator.
    let mut rle_meta4 = vec![0u8; 512 * 256 * 4];
    for y in 0..256usize {
        for x in 0..512usize {
            let base = if y < 128 { 0usize } else { 2usize };
            // 12 orig px (= 3 packed px) per run, shifted per row so `step_by(8)` sees >=60% runs and tokens >= 2048.
            let c = base + (((x + (y * 5) % 12) / 12) & 1);
            let i = (y * 512 + x) * 4;
            rle_meta4[i] = (c * 70) as u8;
            rle_meta4[i + 1] = (240 - c * 60) as u8;
            rle_meta4[i + 2] = (c * 50) as u8;
            rle_meta4[i + 3] = 255;
        }
    }
    let enc_meta4 = encode_lossless_rgba(&rle_meta4, 512, 256, 5, true).unwrap();
    assert_eq!(decode_rgba(&enc_meta4).unwrap().2, rle_meta4);

    // Non-palette (>256 colors) 128x128 random 6-px runs of 12 local colors per 16-row band
    // (`best_cb = 4`, `cb` refinement, `try_rle`, `check_exact` with `cache_bits > 0`).
    let mut rle_cb4 = vec![0u8; 128 * 128 * 4];
    let mut cur_c = 0u32;
    for y in 0..128usize {
        let band = ((y >> 4) * 12) as u32;
        for x in 0..128usize {
            let i = (y * 128 + x) * 4;
            let c = if y < 3 && (y * 128 + x) < 280 {
                300 + (y * 128 + x) as u32
            } else {
                if x % 6 == 0 {
                    cur_c = band + ((next32() as usize) % 12) as u32;
                }
                cur_c
            };
            let h = c.wrapping_mul(2_654_435_761);
            rle_cb4[i] = ((h >> 16) & 0xFF) as u8;
            rle_cb4[i + 1] = ((h >> 8) & 0xFF) as u8;
            rle_cb4[i + 2] = (h & 0xFF) as u8;
            rle_cb4[i + 3] = 255;
        }
    }
    for level in [4u8, 7] {
        let enc = encode_lossless_rgba(&rle_cb4, 128, 128, level, true).unwrap();
        assert_eq!(decode_rgba(&enc).unwrap().2, rle_cb4);
    }

    // 64x64 200-color smooth wrap-around green + constant R-G / B-G offsets (`use_subg=true` in `use_pred_over_pal`).
    let mut subg_wrap = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let g = ((x * 23 + y * 31) % 200) as u8;
            let i = (y * 64 + x) * 4;
            subg_wrap[i] = g;
            subg_wrap[i + 1] = g;
            subg_wrap[i + 2] = g.wrapping_add(7);
            subg_wrap[i + 3] = 255;
        }
    }
    let enc_sgw = encode_lossless_rgba(&subg_wrap, 64, 64, 6, true).unwrap();
    assert_eq!(decode_rgba(&enc_sgw).unwrap().2, subg_wrap);

    // > 256 colors where `y >= 1, x >= 1` are all horizontal copies (`lit_count == 0` in `estimate_stream_cost_bits`).
    let mut zero_lit = vec![0u8; 32 * 32 * 4];
    for y in 0..32usize {
        for x in 0..32usize {
            let i = (y * 32 + x) * 4;
            if y == 0 || x == 0 {
                let c = (y * 32 + x) as u32;
                let h = c.wrapping_mul(1_103_515_245).wrapping_add(12345);
                zero_lit[i] = (h >> 16) as u8;
                zero_lit[i + 1] = (h >> 8) as u8;
                zero_lit[i + 2] = h as u8;
                zero_lit[i + 3] = 255;
            } else {
                let row0 = (y * 32) * 4;
                zero_lit.copy_within(row0..row0 + 4, i);
            }
        }
    }
    let enc_zl = encode_lossless_rgba(&zero_lit, 32, 32, 6, true).unwrap();
    assert_eq!(decode_rgba(&enc_zl).unwrap().2, zero_lit);

    // 64x64 200-color smooth correlated channels (`use_pred_over_pal` + `use_subg=true`),
    // 16x16 200-color `R=G, B=0` (`cc_opt=None`), and tiny `2x1` / `4x4` images (`pixels.len() < 4` & `< 64`).
    let mut subg200 = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let g = ((x * 3 + y * 3) % 200) as u8;
            let i = (y * 64 + x) * 4;
            subg200[i] = g.wrapping_add(1);
            subg200[i + 1] = g;
            subg200[i + 2] = g.wrapping_add(2);
            subg200[i + 3] = 255;
        }
    }
    let enc_subg200 = encode_lossless_rgba(&subg200, 64, 64, 6, true).unwrap();
    assert_eq!(decode_rgba(&enc_subg200).unwrap().2, subg200);

    let mut flat16 = vec![0u8; 16 * 16 * 4];
    for y in 0..16usize {
        for x in 0..16usize {
            let g = ((x + y * 13) % 200) as u8;
            let i = (y * 16 + x) * 4;
            flat16[i] = g;
            flat16[i + 1] = g;
            flat16[i + 2] = 0;
            flat16[i + 3] = 255;
        }
    }
    let enc_f16 = encode_lossless_rgba(&flat16, 16, 16, 6, true).unwrap();
    assert_eq!(decode_rgba(&enc_f16).unwrap().2, flat16);

    let tiny2x1 = [10u8, 20, 30, 40, 50, 60];
    let enc_2x1 = encode_lossless_rgb(&tiny2x1, 2, 1, 6).unwrap();
    assert_eq!(decode_rgb(&enc_2x1).unwrap().2, tiny2x1);
    let mut tiny4x4 = vec![0u8; 4 * 4 * 3];
    for (i, ch) in tiny4x4.chunks_exact_mut(3).enumerate() {
        ch[0] = (i * 15) as u8;
        ch[1] = (i * 17) as u8;
        ch[2] = (i * 19) as u8;
    }
    let enc_4x4 = encode_lossless_rgb(&tiny4x4, 4, 4, 6).unwrap();
    assert_eq!(decode_rgb(&enc_4x4).unwrap().2, tiny4x4);

    // > 256 colors with exact 16x16 tiles repeated so `nopred_est < pred_est` (`7498` else).
    let mut tile_img = vec![0u8; 64 * 64 * 3];
    for y in 0..64usize {
        for x in 0..64usize {
            let tx = x & 15;
            let ty = y & 15;
            let i = (y * 64 + x) * 3;
            let v = ((tx * 17) ^ (ty * 31)) as u8;
            tile_img[i] = v.wrapping_mul(29);
            tile_img[i + 1] = (tx * 16 + ty) as u8;
            tile_img[i + 2] = ((tx ^ ty) * 19) as u8;
        }
    }
    let enc_tile = encode_lossless_rgb(&tile_img, 64, 64, 6).unwrap();
    assert_eq!(decode_rgb(&enc_tile).unwrap().2, tile_img);

    // 3. `vp8l.rs` decoder `LitFull` (`max_lit_bits = 60 > 56`) for `(WithCache, NoMeta)`,
    //    `(NoCache, WithMeta)`, and `(WithCache, WithMeta)`.
    let cl_order: [usize; 19] = [
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let assign_canon = |lens: &[u8]| -> Vec<(u32, u8)> {
        let mut counts = [0u32; 16];
        for &l in lens {
            if l > 0 {
                counts[usize::from(l)] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15usize {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }
        lens.iter()
            .map(|&l| {
                if l == 0 {
                    (0, 0)
                } else {
                    let c = next_code[usize::from(l)];
                    next_code[usize::from(l)] += 1;
                    let rev = u32::from((c as u16).reverse_bits() >> (16 - l));
                    (rev, l)
                }
            })
            .collect()
    };
    let pack_single = |p: &mut LsbBitPacker, sym: u32| {
        p.push(1, 1);
        p.push(0, 1);
        if sym <= 1 {
            p.push(0, 1);
            p.push(sym, 1);
        } else {
            p.push(1, 1);
            p.push(sym, 8);
        }
    };
    let pack_simple2 = |p: &mut LsbBitPacker, s0: u32, s1: u32| {
        p.push(1, 1);
        p.push(1, 1);
        if s0 <= 1 {
            p.push(0, 1);
            p.push(s0, 1);
        } else {
            p.push(1, 1);
            p.push(s0, 8);
        }
        p.push(s1, 8);
    };
    let pack_deep16 = |p: &mut LsbBitPacker| -> Vec<(u32, u8)> {
        let lens = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
        let mut blens = [0u8; 19];
        for l in &mut blens[1..=14] {
            *l = 4;
        }
        blens[15] = 3;
        let bcodes = assign_canon(&blens);
        p.push(0, 1);
        p.push(15, 4); // num_cl = 19
        for &sym in &cl_order {
            p.push(u32::from(blens[sym]), 3);
        }
        p.push(1, 1);
        p.push(1, 3);
        p.push(14, 4); // max_symbol = 16
        for &l in &lens {
            let (c, bl) = bcodes[usize::from(l)];
            p.push(c, bl);
        }
        assign_canon(&lens)
    };

    for &(with_cache, with_meta) in &[(true, false), (false, true), (true, true)] {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        if with_meta {
            p.push(7, 14); // w=8
            p.push(7, 14); // h=8
        } else {
            p.push(15, 14); // w=16
            p.push(15, 14); // h=16
        }
        p.push(1, 1); // has_alpha
        p.push(0, 3); // version
        p.push(0, 1); // no transforms
        if with_cache {
            p.push(1, 1);
            p.push(2, 4); // cache_bits = 2
        } else {
            p.push(0, 1);
        }
        if with_meta {
            p.push(1, 1);
            p.push(0, 3); // hbits = 2 -> 4x4 tiles, entropy_img 2x2
            p.push(0, 1); // entropy_img no cache
            pack_simple2(&mut p, 0, 1);
            pack_single(&mut p, 0);
            pack_single(&mut p, 0);
            pack_single(&mut p, 255);
            pack_single(&mut p, 0);
            p.push(0, 1);
            p.push(1, 1);
            p.push(0, 1);
            p.push(1, 1);
        } else {
            p.push(0, 1);
        }
        let gc = pack_deep16(&mut p);
        let rc = pack_deep16(&mut p);
        let bc = pack_deep16(&mut p);
        let ac = pack_deep16(&mut p);
        pack_single(&mut p, 0);
        if with_meta {
            for s in 0..5 {
                let _ = s;
                pack_single(&mut p, 0);
            }
            for y in 0..8usize {
                if y < 4 {
                    // Tile (0,0) = group 0 (`LitFull`!), alternating short & 60-bit pixels.
                    for x in 0..4usize {
                        let k = if x & 1 == 0 { 0 } else { 14 };
                        p.push(gc[k].0, gc[k].1);
                        p.push(rc[k].0, rc[k].1);
                        p.push(bc[k].0, bc[k].1);
                        p.push(ac[k].0, ac[k].1);
                    }
                    // Tile (1,0) = group 1 (all single sym -> 0 payload bits).
                } else {
                    // Tile (0,1) = group 0
                    for _ in 0..4usize {
                        p.push(gc[14].0, gc[14].1);
                        p.push(rc[14].0, rc[14].1);
                        p.push(bc[14].0, bc[14].1);
                        p.push(ac[14].0, ac[14].1);
                    }
                }
            }
        } else {
            for idx in 0..256usize {
                if idx < 16 {
                    p.push(gc[0].0, gc[0].1);
                    p.push(rc[1].0, rc[1].1);
                    p.push(bc[0].0, bc[0].1);
                    p.push(ac[0].0, ac[0].1);
                } else {
                    p.push(gc[14].0, gc[14].1);
                    p.push(rc[14].0, rc[14].1);
                    p.push(bc[14].0, bc[14].1);
                    p.push(ac[14].0, ac[14].1);
                }
            }
        }
        let bs = p.finish();
        assert!(decode_vp8l_rgba(&bs).is_ok());
        for trim in 1..=6usize {
            assert!(decode_vp8l_rgba(&bs[..bs.len().saturating_sub(trim)]).is_err());
        }
    }

    // `apply_cross_color_then_subg_row` (`[SubG, CC]` stream order -> CC then SubG, `w=32`).
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(31, 14); // w=32
        p.push(3, 14); // h=4
        p.push(0, 1);
        p.push(0, 3);
        // Transform 1: SubtractGreen (runs AFTER CrossColor during reverse transform application).
        p.push(1, 1);
        p.push(2, 2);
        // Transform 2: CrossColor (bits=4 -> tile_w=16, 2x1 tiles: tile 0 nonzero, tile 1 zero).
        p.push(1, 1);
        p.push(1, 2);
        p.push(2, 3);
        p.push(0, 1); // no cache
        pack_simple2(&mut p, 0, 5);
        pack_simple2(&mut p, 0, 7);
        pack_simple2(&mut p, 0, 3);
        pack_single(&mut p, 255);
        pack_single(&mut p, 0);
        p.push(1, 1);
        p.push(1, 1);
        p.push(1, 1);
        p.push(0, 1);
        p.push(0, 1);
        p.push(0, 1);
        // End of transforms
        p.push(0, 1);
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        pack_single(&mut p, 20);
        pack_single(&mut p, 30);
        pack_single(&mut p, 40);
        pack_single(&mut p, 255);
        pack_single(&mut p, 0);
        let bs = p.finish();
        assert_eq!(decode_vp8l_rgba(&bs).unwrap().0, 32);

        // Also `[CC, SubG]` stream order (`subg && subg_first` inside `apply_row_nonpred_transforms`).
        let mut p2 = LsbBitPacker::new();
        p2.push(0x2F, 8);
        p2.push(31, 14);
        p2.push(3, 14);
        p2.push(0, 1);
        p2.push(0, 3);
        p2.push(1, 1);
        p2.push(1, 2);
        p2.push(2, 3);
        p2.push(0, 1);
        pack_single(&mut p2, 0);
        pack_single(&mut p2, 5);
        pack_single(&mut p2, 7);
        pack_single(&mut p2, 255);
        pack_single(&mut p2, 0);
        p2.push(1, 1);
        p2.push(2, 2);
        p2.push(0, 1);
        p2.push(0, 1);
        p2.push(0, 1);
        pack_single(&mut p2, 20);
        pack_single(&mut p2, 30);
        pack_single(&mut p2, 40);
        pack_single(&mut p2, 255);
        pack_single(&mut p2, 0);
        let bs2 = p2.finish();
        assert_eq!(decode_vp8l_rgba(&bs2).unwrap().0, 32);
    }

    // 4. `vp8.rs` `q_ac < 8` (`quality: 98.0`) & `y16_evals == 4` (`quality: 85.0`).
    let mut grad64 = vec![0u8; 64 * 64 * 3];
    for y in 0..64usize {
        for x in 0..64usize {
            let i = (y * 64 + x) * 3;
            grad64[i] = (x * 3 + y) as u8;
            grad64[i + 1] = (128 + x - y) as u8;
            grad64[i + 2] = (64 + y * 2) as u8;
        }
    }
    for quality in [85.0f32, 98.0] {
        let enc = encode_vp8_rgb(
            &grad64,
            64,
            64,
            64 * 3,
            &Vp8EncodeConfig {
                quality,
                use_sharp_yuv: false,
                use_loop_filter: true,
            },
        )
        .unwrap();
        assert_eq!(decode_vp8_rgb(&enc, false, true).unwrap().0, 64);
    }

    // 5. Unique `9`-px horizontal runs (`rle_raw` beats greedy `raw`: hits `L6179..=6209` + `cache_bits > 0`)
    //    plus `8`-color-per-band `9`-px runs (`EncodedToken::Cache` inside `prepare_and_measure_stream`).
    let mut rle_uniq9 = vec![0u8; 128 * 128 * 4];
    let mut cur_u = [0u8; 4];
    let mut run_id = 0u32;
    for y in 0..128usize {
        for x in 0..128usize {
            if x % 9 == 0 {
                run_id += 1;
                let h = run_id.wrapping_mul(2_654_435_761);
                cur_u = [
                    ((h >> 16) & 0xFF) as u8,
                    ((h >> 8) & 0xFF) as u8,
                    (h & 0xFF) as u8,
                    255,
                ];
            }
            let i = (y * 128 + x) * 4;
            rle_uniq9[i..i + 4].copy_from_slice(&cur_u);
        }
    }
    for level in [4u8, 6, 7] {
        let enc = encode_lossless_rgba(&rle_uniq9, 128, 128, level, true).unwrap();
        assert_eq!(decode_rgba(&enc).unwrap().2, rle_uniq9);
    }

    let mut rle_cache_meta = vec![0u8; 128 * 128 * 4];
    let mut rng_cm = 0xCAFE_BABEu32;
    let mut cur_cm = [0u8; 4];
    for y in 0..128usize {
        let band = if y < 64 { 0u32 } else { 10u32 };
        for x in 0..128usize {
            let i = (y * 128 + x) * 4;
            let c = if y < 3 && (y * 128 + x) < 280 {
                300 + (y * 128 + x) as u32
            } else {
                if x % 9 == 0 {
                    rng_cm ^= rng_cm << 13;
                    rng_cm ^= rng_cm >> 17;
                    rng_cm ^= rng_cm << 5;
                    cur_cm = {
                        let k = band + (rng_cm % 8);
                        let h = k.wrapping_mul(2_654_435_761);
                        [
                            ((h >> 16) & 0xFF) as u8,
                            ((h >> 8) & 0xFF) as u8,
                            (h & 0xFF) as u8,
                            255,
                        ]
                    };
                }
                let _ = cur_cm;
                0u32
            };
            if y < 3 && (y * 128 + x) < 280 {
                let h = c.wrapping_mul(2_654_435_761);
                rle_cache_meta[i] = ((h >> 16) & 0xFF) as u8;
                rle_cache_meta[i + 1] = ((h >> 8) & 0xFF) as u8;
                rle_cache_meta[i + 2] = (h & 0xFF) as u8;
                rle_cache_meta[i + 3] = 255;
            } else {
                rle_cache_meta[i..i + 4].copy_from_slice(&cur_cm);
            }
        }
    }
    for level in [4u8, 6, 7] {
        let enc = encode_lossless_rgba(&rle_cache_meta, 128, 128, level, true).unwrap();
        assert_eq!(decode_rgba(&enc).unwrap().2, rle_cache_meta);
    }
}

#[test]
fn test_s1t19_w3r6_001_vp8l_and_alph_memory_budget_edges() {
    use webp_rs::{
        DecodeOptions, EncodeOptions, PixelFormat, WebpError, decode_with_options,
        encode_with_options,
    };

    let build_bomb_vp8l_payload = |w: u32, h: u32, with_sig: bool| -> Vec<u8> {
        let mut p = LsbBitPacker::new();
        if with_sig {
            p.push(0x2F, 8);
            p.push(w - 1, 14);
            p.push(h - 1, 14);
            p.push(1, 1);
            p.push(0, 3);
        }
        p.push(0, 1); // no transforms
        p.push(0, 1); // no color cache
        p.push(1, 1); // meta = 1
        p.push(0, 3); // hbits = 2
        p.push(0, 1); // eimg no cache
        pack_single_sym(&mut p, 255); // green=255
        pack_single_sym(&mut p, 255); // red=255 => gid=65535
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        p.finish()
    };

    // 1. VP8L meta-Huffman bomb (`used`, `map`, `DecodeScratch`) under memory & single-alloc budgets.
    let bomb256 = wrap_riff(&make_chunk(
        VP8L_FOURCC,
        &build_bomb_vp8l_payload(256, 256, true),
    ));
    for (mem_cap, single_cap) in [
        (Some(2_000), None),  // fails DecodeScratch lengths (2,330 B) inside eimg
        (Some(20_000), None), // fails eimg `used` (65,536 B)
        (Some(80_000), None), // passes `used` (65,536 B), fails `map` (131,072 B)
        (None, Some(64_000)), // fails `max_single` on `used` even when max_memory_bytes=None
    ] {
        for fmt in [PixelFormat::Rgba, PixelFormat::Rgb] {
            let err = decode_with_options(
                &bomb256,
                fmt,
                &DecodeOptions {
                    max_memory_bytes: mem_cap,
                    max_single_alloc_bytes: single_cap,
                    ..DecodeOptions::default()
                },
            );
            assert!(
                matches!(err, Err(WebpError::AllocationLimitExceeded(_))),
                "expected AllocationLimitExceeded for {mem_cap:?}/{single_cap:?}/{fmt:?}, got {err:?}"
            );
        }
    }

    // 2. DecodeScratch second-buffer (`sym_codes`) rejection at `2330 <= cap < 5402`.
    let valid_16 = encode_with_options(
        &vec![42u8; 16 * 16 * 4],
        16,
        16,
        16 * 4,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: true,
            ..EncodeOptions::default()
        },
    )
    .unwrap();
    for cap in [2_000usize, 4_000] {
        let err = decode_with_options(
            &valid_16,
            PixelFormat::Rgba,
            &DecodeOptions {
                max_memory_bytes: Some(cap),
                ..DecodeOptions::default()
            },
        );
        assert!(matches!(err, Err(WebpError::AllocationLimitExceeded(_))));
    }

    // 3. Unused group (`!build_lut`) with 2-symbol simple code + used group 2-symbol simple budget.
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(15, 14);
        p.push(15, 14);
        p.push(1, 1);
        p.push(0, 3);
        p.push(0, 1); // no transforms
        p.push(0, 1); // no cache
        p.push(1, 1); // meta = 1
        p.push(2, 3); // hbits = 4 => 1x1 eimg
        p.push(0, 1); // eimg no cache
        pack_single_sym(&mut p, 2); // green=2
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        // gid=0 (unused), gid=1 (unused), gid=2 (used):
        for gid in 0..3 {
            if gid == 1 {
                // 2-symbol simple code skipped because `!build_lut`
                p.push(1, 1);
                p.push(1, 1);
                p.push(0, 1);
                p.push(0, 1);
                p.push(1, 8);
            } else if gid == 2 {
                p.push(1, 1);
                p.push(1, 1);
                p.push(0, 1);
                p.push(0, 1);
                p.push(1, 8);
            } else {
                pack_single_sym(&mut p, 0);
            }
            pack_single_sym(&mut p, 0);
            pack_single_sym(&mut p, 0);
            pack_single_sym(&mut p, 255);
            pack_single_sym(&mut p, 0);
        }
        for _ in 0..256 {
            p.push(0, 1);
        }
        let riff = wrap_riff(&make_chunk(VP8L_FOURCC, &p.finish()));
        let dec = decode_with_options(&riff, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
        assert_eq!(dec.pixels.len(), 256 * 4);
        // Budget covers eimg (4) + scratch (5402) + 1 group (144) = 5550, fails simple2 (8 B).
        let err = decode_with_options(
            &riff,
            PixelFormat::Rgba,
            &DecodeOptions {
                max_memory_bytes: Some(5_550),
                ..DecodeOptions::default()
            },
        );
        assert!(matches!(err, Err(WebpError::AllocationLimitExceeded(_))));
    }

    // 4. `color_cache_bits = 10` (`non_zero = 1024 > 512`) exercises `sym_codes` capacity growth & single cap.
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(7, 14);
        p.push(7, 14);
        p.push(1, 1);
        p.push(0, 3);
        p.push(0, 1); // no transforms
        p.push(1, 1); // use_color_cache = 1
        p.push(10, 4); // cache_bits = 10 => alphabet = 1304
        p.push(0, 1); // meta = 0
        // Normal green code with 1024 symbols of length 10 (`non_zero = 1024 > 512`).
        let mut bcode_lens = [0u8; 19];
        bcode_lens[10] = 1;
        bcode_lens[16] = 1;
        let bcodes = assign_test_codes(&bcode_lens);
        let num_cl = 14usize; // TEST_CL_ORDER[13] == 10
        p.push(0, 1); // normal
        p.push((num_cl - 4) as u32, 4);
        for &sym in &TEST_CL_ORDER[..num_cl] {
            p.push(u32::from(bcode_lens[sym]), 3);
        }
        // 1 + 170*6 + 3 = 1024 => 172 tokens -> use 8-bit max_sym (`172 - 2 = 170`).
        p.push(1, 1);
        p.push(3, 3); // length_nbits = 8
        p.push(170, 8);
        let (c10, l10) = bcodes[10];
        let (c16, l16) = bcodes[16];
        p.push(c10, l10);
        for _ in 0..170 {
            p.push(c16, l16);
            p.push(3, 2); // repeat 6
        }
        p.push(c16, l16);
        p.push(0, 2); // repeat 3
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        for _ in 0..64 {
            p.push(0, 10);
        }
        let riff = wrap_riff(&make_chunk(VP8L_FOURCC, &p.finish()));
        let dec = decode_with_options(&riff, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
        assert_eq!(dec.pixels.len(), 64 * 4);
        let err = decode_with_options(
            &riff,
            PixelFormat::Rgba,
            &DecodeOptions {
                max_single_alloc_bytes: Some(5_000), // rejects `1024 * 6 = 6144 B` sym_codes realloc
                ..DecodeOptions::default()
            },
        );
        assert!(matches!(err, Err(WebpError::AllocationLimitExceeded(_))));
    }

    // 5. `build_arena` skipped cleanly under tight budget while pixel output stays exact.
    {
        let mut img = vec![0u8; 32 * 32 * 4];
        for (i, ch) in img.iter_mut().enumerate() {
            *ch = ((i * 37) ^ (i >> 2)) as u8;
        }
        let riff = encode_with_options(
            &img,
            32,
            32,
            32 * 4,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: true,
                level: 0,
                exact: true,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        let ref_dec =
            decode_with_options(&riff, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
        let tight_dec = decode_with_options(
            &riff,
            PixelFormat::Rgba,
            &DecodeOptions {
                max_memory_bytes: Some(12_000), // fits scratch+LUTs, skips optional 5,120 B arena
                ..DecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(tight_dec.pixels, ref_dec.pixels);
    }

    // 6. Lossy `VP8X + ALPH(VP8L bomb) + VP8` bounded in BOTH `Rgba` and `Rgb`, valid passes too.
    {
        let rgba = vec![120u8; 64 * 64 * 4];
        let lossy_rgba = encode_with_options(
            &rgba,
            64,
            64,
            64 * 4,
            PixelFormat::Rgba,
            &EncodeOptions {
                lossless: false,
                quality: 75.0,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        // Extract VP8 payload cleanly from `lossy_rgba` (VP8X + ALPH + VP8 ) or `lossy_rgb`
        let lossy_rgb = encode_with_options(
            &vec![120u8; 64 * 64 * 3],
            64,
            64,
            64 * 3,
            PixelFormat::Rgb,
            &EncodeOptions {
                lossless: false,
                quality: 75.0,
                ..EncodeOptions::default()
            },
        )
        .unwrap();
        let vp8_len = u32::from_le_bytes(lossy_rgb[16..20].try_into().unwrap()) as usize;
        let vp8_payload = &lossy_rgb[20..20 + vp8_len];
        let mut vp8x = [0u8; 10];
        vp8x[0] = 0x10;
        vp8x[4] = 63;
        vp8x[7] = 63;
        let mut alph = vec![0x01u8];
        alph.extend_from_slice(&build_bomb_vp8l_payload(64, 64, false));
        let mut body = Vec::new();
        for (tag, data) in [
            (b"VP8X", &vp8x[..]),
            (b"ALPH", &alph[..]),
            (b"VP8 ", vp8_payload),
        ] {
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            if data.len() & 1 == 1 {
                body.push(0);
            }
        }
        let mut bomb_vp8x = Vec::with_capacity(12 + body.len());
        bomb_vp8x.extend_from_slice(b"RIFF");
        bomb_vp8x.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        bomb_vp8x.extend_from_slice(b"WEBP");
        bomb_vp8x.extend_from_slice(&body);

        for fmt in [PixelFormat::Rgba, PixelFormat::Rgb] {
            let err = decode_with_options(
                &bomb_vp8x,
                fmt,
                &DecodeOptions {
                    max_memory_bytes: Some(20_000),
                    max_single_alloc_bytes: Some(12_000),
                    ..DecodeOptions::default()
                },
            );
            assert!(matches!(err, Err(WebpError::AllocationLimitExceeded(_))));
            let ok = decode_with_options(
                &lossy_rgba,
                fmt,
                &DecodeOptions {
                    max_memory_bytes: Some(20_000),
                    max_single_alloc_bytes: Some(12_000),
                    ..DecodeOptions::default()
                },
            )
            .unwrap();
            assert_eq!(ok.width, 64);
        }
    }

    // 7. 1x4 VP8L ColorIndexing (wb=1, packed_width == orig_width == 1) in-place unpack path.
    {
        let mut p = LsbBitPacker::new();
        p.push(0x2F, 8);
        p.push(0, 14); // w - 1 = 0 => 1
        p.push(3, 14); // h - 1 = 3 => 4
        p.push(1, 1);
        p.push(0, 3);
        p.push(1, 1); // transform: ColorIndexing (table_size = 5 => wb = 1)
        p.push(3, 2);
        p.push(4, 8);
        p.push(0, 1); // palette sub-image no cache
        pack_single_sym(&mut p, 2);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        p.push(0, 1); // end transforms
        p.push(0, 1); // no cache
        p.push(0, 1); // no meta
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 0);
        pack_single_sym(&mut p, 255);
        pack_single_sym(&mut p, 0);
        let riff = wrap_riff(&make_chunk(VP8L_FOURCC, &p.finish()));
        let dec = decode_with_options(&riff, PixelFormat::Rgba, &DecodeOptions::default()).unwrap();
        assert_eq!(dec.pixels.len(), 16);
        assert_eq!(&dec.pixels[..4], &[0, 2, 0, 255]);
    }
}
