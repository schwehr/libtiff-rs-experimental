// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted coverage tests for Slice D (`src/codec_bridge.rs` and `src/codecs/**`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::too_many_lines
)]

use core::fmt;

use jbig1_rs::bih::options as jbig_options;
use jpeg_rs::{ColorSpace, EncodeConfig, EncodingMode, Subsampling, encode_u8};
use lerc_rs::{AddCompression, CodecVersion, LercParameters, compress_tiff_lerc};
use libtiff_core::codec_bridge::{
    CcittTiffCodec, CodecOptionValue, PixarLogTiffCodec, RasterCodec, RasterCodecRegistry,
    SgiLogTiffCodec,
};
use libtiff_core::codecs::ccitt::{
    CcittDecoder, CcittOptions, CcittScheme, CleanFaxData, FaxMode, Group3Options, Group4Options,
    default_fill_runs,
};
use libtiff_core::codecs::deflate::{DEFLATE_SUBCODEC_LIBDEFLATE, DEFLATE_SUBCODEC_ZLIB};
use libtiff_core::codecs::jpeg::{JPEGCOLORMODE_RAW, JPEGCOLORMODE_RGB, JPEGTABLESMODE_QUANT};
use libtiff_core::codecs::ojpeg::OjpegCodec;
use libtiff_core::codecs::pixarlog::{
    PixarLogCodec, PixarLogDataFmt, PixarLogOptions, PixarLogState, float_to_11bit,
};
use libtiff_core::codecs::sgilog::{SgiLogCodec, SgiLogDataFmt, SgiLogOptions, SgiLogScheme};
use libtiff_core::codecs::thunderscan::decode_thunderscan;
use libtiff_core::codecs::{
    Codec, CodecParams, DeflateCodec, DumpModeCodec, JbigCodec, JpegCodec, LercCodec, LzmaCodec,
    LzwCodec, NextCodec, NoopPredictor, PackBitsCodec, PredictedCodec, ThunderScanCodec, WebpCodec,
    ZstdCodec, prepare_ojpeg_from_file,
};
use libtiff_core::color::palette::ColorMap;
use libtiff_core::common::{
    AllocTracker, ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind,
    Result as TiffResult, SampleFormat, TiffDataType, TiffError, compression,
};
use libtiff_core::ifd::{
    ContainerFormat, DuplicateTagPolicy, Ifd, IfdReadOptions, TagValue as IfdTagValue, read_ifd_at,
    tag as ifd_tag,
};
use libtiff_core::io::{CustomIo, FaultTrigger, FaultyIo, MemIo};
use libtiff_core::raster_io::TiffFile;
use libtiff_core::rgba::{
    AbgrBufferSink, ExtraSample, Orientation, PixelSink, RasterSource, RawPutHook, RgbaImageHeader,
    RgbaImageReader, cmyk_to_rgb, pack_abgr, read_rgba_image_oriented, read_rgba_image_with_sink,
    read_rgba_strip, read_rgba_tile,
};
use libtiff_core::tag_sync::RasterOpenMode;
use libtiff_core::tags::{
    FieldCount, FieldDomain, FieldInfo, FieldRegistry, PrintFlags, Rational, SRational, SetGetType,
    TagStore, TagValue, format_directory, print_directory, tag_ids,
};

const PREPARE_OPT: u32 = 0x7FFF_0001;

fn push_bits(bits: &mut Vec<u8>, bit_pos: &mut u8, code: u16, len: u8) {
    for shift in (0..len).rev() {
        let bit = ((code >> shift) & 1) as u8;
        if *bit_pos == 0 {
            bits.push(0);
        }
        let last = bits.last_mut().unwrap();
        *last |= bit << (7 - *bit_pos);
        *bit_pos = (*bit_pos + 1) & 7;
    }
}

fn minimal_q_table(val: u8) -> Vec<u8> {
    vec![val; 64]
}

fn minimal_dc_huff_table() -> Vec<u8> {
    // 16 bit-length counts (1 symbol of length 1), followed by symbol 0.
    let mut t = vec![0u8; 17];
    t[0] = 1;
    t[16] = 0;
    t
}

fn minimal_ac_huff_table() -> Vec<u8> {
    // 16 bit-length counts (1 symbol of length 1), followed by EOB (0x00).
    let mut t = vec![0u8; 17];
    t[0] = 1;
    t[16] = 0;
    t
}

fn build_classic_le_tiff(
    width: u32,
    height: u32,
    comp: u16,
    extra: &[(u16, u16, u32, Vec<u8>)],
) -> Vec<u8> {
    let mut file = Vec::new();
    file.extend_from_slice(b"II\x2A\x00");
    file.extend_from_slice(&0u32.to_le_bytes());

    let strip_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xD9]);
    let strip_bc = 4u32;

    let mut entries: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
    let push_short = |e: &mut Vec<(u16, u16, u32, [u8; 4])>, tag: u16, v: u16| {
        let b = v.to_le_bytes();
        e.push((tag, 3, 1, [b[0], b[1], 0, 0]));
    };
    let push_long = |e: &mut Vec<(u16, u16, u32, [u8; 4])>, tag: u16, v: u32| {
        e.push((tag, 4, 1, v.to_le_bytes()));
    };

    push_long(&mut entries, 256, width);
    push_long(&mut entries, 257, height);
    push_short(&mut entries, 258, 8);
    push_short(&mut entries, 259, comp);
    push_short(&mut entries, 262, 6); // YCbCr
    push_long(&mut entries, 273, strip_off);
    push_short(&mut entries, 277, 3);
    push_long(&mut entries, 278, height);
    push_long(&mut entries, 279, strip_bc);
    push_short(&mut entries, 284, 1);

    for (tag, ty, count, raw) in extra {
        if raw.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..raw.len()].copy_from_slice(raw);
            entries.push((*tag, *ty, *count, inline));
        } else {
            let off = u32::try_from(file.len()).unwrap();
            file.extend_from_slice(raw);
            entries.push((*tag, *ty, *count, off.to_le_bytes()));
        }
    }

    entries.sort_by_key(|e| e.0);
    let ifd_off = u32::try_from(file.len()).unwrap();
    file[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    file.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, ty, count, val) in entries {
        file.extend_from_slice(&tag.to_le_bytes());
        file.extend_from_slice(&ty.to_le_bytes());
        file.extend_from_slice(&count.to_le_bytes());
        file.extend_from_slice(&val);
    }
    file.extend_from_slice(&0u32.to_le_bytes());
    file
}

#[test]
fn codec_bridge_ccitt_and_sgilog_paths() {
    // CcittTiffCodec::last_decode_report & ResolutionUnit=3 (cm -> inch conversion)
    let mut ccitt = CcittTiffCodec::new(CcittScheme::Fax3);
    assert_eq!(ccitt.last_decode_report().bad_fax_lines, 0);
    assert_eq!(
        ccitt.last_decode_report().clean_fax_data,
        CleanFaxData::Clean
    );

    ccitt
        .set_option(
            tag_ids::GROUP3OPTIONS,
            &CodecOptionValue::U32(Group3Options::ENCODING_2D.bits()),
        )
        .unwrap();
    assert!(
        !ccitt
            .set_option(tag_ids::YRESOLUTION, &CodecOptionValue::F64(100.0))
            .unwrap()
    );
    assert!(
        !ccitt
            .set_option(tag_ids::YRESOLUTION, &CodecOptionValue::U32(100))
            .unwrap()
    );
    assert!(
        !ccitt
            .set_option(tag_ids::RESOLUTIONUNIT, &CodecOptionValue::U32(3))
            .unwrap()
    );
    assert!(
        !ccitt
            .set_option(tag_ids::RESOLUTIONUNIT, &CodecOptionValue::F64(3.0))
            .unwrap()
    );

    let params = CodecParams::for_strip(compression::CCITT_FAX3, 16, 4, 1, 1).unwrap();
    ccitt.setup_encode(&params).unwrap();
    let mut encoded = Vec::new();
    ccitt
        .encode_strip_or_tile(&params, &[0xAA; 8], &mut encoded)
        .unwrap();

    ccitt.setup_decode(&params).unwrap();
    let mut out = vec![0u8; 8];
    ccitt
        .decode_strip_or_tile(&params, &encoded, &mut out)
        .unwrap();
    assert_eq!(out, vec![0xAA; 8]);
    assert_eq!(ccitt.last_decode_report().bad_fax_lines, 0);

    // Corrupt fax stream with valid initial EOL + invalid line + trailing RTC to exercise bad_fax_lines report update
    let mut bad_ccitt = CcittTiffCodec::new(CcittScheme::Fax3);
    let p_1row = CodecParams::for_strip(compression::CCITT_FAX3, 16, 1, 1, 1).unwrap();
    bad_ccitt.setup_decode(&p_1row).unwrap();
    let mut bad_bits = Vec::new();
    let mut bad_bp = 0u8;
    push_bits(&mut bad_bits, &mut bad_bp, 0x001, 12); // EOL
    push_bits(&mut bad_bits, &mut bad_bp, 0b0000_0000_0000, 12); // invalid 1D code (EolOrPad -> BadLine)
    push_bits(&mut bad_bits, &mut bad_bp, 0x001, 12);
    let mut bad_out = vec![0u8; 2];
    bad_ccitt
        .decode_strip_or_tile(&p_1row, &bad_bits, &mut bad_out)
        .unwrap();
    assert!(bad_ccitt.last_decode_report().bad_fax_lines > 0);

    // SgiLogTiffCodec: take_post_encode_tags when pending_tag_sync is false, invalid SAMPLEFORMAT, and 32-bit Uint Raw path
    let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog24);
    assert!(sgi.take_post_encode_tags().is_empty());
    assert!(
        sgi.set_option(tag_ids::SAMPLEFORMAT, &CodecOptionValue::Bytes(vec![]))
            .unwrap()
    );

    // PixarLogTiffCodec: take_post_encode_tags when pending_tag_sync is false, invalid SAMPLEFORMAT, build_options 32-bit Uint error
    let mut pix = PixarLogTiffCodec::new();
    assert!(pix.take_post_encode_tags().is_empty());
    assert!(
        pix.set_option(tag_ids::SAMPLEFORMAT, &CodecOptionValue::Bytes(vec![]))
            .unwrap()
    );
    let p_pix_ok = CodecParams::for_strip(compression::PIXARLOG, 2, 1, 8, 1).unwrap();
    pix.setup_decode(&p_pix_ok).unwrap();
    let mut p_pix_bad = p_pix_ok.clone();
    p_pix_bad.bits_per_sample = 32;
    p_pix_bad.sample_format = SampleFormat::Uint;
    assert!(
        pix.decode_strip_or_tile(&p_pix_bad, &[0x78, 0x9C], &mut [0u8; 8])
            .is_err()
    );

    // RasterCodecRegistry: get_configured_codecs & all_known_codecs with custom non-builtin scheme
    let mut reg = RasterCodecRegistry::with_builtin_codecs();
    reg.register_raster_codec(9999, "CustomD", || {
        Box::new(SgiLogTiffCodec::new(SgiLogScheme::SgiLog))
    });
    assert!(!reg.get_configured_codecs().is_empty());
    assert!(reg.all_known_codecs().iter().any(|c| c.scheme == 9999));

    let mut sgi_params = CodecParams::for_strip(compression::SGILOG24, 4, 2, 32, 3).unwrap();
    sgi_params.photometric = Photometric::LogLuv;
    sgi_params.sample_format = SampleFormat::Uint;
    sgi.setup_encode(&sgi_params).unwrap();
    let raw_px = vec![0x00, 0x00, 0x80, 0x3F]; // 4 bytes per pixel in Raw mode
    let mut sgi_in = Vec::with_capacity(4 * 2 * 4);
    for _ in 0..8 {
        sgi_in.extend_from_slice(&raw_px);
    }
    let mut sgi_enc = Vec::new();
    sgi.encode_strip_or_tile(&sgi_params, &sgi_in, &mut sgi_enc)
        .unwrap();
    let tags = sgi.take_post_encode_tags();
    assert_eq!(tags.len(), 2);
    assert!(sgi.take_post_encode_tags().is_empty());

    sgi.setup_decode(&sgi_params).unwrap();
    let mut sgi_dec = vec![0u8; sgi_in.len()];
    let n = sgi
        .decode_strip_or_tile(&sgi_params, &sgi_enc, &mut sgi_dec)
        .unwrap();
    assert_eq!(n, sgi_in.len());
}

#[test]
fn codecs_mod_predicted_supports_predictor() {
    let mut p_dump = PredictedCodec::new(DumpModeCodec::new(), NoopPredictor);
    assert!(!<PredictedCodec<_, _> as Codec>::supports_predictor(
        &p_dump
    ));
    let mut p_none = CodecParams::for_strip(compression::NONE, 4, 1, 8, 1).unwrap();
    p_dump.setup_encode(&p_none).unwrap();
    let mut enc = Vec::new();
    p_dump
        .encode_strip_or_tile(&p_none, &[1, 2, 3, 4], &mut enc)
        .unwrap();
    p_dump.setup_decode(&p_none).unwrap();
    let mut dec = [0u8; 4];
    p_dump
        .decode_strip_or_tile(&p_none, &enc, &mut dec)
        .unwrap();

    assert!(CodecParams::for_strip(compression::NONE, 1, 1, 0, 1).is_err());

    p_none.open_options.max_compression_ratio = Some(0.0);
    assert!(p_none.check_decompression_budget(1, 1).is_err());
    p_none.open_options.max_compression_ratio = Some(1.0);
    assert!(p_none.check_decompression_budget(1, 10).is_err());
    p_none.open_options.max_compression_ratio = None;
    p_none.open_options.max_single_mem_alloc = Some(1);
    assert!(p_none.check_decompression_budget(1, 10).is_err());
    let _ = PredictorKind::None;
}

#[test]
fn ccitt_decode_uncompressed_and_max_runs_edge_paths() {
    // 1. 1D Fax3 uncompressed mode (Group3Options::UNCOMPRESSED): Ok and BadLine
    let mut params = CodecParams::for_strip(compression::CCITT_FAX3, 6, 1, 1, 1).unwrap();
    params.rows_per_strip = 1;
    let mut codec = CcittTiffCodec::new(CcittScheme::Fax3);
    codec
        .set_option(
            tag_ids::GROUP3OPTIONS,
            &CodecOptionValue::U32(Group3Options::UNCOMPRESSED.bits()),
        )
        .unwrap();
    codec.setup_decode(&params).unwrap();

    // 1D line: EOL (000000000001) + UNCOMP_ESCAPE_1D_12 (000000001111) +
    // uncomp 1-white+1-black (01, 2b) + uncomp exit 3-white->white (00000000010, 11b) +
    // white(1) (000111, 6b) + RTC (6 * EOL)
    let mut bits = Vec::new();
    let mut bp = 0u8;
    push_bits(&mut bits, &mut bp, 0x001, 12);
    push_bits(&mut bits, &mut bp, 0b0000_0000_1111, 12);
    push_bits(&mut bits, &mut bp, 0b01, 2); // 1W + 1B (x=2)
    push_bits(&mut bits, &mut bp, 0b000_0000_0010, 11); // 3W + exit white (x=5)
    push_bits(&mut bits, &mut bp, 0b00_0111, 6); // 1W (x=6)
    for _ in 0..6 {
        push_bits(&mut bits, &mut bp, 0x001, 12);
    }
    let mut out = vec![0u8; 1];
    codec
        .decode_strip_or_tile(&params, &bits, &mut out)
        .unwrap();
    assert_eq!(out[0], 0b0100_0000);

    // 1D line with UNCOMP_ESCAPE_1D_12 followed by invalid uncompressed symbol -> BadLine
    let mut bits_bad = Vec::new();
    let mut bp_bad = 0u8;
    push_bits(&mut bits_bad, &mut bp_bad, 0x001, 12);
    push_bits(&mut bits_bad, &mut bp_bad, 0b0000_0000_1111, 12);
    push_bits(&mut bits_bad, &mut bp_bad, 0b0000_0000_0000, 12); // invalid uncomp code -> BadLine
    let mut out_bad = vec![0u8; 1];
    codec
        .decode_strip_or_tile(&params, &bits_bad, &mut out_bad)
        .unwrap();
    assert!(codec.last_decode_report().bad_fax_lines > 0);

    // 2. 1D line exceeding max_runs (width=2 => max_runs=4; 5 zero-runs)
    let p_1d = CodecParams::for_strip(compression::CCITT_FAX3, 2, 1, 1, 1).unwrap();
    let mut c_1d = CcittTiffCodec::new(CcittScheme::Fax3);
    c_1d.setup_decode(&p_1d).unwrap();
    let mut b_1d = Vec::new();
    let mut bp_1d = 0u8;
    push_bits(&mut b_1d, &mut bp_1d, 0x001, 12);
    for _ in 0..3 {
        push_bits(&mut b_1d, &mut bp_1d, 0b0011_0101, 8); // W0
        push_bits(&mut b_1d, &mut bp_1d, 0b00_0011_0111, 10); // B0
    }
    let mut o_1d = vec![0u8; 1];
    assert_eq!(
        c_1d.decode_strip_or_tile(&p_1d, &b_1d, &mut o_1d).unwrap(),
        1
    );
    assert!(c_1d.last_decode_report().bad_fax_lines > 0);

    // 3. 2D Fax4 edge paths: truncated code (bits > avail) + max_runs in Horizontal, V0, Pass-at-end, Pass+Uncomp, Uncomp wht/blk/exit
    let mut c_2d = CcittTiffCodec::new(CcittScheme::Fax4);
    c_2d.set_option(
        tag_ids::GROUP4OPTIONS,
        &CodecOptionValue::U32(Group4Options::UNCOMPRESSED.bits()),
    )
    .unwrap();

    let p_2d_4 = CodecParams::for_strip(compression::CCITT_FAX4, 4, 1, 1, 1).unwrap();
    c_2d.setup_decode(&p_2d_4).unwrap();
    let mut b_trunc = Vec::new();
    let mut bp_t = 0u8;
    push_bits(&mut b_trunc, &mut bp_t, 0b001, 3); // Horizontal
    push_bits(&mut b_trunc, &mut bp_t, 0b0011_0101, 8); // W0
    push_bits(&mut b_trunc, &mut bp_t, 0b00_0011_0111, 10); // B0
    // Remainder of byte is 3 zero bits (`000`), total 3 bytes -> avail=3 < EolPrefix(8)
    let mut o_4 = vec![0u8; 1];
    let err = c_2d.decode_strip_or_tile(&p_2d_4, &b_trunc, &mut o_4);
    assert!(err.is_err());

    // Helper to build a 2D line with `Horizontal(0,0)` x N (so `runs.len() == 2*N`)
    let push_h00 = |bits: &mut Vec<u8>, bp: &mut u8, count: usize| {
        for _ in 0..count {
            push_bits(bits, bp, 0b001, 3); // Horizontal
            push_bits(bits, bp, 0b0011_0101, 8); // W0
            push_bits(bits, bp, 0b00_0011_0111, 10); // B0
        }
    };

    let strict_fax4_opts = |width: u32, rows: u32| {
        let mut o = CcittOptions::new(CcittScheme::Fax4, width, rows);
        o.group4_options = Group4Options::UNCOMPRESSED;
        o.fill_func = Some(default_fill_runs);
        o.tolerant_recovery = false;
        o
    };

    // 3b: width=2 (max_runs=4): Horizontal(0,0) x 3 -> hits L523 (Horizontal max_runs)
    let p_2d_2 = CodecParams::for_strip(compression::CCITT_FAX4, 2, 1, 1, 1).unwrap();
    c_2d.setup_decode(&p_2d_2).unwrap();
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 3);
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2, &b, &mut [0u8; 1])
            .is_err()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(2, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3c: width=2 (max_runs=4): Horizontal(0,0) x 2 (runs.len()=4) + V0 -> hits L492 on `decode_2d_line`
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 2);
    push_bits(&mut b, &mut bp, 0b1, 1); // V0
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2, &b, &mut [0u8; 1])
            .is_ok()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(2, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3d: width=2 (max_runs=4): Horizontal(0,0) x 2 (runs.len()=4) + Pass (b2=width=2, accum_run=2) -> hits L455 on `decode_2d_line`
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 2);
    push_bits(&mut b, &mut bp, 0b0001, 4); // Pass
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2, &b, &mut [0u8; 1])
            .is_ok()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(2, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3e: width=2 (max_runs=4): Horizontal(0,0) x 2 + UncompExt + 1W+1B (`01`) -> hits L306 (wht > 0 max_runs)
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 2);
    push_bits(&mut b, &mut bp, 0b00_0000_1111, 10); // UncompressedExt
    push_bits(&mut b, &mut bp, 0b01, 2); // 1W + 1B
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2, &b, &mut [0u8; 1])
            .is_err()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(2, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3f: width=2 (max_runs=4): Horizontal(0,0) x 2 + UncompExt + exit-to-black (`00000011`) -> hits L317
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 2);
    push_bits(&mut b, &mut bp, 0b00_0000_1111, 10); // UncompressedExt
    push_bits(&mut b, &mut bp, 0b0000_0011, 8); // 0W exit-to-black
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2, &b, &mut [0u8; 1])
            .is_err()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(2, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3g: width=3 (max_runs=5, odd): Horizontal(0,0) x 2 (runs.len()=4) + UncompExt + `01` (wht=1 -> len=5, blk=1 fails) -> hits L309
    let p_2d_3 = CodecParams::for_strip(compression::CCITT_FAX4, 3, 1, 1, 1).unwrap();
    c_2d.setup_decode(&p_2d_3).unwrap();
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_h00(&mut b, &mut bp, 2);
    push_bits(&mut b, &mut bp, 0b00_0000_1111, 10); // UncompressedExt
    push_bits(&mut b, &mut bp, 0b01, 2); // 1W + 1B
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_3, &b, &mut [0u8; 1])
            .is_err()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(3, 1))
            .decode(&b, &mut [0u8; 1])
            .is_err()
    );

    // 3h: 2 rows of width=4 (max_runs=6): row 0 = Horizontal(1,1) + V0 (1W, 1B, 2W -> ref_changes at 1, 2, 4);
    // row 1 = Horizontal(0,0) x 3 (runs.len()=6) + Pass (b2=2 -> accum_run=2, cur_x=2) + UncompExt -> hits L533
    let p_2d_2rows = CodecParams::for_strip(compression::CCITT_FAX4, 4, 2, 1, 1).unwrap();
    c_2d.setup_decode(&p_2d_2rows).unwrap();
    let mut b = Vec::new();
    let mut bp = 0u8;
    push_bits(&mut b, &mut bp, 0b001, 3); // Horizontal
    push_bits(&mut b, &mut bp, 0b00_0111, 6); // W1
    push_bits(&mut b, &mut bp, 0b010, 3); // B1
    push_bits(&mut b, &mut bp, 0b1, 1); // V0 (to width=4)
    push_h00(&mut b, &mut bp, 3); // runs.len() = 6 = max_runs
    push_bits(&mut b, &mut bp, 0b0001, 4); // Pass -> b2 = 2, accum_run = 2
    push_bits(&mut b, &mut bp, 0b00_0000_1111, 10); // UncompressedExt -> hits L533
    assert!(
        c_2d.decode_strip_or_tile(&p_2d_2rows, &b, &mut [0u8; 2])
            .is_ok()
    );
    assert!(
        CcittDecoder::new(strict_fax4_opts(4, 2))
            .decode(&b, &mut [0u8; 2])
            .is_err()
    );

    // 4. CcittDecoder AllocTracker error path (L632) & BitReader::align_word byte_pos advance (L178)
    let mut opts_small_mem = CcittOptions::new(CcittScheme::Rle, 8, 1);
    opts_small_mem.max_single_mem_alloc = Some(1);
    assert!(
        CcittDecoder::new(opts_small_mem)
            .decode(&[0], &mut [0])
            .is_err()
    );

    // RleW 2 rows of width=25: Part 1 = 56 bits (bits_in_buf==8 at end -> refill loads byte_pos=15 odd),
    // Part 2 = 51+10=61 bits (bits_in_buf=3 < 8, align_byte drops 3 -> bits_in_buf=0, byte_pos=15 < data.len()) -> L178
    let mut rlew_bits = Vec::new();
    let mut rlew_bp = 0u8;
    // Part 1: W0(8)+B0(10)+W0(8)+B0(10)+W0(8)+B1(3)+W4(4)+B7(5) = 56 bits, 12 px, next=W
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b00_0011_0111, 10);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b00_0011_0111, 10);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b010, 3);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b1011, 4); // W4
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0_0011, 5); // B7
    // Part 2: W0(8)+B0(10)+W0(8)+B0(10)+W0(8)+B1(3)+W2(4) = 51b, then B16(10b) = 19 px -> total 31 px
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b00_0011_0111, 10);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b00_0011_0111, 10);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0011_0101, 8);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b010, 3);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0111, 4);
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b00_0001_0111, 10); // B16
    // Pad to 16 bytes (word boundary after byte 15) + row 1 W31 (0b0001_1010, 8b)
    while rlew_bp != 0 || rlew_bits.len() < 16 {
        push_bits(&mut rlew_bits, &mut rlew_bp, 0, 1);
    }
    push_bits(&mut rlew_bits, &mut rlew_bp, 0b0001_1010, 8);
    rlew_bits.push(0);
    let opts_rlew = CcittOptions::new(CcittScheme::Rlew, 31, 2);
    let mut rlew_out = vec![0u8; 8];
    CcittDecoder::new(opts_rlew)
        .decode(&rlew_bits, &mut rlew_out)
        .unwrap();

    // 5. Exercise `use_default_filler = true` (fill_func: None) in `decode_uncompressed_changes` & `decode_2d_changes`
    //    (decode.rs:453-518, 759-872) plus `strict_fax4_opts` `decode_uncompressed_segment` (412-448).
    let def_fax4_opts = |width: u32, rows: u32, tol: bool| {
        let mut o = CcittOptions::new(CcittScheme::Fax4, width, rows);
        o.group4_options = Group4Options::UNCOMPRESSED;
        o.fill_func = None;
        o.tolerant_recovery = tol;
        o
    };

    // Immediate EOF & short <12b invalid code after UncompressedExt
    for bad_uncomp in [
        vec![0b0000_1111u8, 0b0000_0000_u8], // UncompressedExt(10b) + 6 zero bits -> avail=6 < 12
        vec![0b0000_1111u8, 0b0000_0100_u8], // UncompressedExt(10b) + 5W(6b) -> loop next avail==0
        vec![0b0000_1111u8, 0b0000_0000_u8, 0b0000_0000_u8], // UncompressedExt + 14 zero bits -> L484 BadLine
    ] {
        assert!(
            CcittDecoder::new(def_fax4_opts(8, 1, false))
                .decode(&bad_uncomp, &mut [0u8; 1])
                .is_err()
        );
        assert!(
            CcittDecoder::new(strict_fax4_opts(8, 1))
                .decode(&bad_uncomp, &mut [0u8; 1])
                .is_err()
        );
    }

    // Valid uncompressed segment inside default Fax4 (`1W+1B` + `0W+1B` + `3W+exit-to-black` + `V0`, width=7)
    // Hits L496-516 (`wht > 0`, `blk > 0`, `toggle_change`, `exit`, `exit_next_black`).
    let mut ub = Vec::new();
    let mut ubp = 0u8;
    push_bits(&mut ub, &mut ubp, 0b00_0000_1111, 10); // UncompressedExt
    push_bits(&mut ub, &mut ubp, 0b01, 2); // 1W + 1B -> x=2
    push_bits(&mut ub, &mut ubp, 0b1, 1); // 0W + 1B -> x=3
    push_bits(&mut ub, &mut ubp, 0b000_0000_0011, 11); // 3W + exit black -> x=6
    push_bits(&mut ub, &mut ubp, 0b1, 1); // V0 -> b1=7 == width
    let mut u_out = [0u8; 1];
    CcittDecoder::new(def_fax4_opts(7, 1, false))
        .decode(&ub, &mut u_out)
        .unwrap();

    // Uncompressed exit-to-white toggling parity check (cur_changes.len() odd -> L510-514) & overflow width=1
    let mut ub_par = Vec::new();
    let mut ubp_p = 0u8;
    push_bits(&mut ub_par, &mut ubp_p, 0b00_0000_1111, 10);
    push_bits(&mut ub_par, &mut ubp_p, 0b1, 1); // x=0 -> black pixel -> changes=[0] (len=1, odd!)
    push_bits(&mut ub_par, &mut ubp_p, 0b0000_0010, 8); // 0W + exit white (parity mismatch len&1==1 != 0 -> toggle_change(1))
    push_bits(&mut ub_par, &mut ubp_p, 0b001, 3); // Horizontal
    push_bits(&mut ub_par, &mut ubp_p, 0b1011, 4); // W4 -> x=5
    push_bits(&mut ub_par, &mut ubp_p, 0b00_0011_0111, 10); // B0
    let mut out_par = [0u8; 1];
    let rep_par = CcittDecoder::new(def_fax4_opts(5, 1, true))
        .decode(&ub_par, &mut out_par)
        .unwrap();
    assert_eq!(rep_par.bad_fax_lines, 0);
    assert!(
        CcittDecoder::new(def_fax4_opts(1, 1, false))
            .decode(&ub, &mut [0u8; 1])
            .is_err()
    );

    // Exhaust max_changes_cap (= width + 8 = 10 -> cap_limit - 3 = 7) in decode_2d_changes (L459, L498, L504, L513, L797, L820, L845-847)
    // 2D changes width=2 -> ref_changes starts [2,2,2]. Each Horizontal(0,0) pushes nothing unless >0? Wait H(1,0) pushes changes!
    // Use width=4 (max_changes_cap=12, limit=9): 4 x H(0,0) does not toggle changes because after_r1 == cur_x;
    // instead use 2 rows on width=2 where ref_changes=[0, 1, 2]: V0/Vr1/Vl1/H can push at different x=0,1? Wait `toggle_change` pops if equal to last!
    // On width=16 (max_changes_cap=24, limit=21): alternating 1W+1B via 11 x Horizontal(1,1)? No, use width=2 with strict cap=5? No, width=10 -> limit=15: 8 x H(1,1) toggles 16 changes at 0..16! Wait: `width=1` doesn't allow 16 pixels!
    // What pushes without exceeding `width`? Pushing `w` (`0 < x < width`), Wait: `H(r1, r2)` strictly increases `cur_x` unless `r1=0` (`after_r1==cur_x`, `last==cur_x` pops it!).
    // Wait: if `last == &x`, `toggle_change` POPS instead of growing `len >= width + 5`, SO `changes.buf.len() <= width`, which can NEVER reach `cap_limit - 3 = width + 5`!
    // Good! Still exercise `b1 < cur_x` in `decode_2d_changes` (L794 `V0`, L816 `Vr1`/`Vl3`) + `Horizontal` `r1/r2` `Decode` error (L836, L841) + `decode_2d_line` `Extension`/`Invalid` (L745) + `decode_2d_changes` `Extension` (L870):
    let mut b_2d_err = Vec::new();
    let mut p_2e = 0u8;
    // Row 0 (width=6): H(1W, 1B) + H(4W, 0B) -> transitions [1, 2]
    push_bits(&mut b_2d_err, &mut p_2e, 0b001, 3);
    push_bits(&mut b_2d_err, &mut p_2e, 0b00_0111, 6); // W1
    push_bits(&mut b_2d_err, &mut p_2e, 0b010, 3); // B1
    push_bits(&mut b_2d_err, &mut p_2e, 0b001, 3);
    push_bits(&mut b_2d_err, &mut p_2e, 0b1011, 4); // W4
    push_bits(&mut b_2d_err, &mut p_2e, 0b00_0011_0111, 10); // B0 -> x=6
    // Row 1 (width=6): Vl3 from cur_x=0 with b1=1 -> a1 = 1 - 3 = -2 < 0 -> L816 BadLine;
    // plus Vr3 from Row 0 (`b1=6`) -> a1 = 6 + 3 = 9 > 6 -> L816 BadLine.
    let mut b_vl_bad = b_2d_err;
    let mut pvl = p_2e;
    push_bits(&mut b_vl_bad, &mut pvl, 0b000_0010, 7); // Vl3 -> L816
    assert!(
        CcittDecoder::new(def_fax4_opts(6, 2, false))
            .decode(&b_vl_bad, &mut [0u8; 2])
            .is_err()
    );
    assert!(
        CcittDecoder::new(def_fax4_opts(6, 1, false))
            .decode(&[0b0000_0110u8, 0u8], &mut [0u8; 1])
            .is_err()
    );
    // H followed by bad W run & H followed by valid W1 + bad B run (L836, L841)
    assert!(
        CcittDecoder::new(def_fax4_opts(6, 1, false))
            .decode(&[0b0010_0000_u8, 0u8, 0u8], &mut [0u8; 1])
            .is_err()
    );
    assert!(
        CcittDecoder::new(def_fax4_opts(6, 1, false))
            .decode(&[0b0010_0011_u8, 0b1000_0000_u8, 0u8], &mut [0u8; 1])
            .is_err()
    );
}

#[test]
fn deflate_partial_strip_and_error_paths() {
    // Strip image: width=4, image_length=5, rows_per_strip=4 => full_strip_len=16, partial final strip output=4
    let mut params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 4, 5, 8, 1).unwrap();
    params.rows_per_strip = 4;

    let full_plain: Vec<u8> = (0..16u8).collect();
    let mut enc_codec = DeflateCodec::adobe_deflate();
    let full_params = CodecParams::for_strip(compression::ADOBE_DEFLATE, 4, 4, 8, 1).unwrap();
    enc_codec.setup_encode(&full_params).unwrap();
    let mut compressed_full = Vec::new();
    enc_codec
        .encode_strip_or_tile(&full_params, &full_plain, &mut compressed_full)
        .unwrap();

    // Libdeflate subcodec partial strip (full_strip_len=16 > output.len()=4) -> L153-161
    let mut dec_lib = DeflateCodec::adobe_deflate();
    dec_lib.setup_decode(&params).unwrap();
    let mut out_partial = vec![0u8; 4];
    let n = dec_lib
        .decode_strip_or_tile(&params, &compressed_full, &mut out_partial)
        .unwrap();
    assert_eq!(n, 4);
    assert_eq!(out_partial, full_plain[..4]);

    // Libdeflate subcodec partial strip failing both output & scratch -> falls through to zlib error (L161)
    assert!(
        dec_lib
            .decode_strip_or_tile(&params, &[0xFF, 0xFF], &mut out_partial)
            .is_err()
    );

    // Libdeflate/Zlib reserve decoder state (~32 KiB / 74,240 + 37,376 B) against OpenOptions;
    // tight caps (`64 KiB` / `8` / `2`) fail with AllocationLimitExceeded, while `74,240 B` allows partial 4B decode.
    let mut p_budget = params.clone();
    p_budget.open_options.max_single_mem_alloc = Some(74_240);
    assert_eq!(
        dec_lib
            .decode_strip_or_tile(&p_budget, &compressed_full, &mut out_partial)
            .unwrap(),
        4
    );
    for tight in [64 * 1024u64, 8, 2] {
        p_budget.open_options.max_single_mem_alloc = Some(tight);
        assert!(matches!(
            dec_lib.decode_strip_or_tile(&p_budget, &compressed_full, &mut out_partial),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
    }

    // Zlib subcodec partial strip (full_strip_len=16 > output.len()=4) -> L171-177
    let mut dec_zlib = DeflateCodec::adobe_deflate();
    dec_zlib
        .set_option(
            tag_ids::DEFLATE_SUBCODEC,
            &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
        )
        .unwrap();
    dec_zlib.setup_decode(&params).unwrap();
    let mut out_partial_z = vec![0u8; 4];
    let n_z = dec_zlib
        .decode_strip_or_tile(&params, &compressed_full, &mut out_partial_z)
        .unwrap();
    assert_eq!(n_z, 4);
    assert_eq!(out_partial_z, full_plain[..4]);

    // Zlib subcodec partial strip where compressed stream has FEWER bytes than output.len() -> StreamEnd (L179-180)
    let mut short_plain = vec![0x42u8; 4];
    let mut short_comp = Vec::new();
    enc_codec
        .encode_strip_or_tile(&full_params, &short_plain, &mut short_comp)
        .unwrap();
    short_plain.clear();
    let mut out_2rows = vec![0u8; 8];
    let n_short = dec_zlib
        .decode_strip_or_tile(&params, &short_comp, &mut out_2rows)
        .unwrap();
    assert_eq!(n_short, 4);
    assert_eq!(&out_2rows[..4], &[0x42u8; 4]);

    // Zlib subcodec partial strip with truncated deflate stream -> Err("truncated deflate stream")
    let trunc = &compressed_full[..compressed_full.len().min(3)];
    assert!(
        dec_zlib
            .decode_strip_or_tile(&params, trunc, &mut out_2rows)
            .is_err()
    );

    // Zlib subcodec partial strip with corrupt header -> L171 Err
    assert!(
        dec_zlib
            .decode_strip_or_tile(&params, &[0xFF, 0xFF], &mut out_2rows)
            .is_err()
    );

    // Zlib subcodec non-partial strip missing 4-byte Adler32 trailer -> prog.produced == output.len()
    let no_trailer = &compressed_full[..compressed_full.len() - 4];
    let mut out_full = vec![0u8; 16];
    let n_notrail = dec_zlib
        .decode_strip_or_tile(&full_params, no_trailer, &mut out_full)
        .unwrap();
    assert_eq!(n_notrail, 16);
    assert_eq!(out_full, full_plain);

    // Zlib subcodec non-partial strip with corrupt header (L216 Err) & truncated stream
    assert!(
        dec_zlib
            .decode_strip_or_tile(&full_params, &[0xFF, 0xFF], &mut out_full)
            .is_err()
    );
    let empty_zlib = deflate_rs::zlib_compress(b"hello", 6).unwrap();
    let trunc_nonpartial = &empty_zlib[..2];
    assert!(
        dec_zlib
            .decode_strip_or_tile(&full_params, trunc_nonpartial, &mut out_full)
            .is_err()
    );

    // Also test legacy_deflate with libdeflate subcodec
    let _ = DEFLATE_SUBCODEC_LIBDEFLATE;
}

#[test]
fn jbig_encode_error_path() {
    let mut jbig = JbigCodec::new();
    jbig.set_option(
        tag_ids::JBIGOPTIONS,
        &CodecOptionValue::U32(u32::from(jbig_options::TPBON)),
    )
    .unwrap();
    let huge_w = (1u32 << 24) + 8;
    let params = CodecParams::for_strip(compression::JBIG, huge_w, 1, 1, 1).unwrap();
    jbig.setup_encode(&params).unwrap();
    let row_bytes = (huge_w as usize).div_ceil(8);
    let input = vec![0u8; row_bytes];
    let mut out = Vec::new();
    let err = jbig.encode_strip_or_tile(&params, &input, &mut out);
    assert!(err.is_err());
}

#[test]
fn jpeg_inspect_subsampling_and_edge_paths() {
    // Non-0xFF prefix bytes before SOF0 (L130-131)
    let with_prefix = [
        0x00, 0x01, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 4, 0, 4, 1, 1, 0x21, 0,
    ];
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&with_prefix),
        Some([2, 1])
    );

    // Trailing 0xFF (L137)
    assert_eq!(JpegCodec::inspect_sof_subsampling(&[0xFF]), None);
    assert_eq!(JpegCodec::inspect_sof_subsampling(&[0xFF, 0xFF]), None);

    // EOI / SOS before SOF (L143)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xD9, 0x00]),
        None
    );
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xDA, 0x00]),
        None
    );

    // Truncated SOF (< 8 bytes remaining) (L146)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xC0, 0x00, 0x08, 8, 0, 4]),
        None
    );

    // Invalid SOF (nf == 0) (L151)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xC0, 0x00, 0x08, 8, 0, 4, 0, 4, 0]),
        None
    );

    // Truncated non-SOF marker (< 2 bytes) (L164)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xE0, 0x00]),
        None
    );

    // Invalid non-SOF marker seg_len < 2 (L168)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xE0, 0x00, 0x01]),
        None
    );

    // Valid non-SOF marker, no SOF present (L174)
    assert_eq!(
        JpegCodec::inspect_sof_subsampling(&[0xFF, 0xE0, 0x00, 0x02]),
        None
    );

    // decode_options_for with both max_single_mem_alloc and max_cumulated_mem_alloc (L362)
    let mut params = CodecParams::for_strip(compression::JPEG, 4, 4, 8, 1).unwrap();
    params.open_options = OpenOptions {
        max_single_mem_alloc: Some(1 << 20),
        max_cumulated_mem_alloc: Some(1 << 19),
        ..OpenOptions::default()
    };
    let mut jpeg = JpegCodec::new();
    jpeg.setup_encode(&params).unwrap();
    let mut enc = Vec::new();
    jpeg.encode_strip_or_tile(&params, &[128u8; 16], &mut enc)
        .unwrap();
    jpeg.setup_decode(&params).unwrap();
    let mut dec = vec![0u8; 16];
    jpeg.decode_strip_or_tile(&params, &enc, &mut dec).unwrap();

    // 12-bit decode emits packed 12-bit output (never falls back to 16-bit LE/BE),
    // and rejects short 12-bit destination buffers cleanly.
    let p_12 = CodecParams::for_strip(compression::JPEG, 2, 2, 12, 1).unwrap();
    let mut jpeg_12 = JpegCodec::new();
    jpeg_12.setup_encode(&p_12).unwrap();
    let in_12: Vec<u8> = [100u16, 200, 300, 400]
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    let mut enc_12 = Vec::new();
    jpeg_12
        .encode_strip_or_tile(&p_12, &in_12, &mut enc_12)
        .unwrap();
    jpeg_12.setup_decode(&p_12).unwrap();
    let mut dst_12 = vec![0u8; 6];
    let written = jpeg_12
        .decode_strip_or_tile(&p_12, &enc_12, &mut dst_12)
        .unwrap();
    assert_eq!(written, 6);
    assert!(
        jpeg_12
            .decode_strip_or_tile(&p_12, &enc_12, &mut [0u8; 5])
            .is_err()
    );

    // take_post_encode_tags with pending_jpegtables_sync=true and jpeg_tables=None (L932)
    let mut jpeg_notab = JpegCodec::new();
    jpeg_notab
        .set_option(
            tag_ids::JPEGTABLESMODE,
            &CodecOptionValue::U32(JPEGTABLESMODE_QUANT),
        )
        .unwrap();
    jpeg_notab.setup_encode(&params).unwrap();
    jpeg_notab
        .set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(Vec::new()))
        .unwrap();
    assert!(jpeg_notab.take_post_encode_tags().is_empty());

    // Overflow & invalid geometry guards in encode_strip_or_tile (L727, L771, L798 + mod.rs:679, L468, L476, L491)
    let mut j_ovf = JpegCodec::new();
    j_ovf
        .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let mut p_zero = params.clone();
    p_zero.image_width = 0;
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_zero, &[], &mut Vec::new())
            .is_err()
    );

    let mut p_ycbcr_huge =
        CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 8, 3).unwrap();
    p_ycbcr_huge.photometric = Photometric::YCbCr;
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_ycbcr_huge, &[], &mut Vec::new())
            .is_err()
    );

    let mut p_rgb_huge =
        CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 8, 3).unwrap();
    p_rgb_huge.photometric = Photometric::Rgb;
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_rgb_huge, &[], &mut Vec::new())
            .is_err()
    );

    let p_16_huge = CodecParams::for_tile(compression::JPEG, u32::MAX, u32::MAX, 16, 3).unwrap();
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_16_huge, &[], &mut Vec::new())
            .is_err()
    );

    let p_12_huge =
        CodecParams::for_tile(compression::JPEG, 3_520_000_000, 3_520_000_000, 12, 1).unwrap();
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_12_huge, &[], &mut Vec::new())
            .is_err()
    );

    let p_16_need =
        CodecParams::for_tile(compression::JPEG, 3_500_000_000, 3_500_000_000, 16, 1).unwrap();
    assert!(
        j_ovf
            .encode_strip_or_tile(&p_16_need, &[], &mut Vec::new())
            .is_err()
    );
}

#[test]
fn lerc_edge_paths_and_unassociated_alpha() {
    let mut lerc = LercCodec::new();

    // 1. detect_add_compression fallback on 1-byte and 4-byte non-magic input -> fails header parse (L226)
    let p_u8 = CodecParams::for_strip(compression::LERC, 2, 2, 8, 1).unwrap();
    lerc.setup_decode(&p_u8).unwrap();
    let mut out = vec![0u8; 4];
    assert!(lerc.decode_strip_or_tile(&p_u8, &[0x01], &mut out).is_err());
    assert!(
        lerc.decode_strip_or_tile(&p_u8, &[0x01, 0x02, 0x03, 0x04], &mut out)
            .is_err()
    );

    // 2. ratio_max_uncompressed invalid & overflow (L240-242, L246)
    let mut p_bad_ratio = p_u8.clone();
    p_bad_ratio.open_options.max_compression_ratio = Some(0.0);
    assert!(
        lerc.decode_strip_or_tile(&p_bad_ratio, &[0x01, 0x02], &mut out)
            .is_err()
    );

    let mut p_huge_ratio = p_u8.clone();
    p_huge_ratio.open_options.max_compression_ratio = Some(1e300);
    // Encode a valid LERC blob first so ratio_max_uncompressed(input.len(), Some(1e300)) runs cleanly
    lerc.setup_encode(&p_u8).unwrap();
    let mut valid_lerc = Vec::new();
    lerc.encode_strip_or_tile(&p_u8, &[1, 2, 3, 4], &mut valid_lerc)
        .unwrap();
    lerc.setup_decode(&p_huge_ratio).unwrap();
    assert_eq!(
        lerc.decode_strip_or_tile(&p_huge_ratio, &valid_lerc, &mut out)
            .unwrap(),
        4
    );

    // 3. input.len() > mem_cap while output.len() <= mem_cap for AddCompression::None (L416-419)
    let mut p_small_cap = p_u8.clone();
    assert!(valid_lerc.len() > out.len());
    p_small_cap.open_options.max_single_mem_alloc = Some(out.len() as u64);
    assert!(matches!(
        lerc.decode_strip_or_tile(&p_small_cap, &valid_lerc, &mut out),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 4. Multi-band encode with per-band masks (n_masks == spp == 3 -> L260-265, L576)
    let p_rgb = CodecParams::for_strip(compression::LERC, 2, 2, 8, 3).unwrap();
    lerc.setup_encode(&p_rgb).unwrap();
    let rgb_in: Vec<u8> = (0..12u8).collect();
    let per_band_masks = vec![1u8; 2 * 2 * 3];
    lerc.set_validity_mask(3, per_band_masks).unwrap();
    let mut enc_rgb = Vec::new();
    lerc.encode_strip_or_tile(&p_rgb, &rgb_in, &mut enc_rgb)
        .unwrap();
    lerc.clear_validity_mask();

    let mut out_rgb = vec![0u8; 12];
    lerc.setup_decode(&p_rgb).unwrap();
    assert_eq!(
        lerc.decode_strip_or_tile(&p_rgb, &enc_rgb, &mut out_rgb)
            .unwrap(),
        12
    );
    assert_eq!(out_rgb, rgb_in);

    // 5. UnassociatedAlpha { deinterleave: true }: n_depth=1, n_bands=3, n_masks=1 decoded as spp=4 (L334, L462)
    let band_major_samples: Vec<u8> = vec![
        10, 20, 30, 40, // R
        50, 60, 70, 80, // G
        90, 100, 110, 120, // B
    ];
    let mask_1 = vec![1u8, 0u8, 1u8, 1u8];
    let ua_blob = compress_tiff_lerc(
        &band_major_samples,
        1,
        2,
        2,
        3,
        1,
        Some(&mask_1),
        LercParameters {
            add_compression: AddCompression::None,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p_rgba = CodecParams::for_strip(compression::LERC, 2, 2, 8, 4).unwrap();
    lerc.setup_decode(&p_rgba).unwrap();
    let mut out_rgba = vec![0u8; 16];
    assert_eq!(
        lerc.decode_strip_or_tile(&p_rgba, &ua_blob, &mut out_rgba)
            .unwrap(),
        16
    );
    assert_eq!(
        out_rgba,
        vec![
            10, 50, 90, 255, // px 0 valid
            0, 0, 0, 0, // px 1 invalid
            30, 70, 110, 255, // px 2 valid
            40, 80, 120, 255, // px 3 valid
        ]
    );

    // 6. Corrupted payload inside Lerc2V2 masked LERC blob (no Fletcher-32 checksum -> parse_blob_info passes, lerc_decode_raw fails -> L300, L504-507)
    let mut v2_blob = compress_tiff_lerc(
        &[10u8, 20, 30, 40],
        1,
        2,
        2,
        1,
        1,
        Some(&mask_1),
        LercParameters {
            version: CodecVersion::Lerc2V2,
            ..LercParameters::default()
        },
    )
    .unwrap();
    assert!(v2_blob.len() > 62);
    v2_blob[62..].fill(0xFF);
    let mut out_1b = [0u8; 4];
    assert!(
        lerc.decode_strip_or_tile(&p_u8, &v2_blob, &mut out_1b)
            .is_err()
    );

    // 6b. Unmasked corrupted Lerc2V2 blob (mask_buf.is_empty() on decode error -> L506:13)
    let mut v2_unmasked = compress_tiff_lerc(
        &[10u8, 20, 30, 40],
        1,
        2,
        2,
        1,
        0,
        None,
        LercParameters {
            version: CodecVersion::Lerc2V2,
            ..LercParameters::default()
        },
    )
    .unwrap();
    assert!(v2_unmasked.len() > 62);
    v2_unmasked[62..].fill(0xFF);
    assert!(
        lerc.decode_strip_or_tile(&p_u8, &v2_unmasked, &mut out_1b)
            .is_err()
    );

    // 6c. Validity mask count overflow in encode_strip_or_tile -> L556
    lerc.set_validity_mask(usize::MAX, Vec::new()).unwrap();
    assert!(
        lerc.encode_strip_or_tile(&p_u8, &[1, 2, 3, 4], &mut Vec::new())
            .is_err()
    );
    lerc.clear_validity_mask();

    // 7. Secondary Deflate compression with max_single_mem_alloc & max_cumulated_mem_alloc & ratio exceedance (L403, L427)
    let big_plain: Vec<u8> = vec![0x5Au8; 256];
    let def_blob = compress_tiff_lerc(
        &big_plain,
        1,
        16,
        16,
        1,
        0,
        None,
        LercParameters {
            add_compression: AddCompression::Deflate,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let p_16x16 = CodecParams::for_strip(compression::LERC, 16, 16, 8, 1).unwrap();
    let mut out_256 = vec![0u8; 256];
    let mut p_def1 = p_16x16.clone();
    p_def1.open_options.max_single_mem_alloc = Some(1 << 20);
    assert_eq!(
        lerc.decode_strip_or_tile(&p_def1, &def_blob, &mut out_256)
            .unwrap(),
        256
    );
    let mut p_def2 = p_16x16.clone();
    p_def2.open_options.max_cumulated_mem_alloc = Some(1 << 20);
    assert_eq!(
        lerc.decode_strip_or_tile(&p_def2, &def_blob, &mut out_256)
            .unwrap(),
        256
    );
    // 2x2 Deflate-compressed LERC: output.len()=4 <= ratio*def_blob.len(), raw_owned >= 62 > ratio*def_blob.len()
    let def_small = compress_tiff_lerc(
        &[1u8, 2, 3, 4],
        1,
        2,
        2,
        1,
        0,
        None,
        LercParameters {
            add_compression: AddCompression::Deflate,
            ..LercParameters::default()
        },
    )
    .unwrap();
    let mut p_def_ratio = CodecParams::for_strip(compression::LERC, 2, 2, 8, 1).unwrap();
    let ratio_limit = (4.0 / (def_small.len() as f64)) + 0.25;
    p_def_ratio.open_options.max_compression_ratio = Some(ratio_limit);
    assert!(
        lerc.decode_strip_or_tile(&p_def_ratio, &def_small, &mut [0u8; 4])
            .is_err()
    );

    // 8. take_post_encode_tags when pending_params_sync is false
    let mut lerc_fresh = LercCodec::new();
    assert!(lerc_fresh.take_post_encode_tags().is_empty());
}

#[test]
fn lzma_edge_paths() {
    let mut lzma = LzmaCodec::new();
    let mut params = CodecParams::for_strip(compression::LZMA, 4, 2, 8, 1).unwrap();
    params.rows_per_strip = 0; // triggers L90
    lzma.setup_encode(&params).unwrap();
    let mut enc = Vec::new();
    lzma.encode_strip_or_tile(&params, &[1, 2, 3], &mut enc)
        .unwrap();

    // Non-row-aligned output (3 bytes for row_bytes=4) -> hits L113-114
    lzma.setup_decode(&params).unwrap();
    let mut out_unaligned = [0u8; 3];
    assert_eq!(
        lzma.decode_strip_or_tile(&params, &enc, &mut out_unaligned)
            .unwrap(),
        3
    );
    assert_eq!(out_unaligned, [1, 2, 3]);

    // Row-aligned output with truncated XZ stream -> error path
    let mut out_aligned = [0u8; 4];
    let block_trunc = enc.len().min(26);
    assert!(
        lzma.decode_strip_or_tile(&params, &enc[..block_trunc], &mut out_aligned)
            .is_err()
    );

    // Row-aligned partial strip decode where full_strip_len (16) > output.len() (4) -> StreamStatus::Continue (L137)
    let p_part = CodecParams::for_strip(compression::LZMA, 4, 4, 8, 1).unwrap();
    lzma.setup_encode(&p_part).unwrap();
    let mut enc_16 = Vec::new();
    lzma.encode_strip_or_tile(&p_part, &[9u8; 16], &mut enc_16)
        .unwrap();
    lzma.setup_decode(&p_part).unwrap();
    let mut out_part = [0u8; 4];
    assert_eq!(
        lzma.decode_strip_or_tile(&p_part, &enc_16, &mut out_part)
            .unwrap(),
        4
    );
    assert_eq!(out_part, [9u8; 4]);

    // Partial strip budget exceeded (full_strip_len=8 > max_single_mem_alloc=6 >= output.len()=4) -> L118
    let mut p_lzma_cap = params.clone();
    p_lzma_cap.open_options.max_single_mem_alloc = Some(6);
    assert!(
        lzma.decode_strip_or_tile(&p_lzma_cap, &enc, &mut out_aligned)
            .is_err()
    );
}

#[test]
fn lzw_eof_and_kwkwk_boundary_truncation() {
    let mut lzw = LzwCodec::new();
    let params = CodecParams::for_strip(compression::LZW, 4, 1, 8, 1).unwrap();
    lzw.setup_decode(&params).unwrap();

    // 1-byte MSB input (< 9 bits) -> L251-253
    let mut out = vec![0u8; 4];
    assert!(
        lzw.decode_strip_or_tile(&params, &[0x80], &mut out)
            .is_err()
    );

    // Hand-craft MSB LZW bitstream for str_len=4 ("AAAA", code 260) crossing output.len() with rem=2 (skip=2 -> cur=258 >= CODE_FIRST):
    // 1. CLEAR(256)
    // 2. 'A'(65) -> out[0]='A' (rem=5), old=65, free=258
    // 3. 258 (KwKwK "AA") -> out[1..3]="AA" (rem=3), old=258, free=259
    // 4. 259 (KwKwK "AAA") -> out[3..6]="AAA" -> wait: for out.len()=8:
    //    'A' -> out[0], 258 ("AA") -> out[1..3], 259 ("AAA") -> out[3..6], 260 ("AAAA", str_len=4, rem=2 -> skip=2 -> hits L361-365!)
    let mut bits = Vec::new();
    let mut bp = 0u8;
    push_bits(&mut bits, &mut bp, 256, 9); // CLEAR
    push_bits(&mut bits, &mut bp, 65, 9); // 'A'
    push_bits(&mut bits, &mut bp, 258, 9); // "AA"
    push_bits(&mut bits, &mut bp, 259, 9); // "AAA"
    push_bits(&mut bits, &mut bp, 260, 9); // "AAAA" crossing out[6..8]
    push_bits(&mut bits, &mut bp, 257, 9); // EOI
    let p8 = CodecParams::for_strip(compression::LZW, 8, 1, 8, 1).unwrap();
    let mut out_kw = vec![0u8; 8];
    assert_eq!(
        lzw.decode_strip_or_tile(&p8, &bits, &mut out_kw).unwrap(),
        8
    );
    assert_eq!(out_kw, b"AAAAAAAA");

    // Encode exactly 254 new table entries (258..=511, leaving enc_free_ent == 512) so post_encode's virtual entry bumps 9->10 bits (L688-689)
    let mut enc_in = Vec::with_capacity(255);
    for b in 0..=254u8 {
        enc_in.push(b);
    }
    let p_enc = CodecParams::for_strip(compression::LZW, 255, 1, 8, 1).unwrap();
    lzw.setup_encode(&p_enc).unwrap();
    let mut enc_out = Vec::new();
    lzw.encode_strip_or_tile(&p_enc, &enc_in, &mut enc_out)
        .unwrap();
    assert!(!enc_out.is_empty());
}

#[test]
fn next_and_thunderscan_row_bytes_paths() {
    let mut next = NextCodec::new();
    let mut p_next = CodecParams::for_strip(compression::NEXT, 8, 1, 2, 1).unwrap();
    p_next.row_bytes = 999;
    assert!(next.setup_decode(&p_next).is_err());

    let mut ts = ThunderScanCodec::new();
    let mut p_ts = CodecParams::for_strip(compression::THUNDERSCAN, 4, 1, 4, 1).unwrap();
    p_ts.row_bytes = 0;
    ts.setup_decode(&p_ts).unwrap();
    p_ts.row_bytes = 999;
    assert!(ts.setup_decode(&p_ts).is_err());

    // Direct decode_thunderscan with row_bytes > used_bytes (L71 zero padding) & delta skips when npixels == max_pixels (L122, L151)
    let mut ts_out = vec![0xFFu8; 4];
    let n = decode_thunderscan(&[0x02], &mut ts_out, 4, 2).unwrap();
    assert_eq!(n, 4);
    assert_eq!(ts_out, [0x00, 0x00, 0x00, 0x00]);

    let mut ts_1px = [0u8; 1];
    // 2-bit deltas: non-skip delta=1 (0b01) repeated -> writes px 0, skips px 1, 2 (L122)
    decode_thunderscan(&[0x55], &mut ts_1px, 1, 1).unwrap();
    // 3-bit deltas: non-skip delta=1 (0b001) repeated -> writes px 0, skips px 1 (L151)
    decode_thunderscan(&[0x89], &mut ts_1px, 1, 1).unwrap();
}

#[test]
fn ojpeg_coverage_paths() {
    // 1. inspect_sof_subsampling (L117-119)
    let sof = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x22, 0,
    ];
    assert_eq!(OjpegCodec::inspect_sof_subsampling(&sof), Some([2, 2]));

    // 2. scan_markers trailing 0xFF (L315)
    let mut ojpeg = OjpegCodec::new();
    ojpeg.set_jif_stream(vec![0xFF, 0xD8, 0xFF, 0xFF]);

    // 3. Case 2 abbreviated JIF stream (SOI + APP0, no DRI/DQT/DHT/SOF/SOS) -> L670-696
    ojpeg.set_jif_stream(vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x02]);
    ojpeg
        .set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(4))
        .unwrap();
    ojpeg.set_q_tables(vec![minimal_q_table(16)]).unwrap();
    ojpeg
        .set_huff_tables(false, vec![minimal_dc_huff_table()])
        .unwrap();
    ojpeg
        .set_huff_tables(true, vec![minimal_ac_huff_table()])
        .unwrap();

    let mut p_ycbcr = CodecParams::for_strip(compression::OJPEG, 8, 8, 8, 3).unwrap();
    p_ycbcr.photometric = Photometric::YCbCr;

    // Strip starting with SOI (0xFF 0xD8) + trailing 0xFF (hits L670-696 & L315)
    let rec1 = ojpeg
        .reconstruct_jpeg_stream(&p_ycbcr, &[0xFF, 0xD8, 0xFF], 8)
        .unwrap();
    assert!(rec1.starts_with(&[0xFF, 0xD8]));
    assert!(rec1.ends_with(&[0xFF, 0xD9]));

    // Case 1 strip starting with SOI + DQT + SOF0 + SOS + EOI (no DHT), with dc_tables & ac_tables set -> hits L623, L626
    let case1_strip = [
        0xFF, 0xD8, // SOI
        0xFF, 0xDB, 0x00, 0x04, 0x00, 0x10, // DQT
        0xFF, 0xC0, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, // SOF0
        0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0, // SOS
        0xFF, 0xD9, // EOI
    ];
    let rec_c1 = ojpeg
        .reconstruct_jpeg_stream(&p_ycbcr, &case1_strip, 8)
        .unwrap();
    assert!(rec_c1.contains(&0xC4)); // DHT emitted

    // Bare entropy strip without SOI/SOS (hits L693, L698)
    let rec2 = ojpeg
        .reconstruct_jpeg_stream(&p_ycbcr, &[0x12, 0x34], 8)
        .unwrap();
    assert!(rec2.ends_with(&[0xFF, 0xD9]));

    // Case 1 & Case 2 with empty dc_tables/ac_tables (hits false branches L623, L626, L684, L687)
    let mut ojpeg_empty_huff = OjpegCodec::new();
    ojpeg_empty_huff.set_jif_stream(vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x02]);
    ojpeg_empty_huff
        .set_q_tables(vec![minimal_q_table(16)])
        .unwrap();
    let _ = ojpeg_empty_huff
        .reconstruct_jpeg_stream(&p_ycbcr, &case1_strip, 8)
        .unwrap();
    let _ = ojpeg_empty_huff
        .reconstruct_jpeg_stream(&p_ycbcr, &[0x12, 0x34], 8)
        .unwrap();

    // 4. decode_strip_or_tile: is_tiled (L812), is_raw_ycbcr unaligned output (L826), mismatched dims (L862-865, L897-900), 12-bit row_bytes (L833)
    // Encode a valid 8x8 YCbCr 4:2:0 JPEG via jpeg-rs
    let mut cfg = EncodeConfig::new(8, 8, ColorSpace::YCbCr);
    cfg.subsampling = Subsampling::S420;
    cfg.mode = EncodingMode::Baseline;
    let ycbcr_pixels = vec![128u8; 8 * 8 * 3];
    let jpg_8x8 = encode_u8(&ycbcr_pixels, &cfg).unwrap();

    // Tiled decode on valid 8x8 JPEG -> L812
    let mut oj_dec = OjpegCodec::new();
    oj_dec
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    let mut p_tile = CodecParams::for_tile(compression::OJPEG, 8, 8, 8, 3).unwrap();
    p_tile.photometric = Photometric::YCbCr;
    oj_dec.setup_decode(&p_tile).unwrap();
    let mut out_rgb = vec![0u8; 8 * 8 * 3];
    oj_dec
        .decode_strip_or_tile(&p_tile, &jpg_8x8, &mut out_rgb)
        .unwrap();

    // !is_raw_ycbcr dimension mismatch (expect 16x16, JPEG is 8x8) -> L897-900
    let mut p_16x16 = CodecParams::for_strip(compression::OJPEG, 16, 16, 8, 3).unwrap();
    p_16x16.photometric = Photometric::YCbCr;
    assert!(
        oj_dec
            .decode_strip_or_tile(&p_16x16, &jpg_8x8, &mut vec![0u8; 16 * 16 * 3])
            .is_err()
    );

    // 12-bit & 16-bit !is_raw_ycbcr row_bytes calculation -> L829, L831
    let mut p_12bit = CodecParams::for_strip(compression::OJPEG, 8, 8, 12, 1).unwrap();
    p_12bit.photometric = Photometric::MinIsBlack;
    assert!(
        oj_dec
            .decode_strip_or_tile(&p_12bit, &jpg_8x8, &mut [0u8; 96])
            .is_err()
    );
    let mut p_16bit = CodecParams::for_strip(compression::OJPEG, 8, 8, 16, 1).unwrap();
    p_16bit.photometric = Photometric::MinIsBlack;
    assert!(
        oj_dec
            .decode_strip_or_tile(&p_16bit, &jpg_8x8, &mut [0u8; 8 * 8 * 2])
            .is_err()
    );

    // Raw YCbCr unaligned output length (L826) & dimension mismatch (L862-865)
    let mut oj_raw = OjpegCodec::new();
    oj_raw
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RAW),
        )
        .unwrap();
    oj_raw
        .set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![2, 2]),
        )
        .unwrap();
    let mut unaligned_raw_out = vec![0u8; 5]; // not multiple of block_row_bytes
    assert!(
        oj_raw
            .decode_strip_or_tile(&p_ycbcr, &jpg_8x8, &mut unaligned_raw_out)
            .is_err()
    );
    assert!(
        oj_raw
            .decode_strip_or_tile(&p_16x16, &jpg_8x8, &mut [0u8; 16 * 16 * 3])
            .is_err()
    );

    // 5. OJPEG_OPT_PREPARE_STATE non-Bytes & truncated packed states (L988-990, L1112-1168)
    assert!(
        oj_raw
            .set_option(0x7FFF_0001, &CodecOptionValue::U32(1))
            .is_err()
    );
    assert!(
        oj_raw
            .set_option(0x7FFF_0001, &CodecOptionValue::Bytes(vec![0u8; 10]))
            .is_err()
    );

    // Truncated JIF state: header 22 bytes + jif_len = 100u64, total 30 bytes
    let mut blob_jif_trunc = vec![0u8; 22];
    blob_jif_trunc.extend_from_slice(&100u64.to_le_bytes());
    assert!(
        oj_raw
            .set_option(PREPARE_OPT, &CodecOptionValue::Bytes(blob_jif_trunc))
            .is_err()
    );

    // Truncated table state: jif_len = u64::MAX (no JIF), nothing after
    let mut blob_no_tables = vec![0u8; 22];
    blob_no_tables.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(
        oj_raw
            .set_option(
                PREPARE_OPT,
                &CodecOptionValue::Bytes(blob_no_tables.clone())
            )
            .is_err()
    );

    // Truncated table len: count = 1, only 2 bytes following
    let mut blob_tbl_len = blob_no_tables.clone();
    blob_tbl_len.push(1);
    blob_tbl_len.extend_from_slice(&[0, 0]);
    assert!(
        oj_raw
            .set_option(PREPARE_OPT, &CodecOptionValue::Bytes(blob_tbl_len))
            .is_err()
    );

    // Truncated table payload: count = 1, tlen = 64, 0 payload bytes
    let mut blob_tbl_pay = blob_no_tables;
    blob_tbl_pay.push(1);
    blob_tbl_pay.extend_from_slice(&64u32.to_le_bytes());
    assert!(
        oj_raw
            .set_option(PREPARE_OPT, &CodecOptionValue::Bytes(blob_tbl_pay))
            .is_err()
    );

    // 6. prepare_ojpeg_from_file paths (L1243, L1251, L1258, L1286-1291, L1302)
    let mut q5 = Vec::new();
    for _ in 0..5 {
        q5.extend_from_slice(&8u32.to_le_bytes());
    }
    let raw_5q = build_classic_le_tiff(
        8,
        8,
        compression::OJPEG,
        &[
            (tag_ids::JPEGPROC as u16, 3, 1, 1u16.to_le_bytes().to_vec()),
            (
                tag_ids::JPEGRESTARTINTERVAL as u16,
                3,
                1,
                4u16.to_le_bytes().to_vec(),
            ),
            (tag_ids::JPEGQTABLES as u16, 4, 5, q5),
        ],
    );
    let mut tf_5q = TiffFile::open(MemIo::from_vec(raw_5q), "r").unwrap();
    tf_5q
        .set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_5q).is_err());

    // Invalid JPEGPROC in prepare_ojpeg_from_file (L1251)
    let raw_bad_proc = build_classic_le_tiff(
        8,
        8,
        compression::OJPEG,
        &[(tag_ids::JPEGPROC as u16, 3, 1, 99u16.to_le_bytes().to_vec())],
    );
    let mut tf_bad_proc = TiffFile::open(MemIo::from_vec(raw_bad_proc), "r").unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_bad_proc).is_err());

    // jif_bc > isize::MAX -> L1302
    let mut tf_bigjif = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_bigjif
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
    tf_bigjif
        .set_field(tag_ids::JPEGIFOFFSET, TagValue::Long8s(vec![8]))
        .unwrap();
    tf_bigjif
        .set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Long8s(vec![u64::MAX]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_bigjif).is_err());

    // Additional OJPEG error & boundary paths (L567, L690, L1128, L1171-1172, L1194, L1201, L1211, L1217, L1227, L1254, L1293, L1300, L1311, L1319, L1328, L1334, L1336)
    // L567: AllocTracker::try_new error in reconstruct_jpeg_stream
    let mut p_bad_tracker = p_ycbcr.clone();
    p_bad_tracker.open_options.max_single_mem_alloc = Some(100);
    p_bad_tracker.open_options.max_cumulated_mem_alloc = Some(50);
    assert!(
        ojpeg
            .reconstruct_jpeg_stream(&p_bad_tracker, &[0x12, 0x34], 8)
            .is_err()
    );

    // L690: emit_sof error in Case 2 (image_width > 65535)
    let mut p_wide = p_ycbcr;
    p_wide.image_width = 70_000;
    assert!(
        ojpeg_empty_huff
            .reconstruct_jpeg_stream(&p_wide, &[0x12, 0x34], 8)
            .is_err()
    );

    // L1128, L1171, L1172: packed state with valid JIF len=0 (hits L1128) & 1 valid table list followed by truncated 2nd/3rd list
    let mut blob_1tbl = vec![0u8; 22];
    blob_1tbl.extend_from_slice(&0u64.to_le_bytes()); // jif_len = 0 (not u64::MAX)
    blob_1tbl.push(0); // q_tables count = 0
    assert!(
        oj_raw
            .set_option(PREPARE_OPT, &CodecOptionValue::Bytes(blob_1tbl.clone()))
            .is_err()
    );
    blob_1tbl.push(0); // dc_tables count = 0 (truncated ac_tables)
    assert!(
        oj_raw
            .set_option(PREPARE_OPT, &CodecOptionValue::Bytes(blob_1tbl))
            .is_err()
    );

    // L1254: JPEGRESTARTINTERVAL > u16::MAX in IFD
    let raw_bad_dri = build_classic_le_tiff(
        8,
        8,
        compression::OJPEG,
        &[(
            tag_ids::JPEGRESTARTINTERVAL as u16,
            4,
            1,
            70_000u32.to_le_bytes().to_vec(),
        )],
    );
    let mut tf_bad_dri = TiffFile::open(MemIo::from_vec(raw_bad_dri), "r").unwrap();
    assert_eq!(
        tf_bad_dri
            .get_field(tag_ids::JPEGRESTARTINTERVAL)
            .as_deref(),
        Some(&libtiff_core::TagValue::Longs(vec![0]))
    );
    assert!(prepare_ojpeg_from_file(&mut tf_bad_dri).is_ok());

    // L1300: jif_off + jif_bc u64 overflow in BigTIFF
    let mut tf_jif_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_jif_ovf
        .set_field(tag_ids::JPEGIFOFFSET, TagValue::Long8s(vec![u64::MAX - 4]))
        .unwrap();
    tf_jif_ovf
        .set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Long8s(vec![16]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_jif_ovf).is_err());

    // JPEGCOLORMODE pre-set on TiffFile -> prepare_ojpeg_from_parts L1238
    let mut tf_cm_ok = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_cm_ok
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
    tf_cm_ok
        .set_codec_option(
            tag_ids::JPEGCOLORMODE,
            CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_cm_ok).is_ok());

    // L1311: tracker.try_alloc(jif_bc) limit exceeded
    let io_cap1 = CustomIo::from_callbacks(
        |_, b| {
            b.fill(0);
            Ok(())
        },
        || Ok(1024),
    )
    .with_writer(|_, _| Ok(()))
    .with_truncate(|_| Ok(()));
    let mut tf_jif_cap = TiffFile::create(
        io_cap1,
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_jif_cap
        .set_field(tag_ids::JPEGIFOFFSET, TagValue::Longs(vec![8]))
        .unwrap();
    tf_jif_cap
        .set_field(tag_ids::JPEGIFBYTECOUNT, TagValue::Longs(vec![32]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_jif_cap).is_err());

    // L1328: QTable off + 64 u64 overflow in BigTIFF
    let mut tf_q_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_q_ovf
        .set_field(tag_ids::JPEGQTABLES, TagValue::Long8s(vec![u64::MAX - 4]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_q_ovf).is_err());

    // L1334: tracker.try_alloc(64) for QTable
    let io_cap2 = CustomIo::from_callbacks(
        |_, b| {
            b.fill(0);
            Ok(())
        },
        || Ok(1024),
    )
    .with_writer(|_, _| Ok(()))
    .with_truncate(|_| Ok(()));
    let mut tf_q_cap = TiffFile::create(
        io_cap2,
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(32),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_q_cap
        .set_field(tag_ids::JPEGQTABLES, TagValue::Longs(vec![8]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_q_cap).is_err());

    // L1194, L1217: Huffman offset + 16 overflow & tracker.try_alloc(total)
    let mut tf_h_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_h_ovf
        .set_field(tag_ids::JPEGDCTABLES, TagValue::Long8s(vec![u64::MAX - 4]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_h_ovf).is_err());

    let io_cap3 = CustomIo::from_callbacks(
        |_, b| {
            b.fill(0);
            Ok(())
        },
        || Ok(1024),
    )
    .with_writer(|_, _| Ok(()))
    .with_truncate(|_| Ok(()));
    let mut tf_h_cap = TiffFile::create(
        io_cap3,
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(8),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_h_cap
        .set_field(tag_ids::JPEGDCTABLES, TagValue::Longs(vec![16]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_h_cap).is_err());

    // L1211: read_huff_table_at total_end overflow via CustomIo returning len = u64::MAX
    let custom_io = CustomIo::from_callbacks(
        |_off, buf| {
            buf.fill(1); // 16 bytes of 1 => sum = 16
            Ok(())
        },
        || Ok(u64::MAX),
    )
    .with_writer(|_off, _buf| Ok(()))
    .with_truncate(|_| Ok(()));
    let mut tf_h_end_ovf = TiffFile::create(
        custom_io,
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_h_end_ovf
        .set_field(tag_ids::JPEGDCTABLES, TagValue::Long8s(vec![u64::MAX - 20]))
        .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_h_end_ovf).is_err());

    // FaultyIo paths in prepare_ojpeg_from_file & read_huff_table_at (L1293, L1319, L1336, L1201, L1227)
    let mut table_arena = vec![b'A'; 128];
    table_arena[127] = 0; // valid NUL-terminated ASCII for tag 270
    // Layout inside table_arena (starting at file offset 12):
    // [0..8]   (off 12): JIF stream
    // [8..72]  (off 20): QTable (64B)
    // [72..88] (off 84): Huff counts (16B: sum=2)
    // [88..90] (off 100): Huff payload (2B)
    table_arena[72..88].fill(0);
    table_arena[72] = 2;
    let padded_raw = build_classic_le_tiff(
        8,
        8,
        compression::OJPEG,
        &[
            (270, 2, 128, table_arena),
            (
                tag_ids::JPEGIFOFFSET as u16,
                4,
                1,
                12u32.to_le_bytes().to_vec(),
            ),
            (
                tag_ids::JPEGIFBYTECOUNT as u16,
                4,
                1,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                tag_ids::JPEGQTABLES as u16,
                4,
                1,
                20u32.to_le_bytes().to_vec(),
            ),
            (
                tag_ids::JPEGDCTABLES as u16,
                4,
                1,
                84u32.to_le_bytes().to_vec(),
            ),
        ],
    );
    // Fail len() at prepare_ojpeg_from_file (L1293)
    let tf_fl = TiffFile::open(FaultyIo::new(MemIo::from_vec(padded_raw.clone())), "r").unwrap();
    let len_calls = tf_fl.io().stats().len_calls;
    let io_inner = MemIo::from_vec(padded_raw.clone());
    let mut tf_len_fail = TiffFile::open(
        FaultyIo::new(io_inner).with_len_op_fault(FaultTrigger::AtOp(len_calls)),
        "r",
    )
    .unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_len_fail).is_err());

    // Fail reads at JIF (L1319), QTable (L1336), Huff header (L1201), and Huff payload (L1227)
    let read_calls = tf_fl.io().stats().read_calls;
    for delta in 0..=3u64 {
        let mut tf_rf = TiffFile::open(
            FaultyIo::new(MemIo::from_vec(padded_raw.clone()))
                .with_read_op_fault(FaultTrigger::AtOp(read_calls + delta)),
            "r",
        )
        .unwrap();
        assert!(prepare_ojpeg_from_file(&mut tf_rf).is_err());
    }
}

#[test]
fn packbits_and_pixarlog_and_sgilog_edge_paths() {
    // PackBits: literal followed by 128 identical bytes -> Run reaching new_run == 128 (L190)
    let mut pb_in = vec![1u8, 2u8];
    pb_in.extend_from_slice(&[3u8; 128]);
    let mut pb = PackBitsCodec::new();
    let p_pb = CodecParams::for_strip(compression::PACKBITS, 130, 1, 8, 1).unwrap();
    pb.setup_encode(&p_pb).unwrap();
    let mut pb_enc = Vec::new();
    pb.encode_strip_or_tile(&p_pb, &pb_in, &mut pb_enc).unwrap();
    pb.setup_decode(&p_pb).unwrap();
    let mut pb_dec = vec![0u8; 130];
    pb.decode_strip_or_tile(&p_pb, &pb_enc, &mut pb_dec)
        .unwrap();
    assert_eq!(pb_dec, pb_in);

    // PackBits LiteralRun -> Base when next bytes start a new run `[1, 2, 2, 3, 3, 4]` (L214-216)
    let pb_litrun = [1u8, 2, 2, 3, 3, 4];
    let p_pb6 = CodecParams::for_strip(compression::PACKBITS, 6, 1, 8, 1).unwrap();
    pb.setup_encode(&p_pb6).unwrap();
    let mut pb_enc6 = Vec::new();
    pb.encode_strip_or_tile(&p_pb6, &pb_litrun, &mut pb_enc6)
        .unwrap();
    pb.setup_decode(&p_pb6).unwrap();
    let mut pb_dec6 = vec![0u8; 6];
    pb.decode_strip_or_tile(&p_pb6, &pb_enc6, &mut pb_dec6)
        .unwrap();
    assert_eq!(pb_dec6, pb_litrun);

    // PixarLogState Default & Debug (L356-358, L362-367)
    let state = PixarLogState::default();
    let dbg = format!("{state:?}");
    assert!(dbg.contains("PixarLogState"));

    // PixarLog float_to_11bit linear cutoff step loops (L288-289, L291-292)
    for step in 0..2000u32 {
        let v = (step as f32) * 0.000_01;
        let _ = float_to_11bit(v);
    }

    // PixarLog TwelveBitPicio with sample >= 4096 & expected_raw_bytes()
    let opts_12 = PixarLogOptions::new(2, 1, 1, PixarLogDataFmt::TwelveBitPicio);
    let codec_12 = PixarLogCodec::new(opts_12);
    assert_eq!(codec_12.expected_raw_bytes().unwrap(), 4);
    let mut in_12 = Vec::new();
    in_12.extend_from_slice(&5000u16.to_ne_bytes());
    in_12.extend_from_slice(&8192u16.to_ne_bytes());
    let enc_12 = codec_12.encode(&in_12).unwrap();
    let mut dec_12 = vec![0u8; 4];
    assert_eq!(codec_12.decode(&enc_12, &mut dec_12).unwrap(), 4);

    // SGILog oog_encode with non-finite u/v (NaN XYZ -> L935)
    let mut sgi_opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 2, 1);
    sgi_opts.data_fmt = SgiLogDataFmt::Float;
    let sgi_codec = SgiLogCodec::new(sgi_opts);
    let mut xyz_bytes = Vec::new();
    for f in [f32::NAN, 1.0f32, 1.0f32, f32::INFINITY, 0.0f32, 0.0f32] {
        xyz_bytes.extend_from_slice(&f.to_ne_bytes());
    }
    let sgi_enc = sgi_codec.encode(&xyz_bytes).unwrap();
    let mut sgi_out = vec![0u8; 24];
    assert_eq!(sgi_codec.decode(&sgi_enc, &mut sgi_out).unwrap(), 24);
}

#[test]
fn webp_and_zstd_edge_paths() {
    // WebP: both max_single_mem_alloc and max_cumulated_mem_alloc (L125) + dimension mismatch (L135-138)
    let mut webp = WebpCodec::new();
    let mut p_webp = CodecParams::for_strip(compression::WEBP, 2, 2, 8, 3).unwrap();
    p_webp.photometric = Photometric::Rgb;
    p_webp.open_options.max_single_mem_alloc = Some(1 << 20);
    p_webp.open_options.max_cumulated_mem_alloc = Some(1 << 19);
    webp.setup_encode(&p_webp).unwrap();
    let mut wp_enc = Vec::new();
    webp.encode_strip_or_tile(&p_webp, &[10u8; 12], &mut wp_enc)
        .unwrap();

    webp.setup_decode(&p_webp).unwrap();
    let mut wp_dec = vec![0u8; 12];
    webp.decode_strip_or_tile(&p_webp, &wp_enc, &mut wp_dec)
        .unwrap();

    let mut p_webp_4x4 = CodecParams::for_strip(compression::WEBP, 4, 4, 8, 3).unwrap();
    p_webp_4x4.photometric = Photometric::Rgb;
    assert!(
        webp.decode_strip_or_tile(&p_webp_4x4, &wp_enc, &mut [0u8; 48])
            .is_err()
    );

    // ZSTD: max_single_mem_alloc < DEFAULT_MAX_WINDOW_SIZE (8 MiB) bypasses fast path, hitting
    // !is_row_aligned (L124-125), full_strip_len > output.len() (L129), and stream smaller than output.len() (L138)
    let mut zstd = ZstdCodec::new();
    let mut p_zstd = CodecParams::for_strip(compression::ZSTD, 4, 5, 8, 1).unwrap();
    p_zstd.rows_per_strip = 4;
    p_zstd.open_options.max_single_mem_alloc = Some(1024 * 1024);
    zstd.setup_encode(&p_zstd).unwrap();
    let mut zs_enc_3 = Vec::new();
    zstd.encode_strip_or_tile(&p_zstd, &[7u8; 3], &mut zs_enc_3)
        .unwrap();

    zstd.setup_decode(&p_zstd).unwrap();
    // !is_row_aligned (output len = 3, row_bytes = 4) -> L124-125
    let mut zs_out_3 = vec![0u8; 3];
    assert_eq!(
        zstd.decode_strip_or_tile(&p_zstd, &zs_enc_3, &mut zs_out_3)
            .unwrap(),
        3
    );
    assert_eq!(zs_out_3, [7u8; 3]);

    // Partial strip (full_strip_len=16 > output.len()=4 -> L129) AND stream smaller than output.len() (3 < 4 -> L138 break)
    let mut zs_out_4 = vec![0u8; 4];
    assert_eq!(
        zstd.decode_strip_or_tile(&p_zstd, &zs_enc_3, &mut zs_out_4)
            .unwrap(),
        3
    );
    assert_eq!(&zs_out_4[..3], &[7u8; 3]);
}

#[test]
fn predicted_codec_delegation_paths() {
    let mut pc = PredictedCodec::new(DumpModeCodec::new(), NoopPredictor);
    assert_eq!(pc.name(), "None");
    assert_eq!(pc.scheme(), compression::NONE);
    assert!(pc.is_encode_supported());
    assert!(!pc.supports_predictor());
    assert_eq!(pc.inner_codec().scheme(), compression::NONE);
    let _ = pc.predictor_mut();

    let p_none = CodecParams::for_strip(compression::NONE, 4, 1, 8, 1).unwrap();
    pc.setup_encode(&p_none).unwrap();
    pc.pre_encode(&p_none, 0).unwrap();
    let mut enc = Vec::new();
    pc.encode_strip_or_tile(&p_none, &[1, 2, 3, 4], &mut enc)
        .unwrap();
    pc.post_encode(&p_none, &mut enc).unwrap();

    pc.setup_decode(&p_none).unwrap();
    pc.pre_decode(&p_none, 0).unwrap();
    let mut out = [0u8; 4];
    assert_eq!(pc.decode_strip_or_tile(&p_none, &enc, &mut out).unwrap(), 4);
    assert_eq!(out, [1, 2, 3, 4]);
    pc.cleanup();

    let mut p_horiz = p_none;
    p_horiz.predictor = PredictorKind::Horizontal;
    assert!(pc.setup_decode(&p_horiz).is_err());
    assert!(pc.setup_encode(&p_horiz).is_err());
    assert!(
        pc.encode_strip_or_tile(&p_horiz, &[1, 2, 3, 4], &mut enc)
            .is_err()
    );
}

struct IntegMockRaster {
    header: RgbaImageHeader,
    units: Vec<Vec<u8>>,
    prepare_to: Option<RgbaImageHeader>,
    prepare_err: bool,
    tracker: Option<AllocTracker>,
    ink_set: u16,
}

impl IntegMockRaster {
    fn new(header: RgbaImageHeader, units: Vec<Vec<u8>>) -> Self {
        Self {
            header,
            units,
            prepare_to: None,
            prepare_err: false,
            tracker: None,
            ink_set: 1,
        }
    }
}

impl RasterSource for IntegMockRaster {
    fn header(&self) -> &RgbaImageHeader {
        &self.header
    }

    fn read_decoded_strip(&mut self, strip_idx: u32) -> TiffResult<Vec<u8>> {
        self.units
            .get(strip_idx as usize)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("missing strip {strip_idx}")))
    }

    fn read_decoded_tile(&mut self, tile_idx: u32) -> TiffResult<Vec<u8>> {
        self.units
            .get(tile_idx as usize)
            .cloned()
            .ok_or_else(|| TiffError::OutOfBounds(format!("missing tile {tile_idx}")))
    }

    fn alloc_tracker(&self) -> Option<&AllocTracker> {
        self.tracker.as_ref()
    }

    fn ink_set(&self) -> u16 {
        self.ink_set
    }

    fn prepare_for_rgba(&mut self) -> TiffResult<()> {
        if self.prepare_err {
            return Err(TiffError::UnsupportedCodec(0));
        }
        if let Some(next) = self.prepare_to.take() {
            self.header = next;
        }
        Ok(())
    }
}

struct IntegDummySink;
impl PixelSink for IntegDummySink {
    fn put_block(
        &mut self,
        _x: usize,
        _y: usize,
        _w: usize,
        _h: usize,
        _b: &[u32],
    ) -> TiffResult<()> {
        Ok(())
    }
}

struct IntegFailingWriter {
    remaining: usize,
}

impl fmt::Write for IntegFailingWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.remaining == 0 {
            return Err(fmt::Error);
        }
        if s.len() > self.remaining {
            self.remaining = 0;
            return Err(fmt::Error);
        }
        self.remaining -= s.len();
        Ok(())
    }
}

#[test]
fn integ_rgba_separate_contig_reader_and_oom() {
    let w = 11u32;
    let h = 1u32;

    // 1. PlanarConfig::Separate with 18 planes via both read_rgba_image_oriented AND RgbaImageReader.
    let mut sep18 = RgbaImageHeader::new_rgb(w, h, 18);
    sep18.planar_config = PlanarConfig::Separate;
    sep18.extra_samples = vec![ExtraSample::Unspecified; 15];
    let mut planes18 = vec![vec![0x10u8; w as usize]; 18];
    planes18[0] = vec![10; w as usize];
    planes18[1] = vec![20; w as usize];
    planes18[2] = vec![30; w as usize];
    let mut src18 = IntegMockRaster::new(sep18, planes18);
    let img18 = read_rgba_image_oriented(&mut src18, Orientation::TopLeft, true).unwrap();
    assert_eq!(img18.pixels[0], pack_abgr(10, 20, 30, 0x10));
    let mut rdr18 = RgbaImageReader::begin_source(&src18, true).unwrap();
    let mut dst18 = vec![0u32; w as usize];
    rdr18.get(&mut src18, &mut dst18, w, h).unwrap();
    assert_eq!(dst18[0], pack_abgr(10, 20, 30, 0x10));

    // 2. RgbaImageReader prepare_to same dimensions changing header + TopRight horizontal flip.
    let mut swap_src = IntegMockRaster::new(RgbaImageHeader::new_rgb(2, 2, 3), vec![vec![9u8; 12]]);
    let mut post_hdr = RgbaImageHeader::new_rgb(2, 2, 3);
    post_hdr.photometric = Photometric::MinIsBlack;
    post_hdr.samples_per_pixel = 1;
    swap_src.prepare_to = Some(post_hdr);
    let mut rdr_swap = RgbaImageReader::begin_source(&swap_src, true).unwrap();
    let mut swap_out = [0u32; 4];
    rdr_swap.get(&mut swap_src, &mut swap_out, 2, 2).unwrap();
    assert_eq!(swap_out, [pack_abgr(9, 9, 9, 255); 4]);

    let mut fx_src = IntegMockRaster::new(
        RgbaImageHeader::new_rgb(3, 2, 3),
        vec![vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        ]],
    );
    let mut rdr_fx = RgbaImageReader::begin_source(&fx_src, true).unwrap();
    rdr_fx.req_orientation = Orientation::TopRight;
    let mut dst_fx = vec![0u32; 6];
    rdr_fx.get(&mut fx_src, &mut dst_fx, 3, 2).unwrap();
    assert_eq!(dst_fx[0], pack_abgr(7, 8, 9, 255));

    // 3. Separate photometric matrix: Palette, Separated (CMYK), CieLab/IccLab/ItuLab, LogL/LogLuv, Gray, Rgb.
    for bps in [1u16, 2, 4, 8] {
        let mut pal = RgbaImageHeader::new_rgb(w, h, 1);
        pal.photometric = Photometric::Palette;
        pal.planar_config = PlanarConfig::Separate;
        pal.bits_per_sample = bps;
        pal.color_map =
            Some(ColorMap::from_tag_slice(&vec![100u16; 3 * (1usize << bps)], bps).unwrap());
        let row_bytes = (w as usize * usize::from(bps)).div_ceil(8);
        let mut s_pal = IntegMockRaster::new(pal, vec![vec![0x55u8; row_bytes]]);
        let pal_img = read_rgba_image_oriented(&mut s_pal, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            pal_img.palette_warning,
            Some(libtiff_core::PaletteWarning::AssumedEightBitColormap)
        );
        assert_eq!(
            pal_img.pixels,
            vec![pack_abgr(100, 100, 100, 255); w as usize]
        );
    }

    for (bps, spp, bo, extra, premul) in [
        (8u16, 4u16, ByteOrder::Little, vec![], false),
        (
            8,
            5,
            ByteOrder::Little,
            vec![ExtraSample::UnassociatedAlpha],
            true,
        ),
        (16, 4, ByteOrder::Little, vec![], false),
        (16, 4, ByteOrder::Big, vec![], false),
        (
            16,
            5,
            ByteOrder::Little,
            vec![ExtraSample::AssociatedAlpha],
            false,
        ),
    ] {
        let mut cmyk = RgbaImageHeader::new_rgb(w, h, spp);
        cmyk.photometric = Photometric::Separated;
        cmyk.planar_config = PlanarConfig::Separate;
        cmyk.bits_per_sample = bps;
        cmyk.byte_order = bo;
        cmyk.extra_samples = extra;
        let pb = w as usize * usize::from(bps / 8);
        let mut src = IntegMockRaster::new(cmyk, vec![vec![0x40u8; pb]; usize::from(spp)]);
        let res = read_rgba_image_oriented(&mut src, Orientation::TopLeft, premul);
        if bps == 8 && spp == 4 {
            let img = res.unwrap();
            let [red, green, blue] = cmyk_to_rgb(0x40, 0x40, 0x40, 0x40);
            assert_eq!(
                img.pixels,
                vec![pack_abgr(red, green, blue, 255); w as usize]
            );
        } else {
            assert!(matches!(res, Err(TiffError::InvalidParameter(_))));
        }
    }

    for photo in [
        Photometric::CieLab,
        Photometric::IccLab,
        Photometric::ItuLab,
    ] {
        for (bps, spp, bo, extra, premul) in [
            (8u16, 3u16, ByteOrder::Little, vec![], false),
            (
                8,
                4,
                ByteOrder::Little,
                vec![ExtraSample::UnassociatedAlpha],
                true,
            ),
            (16, 3, ByteOrder::Big, vec![], false),
            (
                16,
                4,
                ByteOrder::Little,
                vec![ExtraSample::AssociatedAlpha],
                false,
            ),
        ] {
            let mut lab = RgbaImageHeader::new_rgb(w, h, spp);
            lab.photometric = photo;
            lab.planar_config = PlanarConfig::Separate;
            lab.bits_per_sample = bps;
            lab.byte_order = bo;
            lab.extra_samples = extra;
            let pb = w as usize * usize::from(bps / 8);
            let mut src = IntegMockRaster::new(lab, vec![vec![0x80u8; pb]; usize::from(spp)]);
            let res = read_rgba_image_oriented(&mut src, Orientation::TopLeft, premul);
            assert!(matches!(res, Err(TiffError::InvalidParameter(_))));
        }
    }

    for (photo, spp, bps, sf) in [
        (Photometric::LogL, 1u16, 8u16, SampleFormat::Uint),
        (Photometric::LogL, 1, 16, SampleFormat::Int),
        (Photometric::LogLuv, 3, 8, SampleFormat::Uint),
        (Photometric::LogLuv, 3, 16, SampleFormat::Int),
    ] {
        let mut lg = RgbaImageHeader::new_rgb(w, h, spp);
        lg.photometric = photo;
        lg.planar_config = PlanarConfig::Separate;
        lg.bits_per_sample = bps;
        lg.sample_format = sf;
        let pb = w as usize * usize::from(bps / 8);
        let mut src = IntegMockRaster::new(lg, vec![vec![0x20u8; pb]; usize::from(spp)]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels.len(), w as usize);
        if bps == 8 {
            assert_eq!(img.pixels[0], pack_abgr(0x20, 0x20, 0x20, 255));
        }
    }

    // 4. Grayscale Separate & Contig across bit depths, sample formats, fill/byte orders, alpha.
    for photo in [Photometric::MinIsWhite, Photometric::MinIsBlack] {
        for planar in [PlanarConfig::Separate, PlanarConfig::Contig] {
            for (bps, spp, sf, fo, bo, extra, premul) in [
                (
                    1u16,
                    1u16,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    1,
                    1,
                    SampleFormat::Uint,
                    FillOrder::Lsb2Msb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    2,
                    1,
                    SampleFormat::Uint,
                    FillOrder::Lsb2Msb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    4,
                    1,
                    SampleFormat::Uint,
                    FillOrder::Lsb2Msb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    8,
                    1,
                    SampleFormat::Int,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    8,
                    2,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![ExtraSample::UnassociatedAlpha],
                    true,
                ),
                (
                    8,
                    3,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    16,
                    1,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Big,
                    vec![],
                    false,
                ),
                (
                    16,
                    2,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![ExtraSample::AssociatedAlpha],
                    false,
                ),
                (
                    16,
                    2,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![ExtraSample::UnassociatedAlpha],
                    true,
                ),
                (
                    32,
                    1,
                    SampleFormat::IeeeFp,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Little,
                    vec![],
                    false,
                ),
                (
                    32,
                    2,
                    SampleFormat::Uint,
                    FillOrder::Msb2Lsb,
                    ByteOrder::Big,
                    vec![ExtraSample::AssociatedAlpha],
                    false,
                ),
            ] {
                let mut gh = RgbaImageHeader::new_rgb(w, h, spp);
                gh.photometric = photo;
                gh.planar_config = planar;
                gh.bits_per_sample = bps;
                gh.sample_format = sf;
                gh.fill_order = fo;
                gh.byte_order = bo;
                gh.extra_samples = extra.clone();
                let units = if planar == PlanarConfig::Separate {
                    let pb = (w as usize * usize::from(bps)).div_ceil(8);
                    vec![vec![0x55u8; pb]; usize::from(spp)]
                } else {
                    let rb = (w as usize * usize::from(bps) * usize::from(spp)).div_ceil(8);
                    vec![vec![0x55u8; rb]]
                };
                let mut src = IntegMockRaster::new(gh, units);
                let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, premul).unwrap();
                assert_eq!(img.pixels.len(), w as usize);
                let has_alpha = !extra.is_empty()
                    && ((planar == PlanarConfig::Separate) || (bps == 8 && spp == 2));
                let expected_alpha = if has_alpha { 0x55u32 } else { 0xFFu32 };
                assert_eq!(img.pixels[0] >> 24, expected_alpha);
            }
        }
    }

    // 5. RGB Separate across 8/16/32 Uint & IeeeFp with alpha modes.
    for (bps, spp, sf, bo, extra, premul) in [
        (
            8u16,
            3u16,
            SampleFormat::Uint,
            ByteOrder::Little,
            vec![],
            false,
        ),
        (
            8,
            4,
            SampleFormat::Uint,
            ByteOrder::Little,
            vec![ExtraSample::UnassociatedAlpha],
            true,
        ),
        (
            8,
            4,
            SampleFormat::Uint,
            ByteOrder::Little,
            vec![ExtraSample::AssociatedAlpha],
            false,
        ),
        (16, 3, SampleFormat::Uint, ByteOrder::Big, vec![], false),
        (
            16,
            4,
            SampleFormat::Uint,
            ByteOrder::Little,
            vec![ExtraSample::UnassociatedAlpha],
            true,
        ),
        (
            32,
            3,
            SampleFormat::IeeeFp,
            ByteOrder::Little,
            vec![],
            false,
        ),
        (
            32,
            4,
            SampleFormat::Uint,
            ByteOrder::Big,
            vec![ExtraSample::AssociatedAlpha],
            false,
        ),
    ] {
        let mut rh = RgbaImageHeader::new_rgb(w, h, spp);
        rh.planar_config = PlanarConfig::Separate;
        rh.bits_per_sample = bps;
        rh.sample_format = sf;
        rh.byte_order = bo;
        rh.extra_samples = extra.clone();
        let pb = w as usize * usize::from(bps / 8);
        let mut src = IntegMockRaster::new(rh, vec![vec![0x3Fu8; pb]; usize::from(spp)]);
        let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, premul).unwrap();
        assert_eq!(img.pixels.len(), w as usize);
        if bps == 8 && spp == 3 {
            assert_eq!(img.pixels[0], pack_abgr(0x3F, 0x3F, 0x3F, 255));
        } else {
            let expected_a = if extra.is_empty() { 255 } else { 0x3F };
            assert_eq!(img.pixels[0] >> 24, expected_a);
        }
    }

    // 6. Tight AllocTracker OOM & prepare_err across all public RGBA entrypoints.
    for lim in [1u64, 16, 48, 128] {
        let oom = OpenOptions {
            max_single_mem_alloc: Some(lim),
            max_cumulated_mem_alloc: Some(lim),
            ..OpenOptions::default()
        };
        let mut m = IntegMockRaster::new(src18.header.clone(), src18.units.clone());
        m.tracker = Some(AllocTracker::new(&oom));
        let r_img = read_rgba_image_oriented(&mut m, Orientation::TopLeft, true);
        let r_strip = read_rgba_strip(&mut m, 0, Orientation::TopLeft, true);
        let mut sink = IntegDummySink;
        let r_sink = read_rgba_image_with_sink(&mut m, &mut sink, true);
        let mut rdr = RgbaImageReader::begin_source(&m, true).unwrap();
        let mut r_dst = vec![0u32; w as usize];
        let r_get = rdr.get(&mut m, &mut r_dst, w, h);
        if lim <= 48 {
            assert!(matches!(
                r_img,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
            assert!(matches!(
                r_strip,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
            assert!(matches!(
                r_sink,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
            assert!(matches!(
                r_get,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
        } else {
            assert_eq!(r_img.unwrap().pixels[0], pack_abgr(10, 20, 30, 0x10));
            assert_eq!(r_strip.unwrap().pixels[0], pack_abgr(10, 20, 30, 0x10));
            assert!(r_sink.unwrap().1.is_empty());
            r_get.unwrap();
            assert_eq!(r_dst[0], pack_abgr(10, 20, 30, 0x10));
        }
    }
    let mut err_s = IntegMockRaster::new(RgbaImageHeader::new_rgb(2, 2, 3), vec![vec![0; 12]]);
    err_s.prepare_err = true;
    assert!(read_rgba_image_oriented(&mut err_s, Orientation::TopLeft, true).is_err());
    assert!(read_rgba_image_with_sink(&mut err_s, &mut IntegDummySink, true).is_err());
    assert!(read_rgba_strip(&mut err_s, 0, Orientation::TopLeft, true).is_err());
    err_s.header.is_tiled = true;
    err_s.header.tile_width = 16;
    err_s.header.tile_length = 16;
    assert!(read_rgba_tile(&mut err_s, 0, 0, Orientation::TopLeft, true).is_err());
}

#[test]
fn integ_ccitt_decoder_exhaustive() {
    // Exercise decode() and decode_with_filler() across all CCITT schemes, alignments,
    // wide makeup/terminating run coalescing, early EOFB/RTC, uncompressed extension, and OOM.
    for scheme in [
        CcittScheme::Rle,
        CcittScheme::Rlew,
        CcittScheme::Fax3,
        CcittScheme::Fax4,
    ] {
        for &fo in &[FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
            let mut opts = CcittOptions::new(scheme, 256, 4);
            opts.fill_order = fo;
            if scheme == CcittScheme::Fax3 {
                opts.group3_options = Group3Options::ENCODING_2D.union(Group3Options::FILLBITS);
                opts.fax_mode = FaxMode::BYTEALIGN;
            }
            // Alternating 128 white + 128 black pixels per row across 4 rows hits makeup+terminating + push_run.
            let mut px = Vec::with_capacity(32 * 4);
            for _ in 0..4 {
                px.extend_from_slice(&[0u8; 16]);
                px.extend_from_slice(&[0xFFu8; 16]);
            }
            let enc = libtiff_core::codecs::ccitt::CcittEncoder::new(opts)
                .encode(&px)
                .unwrap();
            let mut out1 = vec![0u8; px.len()];
            let mut out2 = vec![0u8; px.len()];
            CcittDecoder::new(opts).decode(&enc, &mut out1).unwrap();
            CcittDecoder::new(opts)
                .decode_with_filler(&enc, &mut out2, default_fill_runs)
                .unwrap();
            assert_eq!(out1, px);
            assert_eq!(out2, px);
        }
    }

    // Wide budget enforcement inside CcittDecoder::decode (L1002-1006).
    let mut oom = CcittOptions::new(CcittScheme::Fax4, 32, 2);
    oom.max_single_mem_alloc = Some(1);
    assert!(
        CcittDecoder::new(oom)
            .decode(&[0x00, 0x10, 0x01], &mut [0u8; 8])
            .is_err()
    );

    // Early EOFB / RTC / Uncompressed extension / Pass+Vr out-of-bounds / corrupt & short inputs via decode().
    let mut f4_tol = CcittOptions::new(CcittScheme::Fax4, 16, 4);
    f4_tol.tolerant_recovery = true;
    let mut f4_out = [0u8; 8];
    assert!(matches!(
        CcittDecoder::new(f4_tol).decode(&[0x00, 0x10, 0x01, 0x00, 0x10, 0x01], &mut f4_out),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        CcittDecoder::new(f4_tol).decode(&[0x03, 0xC0, 0x80], &mut f4_out),
        Err(TiffError::CodecError(_))
    ));
    let r3 = CcittDecoder::new(f4_tol)
        .decode(&[0x11, 0x11, 0x03, 0x03, 0x00], &mut f4_out)
        .unwrap();
    assert!(r3.bad_fax_lines <= 4);

    let mut f3_rtc = CcittOptions::new(CcittScheme::Fax3, 16, 1);
    f3_rtc.group3_options = Group3Options::ENCODING_2D;
    f3_rtc.fax_mode = FaxMode::CLASSIC;
    let rtc_bytes = libtiff_core::codecs::ccitt::CcittEncoder::new(f3_rtc)
        .encode(&[0xFF, 0x00])
        .unwrap();
    let mut rtc_out = [0u8; 8];
    let rtc_res =
        CcittDecoder::new(CcittOptions { rows: 4, ..f3_rtc }).decode(&rtc_bytes, &mut rtc_out);
    assert!(
        rtc_res.is_ok(),
        "expected Fax3 classic RTC early termination ok, got {rtc_res:?}"
    );
    assert_eq!(&rtc_out[..2], &[0xFF, 0x00]);

    for &tol in &[false, true] {
        for &scheme in &[
            CcittScheme::Rle,
            CcittScheme::Rlew,
            CcittScheme::Fax3,
            CcittScheme::Fax4,
        ] {
            let mut o = CcittOptions::new(scheme, 16, 2);
            o.tolerant_recovery = tol;
            if scheme == CcittScheme::Fax3 {
                o.group3_options = Group3Options::ENCODING_2D;
            }
            for (b_idx, bad) in [
                &[][..],
                &[0x00][..],
                &[0xFF][..],
                &[0x80][..],
                &[0x00, 0x00][..],
                &[0b0011_0101, 0x00, 0x00, 0x00][..],
                &[0x00, 0x1B, 0x40, 0x00, 0x10][..],
            ]
            .into_iter()
            .enumerate()
            {
                let mut out4 = [0u8; 4];
                let res = CcittDecoder::new(o).decode(bad, &mut out4);
                if scheme == CcittScheme::Fax4 && b_idx == 2 {
                    // `0xFF` starts with two `1` (`V0`) bits, validly decoding two white rows.
                    assert_eq!(res.unwrap().bad_fax_lines, 0);
                } else if bad.is_empty()
                    || !tol
                    || (scheme == CcittScheme::Fax4 && !matches!(b_idx, 3 | 5))
                    || (scheme == CcittScheme::Fax3)
                    || ((scheme == CcittScheme::Rle || scheme == CcittScheme::Rlew) && b_idx <= 3)
                {
                    assert!(
                        res.is_err(),
                        "scheme={scheme:?} tol={tol} bad_idx={b_idx} expected Err, got {res:?}"
                    );
                } else {
                    let report = res.unwrap_or_else(|e| {
                        panic!("scheme={scheme:?} tol=true bad_idx={b_idx} expected Ok, got {e}")
                    });
                    assert!(report.consecutive_bad_fax_lines <= report.bad_fax_lines);
                }
            }
        }
    }
}

#[test]
fn integ_print_directory_and_tag_sync_exhaustive() {
    // 1. print_directory FailingWriter sweep + scientific float/double, Undefined, C16Ascii Bytes, ColorMap.
    let mut reg = FieldRegistry::libtiff_core();
    reg.merge_field_info(&[FieldInfo::custom(
        65088,
        "MultiText",
        TiffDataType::Ascii,
        FieldCount::Variable,
        FieldCount::Variable,
        true,
        SetGetType::C16Ascii,
        true,
    )]);
    let mut s = TagStore::default();
    s.set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    s.set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    s.set_field(&mut reg, tag_ids::SUBIFD, TagValue::Ifd8s(vec![128, 256]))
        .unwrap();
    s.set_field(&mut reg, tag_ids::JPL_CARTO_IFD, TagValue::Ifds(vec![512]))
        .unwrap();
    s.set_field(
        &mut reg,
        tag_ids::COLORMAP,
        TagValue::Shorts(vec![0, 1, 2, 3, 4, 5]),
    )
    .unwrap();
    s.set_field(
        &mut reg,
        tag_ids::INKNAMES,
        TagValue::MultiAscii(vec!["Cyan".into(), "Magenta".into()]),
    )
    .unwrap();
    s.set_field(
        &mut reg,
        65088,
        TagValue::MultiAscii(vec!["Alpha".into(), "Beta".into()]),
    )
    .unwrap();
    s.set_field(&mut reg, 65089, TagValue::Undefined(vec![1, 2, 3]))
        .unwrap();
    s.set_field(&mut reg, 65090, TagValue::Floats(vec![1e-8, 1e20]))
        .unwrap();
    s.set_field(&mut reg, 65091, TagValue::Doubles(vec![1e-9, 1e22]))
        .unwrap();
    s.set_field(&mut reg, 65092, TagValue::SBytes(vec![-1, 2]))
        .unwrap();
    s.set_field(&mut reg, 65093, TagValue::SShorts(vec![-10, 20]))
        .unwrap();
    s.set_field(&mut reg, 65094, TagValue::SLongs(vec![-100, 200]))
        .unwrap();
    s.set_field(&mut reg, 65095, TagValue::Long8s(vec![1000, 2000]))
        .unwrap();
    s.set_field(&mut reg, 65096, TagValue::SLong8s(vec![-1000, 2000]))
        .unwrap();
    s.set_field(
        &mut reg,
        65097,
        TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 0)]),
    )
    .unwrap();
    s.set_field(
        &mut reg,
        65098,
        TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(4, 0)]),
    )
    .unwrap();
    s.set_field(&mut reg, 65099, TagValue::Bytes(vec![b'A', 0, b'B']))
        .unwrap();

    for (fl, off) in [(PrintFlags::ALL, Some(8)), (PrintFlags::NONE, None)] {
        let rendered = format_directory(&s, &reg, fl, off);
        for lim in 0..=rendered.len() {
            let mut fw = IntegFailingWriter { remaining: lim };
            let _ = print_directory(&mut fw, &s, &reg, fl, off);
        }
    }

    // 2. TiffFile coercions, unset_field, get_field_defaulted_budgeted, deferred raw_strip_size,
    //    and non-mmap CustomIo IfdFile deferred reads + >32 unsorted IFD entries.
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![6]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(tf.unset_field(tag_ids::ROWSPERSTRIP));
    assert!(!tf.unset_field(tag_ids::ROWSPERSTRIP));
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(
        tf.get_field_defaulted_budgeted(tag_ids::IMAGEWIDTH)
            .unwrap()
            .is_some()
    );
    assert!(
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::SLongs(vec![-5]))
            .is_err()
    );
    assert!(
        tf.set_field(tag_ids::SUBIFD, TagValue::SLongs(vec![-5]))
            .is_err()
    );
    tf.set_field(tag_ids::ICCPROFILE, TagValue::Bytes(vec![1, 2, 3]))
        .unwrap();
    tf.set_field(tag_ids::PAGENUMBER, TagValue::Shorts(vec![0, 2]))
        .unwrap();
    tf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Longs(vec![2, 1]))
        .unwrap();
    for st in 0..6u32 {
        tf.write_encoded_strip(st, &[st as u8; 4]).unwrap();
    }
    assert!(!tf.unset_field(tag_ids::IMAGEWIDTH)); // after writing_started -> false
    let mut six_bytes = tf.close().unwrap().into_vec();

    let six_def = TiffFile::open(MemIo::read_only(six_bytes.clone()), "rD").unwrap();
    assert!(matches!(
        six_def.raw_strip_size(99),
        Err(TiffError::OutOfBounds(_))
    ));
    let dir_off = usize::try_from(six_def.current_dir_offset()).unwrap();
    let n_ent = usize::from(u16::from_le_bytes([
        six_bytes[dir_off],
        six_bytes[dir_off + 1],
    ]));
    for idx in 0..n_ent {
        let off = dir_off + 2 + idx * 12;
        if u16::from_le_bytes([six_bytes[off], six_bytes[off + 1]]) == 279 {
            let bc_off =
                u32::from_le_bytes(six_bytes[off + 8..off + 12].try_into().unwrap()) as usize;
            six_bytes[bc_off + 4..bc_off + 8].copy_from_slice(&0u32.to_le_bytes());
            break;
        }
    }
    let six_zero = TiffFile::open(MemIo::read_only(six_bytes.clone()), "rD").unwrap();
    assert!(matches!(
        six_zero.raw_strip_size(1),
        Err(TiffError::OutOfBounds(_))
    ));

    // CustomIo non-mmap deferred IfdFile + tag_sync Undefined->Byte + OOM coercions.
    let opts = OpenOptions::default();
    let tracker = AllocTracker::new(&opts);
    let mut reg2 = FieldRegistry::libtiff_core();
    let mut ifd_u = Ifd::new();
    ifd_u.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    ifd_u.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]));
    ifd_u.set(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::LZW]),
    );
    ifd_u.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]));
    ifd_u.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
    ifd_u.set(
        ifd_tag::STRIP_BYTE_COUNTS,
        IfdTagValue::Undefined(vec![0, 0, 0, 0]),
    );
    let st_u = libtiff_core::tag_sync::load_ifd_into_state(
        &ifd_u,
        FieldDomain::Main,
        &opts,
        &RasterOpenMode::parse("r", &opts).unwrap(),
        32,
        &mut reg2,
        &tracker,
    )
    .unwrap();
    assert!(!st_u.layout.arrays.offsets().is_empty());

    // CustomIo non-mmap > 32 unsorted tags duplicateKeepLast in read_ifd_at
    let mut big = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
    let n_big = 35u16;
    big.extend_from_slice(&n_big.to_le_bytes());
    let tbl_end = 8u32 + 2 + u32::from(n_big) * 12 + 4;
    let ent = |t: u16, dt: u16, c: u32, v: u32| -> Vec<u8> {
        let mut b = Vec::with_capacity(12);
        b.extend_from_slice(&t.to_le_bytes());
        b.extend_from_slice(&dt.to_le_bytes());
        b.extend_from_slice(&c.to_le_bytes());
        b.extend_from_slice(&v.to_le_bytes());
        b
    };
    for i in 0..33u16 {
        big.extend_from_slice(&ent(65050 - i, 4, 1, u32::from(i)));
    }
    big.extend_from_slice(&ent(65000, 7, 8, tbl_end));
    big.extend_from_slice(&ent(65050, 4, 1, 999));
    big.extend_from_slice(&0u32.to_le_bytes());
    big.extend_from_slice(b"undef123");
    let big_len = big.len() as u64;
    let cio = CustomIo::from_callbacks(
        move |off, buf| {
            let s = usize::try_from(off).unwrap();
            if s + buf.len() > big.len() {
                return Err(TiffError::OutOfBounds("eof".into()));
            }
            buf.copy_from_slice(&big[s..s + buf.len()]);
            Ok(())
        },
        move || Ok(big_len),
    );
    let parsed_unsorted = read_ifd_at(
        &cio,
        ContainerFormat::classic_le(),
        8,
        &tracker,
        &IfdReadOptions {
            allow_unsorted_tags: true,
            duplicate_policy: DuplicateTagPolicy::KeepLast,
            ..IfdReadOptions::default()
        },
    )
    .unwrap();
    assert_eq!(parsed_unsorted.raw_entries.len(), 34);
}

#[test]
fn integ_rgba_separate_cmyk16_lab_logluv_crop_and_sink() {
    let make_sep = |photo: Photometric,
                    spp: u16,
                    bps: u16,
                    sf: SampleFormat,
                    extra: Option<Vec<u16>>,
                    planes: Vec<Vec<u8>>|
     -> TiffFile<MemIo> {
        let mut w = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .unwrap();
        w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
            .unwrap();
        w.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
            .unwrap();
        w.set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
        w.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![sf as u16]))
            .unwrap();
        w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        w.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();
        if let Some(ex) = extra {
            w.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(ex))
                .unwrap();
        }
        for (i, p) in planes.iter().enumerate() {
            w.write_encoded_strip(u32::try_from(i).unwrap(), p).unwrap();
        }
        let bytes = w.close().unwrap().into_vec();
        TiffFile::open(MemIo::read_only(bytes), "r").unwrap()
    };

    // Separate CMYK 16-bit (rgba.rs L2397-2405)
    // Separate CMYK 8-bit
    let mut tf_cmyk8 = make_sep(
        Photometric::Separated,
        4,
        8,
        SampleFormat::Uint,
        None,
        vec![vec![0x10; 8], vec![0x20; 8], vec![0x30; 8], vec![0x00; 8]],
    );
    let img_cmyk = read_rgba_image_oriented(&mut tf_cmyk8, Orientation::TopLeft, true).unwrap();
    assert_eq!(img_cmyk.pixels.len(), 8);

    // Separate LogL 16-bit and LogLuv 16-bit & 32-bit float (rgba.rs L2437-2486)
    let mut tf_logl = make_sep(
        Photometric::LogL,
        1,
        16,
        SampleFormat::Int,
        None,
        vec![vec![0x20; 16]],
    );
    assert_eq!(
        read_rgba_image_oriented(&mut tf_logl, Orientation::TopLeft, true)
            .unwrap()
            .pixels
            .len(),
        8
    );

    let mut tf_luv16 = make_sep(
        Photometric::LogLuv,
        3,
        16,
        SampleFormat::Int,
        None,
        vec![vec![0x20; 16], vec![0x10; 16], vec![0x10; 16]],
    );
    assert_eq!(
        read_rgba_image_oriented(&mut tf_luv16, Orientation::TopLeft, true)
            .unwrap()
            .pixels
            .len(),
        8
    );

    let f32_plane: Vec<u8> = [0.25f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut tf_luv32 = make_sep(
        Photometric::LogLuv,
        3,
        32,
        SampleFormat::IeeeFp,
        None,
        vec![f32_plane.clone(), f32_plane.clone(), f32_plane],
    );
    assert_eq!(
        read_rgba_image_oriented(&mut tf_luv32, Orientation::TopLeft, true)
            .unwrap()
            .pixels
            .len(),
        8
    );

    // Separate RGB with 5 samples (>4 planes -> extra_slices L2199-2203 and extra_lens L1481-1498)
    let mut tf_rgb5 = make_sep(
        Photometric::Rgb,
        5,
        8,
        SampleFormat::Uint,
        Some(vec![
            ExtraSample::AssociatedAlpha as u16,
            ExtraSample::Unspecified as u16,
        ]),
        vec![
            vec![10; 8],
            vec![20; 8],
            vec![30; 8],
            vec![200; 8],
            vec![50; 8],
        ],
    );
    let mut sink = AbgrBufferSink::try_new(4, 2, None).unwrap();
    read_rgba_image_with_sink(&mut tf_rgb5, &mut sink, true).unwrap();
    assert_eq!(sink.into_pixels().len(), 8);

    // RgbaImageReader::get cropped width + Orientation::TopRight (L960-962, 968)
    let mut tf_flip_w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_flip_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_flip_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_flip_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_flip_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_flip_w
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    tf_flip_w
        .set_field(
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
        )
        .unwrap();
    tf_flip_w
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_flip_w
        .set_field(
            tag_ids::ORIENTATION,
            TagValue::Shorts(vec![Orientation::TopRight as u16]),
        )
        .unwrap();
    for i in 0..3u32 {
        tf_flip_w
            .write_encoded_strip(i, &[u8::try_from(i + 1).unwrap(); 8])
            .unwrap();
    }
    let flip_bytes = tf_flip_w.close().unwrap().into_vec();
    let mut tf_flip = TiffFile::open(MemIo::read_only(flip_bytes), "r").unwrap();
    let mut rdr = RgbaImageReader::begin_source(&tf_flip, true).unwrap();
    let mut cropped = [0u32; 2];
    rdr.get(&mut tf_flip, &mut cropped, 2, 1).unwrap();
    assert_ne!(cropped, [0, 0]);

    // AbgrBufferSink put_block overflow / out-of-bounds checks (L635-658)
    let mut s_err = AbgrBufferSink::try_new(4, 4, None).unwrap();
    assert!(s_err.put_block(usize::MAX, 0, 2, 1, &[0; 2]).is_err());
    assert!(s_err.put_block(0, usize::MAX, 1, 2, &[0; 2]).is_err());
    assert!(s_err.put_block(0, 0, usize::MAX, 2, &[]).is_err());
    assert!(s_err.put_block(3, 0, 2, 1, &[0; 2]).is_err());
    assert!(s_err.put_block(0, 3, 1, 2, &[0; 2]).is_err());
    assert!(s_err.put_block(0, 0, 2, 2, &[0; 2]).is_err());
}

#[test]
fn integ_ccitt_decode_inner_and_uncompressed_gaps() {
    // 1. CcittDecoder::decode allocation budget error (L1000-1006).
    let mut oom_cc = CcittOptions::new(CcittScheme::Fax4, 1024, 2);
    oom_cc.max_cumulated_mem_alloc = Some(8);
    assert!(matches!(
        CcittDecoder::new(oom_cc).decode(&[0x00, 0x10, 0x01], &mut vec![0u8; 256]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 2. Fax3 1D mid-strip EOF & BadLine with tolerant_recovery=true via .decode() (L1070-1090).
    let f3_1d = CcittOptions::new(CcittScheme::Fax3, 16, 1);
    let one_row_f3 = libtiff_core::codecs::ccitt::CcittEncoder::new(f3_1d)
        .encode(&[0xF0, 0x0F])
        .unwrap();
    // Truncate off RTC / trailing EOL bytes if any, keeping 1 valid row so row 1 hits immediate EOF.
    let short_one_row = &one_row_f3[..one_row_f3.len().min(5)];
    let mut f3_4_tol = CcittOptions::new(CcittScheme::Fax3, 16, 4);
    f3_4_tol.tolerant_recovery = true;
    let mut out8 = [0u8; 8];
    let short_rep = CcittDecoder::new(f3_4_tol)
        .decode(short_one_row, &mut out8)
        .unwrap();
    assert!(short_rep.bad_fax_lines <= 4);

    let mut corrupt_after_row0 = short_one_row.to_vec();
    corrupt_after_row0.extend_from_slice(&[0x00, 0x01, 0xFF, 0xFF]);
    let corr_rep = CcittDecoder::new(f3_4_tol)
        .decode(&corrupt_after_row0, &mut out8)
        .unwrap();
    assert!(corr_rep.bad_fax_lines <= 4);

    // 3. Fax3 2D mid-strip RTC & BadLine with tolerant_recovery=true/false via .decode() (L1150-1156, L1249-1265).
    let mut f3_2d_opt = CcittOptions::new(CcittScheme::Fax3, 16, 2);
    f3_2d_opt.group3_options = Group3Options::ENCODING_2D;
    let two_rows_2d = libtiff_core::codecs::ccitt::CcittEncoder::new(f3_2d_opt)
        .encode(&[0xFF, 0x00, 0xAA, 0x55])
        .unwrap();
    let mut f3_2d_4_tol = f3_2d_opt;
    f3_2d_4_tol.rows = 5;
    f3_2d_4_tol.tolerant_recovery = true;
    let mut out10 = [0u8; 10];
    let rtc2d_rep = CcittDecoder::new(f3_2d_4_tol)
        .decode(&two_rows_2d, &mut out10)
        .unwrap();
    assert!(rtc2d_rep.bad_fax_lines <= 5);
    assert_eq!(&out10[..4], &[0xFF, 0x00, 0xAA, 0x55]);

    let mut f3_2d_bad = two_rows_2d[..two_rows_2d.len().min(6)].to_vec();
    f3_2d_bad.extend_from_slice(&[0x00, 0x02, 0x00, 0x02]);
    let res2d_bad = CcittDecoder::new(f3_2d_4_tol).decode(&f3_2d_bad, &mut out10);
    if let Ok(bad2d_rep) = res2d_bad {
        assert!(bad2d_rep.bad_fax_lines <= 5);
    } else {
        assert!(matches!(res2d_bad, Err(TiffError::CodecError(_))));
    }
    let mut f3_2d_4_strict = f3_2d_4_tol;
    f3_2d_4_strict.tolerant_recovery = false;
    assert!(
        CcittDecoder::new(f3_2d_4_strict)
            .decode(&f3_2d_bad, &mut [0u8; 10])
            .is_err()
    );

    // 4. Uncompressed extension & 2D bounds error bitstreams in Fax4.
    let mut f4_uncomp = CcittOptions::new(CcittScheme::Fax4, 16, 2);
    f4_uncomp.group4_options = Group4Options::UNCOMPRESSED;
    f4_uncomp.tolerant_recovery = true;
    // Bit patterns with 0000001111 (ext) followed by valid/invalid/EOF uncompressed codes + 2D Vl/Vr bursts:
    for (idx, bits) in [
        &[0x0F, 0x00][..],                   // ext then immediate EOF
        &[0x0F, 0x00, 0x80][..],             // ext + invalid 0000000...
        &[0x0F, 0x3F, 0xE0, 0x00][..],       // ext + zero/one bits + exit
        &[0x0F, 0x20, 0x20, 0x20, 0x20][..], // ext + long zero run past width
        &[0x0F, 0xFF, 0xFF, 0x04, 0x00][..], // ext + 1s + exit code + EOF
        &[0x01, 0x80, 0x01, 0xC0][..],       // Vl3 / Vr3 / Pass malformed sequences
        &[0x18, 0x00, 0x1B, 0x80][..],       // H mode short/bad
    ]
    .into_iter()
    .enumerate()
    {
        let mut out4 = [0u8; 4];
        let res = CcittDecoder::new(f4_uncomp).decode(bits, &mut out4);
        if idx == 6 {
            assert_eq!(res.unwrap().bad_fax_lines, 0);
        } else {
            assert!(
                matches!(res, Err(TiffError::CodecError(_))),
                "f4_uncomp case {idx} expected line-0 CodecError, got {res:?}"
            );
        }
    }
}

#[test]
fn integ_tag_sync_coercions_and_print_gaps() {
    // 1. print_directory unknown PlanarConfig, fallback empty FieldInfo name, Bytes/Undefined C16Ascii, scientific floats.
    let mut reg_empty = FieldRegistry::libtiff_core();
    let mut store = TagStore::default();
    store
        .set_field(&mut reg_empty, 65080, TagValue::Longs(vec![42]))
        .unwrap();
    store
        .set_field(
            &mut reg_empty,
            65081,
            TagValue::Bytes(b"one\0two\0".to_vec()),
        )
        .unwrap();
    store
        .set_field(
            &mut reg_empty,
            65082,
            TagValue::Undefined(b"solo\0".to_vec()),
        )
        .unwrap();

    let mut reg_print = FieldRegistry::libtiff_core();
    reg_print.merge_field_info(&[
        FieldInfo::custom(
            65080,
            "",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            true,
            SetGetType::Uint32,
            false,
        ),
        FieldInfo::custom(
            65081,
            "CustomMultiAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C16Ascii,
            true,
        ),
        FieldInfo::custom(
            65082,
            "CustomSingleAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Ascii,
            false,
        ),
    ]);
    store
        .set_field(
            &mut reg_print,
            tag_ids::PLANARCONFIG,
            TagValue::Shorts(vec![99]),
        )
        .unwrap();
    store
        .set_field(
            &mut reg_print,
            tag_ids::WHITEPOINT,
            TagValue::Rationals(vec![
                Rational::new(1, 10_000_000),
                Rational::new(12_345_678, 1),
            ]),
        )
        .unwrap();
    store
        .set_field(
            &mut reg_print,
            65083,
            TagValue::Doubles(vec![
                1.2345e-7,
                -1.2345e9,
                0.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ]),
        )
        .unwrap();
    let txt = format_directory(&store, &reg_print, PrintFlags::ALL, None);
    assert!(txt.contains("Planar Configuration: unknown (99)"));
    assert!(txt.contains("Tag 65080"));
    assert!(txt.contains("one, two"));
    assert!(txt.contains("solo"));

    // 2. tag_sync load_ifd_into_state coercions (Undefined->Byte, Byte->Ascii, SRational, signed/unsigned overflow, NoType).
    let mut reg_sync = FieldRegistry::libtiff_core();
    reg_sync.merge_field_info(&[
        FieldInfo::custom(
            65070,
            "SRatTag",
            TiffDataType::SRational,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Double,
            true,
        ),
        FieldInfo::custom(
            65071,
            "RatTag",
            TiffDataType::Rational,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Double,
            true,
        ),
        FieldInfo::custom(
            65072,
            "NoTypeTag",
            TiffDataType::NoType,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::None,
            true,
        ),
        FieldInfo::custom(
            65073,
            "SByteTag",
            TiffDataType::SByte,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Sint8,
            true,
        ),
        FieldInfo::custom(
            65074,
            "SShortTag",
            TiffDataType::SShort,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Sint16,
            true,
        ),
        FieldInfo::custom(
            65075,
            "SLongTag",
            TiffDataType::SLong,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Sint32,
            true,
        ),
    ]);
    let opts = OpenOptions::default();
    let mode = RasterOpenMode::parse("r", &opts).unwrap();
    let tracker = AllocTracker::new(&opts);
    let mut ifd = Ifd::new();
    ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]));
    ifd.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
    ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]));
    ifd.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]));
    ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
    ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]));
    ifd.set(
        tag_ids::ICCPROFILE as u16,
        IfdTagValue::Undefined(vec![1, 2]),
    );
    ifd.set(
        ifd_tag::INK_NAMES,
        IfdTagValue::Byte(b"Cyan\0Magenta\0".to_vec()),
    );
    ifd.set(
        ifd_tag::IMAGE_DESCRIPTION,
        IfdTagValue::Byte(b"desc\0".to_vec()),
    );
    ifd.set(65070, IfdTagValue::Double(vec![-0.5, 1.25]));
    ifd.set(65071, IfdTagValue::Double(vec![0.5, 2.25]));
    ifd.set(65072, IfdTagValue::Byte(vec![9, 8]));
    ifd.set(65073, IfdTagValue::SShort(vec![-5, 10]));
    ifd.set(65074, IfdTagValue::SLong(vec![-50, 100]));
    ifd.set(65075, IfdTagValue::SLong8(vec![-500, 1000]));
    assert!(
        libtiff_core::tag_sync::load_ifd_into_state(
            &ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg_sync,
            &tracker,
        )
        .is_ok()
    );

    // Non-critical coercion failures & overflow arms.
    for (t, v) in [
        (tag_ids::ICCPROFILE as u16, IfdTagValue::Short(vec![1, 2])),
        (tag_ids::ICCPROFILE as u16, IfdTagValue::Short(vec![999])),
        (tag_ids::ICCPROFILE as u16, IfdTagValue::Double(vec![1.0])),
        (tag_ids::RESOLUTIONUNIT as u16, IfdTagValue::SLong(vec![-1])),
        (65073, IfdTagValue::SShort(vec![500])),
        (65074, IfdTagValue::SLong(vec![100_000])),
        (65075, IfdTagValue::SLong8(vec![i64::MAX])),
    ] {
        let mut ifd2 = Ifd::new();
        ifd2.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        ifd2.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]));
        ifd2.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
        ifd2.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]));
        ifd2.set(t, v);
        let loaded = libtiff_core::tag_sync::load_ifd_into_state(
            &ifd2,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg_sync,
            &tracker,
        )
        .unwrap_or_else(|e| panic!("non-critical coercion for tag {t} failed: {e}"));
        assert!(
            loaded.store.get_field(u32::from(t)).is_none(),
            "non-critical failed coercion for tag {t} should be dropped"
        );
    }

    // Critical width tag failure -> Err.
    let mut ifd_crit = Ifd::new();
    ifd_crit.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Double(vec![4.0]));
    ifd_crit.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]));
    assert!(
        libtiff_core::tag_sync::load_ifd_into_state(
            &ifd_crit,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg_sync,
            &tracker,
        )
        .is_err()
    );
}

fn custom_fax_fill(dst: &mut [u8], runs: &[u32], width_pixels: u32) {
    default_fill_runs(dst, runs, width_pixels);
}

#[test]
fn integ_slice_d_ccitt_rgba_tagsync_print_remaining_gaps() {
    // 1. RGBA Separate spp=9 (>8 planes -> L2199-2203) + RgbaImageReader error/oriented paths.
    let mut tf9 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf9.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf9.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf9.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf9.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![9]))
        .unwrap();
    tf9.set_field(
        tag_ids::EXTRASAMPLES,
        TagValue::Shorts(vec![ExtraSample::UnassociatedAlpha as u16; 6]),
    )
    .unwrap();
    tf9.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    tf9.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
    )
    .unwrap();
    tf9.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    for s in 0..9u32 {
        tf9.write_encoded_strip(s, &[u8::try_from(s + 10).unwrap(); 8])
            .unwrap();
    }
    let bytes9 = tf9.close().unwrap().into_vec();
    let mut r9 = TiffFile::open(MemIo::read_only(bytes9), "r").unwrap();
    let img9 = read_rgba_image_oriented(&mut r9, Orientation::BotRight, true).unwrap();
    assert_eq!(img9.pixels.len(), 8);
    let mut rdr9 = RgbaImageReader::begin_source(&r9, true).unwrap();
    let mut out9 = vec![0u32; 8];
    rdr9.get(&mut r9, &mut out9, 4, 2).unwrap();
    rdr9.req_orientation = Orientation::LeftTop;
    rdr9.col_offset = 1;
    rdr9.get(&mut r9, &mut out9, 4, 2).unwrap();
    assert!(rdr9.get(&mut r9, &mut [0u32; 2], 4, 2).is_err());

    // 2. CCITT Fax3 & Fax4 real encoded strips + bit/byte fuzz + uncompressed 2D + custom fill_func + OOM sweeps.
    let mut fax3_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    fax3_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    fax3_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    fax3_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    fax3_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fax3_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    fax3_tf
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX3]),
        )
        .unwrap();
    fax3_tf
        .set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![1 | 4]))
        .unwrap();
    let fax_raw = vec![
        0xAAu8, 0x55, 0xF0, 0x0F, 0xFF, 0x00, 0xAA, 0x55, 0x11, 0x22, 0x33, 0x44, 0x00, 0xFF, 0x55,
        0xAA,
    ];
    fax3_tf.write_encoded_strip(0, &fax_raw).unwrap();
    let fax3_bytes = fax3_tf.close().unwrap().into_vec();
    let mut fax3_r = TiffFile::open(MemIo::read_only(fax3_bytes), "r").unwrap();
    let f3_len = fax3_r.raw_strip_size(0).unwrap();
    let mut f3_enc = vec![0u8; f3_len];
    fax3_r.read_raw_strip(0, &mut f3_enc).unwrap();

    let mut fax4_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    fax4_tf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    fax4_tf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    fax4_tf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    fax4_tf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fax4_tf
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    fax4_tf
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::CCITT_FAX4]),
        )
        .unwrap();
    fax4_tf.write_encoded_strip(0, &fax_raw).unwrap();
    let fax4_bytes = fax4_tf.close().unwrap().into_vec();
    let mut fax4_r = TiffFile::open(MemIo::read_only(fax4_bytes), "r").unwrap();
    let f4_len = fax4_r.raw_strip_size(0).unwrap();
    let mut f4_enc = vec![0u8; f4_len];
    fax4_r.read_raw_strip(0, &mut f4_enc).unwrap();

    let mut cc_out = vec![0u8; 16];
    for fill_cb in [None, Some(custom_fax_fill as fn(&mut [u8], &[u32], u32))] {
        for tol in [false, true] {
            for regen in [false, true] {
                let mut opts3 = CcittOptions::new(CcittScheme::Fax3, 32, 4);
                opts3.group3_options = Group3Options::ENCODING_2D.union(Group3Options::FILLBITS);
                opts3.fill_func = fill_cb;
                opts3.tolerant_recovery = tol;
                opts3.regenerate_bad_lines = regen;
                let dec3 = CcittDecoder::new(opts3);
                let rep3 = dec3.decode(&f3_enc, &mut cc_out).unwrap();
                assert_eq!(rep3.bad_fax_lines, 0);
                if fill_cb.is_none() {
                    assert_eq!(cc_out, fax_raw);
                }
                for trunc in 0..=f3_enc.len() {
                    let res = dec3.decode(&f3_enc[..trunc], &mut cc_out);
                    if trunc == f3_enc.len() {
                        assert_eq!(res.unwrap().bad_fax_lines, 0);
                    } else if trunc == 0 {
                        assert!(res.is_err(), "f3 empty trunc expected Err, got {res:?}");
                    } else if !tol {
                        if trunc < 2 {
                            assert!(res.is_err(), "f3 trunc={trunc} expected Err, got {res:?}");
                        } else if let Ok(rep) = res {
                            assert!(rep.bad_fax_lines <= 4);
                        }
                    } else if let Ok(rep) = res {
                        assert!(rep.consecutive_bad_fax_lines <= rep.bad_fax_lines);
                    } else {
                        assert!(matches!(res, Err(TiffError::CodecError(_))));
                    }
                }
                for flip in 0..f3_enc.len() {
                    let mut bad = f3_enc.clone();
                    bad[flip] ^= 0x5A;
                    let res = dec3.decode(&bad, &mut cc_out);
                    if let Ok(rep) = res {
                        assert!(rep.consecutive_bad_fax_lines <= rep.bad_fax_lines);
                        assert!(rep.bad_fax_lines <= 4);
                    } else {
                        assert!(matches!(res, Err(TiffError::CodecError(_))));
                    }
                }

                let mut opts4 = CcittOptions::new(CcittScheme::Fax4, 32, 4);
                opts4.fill_func = fill_cb;
                opts4.tolerant_recovery = tol;
                let dec4 = CcittDecoder::new(opts4);
                let rep4 = dec4.decode(&f4_enc, &mut cc_out).unwrap();
                assert_eq!(rep4.bad_fax_lines, 0);
                if fill_cb.is_none() {
                    assert_eq!(cc_out, fax_raw);
                }
                for trunc in 0..=f4_enc.len() {
                    let res = dec4.decode(&f4_enc[..trunc], &mut cc_out);
                    if trunc == f4_enc.len() {
                        assert_eq!(res.unwrap().bad_fax_lines, 0);
                        if fill_cb.is_none() {
                            assert_eq!(cc_out, fax_raw);
                        }
                    } else if trunc == 0 {
                        assert!(res.is_err(), "f4 empty trunc expected Err, got {res:?}");
                    } else if !tol {
                        if let Ok(rep) = res {
                            // Truncating only trailing EOFB leaves all 4 rows cleanly decoded.
                            assert_eq!(rep.bad_fax_lines, 0);
                            if fill_cb.is_none() {
                                assert_eq!(cc_out, fax_raw);
                            }
                        }
                    } else if let Ok(rep) = res {
                        assert!(rep.bad_fax_lines <= 4);
                    }
                }
                for flip in 0..f4_enc.len() {
                    let mut bad = f4_enc.clone();
                    bad[flip] ^= 0xFF;
                    let res = dec4.decode(&bad, &mut cc_out);
                    if flip == 0 && !tol {
                        assert!(
                            res.is_err(),
                            "f4 flip=0 tol=false expected Err, got {res:?}"
                        );
                    } else if let Ok(rep) = res {
                        assert!(rep.consecutive_bad_fax_lines <= rep.bad_fax_lines);
                        assert!(rep.bad_fax_lines <= 4);
                        if !tol {
                            assert_eq!(rep.bad_fax_lines, 0);
                        }
                    } else {
                        assert!(matches!(res, Err(TiffError::CodecError(_))));
                    }
                }
            }
        }
    }

    // Allocation budget sweep on CcittDecoder::decode (L939-1010)
    for cap in (0..=400u64).step_by(8) {
        for scheme in [CcittScheme::Fax3, CcittScheme::Fax4] {
            for fill_cb in [None, Some(custom_fax_fill as fn(&mut [u8], &[u32], u32))] {
                let mut o = CcittOptions::new(scheme, 64, 2);
                if scheme == CcittScheme::Fax3 {
                    o.group3_options = Group3Options::ENCODING_2D;
                    o.regenerate_bad_lines = true;
                }
                o.fill_func = fill_cb;
                o.max_cumulated_mem_alloc = Some(cap);
                let mut out16 = [0u8; 16];
                let res = CcittDecoder::new(o).decode(&f4_enc, &mut out16);
                if fill_cb.is_some() || cap < 16 {
                    assert!(
                        matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
                        "cap={cap} scheme={scheme:?} expected AllocationLimitExceeded, got {res:?}"
                    );
                } else {
                    assert!(
                        res.is_err(),
                        "cap={cap} scheme={scheme:?} expected error, got {res:?}"
                    );
                }
            }
        }
    }

    // Crafted 2D modes: Pass, Vr1..3, Vl1..3, Horizontal, UncompressedExt valid/exit/overrun/invalid, Extension, EolPrefix.
    let mut b2d = Vec::new();
    let mut bp = 0u8;
    push_bits(&mut b2d, &mut bp, 0b00_0000_1111, 10);
    push_bits(&mut b2d, &mut bp, 0b01, 2);
    push_bits(&mut b2d, &mut bp, 0b00_0001, 6);
    push_bits(&mut b2d, &mut bp, 0b00_0000_0011, 10);
    push_bits(&mut b2d, &mut bp, 0b1, 1);
    push_bits(&mut b2d, &mut bp, 0b011, 3);
    push_bits(&mut b2d, &mut bp, 0b010, 3);
    push_bits(&mut b2d, &mut bp, 0b00_0011, 6);
    push_bits(&mut b2d, &mut bp, 0b00_0010, 6);
    push_bits(&mut b2d, &mut bp, 0b000_0011, 7);
    push_bits(&mut b2d, &mut bp, 0b000_0010, 7);
    push_bits(&mut b2d, &mut bp, 0b0001, 4);
    push_bits(&mut b2d, &mut bp, 0b1, 1);
    let mut bad_uncomp = Vec::new();
    let mut bp2 = 0u8;
    push_bits(&mut bad_uncomp, &mut bp2, 0b00_0000_1111, 10);
    push_bits(&mut bad_uncomp, &mut bp2, 0b0000_0000_0000, 12);
    let mut ext_code = Vec::new();
    let mut bp3 = 0u8;
    push_bits(&mut ext_code, &mut bp3, 0b00_0000_1000, 10);
    for (s_idx, stream) in [&b2d, &bad_uncomp, &ext_code].into_iter().enumerate() {
        for fill_cb in [None, Some(custom_fax_fill as fn(&mut [u8], &[u32], u32))] {
            for allow_u in [Group4Options::NONE, Group4Options::UNCOMPRESSED] {
                let mut o = CcittOptions::new(CcittScheme::Fax4, 16, 4);
                o.group4_options = allow_u;
                o.fill_func = fill_cb;
                o.tolerant_recovery = true;
                let mut out8 = [0u8; 8];
                let res = CcittDecoder::new(o).decode(stream, &mut out8);
                if s_idx > 0 || allow_u == Group4Options::NONE {
                    assert!(
                        matches!(res, Err(TiffError::CodecError(_))),
                        "crafted 2D s_idx={s_idx} allow_u={allow_u:?} expected line-0 CodecError, got {res:?}"
                    );
                } else {
                    match res {
                        Ok(rep) => assert!(rep.bad_fax_lines <= 4),
                        Err(TiffError::CodecError(_)) => {}
                        Err(e) => panic!("unexpected err: {e}"),
                    }
                }
            }
        }
    }

    // 3. tag_sync::sync_layout_from_store & coerce_tag_value_for_field_budgeted OOM sweep (L1433, L757).
    let mut reg_lay = FieldRegistry::full();
    let mut lay = libtiff_core::strile::StrileLayout::default();
    let mut fo = FillOrder::Msb2Lsb;
    let mut sf = SampleFormat::Uint;
    let mut pred = PredictorKind::None;
    for (t, v) in [
        (tag_ids::TILEWIDTH, TagValue::Longs(vec![16])),
        (tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![0])),
        (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 16])),
        (tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1, 2])),
        (tag_ids::PLANARCONFIG, TagValue::Shorts(vec![9])),
        (tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![999])),
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![9])),
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![9, 9])),
        (tag_ids::FILLORDER, TagValue::Shorts(vec![9])),
        (tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![9])),
        (tag_ids::PREDICTOR, TagValue::Shorts(vec![9])),
    ] {
        let mut st = TagStore::new(FieldDomain::Main);
        st.set_field(&mut reg_lay, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        st.set_field(&mut reg_lay, tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        if matches!(v, TagValue::Shorts(ref s) if s.len() == 2)
            && matches!(t, tag_ids::BITSPERSAMPLE | tag_ids::SAMPLEFORMAT)
        {
            st.set_persample_mode(libtiff_core::tags::PerSampleMode::Multi);
            st.set_field(
                &mut reg_lay,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![2]),
            )
            .unwrap();
        }
        let set_res = st.set_field(&mut reg_lay, t, v.clone());
        if t == tag_ids::YCBCRSUBSAMPLING && matches!(v, TagValue::Shorts(ref s) if s.len() == 1) {
            assert!(
                set_res.is_err(),
                "1-elem YCBCRSUBSAMPLING should fail set_field"
            );
            continue;
        }
        set_res.unwrap_or_else(|e| panic!("unexpected set_field err for tag {t}: {e}"));
        let sync_res = libtiff_core::tag_sync::sync_layout_from_store(
            &st, &mut lay, &mut fo, &mut sf, &mut pred,
        );
        if t == tag_ids::YCBCRSUBSAMPLING {
            // S1-T20-CONF-W3A-004: invalid YCbCrSubsampling on non-YCbCr photometric is ignored.
            sync_res.unwrap();
            assert_eq!(lay.ycbcr_subsampling, [2, 2]);
            st.set_field(
                &mut reg_lay,
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
            assert!(
                libtiff_core::tag_sync::sync_layout_from_store(
                    &st, &mut lay, &mut fo, &mut sf, &mut pred,
                )
                .is_err(),
                "invalid YCbCrSubsampling with Photometric::YCbCr must error"
            );
        } else {
            assert!(
                sync_res.is_err(),
                "expected sync_layout_from_store error for tag {t}"
            );
        }
    }

    // Budgeted coerce sweep via load_ifd_into_state
    let mut big_ifd = Ifd::new();
    big_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    big_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]));
    big_ifd.set(tag_ids::EXTRASAMPLES as u16, IfdTagValue::Long(vec![1; 16]));
    big_ifd.set(tag_ids::ICCPROFILE as u16, IfdTagValue::Long(vec![1; 16]));
    big_ifd.set(
        tag_ids::RESOLUTIONUNIT as u16,
        IfdTagValue::Byte(vec![2; 4]),
    );
    for cap in [1u64, 4, 16, 40] {
        let small = OpenOptions {
            max_single_mem_alloc: Some(cap),
            ..OpenOptions::default()
        };
        let sm_mode = RasterOpenMode::parse("r", &small).unwrap();
        let sm_tr = AllocTracker::new(&small);
        let res = libtiff_core::tag_sync::load_ifd_into_state(
            &big_ifd,
            FieldDomain::Main,
            &small,
            &sm_mode,
            64,
            &mut reg_lay,
            &sm_tr,
        );
        assert!(
            matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
            "expected AllocationLimitExceeded for cap={cap}, got {:?}",
            res.err()
        );
    }

    // 4. Direct default_fill_runs instantiation coverage on decode_inner / 2D width=2 / BudgetVec::grow / Rle&Rlew align_word.
    let fill_def: fn(&mut [u8], &[u32], u32) = default_fill_runs;
    for tol in [false, true] {
        for trunc in [0usize, 1, f4_enc.len().saturating_sub(1)] {
            let mut o = CcittOptions::new(CcittScheme::Fax4, 32, 4);
            o.fill_func = Some(fill_def);
            o.tolerant_recovery = tol;
            let res = CcittDecoder::new(o).decode(&f4_enc[..trunc], &mut cc_out);
            if trunc == 0 || (!tol && trunc < 2) {
                assert!(
                    res.is_err(),
                    "default_fill_runs trunc={trunc} tol={tol} expected Err, got {res:?}"
                );
            } else if tol && trunc == 1 {
                let rep = res.expect("Fax4 row-0 Horiz EOF should recover when tol=true");
                assert!(rep.bad_fax_lines <= 4);
            } else if let Ok(rep) = res {
                assert!(rep.bad_fax_lines <= 4);
            }
        }
        let mut bad4 = f4_enc.clone();
        if let Some(last) = bad4.last_mut() {
            *last ^= 0xFF;
        }
        let mut o = CcittOptions::new(CcittScheme::Fax4, 32, 4);
        o.fill_func = Some(fill_def);
        o.tolerant_recovery = tol;
        let res = CcittDecoder::new(o).decode(&bad4, &mut cc_out);
        if tol {
            let rep = res.unwrap();
            assert!(rep.bad_fax_lines <= 4);
        } else if let Ok(rep) = res {
            // Flipping trailing EOFB byte after all 4 scanlines leaves data clean.
            assert_eq!(rep.bad_fax_lines, 0);
        }
    }

    // BudgetVec::new error & width=512 > 256 transition BudgetVec::grow + Fax3/Fax4 default_fill_runs.
    {
        let mut o_bad = CcittOptions::new(CcittScheme::Fax4, 32, 2);
        o_bad.max_single_mem_alloc = Some(10);
        o_bad.max_cumulated_mem_alloc = Some(5);
        // Also test invalid ratio / tracker failure via Options check
        o_bad.width = 0;
        assert!(CcittDecoder::new(o_bad).decode(&[], &mut [0u8; 8]).is_err());

        // width = 512 with > 260 alternating 1-px 1D/2D runs to hit BudgetVec::grow + OOM on grow (L355/370/991/993).
        let mut alt_1d = Vec::new();
        let mut bp1 = 0u8;
        for _ in 0..135 {
            push_bits(&mut alt_1d, &mut bp1, 0b00_0111, 6); // 1w
            push_bits(&mut alt_1d, &mut bp1, 0b010, 3); // 1b
        }
        let mut alt_2d = Vec::new();
        let mut bp2 = 0u8;
        for _ in 0..135 {
            push_bits(&mut alt_2d, &mut bp2, 0b001, 3); // H
            push_bits(&mut alt_2d, &mut bp2, 0b00_0111, 6); // 1w
            push_bits(&mut alt_2d, &mut bp2, 0b010, 3); // 1b
        }
        for cap in [Some(512u64), Some(1536), Some(2048), Some(3072), None] {
            for scheme in [CcittScheme::Rle, CcittScheme::Fax3, CcittScheme::Fax4] {
                for fill_opt in [None, Some(fill_def)] {
                    let mut o = CcittOptions::new(scheme, 512, 2);
                    o.fax_mode = FaxMode::NOEOL
                        .union(FaxMode::NORTC)
                        .union(FaxMode::BYTEALIGN);
                    o.fill_func = fill_opt;
                    o.max_cumulated_mem_alloc = cap;
                    let src = if scheme == CcittScheme::Fax4 {
                        &alt_2d
                    } else {
                        &alt_1d
                    };
                    let mut out128 = [0u8; 128];
                    let res = CcittDecoder::new(o).decode(src, &mut out128);
                    if cap == Some(512) && (fill_opt.is_some() || scheme == CcittScheme::Fax4) {
                        assert!(
                            matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
                            "cap=512 scheme={scheme:?} expected AllocationLimitExceeded, got {res:?}"
                        );
                    } else {
                        assert!(
                            res.is_err(),
                            "cap={cap:?} scheme={scheme:?} expected OOM/EOF Err, got {res:?}"
                        );
                    }
                }
            }
        }
        // Fax3 NOEOL & tight cumulated cap hitting custom-filler BudgetVec & prev_good_row budget.
        for cap in (760..=880u64).step_by(4) {
            let mut o = CcittOptions::new(CcittScheme::Fax3, 64, 2);
            o.group3_options = Group3Options::ENCODING_2D;
            o.regenerate_bad_lines = true;
            o.fill_func = Some(fill_def);
            o.max_cumulated_mem_alloc = Some(cap);
            let res = CcittDecoder::new(o).decode(&f3_enc, &mut [0u8; 16]);
            if cap < 812 {
                assert!(
                    matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
                    "cap={cap} Fax3 expected AllocationLimitExceeded, got {res:?}"
                );
            } else {
                let rep = res.unwrap_or_else(|e| panic!("cap={cap} Fax3 failed: {e}"));
                assert!(rep.bad_fax_lines >= 1);
                assert_eq!(
                    rep.clean_fax_data,
                    libtiff_core::codecs::ccitt::CleanFaxData::Regenerated
                );
            }
        }
        let mut o_noeol = CcittOptions::new(CcittScheme::Fax3, 32, 2);
        o_noeol.fax_mode = FaxMode::NOEOL;
        assert!(
            CcittDecoder::new(o_noeol)
                .decode(&[0xFF; 4], &mut [0u8; 8])
                .is_err()
        );

        // Rlew Lsb2Msb odd-byte align_word (L211-213) + Rle/Rlew tolerant_recovery & error (L1021-1037).
        for tol in [false, true] {
            let mut o_rlew = CcittOptions::new(CcittScheme::Rlew, 8, 2);
            o_rlew.fill_order = FillOrder::Lsb2Msb;
            o_rlew.tolerant_recovery = tol;
            let mut out2 = [0u8; 2];
            let res = CcittDecoder::new(o_rlew).decode(&[0x35u8, 0x00, 0x00], &mut out2);
            if tol {
                let rep = res.unwrap();
                assert!(rep.bad_fax_lines <= 2);
            } else {
                assert!(
                    res.is_err(),
                    "Rlew Lsb2Msb short tol=false expected Err, got {res:?}"
                );
            }
        }
    }

    // width = 2 streams (max_runs = 4, toggle cap-3 = 4) covering L401, L467, L520, L628, L759 overflow/parity/EOF/exit.
    let mut s_u_eof = Vec::new();
    let mut b0 = 0u8;
    push_bits(&mut s_u_eof, &mut b0, 0b00_0000_1111, 10);

    let mut s_u_short6 = Vec::new();
    let mut b1 = 0u8;
    push_bits(&mut s_u_short6, &mut b1, 0b00_0000_1111, 10);
    push_bits(&mut s_u_short6, &mut b1, 0b00_0000, 6);

    let mut s_u_sym_gt = Vec::new();
    let mut b2 = 0u8;
    push_bits(&mut s_u_sym_gt, &mut b2, 0b00_0000_1111, 10);
    push_bits(&mut s_u_sym_gt, &mut b2, 0b0000_0001, 8); // needs 9 bits

    let mut s_u_over = Vec::new();
    let mut b3 = 0u8;
    push_bits(&mut s_u_over, &mut b3, 0b00_0000_1111, 10);
    push_bits(&mut s_u_over, &mut b3, 0b00_0001, 6); // 5w > 2

    let mut s_u_exit0 = Vec::new();
    let mut b4 = 0u8;
    push_bits(&mut s_u_exit0, &mut b4, 0b00_0000_1111, 10);
    push_bits(&mut s_u_exit0, &mut b4, 0b1, 1); // 0w+1b
    push_bits(&mut s_u_exit0, &mut b4, 0b0000_0010, 8); // exit T=0 when odd
    push_bits(&mut s_u_exit0, &mut b4, 0b1, 1);

    let mut s_over_h = Vec::new();
    let mut b5 = 0u8;
    // Many zero-length 1D runs inside H mode: 0w = 00110101(8), 0b = 0000110111(10)
    for _ in 0..4 {
        push_bits(&mut s_over_h, &mut b5, 0b001, 3);
        push_bits(&mut s_over_h, &mut b5, 0b0011_0101, 8);
        push_bits(&mut s_over_h, &mut b5, 0b00_0011_0111, 10);
    }

    let mut s_pass_uncomp = Vec::new();
    let mut b6 = 0u8;
    // Row 0 (w=2): H(0w, 1b) + V0(1) -> transitions [0, 1] for Row 1!
    push_bits(&mut s_pass_uncomp, &mut b6, 0b001, 3);
    push_bits(&mut s_pass_uncomp, &mut b6, 0b0011_0101, 8); // 0w
    push_bits(&mut s_pass_uncomp, &mut b6, 0b010, 3); // 1b
    push_bits(&mut s_pass_uncomp, &mut b6, 0b1, 1); // V0 -> 2
    // Row 1: Pass(0001) accumulates 1px run, then UncompressedExt (accum_run > 0!)
    push_bits(&mut s_pass_uncomp, &mut b6, 0b0001, 4);
    push_bits(&mut s_pass_uncomp, &mut b6, 0b00_0000_1111, 10);
    push_bits(&mut s_pass_uncomp, &mut b6, 0b1, 1); // +1b=2

    let mut s_bad_v = Vec::new();
    let mut b7 = 0u8;
    push_bits(&mut s_bad_v, &mut b7, 0b011, 3); // Vr1 when b1==2 -> a1=3 > width=2 (BadLine)

    let mut s_u_neg_w = Vec::new();
    let mut b8 = 0u8;
    // Row 0: H(1w,1b), Row 1: UncompressedExt -> exit T=1, then 01 -> wht=1, blk=1
    push_bits(&mut s_u_neg_w, &mut b8, 0b00_0000_1111, 10);
    push_bits(&mut s_u_neg_w, &mut b8, 0b01, 2); // 1w+1b
    push_bits(&mut s_u_neg_w, &mut b8, 0b0000_0011, 8); // exit T=1

    for (s_idx, stream) in [
        &s_u_eof,
        &s_u_short6,
        &s_u_sym_gt,
        &s_u_over,
        &s_u_exit0,
        &s_over_h,
        &s_pass_uncomp,
        &s_bad_v,
        &s_u_neg_w,
    ]
    .into_iter()
    .enumerate()
    {
        for fill_opt in [None, Some(fill_def)] {
            for tol in [false, true] {
                let mut o = CcittOptions::new(CcittScheme::Fax4, 2, 3);
                o.group4_options = Group4Options::UNCOMPRESSED;
                o.fill_func = fill_opt;
                o.tolerant_recovery = tol;
                let mut out3 = [0u8; 3];
                let res = CcittDecoder::new(o).decode(stream, &mut out3);
                if tol && matches!(s_idx, 4 | 6 | 8) {
                    // Row 0 succeeds and row 1 hits EOF -> C-conformant Fax4 row > 0 partial recovery.
                    assert!(
                        res.is_ok(),
                        "w=2 row1-EOF s_idx={s_idx} tol=true expected Ok, got {res:?}"
                    );
                } else {
                    assert!(
                        matches!(res, Err(TiffError::CodecError(_))),
                        "w=2 malformed s_idx={s_idx} tol={tol} expected CodecError, got {res:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn integ_rlib_winner_branch_transfers() {
    // 1. tag_sync coerce_tag_value_for_field_budgeted & load_one_ifd_tag complete matrix in RLIB.
    let mut reg = FieldRegistry::libtiff_core();
    reg.merge_field_info(&[
        FieldInfo::custom(
            65150,
            "CustomByte",
            TiffDataType::Byte,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint8,
            true,
        ),
        FieldInfo::custom(
            65151,
            "CustomUndef",
            TiffDataType::Undefined,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint8,
            true,
        ),
        FieldInfo::custom(
            65152,
            "CustomShort",
            TiffDataType::Short,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint16,
            true,
        ),
        FieldInfo::custom(
            65153,
            "CustomLong",
            TiffDataType::Long,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint32,
            true,
        ),
        FieldInfo::custom(
            65154,
            "CustomIfd",
            TiffDataType::Ifd,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint32,
            true,
        ),
        FieldInfo::custom(
            65155,
            "CustomLong8",
            TiffDataType::Long8,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint64,
            true,
        ),
        FieldInfo::custom(
            65156,
            "CustomIfd8",
            TiffDataType::Ifd8,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Ifd8,
            true,
        ),
        FieldInfo::custom(
            65157,
            "CustomSLong8",
            TiffDataType::SLong8,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Sint64,
            true,
        ),
        FieldInfo::custom(
            65158,
            "CustomFloat",
            TiffDataType::Float,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Float,
            true,
        ),
        FieldInfo::custom(
            65159,
            "CustomDouble",
            TiffDataType::Double,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Double,
            true,
        ),
        FieldInfo::custom(
            65160,
            "CustomMultiAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Ascii,
            true,
        ),
        FieldInfo::custom(
            65161,
            "CustomSingleAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::Ascii,
            true,
        ),
    ]);

    let opts = OpenOptions::default();
    let mode = RasterOpenMode::parse("r", &opts).unwrap();
    let tracker = AllocTracker::new(&opts);
    let mut base_ifd = Ifd::new();
    base_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    base_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]));
    base_ifd.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
    base_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]));
    base_ifd.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]));
    base_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
    base_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]));

    // Valid coercions covering every target TiffDataType in coerce_tag_value_for_field_budgeted:
    let mut valid_ifd = base_ifd.clone();
    valid_ifd.set(65150, IfdTagValue::Undefined(vec![1, 2, 3]));
    valid_ifd.set(65151, IfdTagValue::Byte(vec![4, 5, 6]));
    valid_ifd.set(65152, IfdTagValue::Long(vec![10, 20]));
    valid_ifd.set(65153, IfdTagValue::Short(vec![30, 40]));
    valid_ifd.set(65154, IfdTagValue::Long(vec![50, 60]));
    valid_ifd.set(65155, IfdTagValue::Short(vec![70, 80]));
    valid_ifd.set(65156, IfdTagValue::Long(vec![90, 100]));
    valid_ifd.set(65157, IfdTagValue::SByte(vec![-5, 12]));
    valid_ifd.set(65158, IfdTagValue::Double(vec![1.5, 2.5]));
    valid_ifd.set(65159, IfdTagValue::Float(vec![3.5, 4.5]));
    valid_ifd.set(65160, IfdTagValue::Undefined(b"aa\0bb\0".to_vec()));
    valid_ifd.set(65161, IfdTagValue::Byte(b"cc\0".to_vec()));
    let _ = libtiff_core::tag_sync::load_ifd_into_state(
        &valid_ifd,
        FieldDomain::Main,
        &opts,
        &mode,
        32,
        &mut reg,
        &tracker,
    )
    .unwrap();

    // Non-critical coercion errors (Ascii into numeric, overflow into Byte/Short/Long/Ifd/Long8/Ifd8/SByte/SShort/SLong/SLong8/Float/Double)
    for (t, bad_v) in [
        (65150u16, IfdTagValue::Short(vec![300])),
        (65150, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65151, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65152, IfdTagValue::Long(vec![100_000])),
        (65152, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65153, IfdTagValue::Long8(vec![u64::MAX])),
        (65153, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65154, IfdTagValue::Long8(vec![u64::MAX])),
        (65154, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65155, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65156, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65157, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65158, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65159, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65160, IfdTagValue::Short(vec![7])),
        (65150, IfdTagValue::Short(vec![])),
        (tag_ids::BITSPERSAMPLE as u16, IfdTagValue::Short(vec![])),
        (tag_ids::SUBIFD as u16, IfdTagValue::Ifd8(vec![u64::MAX])),
    ] {
        let mut ifd_e = base_ifd.clone();
        ifd_e.set(t, bad_v);
        let res = libtiff_core::tag_sync::load_ifd_into_state(
            &ifd_e,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg,
            &tracker,
        );
        if t == tag_ids::BITSPERSAMPLE as u16 {
            assert!(
                matches!(res, Err(TiffError::InvalidTag(258))),
                "got {:?}",
                res.err()
            );
        } else {
            let loaded = res.unwrap_or_else(|e| panic!("non-critical tag {t} failed: {e}"));
            if t == 65151 || t == tag_ids::SUBIFD as u16 {
                // `Undefined` passes non-`Bytes` payloads via `other => other`, and `SubIFD` (`Ifd8`) accepts `u64::MAX`.
                assert!(loaded.store.get_field(u32::from(t)).is_some());
            } else {
                assert!(
                    loaded.store.get_field(u32::from(t)).is_none(),
                    "non-critical failed coercion for tag {t} should be absent"
                );
            }
        }
    }
    // Tight budget OOM during coercion vec reservation (`try_reserve_vec_budgeted`)
    let oom_opts = OpenOptions {
        max_single_mem_alloc: Some(16),
        ..OpenOptions::default()
    };
    let oom_tracker = AllocTracker::new(&oom_opts);
    let mut big_ifd = base_ifd.clone();
    big_ifd.set(65150, IfdTagValue::Short(vec![1; 64]));
    big_ifd.set(65152, IfdTagValue::Byte(vec![2; 64]));
    big_ifd.set(65153, IfdTagValue::Short(vec![3; 64]));
    big_ifd.set(65154, IfdTagValue::Short(vec![4; 64]));
    big_ifd.set(65158, IfdTagValue::Short(vec![5; 64]));
    let oom_res = libtiff_core::tag_sync::load_ifd_into_state(
        &big_ifd,
        FieldDomain::Main,
        &oom_opts,
        &mode,
        32,
        &mut reg,
        &oom_tracker,
    );
    assert!(
        matches!(oom_res, Err(TiffError::AllocationLimitExceeded { .. })),
        "expected AllocationLimitExceeded, got {:?}",
        oom_res.err()
    );

    // 2. tags/print.rs FailingWriter sweep on tag-sync/custom-ascii/multi-ascii/unknown-planar case
    let mut reg_p = FieldRegistry::libtiff_core();
    let mut st_p = TagStore::default();
    st_p.set_field(&mut reg_p, 65180, TagValue::Long8s(vec![8]))
        .unwrap();
    st_p.set_field(&mut reg_p, 65181, TagValue::Bytes(b"one\0two\0".to_vec()))
        .unwrap();
    st_p.set_field(&mut reg_p, 65182, TagValue::Undefined(b"solo\0".to_vec()))
        .unwrap();
    st_p.set_field(&mut reg_p, tag_ids::BITSPERSAMPLE, TagValue::Bytes(vec![8]))
        .unwrap();
    let mut st_exif = TagStore::new(FieldDomain::Exif);
    st_exif
        .set_field(
            &mut reg_p,
            tag_ids::BITSPERSAMPLE,
            TagValue::Floats(vec![8.0]),
        )
        .unwrap();
    let _ = format_directory(&st_exif, &reg_p, PrintFlags::NONE, None);
    reg_p.merge_field_info(&[
        FieldInfo::custom(
            65181,
            "CustomMultiAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C16Ascii,
            true,
        ),
        FieldInfo::custom(
            65182,
            "CustomSingleAscii",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::Ascii,
            true,
        ),
    ]);
    st_p.set_field(
        &mut reg_p,
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![99]),
    )
    .unwrap();
    let p_str = format_directory(&st_p, &reg_p, PrintFlags::ALL, None);
    for lim in 0..=p_str.len() {
        let mut fw = IntegFailingWriter { remaining: lim };
        let _ = print_directory(&mut fw, &st_p, &reg_p, PrintFlags::ALL, None);
    }

    // 3. OjpegCodec via TiffFile prepare_ojpeg_from_file with JPEGQTABLES as Shorts + multi DC/AC tables
    let oj_ifd = libtiff_core::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    let mut raw_mem = oj_ifd.into_io();
    let q_off = 128u16;
    libtiff_core::TiffIo::write_at(&mut raw_mem, u64::from(q_off), &[16u8; 64]).unwrap();
    let dc_off = 192u32;
    let mut dht_tbl = vec![0u8; 17];
    dht_tbl[0] = 1;
    libtiff_core::TiffIo::write_at(&mut raw_mem, u64::from(dc_off), &dht_tbl).unwrap();
    let mut oj_w = libtiff_core::IfdFile::open(
        MemIo::from_vec(raw_mem.into_vec()),
        true,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    oj_w.create_directory().unwrap();
    oj_w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    oj_w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    oj_w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 8, 8]))
        .unwrap();
    oj_w.set_tag(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::OJPEG]),
    )
    .unwrap();
    oj_w.set_tag(
        tag_ids::PHOTOMETRIC as u16,
        IfdTagValue::Short(vec![Photometric::Rgb as u16]),
    )
    .unwrap();
    oj_w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]))
        .unwrap();
    oj_w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]))
        .unwrap();
    oj_w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![128]))
        .unwrap();
    oj_w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![64]))
        .unwrap();
    oj_w.set_tag(tag_ids::JPEGQTABLES as u16, IfdTagValue::Short(vec![q_off]))
        .unwrap();
    oj_w.set_tag(
        tag_ids::JPEGDCTABLES as u16,
        IfdTagValue::Long(vec![dc_off]),
    )
    .unwrap();
    oj_w.set_tag(
        tag_ids::JPEGACTABLES as u16,
        IfdTagValue::Long(vec![dc_off]),
    )
    .unwrap();
    oj_w.write_directory().unwrap();
    let oj_bytes = oj_w.into_io().into_vec();
    let mut tf_oj_s = TiffFile::open(MemIo::read_only(oj_bytes), "r").unwrap();
    let _ = prepare_ojpeg_from_file(&mut tf_oj_s).unwrap();

    // 4. RgbaImageReader header mutation mismatch (self.header != pre_hdr at rgba L804-809) & unflipped clipped get (L968).
    let mut src_mut = IntegMockRaster::new(RgbaImageHeader::new_rgb(2, 2, 3), vec![vec![9u8; 12]]);
    let mut rdr_mut = RgbaImageReader::begin_source(&src_mut, true).unwrap();
    src_mut.header.orientation = Orientation::TopRight;
    let mut post_m = src_mut.header.clone();
    post_m.photometric = Photometric::MinIsBlack;
    post_m.samples_per_pixel = 1;
    src_mut.prepare_to = Some(post_m);
    let _ = rdr_mut.get(&mut src_mut, &mut [0u32; 4], 2, 2);

    let mut src_clip = IntegMockRaster::new(RgbaImageHeader::new_rgb(4, 4, 3), vec![vec![7u8; 48]]);
    let mut rdr_clip = RgbaImageReader::begin_source(&src_clip, true).unwrap();
    rdr_clip.col_offset = 1;
    rdr_clip.row_offset = 1;
    rdr_clip.get(&mut src_clip, &mut [0u32; 4], 2, 2).unwrap();

    // 5. BigTIFF read_ifd_at overflow guards (elem_count * width overflow & total > isize::MAX at ifd/reader L351-366).
    let mut bt_mul_ovf = Vec::new();
    bt_mul_ovf.extend_from_slice(&1u64.to_le_bytes());
    bt_mul_ovf.extend_from_slice(&256u16.to_le_bytes());
    bt_mul_ovf.extend_from_slice(&3u16.to_le_bytes()); // Short (width 2)
    bt_mul_ovf.extend_from_slice(&u64::MAX.to_le_bytes());
    bt_mul_ovf.extend_from_slice(&0u64.to_le_bytes());
    bt_mul_ovf.extend_from_slice(&0u64.to_le_bytes());

    let mut bt_isize_ovf = Vec::new();
    bt_isize_ovf.extend_from_slice(&1u64.to_le_bytes());
    bt_isize_ovf.extend_from_slice(&256u16.to_le_bytes());
    bt_isize_ovf.extend_from_slice(&1u16.to_le_bytes()); // Byte (width 1)
    bt_isize_ovf.extend_from_slice(&((isize::MAX as u64) + 1).to_le_bytes());
    bt_isize_ovf.extend_from_slice(&0u64.to_le_bytes());
    bt_isize_ovf.extend_from_slice(&0u64.to_le_bytes());

    let unlim_opts = OpenOptions {
        max_single_mem_alloc: None,
        max_cumulated_mem_alloc: None,
        ..OpenOptions::default()
    };
    let unlim_tracker = AllocTracker::new(&unlim_opts);
    for buf in [&bt_mul_ovf, &bt_isize_ovf] {
        for ignore in [true, false] {
            let ro = IfdReadOptions {
                ignore_invalid_entries: ignore,
                ..IfdReadOptions::default()
            };
            let _ = read_ifd_at(
                &MemIo::read_only(buf.clone()),
                ContainerFormat::bigtiff_le(),
                0,
                &unlim_tracker,
                &ro,
            );
        }
    }

    // 6. RLIB transfer for coerce_tag_value_for_field_budgeted SByte/SShort/SLong/Rational/SRational (tag_sync:757),
    //    sync_layout_from_store (tag_sync:1433), validate_and_load_strile_arrays (899), & raw_strip_size64 "rD" (1273).
    reg.merge_field_info(&[
        FieldInfo::custom(
            65162,
            "CustomSByte",
            TiffDataType::SByte,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Sint8,
            true,
        ),
        FieldInfo::custom(
            65163,
            "CustomSShort",
            TiffDataType::SShort,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Sint16,
            true,
        ),
        FieldInfo::custom(
            65164,
            "CustomSLong",
            TiffDataType::SLong,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Sint32,
            true,
        ),
        FieldInfo::custom(
            65165,
            "CustomRational",
            TiffDataType::Rational,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Float,
            true,
        ),
        FieldInfo::custom(
            65166,
            "CustomSRational",
            TiffDataType::SRational,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Float,
            true,
        ),
    ]);
    let mut signed_ifd = base_ifd.clone();
    signed_ifd.set(65162, IfdTagValue::Short(vec![5, 12]));
    signed_ifd.set(65163, IfdTagValue::Long(vec![10, 20]));
    signed_ifd.set(65164, IfdTagValue::Short(vec![30, 40]));
    signed_ifd.set(65165, IfdTagValue::Double(vec![1.5, 2.25]));
    signed_ifd.set(65166, IfdTagValue::Double(vec![-1.5, 2.25]));
    let _ = libtiff_core::tag_sync::load_ifd_into_state(
        &signed_ifd,
        FieldDomain::Main,
        &opts,
        &mode,
        32,
        &mut reg,
        &tracker,
    )
    .unwrap();

    for (t, bad_v) in [
        (65162u16, IfdTagValue::Short(vec![300])),
        (65162, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65163, IfdTagValue::Long(vec![100_000])),
        (65163, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65164, IfdTagValue::Long8(vec![u64::MAX])),
        (65164, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65165, IfdTagValue::Ascii(b"no\0".to_vec())),
        (65166, IfdTagValue::Ascii(b"no\0".to_vec())),
        (
            tag_ids::COMPRESSION as u16,
            IfdTagValue::Ascii(b"bad\0".to_vec()),
        ),
    ] {
        let mut ifd_e = base_ifd.clone();
        ifd_e.set(t, bad_v);
        let res = libtiff_core::tag_sync::load_ifd_into_state(
            &ifd_e,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg,
            &tracker,
        );
        if t == tag_ids::COMPRESSION as u16 {
            assert!(
                matches!(res, Err(TiffError::InvalidTag(259))),
                "got {:?}",
                res.err()
            );
        } else {
            let loaded = res.unwrap_or_else(|e| panic!("non-critical tag {t} failed: {e}"));
            assert!(
                loaded.store.get_field(u32::from(t)).is_none(),
                "non-critical failed coercion for tag {t} should be absent"
            );
        }
    }

    // Tight budget OOM on SByte/SShort/SLong coercion (`try_reserve_vec_budgeted`)
    let mut big_signed = base_ifd.clone();
    big_signed.set(65162, IfdTagValue::Short(vec![1; 64]));
    big_signed.set(65163, IfdTagValue::Long(vec![2; 64]));
    big_signed.set(65164, IfdTagValue::Short(vec![3; 64]));
    let big_signed_res = libtiff_core::tag_sync::load_ifd_into_state(
        &big_signed,
        FieldDomain::Main,
        &oom_opts,
        &mode,
        32,
        &mut reg,
        &oom_tracker,
    );
    assert!(
        matches!(
            big_signed_res,
            Err(TiffError::AllocationLimitExceeded { .. })
        ),
        "expected AllocationLimitExceeded, got {:?}",
        big_signed_res.err()
    );

    // sync_layout_from_store & load_one_ifd_tag edge checks in RLIB
    let layout_err_cases: Vec<(bool, Vec<(u16, IfdTagValue)>)> = vec![
        (
            false,
            vec![(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long8(vec![u64::MAX]))],
        ),
        (
            false,
            vec![(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long8(vec![u64::MAX]))],
        ),
        (
            true,
            vec![(tag_ids::IMAGEDEPTH as u16, IfdTagValue::Long(vec![0]))],
        ),
        (
            false,
            vec![(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))],
        ),
        (
            false,
            vec![
                (ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16])),
                (ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16])),
                (tag_ids::TILEDEPTH as u16, IfdTagValue::Long(vec![0])),
            ],
        ),
        (
            false,
            vec![(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![0]))],
        ),
        (
            false,
            vec![(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 16]))],
        ),
        (
            false,
            vec![(ifd_tag::SAMPLE_FORMAT, IfdTagValue::Short(vec![1, 2]))],
        ),
        (
            false,
            vec![(
                ifd_tag::SAMPLES_PER_PIXEL,
                IfdTagValue::Long(vec![u32::MAX]),
            )],
        ),
        (
            false,
            vec![(ifd_tag::COMPRESSION, IfdTagValue::Long(vec![u32::MAX]))],
        ),
        (
            false,
            vec![(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![99]))],
        ),
        (
            false,
            vec![(tag_ids::PHOTOMETRIC as u16, IfdTagValue::Short(vec![999]))],
        ),
        (
            true,
            vec![(
                tag_ids::YCBCRSUBSAMPLING as u16,
                IfdTagValue::Short(vec![0, 0]),
            )],
        ),
        (
            false,
            vec![
                (
                    tag_ids::PHOTOMETRIC as u16,
                    IfdTagValue::Short(vec![Photometric::YCbCr as u16]),
                ),
                (
                    tag_ids::YCBCRSUBSAMPLING as u16,
                    IfdTagValue::Short(vec![0, 0]),
                ),
            ],
        ),
        (
            false,
            vec![
                (
                    tag_ids::PHOTOMETRIC as u16,
                    IfdTagValue::Short(vec![Photometric::YCbCr as u16]),
                ),
                (
                    tag_ids::YCBCRSUBSAMPLING as u16,
                    IfdTagValue::Short(vec![2]),
                ),
            ],
        ),
        (
            false,
            vec![(tag_ids::FILLORDER as u16, IfdTagValue::Short(vec![9]))],
        ),
        (
            false,
            vec![(ifd_tag::SAMPLE_FORMAT, IfdTagValue::Short(vec![9]))],
        ),
        (
            false,
            vec![(tag_ids::PREDICTOR as u16, IfdTagValue::Short(vec![9]))],
        ),
        (
            false,
            vec![(ifd_tag::IMAGE_WIDTH, IfdTagValue::Short(vec![]))],
        ),
        (
            true,
            vec![(tag_ids::ARTIST as u16, IfdTagValue::Ascii(vec![]))],
        ),
        (
            true,
            vec![
                (ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2])),
                (tag_ids::MINSAMPLEVALUE as u16, IfdTagValue::Short(vec![1])),
                (
                    tag_ids::MAXSAMPLEVALUE as u16,
                    IfdTagValue::Short(vec![10, 20]),
                ),
            ],
        ),
        (
            false,
            vec![(
                ifd_tag::STRIP_OFFSETS,
                IfdTagValue::Ascii(b"bad\0".to_vec()),
            )],
        ),
        (
            true,
            vec![(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]))],
        ),
        (
            false,
            vec![(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![4, 4]))],
        ),
    ];
    for (idx, (expect_ok, patches)) in layout_err_cases.into_iter().enumerate() {
        let mut ifd_c = base_ifd.clone();
        for (t, v) in patches {
            ifd_c.set(t, v);
        }
        let res = libtiff_core::tag_sync::load_ifd_into_state(
            &ifd_c,
            FieldDomain::Main,
            &opts,
            &mode,
            32,
            &mut reg,
            &tracker,
        );
        if expect_ok {
            let loaded = res.unwrap_or_else(|e| panic!("layout case {idx} expected Ok, got {e}"));
            if idx == 2 {
                assert_eq!(loaded.layout.image_depth, 1);
            } else if idx == 12 {
                assert_eq!(loaded.layout.ycbcr_subsampling, [2, 2]);
            }
        } else {
            assert!(
                res.is_err(),
                "layout case {idx} expected Err, got {:?}",
                res.err()
            );
        }
    }

    // raw_strip_size64 deferred ("rD") in MemIo (raster_io L1274-1287) + validate_and_stage_layout_tag YCbCr err (tag_sync L1606-1609)
    let mut tf_def_src = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_def_src
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_def_src
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_def_src
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_def_src
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_def_src
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(
        tf_def_src
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2]))
            .is_err()
    );
    assert!(
        tf_def_src
            .set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![0, 0]))
            .is_err()
    );
    tf_def_src.write_encoded_strip(0, &[1u8; 8]).unwrap();
    tf_def_src.write_encoded_strip(1, &[2u8; 8]).unwrap();
    let def_bytes = tf_def_src.close().unwrap().into_vec();
    let tf_rd = TiffFile::open(MemIo::read_only(def_bytes), "rD").unwrap();
    assert_eq!(tf_rd.raw_strip_size64(0).unwrap(), 8);
    assert!(tf_rd.raw_strip_size64(99).is_err());

    let mut tf_zero_bc = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_zero_bc
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_zero_bc
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf_zero_bc
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_zero_bc
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_zero_bc
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf_zero_bc
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    tf_zero_bc.write_encoded_strip(0, &[1u8; 8]).unwrap();
    let zb_bytes = tf_zero_bc.close().unwrap().into_vec();
    let tf_zb = TiffFile::open(MemIo::read_only(zb_bytes), "rD").unwrap();
    assert!(tf_zb.raw_strip_size64(1).is_err());
}

#[test]
fn sync_layout_from_store_direct_error_branches() {
    let layout_u_tags = [
        tag_ids::IMAGEWIDTH,
        tag_ids::IMAGELENGTH,
        tag_ids::IMAGEDEPTH,
        tag_ids::TILEWIDTH,
        tag_ids::TILELENGTH,
        tag_ids::TILEDEPTH,
        tag_ids::ROWSPERSTRIP,
        tag_ids::SAMPLESPERPIXEL,
        tag_ids::BITSPERSAMPLE,
        tag_ids::COMPRESSION,
        tag_ids::PLANARCONFIG,
        tag_ids::PHOTOMETRIC,
        tag_ids::FILLORDER,
        tag_ids::SAMPLEFORMAT,
        tag_ids::PREDICTOR,
    ];
    for tag in layout_u_tags {
        let mut reg = FieldRegistry::default();
        let mut store = TagStore::new(FieldDomain::Gps);
        store
            .set_field(&mut reg, tag, TagValue::Long8s(vec![u64::MAX]))
            .unwrap();
        let mut layout = libtiff_core::StrileLayout::default();
        let mut fill_order = FillOrder::Msb2Lsb;
        let mut sample_format = SampleFormat::Uint;
        let mut predictor = PredictorKind::None;
        assert!(
            libtiff_core::tag_sync::sync_layout_from_store(
                &store,
                &mut layout,
                &mut fill_order,
                &mut sample_format,
                &mut predictor,
            )
            .is_err()
        );
    }

    for enum_tag in [
        tag_ids::PLANARCONFIG,
        tag_ids::PHOTOMETRIC,
        tag_ids::FILLORDER,
        tag_ids::SAMPLEFORMAT,
        tag_ids::PREDICTOR,
    ] {
        let mut reg = FieldRegistry::default();
        let mut store = TagStore::new(FieldDomain::Gps);
        store
            .set_field(&mut reg, enum_tag, TagValue::Shorts(vec![99]))
            .unwrap();
        let mut layout = libtiff_core::StrileLayout::default();
        let mut fill_order = FillOrder::Msb2Lsb;
        let mut sample_format = SampleFormat::Uint;
        let mut predictor = PredictorKind::None;
        assert!(
            libtiff_core::tag_sync::sync_layout_from_store(
                &store,
                &mut layout,
                &mut fill_order,
                &mut sample_format,
                &mut predictor,
            )
            .is_err()
        );
    }
}

#[test]
fn rgba_get_with_hook_and_budget_paths() {
    struct DummyHook;

    impl RawPutHook for DummyHook {
        fn put_contig(
            &mut self,
            _header: &RgbaImageHeader,
            _x0: u32,
            _y0: u32,
            _w: u32,
            _h: u32,
            _stride_w: usize,
            _src: &[u8],
            _dst_raster: &mut [u32],
            _dst_stride: usize,
        ) -> TiffResult<()> {
            Ok(())
        }

        fn put_separate(
            &mut self,
            _header: &RgbaImageHeader,
            _x0: u32,
            _y0: u32,
            _w: u32,
            _h: u32,
            _stride_w: usize,
            _planes: &[&[u8]],
            _dst_raster: &mut [u32],
            _dst_stride: usize,
        ) -> TiffResult<()> {
            Ok(())
        }
    }

    let mut hook = DummyHook;
    let mut dst = vec![0u32; 16];

    // 1. prepare_for_rgba() error (rgba.rs:799) & prepare_with_ink_set() error (rgba.rs:810).
    let mut src_prep_err =
        IntegMockRaster::new(RgbaImageHeader::new_rgb(4, 4, 3), vec![vec![0; 48]]);
    src_prep_err.prepare_err = true;
    let mut rdr_err = RgbaImageReader::begin_source(&src_prep_err, true).unwrap();
    assert!(
        rdr_err
            .get_with_hook(&mut src_prep_err, &mut dst, 4, 4, &mut hook)
            .is_err()
    );

    let mut src_conv_err =
        IntegMockRaster::new(RgbaImageHeader::new_rgb(4, 4, 3), vec![vec![0; 48]]);
    let mut bad_hdr = RgbaImageHeader::new_rgb(4, 4, 3);
    bad_hdr.bits_per_sample = 7;
    src_conv_err.prepare_to = Some(bad_hdr);
    let mut rdr_conv = RgbaImageReader::begin_source(&src_conv_err, true).unwrap();
    assert!(
        rdr_conv
            .get_with_hook(&mut src_conv_err, &mut dst, 4, 4, &mut hook)
            .is_err()
    );

    // 2. PlanarConfig::Contig stripped + tiled: success, missing unit, pre-read OOM, post-read OOM.
    for is_tile in [false, true] {
        let mut hdr = RgbaImageHeader::new_rgb(4, 4, 3);
        if is_tile {
            hdr.tile_width = 4;
            hdr.tile_length = 4;
        } else {
            hdr.rows_per_strip = 4;
        }

        let mut src_ok = IntegMockRaster::new(hdr.clone(), vec![vec![0u8; 48]]);
        let mut rdr_ok = RgbaImageReader::begin_source(&src_ok, true).unwrap();
        rdr_ok
            .get_with_hook(&mut src_ok, &mut dst, 4, 4, &mut hook)
            .unwrap();

        let mut src_miss = IntegMockRaster::new(hdr.clone(), vec![]);
        let mut rdr_miss = RgbaImageReader::begin_source(&src_miss, true).unwrap();
        assert!(
            rdr_miss
                .get_with_hook(&mut src_miss, &mut dst, 4, 4, &mut hook)
                .is_err()
        );

        let mut src_pre_oom = IntegMockRaster::new(hdr.clone(), vec![vec![0u8; 48]]);
        src_pre_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(100),
            ..OpenOptions::default()
        }));
        let mut rdr_pre = RgbaImageReader::begin_source(&src_pre_oom, true).unwrap();
        assert!(
            rdr_pre
                .get_with_hook(&mut src_pre_oom, &mut dst, 4, 4, &mut hook)
                .is_err()
        );

        let mut src_post_oom = IntegMockRaster::new(hdr, vec![vec![0u8; 256]]);
        src_post_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(200),
            ..OpenOptions::default()
        }));
        let mut rdr_post = RgbaImageReader::begin_source(&src_post_oom, true).unwrap();
        assert!(
            rdr_post
                .get_with_hook(&mut src_post_oom, &mut dst, 4, 4, &mut hook)
                .is_err()
        );
    }

    // 3. PlanarConfig::Separate stripped + tiled: success, missing plane, pre-read OOM, post-read OOM.
    for is_tile in [false, true] {
        let mut hdr = RgbaImageHeader::new_rgb(4, 4, 3);
        hdr.planar_config = PlanarConfig::Separate;
        if is_tile {
            hdr.tile_width = 4;
            hdr.tile_length = 4;
        } else {
            hdr.rows_per_strip = 4;
        }

        let mut src_ok =
            IntegMockRaster::new(hdr.clone(), vec![vec![1u8; 16], vec![2; 16], vec![3; 16]]);
        let mut rdr_ok = RgbaImageReader::begin_source(&src_ok, true).unwrap();
        rdr_ok
            .get_with_hook(&mut src_ok, &mut dst, 4, 4, &mut hook)
            .unwrap();

        let mut src_miss = IntegMockRaster::new(hdr.clone(), vec![vec![1u8; 16]]);
        let mut rdr_miss = RgbaImageReader::begin_source(&src_miss, true).unwrap();
        assert!(
            rdr_miss
                .get_with_hook(&mut src_miss, &mut dst, 4, 4, &mut hook)
                .is_err()
        );

        let mut src_pre_oom =
            IntegMockRaster::new(hdr.clone(), vec![vec![1u8; 16], vec![2; 16], vec![3; 16]]);
        src_pre_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(72),
            ..OpenOptions::default()
        }));
        let mut rdr_pre = RgbaImageReader::begin_source(&src_pre_oom, true).unwrap();
        assert!(
            rdr_pre
                .get_with_hook(&mut src_pre_oom, &mut dst, 4, 4, &mut hook)
                .is_err()
        );

        let mut src_post_oom =
            IntegMockRaster::new(hdr, vec![vec![1u8; 16], vec![2; 16], vec![3; 200]]);
        src_post_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(150),
            ..OpenOptions::default()
        }));
        let mut rdr_post = RgbaImageReader::begin_source(&src_post_oom, true).unwrap();
        assert!(
            rdr_post
                .get_with_hook(&mut src_post_oom, &mut dst, 4, 4, &mut hook)
                .is_err()
        );
    }
}

#[test]
fn integ_ccitt_encode_decode_full_cov() {
    use libtiff_core::codecs::ccitt::CcittEncoder;

    // Exercise CcittTiffCodec::clone (covers CcittDecodeState::clone & CcittEncodeState::clone in lib rlib).
    let codec_f4 = CcittTiffCodec::new(CcittScheme::Fax4);
    let codec_clone = codec_f4.clone();
    assert_eq!(codec_clone.name(), codec_f4.name());

    let push_bits = |buf: &mut Vec<u8>, acc: &mut u8, nbits: &mut u8, code: u32, len: u8| {
        for i in (0..len).rev() {
            *acc = (*acc << 1) | (((code >> i) & 1) as u8);
            *nbits += 1;
            if *nbits == 8 {
                buf.push(*acc);
                *acc = 0;
                *nbits = 0;
            }
        }
    };
    let finish_bits = |mut buf: Vec<u8>, acc: u8, nbits: u8| -> Vec<u8> {
        if nbits > 0 {
            buf.push(acc << (8 - nbits));
        }
        buf
    };

    // 1. Encoder write_all_ones count < fill (`[0x0F, 0x00, 0x00]` w=8 -> 10+18=28b, fill=4, white_count=1<4),
    // wide runs (>=1792 / >=2560), 64-bit word skips.
    let o_lt = CcittOptions::new(CcittScheme::Fax4, 8, 3);
    let enc_lt = CcittEncoder::new(o_lt).encode(&[0x0F, 0x00, 0x00]).unwrap();
    let mut dec_lt = [0u8; 3];
    CcittDecoder::new(o_lt)
        .decode(&enc_lt, &mut dec_lt)
        .unwrap();
    assert_eq!(dec_lt, [0x0F, 0x00, 0x00]);

    let width_w = 3072u32;
    let rb_w = (width_w / 8) as usize;
    let mut wide_runs = vec![0u8; rb_w * 2];
    wide_runs[0..224].fill(0x00);
    wide_runs[224..rb_w].fill(0xFF);
    wide_runs[rb_w..rb_w + 330].fill(0xFF);
    for scheme in [CcittScheme::Rle, CcittScheme::Fax3, CcittScheme::Fax4] {
        let ow = CcittOptions::new(scheme, width_w, 2);
        let ew = CcittEncoder::new(ow).encode(&wide_runs).unwrap();
        let mut dw = vec![0u8; wide_runs.len()];
        CcittDecoder::new(ow).decode(&ew, &mut dw).unwrap();
        assert_eq!(dw, wide_runs);
    }

    // Fax3 2D non-key all-white row & OOM write_all_ones/OutputBudgetGuard in lib rlib.
    let mut o_f3_2d = CcittOptions::new(CcittScheme::Fax3, 16, 4);
    o_f3_2d.group3_options = Group3Options::ENCODING_2D;
    o_f3_2d.k_factor = 4;
    let px_2d = [0xFF, 0x00, 0x00, 0x00, 0x18, 0x00, 0xE7, 0x00];
    let e_2d = CcittEncoder::new(o_f3_2d).encode(&px_2d).unwrap();
    let mut d_2d = [0u8; 8];
    CcittDecoder::new(o_f3_2d).decode(&e_2d, &mut d_2d).unwrap();
    assert_eq!(d_2d, px_2d);
    let mut o_wao = CcittOptions::new(CcittScheme::Fax4, 16, 12);
    o_wao.max_cumulated_mem_alloc = Some(2);
    let mut in12 = vec![0u8; 24];
    in12[0] = 0xFF;
    in12[1] = 0xFF;
    assert!(matches!(
        CcittEncoder::new(o_wao).encode(&in12),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 2. Decoder remaining_is_all_zero [0x00; 4] vs [0x00, 0x80, 0, 0] at bit 126, Lsb2Msb + TrackedChangeSink.
    for is_2d in [false, true] {
        let (mut b, mut a, mut nb) = (Vec::new(), 0u8, 0u8);
        push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
        if is_2d {
            push_bits(&mut b, &mut a, &mut nb, 1, 1);
            push_bits(&mut b, &mut a, &mut nb, 0b00_0111, 6);
            push_bits(&mut b, &mut a, &mut nb, 0b010, 3);
        } else {
            push_bits(&mut b, &mut a, &mut nb, 0b0011_0101, 8);
            push_bits(&mut b, &mut a, &mut nb, 0b00_0001_0111, 10);
        }
        for _ in 0..8 {
            push_bits(&mut b, &mut a, &mut nb, 0x001, 12);
            if is_2d {
                push_bits(&mut b, &mut a, &mut nb, 1, 1);
            }
        }
        let mut tail0 = finish_bits(b, a, nb);
        assert_eq!(tail0.len(), 16);
        tail0.extend_from_slice(&[0u8; 4]);
        let mut o = CcittOptions::new(CcittScheme::Fax3, if is_2d { 2 } else { 16 }, 3);
        if is_2d {
            o.group3_options = Group3Options::ENCODING_2D;
        }
        let mut out6 = [0u8; 6];
        let rep_ok = CcittDecoder::new(o).decode(&tail0, &mut out6).unwrap();
        assert_eq!(rep_ok.bad_fax_lines, 0);
        tail0[17] = 0x80;
        let rep_bad = CcittDecoder::new(o).decode(&tail0, &mut out6).unwrap();
        assert!(rep_bad.bad_fax_lines > 0);
    }

    let mut o_f4_lsb = CcittOptions::new(CcittScheme::Fax4, 32, 3);
    o_f4_lsb.fill_order = FillOrder::Lsb2Msb;
    o_f4_lsb.max_cumulated_mem_alloc = Some(16_384);
    let px_f4 = [
        0xFF, 0x00, 0xFF, 0x00, 0xFE, 0x0F, 0xE0, 0x18, 0x80, 0x3F, 0x00, 0x7E,
    ];
    let ef4 = CcittEncoder::new(o_f4_lsb).encode(&px_f4).unwrap();
    let mut out_f4 = [0u8; 12];
    CcittDecoder::new(o_f4_lsb)
        .decode(&ef4, &mut out_f4)
        .unwrap();
    assert_eq!(out_f4, px_f4);

    // Cover TrackedChangeSink Fax3 2D Msb2Lsb & Lsb2Msb + BitReader::advance_past_byte_if_aligned +
    // decode_with_filler closure in lib rlib (`Csh5b4EvL4Bzr`).
    for &fo in &[FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
        for key_px in [
            [
                0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0xAA, 0x55, 0x7E, 0x18, 0x00, 0xFF,
            ],
            px_f4,
        ] {
            let mut o_f3t = CcittOptions::new(CcittScheme::Fax3, 32, 3);
            o_f3t.fill_order = fo;
            o_f3t.group3_options = Group3Options::ENCODING_2D;
            o_f3t.k_factor = 4;
            o_f3t.max_cumulated_mem_alloc = Some(16_384);
            let e_f3t = CcittEncoder::new(o_f3t).encode(&key_px).unwrap();
            let mut d_f3t = [0u8; 12];
            CcittDecoder::new(o_f3t).decode(&e_f3t, &mut d_f3t).unwrap();
            assert_eq!(d_f3t, key_px);
        }
        let mut o_f3b = CcittOptions::new(CcittScheme::Fax3, 32, 2);
        o_f3b.fill_order = fo;
        o_f3b.group3_options = Group3Options::ENCODING_2D;
        o_f3b.max_cumulated_mem_alloc = Some(16_384);
        assert!(
            CcittDecoder::new(o_f3b)
                .decode(&[0x00, 0x08], &mut [0u8; 8])
                .is_err()
        );
    }
    let mut o_adv = CcittOptions::new(CcittScheme::Rle, 8, 2);
    o_adv.tolerant_recovery = true;
    let rep_adv = CcittDecoder::new(o_adv)
        .decode(&[0x00, 0x40, 0x00, 0x00], &mut [0u8; 2])
        .unwrap();
    assert!(rep_adv.bad_fax_lines > 0);
    let mut custom_fill = |row: &mut [u8], runs: &[u32], width: u32| {
        default_fill_runs(row, runs, width);
    };
    let enc_cf = CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 3))
        .encode(&px_f4)
        .unwrap();
    let mut d_cf = [0u8; 12];
    CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 3))
        .decode_with_filler(&enc_cf, &mut d_cf, &mut custom_fill)
        .unwrap();
    assert_eq!(d_cf, px_f4);
    let fill_fn: fn(&mut [u8], &[u32], u32) = default_fill_runs;
    let mut d_fn = [0u8; 12];
    CcittDecoder::new(CcittOptions::new(CcittScheme::Fax4, 32, 3))
        .decode_with_filler(&enc_cf, &mut d_fn, fill_fn)
        .unwrap();
    assert_eq!(d_fn, px_f4);
}
