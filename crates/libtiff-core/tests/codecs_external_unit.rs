// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit and integration tests for built-in external TIFF codecs
//! (`AdobeDeflate`, `Deflate`, `JPEG`, `OJPEG`, `ISO JBIG`, `LERC`, `LZMA`, `ZSTD`, `WEBP`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::cast_lossless
)]

use jbig1_rs::bih::options as jbig_options;
use jpeg_rs::{
    ColorSpace, EncodeConfig, EncodingMode, Subsampling, TablesMode, encode_tables_only, encode_u8,
    encode_with_tables_u8,
};
use lerc_rs::{CodecVersion, encode as lerc_encode_raw};
use libtiff_core::deflate::{DEFLATE_SUBCODEC_LIBDEFLATE, DEFLATE_SUBCODEC_ZLIB};
use libtiff_core::jpeg::{
    JPEGCOLORMODE_RAW, JPEGCOLORMODE_RGB, JPEGPROC_BASELINE, JPEGPROC_LOSSLESS,
    JPEGTABLESMODE_HUFF, JPEGTABLESMODE_QUANT,
};
use libtiff_core::{
    ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind, SampleFormat,
    TiffError, compression,
};
use libtiff_core::{Codec, CodecParams};
use libtiff_core::{
    CodecOptionValue, ContainerFormat, IfdReadOptions, MemIo, RasterCodec, RasterCodecRegistry,
    StrileLayout, TagValue, TiffFile, tag_ids,
};
use libtiff_core::{
    DeflateCodec, JbigCodec, JpegCodec, LercCodec, LzmaCodec, OjpegCodec, WebpCodec, ZstdCodec,
    prepare_ojpeg_from_file, register_external_codecs, register_external_codecs_on_file,
};
use lzma2_rs::PRESET_EXTREME;

fn build_le_ifd_tiff_single_strip(
    width: u32,
    height: u32,
    spp: u16,
    bps: u16,
    photometric: u16,
    comp: u16,
    strip: &[u8],
    extra_entries: &[(u16, u16, u32, Vec<u8>)],
) -> Vec<u8> {
    // Classic LE TIFF layout: [8B hdr][IFD][extra tag out-of-line data][strip bytes]
    // Keep it ultra-simple: put strip + out-of-line blobs first, then IFD at the end!
    let mut file = Vec::new();
    file.extend_from_slice(b"II\x2A\x00");
    file.extend_from_slice(&0u32.to_le_bytes()); // patched IFD offset later

    let strip_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(strip);
    let strip_bc = u32::try_from(strip.len()).unwrap();

    let mut entries: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
    let push_inline_short = |e: &mut Vec<(u16, u16, u32, [u8; 4])>, tag: u16, v: u16| {
        let b = v.to_le_bytes();
        e.push((tag, 3, 1, [b[0], b[1], 0, 0]));
    };
    let push_inline_long = |e: &mut Vec<(u16, u16, u32, [u8; 4])>, tag: u16, v: u32| {
        e.push((tag, 4, 1, v.to_le_bytes()));
    };

    push_inline_long(&mut entries, 256, width);
    push_inline_long(&mut entries, 257, height);
    if spp == 1 {
        push_inline_short(&mut entries, 258, bps);
    } else {
        let off = u32::try_from(file.len()).unwrap();
        for _ in 0..spp {
            file.extend_from_slice(&bps.to_le_bytes());
        }
        entries.push((258, 3, u32::from(spp), off.to_le_bytes()));
    }
    push_inline_short(&mut entries, 259, comp);
    push_inline_short(&mut entries, 262, photometric);
    push_inline_long(&mut entries, 273, strip_off);
    push_inline_short(&mut entries, 277, spp);
    push_inline_long(&mut entries, 278, height);
    push_inline_long(&mut entries, 279, strip_bc);
    push_inline_short(&mut entries, 284, 1);

    for (tag, ty, count, raw) in extra_entries {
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
    file.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    file
}

fn new_mem_tiff(w: u32, h: u32, rps: u32, comp: u16, format: ContainerFormat) -> TiffFile<MemIo> {
    let mut tf = TiffFile::create(MemIo::new(), format, OpenOptions::default()).unwrap();
    register_external_codecs_on_file(&mut tf);
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tf
}

#[test]
fn registry_and_codec_option_surface() {
    let mut reg = RasterCodecRegistry::with_builtins();
    register_external_codecs(&mut reg);

    for scheme in [
        compression::OJPEG,
        compression::JPEG,
        compression::ADOBE_DEFLATE,
        compression::DEFLATE,
        compression::JBIG,
        compression::LERC,
        compression::LZMA,
        compression::ZSTD,
        compression::WEBP,
        compression::NONE,
        compression::LZW,
        compression::PACKBITS,
    ] {
        assert!(reg.is_codec_configured(scheme), "scheme {scheme} missing");
    }

    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf);
    for &(scheme, name, _) in libtiff_core::EXTERNAL_CODEC_SPECS {
        let info = tf.find_codec(scheme).unwrap();
        assert_eq!(info.name, name);
    }
}

#[test]
fn deflate_subcodecs_levels_errors_and_tiff_roundtrip() {
    for mut codec in [
        DeflateCodec::adobe_deflate(),
        DeflateCodec::legacy_deflate(),
    ] {
        assert!(!format!("{codec:?}").is_empty());
        assert_eq!(
            codec.get_option(tag_ids::ZIPQUALITY),
            Some(CodecOptionValue::I32(-1))
        );
        assert_eq!(
            codec.get_option(tag_ids::DEFLATE_SUBCODEC),
            Some(CodecOptionValue::I32(DEFLATE_SUBCODEC_LIBDEFLATE))
        );
        assert_eq!(codec.get_option(tag_ids::IMAGEWIDTH), None);
        assert!(
            !codec
                .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(8))
                .unwrap()
        );

        assert!(
            codec
                .set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(-2))
                .is_err()
        );
        assert!(
            codec
                .set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(13))
                .is_err()
        );
        assert!(
            codec
                .set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::Bytes(vec![]))
                .is_err()
        );
        assert!(
            codec
                .set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(2))
                .is_err()
        );
        assert!(
            codec
                .set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::Bytes(vec![]))
                .is_err()
        );

        let params = CodecParams::for_strip(codec.scheme(), 16, 4, 8, 1).unwrap();
        let src: Vec<u8> = (0..64usize).map(|i| (i * 11 % 251) as u8).collect();
        for subcodec in [DEFLATE_SUBCODEC_LIBDEFLATE, DEFLATE_SUBCODEC_ZLIB] {
            for q in [-1, 1, 6, 9, 12] {
                assert!(
                    codec
                        .set_option(tag_ids::DEFLATE_SUBCODEC, &CodecOptionValue::I32(subcodec))
                        .unwrap()
                );
                assert!(
                    codec
                        .set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(q))
                        .unwrap()
                );
                codec.setup_encode(&params).unwrap();
                codec.pre_encode(&params, 0).unwrap();
                let mut enc = Vec::new();
                codec.encode_strip_or_tile(&params, &src, &mut enc).unwrap();
                codec.post_encode(&params, &mut enc).unwrap();

                codec.setup_decode(&params).unwrap();
                codec.pre_decode(&params, 0).unwrap();
                let mut dec = vec![0u8; src.len()];
                assert_eq!(
                    codec.decode_strip_or_tile(&params, &enc, &mut dec).unwrap(),
                    src.len()
                );
                assert_eq!(dec, src);

                if subcodec == DEFLATE_SUBCODEC_LIBDEFLATE {
                    let mut trailing = enc.clone();
                    trailing.push(0xAA);
                    assert_eq!(
                        codec
                            .decode_strip_or_tile(&params, &trailing, &mut dec)
                            .unwrap(),
                        src.len()
                    );
                    assert_eq!(dec, src);
                }
            }
        }
        assert!(
            codec
                .decode_strip_or_tile(&params, &[0x00, 0x01], &mut [0u8; 64])
                .is_err()
        );
        let mut short_params = params.clone();
        short_params.open_options.max_single_mem_alloc = Some(16);
        assert!(matches!(
            codec.decode_strip_or_tile(&short_params, &[0x78, 0x9C], &mut [0u8; 64]),
            Err(TiffError::AllocationLimitExceeded { .. })
        ));
        codec.cleanup();
    }

    // TiffFile strips + tiles + Predictor=2 + BigEndian
    let mut tf = new_mem_tiff(
        16,
        8,
        4,
        compression::ADOBE_DEFLATE,
        ContainerFormat::classic_be(),
    );
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    tf.set_field(
        tag_ids::PREDICTOR,
        TagValue::Shorts(vec![PredictorKind::Horizontal as u16]),
    )
    .unwrap();
    tf.set_field(tag_ids::ZIPQUALITY, TagValue::SLongs(vec![5]))
        .unwrap();
    tf.set_field(
        tag_ids::DEFLATE_SUBCODEC,
        TagValue::SLongs(vec![DEFLATE_SUBCODEC_ZLIB]),
    )
    .unwrap();
    let strip0: Vec<u8> = (0..128usize).map(|i| (i * 5) as u8).collect();
    tf.write_encoded_strip(0, &strip0).unwrap();
    tf.write_encoded_strip(1, &strip0).unwrap();
    let io = tf.close().unwrap();

    let mut rt =
        TiffFile::open_with_options(io, "r", OpenOptions::default(), IfdReadOptions::default())
            .unwrap();
    register_external_codecs_on_file(&mut rt);
    rt.set_directory(0).unwrap();
    let mut out = vec![0u8; 128];
    rt.read_encoded_strip(0, &mut out).unwrap();
    assert_eq!(out, strip0);
    rt.read_encoded_strip(1, &mut out).unwrap();
    assert_eq!(out, strip0);
}

#[test]
fn lzma_and_zstd_presets_limits_and_roundtrips() {
    let mut lzma = LzmaCodec::default();
    assert_eq!(lzma.name(), "LZMA");
    assert!(
        !lzma
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(lzma.get_option(tag_ids::IMAGEWIDTH), None);
    assert!(
        lzma.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        lzma.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(10))
            .is_err()
    );
    assert!(
        lzma.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U32(0x100))
            .is_err()
    );
    assert!(
        lzma.set_option(
            tag_ids::LZMAPRESET,
            &CodecOptionValue::I32((PRESET_EXTREME | 6).cast_signed()),
        )
        .unwrap()
    );
    assert_eq!(
        lzma.get_option(tag_ids::LZMAPRESET),
        Some(CodecOptionValue::U32(PRESET_EXTREME | 6))
    );

    let params = CodecParams::for_strip(compression::LZMA, 32, 4, 8, 1).unwrap();
    let src: Vec<u8> = (0..128usize).map(|i| (i * 7 % 199) as u8).collect();
    lzma.setup_encode(&params).unwrap();
    lzma.pre_encode(&params, 0).unwrap();
    let mut enc = Vec::new();
    lzma.encode_strip_or_tile(&params, &src, &mut enc).unwrap();
    lzma.post_encode(&params, &mut enc).unwrap();
    lzma.setup_decode(&params).unwrap();
    lzma.pre_decode(&params, 0).unwrap();
    let mut dec = vec![0u8; src.len()];
    assert_eq!(
        lzma.decode_strip_or_tile(&params, &enc, &mut dec).unwrap(),
        src.len()
    );
    assert_eq!(dec, src);
    assert!(
        lzma.decode_strip_or_tile(&params, &enc, &mut [0u8; 8])
            .is_err()
    );
    assert!(
        lzma.decode_strip_or_tile(&params, b"badxz", &mut dec)
            .is_err()
    );
    let mut cap_params = params.clone();
    cap_params.open_options.max_single_mem_alloc = Some(4096);
    assert!(
        lzma.decode_strip_or_tile(&cap_params, &enc, &mut dec)
            .is_ok()
    );
    cap_params.open_options.max_single_mem_alloc = Some(10);
    assert!(
        lzma.decode_strip_or_tile(&cap_params, &enc, &mut dec)
            .is_err()
    );
    lzma.cleanup();

    let mut zstd = ZstdCodec::default();
    assert_eq!(zstd.name(), "ZSTD");
    assert!(
        !zstd
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(zstd.get_option(tag_ids::IMAGEWIDTH), None);
    assert!(
        zstd.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        zstd.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(-99))
            .is_err()
    );
    assert!(
        zstd.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(99))
            .is_err()
    );
    for lvl in [-3, 0, 3, 9, 19] {
        assert!(
            zstd.set_option(tag_ids::ZSTD_LEVEL, &CodecOptionValue::I32(lvl))
                .unwrap()
        );
        assert_eq!(
            zstd.get_option(tag_ids::ZSTD_LEVEL),
            Some(CodecOptionValue::I32(lvl))
        );
        let zparams = CodecParams::for_strip(compression::ZSTD, 32, 4, 8, 1).unwrap();
        zstd.setup_encode(&zparams).unwrap();
        zstd.pre_encode(&zparams, 0).unwrap();
        let mut zenc = Vec::new();
        zstd.encode_strip_or_tile(&zparams, &src, &mut zenc)
            .unwrap();
        zstd.post_encode(&zparams, &mut zenc).unwrap();
        zstd.setup_decode(&zparams).unwrap();
        zstd.pre_decode(&zparams, 0).unwrap();
        let mut zdec = vec![0u8; src.len()];
        assert_eq!(
            zstd.decode_strip_or_tile(&zparams, &zenc, &mut zdec)
                .unwrap(),
            src.len()
        );
        assert_eq!(zdec, src);
        assert!(
            zstd.decode_strip_or_tile(&zparams, &zenc, &mut [0u8; 4])
                .is_err()
        );
    }
    let mut zcap = CodecParams::for_strip(compression::ZSTD, 32, 4, 8, 1).unwrap();
    assert!(
        zstd.decode_strip_or_tile(&zcap, b"notzstd", &mut dec)
            .is_err()
    );
    zcap.open_options.max_single_mem_alloc = Some(16);
    assert!(zstd.decode_strip_or_tile(&zcap, b"x", &mut dec).is_err());
    zstd.cleanup();
}

#[test]
fn jbig_fill_order_options_and_tiff_strips() {
    let mut jbig = JbigCodec::default();
    assert_eq!(jbig.name(), "ISO JBIG");
    assert!(jbig.handles_fill_order_internally());
    assert!(
        !jbig
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(jbig.get_option(tag_ids::IMAGEWIDTH), None);
    assert!(
        jbig.set_option(tag_ids::JBIGOPTIONS, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        jbig.set_option(
            tag_ids::JBIGOPTIONS,
            &CodecOptionValue::U32(u32::from(jbig_options::TPBON | jbig_options::LRLTWO)),
        )
        .unwrap()
    );
    assert_eq!(
        jbig.get_option(tag_ids::JBIGOPTIONS),
        Some(CodecOptionValue::U32(u32::from(
            jbig_options::TPBON | jbig_options::LRLTWO
        )))
    );

    let bad = CodecParams::for_strip(compression::JBIG, 16, 4, 8, 1).unwrap();
    assert!(jbig.setup_encode(&bad).is_err());
    assert!(jbig.setup_decode(&bad).is_err());

    let src = [0xAAu8, 0x55, 0xF0, 0x0F, 0x12, 0x34, 0x56, 0x78];
    for fo in [FillOrder::Msb2Lsb, FillOrder::Lsb2Msb] {
        let mut params = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
        params.fill_order = fo;
        jbig.setup_encode(&params).unwrap();
        jbig.pre_encode(&params, 0).unwrap();
        let mut enc = Vec::new();
        jbig.encode_strip_or_tile(&params, &src, &mut enc).unwrap();
        jbig.post_encode(&params, &mut enc).unwrap();
        if fo == FillOrder::Msb2Lsb {
            assert_eq!(enc[2], 0x80);
        } else {
            assert_eq!(enc[2], 0x01);
        }
        jbig.setup_decode(&params).unwrap();
        jbig.pre_decode(&params, 0).unwrap();
        let mut dec = [0u8; 8];
        assert_eq!(
            jbig.decode_strip_or_tile(&params, &enc, &mut dec).unwrap(),
            8
        );
        assert_eq!(dec, src);
        assert!(
            jbig.decode_strip_or_tile(&params, &[0u8; 4], &mut dec)
                .is_err()
        );
        assert!(
            jbig.decode_strip_or_tile(&params, &enc, &mut [0u8; 1])
                .is_err()
        );
    }
    jbig.cleanup();

    // TiffFile single-strip JBIG round-trip + reject multi-strip/tiled encode + multi-strip decode
    {
        let mut tf_single = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        register_external_codecs_on_file(&mut tf_single);
        tf_single
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        tf_single
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![3]))
            .unwrap();
        tf_single
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![3]))
            .unwrap();
        tf_single
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_single
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        tf_single
            .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
            .unwrap();
        tf_single
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::JBIG]),
            )
            .unwrap();
        let single_in = [0xA5, 0x5A, 0xFF, 0x00, 0x11, 0x22];
        tf_single.write_encoded_strip(0, &single_in).unwrap();
        let io_single = tf_single.close().unwrap();
        let mut rt_single = TiffFile::open(io_single, "r").unwrap();
        register_external_codecs_on_file(&mut rt_single);
        let mut single_out = [0u8; 6];
        assert_eq!(rt_single.read_encoded_strip(0, &mut single_out).unwrap(), 6);
        assert_eq!(single_out, single_in);
    }

    // Multi-strip JBIG encode is rejected, while raw multi-strip JBIG files decode cleanly.
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf);
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![3]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JBIG]),
    )
    .unwrap();
    tf.set_field(tag_ids::JBIGOPTIONS, TagValue::Longs(vec![0]))
        .unwrap();
    assert!(
        tf.write_encoded_strip(0, &[0xA5, 0x5A, 0xFF, 0x00])
            .is_err()
    );

    let mut enc0 = Vec::new();
    let mut enc1 = Vec::new();
    jbig.encode_strip_or_tile(
        &CodecParams::for_strip(compression::JBIG, 16, 2, 1, 1).unwrap(),
        &[0xA5, 0x5A, 0xFF, 0x00],
        &mut enc0,
    )
    .unwrap();
    jbig.encode_strip_or_tile(
        &CodecParams::for_strip(compression::JBIG, 16, 1, 1, 1).unwrap(),
        &[0x11, 0x22],
        &mut enc1,
    )
    .unwrap();
    tf.write_raw_strip(0, &enc0).unwrap();
    tf.write_raw_strip(1, &enc1).unwrap();
    let io = tf.close().unwrap();

    let mut rt = TiffFile::open(io, "r").unwrap();
    register_external_codecs_on_file(&mut rt);
    rt.set_directory(0).unwrap();
    let mut s0 = [0u8; 4];
    let mut s1 = [0u8; 2];
    assert_eq!(rt.read_encoded_strip(0, &mut s0).unwrap(), 4);
    assert_eq!(rt.read_encoded_strip(1, &mut s1).unwrap(), 2);
    assert_eq!(s0, [0xA5, 0x5A, 0xFF, 0x00]);
    assert_eq!(s1, [0x11, 0x22]);

    // Tiled JBIG encode is also rejected.
    let mut tf_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf_tile);
    tf_tile
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_tile
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .unwrap();
    tf_tile
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::JBIG]),
        )
        .unwrap();
    assert!(tf_tile.write_encoded_tile(0, &[0u8; 32]).is_err());
}

#[test]
fn webp_lossy_lossless_exact_and_validation() {
    let mut webp = WebpCodec::default();
    assert_eq!(webp.name(), "WEBP");
    assert!(
        !webp
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(webp.get_option(tag_ids::IMAGEWIDTH), None);
    for (tag, bad) in [
        (tag_ids::WEBP_LEVEL, CodecOptionValue::I32(-1)),
        (tag_ids::WEBP_LEVEL, CodecOptionValue::I32(101)),
        (tag_ids::WEBP_LEVEL, CodecOptionValue::Bytes(vec![])),
        (tag_ids::WEBP_LOSSLESS, CodecOptionValue::Bytes(vec![])),
        (
            tag_ids::WEBP_LOSSLESS_EXACT,
            CodecOptionValue::Bytes(vec![]),
        ),
    ] {
        assert!(webp.set_option(tag, &bad).is_err());
    }

    assert!(
        webp.set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::I32(1))
            .unwrap()
    );
    assert!(
        webp.set_option(tag_ids::WEBP_LOSSLESS_EXACT, &CodecOptionValue::I32(1))
            .unwrap()
    );
    assert!(
        webp.set_option(tag_ids::WEBP_LEVEL, &CodecOptionValue::I32(80))
            .unwrap()
    );
    assert_eq!(
        webp.get_option(tag_ids::WEBP_LOSSLESS),
        Some(CodecOptionValue::I32(1))
    );
    assert_eq!(
        webp.get_option(tag_ids::WEBP_LOSSLESS_EXACT),
        Some(CodecOptionValue::I32(1))
    );
    assert_eq!(
        webp.get_option(tag_ids::WEBP_LEVEL),
        Some(CodecOptionValue::I32(80))
    );

    // Exact RGB where alpha == 0
    let mut p4 = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 4).unwrap();
    p4.photometric = Photometric::Rgb;
    let rgba: Vec<u8> = (0..(8usize * 4))
        .flat_map(|i| [(i * 7) as u8, 42, 99, 0])
        .collect();
    webp.setup_encode(&p4).unwrap();
    webp.pre_encode(&p4, 0).unwrap();
    let mut enc4 = Vec::new();
    webp.encode_strip_or_tile(&p4, &rgba, &mut enc4).unwrap();
    webp.post_encode(&p4, &mut enc4).unwrap();
    webp.setup_decode(&p4).unwrap();
    webp.pre_decode(&p4, 0).unwrap();
    let mut dec4 = vec![0u8; rgba.len()];
    webp.decode_strip_or_tile(&p4, &enc4, &mut dec4).unwrap();
    assert_eq!(dec4, rgba);

    // Lossy RGB
    assert!(
        webp.set_option(tag_ids::WEBP_LOSSLESS, &CodecOptionValue::I32(0))
            .unwrap()
    );
    let mut p3 = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 3).unwrap();
    p3.photometric = Photometric::Rgb;
    let rgb = vec![128u8; 8 * 4 * 3];
    let mut enc3 = Vec::new();
    webp.encode_strip_or_tile(&p3, &rgb, &mut enc3).unwrap();
    let mut dec3 = vec![0u8; rgb.len()];
    webp.decode_strip_or_tile(&p3, &enc3, &mut dec3).unwrap();
    assert!(dec3.iter().all(|&v| v.abs_diff(128) <= 8));

    // Dimension / format errors (8x4 frame decoded against 4x4 strile fails)
    let p3_4x4 = CodecParams::for_strip(compression::WEBP, 4, 4, 8, 3).unwrap();
    let mut p3_4x4_rgb = p3_4x4;
    p3_4x4_rgb.photometric = Photometric::Rgb;
    assert!(
        webp.decode_strip_or_tile(&p3_4x4_rgb, &enc3, &mut [0u8; 4 * 4 * 3])
            .is_err()
    );
    let mut p_too_wide = p3.clone();
    p_too_wide.image_width = 20_000;
    assert!(webp.setup_encode(&p_too_wide).is_err());
    let mut p_bad_bps = p3.clone();
    p_bad_bps.bits_per_sample = 16;
    assert!(webp.setup_encode(&p_bad_bps).is_err());
    let mut p_bad_photo = p3.clone();
    p_bad_photo.photometric = Photometric::MinIsBlack;
    assert!(webp.setup_encode(&p_bad_photo).is_err());
    let mut p_bad_spp = p3.clone();
    p_bad_spp.samples_per_pixel = 1;
    assert!(webp.setup_encode(&p_bad_spp).is_err());
    let mut p_cap = p3.clone();
    p_cap.open_options.max_single_mem_alloc = Some(16);
    assert!(webp.decode_strip_or_tile(&p_cap, &enc3, &mut dec3).is_err());
    assert!(webp.decode_strip_or_tile(&p3, b"RIFF", &mut dec3).is_err());
    webp.cleanup();
}

#[test]
fn lerc_all_8_sample_types_lerc1_masks_endian_and_errors() {
    let mut lerc = LercCodec::default();
    assert_eq!(lerc.name(), "LERC");
    assert_eq!(lerc.lerc_parameters().version, CodecVersion::Lerc2V4);
    assert!(
        !lerc
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(lerc.get_option(tag_ids::IMAGEWIDTH), None);

    // Invalid option values
    assert!(
        lerc.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::I32(99))
            .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(9))
            .is_err()
    );
    assert!(
        lerc.set_option(
            tag_ids::LERC_ADD_COMPRESSION,
            &CodecOptionValue::Bytes(vec![])
        )
        .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(-1.0))
            .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(f64::NAN))
            .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_PARAMETERS, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );

    // LERC_PARAMETERS via Bytes, U64, U32 + level options
    let mut p_bytes = Vec::new();
    p_bytes.extend_from_slice(&5u32.to_le_bytes());
    p_bytes.extend_from_slice(&1u32.to_le_bytes());
    assert!(
        lerc.set_option(
            tag_ids::LERC_PARAMETERS,
            &CodecOptionValue::Bytes(p_bytes.clone())
        )
        .unwrap()
    );
    assert_eq!(
        lerc.get_option(tag_ids::LERC_PARAMETERS),
        Some(CodecOptionValue::Bytes(p_bytes))
    );
    assert!(
        lerc.set_option(
            tag_ids::LERC_PARAMETERS,
            &CodecOptionValue::U64(4u64 | (2u64 << 32))
        )
        .unwrap()
    );
    assert!(
        lerc.set_option(tag_ids::LERC_PARAMETERS, &CodecOptionValue::U32(6))
            .unwrap()
    );
    assert!(
        lerc.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(6))
            .unwrap()
    );
    assert_eq!(
        lerc.get_option(tag_ids::LERC_VERSION),
        Some(CodecOptionValue::I32(6))
    );
    assert_eq!(
        lerc.get_option(tag_ids::LERC_ADD_COMPRESSION),
        Some(CodecOptionValue::U32(2))
    );
    assert_eq!(
        lerc.get_option(tag_ids::LERC_MAXZERROR),
        Some(CodecOptionValue::F64(0.0))
    );

    let configs = [
        (SampleFormat::Int, 8u16),
        (SampleFormat::Uint, 8),
        (SampleFormat::Int, 16),
        (SampleFormat::Uint, 16),
        (SampleFormat::Int, 32),
        (SampleFormat::Uint, 32),
        (SampleFormat::IeeeFp, 32),
        (SampleFormat::IeeeFp, 64),
    ];

    for bo in [ByteOrder::Little, ByteOrder::Big] {
        for &(sf, bps) in &configs {
            for add in [0u32, 1, 2] {
                let mut c = LercCodec::new();
                c.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::I32(4))
                    .unwrap();
                c.set_option(tag_ids::LERC_ADD_COMPRESSION, &CodecOptionValue::U32(add))
                    .unwrap();
                let mut params = CodecParams::for_strip(compression::LERC, 4, 3, bps, 2).unwrap();
                params.sample_format = sf;
                params.byte_order = bo;
                params.row_bytes = 4 * 2 * (usize::from(bps) / 8);

                let total_bytes = params.row_bytes * 3;
                let src: Vec<u8> = if sf == SampleFormat::IeeeFp && bps == 32 {
                    (0..24u16)
                        .flat_map(|i| {
                            let f = f32::from(i) * 0.25;
                            match bo {
                                ByteOrder::Little => f.to_le_bytes(),
                                ByteOrder::Big => f.to_be_bytes(),
                            }
                        })
                        .collect()
                } else if sf == SampleFormat::IeeeFp && bps == 64 {
                    (0..24u16)
                        .flat_map(|i| {
                            let f = f64::from(i) * 0.5;
                            match bo {
                                ByteOrder::Little => f.to_le_bytes(),
                                ByteOrder::Big => f.to_be_bytes(),
                            }
                        })
                        .collect()
                } else {
                    (0..total_bytes).map(|i| (i * 13 % 127) as u8).collect()
                };

                c.setup_encode(&params).unwrap();
                c.pre_encode(&params, 0).unwrap();
                let mut enc = Vec::new();
                c.encode_strip_or_tile(&params, &src, &mut enc).unwrap();
                c.post_encode(&params, &mut enc).unwrap();

                // Fresh decoder without add_compression pre-configured tests auto-detection!
                let mut dec_c = LercCodec::new();
                dec_c.setup_decode(&params).unwrap();
                dec_c.pre_decode(&params, 0).unwrap();
                let mut dec = vec![0u8; total_bytes];
                assert_eq!(
                    dec_c.decode_strip_or_tile(&params, &enc, &mut dec).unwrap(),
                    total_bytes
                );
                assert_eq!(dec, src, "mismatch for {sf:?}/{bps} add={add} bo={bo:?}");
            }
        }
    }

    // LERC1 f32 single-band + multi-band LERC2 decode deinterleave + validity mask
    let mut c1 = LercCodec::new();
    c1.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::I32(0))
        .unwrap();
    c1.set_validity_mask(1, vec![1, 0, 1, 1, 0, 1]).unwrap();
    let mut p_l1 = CodecParams::for_strip(compression::LERC, 3, 2, 32, 1).unwrap();
    p_l1.sample_format = SampleFormat::IeeeFp;
    p_l1.row_bytes = 3 * 4;
    let src_l1: Vec<u8> = [1.0f32, 0.0, 2.5, -3.0, 0.0, 4.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut enc_l1 = Vec::new();
    c1.encode_strip_or_tile(&p_l1, &src_l1, &mut enc_l1)
        .unwrap();
    let mut dec_l1 = vec![0u8; src_l1.len()];
    c1.decode_strip_or_tile(&p_l1, &enc_l1, &mut dec_l1)
        .unwrap();
    assert_eq!(
        c1.last_decoded_mask(),
        Some((1, [1u8, 0, 1, 1, 0, 1].as_slice()))
    );
    c1.clear_validity_mask();
    assert!(c1.set_validity_mask(0, vec![]).is_ok());

    // Multi-band (n_depth=1, n_bands=2) LERC2 blob decoded into interleaved Contig output
    let p_2ch = CodecParams::for_strip(compression::LERC, 3, 2, 8, 2).unwrap();
    let mb_blob = lerc_encode_raw(
        &[10u8, 20, 30, 40, 50, 60, 1, 2, 3, 4, 5, 6],
        1,
        3,
        2,
        2,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    let mut dec_mb = vec![0u8; 12];
    c1.decode_strip_or_tile(&p_2ch, &mb_blob, &mut dec_mb)
        .unwrap();
    assert_eq!(dec_mb, [10, 1, 20, 2, 30, 3, 40, 4, 50, 5, 60, 6]);

    // Error paths: invalid sample format, wrong mask len, mismatched dims/dtype/depth, bad blob
    let mut bad_sf = p_2ch.clone();
    bad_sf.sample_format = SampleFormat::Void;
    assert!(c1.setup_encode(&bad_sf).is_err());
    c1.set_validity_mask(1, vec![1]).unwrap();
    assert!(
        c1.encode_strip_or_tile(&p_2ch, &[0u8; 12], &mut Vec::new())
            .is_err()
    );
    c1.clear_validity_mask();
    let mut dec_err = vec![0u8; 12];
    let other_blob = lerc_encode_raw(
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
    assert!(
        c1.decode_strip_or_tile(&p_2ch, &other_blob, &mut dec_err)
            .is_err()
    );
    let wrong_dt =
        lerc_encode_raw(&[1u16; 12], 2, 3, 2, 1, 0, None, 0.0, CodecVersion::Lerc2V4).unwrap();
    assert!(
        c1.decode_strip_or_tile(&p_2ch, &wrong_dt, &mut dec_err)
            .is_err()
    );
    let wrong_depth = lerc_encode_raw(
        &[1u8, 2, 3, 4, 5, 6],
        1,
        3,
        2,
        1,
        0,
        None,
        0.0,
        CodecVersion::Lerc2V4,
    )
    .unwrap();
    assert!(
        c1.decode_strip_or_tile(&p_2ch, &wrong_depth, &mut dec_err)
            .is_err()
    );
    assert!(
        c1.decode_strip_or_tile(&p_2ch, b"garbage", &mut dec_err)
            .is_err()
    );
    c1.cleanup();
}

#[test]
fn jpeg_baseline_12bit_lossless_ycbcr_tables_and_errors() {
    let mut jpg = JpegCodec::default();
    assert_eq!(jpg.name(), "JPEG");
    assert!(!format!("{jpg:?}").is_empty());
    let _ = jpg.clone();
    assert!(
        !jpg.set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(jpg.get_option(tag_ids::IMAGEWIDTH), None);

    for (tag, bad) in [
        (tag_ids::JPEGQUALITY, CodecOptionValue::I32(0)),
        (tag_ids::JPEGQUALITY, CodecOptionValue::I32(101)),
        (tag_ids::JPEGQUALITY, CodecOptionValue::Bytes(vec![])),
        (tag_ids::JPEGCOLORMODE, CodecOptionValue::I32(9)),
        (tag_ids::JPEGCOLORMODE, CodecOptionValue::Bytes(vec![])),
        (tag_ids::JPEGTABLESMODE, CodecOptionValue::U32(7)),
        (tag_ids::JPEGTABLESMODE, CodecOptionValue::Bytes(vec![])),
        (tag_ids::JPEGTABLES, CodecOptionValue::U32(1)),
        (tag_ids::JPEGTABLES, CodecOptionValue::Bytes(vec![0, 1, 2])),
        (tag_ids::JPEGPROC, CodecOptionValue::U32(99)),
        (tag_ids::JPEGPROC, CodecOptionValue::Bytes(vec![])),
        (
            tag_ids::YCBCRSUBSAMPLING,
            CodecOptionValue::Bytes(vec![3, 3]),
        ),
    ] {
        assert!(
            jpg.set_option(tag, &bad).is_err(),
            "tag {tag} accepted {bad:?}"
        );
    }

    // Subsampling helper coverage
    for (h, v) in [(1, 1), (2, 1), (2, 2), (4, 1), (1, 2), (4, 2)] {
        assert!(JpegCodec::subsampling_from_hv(h, v).is_ok());
    }
    assert!(
        jpg.set_option(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(vec![]))
            .unwrap()
    );

    // 1. TiffFile YCbCr + JPEGCOLORMODE_RGB + JPEGTABLES roundtrip
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf);
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    tf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JPEG]),
    )
    .unwrap();
    tf.set_field(tag_ids::JPEGQUALITY, TagValue::SLongs(vec![92]))
        .unwrap();
    tf.set_field(
        tag_ids::JPEGCOLORMODE,
        TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
    )
    .unwrap();
    tf.set_field(
        tag_ids::JPEGTABLESMODE,
        TagValue::Longs(vec![JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF]),
    )
    .unwrap();
    let mut cfg_jt = EncodeConfig::new(16, 8, ColorSpace::YCbCr);
    cfg_jt.quality = 92;
    let init_tables = encode_tables_only(&cfg_jt, TablesMode::BOTH).unwrap();
    tf.set_field(tag_ids::JPEGTABLES, TagValue::Undefined(init_tables))
        .unwrap();
    assert_eq!(tf.strip_size().unwrap(), 16 * 8 * 3);
    let rgb = vec![120u8; 16 * 8 * 3];
    tf.write_encoded_strip(0, &rgb).unwrap();
    assert!(tf.get_field(tag_ids::JPEGTABLES).is_some());
    let io = tf.close().unwrap();

    let mut rt = TiffFile::open(io, "r").unwrap();
    register_external_codecs_on_file(&mut rt);
    rt.set_directory(0).unwrap();
    // Re-set RGB color mode via factory override for read
    rt.register_raster_codec(compression::JPEG, "JPEG", || {
        let mut c = JpegCodec::new();
        c.set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
        Box::new(c)
    });
    rt.set_directory(0).unwrap();
    let mut dec_rgb = vec![0u8; rgb.len()];
    rt.read_encoded_strip(0, &mut dec_rgb).unwrap();
    assert!(dec_rgb.iter().all(|&b| b.abs_diff(120) <= 10));

    // 2. 12-bit packed ExtendedSequential + 16-bit Lossless SOF3
    let mut c12 = JpegCodec::new();
    let p12 = CodecParams::for_strip(compression::JPEG, 8, 4, 12, 1).unwrap();
    c12.setup_encode(&p12).unwrap();
    let packed_12 = vec![0x80u8; (8 * 4 * 12) / 8];
    let mut enc12 = Vec::new();
    c12.encode_strip_or_tile(&p12, &packed_12, &mut enc12)
        .unwrap();
    let mut dec12 = vec![0u8; packed_12.len()];
    assert_eq!(
        c12.decode_strip_or_tile(&p12, &enc12, &mut dec12).unwrap(),
        packed_12.len()
    );

    let mut c16 = JpegCodec::new();
    c16.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
        .unwrap();
    assert_eq!(
        c16.get_option(tag_ids::JPEGPROC),
        Some(CodecOptionValue::U32(JPEGPROC_LOSSLESS))
    );
    let p16 = CodecParams::for_strip(compression::JPEG, 6, 4, 16, 1).unwrap();
    c16.setup_encode(&p16).unwrap();
    let src16: Vec<u8> = (0..24u16).flat_map(|v| (v * 1000).to_le_bytes()).collect();
    let mut enc16 = Vec::new();
    c16.encode_strip_or_tile(&p16, &src16, &mut enc16).unwrap();
    let mut dec16 = vec![0u8; src16.len()];
    assert_eq!(
        c16.decode_strip_or_tile(&p16, &enc16, &mut dec16).unwrap(),
        src16.len()
    );
    assert_eq!(dec16, src16);

    // 3. YCbCr RAW MCU partial last strip + Tiled CMYK
    let mut craw = JpegCodec::new();
    craw.set_option(
        tag_ids::JPEGTABLESMODE,
        &CodecOptionValue::U32(JPEGTABLESMODE_QUANT),
    )
    .unwrap();
    craw.set_option(
        tag_ids::YCBCRSUBSAMPLING,
        &CodecOptionValue::Bytes(vec![2, 2]),
    )
    .unwrap();
    let mut p_raw = CodecParams::for_strip(compression::JPEG, 8, 5, 8, 3).unwrap();
    p_raw.photometric = Photometric::YCbCr;
    p_raw.rows_per_strip = 4;
    craw.setup_encode(&p_raw).unwrap();
    // Strip 0 (4 rows -> 2*4*(4+2)=48B), Strip 1 (1 row -> 1*4*(4+2)=24B)
    let mcu0 = vec![128u8; 48];
    let mcu1 = vec![128u8; 24];
    let mut em0 = Vec::new();
    let mut em1 = Vec::new();
    craw.encode_strip_or_tile(&p_raw, &mcu0, &mut em0).unwrap();
    craw.encode_strip_or_tile(&p_raw, &mcu1, &mut em1).unwrap();
    let mut dm0 = vec![0u8; 48];
    let mut dm1 = vec![0u8; 24];
    craw.decode_strip_or_tile(&p_raw, &em0, &mut dm0).unwrap();
    craw.decode_strip_or_tile(&p_raw, &em1, &mut dm1).unwrap();
    assert_eq!(
        craw.get_option(tag_ids::JPEGCOLORMODE),
        Some(CodecOptionValue::I32(JPEGCOLORMODE_RAW))
    );
    assert_eq!(
        craw.get_option(tag_ids::JPEGQUALITY),
        Some(CodecOptionValue::I32(75))
    );
    craw.cleanup();

    // Error paths
    assert!(
        c16.decode_strip_or_tile(&p16, b"notjpeg", &mut dec16)
            .is_err()
    );
    let mut bad_sf = p16.clone();
    bad_sf.sample_format = SampleFormat::IeeeFp;
    assert!(c16.setup_encode(&bad_sf).is_err());
}

#[test]
fn ojpeg_all_reconstruction_paths_file_helper_and_guards() {
    let mut ojpeg = OjpegCodec::default();
    assert_eq!(ojpeg.name(), "Old-style JPEG");
    assert!(!ojpeg.is_encode_supported());
    let params = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 3).unwrap();
    assert!(matches!(
        ojpeg.setup_encode(&params),
        Err(TiffError::UnsupportedCodec(6))
    ));
    assert!(matches!(
        ojpeg.pre_encode(&params, 0),
        Err(TiffError::UnsupportedCodec(6))
    ));
    assert!(matches!(
        ojpeg.encode_strip_or_tile(&params, &[], &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(6))
    ));
    assert!(matches!(
        ojpeg.post_encode(&params, &mut Vec::new()),
        Err(TiffError::UnsupportedCodec(6))
    ));
    assert!(
        !ojpeg
            .set_option(tag_ids::IMAGEWIDTH, &CodecOptionValue::U32(1))
            .unwrap()
    );
    assert_eq!(ojpeg.get_option(tag_ids::IMAGEWIDTH), None);

    // Invalid option errors
    assert!(
        ojpeg
            .set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(9))
            .is_err()
    );
    assert!(
        ojpeg
            .set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(70_000))
            .is_err()
    );
    assert!(
        ojpeg
            .set_option(tag_ids::JPEGQTABLES, &CodecOptionValue::Bytes(vec![1; 10]))
            .is_err()
    );
    assert!(
        ojpeg
            .set_option(tag_ids::JPEGDCTABLES, &CodecOptionValue::Bytes(vec![1; 5]))
            .is_err()
    );
    assert!(
        ojpeg
            .set_option(
                tag_ids::JPEGACTABLES,
                &CodecOptionValue::Bytes(vec![20; 30])
            )
            .is_err()
    );
    assert!(
        ojpeg
            .set_option(tag_ids::JPEGCOLORMODE, &CodecOptionValue::I32(9))
            .is_err()
    );

    // Produce genuine JPEG tables + entropy data via jpeg-rs
    let mut cfg = EncodeConfig::new(8, 4, ColorSpace::YCbCr);
    cfg.write_jfif = false;
    cfg.write_adobe_app14 = false;
    cfg.optimize_huffman = false;
    let rgb = vec![110u8; 8 * 4 * 3];
    let tables_bytes = encode_tables_only(&cfg, TablesMode::BOTH).unwrap();
    let parsed_tables = jpeg_rs::parse_tables_stream(&tables_bytes).unwrap();
    let abbr_strip =
        encode_with_tables_u8(&rgb, &cfg, Some(&parsed_tables), TablesMode::NONE).unwrap();
    let full_jpeg = encode_u8(&rgb, &cfg).unwrap();

    // Extract raw DQT / DHT segments & SOS offset from full_jpeg
    let sos_pos = full_jpeg
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .unwrap();
    let dqt_start = full_jpeg
        .windows(2)
        .position(|w| w == [0xFF, 0xDB])
        .unwrap();
    let dqt_len = 2 + usize::from(u16::from_be_bytes([
        full_jpeg[dqt_start + 2],
        full_jpeg[dqt_start + 3],
    ]));
    let dht_start = full_jpeg
        .windows(2)
        .position(|w| w == [0xFF, 0xC4])
        .unwrap();
    // Collect all consecutive DHTs
    let mut dht_end = dht_start;
    let mut dc_raw = Vec::new();
    let mut ac_raw = Vec::new();
    while dht_end + 4 <= full_jpeg.len()
        && full_jpeg[dht_end] == 0xFF
        && full_jpeg[dht_end + 1] == 0xC4
    {
        let seg_len = usize::from(u16::from_be_bytes([
            full_jpeg[dht_end + 2],
            full_jpeg[dht_end + 3],
        ]));
        let seg_end = dht_end + 2 + seg_len;
        let mut p = dht_end + 4;
        while p < seg_end {
            let tc_th = full_jpeg[p];
            p += 1;
            let count: usize = full_jpeg[p..p + 16].iter().map(|&b| usize::from(b)).sum();
            let spec = full_jpeg[p..p + 16 + count].to_vec();
            if (tc_th >> 4) == 0 {
                dc_raw.push(spec);
            } else {
                ac_raw.push(spec);
            }
            p += 16 + count;
        }
        dht_end = seg_end;
    }

    // Collect DQTs
    let mut dqt_all = Vec::new();
    let mut qp = dqt_start;
    while qp + 4 <= full_jpeg.len() && full_jpeg[qp] == 0xFF && full_jpeg[qp + 1] == 0xDB {
        let sl = usize::from(u16::from_be_bytes([full_jpeg[qp + 2], full_jpeg[qp + 3]]));
        dqt_all.extend_from_slice(&full_jpeg[qp..qp + 2 + sl]);
        qp += 2 + sl;
    }
    let _ = dqt_len;

    // 1. Abbreviated SOI..EOI missing tables -> OJPEG injects DQT/DHT!
    let mut o1 = OjpegCodec::new();
    o1.set_option(
        tag_ids::JPEGCOLORMODE,
        &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
    )
    .unwrap();
    o1.set_option(
        tag_ids::JPEGQTABLES,
        &CodecOptionValue::Bytes(dqt_all.clone()),
    )
    .unwrap();
    o1.set_huff_tables(false, dc_raw.clone()).unwrap();
    o1.set_huff_tables(true, ac_raw.clone()).unwrap();
    o1.set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(0))
        .unwrap();
    let mut p_ycbcr = params.clone();
    p_ycbcr.photometric = Photometric::YCbCr;
    let mut out1 = vec![0u8; rgb.len()];
    o1.setup_decode(&p_ycbcr).unwrap();
    o1.pre_decode(&p_ycbcr, 0).unwrap();
    o1.decode_strip_or_tile(&p_ycbcr, &abbr_strip, &mut out1)
        .unwrap();
    assert!(out1.iter().all(|&b| b.abs_diff(110) <= 10));

    // 2. SOS-only strip (no SOI, no SOF, no DQT/DHT) reconstructed from IFD tables!
    let sos_only = &full_jpeg[sos_pos..];
    let mut out2 = vec![0u8; rgb.len()];
    o1.decode_strip_or_tile(&p_ycbcr, sos_only, &mut out2)
        .unwrap();
    assert_eq!(out2, out1);

    // 3. Bare entropy strip (skip SOS header!) reconstructed from IFD tables + prepare_ojpeg_from_file!
    let sos_len = 2 + usize::from(u16::from_be_bytes([
        full_jpeg[sos_pos + 2],
        full_jpeg[sos_pos + 3],
    ]));
    let entropy_only = &full_jpeg[sos_pos + sos_len..full_jpeg.len() - 2];

    // Also test JIF prefix stream + bare entropy
    o1.set_jif_stream(full_jpeg[..sos_pos + sos_len].to_vec());
    o1.set_option(
        tag_ids::JPEGIFBYTECOUNT,
        &CodecOptionValue::U64((sos_pos + sos_len) as u64),
    )
    .unwrap();
    let mut out3 = vec![0u8; rgb.len()];
    o1.decode_strip_or_tile(&p_ycbcr, entropy_only, &mut out3)
        .unwrap();
    assert_eq!(out3, out1);

    // Build an OJPEG ClassicTIFF file with JPEGQTABLES, JPEGDCTABLES, JPEGACTABLES, JPEGPROC, YCBCRSUBSAMPLING
    let mut q_concat = Vec::new();
    for q in dqt_all.chunks(69) {
        if q.len() == 69 {
            q_concat.extend_from_slice(&q[5..69]);
        }
    }
    // Extract 64-byte Q tables properly via set_option parsing
    let q0_off_placeholder = vec![0u8; 64];
    let _ = q0_off_placeholder;
    // Write 1 strip containing sos_only, plus out-of-line Q/DC/AC tables
    let mut raw_file = build_le_ifd_tiff_single_strip(
        8,
        4,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        sos_only,
        &[
            (512, 3, 1, 1u16.to_le_bytes().to_vec()),
            (515, 3, 1, 0u16.to_le_bytes().to_vec()),
            (530, 3, 2, [2, 0, 2, 0].to_vec()),
        ],
    );
    // Easier: embed full_jpeg as JIF stream in a second ClassicTIFF and test prepare_ojpeg_from_file!
    let jif_prefix = &full_jpeg[..sos_pos + sos_len];
    let mut jif_extra = Vec::new();
    let base_len = raw_file.len();
    let _ = base_len;
    jif_extra.extend_from_slice(jif_prefix);
    let _ = jif_extra;

    let tiff_with_jif = build_le_ifd_tiff_single_strip(
        8,
        4,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        &full_jpeg,
        &[
            (
                512,
                3,
                1,
                u16::try_from(JPEGPROC_BASELINE)
                    .unwrap()
                    .to_le_bytes()
                    .to_vec(),
            ),
            (530, 3, 2, [2, 0, 2, 0].to_vec()),
        ],
    );
    let mut tf_o = TiffFile::open(MemIo::from_vec(tiff_with_jif), "r").unwrap();
    register_external_codecs_on_file(&mut tf_o);
    tf_o.set_directory(0).unwrap();
    let _ = prepare_ojpeg_from_file(&mut tf_o).unwrap();
    let mut strip_out = vec![0u8; tf_o.strip_size().unwrap()];
    assert!(tf_o.read_encoded_strip(0, &mut strip_out).is_ok());
    raw_file.clear();

    // Malformed & AllocTracker guards
    assert!(o1.decode_strip_or_tile(&p_ycbcr, &[], &mut out1).is_err());
    assert!(
        o1.reconstruct_jpeg_stream(&p_ycbcr, &[0xFF, 0xD8, 0xFF, 0xDA, 0x00], 4)
            .is_err()
    );
    assert!(
        o1.reconstruct_jpeg_stream(&p_ycbcr, &[0xFF, 0xD8, 0xFF, 0x55, 0x00, 0x02], 4)
            .is_err()
    );
    assert!(
        o1.reconstruct_jpeg_stream(&p_ycbcr, &[0xFF, 0xDB, 0x00, 0x01], 4)
            .is_err()
    );
    o1.set_option(tag_ids::JPEGIFBYTECOUNT, &CodecOptionValue::U64(99999))
        .unwrap();
    assert!(
        o1.reconstruct_jpeg_stream(&p_ycbcr, entropy_only, 4)
            .is_err()
    );
    let mut p_bom = p_ycbcr.clone();
    p_bom.open_options.max_single_mem_alloc = Some(16);
    assert!(
        o1.decode_strip_or_tile(&p_bom, &full_jpeg, &mut out1)
            .is_err()
    );
    o1.cleanup();
}

#[test]
fn edge_cases_option_types_geometry_and_schemes() {
    // 1. Verify scheme() / name() / Clone / Debug across every codec.
    assert_eq!(DeflateCodec::adobe_deflate().name(), "AdobeDeflate");
    assert_eq!(DeflateCodec::legacy_deflate().name(), "Deflate");
    assert_eq!(
        DeflateCodec::adobe_deflate().scheme(),
        compression::ADOBE_DEFLATE
    );
    assert_eq!(
        DeflateCodec::legacy_deflate().scheme(),
        compression::DEFLATE
    );
    assert_eq!(JpegCodec::new().scheme(), compression::JPEG);
    assert_eq!(OjpegCodec::new().scheme(), compression::OJPEG);
    assert_eq!(JbigCodec::new().scheme(), compression::JBIG);
    assert_eq!(LercCodec::new().scheme(), compression::LERC);
    assert_eq!(LzmaCodec::new().scheme(), compression::LZMA);
    assert_eq!(ZstdCodec::new().scheme(), compression::ZSTD);
    assert_eq!(WebpCodec::new().scheme(), compression::WEBP);
    let _ = format!("{:?}", DeflateCodec::adobe_deflate());
    let oj_dbg = OjpegCodec::new();
    assert!(!format!("{oj_dbg:?}").is_empty());
    let _ = oj_dbg.clone();

    // 2. Option type coercion & overflow / negative bounds (lib.rs req_* helpers).
    let mut def = DeflateCodec::adobe_deflate();
    assert!(
        def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::U32(9))
            .unwrap()
    );
    assert!(
        def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::U32(u32::MAX))
            .is_err()
    );
    assert!(
        def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::U64(10))
            .unwrap()
    );
    assert!(
        def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::U64(u64::MAX))
            .is_err()
    );
    // Test ZIPQUALITY = 10 on ZLIB path (effective_zlib_level clamps >9 -> 9) and invalid zlib bytes.
    def.set_option(
        tag_ids::DEFLATE_SUBCODEC,
        &CodecOptionValue::I32(DEFLATE_SUBCODEC_ZLIB),
    )
    .unwrap();
    let dp = CodecParams::for_strip(compression::ADOBE_DEFLATE, 8, 4, 8, 1).unwrap();
    def.setup_encode(&dp).unwrap();
    let mut denc = Vec::new();
    def.encode_strip_or_tile(&dp, &[7u8; 32], &mut denc)
        .unwrap();
    def.setup_decode(&dp).unwrap();
    let mut ddec = [0u8; 32];
    assert_eq!(def.decode_strip_or_tile(&dp, &denc, &mut ddec).unwrap(), 32);
    assert!(
        def.decode_strip_or_tile(&dp, &[0x78, 0x9C, 0xFF, 0xFF], &mut ddec)
            .is_err()
    );

    let mut lzm = LzmaCodec::new();
    assert!(
        lzm.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U64(3))
            .unwrap()
    );
    assert!(
        lzm.set_option(tag_ids::LZMAPRESET, &CodecOptionValue::U64(u64::MAX))
            .is_err()
    );

    let mut oj = OjpegCodec::new();
    assert!(
        oj.set_option(tag_ids::JPEGPROC, &CodecOptionValue::I32(1))
            .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGPROC, &CodecOptionValue::I32(-1))
            .is_err()
    );
    assert!(
        oj.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U64(1))
            .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U64(u64::MAX))
            .is_err()
    );
    assert!(
        oj.set_option(tag_ids::JPEGIFOFFSET, &CodecOptionValue::U32(128))
            .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGIFOFFSET, &CodecOptionValue::I32(256))
            .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGIFOFFSET, &CodecOptionValue::I32(-5))
            .is_err()
    );
    assert!(
        oj.set_option(
            tag_ids::JPEGIFOFFSET,
            &CodecOptionValue::Bytes(vec![0xFF, 0xD8])
        )
        .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGIFBYTECOUNT, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert_eq!(
        oj.get_option(tag_ids::JPEGIFOFFSET),
        Some(CodecOptionValue::U64(256))
    );
    assert_eq!(
        oj.get_option(tag_ids::JPEGIFBYTECOUNT),
        Some(CodecOptionValue::U64(0))
    );

    let mut lr = LercCodec::new();
    assert!(
        lr.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::I32(1))
            .unwrap()
    );
    assert!(
        lr.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::U32(2))
            .unwrap()
    );
    assert!(
        lr.set_option(tag_ids::LERC_MAXZERROR, &CodecOptionValue::U64(3))
            .unwrap()
    );
    assert!(
        lr.set_option(tag_ids::LERC_PARAMETERS, &CodecOptionValue::U64(99))
            .is_err()
    );
    assert!(
        lr.set_option(tag_ids::LERC_PARAMETERS, &CodecOptionValue::I32(99))
            .is_err()
    );
    let mut b8 = vec![0u8; 8];
    b8[..4].copy_from_slice(&99u32.to_le_bytes());
    assert!(
        lr.set_option(tag_ids::LERC_PARAMETERS, &CodecOptionValue::Bytes(b8))
            .is_err()
    );

    // 3. Strile geometry & strip_actual_rows failure branches + LERC/WEBP/JBIG tiled & planar.
    let mut bad_tiled = CodecParams::for_tile(compression::WEBP, 8, 4, 8, 3).unwrap();
    bad_tiled.photometric = Photometric::Rgb;
    bad_tiled.tile_width = 0;
    assert!(WebpCodec::new().setup_decode(&bad_tiled).is_err());

    let mut bad_strip = CodecParams::for_strip(compression::LERC, 4, 4, 8, 1).unwrap();
    bad_strip.image_width = 0;
    assert!(LercCodec::new().setup_decode(&bad_strip).is_err());

    let mut full_strip_rps = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
    full_strip_rps.rows_per_strip = u32::MAX;
    let mut jbig = JbigCodec::new();
    jbig.setup_encode(&full_strip_rps).unwrap();
    let mut jenc = Vec::new();
    jbig.encode_strip_or_tile(&full_strip_rps, &[0x55u8; 8], &mut jenc)
        .unwrap();
    let mut jdec = [0u8; 8];
    assert_eq!(
        jbig.decode_strip_or_tile(&full_strip_rps, &jenc, &mut jdec)
            .unwrap(),
        8
    );
    assert_eq!(jdec, [0x55u8; 8]);
    // Wrong strip row count / non-multiple length
    assert!(
        jbig.encode_strip_or_tile(&full_strip_rps, &[0u8; 1], &mut Vec::new())
            .is_err()
    );
    assert!(
        jbig.encode_strip_or_tile(&full_strip_rps, &[0u8; 10], &mut Vec::new())
            .is_err()
    );

    // Tiled WebP + wrong tile row length
    let mut p_wp_tile = CodecParams::for_tile(compression::WEBP, 8, 4, 8, 3).unwrap();
    p_wp_tile.photometric = Photometric::Rgb;
    let mut wp = WebpCodec::new();
    let mut wp_enc = Vec::new();
    wp.encode_strip_or_tile(&p_wp_tile, &[90u8; 8 * 4 * 3], &mut wp_enc)
        .unwrap();
    let mut wp_dec = vec![0u8; 8 * 4 * 3];
    assert_eq!(
        wp.decode_strip_or_tile(&p_wp_tile, &wp_enc, &mut wp_dec)
            .unwrap(),
        8 * 4 * 3
    );
    assert!(
        wp.encode_strip_or_tile(&p_wp_tile, &[90u8; 8 * 2 * 3], &mut Vec::new())
            .is_err()
    );

    // LERC Separate planar + tiled + max_single_mem_alloc cap.
    let mut p_lerc_sep = CodecParams::for_tile(compression::LERC, 4, 3, 8, 3).unwrap();
    p_lerc_sep.planar_config = PlanarConfig::Separate;
    let mut lc = LercCodec::new();
    lc.setup_encode(&p_lerc_sep).unwrap();
    let mut le = Vec::new();
    lc.encode_strip_or_tile(&p_lerc_sep, &[42u8; 12], &mut le)
        .unwrap();
    p_lerc_sep.open_options.max_single_mem_alloc = Some(1024 * 1024);
    let mut ld = [0u8; 12];
    assert_eq!(
        lc.decode_strip_or_tile(&p_lerc_sep, &le, &mut ld).unwrap(),
        12
    );
    assert_eq!(ld, [42u8; 12]);
    p_lerc_sep.open_options.max_single_mem_alloc = Some(4);
    assert!(lc.decode_strip_or_tile(&p_lerc_sep, &le, &mut ld).is_err());

    // ZSTD small max_single_mem_alloc on valid decode
    let mut zc = ZstdCodec::new();
    let zp = CodecParams::for_strip(compression::ZSTD, 16, 4, 8, 1).unwrap();
    let mut zenc = Vec::new();
    zc.encode_strip_or_tile(&zp, &[3u8; 64], &mut zenc).unwrap();
    let mut zp_cap = zp.clone();
    zp_cap.open_options.max_single_mem_alloc = Some(1024);
    let mut zdec = [0u8; 64];
    assert_eq!(
        zc.decode_strip_or_tile(&zp_cap, &zenc, &mut zdec).unwrap(),
        64
    );
}

#[test]
fn jpeg_separate_cmyk_12bit_odd_be_lossless_and_all_errors() {
    let mut jpg = JpegCodec::new();
    assert!(
        jpg.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
            .unwrap()
    );
    assert_eq!(
        jpg.get_option(tag_ids::JPEGTABLESMODE),
        Some(CodecOptionValue::U32(0))
    );
    assert_eq!(jpg.get_option(tag_ids::JPEGTABLES), None);

    // YCbCr subsampling U32 forms (>4 packed and <=4 single) + 4-byte Bytes
    assert!(
        jpg.set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::U32((2 << 16) | 1),
        )
        .unwrap()
    );
    assert!(
        jpg.set_option(tag_ids::YCBCRSUBSAMPLING, &CodecOptionValue::U32(2))
            .unwrap()
    );
    assert!(
        jpg.set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![2, 0, 2, 0]),
        )
        .unwrap()
    );

    // PlanarConfig::Separate 3-plane + CMYK + RGB+4 lossless + BigEndian 16-bit odd 3x3
    let mut p_sep = CodecParams::for_strip(compression::JPEG, 8, 4, 8, 3).unwrap();
    p_sep.photometric = Photometric::Rgb;
    p_sep.planar_config = PlanarConfig::Separate;
    jpg.setup_encode(&p_sep).unwrap();
    let mut enc_sep = Vec::new();
    jpg.encode_strip_or_tile(&p_sep, &[120u8; 32], &mut enc_sep)
        .unwrap();
    let mut dec_sep = [0u8; 32];
    assert_eq!(
        jpg.decode_strip_or_tile(&p_sep, &enc_sep, &mut dec_sep)
            .unwrap(),
        32
    );

    let mut p_cmyk = CodecParams::for_tile(compression::JPEG, 8, 8, 8, 4).unwrap();
    p_cmyk.photometric = Photometric::Separated;
    let mut enc_cmyk = Vec::new();
    jpg.encode_strip_or_tile(&p_cmyk, &[80u8; 8 * 8 * 4], &mut enc_cmyk)
        .unwrap();
    let mut dec_cmyk = vec![0u8; 8 * 8 * 4];
    assert_eq!(
        jpg.decode_strip_or_tile(&p_cmyk, &enc_cmyk, &mut dec_cmyk)
            .unwrap(),
        8 * 8 * 4
    );

    // 4-channel RGB Lossless (covers Photometric::Rgb + spp=4)
    let mut j_ll = JpegCodec::new();
    j_ll.set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
        .unwrap();
    j_ll.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let mut p_rgb4 = CodecParams::for_strip(compression::JPEG, 4, 4, 8, 4).unwrap();
    p_rgb4.photometric = Photometric::Rgb;
    let src_r4: Vec<u8> = (0..64usize).map(|i| (i * 5) as u8).collect();
    let mut enc_r4 = Vec::new();
    j_ll.encode_strip_or_tile(&p_rgb4, &src_r4, &mut enc_r4)
        .unwrap();
    let mut dec_r4 = vec![0u8; 64];
    assert_eq!(
        j_ll.decode_strip_or_tile(&p_rgb4, &enc_r4, &mut dec_r4)
            .unwrap(),
        64
    );
    assert_eq!(dec_r4, src_r4);

    // 16-bit BigEndian Lossless + 12-bit packed odd 3x3 (9 samples -> 14 packed bytes)
    let mut p_be16 = CodecParams::for_strip(compression::JPEG, 3, 3, 16, 1).unwrap();
    p_be16.byte_order = ByteOrder::Big;
    let src_be16: Vec<u8> = (1..=9u16).flat_map(|v| (v * 2000).to_be_bytes()).collect();
    let mut enc_be16 = Vec::new();
    j_ll.encode_strip_or_tile(&p_be16, &src_be16, &mut enc_be16)
        .unwrap();
    let mut dec_be16 = vec![0u8; src_be16.len()];
    assert_eq!(
        j_ll.decode_strip_or_tile(&p_be16, &enc_be16, &mut dec_be16)
            .unwrap(),
        src_be16.len()
    );
    assert_eq!(dec_be16, src_be16);

    let mut j12 = JpegCodec::new();
    j12.set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let p_odd12 = CodecParams::for_strip(compression::JPEG, 5, 1, 12, 1).unwrap();
    let packed_odd12 = vec![0x77u8; (5usize * 12).div_ceil(8)]; // 8 bytes -> hits odd trailing sample
    let mut enc_12 = Vec::new();
    j12.encode_strip_or_tile(&p_odd12, &packed_odd12, &mut enc_12)
        .unwrap();
    let mut dec_12 = vec![0u8; packed_odd12.len()];
    assert_eq!(
        j12.decode_strip_or_tile(&p_odd12, &enc_12, &mut dec_12)
            .unwrap(),
        packed_odd12.len()
    );

    // 12-bit YCbCr RAW MCU encode/decode (exercises encode_raw_mcu_u16 + read_u16_samples_in)
    let mut j12_raw = JpegCodec::new();
    j12_raw
        .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    let mut p12_raw = CodecParams::for_strip(compression::JPEG, 8, 8, 12, 3).unwrap();
    p12_raw.photometric = Photometric::YCbCr;
    // 4:2:2 defaults -> set 2x2
    j12_raw
        .set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![2, 2]),
        )
        .unwrap();
    // 8x8 at 4:2:0 -> 4*4*(4+2)=96 samples -> 96*12/8=144 packed bytes
    let raw12_words = vec![0x80u8; 144];
    let mut enc12_raw = Vec::new();
    j12_raw
        .encode_strip_or_tile(&p12_raw, &raw12_words, &mut enc12_raw)
        .unwrap();
    let mut dec12_raw = vec![0u8; raw12_words.len()];
    assert_eq!(
        j12_raw
            .decode_strip_or_tile(&p12_raw, &enc12_raw, &mut dec12_raw)
            .unwrap(),
        raw12_words.len()
    );

    // Partial last strip where blocks_y == full_blocks_y on 4:2:0 (rps=16, image_length=31 -> last_rows=15, full=8, rem=15 -> div_ceil(2)=8!)
    let mut j_partial = JpegCodec::new();
    j_partial
        .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    j_partial
        .set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![2, 2]),
        )
        .unwrap();
    let mut p_part = CodecParams::for_strip(compression::JPEG, 16, 31, 8, 3).unwrap();
    p_part.photometric = Photometric::YCbCr;
    p_part.rows_per_strip = 16;
    j_partial.setup_encode(&p_part).unwrap();
    let mut layout_part = StrileLayout::new_stripped(16, 31, 3, 8, 16);
    layout_part.photometric = Photometric::YCbCr;
    assert!(j_partial.effective_user_row_bytes(&layout_part).is_none());
    let strip_full = vec![128u8; 8 * 8 * 6]; // 16 rows -> 8 MCU rows * 8 MCU cols * 6 = 384B
    let mut s0_out = Vec::new();
    let mut s1_out = Vec::new();
    j_partial
        .encode_strip_or_tile(&p_part, &strip_full, &mut s0_out)
        .unwrap();
    // Strip 1 ALSO has 8 MCU rows for 15 image rows -> idx_in_plane == 1 hits line 458-459!
    j_partial
        .encode_strip_or_tile(&p_part, &strip_full, &mut s1_out)
        .unwrap();

    // Tiled TiffFile with JPEGCOLORMODE_RGB exercises tiled effective_user_row_bytes
    let mut tf_t = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    register_external_codecs_on_file(&mut tf_t);
    tf_t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_t.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_t.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    tf_t.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
        .unwrap();
    tf_t.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::JPEG]),
    )
    .unwrap();
    tf_t.set_field(
        tag_ids::JPEGCOLORMODE,
        TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
    )
    .unwrap();
    assert_eq!(tf_t.tile_row_size().unwrap(), 48);

    // JPEG error paths
    let mut bad_ps = p_sep.clone();
    bad_ps.planar_config = PlanarConfig::Contig;
    bad_ps.photometric = Photometric::MinIsWhite;
    assert!(jpg.setup_encode(&bad_ps).is_err());

    let mut bad_bps1 = p_be16.clone();
    bad_bps1.bits_per_sample = 1;
    assert!(
        j_ll.encode_strip_or_tile(&bad_bps1, &[0u8; 18], &mut Vec::new())
            .is_err()
    );
    assert!(
        j_ll.encode_strip_or_tile(&p_be16, &[0u8; 5], &mut Vec::new())
            .is_err()
    );
    assert!(
        j_ll.encode_strip_or_tile(&p_be16, &[0u8; 3 * 2 * 10], &mut Vec::new())
            .is_err()
    );
    assert!(
        j12_raw
            .encode_strip_or_tile(&p12_raw, &[0u8; 5], &mut Vec::new())
            .is_err()
    );
    // Raw YCbCr 8-bit wrong sample count (tiled) & pixel tiled wrong length
    let mut p8_raw_tile = CodecParams::for_tile(compression::JPEG, 8, 8, 8, 3).unwrap();
    p8_raw_tile.photometric = Photometric::YCbCr;
    assert!(
        j12_raw
            .encode_strip_or_tile(&p8_raw_tile, &[0u8; 5], &mut Vec::new())
            .is_err()
    );
    assert!(
        jpg.encode_strip_or_tile(&p_cmyk, &[0u8; 5], &mut Vec::new())
            .is_err()
    );
    // 16-bit odd length on U16 input & short output buffers
    assert!(
        j_ll.encode_strip_or_tile(&p_rgb4, &[0u8; 3], &mut Vec::new())
            .is_err()
    );
    assert!(
        jpg.decode_strip_or_tile(&p_sep, &enc_sep, &mut [0u8; 4])
            .is_err()
    );
    assert!(
        j_ll.decode_strip_or_tile(&p_be16, &enc_be16, &mut [0u8; 4])
            .is_err()
    );
    // Wrong dimensions / component count / raw MCU mismatch / tight alloc cap
    let wrong_dim_p = CodecParams::for_strip(compression::JPEG, 4, 4, 16, 1).unwrap();
    assert!(
        j_ll.decode_strip_or_tile(&wrong_dim_p, &enc_be16, &mut [0u8; 32])
            .is_err()
    );
    let mut wrong_spp_p = CodecParams::for_strip(compression::JPEG, 8, 4, 8, 3).unwrap();
    wrong_spp_p.photometric = Photometric::Rgb;
    assert!(
        jpg.decode_strip_or_tile(&wrong_spp_p, &enc_sep, &mut [0u8; 96])
            .is_err()
    );
    let mut wrong_raw_dim = CodecParams::for_strip(compression::JPEG, 16, 8, 12, 3).unwrap();
    wrong_raw_dim.photometric = Photometric::YCbCr;
    assert!(
        j12_raw
            .decode_strip_or_tile(&wrong_raw_dim, &enc12_raw, &mut [0u8; 1024])
            .is_err()
    );
    let mut tight_mem = p_cmyk.clone();
    tight_mem.open_options.max_single_mem_alloc = Some(8);
    assert!(
        jpg.decode_strip_or_tile(&tight_mem, &enc_cmyk, &mut dec_cmyk)
            .is_err()
    );
    // Non-multiple raw input length & 16-bit overflow guard
    assert!(
        j12_raw
            .encode_strip_or_tile(&p_be16, &[0u8; 3], &mut Vec::new())
            .is_err()
    );
}

#[test]
fn ojpeg_full_reconstruction_dqt_dht_dri_lossless_and_file_tables() {
    // 1. Test DQT / DHT marker blob parsing + invalid blobs
    let mut oj = OjpegCodec::new();
    let q_tbl = vec![16u8; 64];
    let mut q16_tbl = vec![0u8; 128];
    q16_tbl[0] = 1;
    let mut dqt_blob = vec![0xFF, 0xDB, 0x00, 67, 0x00];
    dqt_blob.extend_from_slice(&q_tbl);
    assert!(
        oj.set_option(
            tag_ids::JPEGQTABLES,
            &CodecOptionValue::Bytes(dqt_blob.clone())
        )
        .unwrap()
    );
    let mut dqt16_blob = vec![0xFF, 0xDB, 0x00, 131, 0x10];
    dqt16_blob.extend_from_slice(&q16_tbl);
    assert!(
        oj.set_option(tag_ids::JPEGQTABLES, &CodecOptionValue::Bytes(dqt16_blob))
            .unwrap()
    );
    for bad_q in [
        vec![],
        vec![0xFF, 0xDB, 0x00, 67, 0x00]
            .into_iter()
            .chain(std::iter::repeat_n(1u8, 64))
            .chain([0x00, 0x00, 0x00, 0x00])
            .collect::<Vec<_>>(),
        vec![0xFF, 0xDB, 0x00, 10, 0x00, 0x01],
        vec![0xFF, 0xDB, 0x00, 67, 0x20]
            .into_iter()
            .chain(std::iter::repeat_n(1u8, 64))
            .collect::<Vec<_>>(),
        vec![0xFF, 0xDB, 0x00, 131, 0x00]
            .into_iter()
            .chain(std::iter::repeat_n(1u8, 128))
            .collect::<Vec<_>>(),
        vec![0u8; 64 * 5],
    ] {
        assert!(
            oj.set_option(tag_ids::JPEGQTABLES, &CodecOptionValue::Bytes(bad_q))
                .is_err()
        );
    }
    assert!(oj.set_q_tables(vec![vec![1u8; 10]]).is_err());

    // Valid DHT marker blob (2 tables in 1 segment) + invalid DHT marker blobs
    let mut valid_huff_spec = vec![0u8; 16];
    valid_huff_spec[1] = 1;
    valid_huff_spec.push(0); // 1 symbol
    let mut dht_blob = vec![0xFF, 0xC4, 0x00, 2 + 1 + 17, 0x00];
    dht_blob.extend_from_slice(&valid_huff_spec);
    assert!(
        oj.set_option(
            tag_ids::JPEGDCTABLES,
            &CodecOptionValue::Bytes(dht_blob.clone())
        )
        .unwrap()
    );
    assert!(
        oj.set_option(tag_ids::JPEGACTABLES, &CodecOptionValue::Bytes(dht_blob))
            .unwrap()
    );
    for bad_h in [
        vec![],
        vec![0xFF, 0xC4, 0x00, 20, 0x00]
            .into_iter()
            .chain(valid_huff_spec.clone())
            .chain([0x00, 0x00, 0x00, 0x00])
            .collect::<Vec<_>>(),
        vec![0xFF, 0xC4, 0x00, 10, 0x00, 0x01],
        vec![0xFF, 0xC4, 0x00, 19, 0x00, 0x00],
        vec![0xFF, 0xC4, 0x00, 19, 0x00]
            .into_iter()
            .chain(std::iter::repeat_n(20u8, 16))
            .collect::<Vec<_>>(),
        vec![0u8; 5],
        vec![20u8; 30],
    ] {
        assert!(
            oj.set_option(tag_ids::JPEGDCTABLES, &CodecOptionValue::Bytes(bad_h))
                .is_err()
        );
    }
    assert!(oj.set_huff_tables(false, vec![vec![0u8; 5]]).is_err());
    assert!(oj.set_huff_tables(true, vec![vec![20u8; 20]]).is_err());

    // 2. Build baseline JPEG with DRI (restart_interval = 2) and YCbCr + RGB strips!
    let mut cfg = EncodeConfig::new(16, 8, ColorSpace::YCbCr);
    cfg.write_jfif = false;
    cfg.write_adobe_app14 = false;
    cfg.optimize_huffman = false;
    cfg.restart_interval = 2;
    let ycbcr_rgb: Vec<u8> = (0usize..(16 * 8 * 3))
        .map(|i| (i * 9 % 251) as u8)
        .collect();
    let full_dri = encode_u8(&ycbcr_rgb, &cfg).unwrap();

    // Parse tables, DRI, SOF, SOS, entropy from full_dri
    let mut pos = 2usize; // skip SOI
    let mut q_tables = Vec::new();
    let mut dc_tables = Vec::new();
    let mut ac_tables = Vec::new();
    let mut sof_start = 0usize;
    let mut sos_start = 0usize;
    let mut entropy_start = 0usize;
    while pos + 4 <= full_dri.len() {
        assert_eq!(full_dri[pos], 0xFF);
        let marker = full_dri[pos + 1];
        let seg_len = usize::from(u16::from_be_bytes([full_dri[pos + 2], full_dri[pos + 3]]));
        let seg_end = pos + 2 + seg_len;
        match marker {
            0xDB => {
                let mut p = pos + 4;
                while p < seg_end {
                    p += 1;
                    q_tables.push(full_dri[p..p + 64].to_vec());
                    p += 64;
                }
            }
            0xC4 => {
                let mut p = pos + 4;
                while p < seg_end {
                    let tc_th = full_dri[p];
                    p += 1;
                    let cnt: usize = full_dri[p..p + 16].iter().map(|&b| usize::from(b)).sum();
                    let spec = full_dri[p..p + 16 + cnt].to_vec();
                    if (tc_th >> 4) == 0 {
                        dc_tables.push(spec);
                    } else {
                        ac_tables.push(spec);
                    }
                    p += 16 + cnt;
                }
            }
            0xC0 => sof_start = pos,
            0xDA => {
                sos_start = pos;
                entropy_start = seg_end;
                break;
            }
            _ => {}
        }
        pos = seg_end;
    }

    // 2a. SOI + SOF + SOS + entropy (no DRI/DQT/DHT) -> Case 1 else branch (injects DRI/DQT/DHT)
    let mut soi_sof_only = vec![0xFF, 0xD8];
    soi_sof_only.extend_from_slice(&full_dri[sof_start..]);
    let mut oj_dri = OjpegCodec::new();
    oj_dri
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    oj_dri
        .set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(2))
        .unwrap();
    assert_eq!(
        oj_dri.get_option(tag_ids::JPEGPROC),
        Some(CodecOptionValue::U32(JPEGPROC_BASELINE))
    );
    assert_eq!(
        oj_dri.get_option(tag_ids::JPEGCOLORMODE),
        Some(CodecOptionValue::I32(JPEGCOLORMODE_RGB))
    );
    oj_dri.set_q_tables(q_tables.clone()).unwrap();
    oj_dri.set_huff_tables(false, dc_tables.clone()).unwrap();
    oj_dri.set_huff_tables(true, ac_tables.clone()).unwrap();

    let mut p_oy = CodecParams::for_strip(compression::OJPEG, 16, 8, 8, 3).unwrap();
    p_oy.photometric = Photometric::YCbCr;
    let mut out_1 = vec![0u8; ycbcr_rgb.len()];
    oj_dri
        .decode_strip_or_tile(&p_oy, &soi_sof_only, &mut out_1)
        .unwrap();

    // 2b. SOI + SOS + entropy (no SOF/DRI/DQT/DHT) -> Case 1 !SOF branch
    let mut soi_sos_only = vec![0xFF, 0xD8];
    soi_sos_only.extend_from_slice(&full_dri[sos_start..]);
    let mut out_1b = vec![0u8; ycbcr_rgb.len()];
    oj_dri
        .decode_strip_or_tile(&p_oy, &soi_sos_only, &mut out_1b)
        .unwrap();
    assert_eq!(out_1b, out_1);

    // 2c. Bare entropy (no SOI/SOF/SOS/DQT/DHT/DRI/EOI) -> Case 3 full synthesis including emit_dri & emit_sos
    let bare_entropy = &full_dri[entropy_start..full_dri.len() - 2];
    let mut out_3 = vec![0u8; ycbcr_rgb.len()];
    oj_dri
        .decode_strip_or_tile(&p_oy, bare_entropy, &mut out_3)
        .unwrap();
    assert_eq!(out_3, out_1);

    // 2d. JIF prefix + SOS strip (exercises Case 2 summary.sos_pos.is_some() with DRI injection!)
    let mut jif_no_dri = vec![0xFF, 0xD8];
    // Take only up to SOS (excluding any DRI if present)
    jif_no_dri.extend_from_slice(&full_dri[sof_start..entropy_start]);
    // Insert DQT+DHT cleanly by taking SOI + DQT + DHT + SOF + SOS from a non-DRI stream
    let mut cfg_nodri = cfg.clone();
    cfg_nodri.restart_interval = 0;
    let no_dri_full = encode_u8(&ycbcr_rgb, &cfg_nodri).unwrap();
    let nd_sos = no_dri_full
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .unwrap();
    let nd_sos_end = nd_sos
        + 2
        + usize::from(u16::from_be_bytes([
            no_dri_full[nd_sos + 2],
            no_dri_full[nd_sos + 3],
        ]));
    oj_dri.set_jif_stream(no_dri_full[..nd_sos_end].to_vec());
    let mut out_2a = vec![0u8; ycbcr_rgb.len()];
    oj_dri
        .decode_strip_or_tile(&p_oy, &full_dri[sos_start..], &mut out_2a)
        .unwrap();
    assert_eq!(out_2a, out_1);

    // 2e. JIF error cases: missing SOI, truncated SOS segment
    let mut oj_bad_jif = OjpegCodec::new();
    oj_bad_jif.set_jif_stream(vec![0x00, 0x01, 0x02]);
    assert!(
        oj_bad_jif
            .reconstruct_jpeg_stream(&p_oy, bare_entropy, 8)
            .is_err()
    );
    oj_bad_jif.set_jif_stream(vec![0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x10, 0x01, 0x02]);
    assert!(
        oj_bad_jif
            .reconstruct_jpeg_stream(&p_oy, bare_entropy, 8)
            .is_err()
    );

    // 3. RGB bare entropy + Lossless SOF3 bare entropy reconstruction (covers Adobe APP14, SOF3, emit_sos [1,0,0])
    let mut cfg_rgb = EncodeConfig::new(8, 4, ColorSpace::Rgb);
    cfg_rgb.write_jfif = false;
    cfg_rgb.write_adobe_app14 = true;
    cfg_rgb.optimize_huffman = false;
    let rgb4_in: Vec<u8> = (0usize..(8 * 4 * 3))
        .map(|i| (i * 11 % 251) as u8)
        .collect();
    let full_rgb = encode_u8(&rgb4_in, &cfg_rgb).unwrap();
    let mut rq = Vec::new();
    let mut rdc = Vec::new();
    let mut rac = Vec::new();
    let mut rp = 2usize;
    let mut r_ent = 0usize;
    while rp + 4 <= full_rgb.len() {
        let m = full_rgb[rp + 1];
        let sl = usize::from(u16::from_be_bytes([full_rgb[rp + 2], full_rgb[rp + 3]]));
        let se = rp + 2 + sl;
        if m == 0xDB {
            let mut p = rp + 4;
            while p < se {
                p += 1;
                rq.push(full_rgb[p..p + 64].to_vec());
                p += 64;
            }
        } else if m == 0xC4 {
            let mut p = rp + 4;
            while p < se {
                let tc = full_rgb[p] >> 4;
                p += 1;
                let cnt: usize = full_rgb[p..p + 16].iter().map(|&b| usize::from(b)).sum();
                let sp = full_rgb[p..p + 16 + cnt].to_vec();
                if tc == 0 {
                    rdc.push(sp);
                } else {
                    rac.push(sp);
                }
                p += 16 + cnt;
            }
        } else if m == 0xDA {
            r_ent = se;
            break;
        }
        rp = se;
    }
    let mut oj_rgb = OjpegCodec::new();
    oj_rgb.set_q_tables(rq).unwrap();
    oj_rgb.set_huff_tables(false, rdc).unwrap();
    oj_rgb.set_huff_tables(true, rac).unwrap();
    let mut p_orgb = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 3).unwrap();
    p_orgb.photometric = Photometric::Rgb;
    let mut out_rgb = vec![0u8; rgb4_in.len()];
    oj_rgb
        .decode_strip_or_tile(&p_orgb, &full_rgb[r_ent..full_rgb.len() - 2], &mut out_rgb)
        .unwrap();

    // Lossless SOF3 1-channel OJPEG bare entropy
    let mut cfg_ll = EncodeConfig::new(8, 4, ColorSpace::Grayscale);
    cfg_ll.mode = EncodingMode::Lossless {
        predictor: 1,
        point_transform: 0,
    };
    cfg_ll.subsampling = Subsampling::S444;
    cfg_ll.write_jfif = false;
    cfg_ll.write_adobe_app14 = false;
    let ll_in: Vec<u8> = (0..32usize).map(|i| (i * 7) as u8).collect();
    let full_ll = encode_u8(&ll_in, &cfg_ll).unwrap();
    let mut ldc = Vec::new();
    let mut lp = 2usize;
    let mut l_ent = 0usize;
    while lp + 4 <= full_ll.len() {
        let m = full_ll[lp + 1];
        let sl = usize::from(u16::from_be_bytes([full_ll[lp + 2], full_ll[lp + 3]]));
        let se = lp + 2 + sl;
        if m == 0xC4 {
            let mut p = lp + 4;
            while p < se {
                p += 1;
                let cnt: usize = full_ll[p..p + 16].iter().map(|&b| usize::from(b)).sum();
                ldc.push(full_ll[p..p + 16 + cnt].to_vec());
                p += 16 + cnt;
            }
        } else if m == 0xDA {
            l_ent = se;
            break;
        }
        lp = se;
    }
    let mut oj_ll = OjpegCodec::new();
    oj_ll
        .set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
        .unwrap();
    oj_ll.set_huff_tables(false, ldc).unwrap();
    let p_oll = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 1).unwrap();
    let mut out_ll = vec![0u8; 32];
    oj_ll
        .decode_strip_or_tile(&p_oll, &full_ll[l_ent..full_ll.len() - 2], &mut out_ll)
        .unwrap();
    assert_eq!(out_ll, ll_in);

    // 4. Case 1/3 missing tables & bad geometry / component count / raw MCU errors
    let bare_codec = OjpegCodec::new();
    assert!(
        bare_codec
            .reconstruct_jpeg_stream(&p_oy, &[0xFF, 0xD8, 0xFF, 0xD9], 8)
            .is_err()
    );
    assert!(
        bare_codec
            .reconstruct_jpeg_stream(&p_oy, &[0x00, 0x01], 8)
            .is_err()
    );
    let mut no_dc = OjpegCodec::new();
    no_dc.set_q_tables(q_tables.clone()).unwrap();
    assert!(
        no_dc
            .reconstruct_jpeg_stream(&p_oy, &[0x00, 0x01], 8)
            .is_err()
    );
    no_dc.set_huff_tables(false, dc_tables.clone()).unwrap();
    assert!(
        no_dc
            .reconstruct_jpeg_stream(&p_oy, &[0x00, 0x01], 8)
            .is_err()
    );

    let mut bad_w = p_oy.clone();
    bad_w.image_width = 70_000;
    assert!(
        oj_rgb
            .reconstruct_jpeg_stream(&bad_w, bare_entropy, 8)
            .is_err()
    );
    let mut bad_h = p_oy.clone();
    bad_h.image_length = 70_000;
    assert!(
        oj_rgb
            .reconstruct_jpeg_stream(&bad_h, bare_entropy, 70_000)
            .is_err()
    );
    let mut bad_bps = p_oy.clone();
    bad_bps.bits_per_sample = 300;
    assert!(
        oj_rgb
            .reconstruct_jpeg_stream(&bad_bps, bare_entropy, 8)
            .is_err()
    );
    let mut bad_spp = p_oy.clone();
    bad_spp.samples_per_pixel = 300;
    assert!(
        oj_rgb
            .reconstruct_jpeg_stream(&bad_spp, bare_entropy, 8)
            .is_err()
    );

    let mut wrong_frame = p_oy.clone();
    wrong_frame.image_width = 8;
    assert!(
        oj_dri
            .decode_strip_or_tile(&wrong_frame, &full_dri, &mut out_1)
            .is_err()
    );
    let mut wrong_spp_dec = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 1).unwrap();
    wrong_spp_dec.photometric = Photometric::MinIsBlack;
    assert!(
        oj_rgb
            .decode_strip_or_tile(&wrong_spp_dec, &full_rgb, &mut [0u8; 32])
            .is_err()
    );
    // Raw MCU mode dim mismatch
    let mut oj_raw = OjpegCodec::new();
    oj_raw
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RAW),
        )
        .unwrap();
    assert!(
        oj_raw
            .decode_strip_or_tile(&wrong_frame, &full_dri, &mut out_1)
            .is_err()
    );

    // 5. prepare_ojpeg_from_file with full out-of-line QTables, DCTables, ACTables, DRI, JIFOFFSET/BYTECOUNT!
    let jif_slice = &full_dri[..entropy_start];
    let mut file = Vec::new();
    file.extend_from_slice(b"II\x2A\x00");
    file.extend_from_slice(&0u32.to_le_bytes());

    let strip_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(bare_entropy);
    let strip_bc = u32::try_from(bare_entropy.len()).unwrap();

    let jif_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(jif_slice);
    let jif_bc = u32::try_from(jif_slice.len()).unwrap();

    let mut q_offs = Vec::new();
    for q in &q_tables {
        q_offs.extend_from_slice(&u32::try_from(file.len()).unwrap().to_le_bytes());
        file.extend_from_slice(q);
    }
    let mut dc_offs = Vec::new();
    for dc in &dc_tables {
        dc_offs.extend_from_slice(&u32::try_from(file.len()).unwrap().to_le_bytes());
        file.extend_from_slice(dc);
    }
    let mut ac_offs = Vec::new();
    for ac in &ac_tables {
        ac_offs.extend_from_slice(&u32::try_from(file.len()).unwrap().to_le_bytes());
        file.extend_from_slice(ac);
    }

    // Write bps + arrays out-of-line
    let bps_off = u32::try_from(file.len()).unwrap();
    for _ in 0..3 {
        file.extend_from_slice(&8u16.to_le_bytes());
    }
    let q_arr_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&q_offs);
    let dc_arr_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&dc_offs);
    let ac_arr_off = u32::try_from(file.len()).unwrap();
    file.extend_from_slice(&ac_offs);

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, 16),
        (257, 4, 1, 8),
        (258, 3, 3, bps_off),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, u32::from(Photometric::YCbCr as u16)),
        (273, 4, 1, strip_off),
        (277, 3, 1, 3),
        (278, 4, 1, 8),
        (279, 4, 1, strip_bc),
        (284, 3, 1, 1),
        (512, 3, 1, 1),
        (513, 4, 1, jif_off),
        (514, 4, 1, jif_bc),
        (515, 3, 1, 2),
        (519, 4, u32::try_from(q_tables.len()).unwrap(), q_arr_off),
        (520, 4, u32::try_from(dc_tables.len()).unwrap(), dc_arr_off),
        (521, 4, u32::try_from(ac_tables.len()).unwrap(), ac_arr_off),
        (530, 3, 2, u32::from_le_bytes([2, 0, 2, 0])),
    ];
    entries.sort_by_key(|e| e.0);
    let ifd_off = u32::try_from(file.len()).unwrap();
    file[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    file.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for (tag, ty, count, val) in entries {
        file.extend_from_slice(&tag.to_le_bytes());
        file.extend_from_slice(&ty.to_le_bytes());
        file.extend_from_slice(&count.to_le_bytes());
        file.extend_from_slice(&val.to_le_bytes());
    }
    file.extend_from_slice(&0u32.to_le_bytes());

    let mut tf_full = TiffFile::open(MemIo::from_vec(file), "r").unwrap();
    register_external_codecs_on_file(&mut tf_full);
    tf_full.set_directory(0).unwrap();
    let prepared = prepare_ojpeg_from_file(&mut tf_full).unwrap();
    assert_eq!(
        prepared.get_option(tag_ids::JPEGRESTARTINTERVAL),
        Some(CodecOptionValue::U32(2))
    );
    let mut out_prep = vec![0u8; tf_full.strip_size().unwrap()];
    tf_full.read_encoded_strip(0, &mut out_prep).unwrap();

    // Test bad Huffman table sum > 256 in prepare_ojpeg_from_file + SHORT / LONG8 tag_offsets variants
    let bad_huff_data = vec![20u8; 16];
    let bad_huff_file = build_le_ifd_tiff_single_strip(
        8,
        4,
        1,
        8,
        Photometric::MinIsBlack as u16,
        compression::OJPEG,
        bare_entropy,
        &[(520, 3, 1, u16::try_from(8).unwrap().to_le_bytes().to_vec())],
    );
    let mut bad_huff_file = bad_huff_file;
    // Patch a known offset for bad_huff_data at end of file
    let bad_huff_off = u16::try_from(bad_huff_file.len()).unwrap();
    bad_huff_file.extend_from_slice(&bad_huff_data);
    // Replace offset in IFD entry 520: build fresh cleanly with offset inside strip_off..
    let mut bh_file = Vec::new();
    bh_file.extend_from_slice(b"II\x2A\x00\x00\x00\x00\x00");
    let st_off = 8u32;
    bh_file.extend_from_slice(bare_entropy);
    let bad_tbl_off = u16::try_from(bh_file.len()).unwrap();
    bh_file.extend_from_slice(&bad_huff_data);
    let bh_entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, 8),
        (257, 4, 1, 4),
        (258, 3, 1, 8),
        (259, 3, 1, u32::from(compression::OJPEG)),
        (262, 3, 1, 1),
        (273, 4, 1, st_off),
        (277, 3, 1, 1),
        (278, 4, 1, 4),
        (279, 4, 1, u32::try_from(bare_entropy.len()).unwrap()),
        (284, 3, 1, 1),
        (520, 3, 1, u32::from(bad_tbl_off)), // SHORT count=1 exercises Shorts branch & bad sum > 256!
    ];
    let bh_ifd_off = u32::try_from(bh_file.len()).unwrap();
    bh_file[4..8].copy_from_slice(&bh_ifd_off.to_le_bytes());
    bh_file.extend_from_slice(&u16::try_from(bh_entries.len()).unwrap().to_le_bytes());
    for (t, ty, c, v) in bh_entries {
        bh_file.extend_from_slice(&t.to_le_bytes());
        bh_file.extend_from_slice(&ty.to_le_bytes());
        bh_file.extend_from_slice(&c.to_le_bytes());
        bh_file.extend_from_slice(&v.to_le_bytes());
    }
    bh_file.extend_from_slice(&0u32.to_le_bytes());
    let mut tf_bh = TiffFile::open(MemIo::from_vec(bh_file), "r").unwrap();
    tf_bh.set_directory(0).unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_bh).is_err());

    // Empty Huffman table (sum == 0 -> exercises sum == 0 branch of read_huff_table_at)
    let mut ok0_file = Vec::new();
    ok0_file.extend_from_slice(b"II\x2B\x00\x08\x00\x00\x00"); // BigTIFF LE!
    ok0_file.extend_from_slice(&16u64.to_le_bytes()); // IFD at 16
    let n_ent = 11u64;
    let ifd_start = ok0_file.len();
    ok0_file.extend_from_slice(&n_ent.to_le_bytes());
    let data_base = u64::try_from(ifd_start + 8 + (n_ent as usize) * 20 + 8).unwrap();
    let h0_off = data_base;
    let st0_off = data_base + 16;
    let b_entries: Vec<(u16, u16, u64, u64)> = vec![
        (256, 4, 1, 8),
        (257, 4, 1, 4),
        (258, 3, 1, 8),
        (259, 3, 1, u64::from(compression::OJPEG)),
        (262, 3, 1, 1),
        (273, 16, 1, st0_off),
        (277, 3, 1, 1),
        (278, 4, 1, 4),
        (279, 16, 1, u64::try_from(bare_entropy.len()).unwrap()),
        (284, 3, 1, 1),
        (520, 16, 1, h0_off), // LONG8 exercises tag_offsets Long8s branch + sum==0!
    ];
    for (t, ty, c, v) in b_entries {
        ok0_file.extend_from_slice(&t.to_le_bytes());
        ok0_file.extend_from_slice(&ty.to_le_bytes());
        ok0_file.extend_from_slice(&c.to_le_bytes());
        ok0_file.extend_from_slice(&v.to_le_bytes());
    }
    ok0_file.extend_from_slice(&0u64.to_le_bytes());
    ok0_file.extend_from_slice(&[0u8; 16]); // empty Huffman table (sum == 0)
    ok0_file.extend_from_slice(bare_entropy);
    let _ = (bad_huff_off, st_off);
    let mut tf_bt = TiffFile::open(MemIo::from_vec(ok0_file), "r").unwrap();
    tf_bt.set_directory(0).unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_bt).is_ok());
}

#[test]
fn final_coverage_gaps_and_malformed_ifds() {
    // 1. Deflate: ensure_compressor re-init on level change + libdeflate decode error.
    let mut def = DeflateCodec::adobe_deflate();
    let dp = CodecParams::for_strip(compression::ADOBE_DEFLATE, 8, 4, 8, 1).unwrap();
    def.setup_encode(&dp).unwrap();
    def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(2))
        .unwrap();
    let mut denc = Vec::new();
    def.encode_strip_or_tile(&dp, &[9u8; 32], &mut denc)
        .unwrap();
    def.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::I32(11))
        .unwrap();
    let mut denc11 = Vec::new();
    def.encode_strip_or_tile(&dp, &[9u8; 32], &mut denc11)
        .unwrap();
    assert!(
        def.decode_strip_or_tile(&dp, &[0x78, 0x9C, 0xFF, 0xFF], &mut [0u8; 32])
            .is_err()
    );

    // 2. JBIG & WEBP geometry/alloc/decode option guards.
    let mut jb = JbigCodec::new();
    let bad_jb_bps = CodecParams::for_strip(compression::JBIG, 8, 4, 8, 1).unwrap();
    assert!(
        jb.decode_strip_or_tile(&bad_jb_bps, &[0u8; 4], &mut [0u8; 4])
            .is_err()
    );
    let mut bad_jb_w0 = CodecParams::for_strip(compression::JBIG, 8, 4, 1, 1).unwrap();
    bad_jb_w0.image_width = 0;
    assert!(
        jb.decode_strip_or_tile(&bad_jb_w0, &[0u8; 4], &mut [0u8; 4])
            .is_err()
    );
    let mut cap_jb = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
    cap_jb.open_options.max_single_mem_alloc = Some(4);
    assert!(
        jb.decode_strip_or_tile(&cap_jb, &[0u8; 8], &mut [0u8; 8])
            .is_err()
    );

    let mut wp = WebpCodec::new();
    let mut p_wp = CodecParams::for_strip(compression::WEBP, 8, 4, 8, 3).unwrap();
    p_wp.photometric = Photometric::Rgb;
    let mut wp_enc = Vec::new();
    wp.encode_strip_or_tile(&p_wp, &[50u8; 8 * 4 * 3], &mut wp_enc)
        .unwrap();
    let mut bad_wp_bps = p_wp.clone();
    bad_wp_bps.bits_per_sample = 16;
    assert!(wp.setup_decode(&bad_wp_bps).is_err());
    assert!(
        wp.encode_strip_or_tile(&bad_wp_bps, &[0u8; 8], &mut Vec::new())
            .is_err()
    );
    let mut bad_wp_w0 = p_wp.clone();
    bad_wp_w0.image_width = 0;
    assert!(wp.setup_decode(&bad_wp_w0).is_err());
    assert!(
        wp.encode_strip_or_tile(&bad_wp_w0, &[0u8; 8], &mut Vec::new())
            .is_err()
    );
    assert!(
        wp.decode_strip_or_tile(&p_wp, &wp_enc, &mut [0u8; 3])
            .is_err()
    );
    let mut cap_wp = p_wp.clone();
    cap_wp.open_options.max_single_mem_alloc = Some(96); // y_ring = 16 * 24 = 384 B > 96
    let mut wp_out = vec![0u8; 96];
    assert!(matches!(
        wp.decode_strip_or_tile(&cap_wp, &wp_enc, &mut wp_out),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    cap_wp.open_options.max_single_mem_alloc = Some(1024); // covers y_ring=384B & exercises effective_mem_cap -> max_pixels
    assert_eq!(
        wp.decode_strip_or_tile(&cap_wp, &wp_enc, &mut wp_out)
            .unwrap(),
        96
    );

    // 3. LERC guards + lift_extend Err path (LERC1 on u8 fails inside compress_tiff_lerc) + corrupt decode_samples.
    let mut lr = LercCodec::new();
    assert!(
        lr.set_option(tag_ids::ZIPQUALITY, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    let mut bad_lr_sf = CodecParams::for_strip(compression::LERC, 4, 3, 8, 1).unwrap();
    bad_lr_sf.sample_format = SampleFormat::Void;
    assert!(lr.setup_decode(&bad_lr_sf).is_err());
    assert!(
        lr.decode_strip_or_tile(&bad_lr_sf, &[0u8; 4], &mut [0u8; 12])
            .is_err()
    );
    assert!(
        lr.encode_strip_or_tile(&bad_lr_sf, &[0u8; 12], &mut Vec::new())
            .is_err()
    );
    let mut bad_lr_w0 = CodecParams::for_strip(compression::LERC, 4, 3, 8, 1).unwrap();
    bad_lr_w0.image_width = 0;
    assert!(lr.setup_decode(&bad_lr_w0).is_err());
    assert!(lr.setup_encode(&bad_lr_w0).is_err());
    assert!(
        lr.decode_strip_or_tile(&bad_lr_w0, &[0u8; 4], &mut [0u8; 12])
            .is_err()
    );
    assert!(
        lr.encode_strip_or_tile(&bad_lr_w0, &[0u8; 12], &mut Vec::new())
            .is_err()
    );
    let ok_lr = CodecParams::for_strip(compression::LERC, 4, 3, 8, 1).unwrap();
    let mut l2_enc = Vec::new();
    lr.encode_strip_or_tile(&ok_lr, &(0..12u8).collect::<Vec<_>>(), &mut l2_enc)
        .unwrap();
    assert!(
        lr.decode_strip_or_tile(&ok_lr, &l2_enc, &mut [0u8; 5])
            .is_err()
    );
    if l2_enc.len() > 2 {
        // Truncate payload after valid Lerc2 header so parse_blob_info passes & decode_samples fails!
        assert!(
            lr.decode_strip_or_tile(&ok_lr, &l2_enc[..l2_enc.len() - 2], &mut [0u8; 12])
                .is_err()
        );
    }
    lr.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::I32(0))
        .unwrap();
    assert!(
        lr.encode_strip_or_tile(&ok_lr, &[1u8; 12], &mut Vec::new())
            .is_err()
    );

    // 4. JPEG remaining error paths + ycbcr_rgb_row_bytes overflow + baseline 4ch Unknown(4) error.
    let mut jpg = JpegCodec::new();
    let mut jpg_rgb_mode = JpegCodec::new();
    jpg_rgb_mode
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    let mut rgb_layout = StrileLayout::new_stripped(16, 8, 3, 8, 8);
    rgb_layout.photometric = Photometric::YCbCr;
    assert_eq!(
        jpg_rgb_mode
            .effective_user_row_bytes(&rgb_layout)
            .unwrap()
            .unwrap(),
        48
    );
    assert!(
        jpg.set_option(tag_ids::YCBCRSUBSAMPLING, &CodecOptionValue::Bytes(vec![1]))
            .is_err()
    );
    assert!(
        jpg.set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::U32((3 << 16) | 3),
        )
        .is_err()
    );
    let mut bad_bps300 = CodecParams::for_strip(compression::JPEG, 8, 4, 300, 1).unwrap();
    assert!(jpg.setup_encode(&bad_bps300).is_err());
    bad_bps300.bits_per_sample = 8;
    bad_bps300.image_width = 0;
    assert!(jpg.setup_decode(&bad_bps300).is_err());
    assert!(jpg.setup_encode(&bad_bps300).is_err());
    assert!(
        jpg.decode_strip_or_tile(&bad_bps300, &[0xFF, 0xD8], &mut [0u8; 8])
            .is_err()
    );
    assert!(
        jpg.encode_strip_or_tile(&bad_bps300, &[0u8; 8], &mut Vec::new())
            .is_err()
    );
    let mut bad_tbl_p = CodecParams::for_strip(compression::JPEG, 8, 4, 8, 3).unwrap();
    bad_tbl_p.photometric = Photometric::MinIsWhite;
    assert!(
        jpg.encode_strip_or_tile(&bad_tbl_p, &[0u8; 96], &mut Vec::new())
            .is_err()
    );

    // Tiled 16-bit read_u16_samples_in wrong length
    let p_t16 = CodecParams::for_tile(compression::JPEG, 4, 4, 16, 1).unwrap();
    let mut jpg_ll = JpegCodec::new();
    jpg_ll
        .set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
        .unwrap();
    jpg_ll
        .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    assert!(
        jpg_ll
            .encode_strip_or_tile(&p_t16, &[0u8; 6], &mut Vec::new())
            .is_err()
    );

    // YCbCr RAW corrupt decode & Lossless RAW encode error & baseline Unknown(4) error
    let mut p_yraw = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 3).unwrap();
    p_yraw.photometric = Photometric::YCbCr;
    assert!(
        jpg.decode_strip_or_tile(&p_yraw, b"badraw", &mut [0u8; 96])
            .is_err()
    );
    assert!(
        jpg_ll
            .encode_strip_or_tile(&p_yraw, &[0u8; 96], &mut Vec::new())
            .is_err()
    );
    let mut p_rgb4_base = CodecParams::for_strip(compression::JPEG, 8, 4, 8, 4).unwrap();
    p_rgb4_base.photometric = Photometric::Rgb;
    let mut jpg_no_tbl = JpegCodec::new();
    jpg_no_tbl
        .set_option(tag_ids::JPEGTABLESMODE, &CodecOptionValue::U32(0))
        .unwrap();
    assert!(
        jpg_no_tbl
            .encode_strip_or_tile(&p_rgb4_base, &[0u8; 128], &mut Vec::new())
            .is_ok()
    );
    let p_too_wide = CodecParams::for_tile(compression::JPEG, 70_000, 1, 8, 1).unwrap();
    let wide_in = vec![0u8; 70_000];
    assert!(
        jpg_no_tbl
            .encode_strip_or_tile(&p_too_wide, &wide_in, &mut Vec::new())
            .is_err()
    );
    let mut jpg_with_tbl = JpegCodec::new();
    assert!(
        jpg_with_tbl
            .encode_strip_or_tile(&p_too_wide, &wide_in, &mut Vec::new())
            .is_err()
    );

    // JPEG decode_options_for cap: passes checked_alloc_guard (cap > output.len()) and reaches decode_with_options cap
    let mut p_cmyk = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 4).unwrap();
    p_cmyk.photometric = Photometric::Separated;
    let mut enc_cm = Vec::new();
    jpg.encode_strip_or_tile(&p_cmyk, &[55u8; 256], &mut enc_cm)
        .unwrap();
    p_cmyk.open_options.max_single_mem_alloc = Some(300);
    let mut dec_cm = vec![0u8; 256];
    assert!(
        jpg.decode_strip_or_tile(&p_cmyk, &enc_cm, &mut dec_cm)
            .is_err()
    );

    // 5. OJPEG remaining branches: raw QTables, raw Huff, truncated DHT counts, scan_markers RST/stuffing/EOF FF,
    // Case 1 !SOF lossless, geometry errors, and prepare_ojpeg_from_file I/O + option failure paths.
    let mut oj = OjpegCodec::new();
    assert!(
        oj.set_option(
            tag_ids::JPEGQTABLES,
            &CodecOptionValue::Bytes(vec![16u8; 64])
        )
        .unwrap()
    );
    let mut raw_h = vec![0u8; 16];
    raw_h[1] = 1;
    raw_h.push(0);
    assert!(
        oj.set_option(
            tag_ids::JPEGDCTABLES,
            &CodecOptionValue::Bytes(raw_h.clone())
        )
        .unwrap()
    );
    assert!(
        oj.set_option(
            tag_ids::JPEGACTABLES,
            &CodecOptionValue::Bytes(raw_h.clone())
        )
        .unwrap()
    );
    // Truncated DHT counts on second table in a DHT marker segment
    let mut bad_dht_seg = vec![0xFF, 0xC4, 0x00, 21, 0x00];
    bad_dht_seg.extend_from_slice(&[0u8; 16]);
    bad_dht_seg.extend_from_slice(&[0x01, 0x00]); // second table starts, < 16 bytes remain!
    assert!(
        oj.set_option(tag_ids::JPEGDCTABLES, &CodecOptionValue::Bytes(bad_dht_seg))
            .is_err()
    );

    // scan_markers with FF 00 stuffing, RST0 (FF D0), APP0, trailing FF
    let p_oj8 = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 1).unwrap();
    let mut oj_ll = OjpegCodec::new();
    oj_ll
        .set_option(tag_ids::JPEGPROC, &CodecOptionValue::U32(JPEGPROC_LOSSLESS))
        .unwrap();
    oj_ll.set_huff_tables(false, vec![raw_h]).unwrap();
    let soi_app_rst = [
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x02, 0xFF, 0x00, 0xFF, 0xD0, 0xFF, 0xDA, 0x00, 0x08, 0x01,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF,
    ];
    let rec = oj_ll
        .reconstruct_jpeg_stream(&p_oj8, &soi_app_rst, 4)
        .unwrap();
    assert!(rec.ends_with(&[0xFF, 0xD9]));

    let mut oj_w0 = p_oj8.clone();
    oj_w0.image_width = 0;
    assert!(oj.setup_decode(&oj_w0).is_err());
    assert!(
        oj.decode_strip_or_tile(&oj_w0, &[0xFF, 0xD8], &mut [0u8; 8])
            .is_err()
    );

    // prepare_ojpeg_from_file error paths across bad tags, alloc caps, and short reads!
    let make_ojpeg_ifd_bytes = |extra: Vec<(u16, u16, u32, u32)>| {
        let mut f = Vec::new();
        f.extend_from_slice(b"II\x2A\x00\x00\x00\x00\x00");
        let strip_off = 8u32;
        f.extend_from_slice(&[0u8; 8]);
        let mut ents: Vec<(u16, u16, u32, u32)> = vec![
            (256, 4, 1, 8),
            (257, 4, 1, 4),
            (258, 3, 1, 8),
            (259, 3, 1, u32::from(compression::OJPEG)),
            (262, 3, 1, 1),
            (273, 4, 1, strip_off),
            (277, 3, 1, 1),
            (278, 4, 1, 4),
            (279, 4, 1, 8),
            (284, 3, 1, 1),
        ];
        ents.extend(extra);
        ents.sort_by_key(|e| e.0);
        let ifd = u32::try_from(f.len()).unwrap();
        f[4..8].copy_from_slice(&ifd.to_le_bytes());
        f.extend_from_slice(&u16::try_from(ents.len()).unwrap().to_le_bytes());
        for (t, ty, cnt, val) in ents {
            f.extend_from_slice(&t.to_le_bytes());
            f.extend_from_slice(&ty.to_le_bytes());
            f.extend_from_slice(&cnt.to_le_bytes());
            f.extend_from_slice(&val.to_le_bytes());
        }
        f.extend_from_slice(&0u32.to_le_bytes());
        f
    };

    for (extra, cap) in [
        (vec![(512, 3, 1, 9)], None), // invalid JPEGPROC
        (vec![(530, 3, 2, u32::from_le_bytes([1, 0, 4, 0]))], None), // invalid YCbCr subsampling (1x4 unsupported by JPEG)
        (vec![(513, 4, 1, 8), (514, 4, 1, 4096)], Some(2048u64)), // JIF alloc limit (>1056 IFD, <4096 JIF)
        (vec![(513, 4, 1, 999_999), (514, 4, 1, 8)], None),       // JIF read_at EOF
        (vec![(519, 4, 1, 999_999)], None),                       // QTable read_at EOF
        (vec![(520, 4, 1, 999_999)], None),                       // DCTable read_at EOF
        (vec![(521, 4, 1, 999_999)], None),                       // ACTable read_at EOF
    ] {
        let bytes = make_ojpeg_ifd_bytes(extra.clone());
        let opts = OpenOptions {
            max_single_mem_alloc: cap,
            ..OpenOptions::default()
        };
        let mut tf = TiffFile::open_with_options(
            MemIo::from_vec(bytes),
            "r",
            opts,
            IfdReadOptions::default(),
        )
        .unwrap();
        tf.set_directory(0).unwrap();
        assert!(
            prepare_ojpeg_from_file(&mut tf).is_err(),
            "expected err for extra={extra:?} cap={cap:?}"
        );
    }
    // Out-of-range LONG 70_000 for SHORT tag 515 (JPEGRESTARTINTERVAL) is dropped during IFD load.
    {
        let bytes_dri = make_ojpeg_ifd_bytes(vec![(515, 4, 1, 70_000)]);
        let tf_dri = TiffFile::open(MemIo::from_vec(bytes_dri), "r").unwrap();
        assert_ne!(
            tf_dri
                .get_field(tag_ids::JPEGRESTARTINTERVAL)
                .and_then(|v| v.first_u64()),
            Some(70_000)
        );
    }

    // Huffman table whose 16 counts sum to 5, located 2 bytes from EOF so reading values fails!
    let mut trunc_h = make_ojpeg_ifd_bytes(vec![(520, 4, 1, 10_000)]);
    let h_off = u32::try_from(trunc_h.len()).unwrap();
    let idx_520 = trunc_h
        .windows(2)
        .rposition(|w| w == 520u16.to_le_bytes())
        .unwrap();
    trunc_h[idx_520 + 8..idx_520 + 12].copy_from_slice(&h_off.to_le_bytes());
    let mut counts = [0u8; 16];
    counts[0] = 5;
    trunc_h.extend_from_slice(&counts);
    trunc_h.extend_from_slice(&[1, 2]); // only 2 of 5 symbol bytes!
    let mut tf_tr = TiffFile::open(MemIo::from_vec(trunc_h), "r").unwrap();
    tf_tr.set_directory(0).unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_tr).is_err());

    // 6. Final precision coverage sweeps for webp / lerc / jpeg / ojpeg branches:
    assert!(wp.setup_encode(&bad_wp_w0).is_err());
    let mut bad_wp_h20k = p_wp.clone();
    bad_wp_h20k.image_length = 20_000;
    bad_wp_h20k.rows_per_strip = 20_000;
    assert!(
        wp.encode_strip_or_tile(&bad_wp_h20k, &vec![0u8; 8 * 20_000 * 3], &mut Vec::new())
            .is_err()
    );

    lr.set_option(tag_ids::LERC_VERSION, &CodecOptionValue::I32(4))
        .unwrap();
    assert!(
        lr.decode_strip_or_tile(&ok_lr, &[0x78, 0x9C, 0xFF, 0xFF], &mut [0u8; 12])
            .is_err()
    );
    assert!(
        lr.encode_strip_or_tile(&ok_lr, &[0u8; 5], &mut Vec::new())
            .is_err()
    );
    let p_lr16 = CodecParams::for_strip(compression::LERC, 16, 16, 8, 1).unwrap();
    let lr16_in: Vec<u8> = (0usize..256).map(|i| ((i * 29) ^ (i >> 1)) as u8).collect();
    let mut lr16_blob = Vec::new();
    lr.encode_strip_or_tile(&p_lr16, &lr16_in, &mut lr16_blob)
        .unwrap();
    let bl = lr16_blob.len();
    lr16_blob[bl - 3] ^= 0xFF;
    lr16_blob[bl - 2] ^= 0xFF;
    let mut lr16_dec = [0u8; 256];
    assert!(matches!(
        lr.decode_strip_or_tile(&p_lr16, &lr16_blob, &mut lr16_dec),
        Err(TiffError::CodecError(_))
    ));

    assert!(jpg.setup_decode(&bad_tbl_p).is_err());
    assert!(
        jpg.decode_strip_or_tile(&bad_tbl_p, &[0xFF, 0xD8], &mut [0u8; 96])
            .is_err()
    );
    assert!(
        jpg_no_tbl
            .encode_strip_or_tile(&bad_tbl_p, &[0u8; 96], &mut Vec::new())
            .is_err()
    );
    let mut jpg_y14 = JpegCodec::new();
    let mut l_y14 = StrileLayout::new_stripped(8, 8, 3, 8, 8);
    l_y14.ycbcr_subsampling = [1, 4];
    assert!(jpg_y14.effective_user_row_bytes(&l_y14).is_none());
    let mut p_y14 = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 3).unwrap();
    p_y14.photometric = Photometric::YCbCr;
    assert!(jpg_y14.setup_encode(&p_y14).is_ok());
    assert!(
        jpg_y14
            .set_option(
                tag_ids::YCBCRSUBSAMPLING,
                &CodecOptionValue::Bytes(vec![1, 4])
            )
            .is_err()
    );
    let mut p12_raw_tile = CodecParams::for_tile(compression::JPEG, 8, 8, 12, 3).unwrap();
    p12_raw_tile.photometric = Photometric::YCbCr;
    assert!(
        jpg_no_tbl
            .encode_strip_or_tile(&p12_raw_tile, &[0u8; 5], &mut Vec::new())
            .is_err()
    );

    // OJPEG remaining edge branches
    assert!(
        oj.set_option(
            tag_ids::JPEGRESTARTINTERVAL,
            &CodecOptionValue::Bytes(vec![])
        )
        .is_err()
    );
    assert!(
        oj.set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(70_000))
            .is_err()
    );
    assert!(
        oj.set_option(tag_ids::JPEGCOLORMODE, &CodecOptionValue::Bytes(vec![]))
            .is_err()
    );
    assert!(
        oj.reconstruct_jpeg_stream(&oj_w0, &[0xFF, 0xD8], 4)
            .is_err()
    );
    let mut p_bom_oj = p_oj8.clone();
    p_bom_oj.open_options.max_single_mem_alloc = Some(16);
    assert!(
        oj.reconstruct_jpeg_stream(&p_bom_oj, &[0u8; 64], 4)
            .is_err()
    );
    // scan_markers trailing 0xFF at EOF (Case 1 !SOF with inline DQT + DHT, no SOS)
    let mut soi_dqt_dht_ff = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    soi_dqt_dht_ff.extend_from_slice(&[16u8; 64]);
    soi_dqt_dht_ff.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
    soi_dqt_dht_ff.extend_from_slice(&[0u8; 17]);
    soi_dqt_dht_ff.push(0xFF);
    let _ = oj_ll
        .reconstruct_jpeg_stream(&p_oj8, &soi_dqt_dht_ff, 4)
        .unwrap();
    let mut bad_w_oj = p_oj8.clone();
    bad_w_oj.image_width = 70_000;
    assert!(
        oj_ll
            .reconstruct_jpeg_stream(&bad_w_oj, &[0xFF, 0xD8], 4)
            .is_err()
    );

    // Case 1 else branch (SOI + SOF + DQT + DHT + EOI, DRI=0) & Case 2 DRI-in-JIF + EOI & Case 3 inline DQT/DHT/SOF
    let mut cfg_g = EncodeConfig::new(8, 4, ColorSpace::Grayscale);
    cfg_g.write_jfif = false;
    cfg_g.write_adobe_app14 = false;
    let full_g = encode_u8(&[100u8; 32], &cfg_g).unwrap();
    let oj_clean = OjpegCodec::new();
    let r_case1 = oj_clean
        .reconstruct_jpeg_stream(&p_oj8, &full_g, 4)
        .unwrap();
    assert_eq!(r_case1, full_g);

    // Case 2: jif already contains DRI and SOS, strip ends with EOI
    let mut cfg_gd = cfg_g.clone();
    cfg_gd.restart_interval = 2;
    let full_gd = encode_u8(&[100u8; 32], &cfg_gd).unwrap();
    let gd_sos = full_gd.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let gd_sos_end = gd_sos
        + 2
        + usize::from(u16::from_be_bytes([
            full_gd[gd_sos + 2],
            full_gd[gd_sos + 3],
        ]));
    let mut oj_c2 = OjpegCodec::new();
    oj_c2
        .set_option(tag_ids::JPEGRESTARTINTERVAL, &CodecOptionValue::U32(2))
        .unwrap();
    oj_c2.set_jif_stream(full_gd[..gd_sos_end].to_vec());
    let r_case2 = oj_c2
        .reconstruct_jpeg_stream(&p_oj8, &full_gd[gd_sos..], 4)
        .unwrap();
    assert!(r_case2.ends_with(&[0xFF, 0xD9]));

    // Case 3: strip has inline DQT + DHT + SOF + SOS (just missing leading SOI!)
    let mut oj_c3 = OjpegCodec::new();
    oj_c3.set_huff_tables(false, vec![vec![0u8; 16]]).unwrap();
    let r_case3 = oj_c3
        .reconstruct_jpeg_stream(&p_oj8, &full_g[2..], 4)
        .unwrap();
    assert_eq!(r_case3, full_g);

    // PlanarConfig::Separate + RAW MCU error + output buffer too small on OjpegCodec
    let mut p_oj_sep = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 3).unwrap();
    p_oj_sep.photometric = Photometric::Rgb;
    p_oj_sep.planar_config = PlanarConfig::Separate;
    let mut dec_oj_sep = [0u8; 32];
    assert_eq!(
        oj_clean
            .clone()
            .decode_strip_or_tile(&p_oj_sep, &full_g, &mut dec_oj_sep)
            .unwrap(),
        32
    );
    let mut oj_short_out = OjpegCodec::new();
    oj_short_out
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    assert!(
        oj_short_out
            .decode_strip_or_tile(&p_oj8, &full_g, &mut [0u8; 4])
            .is_err()
    );
    let mut p_oj_y = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 3).unwrap();
    p_oj_y.photometric = Photometric::YCbCr;
    assert!(
        oj_clean
            .clone()
            .decode_strip_or_tile(&p_oj_y, &full_g, &mut [0u8; 96])
            .is_err()
    );
}

#[test]
fn out_of_the_box_registry_all_21_schemes_and_16_pseudotags() {
    use libtiff_core::{BUILTIN_SCHEMES, Orientation, read_rgba_image_oriented};

    for reg in [
        RasterCodecRegistry::new(),
        RasterCodecRegistry::with_builtin_codecs(),
        RasterCodecRegistry::with_builtins(),
        RasterCodecRegistry::default(),
    ] {
        assert_eq!(BUILTIN_SCHEMES.len(), 21);
        assert_eq!(reg.get_configured_codecs().len(), 21);
        for &(scheme, _) in BUILTIN_SCHEMES {
            assert!(
                reg.is_codec_configured(scheme),
                "scheme {scheme} should be configured by default"
            );
            assert!(reg.create_codec(scheme).is_ok(), "create_codec({scheme})");
        }
    }

    // Fresh TiffFile supports all 21 schemes without register_external_codecs_on_file.
    let probe = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    for &(scheme, _) in BUILTIN_SCHEMES {
        assert!(probe.is_codec_configured(scheme));
    }

    let init_writer = |comp: u16, w: u32, h: u32, spp: u16, bps: u16, photo: Photometric| {
        let mut wf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        wf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .unwrap();
        wf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
            .unwrap();
        wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .unwrap();
        wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
            .unwrap();
        wf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
            .unwrap();
        wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![h]))
            .unwrap();
        wf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
            .unwrap();
        wf
    };

    // 1. Deflate (ZIPQUALITY, DEFLATE_SUBCODEC)
    for comp in [compression::ADOBE_DEFLATE, compression::DEFLATE] {
        let mut wf = init_writer(comp, 8, 4, 3, 8, Photometric::Rgb);
        wf.set_field(tag_ids::ZIPQUALITY, TagValue::SLongs(vec![7]))
            .unwrap();
        wf.set_field(
            tag_ids::DEFLATE_SUBCODEC,
            TagValue::Longs(vec![DEFLATE_SUBCODEC_ZLIB as u32]),
        )
        .unwrap();
        assert_eq!(
            wf.get_field(tag_ids::ZIPQUALITY).as_deref(),
            Some(&TagValue::SLongs(vec![7]))
        );
        assert_eq!(
            wf.get_field(tag_ids::DEFLATE_SUBCODEC).as_deref(),
            Some(&TagValue::SLongs(vec![DEFLATE_SUBCODEC_ZLIB]))
        );
        wf.set_field(
            tag_ids::DEFLATE_SUBCODEC,
            TagValue::SLongs(vec![DEFLATE_SUBCODEC_LIBDEFLATE]),
        )
        .unwrap();
        let px: Vec<u8> = (0u8..96).map(|i| i.wrapping_mul(5)).collect();
        wf.write_encoded_strip(0, &px).unwrap();
        let bytes = wf.close().unwrap().into_vec();
        let mut rf = TiffFile::open(MemIo::from_vec(bytes), "r").unwrap();
        rf.set_directory(0).unwrap();
        let mut dec = vec![0u8; px.len()];
        rf.read_encoded_strip(0, &mut dec).unwrap();
        assert_eq!(dec, px);
    }

    // 2. JPEG (JPEGQUALITY, JPEGCOLORMODE, JPEGTABLESMODE, auto-synced JPEGTABLES, read-only JPEGCOLORMODE, RGBA)
    {
        let (w, h) = (16u32, 16u32);
        let rgb: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [
                        (x * 16).min(255) as u8,
                        (y * 16).min(255) as u8,
                        ((x + y) * 8).min(255) as u8,
                    ]
                })
            })
            .collect();
        let mut wf = init_writer(compression::JPEG, w, h, 3, 8, Photometric::YCbCr);
        wf.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2, 2]))
            .unwrap();
        wf.set_field(tag_ids::JPEGQUALITY, TagValue::SLongs(vec![94]))
            .unwrap();
        wf.set_field(
            tag_ids::JPEGCOLORMODE,
            TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
        )
        .unwrap();
        wf.set_field(
            tag_ids::JPEGTABLESMODE,
            TagValue::Longs(vec![JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF]),
        )
        .unwrap();
        assert_eq!(
            wf.get_field(tag_ids::JPEGQUALITY).as_deref(),
            Some(&TagValue::SLongs(vec![94]))
        );
        assert_eq!(
            wf.get_field(tag_ids::JPEGCOLORMODE).as_deref(),
            Some(&TagValue::SLongs(vec![JPEGCOLORMODE_RGB]))
        );
        assert_eq!(
            wf.get_field(tag_ids::JPEGTABLESMODE).as_deref(),
            Some(&TagValue::Longs(vec![
                JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF
            ]))
        );
        // Write without manually setting JPEGTABLES: auto-generated tables must sync to IFD!
        wf.write_encoded_strip(0, &rgb).unwrap();
        assert!(wf.get_field(tag_ids::JPEGTABLES).is_some());
        let bytes = wf.close().unwrap().into_vec();

        let mut rf = TiffFile::open(MemIo::from_vec(bytes.clone()), "r").unwrap();
        rf.set_directory(0).unwrap();
        assert!(rf.get_field(tag_ids::JPEGTABLES).is_some());
        // Default RAW mode + RGBA conversion
        let rgba_raw = read_rgba_image_oriented(&mut rf, Orientation::TopLeft, true).unwrap();
        assert_eq!(rgba_raw.width, w);
        assert_eq!(rgba_raw.height, h);

        // Runtime JPEGCOLORMODE_RGB on read-only TiffFile!
        let mut rf_rgb = TiffFile::open(MemIo::from_vec(bytes), "r").unwrap();
        rf_rgb.set_directory(0).unwrap();
        rf_rgb
            .set_field(
                tag_ids::JPEGCOLORMODE,
                TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
            )
            .unwrap();
        assert_eq!(rf_rgb.rgba_header().photometric, Photometric::Rgb);
        let mut dec_rgb = vec![0u8; rgb.len()];
        rf_rgb.read_encoded_strip(0, &mut dec_rgb).unwrap();
        let max_d = dec_rgb
            .iter()
            .zip(&rgb)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max_d <= 12, "JPEG RGB decode max_d={max_d}");
        let rgba_rgb = read_rgba_image_oriented(&mut rf_rgb, Orientation::TopLeft, true).unwrap();
        assert_eq!(rgba_rgb.pixels.len(), (w * h) as usize);
    }

    // 3. JBIG (JBIGOPTIONS)
    {
        let mut wf = init_writer(compression::JBIG, 16, 8, 1, 1, Photometric::MinIsWhite);
        let opts = u32::from(jbig_options::TPBON | jbig_options::LRLTWO);
        wf.set_field(tag_ids::JBIGOPTIONS, TagValue::Longs(vec![opts]))
            .unwrap();
        assert_eq!(
            wf.get_field(tag_ids::JBIGOPTIONS).as_deref(),
            Some(&TagValue::Longs(vec![opts]))
        );
        let mono: Vec<u8> = (0u8..16).map(|i| i.wrapping_mul(19)).collect();
        wf.write_encoded_strip(0, &mono).unwrap();
        let bytes = wf.close().unwrap().into_vec();
        let mut rf = TiffFile::open(MemIo::from_vec(bytes), "r").unwrap();
        rf.set_directory(0).unwrap();
        rf.set_field(tag_ids::JBIGOPTIONS, TagValue::Longs(vec![opts]))
            .unwrap();
        let mut dec = vec![0u8; mono.len()];
        rf.read_encoded_strip(0, &mut dec).unwrap();
        assert_eq!(dec, mono);
    }

    // 4. LERC (LERC_VERSION, LERC_ADD_COMPRESSION, LERC_MAXZERROR, LERC_PARAMETERS)
    {
        let mut wf = init_writer(compression::LERC, 8, 4, 1, 32, Photometric::MinIsBlack);
        wf.set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::IeeeFp as u16]),
        )
        .unwrap();
        wf.set_field(tag_ids::LERC_PARAMETERS, TagValue::Shorts(vec![4, 1]))
            .unwrap();
        wf.set_field(tag_ids::LERC_PARAMETERS, TagValue::Longs(vec![4, 2]))
            .unwrap();
        assert_eq!(
            libtiff_core::tag_sync::tag_value_to_codec_option(
                tag_ids::LERC_PARAMETERS,
                &TagValue::Long8s(vec![4, 2]),
            ),
            Some(CodecOptionValue::U64(4u64 | (2u64 << 32)))
        );
        wf.set_field(tag_ids::LERC_VERSION, TagValue::SLongs(vec![4]))
            .unwrap();
        wf.set_field(tag_ids::LERC_ADD_COMPRESSION, TagValue::Longs(vec![1]))
            .unwrap();
        wf.set_field(tag_ids::LERC_MAXZERROR, TagValue::Doubles(vec![0.125]))
            .unwrap();
        assert_eq!(
            wf.get_field(tag_ids::LERC_VERSION).as_deref(),
            Some(&TagValue::SLongs(vec![4]))
        );
        assert_eq!(
            wf.get_field(tag_ids::LERC_ADD_COMPRESSION).as_deref(),
            Some(&TagValue::Longs(vec![1]))
        );
        assert_eq!(
            wf.get_field(tag_ids::LERC_MAXZERROR).as_deref(),
            Some(&TagValue::Doubles(vec![0.125]))
        );
        assert_eq!(
            wf.get_field(tag_ids::LERC_PARAMETERS).as_deref(),
            Some(&TagValue::Longs(vec![4, 1]))
        );
        let f32_bytes: Vec<u8> = (0u16..(8 * 4))
            .flat_map(|i| (f32::from(i) * 0.5).to_le_bytes())
            .collect();
        // Auto-syncs LERC_PARAMETERS [4, 1] into IFD on encode
        wf.write_encoded_strip(0, &f32_bytes).unwrap();
        let bytes = wf.close().unwrap().into_vec();
        let mut rf = TiffFile::open(MemIo::from_vec(bytes), "r").unwrap();
        rf.set_directory(0).unwrap();
        assert_eq!(
            rf.get_field(tag_ids::LERC_PARAMETERS).as_deref(),
            Some(&TagValue::Longs(vec![4, 1]))
        );
        let mut dec = vec![0u8; f32_bytes.len()];
        rf.read_encoded_strip(0, &mut dec).unwrap();
        for (a, b) in dec.chunks_exact(4).zip(f32_bytes.chunks_exact(4)) {
            let va = f32::from_le_bytes(a.try_into().unwrap());
            let vb = f32::from_le_bytes(b.try_into().unwrap());
            assert!((va - vb).abs() <= 0.13);
        }
    }

    // 5. LZMA (LZMAPRESET), ZSTD (ZSTD_LEVEL), WEBP (WEBP_LEVEL, WEBP_LOSSLESS, WEBP_LOSSLESS_EXACT)
    {
        let mut wf_lzma = init_writer(compression::LZMA, 8, 4, 1, 8, Photometric::MinIsBlack);
        wf_lzma
            .set_field(tag_ids::LZMAPRESET, TagValue::Longs(vec![3]))
            .unwrap();
        assert_eq!(
            wf_lzma.get_field(tag_ids::LZMAPRESET).as_deref(),
            Some(&TagValue::Longs(vec![3]))
        );
        let data: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(11)).collect();
        wf_lzma.write_encoded_strip(0, &data).unwrap();
        let b_lzma = wf_lzma.close().unwrap().into_vec();
        let mut rf_lzma = TiffFile::open(MemIo::from_vec(b_lzma), "r").unwrap();
        rf_lzma.set_directory(0).unwrap();
        let mut dec_lzma = vec![0u8; data.len()];
        rf_lzma.read_encoded_strip(0, &mut dec_lzma).unwrap();
        assert_eq!(dec_lzma, data);

        let mut wf_zstd = init_writer(compression::ZSTD, 8, 4, 1, 8, Photometric::MinIsBlack);
        wf_zstd
            .set_field(tag_ids::ZSTD_LEVEL, TagValue::SLongs(vec![5]))
            .unwrap();
        assert_eq!(
            wf_zstd.get_field(tag_ids::ZSTD_LEVEL).as_deref(),
            Some(&TagValue::SLongs(vec![5]))
        );
        wf_zstd.write_encoded_strip(0, &data).unwrap();
        let b_zstd = wf_zstd.close().unwrap().into_vec();
        let mut rf_zstd = TiffFile::open(MemIo::from_vec(b_zstd), "r").unwrap();
        rf_zstd.set_directory(0).unwrap();
        let mut dec_zstd = vec![0u8; data.len()];
        rf_zstd.read_encoded_strip(0, &mut dec_zstd).unwrap();
        assert_eq!(dec_zstd, data);

        let mut wf_webp = init_writer(compression::WEBP, 8, 4, 4, 8, Photometric::Rgb);
        wf_webp
            .set_field(tag_ids::WEBP_LEVEL, TagValue::SLongs(vec![90]))
            .unwrap();
        wf_webp
            .set_field(tag_ids::WEBP_LOSSLESS, TagValue::SLongs(vec![1]))
            .unwrap();
        wf_webp
            .set_field(tag_ids::WEBP_LOSSLESS_EXACT, TagValue::SLongs(vec![1]))
            .unwrap();
        assert_eq!(
            wf_webp.get_field(tag_ids::WEBP_LEVEL).as_deref(),
            Some(&TagValue::SLongs(vec![90]))
        );
        assert_eq!(
            wf_webp.get_field(tag_ids::WEBP_LOSSLESS).as_deref(),
            Some(&TagValue::SLongs(vec![1]))
        );
        assert_eq!(
            wf_webp.get_field(tag_ids::WEBP_LOSSLESS_EXACT).as_deref(),
            Some(&TagValue::SLongs(vec![1]))
        );
        let rgba: Vec<u8> = (0u8..32)
            .flat_map(|i| [i.wrapping_mul(7), 42, 99, 0])
            .collect();
        wf_webp.write_encoded_strip(0, &rgba).unwrap();
        let b_webp = wf_webp.close().unwrap().into_vec();
        let mut rf_webp = TiffFile::open(MemIo::from_vec(b_webp), "r").unwrap();
        rf_webp.set_directory(0).unwrap();
        let mut dec_webp = vec![0u8; rgba.len()];
        rf_webp.read_encoded_strip(0, &mut dec_webp).unwrap();
        assert_eq!(dec_webp, rgba);
    }
}

#[test]
fn ojpeg_auto_preparation_and_rgba_out_of_the_box() {
    use jpeg_rs::{DecodeOptions, decode_with_options};
    use libtiff_core::{Orientation, read_rgba_image_oriented};

    let (w, h) = (16u32, 16u32);
    let rgb: Vec<u8> = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    (x * 16).min(255) as u8,
                    (y * 16).min(255) as u8,
                    ((x + y) * 8).min(255) as u8,
                ]
            })
        })
        .collect();
    let mut cfg = EncodeConfig::new(w, h, ColorSpace::YCbCr);
    cfg.quality = 92;
    cfg.write_jfif = false;
    cfg.write_adobe_app14 = false;
    let jpeg_stream = encode_u8(&rgb, &cfg).unwrap();
    let ref_decoded = decode_with_options(&jpeg_stream, &DecodeOptions::default()).unwrap();

    let extra = vec![
        (
            tag_ids::JPEGPROC as u16,
            3u16,
            1u32,
            1u16.to_le_bytes().to_vec(),
        ),
        (
            tag_ids::YCBCRSUBSAMPLING as u16,
            3u16,
            2u32,
            [2u8, 0, 2, 0].to_vec(),
        ),
    ];
    let mut raw_tiff = build_le_ifd_tiff_single_strip(
        w,
        h,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        &jpeg_stream,
        &extra,
    );
    // Inject JPEGIFOFFSET (513) & JPEGIFBYTECOUNT (514) pointing to Strip 0 offset 8.
    let ifd_off = usize::try_from(u32::from_le_bytes(raw_tiff[4..8].try_into().unwrap())).unwrap();
    let entry_count = u16::from_le_bytes(raw_tiff[ifd_off..ifd_off + 2].try_into().unwrap());
    let mut entries = Vec::new();
    for i in 0..usize::from(entry_count) {
        let base = ifd_off + 2 + i * 12;
        entries.push(raw_tiff[base..base + 12].to_vec());
    }
    let mk_long = |tag: u16, val: u32| {
        let mut e = Vec::with_capacity(12);
        e.extend_from_slice(&tag.to_le_bytes());
        e.extend_from_slice(&4u16.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.extend_from_slice(&val.to_le_bytes());
        e
    };
    entries.push(mk_long(513, 8));
    entries.push(mk_long(514, u32::try_from(jpeg_stream.len()).unwrap()));
    entries.sort_by_key(|e| u16::from_le_bytes([e[0], e[1]]));
    raw_tiff.truncate(ifd_off);
    raw_tiff.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for e in entries {
        raw_tiff.extend_from_slice(&e);
    }
    raw_tiff.extend_from_slice(&0u32.to_le_bytes());

    // Open WITHOUT register_external_codecs_on_file and WITHOUT prepare_ojpeg_from_file!
    let mut tf_raw = TiffFile::open(MemIo::from_vec(raw_tiff.clone()), "r").unwrap();
    tf_raw.set_directory(0).unwrap();
    let rgba_via_raw = read_rgba_image_oriented(&mut tf_raw, Orientation::TopLeft, true).unwrap();
    assert_eq!(rgba_via_raw.width, w);
    assert_eq!(rgba_via_raw.height, h);

    // Reopen and set JPEGCOLORMODE_RGB before decode -> auto-prepare preserves color_mode & RGBA succeeds!
    let mut tf_rgb = TiffFile::open(MemIo::from_vec(raw_tiff), "r").unwrap();
    tf_rgb.set_directory(0).unwrap();
    tf_rgb
        .set_field(
            tag_ids::JPEGCOLORMODE,
            TagValue::SLongs(vec![JPEGCOLORMODE_RGB]),
        )
        .unwrap();
    assert_eq!(tf_rgb.rgba_header().photometric, Photometric::Rgb);
    let mut out_rgb = vec![0u8; rgb.len()];
    tf_rgb.read_encoded_strip(0, &mut out_rgb).unwrap();
    let jpeg_rs::SampleBuffer::U8(ref_samples) = &ref_decoded.samples else {
        panic!("expected 8-bit JPEG reference samples");
    };
    assert_eq!(&out_rgb, ref_samples);
    let max_diff = out_rgb
        .iter()
        .zip(&rgb)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 14,
        "auto-prepared OJPEG RGB max_diff={max_diff}"
    );
    let rgba_via_rgb = read_rgba_image_oriented(&mut tf_rgb, Orientation::TopLeft, true).unwrap();
    assert_eq!(rgba_via_rgb.pixels.len(), (w * h) as usize);
}

#[test]
fn wave_r1_s19_regressions() {
    // Deflate/ZSTD/LZMA support predictors + full-RowsPerStrip partial final strip + trailing garbage.
    assert!(Codec::supports_predictor(&DeflateCodec::adobe_deflate()));
    assert!(Codec::supports_predictor(&ZstdCodec::new()));
    assert!(Codec::supports_predictor(&LzmaCodec::new()));

    let p_partial = CodecParams::for_strip(compression::ADOBE_DEFLATE, 4, 3, 8, 1).unwrap();
    let row_data = vec![10u8, 20, 30, 40];
    let mut def = DeflateCodec::adobe_deflate();
    let p_1row = CodecParams::for_strip(compression::ADOBE_DEFLATE, 4, 1, 8, 1).unwrap();
    def.setup_encode(&p_1row).unwrap();
    let mut def_stream = Vec::new();
    def.encode_strip_or_tile(&p_1row, &row_data, &mut def_stream)
        .unwrap();
    def_stream.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]); // trailing pad garbage
    def.setup_decode(&p_partial).unwrap();
    let mut full_strip_buf = vec![0u8; 12]; // RowsPerStrip=3 * 4B while stream has 1 row
    assert_eq!(
        def.decode_strip_or_tile(&p_partial, &def_stream, &mut full_strip_buf)
            .unwrap(),
        4
    );
    assert_eq!(&full_strip_buf[..4], &row_data[..]);

    // LERC UnassociatedAlpha (n_depth=3, n_bands=1, n_masks=1) + tight OpenOptions budget.
    let mut lerc = LercCodec::new();
    let p_rgba = CodecParams::for_strip(compression::LERC, 2, 2, 8, 4).unwrap();
    let rgb = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let mask = [1u8, 0, 1, 0];
    let blob =
        lerc_encode_raw(&rgb, 3, 2, 2, 1, 1, Some(&mask), 0.0, CodecVersion::Lerc2V4).unwrap();
    lerc.setup_decode(&p_rgba).unwrap();
    let mut rgba_out = vec![0u8; 16];
    assert_eq!(
        lerc.decode_strip_or_tile(&p_rgba, &blob, &mut rgba_out)
            .unwrap(),
        16
    );
    assert_eq!(lerc.last_decoded_mask(), Some((1, mask.as_slice())));
    assert_eq!(&rgba_out[0..4], &[10, 20, 30, 255]);
    assert_eq!(&rgba_out[4..8], &[0, 0, 0, 0]);
    assert_eq!(&rgba_out[8..12], &[70, 80, 90, 255]);
    assert_eq!(&rgba_out[12..16], &[0, 0, 0, 0]);

    let mut p_tight = p_rgba.clone();
    p_tight.open_options = OpenOptions {
        max_cumulated_mem_alloc: Some(8),
        ..OpenOptions::default()
    };
    assert!(
        lerc.decode_strip_or_tile(&p_tight, &blob, &mut rgba_out)
            .is_err()
    );

    // JPEG 12-bit row-by-row 1x2 and 3x2 roundtrip + inspect_sof_subsampling + precision validation.
    for (w, h) in [(1u32, 2u32), (3, 2)] {
        let mut p12 = CodecParams::for_strip(compression::JPEG, w, h, 12, 1).unwrap();
        p12.photometric = Photometric::MinIsBlack;
        let row_bytes = usize::try_from(w * 12).unwrap().div_ceil(8);
        let packed_in = vec![0x5Au8; row_bytes * h as usize];
        let mut j = JpegCodec::new();
        j.setup_encode(&p12).unwrap();
        let mut enc = Vec::new();
        j.encode_strip_or_tile(&p12, &packed_in, &mut enc).unwrap();
        j.setup_decode(&p12).unwrap();
        let mut dec = vec![0u8; packed_in.len()];
        assert_eq!(
            j.decode_strip_or_tile(&p12, &enc, &mut dec).unwrap(),
            dec.len()
        );
    }
    let rgb_8 = vec![128u8; 8 * 8 * 3];
    let j8 = encode_u8(
        &rgb_8,
        &EncodeConfig::new(8, 8, ColorSpace::YCbCr).with_subsampling(Subsampling::S420),
    )
    .unwrap();
    assert_eq!(JpegCodec::inspect_sof_subsampling(&j8), Some([2, 2]));
    let mut j_bad_bps = JpegCodec::new();
    let mut p16 = CodecParams::for_strip(compression::JPEG, 8, 8, 16, 3).unwrap();
    p16.photometric = Photometric::Rgb;
    j_bad_bps.setup_decode(&p16).unwrap();
    assert!(
        j_bad_bps
            .decode_strip_or_tile(&p16, &j8, &mut vec![0u8; 8 * 8 * 6])
            .is_err()
    );

    // WebP/JPEG header cap under max_cumulated_mem_alloc.
    let mut w_cap = WebpCodec::new();
    let mut pw = CodecParams::for_strip(compression::WEBP, 8, 8, 8, 3).unwrap();
    pw.photometric = Photometric::Rgb;
    pw.open_options = OpenOptions {
        max_cumulated_mem_alloc: Some(32),
        ..OpenOptions::default()
    };
    w_cap.setup_decode(&pw).unwrap();
    // Minimal lossless VP8L header claiming 4096x4096 inside RIFF/WEBP:
    let mut fake_webp = b"RIFF\x18\x00\x00\x00WEBPVP8L\x0c\x00\x00\x00\x2f\xff\x3f\xff\x0f\x00\x00\x00\x00\x00\x00\x00".to_vec();
    let riff_len = u32::try_from(fake_webp.len() - 8).unwrap();
    fake_webp[4..8].copy_from_slice(&riff_len.to_le_bytes());
    assert!(
        w_cap
            .decode_strip_or_tile(&pw, &fake_webp, &mut [0u8; 64])
            .is_err()
    );

    // OJPEG: truncated EOF JPEGIFBYTECOUNT + >4 table count + abbreviated header-only SOI stream without SOS.
    let mut bad_oj = build_le_ifd_tiff_single_strip(
        8,
        8,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        &j8,
        &[],
    );
    // Append invalid JPEGIFOFFSET=8, JPEGIFBYTECOUNT=u32::MAX (beyond EOF).
    let ifd_off = usize::try_from(u32::from_le_bytes(bad_oj[4..8].try_into().unwrap())).unwrap();
    let ec = u16::from_le_bytes(bad_oj[ifd_off..ifd_off + 2].try_into().unwrap());
    let mut entries: Vec<Vec<u8>> = (0..usize::from(ec))
        .map(|i| bad_oj[ifd_off + 2 + i * 12..ifd_off + 2 + (i + 1) * 12].to_vec())
        .collect();
    let mk_long = |tag: u16, val: u32| {
        let mut e = Vec::with_capacity(12);
        e.extend_from_slice(&tag.to_le_bytes());
        e.extend_from_slice(&4u16.to_le_bytes());
        e.extend_from_slice(&1u32.to_le_bytes());
        e.extend_from_slice(&val.to_le_bytes());
        e
    };
    entries.push(mk_long(513, 8));
    entries.push(mk_long(514, u32::MAX));
    entries.sort_by_key(|e| u16::from_le_bytes([e[0], e[1]]));
    bad_oj.truncate(ifd_off);
    bad_oj.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
    for e in entries {
        bad_oj.extend_from_slice(&e);
    }
    bad_oj.extend_from_slice(&0u32.to_le_bytes());
    let mut tf_eof = TiffFile::open(MemIo::from_vec(bad_oj), "r").unwrap();
    tf_eof.set_directory(0).unwrap();
    assert!(prepare_ojpeg_from_file(&mut tf_eof).is_err());

    // Abbreviated header-only jif_stream (SOI + tables + EOI, no SOS) merged with raw scan strip:
    let sos_pos = j8.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let mut abbr_hdr = j8[..sos_pos].to_vec();
    abbr_hdr.extend_from_slice(&[0xFF, 0xD9]);
    let mut oj = OjpegCodec::new();
    oj.set_option(tag_ids::JPEGIFOFFSET, &CodecOptionValue::Bytes(abbr_hdr))
        .unwrap();
    let mut poj = CodecParams::for_strip(compression::OJPEG, 8, 8, 8, 3).unwrap();
    poj.photometric = Photometric::YCbCr;
    oj.setup_decode(&poj).unwrap();
    let mut oj_out = vec![0u8; 96]; // 8x8 4:2:0 YCbCr raw MCU bytes = 64 + 16 + 16 = 96
    assert_eq!(
        oj.decode_strip_or_tile(&poj, &j8[sos_pos..], &mut oj_out)
            .unwrap(),
        96
    );
}

#[test]
fn integ_inspect_jpeg_ycbcr_subsampling_on_tiff_file() {
    let rgb = vec![120u8; 16 * 16 * 3];
    // Encode 4:2:2 YCbCr JPEG without storing YCBCRSUBSAMPLING tag so open() inspects SOF marker.
    let j422 = encode_u8(
        &rgb,
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S422),
    )
    .unwrap();
    let tif_full = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::JPEG,
        &j422,
        &[],
    );
    let mut tf_full = TiffFile::open(MemIo::read_only(tif_full), "r").unwrap();
    register_external_codecs_on_file(&mut tf_full);
    tf_full.set_directory(0).unwrap();
    let mut full_out = vec![0u8; 16 * 16 * 3];
    assert!(tf_full.read_encoded_strip(0, &mut full_out).unwrap() > 0);

    // Also via JPEGTABLES abbreviated SOF stream without YCBCRSUBSAMPLING tag.
    let cfg422 = EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S422);
    let tbls = encode_tables_only(&cfg422, TablesMode::BOTH).unwrap();
    let scan = encode_with_tables_u8(&rgb, &cfg422, None, TablesMode::NONE).unwrap();
    let tif_tbl = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::JPEG,
        &scan,
        &[(tag_ids::JPEGTABLES as u16, 7, tbls.len() as u32, tbls)],
    );
    let mut tf_tbl = TiffFile::open(MemIo::read_only(tif_tbl), "r").unwrap();
    register_external_codecs_on_file(&mut tf_tbl);
    tf_tbl.set_directory(0).unwrap();
    assert!(tf_tbl.find_codec(compression::JPEG).is_some());
    let mut out = vec![0u8; 16 * 16 * 3];
    assert!(tf_tbl.read_encoded_strip(0, &mut out).unwrap() > 0);

    // Trigger inspect_jpeg_ycbcr_subsampling JPEGTABLES SOF hit + OJPEG JPEGIFOFFSET hit (raster_io.rs:2256-2304).
    let j111 = encode_u8(
        &rgb,
        &EncodeConfig::new(16, 16, ColorSpace::YCbCr).with_subsampling(Subsampling::S444),
    )
    .unwrap();
    let tif_jt_sof = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::JPEG,
        &scan,
        &[(
            tag_ids::JPEGTABLES as u16,
            7,
            j111.len() as u32,
            j111.clone(),
        )],
    );
    let mut tf_jt_sof = TiffFile::open(MemIo::read_only(tif_jt_sof), "r").unwrap();
    register_external_codecs_on_file(&mut tf_jt_sof);
    tf_jt_sof.set_directory(0).unwrap();

    // OJPEG with JPEGIFOFFSET + JPEGIFBYTECOUNT pointing at embedded SOI..SOF0[1,1] payload inside file.
    let mut ojpeg_base = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        &[0xFF, 0xDA],
        &[],
    );
    let jif_off = u32::try_from(ojpeg_base.len()).unwrap();
    ojpeg_base.extend_from_slice(&j111);
    let tif_oj = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::OJPEG,
        &j111,
        &[
            (
                tag_ids::JPEGIFOFFSET as u16,
                4,
                1,
                jif_off.to_le_bytes().to_vec(),
            ),
            (
                tag_ids::JPEGIFBYTECOUNT as u16,
                4,
                1,
                u32::try_from(j111.len()).unwrap().to_le_bytes().to_vec(),
            ),
        ],
    );
    let mut tf_oj = TiffFile::open(MemIo::read_only(tif_oj), "r").unwrap();
    register_external_codecs_on_file(&mut tf_oj);
    tf_oj.set_directory(0).unwrap();

    // 2-directory JPEG & OJPEG switching after register_external_codecs_on_file + unregister_codec (L2253, L2256, L2280, L2291, L2303).
    let mut two_dir_io = libtiff_core::IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::IMAGEWIDTH as u16,
            libtiff_core::IfdTagValue::Long(vec![16]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::IMAGELENGTH as u16,
            libtiff_core::IfdTagValue::Long(vec![16]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::BITSPERSAMPLE as u16,
            libtiff_core::IfdTagValue::Short(vec![8]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::SAMPLESPERPIXEL as u16,
            libtiff_core::IfdTagValue::Short(vec![3]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::PHOTOMETRIC as u16,
            libtiff_core::IfdTagValue::Short(vec![Photometric::Rgb as u16]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::STRIPOFFSETS as u16,
            libtiff_core::IfdTagValue::Long(vec![8]),
        )
        .unwrap();
    two_dir_io
        .set_tag(
            tag_ids::STRIPBYTECOUNTS as u16,
            libtiff_core::IfdTagValue::Long(vec![16 * 16 * 3]),
        )
        .unwrap();
    two_dir_io.write_directory().unwrap();

    // Dir 1: OJPEG + JPEGIFOFFSET pointing into file payload j111 appended after IFD.
    let mut two_dir_buf = two_dir_io.into_io().into_vec();
    let jif_pos = u32::try_from(two_dir_buf.len()).unwrap();
    two_dir_buf.extend_from_slice(&j111);
    let mut dir1 = libtiff_core::Ifd::new();
    dir1.set(
        tag_ids::IMAGEWIDTH as u16,
        libtiff_core::IfdTagValue::Long(vec![16]),
    );
    dir1.set(
        tag_ids::IMAGELENGTH as u16,
        libtiff_core::IfdTagValue::Long(vec![16]),
    );
    dir1.set(
        tag_ids::BITSPERSAMPLE as u16,
        libtiff_core::IfdTagValue::Short(vec![8, 8, 8]),
    );
    dir1.set(
        tag_ids::COMPRESSION as u16,
        libtiff_core::IfdTagValue::Short(vec![compression::OJPEG]),
    );
    dir1.set(
        tag_ids::PHOTOMETRIC as u16,
        libtiff_core::IfdTagValue::Short(vec![Photometric::YCbCr as u16]),
    );
    dir1.set(
        tag_ids::SAMPLESPERPIXEL as u16,
        libtiff_core::IfdTagValue::Short(vec![3]),
    );
    dir1.set(
        tag_ids::ROWSPERSTRIP as u16,
        libtiff_core::IfdTagValue::Long(vec![16]),
    );
    dir1.set(
        tag_ids::PLANARCONFIG as u16,
        libtiff_core::IfdTagValue::Short(vec![1]),
    );
    dir1.set(
        tag_ids::STRIPOFFSETS as u16,
        libtiff_core::IfdTagValue::Long(vec![jif_pos]),
    );
    dir1.set(
        tag_ids::STRIPBYTECOUNTS as u16,
        libtiff_core::IfdTagValue::Long(vec![u32::try_from(j111.len()).unwrap()]),
    );
    dir1.set(
        tag_ids::JPEGIFOFFSET as u16,
        libtiff_core::IfdTagValue::Long(vec![jif_pos]),
    );
    dir1.set(
        tag_ids::JPEGIFBYTECOUNT as u16,
        libtiff_core::IfdTagValue::Long(vec![u32::try_from(j111.len()).unwrap()]),
    );
    // Patch Dir 0's next_ifd pointer at IFD end cleanly via IfdFile reopen+create dir 1:
    let mut rf_2d = libtiff_core::IfdFile::open(
        MemIo::from_vec(two_dir_buf[..two_dir_buf.len() - j111.len()].to_vec()),
        true,
        &OpenOptions::default(),
        &IfdReadOptions::default(),
    )
    .unwrap();
    rf_2d.create_directory().unwrap();
    for entry in dir1.iter() {
        rf_2d.set_tag(entry.0, entry.1.clone()).unwrap();
    }
    let jif_data_off = u32::try_from(rf_2d.io().as_slice().len() + 1024).unwrap();
    rf_2d
        .set_tag(
            tag_ids::STRIPOFFSETS as u16,
            libtiff_core::IfdTagValue::Long(vec![jif_data_off]),
        )
        .unwrap();
    rf_2d
        .set_tag(
            tag_ids::JPEGIFOFFSET as u16,
            libtiff_core::IfdTagValue::Long(vec![jif_data_off]),
        )
        .unwrap();
    rf_2d.write_directory().unwrap();
    let mut final_2d = rf_2d.into_io().into_vec();
    if final_2d.len() < jif_data_off as usize {
        final_2d.resize(jif_data_off as usize, 0);
    }
    final_2d.extend_from_slice(&j111);

    let mut tf_2d = TiffFile::open(MemIo::read_only(final_2d), "r").unwrap();
    register_external_codecs_on_file(&mut tf_2d);
    assert!(tf_2d.set_directory(1).unwrap());
    assert_eq!(
        tf_2d.get_field(tag_ids::YCBCRSUBSAMPLING).as_deref(),
        Some(&TagValue::Shorts(vec![1, 1]))
    );

    // Unregister JPEG to exercise inspect_jpeg_ycbcr_subsampling `active_codec == None` branch (L2253).
    let _ = tf_jt_sof.unregister_codec(compression::JPEG);
    tf_jt_sof.set_directory(0).unwrap();

    // Direct JPEG + YCbCr with JPEGTABLES [1,1] overriding default [2,2] AND without JPEGTABLES inspecting strip 0 (L2256, 2283-2303).
    let tif_jt_override = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::JPEG,
        &scan,
        &[(
            tag_ids::JPEGTABLES as u16,
            7,
            j111.len() as u32,
            j111.clone(),
        )],
    );
    let mut tf_jt_ov = TiffFile::open(MemIo::read_only(tif_jt_override), "r").unwrap();
    register_external_codecs_on_file(&mut tf_jt_ov);
    tf_jt_ov.set_directory(0).unwrap();

    let tif_strip0_sof = build_le_ifd_tiff_single_strip(
        16,
        16,
        3,
        8,
        Photometric::YCbCr as u16,
        compression::JPEG,
        &j111,
        &[],
    );
    let mut tf_s0 = TiffFile::open(MemIo::read_only(tif_strip0_sof), "r").unwrap();
    register_external_codecs_on_file(&mut tf_s0);
    tf_s0.set_directory(0).unwrap();
}

#[test]
fn codecs_ext_stage2b_coverage_and_clone_paths() {
    use std::sync::Arc;

    use libtiff_core::AllocTracker;

    // 1. JpegCodec::clone + take_post_encode_tags + combined OpenOptions budget caps.
    let mut j_orig = JpegCodec::default();
    j_orig
        .set_option(tag_ids::JPEGQUALITY, &CodecOptionValue::I32(92))
        .unwrap();
    j_orig
        .set_option(
            tag_ids::YCBCRSUBSAMPLING,
            &CodecOptionValue::Bytes(vec![1, 1]),
        )
        .unwrap();
    let mut p_j = CodecParams::for_strip(compression::JPEG, 16, 16, 8, 3).unwrap();
    p_j.photometric = Photometric::Rgb;
    j_orig.setup_encode(&p_j).unwrap();
    let mut j_clone = j_orig.clone();
    assert_eq!(
        j_clone.get_option(tag_ids::JPEGQUALITY),
        Some(CodecOptionValue::I32(92))
    );
    assert!(j_clone.take_post_encode_tags().is_empty());
    assert_eq!(j_orig.take_post_encode_tags().len(), 1);
    assert!(j_orig.take_post_encode_tags().is_empty());

    let rgb16 = vec![96u8; 16 * 16 * 3];
    let mut j_enc = Vec::new();
    j_clone
        .encode_strip_or_tile(&p_j, &rgb16, &mut j_enc)
        .unwrap();
    p_j.open_options = OpenOptions {
        max_single_mem_alloc: Some(1024 * 1024),
        max_cumulated_mem_alloc: Some(2 * 1024 * 1024),
        max_compression_ratio: Some(200.0),
        ..OpenOptions::default()
    };
    let mut j_dec = vec![0u8; rgb16.len()];
    assert_eq!(
        j_clone
            .decode_strip_or_tile(&p_j, &j_enc, &mut j_dec)
            .unwrap(),
        rgb16.len()
    );
    // Empty output buffer -> infer_decode_rows error (decode_strip_or_tile early Err),
    // and corrupt input on a codec with retained decode workspace (`had_ws_out == true`).
    assert!(j_clone.decode_strip_or_tile(&p_j, &j_enc, &mut []).is_err());
    assert!(
        j_clone
            .decode_strip_or_tile(&p_j, &[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x02], &mut j_dec)
            .is_err()
    );

    // OJPEG decode_with_options error path (JPEGCOLORMODE_RGB on invalid JPEG bytes).
    let mut oj_rgb_err = OjpegCodec::new();
    oj_rgb_err
        .set_option(
            tag_ids::JPEGCOLORMODE,
            &CodecOptionValue::I32(JPEGCOLORMODE_RGB),
        )
        .unwrap();
    let mut p_oj_err = CodecParams::for_strip(compression::OJPEG, 8, 4, 8, 3).unwrap();
    p_oj_err.photometric = Photometric::Rgb;
    assert!(
        oj_rgb_err
            .decode_strip_or_tile(
                &p_oj_err,
                &[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x02],
                &mut [0u8; 96]
            )
            .is_err()
    );

    // 2. WebpCodec capped encode/decode success across Lossy RGB, Lossy RGBA, and Lossless.
    let (ww, wh) = (32u32, 32u32);
    let w_rgb: Vec<u8> = (0..(ww * wh * 3) as usize)
        .map(|i| (i * 19).to_le_bytes()[0])
        .collect();
    let mut w_rgba: Vec<u8> = (0..(ww * wh * 4) as usize)
        .map(|i| (i * 23).to_le_bytes()[0])
        .collect();
    for px in w_rgba.chunks_exact_mut(4) {
        px[3] = 128;
    }
    for (lossless, spp, src) in [
        (false, 3u16, w_rgb.as_slice()),
        (false, 4u16, w_rgba.as_slice()),
        (true, 4u16, w_rgba.as_slice()),
    ] {
        let mut wc = WebpCodec::default();
        wc.set_option(
            tag_ids::WEBP_LOSSLESS,
            &CodecOptionValue::I32(i32::from(lossless)),
        )
        .unwrap();
        let mut pw = CodecParams::for_strip(compression::WEBP, ww, wh, 8, spp).unwrap();
        pw.photometric = Photometric::Rgb;
        pw.open_options = OpenOptions {
            max_single_mem_alloc: Some(4 * 1024 * 1024),
            max_cumulated_mem_alloc: Some(8 * 1024 * 1024),
            ..OpenOptions::default()
        };
        let mut wenc = Vec::new();
        wc.encode_strip_or_tile(&pw, src, &mut wenc).unwrap();
        let mut wdec = vec![0u8; src.len()];
        assert_eq!(
            wc.decode_strip_or_tile(&pw, &wenc, &mut wdec).unwrap(),
            src.len()
        );
    }

    // 3. LzmaCodec capped encode/decode success and unaligned capped decode.
    let mut lc = LzmaCodec::default();
    let mut pl = CodecParams::for_strip(compression::LZMA, 16, 4, 8, 1).unwrap();
    pl.rows_per_strip = u32::MAX;
    pl.alloc_tracker = Some(Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(8 * 1024 * 1024),
        max_cumulated_mem_alloc: Some(16 * 1024 * 1024),
        ..OpenOptions::default()
    })));
    pl.open_options = OpenOptions {
        max_single_mem_alloc: Some(8 * 1024 * 1024),
        max_cumulated_mem_alloc: Some(16 * 1024 * 1024),
        ..OpenOptions::default()
    };
    let lsrc = vec![0x7Au8; 64];
    let mut lenc = Vec::new();
    lc.encode_strip_or_tile(&pl, &lsrc, &mut lenc).unwrap();
    let mut ldec = vec![0u8; 64];
    assert_eq!(lc.decode_strip_or_tile(&pl, &lenc, &mut ldec).unwrap(), 64);
    assert_eq!(ldec, lsrc);
    let mut ldec_unaligned = vec![0u8; 65];
    assert_eq!(
        lc.decode_strip_or_tile(&pl, &lenc, &mut ldec_unaligned)
            .unwrap(),
        64
    );
}
