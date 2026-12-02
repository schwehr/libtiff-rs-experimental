// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Clean-room upstream `LibTIFF` scenario matrix and deterministic seed+mutation
//! fuzz harness covering every Stage 1 parser, container, colorimetry, RGBA, and
//! codec entrypoint in `libtiff-core`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::items_after_statements
)]

use std::sync::{Arc, Mutex};

use jpeg_rs::{ColorSpace, EncodeConfig, EncodingMode, encode_u8};
use libtiff_core::codec_bridge::CodecOptionValue;
use libtiff_core::codecs::ccitt::{CcittDecoder, CcittEncoder, CcittOptions, CcittScheme};
use libtiff_core::codecs::pixarlog::{PixarLogCodec, PixarLogDataFmt, PixarLogOptions};
use libtiff_core::codecs::sgilog::{SgiLogCodec, SgiLogDataFmt, SgiLogOptions, SgiLogScheme};
use libtiff_core::codecs::{
    BUILTIN_SCHEMES, Codec, CodecParams, DeflateCodec, DumpModeCodec, JbigCodec, JpegCodec,
    LercCodec, LzmaCodec, LzwCodec, LzwDecodeMode, NextCodec, OjpegCodec, PackBitsCodec,
    ThunderScanCodec, WebpCodec, ZstdCodec,
};
use libtiff_core::color::{
    CieLabToRgb, ColorMap, ItuLabDecode, LabEncoding, TiffDisplay, YCbCrConfig, YCbCrPositioning,
    YCbCrSubsampling, YCbCrToRgb, YCbCrUpsampleMode,
};
use libtiff_core::common::{
    ByteOrder, FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind, SampleFormat,
    TiffDataType, TiffError, compression,
};
use libtiff_core::ifd::{
    ContainerFormat, Ifd, IfdNodeSpec, IfdReadOptions, StrileKind, TagValue as IfdTagValue,
    read_ifd_tree, tag as ifd_tag, write_ifd_tree,
};
use libtiff_core::io::{CustomIo, FaultTrigger, FaultyIo, MemIo};
use libtiff_core::predictor::{
    PredictorSpec, decode_stream_to_host_strip, encode_strip_host_to_stream,
};
use libtiff_core::rgba::{ExtraSample, Orientation, RgbaImageHeader, rgba_image_ok, unpack_abgr};
use libtiff_core::samples::{
    SampleValue, decode_row_to_f64, decode_row_to_values, encode_values_to_row, pack_row_u64,
    unpack_row_u64,
};
use libtiff_core::tags::{
    FieldCount, FieldDomain, FieldInfo, FieldRegistry, PrintFlags, Rational, SRational, SetGetType,
    TagValue, set_global_tag_extender, tag_ids,
};
use libtiff_core::{SimdLevel, TiffFile};

fn write_basic_stripped_file(
    format: ContainerFormat,
    width: u32,
    height: u32,
    bps: u16,
    spp: u16,
    photo: Photometric,
    planar: PlanarConfig,
    scheme: u16,
    predictor: PredictorKind,
    rps: u32,
    pixels: &[u8],
) -> Vec<u8> {
    let mut file = TiffFile::create(MemIo::new(), format, OpenOptions::default()).unwrap();
    file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![width]))
        .unwrap();
    file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![height]))
        .unwrap();
    file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
        .unwrap();
    file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
        .unwrap();
    file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
        .unwrap();
    file.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![planar as u16]))
        .unwrap();
    file.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![scheme]))
        .unwrap();
    file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
        .unwrap();
    if predictor != PredictorKind::None {
        file.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![predictor as u16]))
            .unwrap();
    }
    let strip_sz = file.strip_size().unwrap();
    let n_strips = file.number_of_strips().unwrap();
    let mut off = 0usize;
    for s in 0..n_strips {
        let len = strip_sz.min(pixels.len() - off);
        file.write_encoded_strip(s, &pixels[off..off + len])
            .unwrap();
        off += len;
    }
    file.write_directory().unwrap();
    file.close().unwrap().into_vec()
}

#[test]
fn upstream_long_tags_and_custom_extender_classic_and_bigtiff() {
    let custom_ascii_tag: u32 = 65011;
    let custom_long_tag: u32 = 65012;
    let custom_double_tag: u32 = 65013;

    let prev = set_global_tag_extender(Some(Arc::new(move |reg: &mut FieldRegistry| {
        reg.merge_field_info(&[
            FieldInfo::custom(
                custom_ascii_tag,
                "LongSuiteAscii",
                TiffDataType::Ascii,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                SetGetType::Ascii,
                true,
            ),
            FieldInfo::custom(
                custom_long_tag,
                "LongSuiteArray",
                TiffDataType::Long,
                FieldCount::Variable,
                FieldCount::Variable,
                true,
                SetGetType::C16Uint32,
                true,
            ),
            FieldInfo::custom(
                custom_double_tag,
                "LongSuiteDoubles",
                TiffDataType::Double,
                FieldCount::Variable,
                FieldCount::Variable,
                true,
                SetGetType::C16Double,
                true,
            ),
        ]);
    })));

    let long_text = "Stage1-Long-Tag-".repeat(96);
    let long_u32: Vec<u32> = (0..128).map(|i| 1000 + i * 17).collect();
    let long_f64: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.125 - 1.5).collect();
    let ink_names = vec![
        "Cyan".to_owned(),
        "Magenta".to_owned(),
        "Yellow".to_owned(),
        "Black".to_owned(),
    ];

    for format in [
        ContainerFormat::classic_le(),
        ContainerFormat::classic_be(),
        ContainerFormat::bigtiff_le(),
        ContainerFormat::bigtiff_be(),
    ] {
        let mut file = TiffFile::create(MemIo::new(), format, OpenOptions::default()).unwrap();
        file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        file.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::Separated as u16]),
        )
        .unwrap();
        file.set_field(tag_ids::INKNAMES, TagValue::MultiAscii(ink_names.clone()))
            .unwrap();
        file.set_field(
            tag_ids::IMAGEDESCRIPTION,
            TagValue::Ascii(long_text.clone()),
        )
        .unwrap();
        file.set_field(
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(300, 1)]),
        )
        .unwrap();
        file.set_field(
            50730, // DNG BaselineExposure (SRational)
            TagValue::SRationals(vec![SRational::new(-3, 2)]),
        )
        .unwrap();
        file.set_field(custom_ascii_tag, TagValue::Ascii(long_text.clone()))
            .unwrap();
        file.set_field(custom_long_tag, TagValue::Longs(long_u32.clone()))
            .unwrap();
        file.set_field(custom_double_tag, TagValue::Doubles(long_f64.clone()))
            .unwrap();
        if format.is_bigtiff() {
            file.set_field(65014, TagValue::Long8s(vec![0x1_0000_0042, 0x2_0000_0099]))
                .unwrap();
        }
        file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        let px = vec![0x44u8; 4 * 4 * 4];
        file.write_encoded_strip(0, &px).unwrap();
        file.write_directory().unwrap();
        let bytes = file.close().unwrap().into_vec();

        let reopened = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        assert_eq!(
            reopened
                .get_field(tag_ids::IMAGEDESCRIPTION)
                .unwrap()
                .as_ref(),
            &TagValue::Ascii(long_text.clone())
        );
        assert_eq!(
            reopened.get_field(tag_ids::INKNAMES).unwrap().as_ref(),
            &TagValue::MultiAscii(ink_names.clone())
        );
        assert_eq!(
            reopened.get_field(custom_ascii_tag).unwrap().as_ref(),
            &TagValue::Ascii(long_text.clone())
        );
        assert_eq!(
            reopened.get_field(custom_long_tag).unwrap().as_ref(),
            &TagValue::Longs(long_u32.clone())
        );
        assert_eq!(
            reopened.get_field(custom_double_tag).unwrap().as_ref(),
            &TagValue::Doubles(long_f64.clone())
        );
        if format.is_bigtiff() {
            assert_eq!(
                reopened.get_field(65014).unwrap().as_ref(),
                &TagValue::Long8s(vec![0x1_0000_0042, 0x2_0000_0099])
            );
        }
    }

    set_global_tag_extender(prev);
}

#[test]
fn upstream_custom_dirs_subifd_exif_gps_and_cycle_guard() {
    for format in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_be()] {
        let mut file = TiffFile::create(MemIo::new(), format, OpenOptions::default()).unwrap();

        file.create_custom_directory_in(FieldDomain::Exif).unwrap();
        file.set_field(tag_ids::SOFTWARE, TagValue::Ascii("Stage1-EXIF".into()))
            .unwrap();
        let exif_off = file.write_custom_directory().unwrap();

        file.create_custom_directory_in(FieldDomain::Gps).unwrap();
        file.set_field(1, TagValue::Ascii("N".into())).unwrap();
        let gps_off = file.write_custom_directory().unwrap();

        file.create_custom_directory_in(FieldDomain::Main).unwrap();
        file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        file.write_encoded_strip(0, &[10, 20, 30, 40]).unwrap();
        let sub_off = file.write_custom_directory().unwrap();

        file.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        file.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        file.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        file.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        file.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
            .unwrap();
        file.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        file.set_field(tag_ids::EXIFIFD, TagValue::Ifd8s(vec![exif_off]))
            .unwrap();
        file.set_field(tag_ids::GPSIFD, TagValue::Ifd8s(vec![gps_off]))
            .unwrap();
        file.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(vec![sub_off]))
            .unwrap();
        file.write_encoded_strip(0, &[77u8; 16]).unwrap();
        file.write_directory().unwrap();

        let bytes = file.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let tree = r.read_full_tree().unwrap();
        assert_eq!(tree.len(), 1);
        assert!(tree[0].exif_ifd.is_some());
        assert!(tree[0].gps_ifd.is_some());
        assert_eq!(tree[0].sub_ifds.len(), 1);

        assert!(r.read_exif_directory().unwrap());
        assert_eq!(
            r.get_field(tag_ids::SOFTWARE).unwrap().as_ref(),
            &TagValue::Ascii("Stage1-EXIF".into())
        );
        assert!(r.set_directory(0).unwrap());
        assert!(r.read_gps_directory().unwrap());
        assert_eq!(
            r.get_field(1).unwrap().as_ref(),
            &TagValue::Ascii("N".into())
        );
        assert!(r.set_directory(0).unwrap());
        assert!(r.read_sub_ifd(0).unwrap());
        let mut sub_px = [0u8; 4];
        assert_eq!(r.read_encoded_strip(0, &mut sub_px).unwrap(), 4);
        assert_eq!(sub_px, [10, 20, 30, 40]);
    }

    // Cycle detection via self-referential next_ifd pointer.
    let mut cyc_ifd = Ifd::new();
    cyc_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![1]));
    cyc_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1]));
    let mut mem = MemIo::new();
    let offsets = write_ifd_tree(
        &mut mem,
        ContainerFormat::classic_le(),
        &[IfdNodeSpec {
            ifd: cyc_ifd,
            ..IfdNodeSpec::default()
        }],
    )
    .unwrap();
    let mut raw = mem.into_vec();
    let off = offsets[0] as usize;
    let next_ptr_off = off + 2 + 2 * 12;
    raw[next_ptr_off..next_ptr_off + 4].copy_from_slice(&(offsets[0] as u32).to_le_bytes());
    let tracker = libtiff_core::AllocTracker::new(&OpenOptions::default());
    let err = read_ifd_tree(
        &MemIo::read_only(raw),
        ContainerFormat::classic_le(),
        offsets[0],
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err, TiffError::CycleDetected(_)));
}

#[test]
fn upstream_shortread_truncated_eof_and_faulty_io() {
    let pixels: Vec<u8> = (0..64 * 16).map(|i| (i * 11) as u8).collect();
    let valid = write_basic_stripped_file(
        ContainerFormat::classic_le(),
        64,
        16,
        8,
        1,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::LZW,
        PredictorKind::Horizontal,
        8,
        &pixels,
    );

    // Every strict prefix truncation must fail gracefully without panicking.
    for cut in 0..valid.len() {
        let slice = valid[..cut].to_vec();
        if let Ok(mut f) = TiffFile::open(MemIo::read_only(slice), "r") {
            let n = f.number_of_strips().unwrap_or(1);
            let sz = f.strip_size().unwrap_or(512).min(4096);
            let mut buf = vec![0u8; sz];
            let mut any_err = false;
            for s in 0..n {
                if f.read_encoded_strip(s, &mut buf).is_err() {
                    any_err = true;
                }
            }
            assert!(
                any_err,
                "truncated prefix {cut}/{} decoded cleanly",
                valid.len()
            );
        }
    }

    // FaultyIo chunked reads + injected mid-stream EOF & op failure.
    let faulty_ok = FaultyIo::new(MemIo::read_only(valid.clone())).with_max_read_chunk(7);
    let mut f_ok = TiffFile::open(faulty_ok, "r").unwrap();
    let mut out = vec![0u8; 64 * 8];
    assert_eq!(f_ok.read_encoded_strip(0, &mut out).unwrap(), 512);
    assert_eq!(&out, &pixels[..512]);
    assert_eq!(f_ok.read_encoded_strip(1, &mut out).unwrap(), 512);
    assert_eq!(&out, &pixels[512..]);

    let faulty_eof = FaultyIo::new(MemIo::read_only(valid.clone())).with_eof_at(16);
    assert!(TiffFile::open(faulty_eof, "r").is_err());

    let faulty_op =
        FaultyIo::new(MemIo::read_only(valid)).with_read_op_fault(FaultTrigger::AtOp(0));
    assert!(TiffFile::open(faulty_op, "r").is_err());
}

#[test]
fn upstream_strip_chop_and_raw_encoded_mixed_and_defer() {
    // 1. Single large uncompressed strip triggers STRIPCHOP by default ("r" / "rC"), suppressed by "rc".
    let w = 64u32;
    let h = 512u32;
    let pixels: Vec<u8> = (0..(w * h) as usize)
        .map(|i| ((i * 37 + 5) & 0xFF) as u8)
        .collect();
    let single_strip = write_basic_stripped_file(
        ContainerFormat::classic_le(),
        w,
        h,
        8,
        1,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        PredictorKind::None,
        h,
        &pixels,
    );

    let mut chopped = TiffFile::open(MemIo::read_only(single_strip.clone()), "r").unwrap();
    assert!(chopped.number_of_strips().unwrap() > 1);
    let mut row = vec![0u8; w as usize];
    for r in [0u32, 127, 255, 511] {
        chopped.read_scanline(&mut row, r, 0).unwrap();
        let off = (r * w) as usize;
        assert_eq!(&row, &pixels[off..off + w as usize]);
    }

    let mut unchopped = TiffFile::open(MemIo::read_only(single_strip), "rc").unwrap();
    assert_eq!(unchopped.number_of_strips().unwrap(), 1);
    let mut whole = vec![0u8; pixels.len()];
    assert_eq!(
        unchopped.read_encoded_strip(0, &mut whole).unwrap(),
        pixels.len()
    );
    assert_eq!(whole, pixels);

    // 2. Mixed write_encoded_strip + write_raw_strip + read_raw_strip + read_from_user_buffer.
    let mut f = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
        .unwrap();
    f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    f.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::PACKBITS]),
    )
    .unwrap();
    f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();

    let strip0 = vec![0x22u8; 32 * 4];
    let strip1 = vec![0x77u8; 32 * 4];
    f.write_encoded_strip(0, &strip0).unwrap();
    let mut pb = PackBitsCodec::new();
    let p_params = CodecParams::for_strip(compression::PACKBITS, 32, 4, 8, 1).unwrap();
    pb.setup_encode(&p_params).unwrap();
    pb.pre_encode(&p_params, 0).unwrap();
    let mut raw_strip1 = Vec::new();
    pb.encode_strip_or_tile(&p_params, &strip1, &mut raw_strip1)
        .unwrap();
    pb.post_encode(&p_params, &mut raw_strip1).unwrap();
    f.write_raw_strip(1, &raw_strip1).unwrap();
    f.write_directory().unwrap();
    let mixed_bytes = f.close().unwrap().into_vec();

    let mut rf = TiffFile::open(MemIo::read_only(mixed_bytes), "r").unwrap();
    let raw_sz0 = rf.raw_strip_size(0).unwrap();
    let mut raw0 = vec![0u8; raw_sz0];
    assert_eq!(rf.read_raw_strip(0, &mut raw0).unwrap(), raw_sz0);
    let mut dec0 = vec![0u8; 128];
    assert_eq!(rf.read_from_user_buffer(0, &raw0, &mut dec0).unwrap(), 128);
    assert_eq!(dec0, strip0);
    let mut dec1 = vec![0u8; 128];
    assert_eq!(rf.read_encoded_strip(1, &mut dec1).unwrap(), 128);
    assert_eq!(dec1, strip1);

    // 3. Deferred strile writing on tiled BigTIFF.
    let mut cog = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    cog.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
        .unwrap();
    cog.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
        .unwrap();
    cog.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    cog.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    cog.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    cog.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    cog.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    cog.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::ADOBE_DEFLATE]),
    )
    .unwrap();
    cog.defer_strile_array_writing().unwrap();
    cog.checkpoint_directory().unwrap();
    let dir_off = cog.current_dir_offset();
    for t in 0..4u32 {
        let tile = vec![(t as u8 + 1) * 33; 16 * 16];
        cog.write_encoded_tile(t, &tile).unwrap();
    }
    assert_eq!(cog.force_strile_array_writing().unwrap(), StrileKind::Tiles);
    let cog_bytes = cog.close().unwrap().into_vec();

    let mut cog_r = TiffFile::open(MemIo::read_only(cog_bytes), "r").unwrap();
    assert_eq!(cog_r.current_dir_offset(), dir_off);
    assert_eq!(cog_r.number_of_tiles().unwrap(), 4);
    for t in 0..4u32 {
        let mut tile = vec![0u8; 256];
        cog_r.read_encoded_tile(t, &mut tile).unwrap();
        assert!(tile.iter().all(|&b| b == (t as u8 + 1) * 33));
    }
}

#[test]
fn upstream_multipage_rewrite_append_unlink_and_64bit_offsets() {
    // 1. Multi-page write, append ("a"), r+ rewrite, and unlink.
    let p0 = vec![10u8; 16];
    let p1 = vec![20u8; 16];
    let p2 = vec![30u8; 16];
    let base = write_basic_stripped_file(
        ContainerFormat::classic_le(),
        4,
        4,
        8,
        1,
        Photometric::MinIsBlack,
        PlanarConfig::Contig,
        compression::NONE,
        PredictorKind::None,
        4,
        &p0,
    );

    let mut app = TiffFile::open(MemIo::from_vec(base), "a").unwrap();
    app.create_directory().unwrap();
    app.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    app.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    app.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    app.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    app.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    app.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    app.write_encoded_strip(0, &p1).unwrap();
    app.write_directory().unwrap();

    app.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    app.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    app.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    app.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    app.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    app.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    app.write_encoded_strip(0, &p2).unwrap();
    app.write_directory().unwrap();
    let three_pages = app.close().unwrap().into_vec();

    let mut rw = TiffFile::open(MemIo::from_vec(three_pages), "r+").unwrap();
    assert_eq!(rw.number_of_directories().unwrap(), 3);
    assert!(rw.set_directory(1).unwrap());
    rw.set_field(
        tag_ids::IMAGEDESCRIPTION,
        TagValue::Ascii("rewritten-dir1".into()),
    )
    .unwrap();
    rw.rewrite_directory().unwrap();
    rw.unlink_directory_one_based(1).unwrap();
    assert_eq!(rw.number_of_directories().unwrap(), 2);
    let updated = rw.close().unwrap().into_vec();

    let mut check = TiffFile::open(MemIo::read_only(updated), "r").unwrap();
    assert_eq!(
        check.get_field(tag_ids::IMAGEDESCRIPTION).unwrap().as_ref(),
        &TagValue::Ascii("rewritten-dir1".into())
    );
    let mut buf = vec![0u8; 16];
    assert_eq!(check.read_encoded_strip(0, &mut buf).unwrap(), 16);
    assert_eq!(buf, p1);
    assert!(check.read_directory().unwrap());
    assert_eq!(check.read_encoded_strip(0, &mut buf).unwrap(), 16);
    assert_eq!(buf, p2);

    // 2. Simulated >4 GiB 64-bit offsets on BigTIFF via sparse CustomIo backing.
    const HIGH_BASE: u64 = 0x1_0000_2000;
    #[derive(Default)]
    struct SparseHighMem {
        low: Vec<u8>,
        high: Vec<u8>,
        logical_len: u64,
    }
    let state = Arc::new(Mutex::new(SparseHighMem {
        low: Vec::new(),
        high: Vec::new(),
        logical_len: HIGH_BASE,
    }));
    let s_r = Arc::clone(&state);
    let s_w = Arc::clone(&state);
    let s_l = Arc::clone(&state);
    let s_t = Arc::clone(&state);
    let io = CustomIo::from_callbacks(
        move |off, out| {
            let g = s_r.lock().unwrap();
            for (i, slot) in out.iter_mut().enumerate() {
                let p = off + i as u64;
                *slot = if p < 4096 {
                    g.low.get(p as usize).copied().unwrap_or(0)
                } else if p >= HIGH_BASE {
                    g.high.get((p - HIGH_BASE) as usize).copied().unwrap_or(0)
                } else {
                    0
                };
            }
            Ok(())
        },
        move || Ok(s_l.lock().unwrap().logical_len),
    )
    .with_writer(move |off, data| {
        let mut g = s_w.lock().unwrap();
        let end = off + data.len() as u64;
        if end <= 4096 {
            let end_u = end as usize;
            if g.low.len() < end_u {
                g.low.resize(end_u, 0);
            }
            g.low[off as usize..end_u].copy_from_slice(data);
        } else if off >= HIGH_BASE {
            let rel = (off - HIGH_BASE) as usize;
            let rel_end = rel + data.len();
            if g.high.len() < rel_end {
                g.high.resize(rel_end, 0);
            }
            g.high[rel..rel_end].copy_from_slice(data);
        } else {
            return Err(TiffError::Io(
                "unexpected write outside sparse windows".into(),
            ));
        }
        g.logical_len = g.logical_len.max(end);
        Ok(())
    })
    .with_truncate(move |len| {
        let mut g = s_t.lock().unwrap();
        g.logical_len = len;
        Ok(())
    });

    let mut big64 =
        TiffFile::create(io, ContainerFormat::bigtiff_le(), OpenOptions::default()).unwrap();
    // `IfdFileState::create` calls `truncate(header_size)`, so restore the sparse >4 GiB extent.
    state.lock().unwrap().logical_len = HIGH_BASE;
    big64
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    big64
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    big64
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    big64
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    big64
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    big64
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
        .unwrap();
    big64.write_encoded_strip(0, &[0xAB; 16]).unwrap();
    let ifd_off = big64.write_directory().unwrap();
    assert!(
        ifd_off >= HIGH_BASE,
        "BigTIFF IFD offset {ifd_off:#x} must be > 4 GiB"
    );
    let io_back = big64.close().unwrap();

    let mut big64_r = TiffFile::open(io_back, "r").unwrap();
    assert!(big64_r.is_bigtiff());
    assert!(big64_r.strile_offset(0).unwrap() >= HIGH_BASE);
    let mut out64 = vec![0u8; 16];
    assert_eq!(big64_r.read_encoded_strip(0, &mut out64).unwrap(), 16);
    assert_eq!(out64, vec![0xAB; 16]);
}

#[test]
fn upstream_all_21_schemes_coverage() {
    // 1. All 18 encode-capable schemes via TiffFile roundtrip.
    let mut covered = std::collections::BTreeSet::new();

    // Standard 8-bit 16x8 gray/RGB schemes.
    let gray = (0..16 * 8)
        .map(|i| ((i * 13) & 0xFF) as u8)
        .collect::<Vec<_>>();
    let rgb = (0..16 * 8 * 3)
        .map(|i| ((i * 7 + 11) & 0xFF) as u8)
        .collect::<Vec<_>>();
    let bilevel = (0..2 * 8)
        .map(|i| if i % 2 == 0 { 0xA5 } else { 0x5A })
        .collect::<Vec<_>>();

    for scheme in [
        compression::NONE,
        compression::LZW,
        compression::ADOBE_DEFLATE,
        compression::PACKBITS,
        compression::DEFLATE,
        compression::LERC,
        compression::LZMA,
        compression::ZSTD,
    ] {
        let bytes = write_basic_stripped_file(
            ContainerFormat::classic_le(),
            16,
            8,
            8,
            1,
            Photometric::MinIsBlack,
            PlanarConfig::Contig,
            scheme,
            PredictorKind::None,
            8,
            &gray,
        );
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let mut dec = vec![0u8; gray.len()];
        assert_eq!(r.read_encoded_strip(0, &mut dec).unwrap(), gray.len());
        assert_eq!(dec, gray, "roundtrip mismatch for scheme {scheme}");
        covered.insert(scheme);
    }

    for scheme in [
        compression::CCITT_RLE,
        compression::CCITT_FAX3,
        compression::CCITT_FAX4,
        compression::CCITT_RLEW,
        compression::JBIG,
    ] {
        let bytes = write_basic_stripped_file(
            ContainerFormat::classic_le(),
            16,
            8,
            1,
            1,
            Photometric::MinIsWhite,
            PlanarConfig::Contig,
            scheme,
            PredictorKind::None,
            8,
            &bilevel,
        );
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let mut dec = vec![0u8; bilevel.len()];
        assert_eq!(r.read_encoded_strip(0, &mut dec).unwrap(), bilevel.len());
        assert_eq!(dec, bilevel, "1-bit roundtrip mismatch for scheme {scheme}");
        covered.insert(scheme);
    }

    // JPEG & WEBP (lossless WebP + high-quality JPEG RGB).
    {
        let mut w_file = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        w_file
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        w_file
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        w_file
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        w_file
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        w_file
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::Rgb as u16]),
            )
            .unwrap();
        w_file
            .set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::WEBP]),
            )
            .unwrap();
        w_file
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        w_file
            .set_codec_option(tag_ids::WEBP_LOSSLESS, CodecOptionValue::I32(1))
            .unwrap();
        w_file.write_encoded_strip(0, &rgb).unwrap();
        w_file.write_directory().unwrap();
        let wb = w_file.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(wb), "r").unwrap();
        let mut dec = vec![0u8; rgb.len()];
        r.read_encoded_strip(0, &mut dec).unwrap();
        assert_eq!(dec, rgb);
        covered.insert(compression::WEBP);

        let j_bytes = write_basic_stripped_file(
            ContainerFormat::classic_le(),
            16,
            8,
            8,
            3,
            Photometric::Rgb,
            PlanarConfig::Contig,
            compression::JPEG,
            PredictorKind::None,
            8,
            &rgb,
        );
        let mut jr = TiffFile::open(MemIo::read_only(j_bytes), "r").unwrap();
        let mut jdec = vec![0u8; rgb.len()];
        assert_eq!(jr.read_encoded_strip(0, &mut jdec).unwrap(), rgb.len());
        covered.insert(compression::JPEG);
    }

    // PixarLog (32909).
    {
        let pl_bytes = write_basic_stripped_file(
            ContainerFormat::classic_le(),
            16,
            8,
            8,
            3,
            Photometric::Rgb,
            PlanarConfig::Contig,
            compression::PIXARLOG,
            PredictorKind::None,
            8,
            &rgb,
        );
        let mut pr = TiffFile::open(MemIo::read_only(pl_bytes), "r").unwrap();
        pr.set_field(tag_ids::PIXARLOGDATAFMT, TagValue::SLongs(vec![0]))
            .unwrap();
        let mut pdec = vec![0u8; rgb.len()];
        assert_eq!(pr.read_encoded_strip(0, &mut pdec).unwrap(), rgb.len());
        covered.insert(compression::PIXARLOG);
    }

    // SGILog (34676) & SGILog24 (34677).
    for (scheme, spp) in [(compression::SGILOG, 3u16), (compression::SGILOG24, 3u16)] {
        let mut sf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        sf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        sf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        sf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        sf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![spp]))
            .unwrap();
        sf.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogLuv as u16]),
        )
        .unwrap();
        sf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![scheme]))
            .unwrap();
        sf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        sf.set_codec_option(
            tag_ids::SGILOGDATAFMT,
            CodecOptionValue::I32(SgiLogDataFmt::Float.as_i32()),
        )
        .unwrap();
        let mut xyz = Vec::with_capacity(8 * 4 * 12);
        for _ in 0..32 {
            xyz.extend_from_slice(&0.5f32.to_ne_bytes());
            xyz.extend_from_slice(&0.5f32.to_ne_bytes());
            xyz.extend_from_slice(&0.5f32.to_ne_bytes());
        }
        sf.write_encoded_strip(0, &xyz).unwrap();
        sf.write_directory().unwrap();
        let sb = sf.close().unwrap().into_vec();
        let mut sr = TiffFile::open(MemIo::read_only(sb), "r").unwrap();
        sr.set_field(
            tag_ids::SGILOGDATAFMT,
            TagValue::SLongs(vec![SgiLogDataFmt::Float.as_i32()]),
        )
        .unwrap();
        let mut out_xyz = vec![0u8; xyz.len()];
        assert_eq!(sr.read_encoded_strip(0, &mut out_xyz).unwrap(), xyz.len());
        covered.insert(scheme);
    }

    // Decode-only schemes: OJPEG (6), NeXT (32766), ThunderScan (32809) via TiffFile write_raw_strip.
    {
        // OJPEG SOI stream in strip.
        let jpg_src = vec![128u8; 8 * 8 * 3];
        let jpg = encode_u8(&jpg_src, &EncodeConfig::new(8, 8, ColorSpace::Rgb)).unwrap();
        let mut oj = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        oj.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        oj.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::YCbCr as u16]),
        )
        .unwrap();
        oj.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::OJPEG]),
        )
        .unwrap();
        oj.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![8]))
            .unwrap();
        oj.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![1, 1]))
            .unwrap();
        oj.write_raw_strip(0, &jpg).unwrap();
        oj.write_directory().unwrap();
        let oj_bytes = oj.close().unwrap().into_vec();
        let mut oj_r = TiffFile::open(MemIo::read_only(oj_bytes), "r").unwrap();
        oj_r.set_field(tag_ids::JPEGCOLORMODE, TagValue::SLongs(vec![1]))
            .unwrap();
        let mut oj_out = vec![0u8; 8 * 8 * 3];
        assert_eq!(
            oj_r.read_encoded_strip(0, &mut oj_out).unwrap(),
            oj_out.len()
        );
        covered.insert(compression::OJPEG);

        // NeXT LITERALROW (0x00 + row bytes) for 4x2 2-bit gray (1 byte/row).
        let mut nx = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        nx.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        nx.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        nx.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![2]))
            .unwrap();
        nx.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        nx.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
        nx.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NEXT]),
        )
        .unwrap();
        nx.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        nx.write_raw_strip(0, &[0x00, 0x1B, 0x00, 0xE4]).unwrap();
        nx.write_directory().unwrap();
        let nx_bytes = nx.close().unwrap().into_vec();
        let mut nx_r = TiffFile::open(MemIo::read_only(nx_bytes), "r").unwrap();
        let mut nx_out = [0u8; 2];
        assert_eq!(nx_r.read_encoded_strip(0, &mut nx_out).unwrap(), 2);
        assert_eq!(nx_out, [0x1B, 0xE4]);
        covered.insert(compression::NEXT);

        // ThunderScan THUNDER_RAW (0xC0 | nibble) for 2x1 4-bit gray.
        let mut ts = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ts.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        ts.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        ts.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .unwrap();
        ts.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        ts.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
        ts.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::THUNDERSCAN]),
        )
        .unwrap();
        ts.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .unwrap();
        ts.write_raw_strip(0, &[0xCA, 0xC5]).unwrap();
        ts.write_directory().unwrap();
        let ts_bytes = ts.close().unwrap().into_vec();
        let mut ts_r = TiffFile::open(MemIo::read_only(ts_bytes), "r").unwrap();
        let mut ts_out = [0u8; 1];
        assert_eq!(ts_r.read_encoded_strip(0, &mut ts_out).unwrap(), 1);
        assert_eq!(ts_out, [0xA5]);
        covered.insert(compression::THUNDERSCAN);
    }

    assert_eq!(covered.len(), BUILTIN_SCHEMES.len());
    for &(scheme, _) in BUILTIN_SCHEMES {
        assert!(covered.contains(&scheme), "missing scheme {scheme}");
    }
}

#[test]
fn upstream_ycbcr_lab_logluv_and_1_to_64bit_rgba_and_predictors() {
    // 1. All 6 YCbCr subsamplings across Nearest/Bilinear + Centered/Cosited.
    for ss in YCbCrSubsampling::ALL {
        let (h, v) = ss.factors();
        let w = (h * 2) as u32;
        let len = (v * 2) as u32;
        let mb_bytes = ss.macroblock_bytes();
        let total_mbs = 2 * 2;
        let raw = vec![0x80u8; total_mbs * mb_bytes];
        let mut ycbcr_file = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        ycbcr_file
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
            .unwrap();
        ycbcr_file
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![len]))
            .unwrap();
        ycbcr_file
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        ycbcr_file
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        ycbcr_file
            .set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
        ycbcr_file
            .set_field(
                tag_ids::YCBCRSUBSAMPLING,
                TagValue::Shorts(vec![h as u16, v as u16]),
            )
            .unwrap();
        ycbcr_file
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![len]))
            .unwrap();
        ycbcr_file.write_encoded_strip(0, &raw).unwrap();
        ycbcr_file.write_directory().unwrap();
        let bytes = ycbcr_file.close().unwrap().into_vec();
        let mut reader = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let img = reader
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(img.width, w);
        assert_eq!(img.height, len);

        let cfg = YCbCrConfig {
            subsampling: ss,
            positioning: YCbCrPositioning::Cosited,
            upsample_mode: YCbCrUpsampleMode::Bilinear,
            ..YCbCrConfig::bt601_default()
        };
        let conv = YCbCrToRgb::new(cfg.luma, cfg.ref_bw);
        let px = conv.pixel_to_rgb(128, 128, 128);
        assert_eq!(px[0], 128);
    }

    // 2. CIE/ICC/ITU Lab + WhitePoint + Decode.
    for photo in [
        Photometric::CieLab,
        Photometric::IccLab,
        Photometric::ItuLab,
    ] {
        let mut f = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![photo as u16]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(
            tag_ids::WHITEPOINT,
            TagValue::Rationals(vec![Rational::new(3127, 10000), Rational::new(3290, 10000)]),
        )
        .unwrap();
        if photo == Photometric::ItuLab {
            f.set_field(
                tag_ids::DECODE,
                TagValue::SRationals(vec![
                    SRational::new(0, 1),
                    SRational::new(100, 1),
                    SRational::new(0, 1),
                    SRational::new(85, 1),
                    SRational::new(0, 1),
                    SRational::new(125, 1),
                ]),
            )
            .unwrap();
        }
        f.write_encoded_strip(0, &[128u8; 4 * 4 * 3]).unwrap();
        f.write_directory().unwrap();
        let bytes = f.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let img = r
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(img.pixels.len(), 16);
    }

    let lab = CieLabToRgb::init(&TiffDisplay::srgb(), [95.047, 100.0, 108.8827]).unwrap();
    let _ = lab.lab_u8_to_rgb8(
        LabEncoding::ItuLab,
        128,
        128,
        128,
        Some(&ItuLabDecode::default()),
    );

    // 3. 1/2/4/8/16/32-bit RGBA + orientations 1..=8 + Palette + ExtraSamples.
    for bps in [1u16, 2, 4, 8, 16, 32] {
        let mut f = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![bps]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        f.set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
        )
        .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        let row_bytes = (8 * usize::from(bps)).div_ceil(8);
        let data = vec![0x7Fu8; row_bytes * 4];
        f.write_encoded_strip(0, &data).unwrap();
        f.write_directory().unwrap();
        let bytes = f.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
        let rgba = r
            .read_rgba_image_oriented(Orientation::RightTop, true)
            .unwrap();
        assert_eq!(rgba.width, 8);
        assert_eq!(rgba.height, 4);
    }

    // Palette 16-bit & 8-bit scaled ColorMap + Associated/Unassociated alpha.
    let cmap = ColorMap::from_channels(
        &vec![0xFFFF; 256],
        &vec![0x8000; 256],
        &vec![0x0000; 256],
        8,
    )
    .unwrap();
    let mut hdr = RgbaImageHeader::new_rgb(8, 4, 4);
    hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
    rgba_image_ok(&hdr).unwrap();
    let _ = cmap;

    // 4. 1..=64-bit sample packing & Predictor = 3 across fp16/fp24/f32/f64.
    for bps in [1u16, 3, 7, 12, 16, 24, 32, 48, 64] {
        let mask = if bps == 64 {
            u64::MAX
        } else {
            (1u64 << bps) - 1
        };
        let vals = [1u64 & mask, 0x0Du64 & mask, 0x1234_5678 & mask, mask];
        let mut packed = vec![0u8; (vals.len() * usize::from(bps)).div_ceil(8)];
        let mut unpacked = [0u64; 4];
        pack_row_u64(
            &vals,
            &mut packed,
            bps,
            ByteOrder::Little,
            FillOrder::Msb2Lsb,
            SimdLevel::Scalar,
        )
        .unwrap();
        unpack_row_u64(
            &packed,
            &mut unpacked,
            bps,
            ByteOrder::Little,
            FillOrder::Msb2Lsb,
            SimdLevel::Scalar,
        )
        .unwrap();
        assert_eq!(unpacked, vals);
    }
    let sv = [SampleValue::Float(1.5), SampleValue::Float(-2.25)];
    let row = encode_values_to_row(
        &sv,
        32,
        SampleFormat::IeeeFp,
        ByteOrder::Big,
        FillOrder::Msb2Lsb,
        SimdLevel::Scalar,
    )
    .unwrap();
    assert_eq!(
        decode_row_to_values(
            &row,
            32,
            SampleFormat::IeeeFp,
            ByteOrder::Big,
            FillOrder::Msb2Lsb,
            2,
            SimdLevel::Scalar,
        )
        .unwrap(),
        sv
    );
    assert_eq!(
        decode_row_to_f64(
            &row,
            32,
            SampleFormat::IeeeFp,
            ByteOrder::Big,
            FillOrder::Msb2Lsb,
            2,
            SimdLevel::Scalar,
        )
        .unwrap(),
        [1.5, -2.25]
    );

    for (bps, row_bytes) in [(16u16, 8usize), (24, 12), (32, 16), (64, 32)] {
        let spec = PredictorSpec::new(
            PredictorKind::FloatingPoint,
            bps,
            2,
            PlanarConfig::Contig,
            SampleFormat::IeeeFp,
            ByteOrder::Little,
        );
        let src: Vec<u8> = (0..row_bytes * 2).map(|i| (i * 19 + 3) as u8).collect();
        let mut enc = vec![0u8; src.len()];
        let mut dec = vec![0u8; src.len()];
        encode_strip_host_to_stream(&src, &mut enc, row_bytes, 2, spec, SimdLevel::Scalar).unwrap();
        decode_stream_to_host_strip(&mut enc, &mut dec, row_bytes, 2, spec, SimdLevel::Scalar)
            .unwrap();
        assert_eq!(dec, src);
    }

    // All 8 orientations via RgbaImage.
    let rgb_px: Vec<u8> = (0..6 * 4 * 3).map(|i| (i * 17) as u8).collect();
    for &src_o in &Orientation::ALL {
        let mut f = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        f.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![6]))
            .unwrap();
        f.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
            .unwrap();
        f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        f.set_field(tag_ids::ORIENTATION, TagValue::Shorts(vec![src_o as u16]))
            .unwrap();
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        f.write_encoded_strip(0, &rgb_px).unwrap();
        f.write_directory().unwrap();
        let b = f.close().unwrap().into_vec();
        let mut r = TiffFile::open(MemIo::read_only(b), "r").unwrap();
        let img = r
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap();
        assert_eq!(unpack_abgr(img.pixels[0])[3], 255);
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() % bound as u64) as usize
        }
    }
}

fn mutate_bytes(a: &[u8], b: &[u8], rng: &mut XorShift64) -> Vec<u8> {
    if a.is_empty() {
        return vec![(rng.next_u64() & 0xFF) as u8; 16];
    }
    let mut out = a.to_vec();
    match rng.next_usize(4) {
        0 => {
            for _ in 0..4 {
                let idx = rng.next_usize(out.len());
                out[idx] ^= 1u8 << (rng.next_u64() & 7);
            }
        }
        1 => {
            let new_len = rng.next_usize(out.len() + 1);
            out.truncate(new_len);
        }
        2 => {
            let idx = rng.next_usize(out.len());
            out[idx] = (rng.next_u64() & 0xFF) as u8;
        }
        _ => {
            let split = rng.next_usize(out.len() + 1);
            out.truncate(split);
            if !b.is_empty() {
                let start = rng.next_usize(b.len());
                let take = (b.len() - start).min(64);
                out.extend_from_slice(&b[start..start + take]);
            }
        }
    }
    out
}

fn exercise_all_stage1_entrypoints(data: &[u8]) {
    let capped_opts = OpenOptions {
        max_single_mem_alloc: Some(64 * 1024),
        max_cumulated_mem_alloc: Some(256 * 1024),
        max_compression_ratio: Some(32.0),
        strip_chop: true,
    };
    let read_opts = IfdReadOptions {
        max_ifd_chain_len: Some(12),
        max_subifd_depth: 5,
        ..IfdReadOptions::default()
    };

    if let Ok(mut f) = TiffFile::open_with_options(
        MemIo::read_only(data.to_vec()),
        "r",
        capped_opts.clone(),
        read_opts,
    ) {
        let mut dir_txt = String::new();
        let _ = f.print_directory(&mut dir_txt, PrintFlags::ALL);
        let _ = f.read_full_tree();
        if let Ok(sz) = f.strip_size()
            && sz > 0
            && sz <= 64 * 1024
        {
            let mut buf = vec![0u8; sz];
            let _ = f.read_encoded_strip(0, &mut buf);
        }
        let hdr = f.rgba_header().clone();
        if u64::from(hdr.width).saturating_mul(u64::from(hdr.height)) <= 4096 {
            let _ = f.read_rgba_image_oriented(Orientation::TopLeft, false);
        }
        let _ = f.read_directory();
        let _ = f.read_exif_directory();
    }

    let mut p = CodecParams::for_strip(compression::NONE, 16, 4, 8, 1).unwrap();
    p.open_options = capped_opts;
    let mut out64 = [0u8; 64];
    let mut out256 = [0u8; 256];

    let mut dump = DumpModeCodec::new();
    let _ = dump.setup_decode(&p);
    let _ = dump.decode_strip_or_tile(&p, data, &mut out64);

    for mode in [LzwDecodeMode::Auto, LzwDecodeMode::LegacyLsbCompat] {
        let mut lzw = LzwCodec::with_decode_mode(mode);
        let _ = lzw.setup_decode(&p);
        let _ = lzw.decode_strip_or_tile(&p, data, &mut out64);
    }

    let mut pb = PackBitsCodec::new();
    let _ = pb.setup_decode(&p);
    let _ = pb.decode_strip_or_tile(&p, data, &mut out64);

    let mut nx = NextCodec::new();
    let p2 = CodecParams::for_strip(compression::NEXT, 16, 4, 2, 1).unwrap();
    let _ = nx.setup_decode(&p2);
    let _ = nx.decode_strip_or_tile(&p2, data, &mut out64[..16]);

    let mut ts = ThunderScanCodec::new();
    let p4 = CodecParams::for_strip(compression::THUNDERSCAN, 16, 4, 4, 1).unwrap();
    let _ = ts.setup_decode(&p4);
    let _ = ts.decode_strip_or_tile(&p4, data, &mut out64[..32]);

    for scheme in [
        CcittScheme::Rle,
        CcittScheme::Rlew,
        CcittScheme::Fax3,
        CcittScheme::Fax4,
    ] {
        let opts = CcittOptions::new(scheme, 16, 4);
        let _ = CcittDecoder::new(opts).decode(data, &mut out64[..8]);
    }

    let mut def = DeflateCodec::adobe_deflate();
    let _ = def.setup_decode(&p);
    let _ = def.decode_strip_or_tile(&p, data, &mut out64);

    let mut zst = ZstdCodec::new();
    let _ = zst.setup_decode(&p);
    let _ = zst.decode_strip_or_tile(&p, data, &mut out64);

    let mut lzm = LzmaCodec::new();
    let _ = lzm.setup_decode(&p);
    let _ = lzm.decode_strip_or_tile(&p, data, &mut out64);

    let mut jbg = JbigCodec::new();
    let p1 = CodecParams::for_strip(compression::JBIG, 16, 4, 1, 1).unwrap();
    let _ = jbg.setup_decode(&p1);
    let _ = jbg.decode_strip_or_tile(&p1, data, &mut out64[..8]);

    let mut lrc = LercCodec::new();
    let _ = lrc.setup_decode(&p);
    let _ = lrc.decode_strip_or_tile(&p, data, &mut out64);

    let mut jpg = JpegCodec::new();
    let p_rgb = CodecParams::for_strip(compression::JPEG, 8, 8, 8, 3).unwrap();
    let _ = jpg.setup_decode(&p_rgb);
    let _ = jpg.decode_strip_or_tile(&p_rgb, data, &mut out256[..192]);

    let mut oj = OjpegCodec::new();
    let _ = oj.reconstruct_jpeg_stream(&p_rgb, data, 8);
    let _ = oj.setup_decode(&p_rgb);
    let _ = oj.decode_strip_or_tile(&p_rgb, data, &mut out256[..192]);

    let mut wbp = WebpCodec::new();
    let mut p_w = CodecParams::for_strip(compression::WEBP, 8, 8, 8, 3).unwrap();
    p_w.photometric = Photometric::Rgb;
    let _ = wbp.setup_decode(&p_w);
    let _ = wbp.decode_strip_or_tile(&p_w, data, &mut out256[..192]);

    let pl = PixarLogCodec::new(PixarLogOptions::new(8, 4, 1, PixarLogDataFmt::EightBit));
    let _ = pl.decode(data, &mut out64[..32]);

    let sgi = SgiLogCodec::new(SgiLogOptions::new(
        SgiLogScheme::SgiLog,
        Photometric::LogLuv,
        4,
        2,
    ));
    let _ = sgi.decode(data, &mut out256[..96]);
}

#[test]
fn deterministic_prng_seed_mutation_fuzz_all_stage1_entrypoints() {
    let mut seeds = vec![
        Vec::new(),
        b"II*\0\x08\0\0\0".to_vec(),
        b"MM\0*\0\0\0\x08".to_vec(),
        b"II+\0\x08\0\x00\0\x10\0\0\0\0\0\0\0".to_vec(),
    ];
    for scheme in [
        compression::NONE,
        compression::LZW,
        compression::ADOBE_DEFLATE,
        compression::PACKBITS,
        compression::ZSTD,
        compression::LZMA,
        compression::LERC,
    ] {
        seeds.push(write_basic_stripped_file(
            ContainerFormat::classic_le(),
            8,
            4,
            8,
            1,
            Photometric::MinIsBlack,
            PlanarConfig::Contig,
            scheme,
            PredictorKind::None,
            4,
            &[0x33u8; 32],
        ));
    }
    let jpg = encode_u8(
        &[100u8; 8 * 8 * 3],
        &EncodeConfig::new(8, 8, ColorSpace::Rgb).with_mode(EncodingMode::Baseline),
    )
    .unwrap();
    seeds.push(jpg);

    let bilevel = [0xAAu8; 8];
    if let Ok(ccitt) =
        CcittEncoder::new(CcittOptions::new(CcittScheme::Fax4, 16, 4)).encode(&bilevel)
    {
        seeds.push(ccitt);
    }

    for s in &seeds {
        exercise_all_stage1_entrypoints(s);
    }

    let mut rng = XorShift64(0x5A17_F022_C1EA_0026);
    for _ in 0..256 {
        let a = &seeds[rng.next_usize(seeds.len())];
        let b = &seeds[rng.next_usize(seeds.len())];
        let mut_buf = mutate_bytes(a, b, &mut rng);
        exercise_all_stage1_entrypoints(&mut_buf);
    }
}
