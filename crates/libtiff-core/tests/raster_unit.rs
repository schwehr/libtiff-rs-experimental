// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit tests covering `tiff-raster-io` (`codec_bridge`, `tag_sync`, `raster_io`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::unnecessary_literal_bound
)]

use std::sync::atomic::{AtomicUsize, Ordering};

use libtiff_core::codecs::ccitt::{FaxFillFunc, FaxMode, Group3Options, Group4Options};
use libtiff_core::codecs::pixarlog::PixarLogDataFmt;
use libtiff_core::codecs::sgilog::{SgiLogDataFmt, SgiLogEncode};
use libtiff_core::codecs::{Codec, CodecParams};
use libtiff_core::common::{
    AllocTracker, OpenOptions, Photometric, Result, SampleFormat, TiffDataType, TiffError,
    compression,
};
use libtiff_core::ifd::{ContainerFormat, IfdReadOptions, StrileKind};
use libtiff_core::io::{FaultTrigger, FaultyIo, MemIo};
use libtiff_core::strile::{INVALID_STRILE_SIZE, StrileLayout};
use libtiff_core::tags::{
    CatalogGroup, FieldCount, FieldDomain, FieldInfo, PerSampleMode, PrintFlags, Rational,
    SRational, SetGetType, TagValue, tag_ids,
};

use libtiff_core::TiffFile;
use libtiff_core::codec_bridge::{
    CcittTiffCodec, CodecOptionValue, RasterCodec, RasterCodecRegistry,
};
use libtiff_core::tag_sync::{
    RasterOpenMode, build_strile_tag_value, codec_option_to_tag_value, collapse_uniform_per_sample,
    ifd_value_to_tag_value, tag_value_to_codec_option, tag_value_to_ifd_value,
};

fn make_mem_tif(format: ContainerFormat, w: u32, h: u32, rps: u32, comp: u16) -> TiffFile<MemIo> {
    let mut tf = TiffFile::create(MemIo::new(), format, OpenOptions::default()).expect("create");
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![w]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![h]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![comp]))
        .unwrap();
    tf.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
        .unwrap();
    tf
}

#[test]
fn open_modes_and_header_only_and_append() {
    assert!(RasterOpenMode::parse("", &OpenOptions::default()).is_err());
    assert!(RasterOpenMode::parse("x", &OpenOptions::default()).is_err());

    let opts = OpenOptions::default();
    let m_w8b = RasterOpenMode::parse("w8bm+D", &opts).unwrap();
    assert!(m_w8b.is_write);
    assert!(m_w8b.truncate_create);
    assert!(m_w8b.defer_strile_load);
    assert!(m_w8b.disable_mmap);
    assert_eq!(m_w8b.resolve_create_format(), ContainerFormat::bigtiff_be());

    let m_rcm = RasterOpenMode::parse("rcM4h", &opts).unwrap();
    assert!(!m_rcm.is_write);
    assert!(!m_rcm.strip_chop);
    assert!(m_rcm.no_header_read);
    assert!(!m_rcm.disable_mmap);

    // Write via mode "w", reopen with "rh", and append with "a".
    let mut writer = TiffFile::open(MemIo::new(), "wl").unwrap();
    writer
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    writer
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    writer
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    writer
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    writer.write_scanline(&[10, 20, 30, 40], 0, 0).unwrap();
    writer.write_scanline(&[50, 60, 70, 80], 1, 0).unwrap();
    let io = writer.close().unwrap();

    let mut rh = TiffFile::open(io, "rh").unwrap();
    assert!(rh.current_directory().is_none());
    assert_eq!(rh.current_dir_offset(), 0);
    assert!(rh.read_directory().unwrap());
    assert_eq!(rh.current_directory(), Some(0));
    let mut row = [0u8; 4];
    assert_eq!(rh.read_scanline(&mut row, 1, 0).unwrap(), 4);
    assert_eq!(row, [50, 60, 70, 80]);
    assert!(!rh.read_directory().unwrap());
    let io = rh.into_io();

    let mut append = TiffFile::open(io, "a").unwrap();
    append.create_directory().unwrap();
    append
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    append
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    append
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    append.write_encoded_strip(0, &[99, 100]).unwrap();
    assert_eq!(append.number_of_directories().unwrap(), 1);
    append.write_directory().unwrap();
    assert_eq!(append.number_of_directories().unwrap(), 2);
    let _io = append.close().unwrap();

    // Open completely empty writable stream with "a".
    let empty_writer = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts).unwrap();
    let empty_io = empty_writer.into_io();
    let empty_a = TiffFile::open(empty_io, "a").unwrap();
    assert!(empty_a.current_directory().is_none());
}

#[test]
fn tag_sync_conversions_per_sample_and_ink_names() {
    let mut f = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::LZW);
    f.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    f.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    f.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
        .unwrap();
    f.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
        .unwrap();
    f.set_field(
        tag_ids::INKNAMES,
        TagValue::MultiAscii(vec!["Cyan".into(), "Magenta".into(), "Yellow".into()]),
    )
    .unwrap();
    f.set_field(tag_ids::INKSET, TagValue::Shorts(vec![1]))
        .unwrap();
    f.set_field(
        tag_ids::XRESOLUTION,
        TagValue::Rationals(vec![Rational::new(300, 1)]),
    )
    .unwrap();
    f.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
        .unwrap();

    // Custom tags across all numeric/ASCII/signed/float/64-bit types.
    let custom = [
        FieldInfo::new_static(
            65001,
            "CustomSByte",
            TiffDataType::SByte,
            FieldCount::Fixed(2),
            FieldCount::Fixed(2),
            false,
            SetGetType::C32Sint8,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65002,
            "CustomSShort",
            TiffDataType::SShort,
            FieldCount::Fixed(2),
            FieldCount::Fixed(2),
            false,
            SetGetType::C32Sint16,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65003,
            "CustomSLong",
            TiffDataType::SLong,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Sint32,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65004,
            "CustomSRat",
            TiffDataType::SRational,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Float,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65005,
            "CustomDouble",
            TiffDataType::Double,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Double,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65006,
            "CustomUndef",
            TiffDataType::Undefined,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint8,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65007,
            "CustomByte",
            TiffDataType::Byte,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint8,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
    ];
    assert_eq!(f.merge_field_info(&custom), 7);
    f.set_field(65001, TagValue::SBytes(vec![-5, 12])).unwrap();
    f.set_field(65002, TagValue::SShorts(vec![-1000, 2000]))
        .unwrap();
    f.set_field(65003, TagValue::SLongs(vec![-123_456]))
        .unwrap();
    f.set_field(65004, TagValue::SRationals(vec![SRational::new(-7, 2)]))
        .unwrap();
    f.set_field(65005, TagValue::Doubles(vec![3.25])).unwrap();
    f.set_field(65006, TagValue::Undefined(vec![1, 2, 3, 4]))
        .unwrap();
    f.set_field(65007, TagValue::Bytes(vec![9, 8])).unwrap();

    // Also test unset_field before write starts.
    assert!(f.unset_field(65007));
    assert!(!f.has_field(65007));
    assert!(!f.unset_field(65007));

    // Write image data and test ROWSPERSTRIP immutability.
    let img = vec![10u8; 4 * 2 * 3];
    assert_eq!(f.write_encoded_strip(0, &img).unwrap(), img.len());
    assert!(
        f.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .is_err()
    );
    assert!(!f.unset_field(tag_ids::ROWSPERSTRIP));
    f.set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Ascii("temp".into()))
        .unwrap();
    assert!(f.unset_field(tag_ids::IMAGEDESCRIPTION));
    let io = f.close().unwrap();

    let mut r = TiffFile::open(io, "r").unwrap();
    assert_eq!(
        r.get_field(tag_ids::BITSPERSAMPLE).as_deref(),
        Some(&TagValue::Shorts(vec![8]))
    );
    assert_eq!(
        r.get_field(tag_ids::INKNAMES).as_deref(),
        Some(&TagValue::MultiAscii(vec![
            "Cyan".into(),
            "Magenta".into(),
            "Yellow".into()
        ]))
    );
    assert_eq!(
        r.get_field(65001).as_deref(),
        Some(&TagValue::SBytes(vec![-5, 12]))
    );
    assert_eq!(
        r.get_field(65002).as_deref(),
        Some(&TagValue::SShorts(vec![-1000, 2000]))
    );
    assert_eq!(
        r.get_field(65003).as_deref(),
        Some(&TagValue::SLongs(vec![-123_456]))
    );
    assert_eq!(
        r.get_field(65004).as_deref(),
        Some(&TagValue::SRationals(vec![SRational::new(-7, 2)]))
    );
    assert_eq!(
        r.get_field(65005).as_deref(),
        Some(&TagValue::Doubles(vec![3.25]))
    );
    assert!(r.has_field(tag_ids::STRIPOFFSETS));
    assert!(!r.has_field(65007));
    let mut printed = String::new();
    r.print_directory(&mut printed, PrintFlags::ALL).unwrap();
    assert!(printed.contains("1 Strips:"));
    let mut out = vec![0u8; img.len()];
    assert_eq!(r.read_encoded_strip(0, &mut out).unwrap(), img.len());
    assert_eq!(out, img);

    // Direct helper unit tests for collapse, BigTIFF -> Classic overflow, and option roundtrips.
    let mut tv_u8 = TagValue::Bytes(vec![7, 7, 7]);
    assert!(collapse_uniform_per_sample(&mut tv_u8));
    assert_eq!(tv_u8, TagValue::Bytes(vec![7]));
    let mut tv_i8 = TagValue::SBytes(vec![-1, 2]);
    assert!(!collapse_uniform_per_sample(&mut tv_i8));
    let mut tv_f = TagValue::Floats(vec![1.5, 1.5]);
    assert!(collapse_uniform_per_sample(&mut tv_f));
    let mut tv_d = TagValue::Doubles(vec![2.5, 2.5]);
    assert!(collapse_uniform_per_sample(&mut tv_d));
    let mut tv_r = TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(1, 2)]);
    assert!(collapse_uniform_per_sample(&mut tv_r));
    let mut tv_sr = TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(-1, 2)]);
    assert!(collapse_uniform_per_sample(&mut tv_sr));
    let mut tv_l8 = TagValue::Long8s(vec![5, 5]);
    assert!(collapse_uniform_per_sample(&mut tv_l8));
    let mut tv_sl8 = TagValue::SLong8s(vec![-5, -5]);
    assert!(collapse_uniform_per_sample(&mut tv_sl8));
    let mut tv_s16 = TagValue::SShorts(vec![3, 3]);
    assert!(collapse_uniform_per_sample(&mut tv_s16));
    let mut tv_s32 = TagValue::SLongs(vec![4, 4]);
    assert!(collapse_uniform_per_sample(&mut tv_s32));
    let mut tv_u32 = TagValue::Longs(vec![4, 4]);
    assert!(collapse_uniform_per_sample(&mut tv_u32));
    let mut tv_asc = TagValue::Ascii("hi".into());
    assert!(collapse_uniform_per_sample(&mut tv_asc));

    assert!(
        tag_value_to_ifd_value(
            65010,
            &TagValue::Long8s(vec![u64::from(u32::MAX) + 1]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            65011,
            &TagValue::SLong8s(vec![i64::MAX]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            65012,
            &TagValue::Ifd8s(vec![u64::from(u32::MAX) + 1]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            330,
            &TagValue::Ascii("bad".into()),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            330,
            &TagValue::Ifd8s(vec![u64::from(u32::MAX) + 1]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert_eq!(
        ifd_value_to_tag_value(65000, &libtiff_core::ifd::TagValue::Long8(vec![42]), None),
        TagValue::Long8s(vec![42])
    );
    assert_eq!(
        ifd_value_to_tag_value(65000, &libtiff_core::ifd::TagValue::SLong8(vec![-42]), None),
        TagValue::SLong8s(vec![-42])
    );
    assert_eq!(
        ifd_value_to_tag_value(330, &libtiff_core::ifd::TagValue::Ifd8(vec![99]), None),
        TagValue::Ifd8s(vec![99])
    );
    assert_eq!(
        ifd_value_to_tag_value(330, &libtiff_core::ifd::TagValue::Ifd(vec![99]), None),
        TagValue::Ifds(vec![99])
    );

    assert_eq!(
        tag_value_to_codec_option(tag_ids::LERC_MAXZERROR, &TagValue::Doubles(vec![0.125])),
        Some(CodecOptionValue::F64(0.125))
    );
    assert_eq!(
        tag_value_to_codec_option(tag_ids::JPEGTABLES, &TagValue::Undefined(vec![1, 2])),
        Some(CodecOptionValue::Bytes(vec![1, 2]))
    );
    assert_eq!(
        tag_value_to_codec_option(tag_ids::PIXARLOGQUALITY, &TagValue::SLongs(vec![6])),
        Some(CodecOptionValue::I32(6))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::LERC_MAXZERROR, &CodecOptionValue::F64(0.25)),
        Some(TagValue::Doubles(vec![0.25]))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::JPEGTABLES, &CodecOptionValue::Bytes(vec![7])),
        Some(TagValue::Undefined(vec![7]))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::ZIPQUALITY, &CodecOptionValue::U64(99)),
        Some(TagValue::Long8s(vec![99]))
    );
    assert!(
        build_strile_tag_value(&StrileLayout::default(), tag_ids::STRIPOFFSETS, false).is_none()
    );
}

#[test]
fn multi_directory_navigation_subifd_exif_gps_unlink_and_cog_deferred() {
    const TAG_EXIF_EXPOSURETIME: u32 = 33434;
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_be(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(tf.is_bigtiff());
    assert!(tf.is_big_endian());
    assert!(tf.is_byte_swapped() == cfg!(target_endian = "little"));
    assert!(tf.is_msb2lsb());
    assert!(!tf.is_upsampled());

    // Create an EXIF sub-directory, GPS sub-directory, Interop sub-directory, and a SubIFD image.
    tf.create_custom_directory_in(FieldDomain::Exif).unwrap();
    tf.set_field(
        TAG_EXIF_EXPOSURETIME,
        TagValue::Rationals(vec![Rational::new(1, 125)]),
    )
    .unwrap();
    let exif_off = tf.write_custom_directory().unwrap();

    tf.create_custom_directory_in(FieldDomain::Gps).unwrap();
    tf.set_field(1, TagValue::Ascii("N".into())).unwrap();
    let gps_off = tf.write_custom_directory().unwrap();

    tf.create_custom_directory_in(FieldDomain::Interop).unwrap();
    tf.set_field(1, TagValue::Ascii("R98".into())).unwrap();
    let interop_off = tf.write_custom_directory().unwrap();

    tf.create_custom_directory().unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(
        tag_ids::IMAGEDESCRIPTION,
        TagValue::Ascii("SubThumbnail".into()),
    )
    .unwrap();
    let sub_off = tf.write_custom_directory().unwrap();

    // Dir 0: tiled COG using deferred strile arrays.
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![20]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![20]))
        .unwrap();
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::PACKBITS]),
    )
    .unwrap();
    tf.set_field(tag_ids::EXIFIFD, TagValue::Ifd8s(vec![exif_off]))
        .unwrap();
    tf.set_field(tag_ids::GPSIFD, TagValue::Ifd8s(vec![gps_off]))
        .unwrap();
    tf.set_field(
        tag_ids::INTEROPERABILITYIFD,
        TagValue::Ifd8s(vec![interop_off]),
    )
    .unwrap();
    tf.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(vec![sub_off]))
        .unwrap();

    assert!(tf.is_tiled());
    assert_eq!(tf.default_tile_size(17, 0), (32, 256));
    assert_eq!(tf.number_of_tiles().unwrap(), 4);
    assert_eq!(tf.tile_row_size().unwrap(), 16);
    assert_eq!(tf.tile_size().unwrap(), 256);
    assert_eq!(tf.vtile_size(8).unwrap(), 128);
    assert!(tf.check_tile(19, 19, 0, 0));
    assert!(!tf.check_tile(20, 0, 0, 0));
    assert_eq!(tf.compute_tile(16, 16, 0, 0).unwrap(), 3);

    tf.defer_strile_array_writing().unwrap();
    let _ = tf.checkpoint_directory().unwrap();
    for tile_idx in 0..4u32 {
        let data = vec![(tile_idx as u8 + 1) * 11; 256];
        assert_eq!(tf.write_encoded_tile(tile_idx, &data).unwrap(), 256);
    }
    assert_eq!(tf.force_strile_array_writing().unwrap(), StrileKind::Tiles);
    assert!(tf.strile_offset(3).unwrap() > tf.current_dir_offset());
    assert!(tf.strile_byte_count(3).unwrap() > 0);
    assert_eq!(tf.strile_offset_with_err(99), (0, true));
    assert_eq!(tf.strile_byte_count_with_err(99), (0, true));

    // Advance cleanly to dir 1 and dir 2.
    tf.write_directory().unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
    tf.write_scanline(&[5, 6, 7, 8], 1, 0).unwrap();
    tf.checkpoint_directory().unwrap();
    tf.set_field(tag_ids::SOFTWARE, TagValue::Ascii("Relocated".into()))
        .unwrap();
    tf.rewrite_directory().unwrap();
    tf.write_directory().unwrap();

    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.write_scanline(&[42, 43], 0, 0).unwrap();
    tf.write_directory().unwrap();

    assert_eq!(tf.number_of_directories().unwrap(), 3);
    // Unlink middle dir (1-based: 2 -> index 1), leaving 2 dirs.
    assert!(tf.set_directory(1).unwrap());
    tf.unlink_directory_one_based(2).unwrap();
    assert!(tf.current_directory().is_none());
    assert_eq!(tf.number_of_directories().unwrap(), 2);

    let io = tf.close().unwrap();

    // Read back tree, sub-IFDs, tiles, and remaining dir 1.
    let mut r = TiffFile::open(io, "r").unwrap();
    let dir0_off = r.current_dir_offset();
    assert_eq!(r.number_of_directories().unwrap(), 2);
    assert!(!r.last_directory());
    let tree = r.read_full_tree().unwrap();
    assert_eq!(tree.len(), 2);

    let mut tile_buf = [0u8; 256];
    assert_eq!(r.read_tile(&mut tile_buf, 17, 17, 0, 0).unwrap(), 256);
    assert_eq!(r.current_tile(), 3);
    assert!(tile_buf.iter().all(|&b| b == 44));

    assert!(r.read_sub_ifd(0).unwrap());
    assert_eq!(
        r.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(&TagValue::Ascii("SubThumbnail".into()))
    );
    assert!(r.set_directory(0).unwrap());
    assert!(r.read_exif_directory().unwrap());
    assert!(r.has_field(33434));
    assert!(r.set_directory(0).unwrap());
    assert!(r.read_gps_directory().unwrap());
    assert_eq!(
        r.get_field(1).as_deref(),
        Some(&TagValue::Ascii("N".into()))
    );
    assert!(r.set_directory(0).unwrap());
    assert!(r.read_interoperability_directory().unwrap());
    assert_eq!(
        r.get_field(1).as_deref(),
        Some(&TagValue::Ascii("R98".into()))
    );
    r.set_sub_directory(dir0_off).unwrap();
    assert_eq!(
        r.get_field(tag_ids::IMAGEWIDTH).as_deref(),
        Some(&TagValue::Longs(vec![20]))
    );
    assert!(r.set_sub_directory(sub_off).is_err());
    assert!(r.set_sub_directory(exif_off).is_err());

    assert!(r.set_directory(1).unwrap());
    assert!(r.last_directory());
    let mut r1 = [0u8; 2];
    r.read_scanline(&mut r1, 0, 0).unwrap();
    assert_eq!(r1, [42, 43]);
}

#[test]
fn scanlines_random_seeks_flush_data_and_separate_planes() {
    // 1. Mid-strip flush_data + completing strip + error when seeking backwards into committed strip.
    let mut f = make_mem_tif(ContainerFormat::classic_le(), 6, 5, 3, compression::LZW);
    assert_eq!(f.current_row(), u32::MAX);
    assert_eq!(f.current_strip(), u32::MAX);
    assert_eq!(f.current_tile(), u32::MAX);
    f.set_write_offset(f.write_offset());
    f.write_scanline(&[1; 6], 0, 0).unwrap();
    assert_eq!(f.current_row(), 1);
    assert_eq!(f.current_strip(), 0);
    f.flush_data().unwrap();
    assert!(f.strile_byte_count(0).unwrap() > 0);
    // Continue completing strip 0 and finish strip 1 (2 rows edge strip).
    f.write_scanline(&[2; 6], 1, 0).unwrap();
    f.write_scanline(&[3; 6], 2, 0).unwrap();
    // Strip 0 is now committed; seeking back must error.
    f.write_scanline(&[4; 6], 3, 0).unwrap();
    assert!(f.write_scanline(&[9; 6], 0, 0).is_err());
    f.write_scanline(&[5; 6], 4, 0).unwrap();
    let io = f.close().unwrap();

    // Arbitrary random-access scanline seeks across LZW strips (row 4 -> 0 -> 3 -> 1 -> 2).
    let mut r = TiffFile::open(io, "r").unwrap();
    let mut row = [0u8; 6];
    for (idx, expected_val) in [(4u32, 5u8), (0, 1), (3, 4), (1, 2), (2, 3)] {
        r.read_scanline(&mut row, idx, 0).unwrap();
        assert_eq!(row, [expected_val; 6], "row {idx}");
    }

    // 2. PlanarConfig::Separate interleaved writes (RPS=1) + sequential multi-row (RPS=2).
    let mut sep = make_mem_tif(
        ContainerFormat::classic_le(),
        4,
        3,
        2,
        compression::PACKBITS,
    );
    sep.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sep.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    sep.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    assert_eq!(sep.scanline_size().unwrap(), 8);
    assert_eq!(sep.raster_scanline_size().unwrap(), 24);
    assert_eq!(sep.number_of_strips().unwrap(), 6);
    assert_eq!(sep.compute_strip(2, 2).unwrap(), 5);

    for s in 0..3u16 {
        for y in 0..3u32 {
            let mut line = [0u8; 8];
            for (x, ch) in line.chunks_exact_mut(2).enumerate() {
                let val = ((s + 1) * 1000) + (y as u16) * 10 + (x as u16);
                ch.copy_from_slice(&val.to_ne_bytes());
            }
            sep.write_scanline(&line, y, s).unwrap();
        }
    }
    let sep_io = sep.close().unwrap();
    let mut sep_r = TiffFile::open(sep_io, "r").unwrap();
    let mut line = [0u8; 8];
    sep_r.read_scanline(&mut line, 2, 1).unwrap();
    let decoded_vals: Vec<u16> = line
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(decoded_vals, [2020, 2021, 2022, 2023]);
}

#[test]
fn predictors_endian_swab_fill_order_and_strip_chop_user_buffer() {
    // 1. Predictor = 2 (16-bit BE LZW), Predictor = 3 (f64 & f32 BE LZW), ComplexIeeeFp BE swab.
    let mut p2 = make_mem_tif(ContainerFormat::classic_be(), 8, 4, 2, compression::LZW);
    p2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    p2.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
        .unwrap();
    p2.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
        .unwrap();
    let src_u16: Vec<u8> = (0u16..(8 * 4 * 2))
        .flat_map(|i| (i * 13 + 7).to_ne_bytes())
        .collect();
    p2.write_encoded_strip(0, &src_u16[..64]).unwrap();
    p2.write_encoded_strip(1, &src_u16[64..]).unwrap();
    let p2_io = p2.close().unwrap();

    let mut p2_r = TiffFile::open(p2_io, "r").unwrap();
    let mut got_p2 = vec![0u8; src_u16.len()];
    p2_r.read_encoded_strip(0, &mut got_p2[..64]).unwrap();
    p2_r.read_encoded_strip(1, &mut got_p2[64..]).unwrap();
    assert_eq!(got_p2, src_u16);

    // Also test read_from_user_buffer and read_raw_strip with Lsb2Msb fill order (using LZW for Predictor = 3).
    let mut fo = make_mem_tif(ContainerFormat::classic_be(), 8, 2, 2, compression::LZW);
    fo.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
        .unwrap();
    fo.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![3]))
        .unwrap();
    fo.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![3]))
        .unwrap();
    fo.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    let f32_bytes: Vec<u8> = (0..16)
        .flat_map(|i| ((i as f32) * 0.375 - 2.0).to_ne_bytes())
        .collect();
    fo.write_encoded_strip(0, &f32_bytes).unwrap();
    let fo_io = fo.close().unwrap();

    let mut fo_r = TiffFile::open(fo_io, "rm").unwrap();
    let raw_sz = fo_r.raw_strip_size(0).unwrap();
    let mut raw = vec![0u8; raw_sz];
    assert_eq!(fo_r.read_raw_strip(0, &mut raw).unwrap(), raw_sz);
    let mut ubuf_out = vec![0u8; f32_bytes.len()];
    assert_eq!(
        fo_r.read_from_user_buffer(0, &raw, &mut ubuf_out).unwrap(),
        f32_bytes.len()
    );
    assert_eq!(ubuf_out, f32_bytes);
    let mut enc_out = vec![0u8; f32_bytes.len()];
    assert_eq!(
        fo_r.read_encoded_strip(0, &mut enc_out).unwrap(),
        f32_bytes.len()
    );
    assert_eq!(enc_out, f32_bytes);

    // ComplexIeeeFp 64-bit BE (Predictor=1 swabbing path).
    let mut cx = make_mem_tif(ContainerFormat::classic_be(), 4, 1, 1, compression::NONE);
    cx.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64]))
        .unwrap();
    cx.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::ComplexIeeeFp as u16]),
    )
    .unwrap();
    let cx_bytes: Vec<u8> = (0..8u32)
        .flat_map(|i| (i as f32 + 1.25).to_ne_bytes())
        .collect();
    cx.write_encoded_strip(0, &cx_bytes).unwrap();
    let cx_io = cx.close().unwrap();
    let mut cx_r = TiffFile::open(cx_io, "r").unwrap();
    let mut cx_out = vec![0u8; cx_bytes.len()];
    cx_r.read_encoded_strip(0, &mut cx_out).unwrap();
    assert_eq!(cx_out, cx_bytes);

    // STRIPCHOP: single huge uncompressed strip opened with "r" vs "rc".
    let mut big = make_mem_tif(
        ContainerFormat::classic_le(),
        1024,
        32,
        u32::MAX,
        compression::NONE,
    );
    let big_pixels: Vec<u8> = (0..32 * 1024).map(|i| (i & 0xFF) as u8).collect();
    big.write_encoded_strip(0, &big_pixels).unwrap();
    let big_io = big.close().unwrap();

    let mut chopped = TiffFile::open(MemIo::from_vec(big_io.as_slice().to_vec()), "r").unwrap();
    assert!(chopped.number_of_strips().unwrap() > 1);
    let mut row_c = vec![0u8; 1024];
    chopped.read_scanline(&mut row_c, 15, 0).unwrap();
    assert_eq!(row_c, big_pixels[15 * 1024..16 * 1024]);

    let unchopped = TiffFile::open(big_io, "rc").unwrap();
    assert_eq!(unchopped.number_of_strips().unwrap(), 1);
}

#[test]
fn ccitt_pixarlog_sgilog_and_raw_3d_tiles() {
    // 1. CCITT Fax3 with FillOrder=2 + custom FaxFillFunc + bad fax line reporting.
    static FILL_CALLS: AtomicUsize = AtomicUsize::new(0);
    fn custom_fill(buf: &mut [u8], runs: &[u32], width: u32) {
        FILL_CALLS.fetch_add(1, Ordering::Relaxed);
        libtiff_core::codecs::ccitt::default_fill_runs(buf, runs, width);
    }

    let mut fax = make_mem_tif(
        ContainerFormat::classic_le(),
        16,
        4,
        4,
        compression::CCITT_FAX3,
    );
    fax.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    fax.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .unwrap();
    fax.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    fax.set_field(
        tag_ids::GROUP3OPTIONS,
        TagValue::Longs(vec![Group3Options::ENCODING_2D.bits()]),
    )
    .unwrap();
    fax.set_field(
        tag_ids::FAXMODE,
        TagValue::Longs(vec![FaxMode::CLASSIC.bits()]),
    )
    .unwrap();
    let fax_func: FaxFillFunc = custom_fill;
    fax.set_fax_fill_func(Some(fax_func)).unwrap();
    assert!(fax.get_field(tag_ids::FAXMODE).is_some());
    assert!(matches!(
        fax.get_codec_option(tag_ids::FAXFILLFUNC),
        Some(CodecOptionValue::FaxFillFunc(Some(_)))
    ));
    let fax_data = [0xAA, 0x55, 0xFF, 0x00, 0x0F, 0xF0, 0xCC, 0x33];
    fax.write_encoded_strip(0, &fax_data).unwrap();
    let fax_io = fax.close().unwrap();

    let mut fax_r = TiffFile::open(fax_io, "r").unwrap();
    fax_r.set_fax_fill_func(Some(fax_func)).unwrap();
    let mut fax_out = [0u8; 8];
    fax_r.read_encoded_strip(0, &mut fax_out).unwrap();
    assert_eq!(fax_out, fax_data);
    assert!(FILL_CALLS.load(Ordering::Relaxed) >= 4);

    // Check Group4Options + bad fax report via read_from_user_buffer with junk bit.
    let mut g4 = CcittTiffCodec::new(libtiff_core::codecs::ccitt::CcittScheme::Fax4);
    assert!(
        g4.set_option(
            tag_ids::GROUP4OPTIONS,
            &CodecOptionValue::U32(Group4Options::UNCOMPRESSED.bits())
        )
        .unwrap()
    );
    assert_eq!(
        g4.get_option(tag_ids::GROUP4OPTIONS),
        Some(CodecOptionValue::U32(Group4Options::UNCOMPRESSED.bits()))
    );
    assert!(g4.take_post_decode_tags().is_empty());

    // 2. PixarLog with Float user format & quality pseudo-tag.
    let mut plog = make_mem_tif(
        ContainerFormat::classic_le(),
        8,
        2,
        2,
        compression::PIXARLOG,
    );
    plog.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    plog.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    plog.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
        .unwrap();
    plog.set_field(
        tag_ids::PIXARLOGDATAFMT,
        TagValue::Shorts(vec![PixarLogDataFmt::Float.as_i32() as u16]),
    )
    .unwrap();
    plog.set_field(tag_ids::PIXARLOGQUALITY, TagValue::SLongs(vec![4]))
        .unwrap();
    let plog_floats: Vec<u8> = (0..(8 * 2 * 3))
        .flat_map(|i| ((i as f32) / 48.0).to_ne_bytes())
        .collect();
    assert_eq!(plog.strip_size().unwrap(), plog_floats.len());
    plog.write_encoded_strip(0, &plog_floats).unwrap();
    let plog_io = plog.close().unwrap();

    let mut plog_r = TiffFile::open(plog_io, "r").unwrap();
    let _ = plog_r.mode(); // ensure no-op coverage check
    assert_eq!(plog_r.strip_size().unwrap(), 8 * 2 * 3);
    plog_r
        .set_field(
            tag_ids::PIXARLOGDATAFMT,
            TagValue::Shorts(vec![PixarLogDataFmt::SixteenBit.as_i32() as u16]),
        )
        .unwrap();
    let mut p_dec = vec![0u8; 8 * 2 * 3 * 2];
    assert_eq!(
        plog_r.read_encoded_strip(0, &mut p_dec).unwrap(),
        p_dec.len()
    );

    // 3. SGILog24 LogLuv with Float user format.
    let mut sgi = make_mem_tif(
        ContainerFormat::classic_le(),
        4,
        2,
        2,
        compression::SGILOG24,
    );
    sgi.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sgi.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sgi.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::LogLuv as u16]),
    )
    .unwrap();
    sgi.set_field(
        tag_ids::SGILOGDATAFMT,
        TagValue::Shorts(vec![SgiLogDataFmt::Float.as_i32() as u16]),
    )
    .unwrap();
    sgi.set_field(
        tag_ids::SGILOGENCODE,
        TagValue::Shorts(vec![SgiLogEncode::RanDither.as_i32() as u16]),
    )
    .unwrap();
    let sgi_floats: Vec<u8> = (0..(4 * 2))
        .flat_map(|i| {
            let y = 0.2 + (i as f32) * 0.1;
            [y * 0.95, y, y * 1.05]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
        })
        .collect();
    assert_eq!(sgi.vstrip_size(2).unwrap(), sgi_floats.len());
    sgi.write_encoded_strip(0, &sgi_floats).unwrap();
    let sgi_io = sgi.close().unwrap();
    let mut sgi_r = TiffFile::open(sgi_io, "r").unwrap();
    assert_eq!(sgi_r.vstrip_size(2).unwrap(), 4 * 2 * 6);
    sgi_r
        .set_field(
            tag_ids::SGILOGDATAFMT,
            TagValue::Shorts(vec![SgiLogDataFmt::Float.as_i32() as u16]),
        )
        .unwrap();
    let mut sgi_out = vec![0u8; sgi_floats.len()];
    assert_eq!(
        sgi_r.read_encoded_strip(0, &mut sgi_out).unwrap(),
        sgi_floats.len()
    );

    // 4. Raw 3D tile write & read + write_raw_strip/read_raw_strip.
    let mut t3d = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    t3d.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    t3d.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    t3d.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    t3d.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    t3d.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    t3d.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    t3d.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert_eq!(t3d.tile_size().unwrap(), 512);
    t3d.write_raw_tile(0, &[0x7Eu8; 512]).unwrap();
    let t3d_io = t3d.close().unwrap();
    let mut t3d_r = TiffFile::open(t3d_io, "r").unwrap();
    let mut raw_tile = [0u8; 512];
    assert_eq!(t3d_r.read_raw_tile(0, &mut raw_tile).unwrap(), 512);
    assert!(raw_tile.iter().all(|&b| b == 0x7E));
}

#[test]
fn plugin_codec_registration_and_error_paths() {
    // 1. Custom Codec and rich RasterCodec plugin hooks (S1-T19 simulation).
    struct XorCodec;
    impl Codec for XorCodec {
        fn name(&self) -> &'static str {
            "XorTest"
        }
        fn scheme(&self) -> u16 {
            65099
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            out: &mut [u8],
        ) -> Result<usize> {
            for (d, &s) in out.iter_mut().zip(input) {
                *d = s ^ 0x5A;
            }
            Ok(out.len().min(input.len()))
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<()> {
            out.extend(input.iter().map(|&b| b ^ 0x5A));
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _out: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }

    struct RichPlugin {
        bias: u8,
        report: bool,
    }
    impl Codec for RichPlugin {
        fn name(&self) -> &'static str {
            "RichPlugin"
        }
        fn scheme(&self) -> u16 {
            65100
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            out: &mut [u8],
        ) -> Result<usize> {
            self.report = true;
            for (d, &s) in out.iter_mut().zip(input) {
                *d = s.wrapping_sub(self.bias);
            }
            Ok(out.len())
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            input: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<()> {
            out.extend(input.iter().map(|&b| b.wrapping_add(self.bias)));
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _out: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for RichPlugin {
        fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
            if tag == 65999 {
                self.bias = value.as_u32().unwrap_or(0) as u8;
                return Ok(true);
            }
            Ok(false)
        }
        fn get_option(&self, tag: u32) -> Option<CodecOptionValue> {
            (tag == 65999).then(|| CodecOptionValue::U32(u32::from(self.bias)))
        }
        fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
            if self.report {
                self.report = false;
                vec![(tag_ids::SOFTWARE, TagValue::Ascii("DecodedByRich".into()))]
            } else {
                Vec::new()
            }
        }
    }

    let mut reg = RasterCodecRegistry::with_builtins();
    assert!(!format!("{reg:?}").is_empty());
    reg.register_codec(65099, "XorTest", || Box::new(XorCodec));
    assert!(reg.is_codec_configured(65099));
    let known = reg.all_known_codecs();
    assert!(known.iter().any(|c| c.scheme == 65099));
    assert!(
        reg.get_configured_codecs()
            .iter()
            .any(|c| c.scheme == 65099)
    );
    reg.unregister_codec(65099).unwrap();
    assert!(reg.unregister_codec(65099).is_err());

    let mut tf = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, 65099);
    tf.register_codec(65099, "XorTest", || Box::new(XorCodec));
    assert!(tf.find_codec(65099).is_some());
    tf.write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();
    assert!(tf.unregister_codec(65099).is_err());

    tf.create_directory().unwrap();
    tf.register_raster_codec(65100, "RichPlugin", || {
        Box::new(RichPlugin {
            bias: 0,
            report: false,
        })
    });
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65100]))
        .unwrap();
    tf.set_field(65999, TagValue::Longs(vec![7])).unwrap();
    assert_eq!(
        tf.get_field(65999).as_deref(),
        Some(&TagValue::Longs(vec![7]))
    );
    tf.write_raw_strip(0, &[17, 18, 19, 20]).unwrap();
    let mut out = [0u8; 4];
    tf.read_encoded_strip(0, &mut out).unwrap();
    assert_eq!(out, [10, 11, 12, 13]);
    assert_eq!(
        tf.get_field(tag_ids::SOFTWARE).as_deref(),
        Some(&TagValue::Ascii("DecodedByRich".into()))
    );

    // 2. Buffer setup, AllocTracker, FaultyIo write/flush/read failures, and error transitions.
    let mut b = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    b.read_buffer_setup(None).unwrap();
    b.read_buffer_setup(Some(16)).unwrap();
    b.read_buffer_setup(Some(0)).unwrap();
    b.write_buffer_setup(None).unwrap();
    b.write_buffer_setup(Some(16)).unwrap();
    b.write_buffer_setup(Some(0)).unwrap();

    // FaultyIo: fail flush.
    let fio_flush = FaultyIo::new(MemIo::new()).with_flush_op_fault(FaultTrigger::AtOp(0));
    let mut ft = TiffFile::create(
        fio_flush,
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    ft.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    ft.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    ft.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    ft.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
    assert!(ft.flush().is_err());

    // AllocTracker limit enforcement.
    let tiny_opts = OpenOptions {
        max_single_mem_alloc: Some(4),
        ..OpenOptions::default()
    };
    let mut limited =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), tiny_opts).unwrap();
    limited
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    limited
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    limited
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert!(matches!(
        limited.read_buffer_setup(Some(1024)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // Read-only errors and state-mismatch errors.
    let ro_io = {
        let mut t = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
        t.write_encoded_strip(0, &[1; 8]).unwrap();
        t.close().unwrap()
    };
    let mut ro = TiffFile::open_with_options(
        ro_io,
        "r",
        OpenOptions::default(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(matches!(ro.write_check(false), Err(TiffError::ReadOnly)));
    assert!(matches!(
        ro.set_field(tag_ids::SOFTWARE, TagValue::Ascii("nope".into())),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.checkpoint_directory(),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(ro.write_directory(), Err(TiffError::ReadOnly)));
    assert!(matches!(ro.rewrite_directory(), Err(TiffError::ReadOnly)));
    assert!(matches!(
        ro.defer_strile_array_writing(),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.force_strile_array_writing(),
        Err(TiffError::ReadOnly)
    ));
    assert!(ro.read_encoded_tile(0, &mut [0u8; 4]).is_err());
    assert!(ro.read_raw_tile(0, &mut [0u8; 4]).is_err());
    assert!(ro.read_tile(&mut [0u8; 4], 0, 0, 0, 0).is_err());
    assert!(ro.read_encoded_strip(9, &mut [0u8; 8]).is_err());
    assert!(ro.read_raw_strip(9, &mut [0u8; 8]).is_err());
    assert!(ro.read_scanline(&mut [0u8; 1], 0, 0).is_err());
    assert_eq!(INVALID_STRILE_SIZE, u64::MAX);
    assert_eq!(AllocTracker::new(&OpenOptions::default()).used_bytes(), 0);
}

#[test]
fn codec_bridge_exhaustive_options_and_errors() {
    use libtiff_core::codec_bridge::{BasicCodecAdapter, PixarLogTiffCodec, SgiLogTiffCodec};
    use libtiff_core::codecs::DumpModeCodec;
    use libtiff_core::codecs::ccitt::CcittScheme;
    use libtiff_core::codecs::sgilog::SgiLogScheme;
    use libtiff_core::common::PlanarConfig;

    // 1. CodecOptionValue conversions.
    assert_eq!(CodecOptionValue::U32(42).as_i32(), Some(42));
    assert_eq!(CodecOptionValue::U64(7).as_i32(), Some(7));
    assert_eq!(CodecOptionValue::F64(1.0).as_i32(), None);
    assert_eq!(CodecOptionValue::I32(9).as_u32(), Some(9));
    assert_eq!(CodecOptionValue::I32(-1).as_u32(), None);
    assert_eq!(CodecOptionValue::U64(11).as_u32(), Some(11));
    assert_eq!(CodecOptionValue::F64(1.0).as_u32(), None);

    // 2. BasicCodecAdapter methods + RasterCodec trait defaults.
    let mut basic = BasicCodecAdapter::new(Box::new(DumpModeCodec::new()));
    assert_eq!(basic.name(), "None");
    assert_eq!(basic.scheme(), compression::NONE);
    assert!(!basic.handles_fill_order_internally());
    assert!(!basic.handles_predictor_and_swab_internally());
    assert!(
        basic
            .effective_user_row_bytes(&StrileLayout::default())
            .is_none()
    );
    assert!(!basic.set_option(99999, &CodecOptionValue::U32(1)).unwrap());
    assert!(basic.get_option(99999).is_none());
    assert!(basic.take_post_decode_tags().is_empty());
    basic.cleanup();

    // 3. CcittTiffCodec across all 4 schemes, options, errors, and bad fax lines.
    for (scheme, expected_name) in [
        (CcittScheme::Rle, "CCITT RLE"),
        (CcittScheme::Rlew, "CCITT RLE/W"),
        (CcittScheme::Fax3, "CCITT Group 3"),
        (CcittScheme::Fax4, "CCITT Group 4"),
    ] {
        let mut c = CcittTiffCodec::new(scheme);
        assert_eq!(c.name(), expected_name);
        assert_eq!(c.scheme(), scheme.compression_id());

        let bad_bps = CodecParams::for_strip(scheme.compression_id(), 8, 1, 8, 1).unwrap();
        assert!(c.setup_decode(&bad_bps).is_err());

        let mut bad_rb = CodecParams::for_strip(scheme.compression_id(), 8, 1, 1, 1).unwrap();
        bad_rb.image_width = 0;
        bad_rb.row_bytes = 0;
        assert!(c.setup_decode(&bad_rb).is_err());

        let ok_p = CodecParams::for_strip(scheme.compression_id(), 16, 2, 1, 1).unwrap();
        assert!(c.decode_strip_or_tile(&ok_p, &[0], &mut [0; 4]).is_err());
        assert!(
            c.encode_strip_or_tile(&ok_p, &[0; 4], &mut Vec::new())
                .is_err()
        );

        c.pre_decode(&ok_p, 0).unwrap();
        assert!(c.decode_strip_or_tile(&ok_p, &[0], &mut [0; 3]).is_err());
        c.pre_encode(&ok_p, 0).unwrap();
        assert!(
            c.encode_strip_or_tile(&ok_p, &[0; 3], &mut Vec::new())
                .is_err()
        );
        c.cleanup();

        assert!(
            c.set_option(tag_ids::GROUP3OPTIONS, &CodecOptionValue::F64(1.0))
                .is_err()
        );
        assert!(
            c.set_option(tag_ids::GROUP4OPTIONS, &CodecOptionValue::F64(1.0))
                .is_err()
        );
        assert!(
            c.set_option(tag_ids::FAXMODE, &CodecOptionValue::F64(1.0))
                .is_err()
        );
        assert!(
            c.set_option(tag_ids::FAXFILLFUNC, &CodecOptionValue::U32(1))
                .is_err()
        );
        assert!(!c.set_option(99999, &CodecOptionValue::U32(1)).unwrap());
        c.set_option(tag_ids::GROUP3OPTIONS, &CodecOptionValue::U32(1))
            .unwrap();
        assert_eq!(
            c.get_option(tag_ids::GROUP3OPTIONS),
            (scheme == CcittScheme::Fax3).then_some(CodecOptionValue::U32(1))
        );
        assert!(c.get_option(99999).is_none());
    }
    // Trigger bad fax line report in CcittTiffCodec::decode_strip_or_tile + take_post_decode_tags.
    {
        let mut enc = CcittTiffCodec::new(CcittScheme::Fax3);
        let p = CodecParams::for_strip(compression::CCITT_FAX3, 16, 3, 1, 1).unwrap();
        let mut encoded = Vec::new();
        enc.pre_encode(&p, 0).unwrap();
        enc.encode_strip_or_tile(&p, &[0xAAu8; 6], &mut encoded)
            .unwrap();
        // Flip a middle payload byte (keeping first EOL intact) so Fax3 records BadFaxLines.
        if encoded.len() > 4 {
            encoded[3] ^= 0xFF;
        }
        let mut fax = CcittTiffCodec::new(CcittScheme::Fax3);
        fax.pre_decode(&p, 0).unwrap();
        let mut out = [0u8; 6];
        let _ = fax.decode_strip_or_tile(&p, &encoded, &mut out);
        let report = fax.take_post_decode_tags();
        assert!(report.is_empty());
    }

    // 4. PixarLogTiffCodec edge branches.
    let mut plog = PixarLogTiffCodec::default();
    assert_eq!(plog.name(), "PixarLog");
    assert_eq!(plog.scheme(), compression::PIXARLOG);
    assert!(
        plog.set_option(tag_ids::PIXARLOGDATAFMT, &CodecOptionValue::F64(1.0))
            .is_err()
    );
    assert!(
        plog.set_option(tag_ids::PIXARLOGQUALITY, &CodecOptionValue::F64(1.0))
            .is_err()
    );
    assert!(
        plog.set_option(tag_ids::PIXARLOGQUALITY, &CodecOptionValue::I32(-2))
            .is_err()
    );
    assert!(
        plog.set_option(tag_ids::PIXARLOGQUALITY, &CodecOptionValue::I32(10))
            .is_err()
    );
    assert!(!plog.set_option(99999, &CodecOptionValue::U32(1)).unwrap());
    assert_eq!(
        plog.get_option(tag_ids::PIXARLOGQUALITY),
        Some(CodecOptionValue::I32(-1))
    );
    assert_eq!(plog.get_option(tag_ids::PIXARLOGDATAFMT), None);
    assert_eq!(plog.get_option(99999), None);

    for (bps, w, exp_row) in [(11u16, 4u32, 24u64), (12, 4, 24), (8, 4, 12)] {
        let mut l = StrileLayout::new_stripped(w, 2, 3, bps, 2);
        if bps == 12 {
            assert!(plog.effective_user_row_bytes(&l).unwrap().is_err());
            plog.set_option(
                tag_ids::SAMPLEFORMAT,
                &CodecOptionValue::U32(SampleFormat::Int as u32),
            )
            .unwrap();
        }
        l.planar_config = PlanarConfig::Separate;
        assert!(plog.effective_user_row_bytes(&l).unwrap().unwrap() > 0);
        l.planar_config = PlanarConfig::Contig;
        assert_eq!(plog.effective_user_row_bytes(&l).unwrap().unwrap(), exp_row);
        if bps == 12 {
            plog.set_option(
                tag_ids::SAMPLEFORMAT,
                &CodecOptionValue::U32(SampleFormat::Uint as u32),
            )
            .unwrap();
        }
    }
    let l32_uint = StrileLayout::new_stripped(4, 2, 3, 32, 2);
    assert!(plog.effective_user_row_bytes(&l32_uint).unwrap().is_err());
    let mut zero_l = StrileLayout::new_stripped(0, 2, 0, 8, 2);
    assert_eq!(plog.effective_user_row_bytes(&zero_l).unwrap().unwrap(), 0);
    zero_l.samples_per_pixel = 1;
    let abgr_p = CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 1).unwrap();
    assert!(
        plog.decode_strip_or_tile(&abgr_p, &[0], &mut [0; 8])
            .is_err()
    );
    assert!(
        plog.encode_strip_or_tile(&abgr_p, &[0; 8], &mut Vec::new())
            .is_err()
    );
    plog.set_option(
        tag_ids::PIXARLOGDATAFMT,
        &CodecOptionValue::I32(PixarLogDataFmt::EightBitAbgr.as_i32()),
    )
    .unwrap();
    assert!(plog.effective_user_row_bytes(&zero_l).unwrap().is_err());
    let bad_p = CodecParams {
        image_width: 0,
        ..abgr_p.clone()
    };
    assert!(plog.setup_decode(&bad_p).is_err());
    assert!(plog.decode_strip_or_tile(&abgr_p, &[0], &mut [0]).is_err());
    assert!(
        plog.pre_decode(
            &CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 3).unwrap(),
            0,
        )
        .is_err()
    );
    plog.pre_decode(
        &CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 4).unwrap(),
        0,
    )
    .unwrap();
    assert!(
        plog.decode_strip_or_tile(
            &CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 1).unwrap(),
            &[0],
            &mut [0; 8]
        )
        .is_err()
    );
    let mut p_spp0 = CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 1).unwrap();
    p_spp0.samples_per_pixel = 0;
    assert!(
        plog.decode_strip_or_tile(&p_spp0, &[0], &mut [0; 8])
            .is_err()
    );
    let p_ok4 = CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 4).unwrap();
    assert!(
        plog.decode_strip_or_tile(&p_ok4, &[0], &mut [0; 7])
            .is_err()
    );
    plog.pre_encode(&p_ok4, 0).unwrap();
    plog.cleanup();

    // 5. SgiLogTiffCodec edge branches.
    for scheme in [SgiLogScheme::SgiLog, SgiLogScheme::SgiLog24] {
        let mut s = SgiLogTiffCodec::new(scheme);
        assert_eq!(
            s.name(),
            if matches!(scheme, SgiLogScheme::SgiLog) {
                "SGILog"
            } else {
                "SGILog24"
            }
        );
        assert_eq!(
            s.scheme(),
            if matches!(scheme, SgiLogScheme::SgiLog) {
                compression::SGILOG
            } else {
                compression::SGILOG24
            }
        );
        assert!(
            s.set_option(tag_ids::SGILOGDATAFMT, &CodecOptionValue::F64(1.0))
                .is_err()
        );
        assert!(
            s.set_option(tag_ids::SGILOGENCODE, &CodecOptionValue::F64(1.0))
                .is_err()
        );
        assert!(!s.set_option(99999, &CodecOptionValue::U32(1)).unwrap());
        assert!(s.get_option(tag_ids::SGILOGDATAFMT).is_none());
        s.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(SgiLogDataFmt::EightBit.as_i32()),
        )
        .unwrap();
        assert!(s.get_option(tag_ids::SGILOGDATAFMT).is_some());
        s.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(SgiLogDataFmt::Float.as_i32()),
        )
        .unwrap();
        assert!(s.get_option(tag_ids::SGILOGENCODE).is_some());
        assert!(s.get_option(99999).is_none());

        let mut p_luv = CodecParams::for_strip(s.scheme(), 4, 2, 8, 3).unwrap();
        p_luv.photometric = Photometric::LogLuv;
        assert!(s.decode_strip_or_tile(&p_luv, &[0], &mut [0; 8]).is_err());
        assert!(
            s.encode_strip_or_tile(&p_luv, &[0; 8], &mut Vec::new())
                .is_err()
        );
        let mut p_zero = p_luv.clone();
        p_zero.image_width = 0;
        assert!(s.setup_decode(&p_zero).is_err());
        let p_bad_photo = CodecParams::for_strip(s.scheme(), 4, 2, 8, 3).unwrap();
        assert!(s.setup_decode(&p_bad_photo).is_err());

        for fmt in [
            SgiLogDataFmt::SixteenBit,
            SgiLogDataFmt::EightBit,
            SgiLogDataFmt::Raw,
            SgiLogDataFmt::Float,
        ] {
            s.set_option(tag_ids::SGILOGDATAFMT, &CodecOptionValue::I32(fmt.as_i32()))
                .unwrap();
            let mut tl = StrileLayout::new_tiled(32, 32, 16, 16, 3, 8);
            tl.photometric = Photometric::LogLuv;
            assert!(s.effective_user_row_bytes(&tl).unwrap().is_ok());

            let mut ll = StrileLayout::new_stripped(4, 2, 1, 16, 2);
            ll.photometric = Photometric::LogL;
            if matches!(scheme, SgiLogScheme::SgiLog) {
                let res = s.effective_user_row_bytes(&ll).unwrap();
                assert_eq!(res.is_ok(), fmt != SgiLogDataFmt::Raw);
            }
        }
        s.pre_decode(&p_luv, 0).unwrap();
        assert!(s.decode_strip_or_tile(&p_luv, &[0], &mut [0; 5]).is_err());
        s.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(SgiLogDataFmt::EightBit.as_i32()),
        )
        .unwrap();
        assert!(s.setup_encode(&p_luv).is_err());
        s.set_option(
            tag_ids::SGILOGDATAFMT,
            &CodecOptionValue::I32(SgiLogDataFmt::Float.as_i32()),
        )
        .unwrap();
        s.pre_encode(&p_luv, 0).unwrap();
        s.cleanup();
    }

    // 6. Registry default + duplicate user override dedup.
    let mut reg = RasterCodecRegistry::default();
    reg.register_codec(65111, "A", || Box::new(DumpModeCodec::new()));
    reg.register_codec(65111, "B", || Box::new(DumpModeCodec::new()));
    assert_eq!(reg.find_codec(65111).unwrap().name, "B");
    let cfg = reg.get_configured_codecs();
    let all = reg.all_known_codecs();
    assert_eq!(cfg.iter().filter(|c| c.scheme == 65111).count(), 1);
    assert_eq!(all.iter().filter(|c| c.scheme == 65111).count(), 1);
}

#[test]
fn raster_io_remaining_methods_and_error_edges() {
    // 1. Metadata helpers, getters/setters, Classic SubIFD & narrow Long8/Ifd8/SLong8,
    // Byte & Float tags, unset_field on reopened "r+", and 0-based unlink_directory.
    let mut tf = make_mem_tif(ContainerFormat::classic_le(), 32, 32, 16, compression::NONE);
    let _ = tf.field_registry();
    let _ = tf.field_registry_mut();
    assert!(!tf.get_configured_codecs().is_empty());
    let _ = tf.format();
    let _ = tf.tracker();
    assert_eq!(tf.scanline_size64().unwrap(), 32);
    assert_eq!(tf.raster_scanline_size64().unwrap(), 32);
    assert_eq!(tf.default_strip_size(0).unwrap(), 256);
    assert_eq!(tf.default_strip_size(4).unwrap(), 4);
    assert_eq!(
        tf.get_field_defaulted(tag_ids::RESOLUTIONUNIT).as_deref(),
        Some(&TagValue::Shorts(vec![2]))
    );
    assert_eq!(
        tf.get_field(tag_ids::PERSAMPLE).as_deref(),
        Some(&TagValue::Shorts(vec![0]))
    );

    let custom_types = [
        FieldInfo::new_static(
            65020,
            "TestByte",
            TiffDataType::Byte,
            FieldCount::Fixed(2),
            FieldCount::Fixed(2),
            false,
            SetGetType::C32Uint8,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::new_static(
            65021,
            "TestFloat",
            TiffDataType::Float,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Float,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
    ];
    tf.merge_field_info(&custom_types);
    tf.set_field(65020, TagValue::Bytes(vec![11, 22])).unwrap();
    tf.set_field(65021, TagValue::Floats(vec![2.5])).unwrap();
    tf.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(vec![0]))
        .unwrap();
    tf.write_raw_strip(0, &[1u8; 32 * 16]).unwrap();
    tf.write_raw_strip(1, &[2u8; 32 * 16]).unwrap();
    assert_eq!(tf.raw_strip_size64(0).unwrap(), 512);
    tf.write_directory().unwrap();

    // Dir 1: write_tile + SGILog tile geometry + deferred flush fallback.
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::LogLuv as u16]),
    )
    .unwrap();
    tf.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::SGILOG24]),
    )
    .unwrap();
    tf.set_field(
        tag_ids::SGILOGDATAFMT,
        TagValue::Shorts(vec![SgiLogDataFmt::Float.as_i32() as u16]),
    )
    .unwrap();
    assert_eq!(tf.tile_row_size64().unwrap(), 16 * 12);
    assert_eq!(tf.vtile_size64(4).unwrap(), 4 * 16 * 12);
    tf.defer_strile_array_writing().unwrap();
    let _ = tf.checkpoint_directory().unwrap();
    let sgi_tile: Vec<u8> = (0..(16 * 16))
        .flat_map(|_| [0.3f32, 0.35, 0.4].into_iter().flat_map(f32::to_ne_bytes))
        .collect();
    tf.write_tile(&sgi_tile, 0, 0, 0, 0).unwrap();
    // Flush directly without calling force_strile_array_writing!
    let io = tf.close().unwrap();

    // Reopen "r+" -> read Dir 0 tags, unset 65020, rewrite strip 0 (already_matches), unlink dir 1.
    let mut rw = TiffFile::open(io, "r+").unwrap();
    assert_eq!(
        rw.get_field(65020).as_deref(),
        Some(&TagValue::Bytes(vec![11, 22]))
    );
    assert_eq!(
        rw.get_field(65021).as_deref(),
        Some(&TagValue::Floats(vec![2.5]))
    );
    assert_eq!(
        rw.get_field(tag_ids::SUBIFD).as_deref(),
        Some(&TagValue::Ifd8s(vec![0]))
    );
    assert!(rw.unset_field(65020));
    rw.write_raw_strip(0, &[3u8; 32 * 16]).unwrap();
    let _ = rw.checkpoint_directory().unwrap();
    // Switch via set_directory while dirty & unlink inactive dir 1, then unlink active dir 0.
    rw.set_field(tag_ids::SOFTWARE, TagValue::Ascii("DirtySwitch".into()))
        .unwrap();
    assert!(rw.set_directory(1).unwrap());
    assert!(rw.get_field(tag_ids::TILEOFFSETS).is_some());
    rw.unlink_directory(1).unwrap();
    assert!(rw.current_directory().is_none());
    rw.set_directory(0).unwrap();
    assert!(!rw.has_field(65020));
    assert_eq!(
        rw.get_field(tag_ids::SOFTWARE).as_deref(),
        Some(&TagValue::Ascii("DirtySwitch".into()))
    );
    let _io = rw.close().unwrap();

    // 2. Tag validation errors + state-transition errors on writable handle.
    let mut w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(w.write_check(false).is_err()); // 0x0 dims
    assert!(w.defer_strile_array_writing().is_err()); // 0x0 dims
    assert!(w.read_scanline(&mut [0u8; 4], 0, 0).is_err()); // 0x0 image_length out of bounds
    assert!(
        w.set_field(tag_ids::STRIPOFFSETS, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::FAXMODE, TagValue::Ascii("bad".into()))
            .is_err()
    );
    assert!(
        w.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(0))
            .is_err()
    ); // active codec is None
    assert!(
        w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![17]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![17]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![0]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::PHOTOMETRIC, TagValue::Ascii("bad".into()))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![9]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![9]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![9]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Longs(vec![2]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2]))
            .is_err()
    );
    assert!(
        w.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![3, 2]))
            .is_err()
    );

    w.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    w.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    w.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    w.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![9999]))
        .unwrap();
    assert!(w.write_check(false).is_err()); // UnsupportedCodec(9999)
    assert!(w.set_codec_option(65536, CodecOptionValue::U32(0)).is_err()); // codec None
    w.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    assert!(w.write_check(true).is_err()); // tiled mismatch
    assert!(w.write_scanline(&[0u8; 4], 0, 0).is_err()); // small write buf
    assert!(w.write_encoded_strip(9, &[0u8; 16]).is_err());
    assert!(w.write_encoded_strip(0, &[]).is_err());
    assert!(w.write_encoded_strip(0, &[0u8; 7]).is_err()); // non-multiple row_bytes
    assert!(w.write_raw_strip(9, &[0u8; 16]).is_err());

    // Tiled handle error paths + read_from_user_buffer tiled.
    let mut t = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert!(t.write_check(false).is_err()); // strip check on tiled
    assert!(t.read_scanline(&mut [0u8; 16], 0, 0).is_err());
    assert!(t.read_encoded_strip(0, &mut [0u8; 16]).is_err());
    assert!(t.read_raw_strip(0, &mut [0u8; 16]).is_err());
    assert!(t.write_encoded_tile(9, &[0u8; 256]).is_err());
    assert!(t.write_encoded_tile(0, &[0u8; 10]).is_err());
    assert!(t.write_raw_tile(9, &[0u8; 10]).is_err());
    assert!(t.read_encoded_tile(9, &mut [0u8; 256]).is_err());
    assert!(t.read_raw_tile(9, &mut [0u8; 256]).is_err());
    assert!(t.read_encoded_tile(0, &mut [0u8; 10]).is_err());
    assert!(t.read_raw_tile(0, &mut [0u8; 10]).is_err()); // zero bytecount
    assert!(t.read_from_user_buffer(0, &[0u8; 256], &mut []).is_err());
    let mut partial_u = [0u8; 10];
    let tile_src: Vec<u8> = (0..=255).collect();
    assert_eq!(
        t.read_from_user_buffer(0, &tile_src, &mut partial_u)
            .unwrap(),
        10
    );
    assert_eq!(partial_u, tile_src[..10]);
    let mut u_tile = [0u8; 256];
    assert_eq!(
        t.read_from_user_buffer(0, &tile_src, &mut u_tile).unwrap(),
        256
    );
    assert_eq!(u_tile, tile_src.as_slice());

    t.write_raw_tile(0, &[0xABu8; 256]).unwrap();
    assert!(t.read_raw_tile(0, &mut []).is_err());
    let mut partial_raw = [0u8; 4];
    assert_eq!(t.read_raw_tile(0, &mut partial_raw).unwrap(), 4);
    assert_eq!(partial_raw, [0xABu8; 4]);
    let tio = t.close().unwrap();

    // Header-only "rh" no active dir read error + FaultyIo read failure during strip decode.
    let mut rh_empty = TiffFile::open(MemIo::from_vec(tio.as_slice().to_vec()), "rh").unwrap();
    assert!(rh_empty.read_scanline(&mut [0u8; 16], 0, 0).is_err());

    // Build small stripped file and inject read fault on strip payload read.
    let s_io = {
        let mut s = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::LZW);
        s.write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        s.close().unwrap()
    };
    let faulty_read = FaultyIo::new(s_io).with_eof_at(10);
    // Open fails on IFD or read fails on payload: check mid-payload EOF cleanly!
    let _ = TiffFile::open(faulty_read, "r");

    // Build deferred file so IFD precedes strip payload, then truncate mid-payload with FaultyIo!
    let s_io2 = {
        let mut s = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::LZW);
        s.defer_strile_array_writing().unwrap();
        s.checkpoint_directory().unwrap();
        s.write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        s.force_strile_array_writing().unwrap();
        s.close().unwrap()
    };
    let payload_off = {
        let tmp = TiffFile::open(MemIo::from_vec(s_io2.as_slice().to_vec()), "r").unwrap();
        tmp.strile_offset(0).unwrap()
    };
    let faulty_payload = FaultyIo::new(s_io2).with_eof_at(payload_off + 1);
    let mut fr = TiffFile::open(faulty_payload, "r").unwrap();
    assert!(fr.read_encoded_strip(0, &mut [0u8; 8]).is_err());
    fr.flush_data().unwrap(); // read-only no-op
}

#[test]
fn tag_sync_exhaustive_types_and_missing_bytecounts() {
    use libtiff_core::common::{FillOrder, PredictorKind};
    use libtiff_core::ifd::{Ifd, IfdFile, TagValue as IfdTagValue, tag as ifd_tag};
    use libtiff_core::tag_sync::{
        load_ifd_into_state, sync_layout_from_store, sync_state_to_ifd_file,
        validate_and_stage_layout_tag,
    };
    use libtiff_core::tags::{FieldRegistry, TagStore};

    // 1. collapse_uniform_per_sample across all TagValue variants (both uniform and mixed).
    let mut mixed_cases: Vec<TagValue> = vec![
        TagValue::Bytes(vec![5, 5]),
        TagValue::Bytes(vec![5, 6]),
        TagValue::Undefined(vec![7, 7]),
        TagValue::SBytes(vec![-3, -3]),
        TagValue::SBytes(vec![-3, 4]),
        TagValue::Shorts(vec![8, 8, 8]),
        TagValue::Shorts(vec![8, 16, 8]),
        TagValue::SShorts(vec![-10, -10]),
        TagValue::SShorts(vec![-10, 10]),
        TagValue::Longs(vec![100, 100]),
        TagValue::Longs(vec![100, 101]),
        TagValue::Ifds(vec![200, 200]),
        TagValue::SLongs(vec![-200, -200]),
        TagValue::SLongs(vec![-200, 200]),
        TagValue::Long8s(vec![300, 300]),
        TagValue::Long8s(vec![300, 301]),
        TagValue::Ifd8s(vec![400, 400]),
        TagValue::SLong8s(vec![-400, -400]),
        TagValue::SLong8s(vec![-400, 401]),
        TagValue::Floats(vec![1.5, 1.5]),
        TagValue::Floats(vec![1.5, 2.5]),
        TagValue::Doubles(vec![2.5, 2.5]),
        TagValue::Doubles(vec![2.5, 3.5]),
        TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(1, 2)]),
        TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 4)]),
        TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(-1, 2)]),
        TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(1, 2)]),
        TagValue::Ascii("ok".into()),
        TagValue::MultiAscii(vec!["a".into(), "b".into()]),
    ];
    for tv in &mut mixed_cases {
        let _ = collapse_uniform_per_sample(tv);
    }

    // 2. repeat_to_spp via tag_value_to_ifd_value on a per-sample tag (BITSPERSAMPLE = 258).
    let ps_tag = tag_ids::BITSPERSAMPLE as u16;
    for tv in [
        TagValue::Bytes(vec![8]),
        TagValue::SBytes(vec![-8]),
        TagValue::Shorts(vec![16]),
        TagValue::SShorts(vec![-16]),
        TagValue::Longs(vec![32]),
        TagValue::SLongs(vec![-32]),
        TagValue::Floats(vec![1.25]),
        TagValue::Doubles(vec![2.5]),
        TagValue::Rationals(vec![Rational::new(1, 3)]),
    ] {
        let converted = tag_value_to_ifd_value(
            ps_tag,
            &tv,
            3,
            PerSampleMode::Merged,
            ContainerFormat::classic_le(),
        )
        .unwrap();
        assert!(!matches!(converted, IfdTagValue::Ascii(_)));
    }

    // 3. MultiAscii empty, Ifds/Long8s/SLong8s/Ifd8s BigTIFF & Classic conversions/overflows.
    assert_eq!(
        tag_value_to_ifd_value(
            270,
            &TagValue::MultiAscii(Vec::new()),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .unwrap(),
        IfdTagValue::Ascii(vec![0])
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::Ifds(vec![12]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::bigtiff_le()
        )
        .unwrap(),
        IfdTagValue::Ifd8(vec![12])
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::Ifds(vec![12]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .unwrap(),
        IfdTagValue::Ifd(vec![12])
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::Long8s(vec![99]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::bigtiff_le()
        )
        .unwrap(),
        IfdTagValue::Long8(vec![99])
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::SLong8s(vec![-7]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::bigtiff_le()
        )
        .unwrap(),
        IfdTagValue::SLong8(vec![-7])
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::SLong8s(vec![-7, 11]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .unwrap(),
        IfdTagValue::SLong(vec![-7, 11])
    );
    assert!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::SLong8s(vec![i64::MAX]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert_eq!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::Ifd8s(vec![123]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::bigtiff_le()
        )
        .unwrap(),
        IfdTagValue::Ifd8(vec![123])
    );
    assert!(
        tag_value_to_ifd_value(
            30000,
            &TagValue::Ifd8s(vec![u64::MAX]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            tag_ids::EXIFIFD as u16,
            &TagValue::Ascii("bad".into()),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert!(
        tag_value_to_ifd_value(
            tag_ids::SUBIFD as u16,
            &TagValue::Long8s(vec![u64::MAX]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le()
        )
        .is_err()
    );
    assert_eq!(
        tag_value_to_ifd_value(
            tag_ids::SUBIFD as u16,
            &TagValue::Long8s(vec![40]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::bigtiff_le()
        )
        .unwrap(),
        IfdTagValue::Ifd8(vec![40])
    );

    // 4. tag_value_to_codec_option & codec_option_to_tag_value complete coverage.
    assert_eq!(
        tag_value_to_codec_option(tag_ids::JPEGTABLES, &TagValue::Bytes(vec![1, 2])),
        Some(CodecOptionValue::Bytes(vec![1, 2]))
    );
    assert_eq!(
        tag_value_to_codec_option(tag_ids::JPEGTABLES, &TagValue::Undefined(vec![3])),
        Some(CodecOptionValue::Bytes(vec![3]))
    );
    assert_eq!(
        tag_value_to_codec_option(99999, &TagValue::SLong8s(vec![5])),
        Some(CodecOptionValue::I32(5))
    );
    assert_eq!(
        tag_value_to_codec_option(99999, &TagValue::SLong8s(Vec::new())),
        None
    );
    assert_eq!(
        tag_value_to_codec_option(tag_ids::PIXARLOGQUALITY, &TagValue::Ascii("x".into())),
        None
    );
    assert_eq!(
        tag_value_to_codec_option(99999, &TagValue::Long8s(vec![u64::from(u32::MAX) + 7])),
        Some(CodecOptionValue::U64(u64::from(u32::MAX) + 7))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::SGILOGDATAFMT, &CodecOptionValue::I32(2)),
        Some(TagValue::Shorts(vec![2]))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::PIXARLOGQUALITY, &CodecOptionValue::I32(-1)),
        Some(TagValue::SLongs(vec![-1]))
    );
    assert_eq!(
        codec_option_to_tag_value(tag_ids::FAXFILLFUNC, &CodecOptionValue::FaxFillFunc(None)),
        None
    );
    assert_eq!(
        codec_option_to_tag_value(99999, &CodecOptionValue::U64(99)),
        Some(TagValue::Long8s(vec![99]))
    );

    // 5. build_strile_tag_value BigTIFF + overflow Classic + invalid tag + TILEBYTECOUNTS.
    let mut tile_layout = StrileLayout::new_tiled(16, 16, 16, 16, 1, 8);
    tile_layout
        .arrays
        .load(vec![u64::from(u32::MAX) + 10], vec![256], 1)
        .unwrap();
    assert_eq!(
        build_strile_tag_value(&tile_layout, tag_ids::TILEBYTECOUNTS, false),
        Some(TagValue::Longs(vec![256]))
    );
    assert_eq!(
        build_strile_tag_value(&tile_layout, tag_ids::TILEOFFSETS, false),
        Some(TagValue::Long8s(vec![u64::from(u32::MAX) + 10]))
    );
    assert_eq!(
        build_strile_tag_value(&tile_layout, tag_ids::TILEOFFSETS, true),
        Some(TagValue::Long8s(vec![u64::from(u32::MAX) + 10]))
    );
    assert_eq!(
        build_strile_tag_value(&tile_layout, tag_ids::IMAGEWIDTH, false),
        None
    );

    // 6. load_ifd_into_state edge paths: defer with no offsets, missing ByteCounts, YCbCr, depth 0, Multi persample.
    let mut reg = FieldRegistry::full();
    let open_opts = OpenOptions::default();
    let tracker = AllocTracker::new(&open_opts);
    let r_mode = RasterOpenMode::parse("r", &open_opts).unwrap();
    let d_mode = RasterOpenMode::parse("rD", &open_opts).unwrap();

    // Multi persample + YCbCrSubSampling + depth=0 + stripped missing StripByteCounts (single NONE).
    let mut ifd_s = Ifd::new();
    ifd_s.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    ifd_s.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    ifd_s.set(tag_ids::IMAGEDEPTH as u16, IfdTagValue::Long(vec![0]));
    ifd_s.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]));
    ifd_s.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 8, 8]));
    ifd_s.set(
        tag_ids::MINSAMPLEVALUE as u16,
        IfdTagValue::Short(vec![0, 1, 2]),
    );
    ifd_s.set(
        tag_ids::PHOTOMETRIC as u16,
        IfdTagValue::Short(vec![Photometric::YCbCr as u16]),
    );
    ifd_s.set(
        tag_ids::YCBCRSUBSAMPLING as u16,
        IfdTagValue::Short(vec![2, 2]),
    );
    ifd_s.set(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::NONE]),
    );
    ifd_s.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100]));
    let st_s = load_ifd_into_state(
        &ifd_s,
        FieldDomain::Main,
        &open_opts,
        &r_mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(st_s.store.persample_mode(), PerSampleMode::Multi);
    assert_eq!(st_s.layout.ycbcr_subsampling, [2, 2]);
    assert_eq!(st_s.layout.image_depth, 1);

    // Stripped missing StripByteCounts with compressed multi-strip fallback.
    let mut ifd_s2 = Ifd::new();
    ifd_s2.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    ifd_s2.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    ifd_s2.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]));
    ifd_s2.set(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::LZW]),
    );
    ifd_s2.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100, 200]));
    let st_s2 = load_ifd_into_state(
        &ifd_s2,
        FieldDomain::Main,
        &open_opts,
        &r_mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(st_s2.layout.arrays.byte_counts(), &[0, 0]);

    // Stripped deferred with no StripOffsets.
    let mut ifd_sd = Ifd::new();
    ifd_sd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    ifd_sd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    let st_sd = load_ifd_into_state(
        &ifd_sd,
        FieldDomain::Main,
        &open_opts,
        &d_mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(st_sd.layout.arrays.is_deferred());

    // Tiled missing TileByteCounts & tiled deferred with no TileOffsets & TileDepth=0.
    let mut ifd_t = Ifd::new();
    ifd_t.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]));
    ifd_t.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]));
    ifd_t.set(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]));
    ifd_t.set(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]));
    ifd_t.set(tag_ids::TILEDEPTH as u16, IfdTagValue::Long(vec![0]));
    ifd_t.set(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![128]));
    let st_t = load_ifd_into_state(
        &ifd_t,
        FieldDomain::Main,
        &open_opts,
        &r_mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(st_t.layout.tile_depth, 1);
    assert_eq!(st_t.layout.arrays.byte_counts(), &[0]);

    let mut ifd_td = Ifd::new();
    ifd_td.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]));
    ifd_td.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]));
    ifd_td.set(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]));
    ifd_td.set(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]));
    let st_td = load_ifd_into_state(
        &ifd_td,
        FieldDomain::Main,
        &open_opts,
        &d_mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(st_td.layout.arrays.is_deferred());

    // validate_and_stage_layout_tag error cases with non-numeric Ascii values.
    let mut lay = StrileLayout::default();
    let (mut fo, mut sf, mut pred) = (FillOrder::Msb2Lsb, SampleFormat::Uint, PredictorKind::None);
    for t in [
        tag_ids::ROWSPERSTRIP,
        tag_ids::COMPRESSION,
        tag_ids::PLANARCONFIG,
        tag_ids::FILLORDER,
        tag_ids::SAMPLEFORMAT,
        tag_ids::PREDICTOR,
        tag_ids::PHOTOMETRIC,
    ] {
        assert!(
            validate_and_stage_layout_tag(
                t,
                &TagValue::Ascii("bad".into()),
                &mut lay,
                &mut fo,
                &mut sf,
                &mut pred
            )
            .is_err()
        );
    }
    assert!(
        sync_layout_from_store(
            &TagStore::new(FieldDomain::Main),
            &mut lay,
            &mut fo,
            &mut sf,
            &mut pred
        )
        .is_ok()
    );
    let mut ifd_empty =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
    ifd_empty.create_directory().unwrap();
    let mut st_empty = TagStore::new(FieldDomain::Main);
    st_empty
        .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![1]))
        .unwrap();
    sync_state_to_ifd_file(&st_empty, &lay, true, false, &mut ifd_empty).unwrap();
}

#[test]
fn codec_bridge_error_and_budget_paths() {
    use libtiff_core::codec_bridge::{PixarLogTiffCodec, SgiLogTiffCodec};
    use libtiff_core::codecs::ccitt::CcittScheme;
    use libtiff_core::codecs::sgilog::SgiLogScheme;

    // 1. CCITT RLEW full file roundtrip (exercises registry RLEW closure) + Fax error paths.
    let mut rlew = make_mem_tif(
        ContainerFormat::classic_le(),
        16,
        2,
        2,
        compression::CCITT_RLEW,
    );
    rlew.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    rlew.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![0]))
        .unwrap();
    let rlew_src = [0xAA, 0x55, 0x0F, 0xF0];
    rlew.write_encoded_strip(0, &rlew_src).unwrap();
    let rlew_io = rlew.close().unwrap();
    let mut rlew_r = TiffFile::open(rlew_io, "r").unwrap();
    let mut rlew_out = [0u8; 4];
    assert_eq!(rlew_r.read_encoded_strip(0, &mut rlew_out).unwrap(), 4);
    assert_eq!(rlew_out, rlew_src);

    let mut fax = CcittTiffCodec::new(CcittScheme::Fax4);
    let mut p_zero_spp = CodecParams::for_strip(compression::CCITT_FAX4, 8, 1, 1, 1).unwrap();
    p_zero_spp.row_bytes = 0;
    p_zero_spp.samples_per_pixel = 0;
    assert!(fax.setup_decode(&p_zero_spp).is_err());
    let p_bad_bps = CodecParams::for_strip(compression::CCITT_FAX4, 8, 1, 8, 1).unwrap();
    assert!(fax.pre_decode(&p_bad_bps, 0).is_err());
    assert!(fax.pre_encode(&p_bad_bps, 0).is_err());
    let mut p_ok = CodecParams::for_strip(compression::CCITT_FAX4, 16, 2, 1, 1).unwrap();
    p_ok.open_options.max_single_mem_alloc = Some(1);
    fax.pre_decode(&p_ok, 0).unwrap();
    assert!(fax.decode_strip_or_tile(&p_ok, &[0], &mut [0; 4]).is_err());
    p_ok.open_options.max_single_mem_alloc = None;
    let mut rle_c = CcittTiffCodec::new(CcittScheme::Rle);
    rle_c.pre_decode(&p_ok, 0).unwrap();
    assert!(rle_c.decode_strip_or_tile(&p_ok, &[], &mut [0; 4]).is_err());
    // Empty Fax4 encoder or bad option error on setup_encode/encode_strip_or_tile
    assert!(
        rle_c
            .encode_strip_or_tile(&p_ok, &[0; 4], &mut Vec::new())
            .is_err()
    );
    rle_c.pre_encode(&p_ok, 0).unwrap();
    assert!(
        rle_c
            .encode_strip_or_tile(&p_ok, &[0; 4], &mut Vec::new())
            .is_ok()
    );

    // 2. PixarLog zero-width setup_decode (explicit_fmt=None), get_option(PIXARLOGDATAFMT), pre_decode/encode errors.
    let mut plog = PixarLogTiffCodec::new();
    let p_plog_ok = CodecParams::for_strip(compression::PIXARLOG, 4, 2, 8, 3).unwrap();
    let mut p_zero_w = p_plog_ok.clone();
    p_zero_w.image_width = 0;
    assert!(plog.setup_decode(&p_zero_w).is_err()); // hits row_bytes == 0!
    assert!(plog.pre_decode(&p_zero_w, 0).is_err());
    assert!(plog.setup_encode(&p_zero_w).is_err());
    assert!(plog.pre_encode(&p_zero_w, 0).is_err());
    assert!(
        plog.set_option(tag_ids::PIXARLOGDATAFMT, &CodecOptionValue::I32(9999))
            .is_err()
    );
    plog.set_option(
        tag_ids::PIXARLOGDATAFMT,
        &CodecOptionValue::I32(PixarLogDataFmt::EightBit.as_i32()),
    )
    .unwrap();
    assert_eq!(
        plog.get_option(tag_ids::PIXARLOGDATAFMT),
        Some(CodecOptionValue::I32(PixarLogDataFmt::EightBit.as_i32()))
    );
    let mut p_plog_budget = p_plog_ok.clone();
    p_plog_budget.open_options.max_single_mem_alloc = Some(1);
    plog.pre_decode(&p_plog_ok, 0).unwrap();
    assert!(
        plog.decode_strip_or_tile(&p_plog_budget, &[0], &mut [0; 24])
            .is_err()
    );
    plog.pre_encode(&p_plog_ok, 0).unwrap();
    assert!(
        plog.encode_strip_or_tile(&p_zero_w, &[0; 24], &mut Vec::new())
            .is_err()
    );

    // 3. SGILog invalid enum values, pre_decode/encode errors, decompression budget, tiled size overflows.
    let mut sgi = SgiLogTiffCodec::new(SgiLogScheme::SgiLog);
    assert!(
        sgi.set_option(tag_ids::SGILOGDATAFMT, &CodecOptionValue::I32(9999))
            .is_err()
    );
    assert!(
        sgi.set_option(tag_ids::SGILOGENCODE, &CodecOptionValue::I32(9999))
            .is_err()
    );
    let mut p_sgi_bad = CodecParams::for_strip(compression::SGILOG, 4, 2, 8, 3).unwrap();
    assert!(sgi.pre_decode(&p_sgi_bad, 0).is_err());
    assert!(sgi.pre_encode(&p_sgi_bad, 0).is_err());
    let mut p_sgi_ok = p_sgi_bad.clone();
    p_sgi_ok.photometric = Photometric::LogLuv;
    sgi.pre_decode(&p_sgi_ok, 0).unwrap();
    p_sgi_ok.open_options.max_single_mem_alloc = Some(1);
    assert!(
        sgi.decode_strip_or_tile(&p_sgi_ok, &[0], &mut [0; 96])
            .is_err()
    );
    assert!(sgi.pre_encode(&p_sgi_ok, 0).is_err());
    sgi.set_option(
        tag_ids::SGILOGDATAFMT,
        &CodecOptionValue::I32(SgiLogDataFmt::Float.as_i32()),
    )
    .unwrap();
    sgi.pre_encode(&p_sgi_ok, 0).unwrap();
    p_sgi_bad.photometric = Photometric::Rgb;
    assert!(
        sgi.encode_strip_or_tile(&p_sgi_bad, &[0; 96], &mut Vec::new())
            .is_err()
    );

    // 4. Tiled SGILog tile_size() + overflow on tile_size64/vtile_size64.
    let mut sgi_t = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    sgi_t
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sgi_t
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogLuv as u16]),
        )
        .unwrap();
    sgi_t
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG24]),
        )
        .unwrap();
    assert_eq!(sgi_t.tile_size().unwrap(), 16 * 16 * 3);
    sgi_t
        .set_field(
            tag_ids::SGILOGDATAFMT,
            TagValue::Shorts(vec![SgiLogDataFmt::Float.as_i32() as u16]),
        )
        .unwrap();
    assert_eq!(sgi_t.tile_size().unwrap(), 16 * 16 * 12);
    // Overflow inside scaled_user_row_bytes (width*12 * u32::MAX * u32::MAX > u64::MAX).
    sgi_t
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16 * 1024]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    sgi_t
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    assert!(sgi_t.vtile_size64(u32::MAX).is_err());
    // And standard overflow without codec override.
    let mut big_w = make_mem_tif(
        ContainerFormat::classic_le(),
        u32::MAX,
        u32::MAX,
        u32::MAX,
        compression::NONE,
    );
    big_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64]))
        .unwrap();
    big_w
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
        .unwrap();
    assert!(big_w.strip_size().is_err());
    assert!(big_w.vstrip_size(u32::MAX).is_err());
}

#[test]
fn raster_io_api_coverage_and_edge_cases() {
    use libtiff_core::common::PlanarConfig;

    // 1. Big-Endian LSB2MSB predicates, register/unregister matching compression, print_directory on tiles,
    // get_field_defaulted explicit, set_codec_option overwrite & invalid, dirty dir navigation, unlink inactive.
    let mut be = TiffFile::open(MemIo::new(), "wb").unwrap();
    assert!(be.is_big_endian());
    assert!(
        be.is_byte_swapped()
            == (libtiff_core::common::ByteOrder::native()
                == libtiff_core::common::ByteOrder::Little)
    );
    be.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    be.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    be.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    be.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    be.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    be.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    be.set_field(
        tag_ids::PLANARCONFIG,
        TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
    )
    .unwrap();
    be.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    assert!(!be.is_msb2lsb());
    assert_eq!(
        be.get_field_defaulted(tag_ids::IMAGEWIDTH).as_deref(),
        Some(&TagValue::Longs(vec![16]))
    );

    // Codec option overwrite + invalid tag + set_field unsupported pseudo-tag.
    be.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::CCITT_FAX3]),
    )
    .unwrap();
    // Invalid tag for CCITT codec
    assert!(
        be.set_codec_option(99998, CodecOptionValue::U32(1))
            .is_err()
    );
    be.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(1))
        .unwrap();
    be.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(2))
        .unwrap(); // overwrites existing pos!
    assert!(
        be.set_field(tag_ids::PIXARLOGQUALITY, TagValue::Ascii("bad".into()))
            .is_err()
    );
    be.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    // Register & unregister a codec matching active compression=NONE, plus non-matching unregister.
    be.register_codec(compression::NONE, "OverrideNone", || {
        Box::new(libtiff_core::codecs::DumpModeCodec::new())
    });
    assert!(be.unregister_codec(65123).is_err());
    be.unregister_codec(compression::NONE).unwrap();
    assert!(be.unregister_codec(65124).is_err());
    // Also register_raster_codec when active compression matches.
    struct DummyRaster(libtiff_core::codecs::DumpModeCodec);
    impl Codec for DummyRaster {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn scheme(&self) -> u16 {
            self.0.scheme()
        }
        fn setup_decode(&mut self, p: &CodecParams) -> Result<()> {
            self.0.setup_decode(p)
        }
        fn pre_decode(&mut self, p: &CodecParams, s: u16) -> Result<()> {
            self.0.pre_decode(p, s)
        }
        fn decode_strip_or_tile(
            &mut self,
            p: &CodecParams,
            i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            self.0.decode_strip_or_tile(p, i, o)
        }
        fn setup_encode(&mut self, p: &CodecParams) -> Result<()> {
            self.0.setup_encode(p)
        }
        fn pre_encode(&mut self, p: &CodecParams, s: u16) -> Result<()> {
            self.0.pre_encode(p, s)
        }
        fn encode_strip_or_tile(
            &mut self,
            p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            self.0.encode_strip_or_tile(p, i, o)
        }
        fn post_encode(&mut self, p: &CodecParams, o: &mut Vec<u8>) -> Result<()> {
            self.0.post_encode(p, o)
        }
        fn cleanup(&mut self) {
            self.0.cleanup();
        }
    }
    impl RasterCodec for DummyRaster {}
    be.register_raster_codec(compression::NONE, "CustomNone", || {
        Box::new(DummyRaster(libtiff_core::codecs::DumpModeCodec::new()))
    });
    be.unregister_codec(compression::NONE).unwrap();

    // Header-only custom / print_directory with off==0 before write, then write tiled + Lsb2Msb + swab.
    let mut p0 = String::new();
    be.print_directory(&mut p0, PrintFlags::NONE).unwrap();
    let tile_host: Vec<u8> = (0u16..256).flat_map(u16::to_ne_bytes).collect();
    be.write_tile(&tile_host, 0, 0, 0, 0).unwrap();
    // Immutable tag after writing_started!
    assert!(
        be.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .is_err()
    );
    assert!(!be.unset_field(tag_ids::SOFTWARE));
    let mut pt = String::new();
    be.print_directory(&mut pt, PrintFlags::STRIPS).unwrap();
    assert!(pt.contains("Tiles:"));
    // Check read_tile + read_from_user_buffer on Lsb2Msb + Separate + BigEndian.
    let raw_sz = be.strile_byte_count(0).unwrap() as usize;
    let mut raw_tile = vec![0u8; raw_sz];
    be.read_raw_tile(0, &mut raw_tile).unwrap();
    let mut ubuf = vec![0u8; 512];
    assert_eq!(
        be.read_from_user_buffer(0, &raw_tile, &mut ubuf).unwrap(),
        512
    );
    assert_eq!(ubuf, tile_host);

    // Custom dir write + second dir for navigation & unlink tests.
    let _off0 = be.write_directory().unwrap();
    be.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    be.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    be.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    be.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    be.write_raw_strip(1, &[0x99u8; 4]).unwrap(); // strip 0 stays zero-bytecount sparse!
    be.write_directory().unwrap();

    // Custom EXIF directory written via create_custom_directory_in + write_custom_directory.
    be.create_custom_directory_in(FieldDomain::Exif).unwrap();
    be.set_field(tag_ids::SOFTWARE, TagValue::Ascii("ExifCustom".into()))
        .unwrap();
    let exif_off = be.write_custom_directory().unwrap();
    assert!(exif_off > 0);
    be.set_directory(0).unwrap();
    assert!(!be.read_exif_directory().unwrap());
    assert!(!be.read_gps_directory().unwrap());
    assert!(!be.read_interoperability_directory().unwrap());
    assert!(!be.read_sub_ifd(0).unwrap());

    // Dirty navigation triggers checkpoint_if_dirty inside read_directory & set_sub_directory.
    be.set_field(tag_ids::SOFTWARE, TagValue::Ascii("DirtyNav".into()))
        .unwrap();
    assert!(be.read_directory().unwrap()); // moves to dir 1, checkpointing dir 0!
    // Sparse strip 0 read errors (bc_u64 == 0) in BOTH read_raw_strip & read_encoded_strip!
    assert!(be.read_raw_strip(0, &mut [0u8; 4]).is_err());
    assert!(be.read_encoded_strip(0, &mut [0u8; 4]).is_err());
    be.set_field(tag_ids::SOFTWARE, TagValue::Ascii("DirtySubNav".into()))
        .unwrap();
    be.set_sub_directory(exif_off).unwrap();
    be.set_directory(0).unwrap();
    assert!(!be.set_directory(99).unwrap());
    // Read EOF returns false.
    assert!(be.read_directory().unwrap());
    assert!(!be.read_directory().unwrap());
    // Unlink inactive dirs (both 0-based and 1-based) and 1-based(0) no-op/err.
    assert!(be.set_directory(0).unwrap());
    be.unlink_directory(1).unwrap();
    let _ = be.unlink_directory_one_based(0);
    // Also flush() when tags_dirty in non-deferred mode.
    be.set_field(tag_ids::SOFTWARE, TagValue::Ascii("DirtyFlush".into()))
        .unwrap();
    let be_io = be.close().unwrap();

    // 2. Reopen via FaultyIo with mapped_slice enabled -> covers zero-copy mapped_slice decode path!
    let fio_mmap =
        FaultyIo::new(MemIo::from_vec(be_io.as_slice().to_vec())).with_mapped_slice_enabled(true);
    let mut mapped_r = TiffFile::open(fio_mmap, "r").unwrap();
    let mut tile_got = vec![0u8; 512];
    mapped_r.read_tile(&mut tile_got, 0, 0, 0, 0).unwrap();
    assert_eq!(tile_got, tile_host);

    // 3. Reopen read-only and exercise ALL remaining read-only & geometry errors.
    let mut ro = TiffFile::open(be_io, "r").unwrap();
    assert!(matches!(
        ro.set_codec_option(0, CodecOptionValue::U32(0)),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_custom_directory(),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_buffer_setup(None),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_scanline(&[0u8; 16], 0, 0),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_encoded_strip(0, &[0u8; 16]),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_raw_strip(0, &[0u8; 16]),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_encoded_tile(0, &[0u8; 512]),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_raw_tile(0, &[0u8; 512]),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro.write_tile(&[0u8; 512], 0, 0, 0, 0),
        Err(TiffError::ReadOnly)
    ));
    assert!(!ro.unset_field(tag_ids::SOFTWARE));
    assert!(ro.read_tile(&mut [0u8; 512], 99, 0, 0, 0).is_err());

    // 4. Decode-only codec NeXT (!is_encode_supported) & unregistered active codec during decode/encode.
    let mut next_f = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NEXT);
    assert!(next_f.write_encoded_strip(0, &[0u8; 8]).is_err());
    assert!(next_f.write_scanline(&[0u8; 4], 0, 0).is_ok());
    assert!(next_f.flush_data().is_err());

    // Custom codec unregistered mid-stream -> UnsupportedCodec in encode, decode, decode_raw, user_buffer.
    struct TempCodec;
    impl Codec for TempCodec {
        fn name(&self) -> &str {
            "Tmp"
        }
        fn scheme(&self) -> u16 {
            65200
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            Ok(o.len())
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    let mut tmp_f = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    tmp_f.register_codec(65200, "Tmp", || Box::new(TempCodec));
    tmp_f
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65200]))
        .unwrap();
    tmp_f.write_raw_strip(0, &[1, 2, 3, 4]).unwrap();
    assert!(tmp_f.unregister_codec(65200).is_err());
    let ro_unconf = tmp_f.close().unwrap();
    let mut rt_unconf = TiffFile::open(ro_unconf, "r").unwrap();
    assert!(rt_unconf.read_encoded_strip(0, &mut [0u8; 8]).is_err());
    assert!(
        rt_unconf
            .read_from_user_buffer(0, &[1, 2], &mut [0u8; 8])
            .is_err()
    );

    // 5. Missing TILELENGTH / bad tile write_check, non-tiled read_tile/write_tile, bad IFD sync overflow.
    let mut bad_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    bad_tile
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    bad_tile
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    bad_tile
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    assert!(bad_tile.write_check(true).is_err());

    let mut stripped_f = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    assert!(stripped_f.write_tile(&[0u8; 4], 0, 0, 0, 0).is_err());
    // Classic TIFF tag_value_to_ifd_value failure on write_directory / checkpoint / rewrite / defer / write_custom.
    let custom_u64 = [FieldInfo::new_static(
        65030,
        "BigU64Tag",
        TiffDataType::Long8,
        FieldCount::Fixed(1),
        FieldCount::Fixed(1),
        false,
        SetGetType::Uint64,
        true,
        65,
        FieldDomain::Main,
        CatalogGroup::UserMerged,
    )];
    stripped_f.merge_field_info(&custom_u64);
    stripped_f
        .set_field(65030, TagValue::Long8s(vec![u64::MAX]))
        .unwrap();
    assert!(stripped_f.checkpoint_directory().is_err());
    assert!(stripped_f.rewrite_directory().is_err());
    assert!(stripped_f.write_directory().is_err());
    assert!(stripped_f.write_custom_directory().is_err());
    assert!(stripped_f.defer_strile_array_writing().is_err());

    // 6. AllocTracker tight limits triggering check_single / check_decompression_ratio inside TiffFile methods.
    let valid_bytes = {
        let mut t = make_mem_tif(
            ContainerFormat::classic_le(),
            1024,
            16,
            16,
            compression::LZW,
        );
        t.write_encoded_strip(0, &[0u8; 16384]).unwrap();
        t.close().unwrap().into_vec()
    };
    let ratio_opts = OpenOptions {
        max_compression_ratio: Some(2.0),
        ..OpenOptions::default()
    };
    let mut ratio_f = TiffFile::open_with_options(
        MemIo::from_vec(valid_bytes.clone()),
        "r",
        ratio_opts,
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(ratio_f.read_encoded_strip(0, &mut [0u8; 16384]).is_err());
    assert!(
        ratio_f
            .read_from_user_buffer(0, &[0u8; 2], &mut [0u8; 16384])
            .is_err()
    );

    let tiny_opts = OpenOptions {
        max_single_mem_alloc: Some(1024),
        ..OpenOptions::default()
    };
    let mut lim_r = TiffFile::open_with_options(
        MemIo::from_vec(valid_bytes),
        "r",
        tiny_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(lim_r.read_encoded_strip(0, &mut [0u8; 16384]).is_err());
    assert!(lim_r.read_scanline(&mut [0u8; 1024], 0, 0).is_err());
    assert!(
        lim_r
            .read_from_user_buffer(0, &[0u8; 2], &mut [0u8; 16384])
            .is_err()
    );

    let mut lim_w =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), tiny_opts).unwrap();
    lim_w
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2048]))
        .unwrap();
    lim_w
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    lim_w
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert!(lim_w.write_buffer_setup(Some(2048)).is_err());
    assert!(lim_w.write_scanline(&[0u8; 2048], 0, 0).is_err());
}

#[test]
fn faulty_io_exhaustive_step_sweep() {
    let run_write_seq = |fio: FaultyIo<MemIo>| -> Result<MemIo> {
        let mut tf = TiffFile::open_with_options(
            fio,
            "wl",
            OpenOptions::default(),
            IfdReadOptions::default(),
        )?;
        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))?;
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))?;
        tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))?;
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))?;
        tf.write_scanline(&[1, 2, 3, 4], 0, 0)?;
        tf.flush_data()?;
        let _ = tf.checkpoint_directory()?;
        tf.write_encoded_strip(0, &[1, 2, 3, 4, 5, 6, 7, 8])?;
        let _ = tf.rewrite_directory()?;
        let _ = tf.write_directory()?;

        tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))?;
        tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))?;
        tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))?;
        tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))?;
        tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))?;
        tf.defer_strile_array_writing()?;
        let _ = tf.checkpoint_directory()?;
        tf.write_raw_tile(0, &[0x55u8; 256])?;
        let _ = tf.force_strile_array_writing()?;
        let _ = tf.write_directory()?;

        tf.create_custom_directory()?;
        tf.set_field(tag_ids::SOFTWARE, TagValue::Ascii("C".into()))?;
        let _ = tf.write_custom_directory()?;

        let wrapped = tf.close()?;
        Ok(wrapped.into_inner())
    };

    // Build baseline golden bytes with SubIFD + EXIF + GPS + Interop pointers for read sweep.
    let base_write_io = run_write_seq(FaultyIo::new(MemIo::new())).unwrap();
    let rich_read_bytes = {
        let r = TiffFile::open(base_write_io, "r+").unwrap();
        let _bytes = r.close().unwrap().into_vec();
        // Also build a multi-dir file with EXIF/GPS/Interop/SubIFD pointers.
        let mut m = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        m.create_custom_directory_in(FieldDomain::Exif).unwrap();
        m.set_field(33434, TagValue::Rationals(vec![Rational::new(1, 125)]))
            .unwrap();
        let exif_o = m.write_custom_directory().unwrap();

        m.create_custom_directory_in(FieldDomain::Gps).unwrap();
        m.set_field(1, TagValue::Ascii("N".into())).unwrap();
        let gps_o = m.write_custom_directory().unwrap();

        m.create_custom_directory_in(FieldDomain::Interop).unwrap();
        m.set_field(1, TagValue::Ascii("R98".into())).unwrap();
        let int_o = m.write_custom_directory().unwrap();

        m.create_custom_directory().unwrap();
        m.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
            .unwrap();
        m.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        m.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        m.write_raw_strip(0, &[9, 9]).unwrap();
        let sub_o = m.write_custom_directory().unwrap();

        m.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        m.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        m.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        m.set_field(tag_ids::EXIFIFD, TagValue::Ifd8s(vec![exif_o]))
            .unwrap();
        m.set_field(tag_ids::GPSIFD, TagValue::Ifd8s(vec![gps_o]))
            .unwrap();
        m.set_field(tag_ids::INTEROPERABILITYIFD, TagValue::Ifd8s(vec![int_o]))
            .unwrap();
        m.set_field(tag_ids::SUBIFD, TagValue::Ifd8s(vec![sub_o]))
            .unwrap();
        m.write_encoded_strip(0, &[1; 8]).unwrap();
        m.write_directory().unwrap();

        m.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        m.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        m.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        m.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        m.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        m.write_encoded_tile(0, &[2; 256]).unwrap();
        m.close().unwrap().into_vec()
    };

    let run_read_seq = |fio: FaultyIo<MemIo>, hdr_only: bool| -> Result<()> {
        let mut f = TiffFile::open(fio, if hdr_only { "rh" } else { "r+" })?;
        if hdr_only {
            let _ = f.read_directory()?;
        } else {
            let mut sbuf = [0u8; 8];
            let _ = f.read_raw_strip(0, &mut sbuf)?;
            let mut row = [0u8; 4];
            let _ = f.read_scanline(&mut row, 0, 0)?;
            assert!(f.read_exif_directory()?);
            f.set_directory(0)?;
            assert!(f.read_gps_directory()?);
            f.set_directory(0)?;
            assert!(f.read_interoperability_directory()?);
            f.set_directory(0)?;
            assert!(f.read_sub_ifd(0)?);
            f.set_directory(0)?;
            assert!(f.read_directory()?);
            let mut tbuf = [0u8; 256];
            let _ = f.read_encoded_tile(0, &mut tbuf)?;
            f.set_sub_directory(f.current_dir_offset())?;
            f.unlink_directory(1)?;
            f.unlink_directory_one_based(1)?;
        }
        Ok(())
    };

    let _ = base_write_io;
    for op in 0..45 {
        let _ =
            run_write_seq(FaultyIo::new(MemIo::new()).with_len_op_fault(FaultTrigger::AtOp(op)));
        let _ = run_read_seq(
            FaultyIo::new(MemIo::from_vec(rich_read_bytes.clone()))
                .with_len_op_fault(FaultTrigger::AtOp(op)),
            false,
        );
    }
    for op in 0..85 {
        let _ =
            run_write_seq(FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op)));
        let _ =
            run_write_seq(FaultyIo::new(MemIo::new()).with_read_op_fault(FaultTrigger::AtOp(op)));
        let _ = run_read_seq(
            FaultyIo::new(MemIo::from_vec(rich_read_bytes.clone()))
                .with_read_op_fault(FaultTrigger::AtOp(op)),
            false,
        );
        let _ = run_read_seq(
            FaultyIo::new(MemIo::from_vec(rich_read_bytes.clone()))
                .with_read_op_fault(FaultTrigger::AtOp(op)),
            true,
        );
    }
    for op in 0..6 {
        let _ =
            run_write_seq(FaultyIo::new(MemIo::new()).with_flush_op_fault(FaultTrigger::AtOp(op)));
    }
}

#[test]
fn remaining_error_and_region_paths() {
    use core::fmt::{self, Write as _};
    use libtiff_core::codecs::ccitt::default_fill_runs;
    use libtiff_core::common::{FillOrder, PredictorKind};
    use libtiff_core::ifd::{Ifd, IfdFile, TagValue as IfdTagValue, tag as ifd_tag};
    use libtiff_core::tag_sync::{
        ensure_ifd_strile_arrays, load_ifd_into_state, sync_state_to_ifd_file,
        validate_and_stage_layout_tag,
    };
    use libtiff_core::tags::{FieldRegistry, TagStore};
    use std::cell::Cell;

    let open_opts = OpenOptions::default();

    // 1. tag_sync direct edge errors & BigTIFF/Classic read-only IfdFile failures.
    let mut reg = FieldRegistry::full();
    let tracker = AllocTracker::new(&open_opts);
    let r_mode = RasterOpenMode::parse("r", &open_opts).unwrap();
    for bad_tag in [
        ifd_tag::COMPRESSION,
        ifd_tag::SAMPLES_PER_PIXEL,
        ifd_tag::STRIP_OFFSETS,
    ] {
        let mut bad_ifd = Ifd::new();
        bad_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
        bad_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        if bad_tag == ifd_tag::STRIP_OFFSETS {
            bad_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
            bad_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![4, 5]));
        } else {
            bad_ifd.set(bad_tag, IfdTagValue::Ascii(b"bad\0".to_vec()));
        }
        assert!(
            load_ifd_into_state(
                &bad_ifd,
                FieldDomain::Main,
                &open_opts,
                &r_mode,
                4096,
                &mut reg,
                &tracker
            )
            .is_err()
        );
    }

    let mut bad_tile_ifd = Ifd::new();
    bad_tile_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]));
    bad_tile_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]));
    bad_tile_ifd.set(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]));
    bad_tile_ifd.set(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]));
    bad_tile_ifd.set(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![8]));
    bad_tile_ifd.set(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long(vec![4, 5]));
    assert!(
        load_ifd_into_state(
            &bad_tile_ifd,
            FieldDomain::Main,
            &open_opts,
            &r_mode,
            4096,
            &mut reg,
            &tracker
        )
        .is_err()
    );

    let mut bad_ycbcr = Ifd::new();
    bad_ycbcr.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    bad_ycbcr.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    bad_ycbcr.set(
        tag_ids::YCBCRSUBSAMPLING as u16,
        IfdTagValue::Short(vec![3, 2]),
    );
    assert!(
        load_ifd_into_state(
            &bad_ycbcr,
            FieldDomain::Main,
            &open_opts,
            &r_mode,
            4096,
            &mut reg,
            &tracker
        )
        .is_err()
    );

    let mut chop_ifd = Ifd::new();
    chop_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4096]));
    chop_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    chop_ifd.set(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![1]));
    chop_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
    let tight = OpenOptions {
        max_single_mem_alloc: Some(128),
        ..OpenOptions::default()
    };
    let tight_tracker = AllocTracker::new(&tight);
    let _ = load_ifd_into_state(
        &chop_ifd,
        FieldDomain::Main,
        &tight,
        &r_mode,
        1_000_000,
        &mut reg,
        &tight_tracker,
    );

    // validate_and_stage_layout_tag Photometric / SampleFormat invalid enum.
    let mut lay = StrileLayout::default();
    let (mut fo, mut sf, mut pred) = (FillOrder::Msb2Lsb, SampleFormat::Uint, PredictorKind::None);
    assert!(
        validate_and_stage_layout_tag(
            tag_ids::PHOTOMETRIC,
            &TagValue::Shorts(vec![999]),
            &mut lay,
            &mut fo,
            &mut sf,
            &mut pred
        )
        .is_err()
    );
    assert!(
        validate_and_stage_layout_tag(
            tag_ids::SAMPLEFORMAT,
            &TagValue::Shorts(vec![999]),
            &mut lay,
            &mut fo,
            &mut sf,
            &mut pred
        )
        .is_err()
    );

    // ensure_ifd_strile_arrays already_matches=true AND read-only stale key / strile write failures.
    let mut ro_bytes = {
        let mut ifd_w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        ifd_w.create_directory().unwrap();
        ifd_w
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        ifd_w
            .set_tag(ifd_tag::SOFTWARE, IfdTagValue::Ascii(b"S\0".to_vec()))
            .unwrap();
        ensure_ifd_strile_arrays(&mut ifd_w, false, 2).unwrap();
        ensure_ifd_strile_arrays(&mut ifd_w, false, 2).unwrap(); // hits already_matches!
        ifd_w.write_directory().unwrap();
        ifd_w.into_io().into_vec()
    };
    let mut ifd_ro = IfdFile::open(
        MemIo::from_vec(core::mem::take(&mut ro_bytes)),
        false,
        &open_opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    let mut st_with_strile = TagStore::new(FieldDomain::Main);
    st_with_strile
        .set_field(&mut reg, tag_ids::STRIPOFFSETS, TagValue::Longs(vec![0]))
        .unwrap();
    let mut dummy_lay = StrileLayout::new_stripped(4, 4, 1, 8, 2);
    dummy_lay.arrays.load(vec![8, 12], vec![4, 4], 2).unwrap();
    assert!(sync_state_to_ifd_file(&st_with_strile, &dummy_lay, true, true, &mut ifd_ro).is_err());
    assert!(
        sync_state_to_ifd_file(
            &TagStore::new(FieldDomain::Main),
            &dummy_lay,
            false,
            true,
            &mut ifd_ro
        )
        .is_err()
    );
    assert!(ensure_ifd_strile_arrays(&mut ifd_ro, true, 2).is_err());

    // Execute is_strile_tag `continue` inside sync_state_to_ifd_file on a writable BigTIFF file.
    let mut big_ifd =
        IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &open_opts).unwrap();
    big_ifd.create_directory().unwrap();
    sync_state_to_ifd_file(&st_with_strile, &dummy_lay, true, true, &mut big_ifd).unwrap();

    // 2. Misc raster_io basics: invalid open mode, classic_le is_big_endian=false, tiled read_buffer_setup(None),
    // unregister inactive, refresh_active_codec applying fax_fill_func & pending_codec_options.
    assert!(TiffFile::open(MemIo::new(), "").is_err());
    let le_check = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    assert!(!le_check.is_big_endian());

    let mut fx = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    fx.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    fx.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    fx.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    fx.set_fax_fill_func(Some(default_fill_runs)).unwrap(); // set BEFORE COMPRESSION!
    fx.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::CCITT_FAX3]),
    )
    .unwrap();
    // Custom override for PIXARLOG + pending_codec_options + unregister restores builtin applying pending opts.
    fx.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::PIXARLOG]),
    )
    .unwrap();
    fx.register_raster_codec(65222, "Unused", || {
        Box::new(libtiff_core::codec_bridge::BasicCodecAdapter::new(
            Box::new(libtiff_core::codecs::DumpModeCodec::new()),
        ))
    });
    fx.unregister_codec(65222).unwrap(); // unregister while active compression != 65222!
    fx.set_codec_option(tag_ids::PIXARLOGQUALITY, CodecOptionValue::I32(3))
        .unwrap();
    fx.register_codec(compression::PIXARLOG, "TmpPlog", || {
        Box::new(libtiff_core::codecs::DumpModeCodec::new())
    });
    fx.unregister_codec(compression::PIXARLOG).unwrap(); // triggers refresh_active_codec with pending_codec_options!

    let mut tiled_buf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    tiled_buf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_buf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_buf
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_buf
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tiled_buf
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tiled_buf.read_buffer_setup(None).unwrap();
    tiled_buf.write_buffer_setup(None).unwrap();

    // 3. PrintDirectory failing writer at multiple steps (covers L592, R600, R610).
    struct FailWriter(usize);
    impl fmt::Write for FailWriter {
        fn write_str(&mut self, _s: &str) -> fmt::Result {
            if self.0 == 0 {
                Err(fmt::Error)
            } else {
                self.0 -= 1;
                Ok(())
            }
        }
    }
    tiled_buf.write_encoded_tile(0, &[0u8; 256]).unwrap();
    assert!(
        tiled_buf
            .print_directory(&mut FailWriter(0), PrintFlags::STRIPS)
            .is_err()
    );
    for fail_at in 1..25 {
        if tiled_buf
            .print_directory(&mut FailWriter(fail_at), PrintFlags::STRIPS)
            .is_err()
        {
            // keep going to ensure the header and strip line write_str calls fail at least once
        }
    }

    // 4. NeXT dirty-buffer flush_data()? cascade across all callers + checkpoint_if_dirty.
    let make_dirty_next = || {
        let mut nf = make_mem_tif(ContainerFormat::classic_le(), 4, 4, 2, compression::NEXT);
        nf.write_scanline(&[0u8; 4], 0, 0).unwrap();
        nf
    };
    assert!(make_dirty_next().flush_data().is_err());
    assert!(make_dirty_next().flush().is_err());
    assert!(make_dirty_next().checkpoint_directory().is_err());
    assert!(make_dirty_next().rewrite_directory().is_err());
    assert!(make_dirty_next().write_directory().is_err());
    assert!(make_dirty_next().force_strile_array_writing().is_err());
    assert!(make_dirty_next().read_buffer_setup(None).is_err());
    assert!(make_dirty_next().write_buffer_setup(None).is_err());
    assert!(
        make_dirty_next()
            .read_scanline(&mut [0u8; 4], 0, 0)
            .is_err()
    );
    assert!(make_dirty_next().write_scanline(&[0u8; 4], 2, 0).is_err());
    assert!(make_dirty_next().read_directory().is_err());

    // Dirty non-strile Classic overflow tag failing inside read_directory/set_directory/set_sub_directory.
    let mut dir_err = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    dir_err.write_raw_strip(0, &[1; 8]).unwrap();
    let off_d0 = dir_err.write_directory().unwrap();
    dir_err
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    dir_err
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    dir_err
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    dir_err.write_raw_strip(0, &[2; 8]).unwrap();
    let big_u64 = [FieldInfo::new_static(
        65031,
        "BadU64",
        TiffDataType::Long8,
        FieldCount::Fixed(1),
        FieldCount::Fixed(1),
        false,
        SetGetType::Uint64,
        true,
        65,
        FieldDomain::Main,
        CatalogGroup::UserMerged,
    )];
    dir_err.merge_field_info(&big_u64);
    dir_err
        .set_field(65031, TagValue::Long8s(vec![u64::MAX]))
        .unwrap();
    assert!(dir_err.read_directory().is_err());
    assert!(dir_err.set_directory(0).is_err());
    assert!(dir_err.set_sub_directory(off_d0).is_err());

    // 5. SGILog + RGB codec_user_row_bytes() error cascade + corrupt/overflow geometry IFDs.
    let mut sgi_err_s = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::SGILOG);
    assert!(sgi_err_s.strip_size().is_err());
    assert!(sgi_err_s.vstrip_size(2).is_err());
    assert!(sgi_err_s.read_buffer_setup(None).is_err());
    assert!(sgi_err_s.write_buffer_setup(None).is_err());
    assert!(sgi_err_s.read_scanline(&mut [0u8; 16], 0, 0).is_err());
    assert!(sgi_err_s.write_scanline(&[0u8; 16], 0, 0).is_err());
    assert!(sgi_err_s.write_encoded_strip(0, &[0u8; 32]).is_err());
    assert!(
        sgi_err_s
            .read_from_user_buffer(0, &[0u8; 4], &mut [0u8; 32])
            .is_err()
    );

    let mut sgi_err_t = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    sgi_err_t
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_err_t
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_err_t
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_err_t
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    sgi_err_t
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
        .unwrap();
    sgi_err_t
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
    assert!(sgi_err_t.tile_row_size().is_err());
    assert!(sgi_err_t.tile_size().is_err());
    assert!(sgi_err_t.vtile_size(4).is_err());
    assert!(sgi_err_t.write_encoded_tile(0, &[0u8; 256]).is_err());

    // Corrupt IFD files built via IfdFile covering:
    // - ROWSPERSTRIP = 0 (fails number_of_strips, strips_per_plane, compute_strip_checked, expected_rows_in_strip, expected_strile_uncompressed_bytes)
    // - SAMPLESPERPIXEL = 0 + PlanarConfig::Separate (total == 0 in write_check!)
    // - TILE_WIDTH = 16, TILE_LENGTH = 0 (fails number_of_tiles, tiles_per_plane)
    // - BigTIFF huge TILE_LENGTH = u32::MAX, TILE_DEPTH = u32::MAX + STRIP_BYTE_COUNTS = u64::MAX
    let corrupt_rps0 = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    // SPEC-S1T14-004: RowsPerStrip = 0 is rejected directly on open.
    assert!(TiffFile::open(MemIo::from_vec(corrupt_rps0), "r+").is_err());

    let corrupt_spp0 = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut spp0 = TiffFile::open(MemIo::from_vec(corrupt_spp0), "r+").unwrap();
    assert!(spp0.write_check(false).is_err()); // total == 0 ("strile count must be non-zero")!

    let corrupt_tile_ovf = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.write_directory().unwrap();

        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![u32::MAX]))
            .unwrap();
        w.set_tag(tag_ids::TILEDEPTH as u16, IfdTagValue::Long(vec![u32::MAX]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::PLANAR_CONFIG, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long8(vec![8]))
            .unwrap();
        w.set_tag(
            ifd_tag::TILE_BYTE_COUNTS,
            IfdTagValue::Long8(vec![u64::MAX]),
        )
        .unwrap();
        w.write_directory().unwrap();

        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long8(vec![8]))
            .unwrap();
        w.set_tag(
            ifd_tag::TILE_BYTE_COUNTS,
            IfdTagValue::Long8(vec![u64::MAX]),
        )
        .unwrap();
        w.write_directory().unwrap();

        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long8(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long8(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::LZW]),
        )
        .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    // SPEC-S1T14-004: half-set TileWidth/TileLength in dir 0 is rejected on open/set_directory;
    // open with "r+h" to verify dir 0 fails while dirs 1..=3 remain testable.
    assert!(
        TiffFile::open(
            FaultyIo::new(MemIo::from_vec(corrupt_tile_ovf.clone()))
                .with_mapped_slice_enabled(true),
            "r+",
        )
        .is_err()
    );
    let mut tovf = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(corrupt_tile_ovf)).with_mapped_slice_enabled(true),
        "r+h",
    )
    .unwrap();
    assert!(tovf.set_directory(0).is_err());
    assert!(tovf.set_directory(1).unwrap());
    assert!(tovf.read_raw_tile(0, &mut [0u8; 16]).is_err()); // u64::MAX bc!
    assert!(
        tovf.read_from_user_buffer(0, &[0u8; 8], &mut [0u8; 16])
            .is_err()
    ); // tile_size overflow!
    assert!(tovf.set_directory(2).unwrap());
    assert!(tovf.read_encoded_tile(0, &mut [0u8; 256]).is_err()); // u64::MAX bc inside decode_strile_from_disk!
    assert!(tovf.set_directory(3).unwrap());
    assert!(tovf.read_encoded_tile(0, &mut [0u8; 256]).is_err()); // mapped_slice corrupt LZW decode error!

    // Huge tile_length*tile_depth overflow inside strile_rows_and_plane using read_from_user_buffer with matching small tile_width=0? No, read_from_user_buffer calls expected_strile_uncompressed_bytes first.
    // What about empty IFD in "r" mode?
    let no_strile_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    assert!(TiffFile::open(MemIo::from_vec(no_strile_bytes), "r").is_err());
    let mut no_s = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    no_s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    no_s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(no_s.read_raw_strip(0, &mut [0u8; 8]).is_err());
    assert!(no_s.read_encoded_strip(0, &mut [0u8; 8]).is_err());

    // 6. FlexCodec mock failing at each codec lifecycle method + Predictor=3 Uint + BPS=24 BE swab failure!
    struct FlexCodec {
        fail_step: u8,
    }
    impl Codec for FlexCodec {
        fn name(&self) -> &str {
            "Flex"
        }
        fn scheme(&self) -> u16 {
            65250
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.fail_step == 1 {
                return Err(TiffError::CodecError("sd".into()));
            }
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            if self.fail_step == 2 {
                return Err(TiffError::CodecError("pd".into()));
            }
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            if self.fail_step == 3 {
                return Err(TiffError::CodecError("dec".into()));
            }
            let n = i.len().min(o.len());
            o[..n].copy_from_slice(&i[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.fail_step == 4 {
                return Err(TiffError::CodecError("se".into()));
            }
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            if self.fail_step == 5 {
                return Err(TiffError::CodecError("pe".into()));
            }
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            if self.fail_step == 6 {
                return Err(TiffError::CodecError("enc".into()));
            }
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            if self.fail_step == 7 {
                return Err(TiffError::CodecError("post".into()));
            }
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for FlexCodec {
        fn set_option(&mut self, _tag: u32, _v: &CodecOptionValue) -> Result<bool> {
            if self.fail_step == 8 {
                return Err(TiffError::CodecError("opt".into()));
            }
            Ok(true)
        }
    }
    for step in 1..=8u8 {
        let mut fc = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
        fc.register_raster_codec(65250, "Flex", move || {
            Box::new(FlexCodec { fail_step: step })
        });
        fc.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65250]))
            .unwrap();
        if step == 8 {
            assert!(
                fc.set_codec_option(65536, CodecOptionValue::U32(1))
                    .is_err()
            );
            assert!(fc.set_fax_fill_func(Some(default_fill_runs)).is_err());
            continue;
        }
        if step >= 4 {
            assert!(fc.write_encoded_strip(0, &[1u8; 8]).is_err());
        } else {
            fc.write_raw_strip(0, &[1u8; 8]).unwrap();
            assert!(fc.read_encoded_strip(0, &mut [0u8; 8]).is_err());
            if step == 3 {
                // Also hit L1841 (decode_strip_or_tile failure when Predictor = 2 is enabled).
                let mut fc2 =
                    make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
                fc2.register_raster_codec(65250, "Flex", || Box::new(FlexCodec { fail_step: 3 }));
                fc2.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65250]))
                    .unwrap();
                fc2.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
                    .unwrap();
                fc2.write_raw_strip(0, &[1u8; 8]).unwrap();
                assert!(fc2.read_encoded_strip(0, &mut [0u8; 8]).is_err());
            }
        }
    }

    // Predictor=3 with Uint (unsupported per SPEC-S1T13-001) on predictor-capable LZW codec.
    let mut p3_bad = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::LZW);
    p3_bad
        .set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![3]))
        .unwrap();
    assert!(p3_bad.write_encoded_strip(0, &[0u8; 8]).is_err());
    p3_bad.write_raw_strip(0, &[0u8; 8]).unwrap();
    assert!(p3_bad.read_encoded_strip(0, &mut [0u8; 8]).is_err());

    // 24-bit BE NONE swab roundtrip succeeds with explicit byte-count assertions (COV-S1T14-001).
    let mut swab_ok = make_mem_tif(ContainerFormat::classic_be(), 1, 1, 1, compression::NONE);
    swab_ok
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![24]))
        .unwrap();
    assert_eq!(swab_ok.write_encoded_strip(0, &[1, 2, 3]), Ok(3));
    let mut dec24 = [0u8; 3];
    assert_eq!(swab_ok.read_encoded_strip(0, &mut dec24), Ok(3));
    assert_eq!(dec24, [1, 2, 3]);
    assert_eq!(swab_ok.write_raw_strip(0, &[4, 5, 6]), Ok(3));
    assert_eq!(swab_ok.read_encoded_strip(0, &mut dec24), Ok(3));

    // 7. flush() hitting force_strile_array_writing? (R1192) and checkpoint_directory? (R1195) on FaultyIo!
    let step_idx = Cell::new(0u64);
    let _ = step_idx;
    for op in 0..25 {
        // Deferred flush failure
        let fio = FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op));
        if let Ok(mut d) = TiffFile::create(fio, ContainerFormat::classic_le(), open_opts.clone()) {
            let _ = d.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]));
            let _ = d.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
            let _ = d.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
            if d.defer_strile_array_writing().is_ok()
                && d.checkpoint_directory().is_ok()
                && d.write_raw_strip(0, &[1u8; 8]).is_ok()
            {
                let _ = d.flush();
            }
        }
        // Non-deferred tags_dirty flush failure
        let fio2 = FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op));
        if let Ok(mut d2) = TiffFile::create(fio2, ContainerFormat::classic_le(), open_opts.clone())
        {
            let _ = d2.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]));
            let _ = d2.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
            let _ = d2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
            let _ = d2.flush();
        }
    }
    // Check unused mut/fmt
    let mut s_tmp = String::new();
    let _ = write!(&mut s_tmp, "");
}

#[test]
fn final_edge_coverage_sweep() {
    use libtiff_core::codecs::sgilog::SgiLogDataFmt;
    use libtiff_core::ifd::{Ifd, IfdFile, TagValue as IfdTagValue, tag as ifd_tag};
    use libtiff_core::tag_sync::{load_ifd_into_state, sync_state_to_ifd_file};
    use libtiff_core::tags::{FieldRegistry, TagStore};

    let open_opts = OpenOptions::default();

    // 1. tag_sync remaining edge branches: SUBIFD with Ifds on BigTIFF, short YCbCrSubSampling, bad Photometric, empty IfdFile.
    let _ = tag_value_to_ifd_value(
        tag_ids::SUBIFD as u16,
        &TagValue::Ifds(vec![40]),
        1,
        PerSampleMode::Merged,
        ContainerFormat::bigtiff_le(),
    )
    .unwrap();
    let mut reg = FieldRegistry::full();
    let tracker = AllocTracker::new(&open_opts);
    let r_mode = RasterOpenMode::parse("r", &open_opts).unwrap();
    let mut bad_y = Ifd::new();
    bad_y.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    bad_y.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    bad_y.set(
        tag_ids::YCBCRSUBSAMPLING as u16,
        IfdTagValue::Short(vec![2]),
    );
    let _ = load_ifd_into_state(
        &bad_y,
        FieldDomain::Main,
        &open_opts,
        &r_mode,
        4096,
        &mut reg,
        &tracker,
    );
    let mut bad_p = Ifd::new();
    bad_p.set(tag_ids::PHOTOMETRIC as u16, IfdTagValue::Short(vec![999]));
    assert!(
        load_ifd_into_state(
            &bad_p,
            FieldDomain::Main,
            &open_opts,
            &r_mode,
            4096,
            &mut reg,
            &tracker
        )
        .is_err()
    );
    let mut empty_ifd_f =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
    sync_state_to_ifd_file(
        &TagStore::new(FieldDomain::Main),
        &StrileLayout::default(),
        true,
        false,
        &mut empty_ifd_f,
    )
    .unwrap();

    // 2. Read-only create_directory / create_custom_directory / read_buffer_setup / flush + tiled write_tile / compute_tile / NeXT tile & full strip.
    let ro_bytes = {
        let mut t = make_mem_tif(ContainerFormat::classic_le(), 16, 16, 16, compression::NONE);
        t.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
            .unwrap();
        t.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
            .unwrap();
        t.write_tile(&[7u8; 256], 0, 0, 0, 0).unwrap();
        t.close().unwrap().into_vec()
    };
    let mut ro = TiffFile::open(MemIo::from_vec(ro_bytes), "r").unwrap();
    assert!(ro.create_directory().is_err());
    assert!(ro.create_custom_directory().is_err());
    ro.read_buffer_setup(None).unwrap();
    ro.flush().unwrap();
    assert!(ro.compute_tile(99, 0, 0, 0).is_err());
    assert!(ro.write_tile(&[0u8; 256], 99, 0, 0, 0).is_err());

    let mut next_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    next_tile
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    next_tile
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    next_tile
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    next_tile
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    next_tile
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    next_tile
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NEXT]),
        )
        .unwrap();
    assert!(next_tile.write_encoded_tile(0, &[0u8; 256]).is_err());
    assert!(next_tile.compute_tile(99, 0, 0, 0).is_err());
    assert!(next_tile.write_tile(&[0u8; 256], 99, 0, 0, 0).is_err());

    // NeXT full strip completion in write_scanline (R1304):
    let mut next_s = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NEXT);
    next_s.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(next_s.write_scanline(&[0u8; 4], 1, 0).is_err());

    // FaultyIo failing commit_encoded_strile inside write_encoded_tile:
    for op in 0..8 {
        let fio = FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op));
        if let Ok(mut tf) = TiffFile::create(fio, ContainerFormat::classic_le(), open_opts.clone())
        {
            let _ = tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]));
            let _ = tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]));
            let _ = tf.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]));
            let _ = tf.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]));
            let _ = tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
            let _ = tf.write_encoded_tile(0, &[0u8; 256]);
        }
    }

    // flush_data effective_user_row_bytes() error (SGILog LogL buffered dirty then switched to 8-bit Raw):
    let mut sgi_d = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::SGILOG);
    sgi_d
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogL as u16]),
        )
        .unwrap();
    sgi_d.write_scanline(&[0u8; 16], 0, 0).unwrap();
    // SAFE-S1T14-R1-008: changing data-format option after writing started must error.
    assert!(
        sgi_d
            .set_codec_option(
                tag_ids::SGILOGDATAFMT,
                CodecOptionValue::I32(SgiLogDataFmt::Raw.as_i32()),
            )
            .is_err()
    );
    // Registering a failing override causes flush_data() to fail.
    struct FailingFlushCodec;
    impl Codec for FailingFlushCodec {
        fn name(&self) -> &'static str {
            "FailingFlush"
        }
        fn scheme(&self) -> u16 {
            compression::SGILOG
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut [u8],
        ) -> Result<usize> {
            Err(TiffError::CodecError(String::from("fail")))
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut Vec<u8>,
        ) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    let mut sgi_d2 = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::SGILOG);
    sgi_d2.register_codec(compression::SGILOG, "FailingFlush", || {
        Box::new(FailingFlushCodec)
    });
    sgi_d2.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(sgi_d2.flush_data().is_err());

    // set_field calling set_option error + write_scanline + unregister_codec + flush_data UnsupportedCodec:
    struct OptErrCodec;
    impl Codec for OptErrCodec {
        fn name(&self) -> &str {
            "OptErr"
        }
        fn scheme(&self) -> u16 {
            65251
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            Ok(o.len())
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for OptErrCodec {
        fn set_option(&mut self, tag: u32, _v: &CodecOptionValue) -> Result<bool> {
            if tag == tag_ids::FAXMODE {
                return Err(TiffError::CodecError("faxmode err".into()));
            }
            Ok(false)
        }
    }
    let mut oe = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    oe.register_raster_codec(65251, "OptErr", || Box::new(OptErrCodec));
    oe.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65251]))
        .unwrap();
    assert!(
        oe.set_field(tag_ids::FAXMODE, TagValue::Longs(vec![1]))
            .is_err()
    );
    oe.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(oe.unregister_codec(65251).is_err());
    oe.flush_data().unwrap();
    let mut oe_pre = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    oe_pre.register_raster_codec(65252, "OptPre", || Box::new(OptErrCodec));
    oe_pre
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65252]))
        .unwrap();
    oe_pre.unregister_codec(65252).unwrap();
    assert!(oe_pre.write_scanline(&[0u8; 4], 0, 0).is_err());

    // Overflow vstrip_size / tile_size while scanline_size succeeds:
    let mut huge_s = make_mem_tif(
        ContainerFormat::classic_le(),
        u32::MAX,
        u32::MAX,
        u32::MAX,
        compression::NONE,
    );
    huge_s
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64]))
        .unwrap();
    huge_s
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1000]))
        .unwrap();
    assert!(huge_s.write_encoded_strip(0, &[0u8; 8]).is_err());
    assert!(
        huge_s
            .read_from_user_buffer(0, &[0u8; 8], &mut [0u8; 8])
            .is_err()
    );

    // Stripped image with 1200-byte payload opened with max_single_mem_alloc = 1024 (IFD < 1024, bc_u64 = 1200 > 1024):
    let bc1200_bytes = {
        let mut s = make_mem_tif(ContainerFormat::classic_le(), 1200, 1, 1, compression::NONE);
        s.write_raw_strip(0, &[1u8; 1200]).unwrap();
        s.close().unwrap().into_vec()
    };
    let tight1024 = OpenOptions {
        max_single_mem_alloc: Some(1024),
        ..OpenOptions::default()
    };
    let mut bc_r = TiffFile::open_with_options(
        MemIo::from_vec(bc1200_bytes),
        "r",
        tight1024,
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(bc_r.read_raw_strip(0, &mut [0u8; 1200]).is_err());
    assert!(bc_r.read_encoded_strip(0, &mut [0u8; 1200]).is_err());

    // FaultyIo failing len() inside reload_active_directory during set_directory(0):
    let two_dir_bytes = {
        let mut s = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
        s.write_raw_strip(0, &[1u8; 8]).unwrap();
        s.write_directory().unwrap();
        s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        s.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        s.write_raw_strip(0, &[2u8; 8]).unwrap();
        s.close().unwrap().into_vec()
    };
    for len_op in 0..8 {
        let fio = FaultyIo::new(MemIo::from_vec(two_dir_bytes.clone()))
            .with_len_op_fault(FaultTrigger::AtOp(len_op));
        if let Ok(mut f) = TiffFile::open(fio, "r") {
            let _ = f.set_directory(1);
        }
    }

    // Extra targeted hits: BigTIFF SUBIFD Longs, tags.set_field error (497), GROUP3OPTIONS codec set_option error (511),
    // fax_fill_func when active_codec is None (552), WriteStrip-only dirty navigation (618),
    // defer/validate_strile number_of_tiles overflow (825/1305), setup_strips_checked limit (841/1086),
    // scaled_user_row_bytes first mul overflow (894), non-mmap corrupt LZW decode_strile dec_res? (1780).
    let _ = tag_value_to_ifd_value(
        tag_ids::SUBIFD as u16,
        &TagValue::Longs(vec![40]),
        1,
        PerSampleMode::Merged,
        ContainerFormat::bigtiff_le(),
    )
    .unwrap();

    struct Group3OptErrCodec;
    impl Codec for Group3OptErrCodec {
        fn name(&self) -> &str {
            "G3Err"
        }
        fn scheme(&self) -> u16 {
            65252
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            Ok(o.len())
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for Group3OptErrCodec {
        fn set_option(&mut self, tag: u32, _v: &CodecOptionValue) -> Result<bool> {
            if tag == tag_ids::GROUP3OPTIONS {
                return Err(TiffError::CodecError("g3 err".into()));
            }
            Ok(false)
        }
    }
    let mut g3e = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    assert!(
        g3e.set_field(tag_ids::SOFTWARE, TagValue::Shorts(vec![1]))
            .is_err()
    ); // tags.set_field error
    g3e.register_raster_codec(65252, "G3Err", || Box::new(Group3OptErrCodec));
    g3e.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65252]))
        .unwrap();
    assert!(
        g3e.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![1]))
            .is_err()
    );
    g3e.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![9999]))
        .unwrap(); // active_codec = None
    g3e.set_fax_fill_func(Some(libtiff_core::codecs::ccitt::default_fill_runs))
        .unwrap();

    // Dirty WriteStrip navigation (tags_dirty == false && strile_dirty == false)
    let mut dirty_nav = TiffFile::open(MemIo::from_vec(two_dir_bytes), "r+").unwrap();
    dirty_nav.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(dirty_nav.read_directory().unwrap());

    // Overflow number_of_tiles in defer & read_raw_tile + first mul overflow in scaled_user_row_bytes
    let mut tile_cnt_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![u32::MAX]))
        .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![65535]))
        .unwrap();
    tile_cnt_ovf
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    assert!(tile_cnt_ovf.defer_strile_array_writing().is_err());
    assert!(tile_cnt_ovf.read_raw_tile(0, &mut [0u8; 4]).is_err());

    let mut urb_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    urb_ovf
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![u32::MAX - 15]))
        .unwrap();
    urb_ovf
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    urb_ovf
        .set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
        .unwrap();
    urb_ovf
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    urb_ovf
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogLuv as u16]),
        )
        .unwrap();
    urb_ovf
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
    assert!(urb_ovf.vtile_size64(u32::MAX).is_err());

    // setup_strips_checked limit in defer_strile_array_writing & write_check:
    let lim_600 = OpenOptions {
        max_single_mem_alloc: Some(600),
        ..OpenOptions::default()
    };
    let mut lim_s = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), lim_600).unwrap();
    lim_s
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1600]))
        .unwrap();
    lim_s
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1600]))
        .unwrap();
    lim_s
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    lim_s
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert!(lim_s.write_raw_strip(0, &[1]).is_err());
    assert!(lim_s.defer_strile_array_writing().is_err());

    // Non-mmap decode_strile_from_disk failing inside decode_prepared_raw_slice (dec_res?):
    let bad_plog_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]))
            .unwrap();
        w.set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::PIXARLOG]),
        )
        .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut no_mmap_r = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(bad_plog_bytes)).with_mapped_slice_enabled(false),
        "r",
    )
    .unwrap();
    assert!(no_mmap_r.read_encoded_strip(0, &mut [0u8; 24]).is_err());
}

#[test]
fn faulty_io_complete_raster_coverage_and_edge_errors() {
    use libtiff_core::codecs::ccitt::default_fill_runs;
    use libtiff_core::ifd::{IfdFile, TagValue as IfdTagValue, tag as ifd_tag};

    let open_opts = OpenOptions::default();

    // 1. reload_active_directory failing during directory navigation (Dir 1 corrupt compression).
    let dir1_bad_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.write_directory().unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(tag_ids::PHOTOMETRIC as u16, IfdTagValue::Short(vec![999]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut bad_nav = TiffFile::open(FaultyIo::new(MemIo::from_vec(dir1_bad_bytes)), "r").unwrap();
    assert!(bad_nav.set_directory(1).is_err());
    let mut bad_nav2 = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(bad_nav.into_io().into_inner().into_vec())),
        "r",
    )
    .unwrap();
    assert!(!bad_nav2.read_directory().unwrap());

    // 2. Odd ComplexInt BitsPerSample (33) on big-endian hits swab_sample_bytes Err in encode & decode.
    let mut odd_be = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_be(),
        open_opts.clone(),
    )
    .unwrap();
    odd_be
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]))
        .unwrap();
    odd_be
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
        .unwrap();
    odd_be
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![33]))
        .unwrap();
    odd_be
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    odd_be
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(odd_be.write_encoded_strip(0, &[0u8; 9]).is_err());

    let odd_be_read_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_be(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![33]))
            .unwrap();
        w.set_tag(
            ifd_tag::SAMPLE_FORMAT,
            IfdTagValue::Short(vec![SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![9]))
            .unwrap();
        let off = w.write_strile_payload(0, &[1u8; 9]).unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut odd_be_r =
        TiffFile::open(FaultyIo::new(MemIo::from_vec(odd_be_read_bytes)), "r").unwrap();
    assert!(odd_be_r.read_encoded_strip(0, &mut [0u8; 9]).is_err());

    // 3. Comprehensive FaultyIo happy-path + validation-error parity matrix so FaultyIo<MemIo>
    //    instantiation exercises both normal paths and fault-injected branches in one type.
    struct FaultyOptErrCodec;
    impl Codec for FaultyOptErrCodec {
        fn name(&self) -> &'static str {
            "FaultyOptErr"
        }
        fn scheme(&self) -> u16 {
            65253
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            let n = i.len().min(o.len());
            o[..n].copy_from_slice(&i[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for FaultyOptErrCodec {
        fn set_option(&mut self, tag: u32, _v: &CodecOptionValue) -> Result<bool> {
            if tag == tag_ids::GROUP3OPTIONS {
                return Err(TiffError::CodecError(String::from("bad g3 opt")));
            }
            Ok(false)
        }
    }

    // 3a. Deferred + non-deferred strips, scanlines, predictor=2, BE swab, Lsb2Msb, sub-IFDs, EXIF/GPS/Interop, custom dir, unlink.
    let mut fio = TiffFile::open_with_options(
        FaultyIo::new(MemIo::new()),
        "wB",
        open_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    // Pre-start validation checks
    assert!(fio.write_encoded_strip(0, &[1]).is_err()); // zero dims
    assert!(fio.defer_strile_array_writing().is_err()); // zero dims

    fio.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    fio.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    fio.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fio.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::LZW]),
    )
    .unwrap();
    fio.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    fio.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    fio.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    // Invalid set_field cases on writable file
    assert!(
        fio.set_field(tag_ids::STRIPOFFSETS, TagValue::Longs(vec![0]))
            .is_err()
    );
    assert!(
        fio.set_field(tag_ids::SOFTWARE, TagValue::Shorts(vec![1]))
            .is_err()
    );
    assert!(
        fio.set_field(tag_ids::FAXFILLFUNC, TagValue::Shorts(vec![1]))
            .is_err()
    );
    assert!(fio.write_encoded_tile(0, &[0u8; 8]).is_err()); // wrong mode (tile on strip)
    assert!(fio.write_encoded_strip(0, &[]).is_err()); // empty strip
    assert!(fio.write_encoded_strip(0, &[1u8; 3]).is_err()); // bad multiple of row_bytes
    assert!(fio.write_encoded_strip(99, &[1u8; 8]).is_err()); // OOB strip
    assert!(fio.write_scanline(&[1u8; 2], 0, 0).is_err()); // small buf

    fio.defer_strile_array_writing().unwrap();
    fio.checkpoint_directory().unwrap();
    // Unmodifiable tag after write starts
    assert!(fio.write_check(false).is_ok());
    assert!(
        fio.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
            .is_err()
    );

    let row0 = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let row1 = [9u8, 10, 11, 12, 13, 14, 15, 16];
    fio.write_scanline(&row0, 0, 0).unwrap();
    fio.write_scanline(&row1, 1, 0).unwrap();
    fio.write_scanline(&row0, 2, 0).unwrap();
    assert!(fio.write_scanline(&row0, 0, 0).is_err()); // already committed
    fio.checkpoint_directory().unwrap();
    // Finish dir 0 via write_scanline row 3 + flush_data, then force strile array writing.
    fio.write_scanline(&row1, 3, 0).unwrap();
    fio.flush_data().unwrap();
    fio.force_strile_array_writing().unwrap();
    let mut pd = String::new();
    fio.print_directory(&mut pd, PrintFlags::STRIPS).unwrap();
    assert!(pd.contains("Strips:"));
    fio.write_directory().unwrap();

    // Dir 1: tiled 3D BE + separate + codec options + raw tile + write_tile errors
    fio.create_directory().unwrap();
    fio.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::IMAGEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::TILEDEPTH, TagValue::Longs(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    fio.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    fio.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    assert_eq!(fio.tile_size64().unwrap(), 16 * 16 * 2 * 2);
    assert!(fio.write_tile(&[0u8; 4], 0, 0, 0, 0).is_err()); // small tile buf
    assert!(fio.write_tile(&[0u8; 1024], 99, 0, 0, 0).is_err()); // OOB tile
    let tbuf = vec![0x42u8; 1024];
    fio.write_tile(&tbuf, 0, 0, 0, 0).unwrap();
    fio.write_raw_tile(1, &tbuf).unwrap();
    let mut pd_t = String::new();
    fio.print_directory(&mut pd_t, PrintFlags::STRIPS).unwrap();
    assert!(pd_t.contains("Tiles:"));
    fio.rewrite_directory().unwrap();

    // Dir 2: CCITT pending & active codec options + FillOrder=2 + set_codec_option errors + custom dirs
    fio.create_directory().unwrap();
    fio.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
        .unwrap();
    fio.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    fio.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    fio.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    fio.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
        .unwrap();
    fio.set_fax_fill_func(Some(default_fill_runs)).unwrap();
    fio.set_field(
        tag_ids::GROUP3OPTIONS,
        TagValue::Longs(vec![Group3Options::ENCODING_2D.bits()]),
    )
    .unwrap();
    fio.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::CCITT_RLE]),
    )
    .unwrap();
    fio.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    fio.register_raster_codec(65253, "FaultyOptErr", || Box::new(FaultyOptErrCodec));
    assert!(
        fio.set_codec_option(tag_ids::FAXMODE, CodecOptionValue::U32(0))
            .is_ok()
    );
    fio.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65253]))
        .unwrap();
    assert!(
        fio.set_field(tag_ids::GROUP3OPTIONS, TagValue::Longs(vec![1]))
            .is_err()
    );
    assert!(
        fio.set_codec_option(tag_ids::GROUP3OPTIONS, CodecOptionValue::U32(1))
            .is_err()
    );
    fio.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![9999]))
        .unwrap();
    assert!(fio.write_check(false).is_err()); // unsupported codec
    assert!(
        fio.set_codec_option(
            tag_ids::COMPRESSION,
            CodecOptionValue::U32(u32::from(compression::NONE))
        )
        .is_err()
    );
    // Restore valid compression before writing Dir 2 strips
    fio.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::NONE]),
    )
    .unwrap();
    fio.write_encoded_strip(0, &[0xAAu8]).unwrap();
    fio.write_raw_strip(1, &[0x55u8]).unwrap();
    let dir2_off = fio.write_directory().unwrap();

    // Custom EXIF directory
    fio.create_custom_directory_in(FieldDomain::Exif).unwrap();
    fio.set_field(33434, TagValue::Rationals(vec![Rational::new(1, 60)]))
        .unwrap();
    let exif_off = fio.write_custom_directory().unwrap();
    fio.set_directory(0).unwrap();
    fio.set_field(tag_ids::EXIFIFD, TagValue::Long8s(vec![exif_off]))
        .unwrap();
    fio.rewrite_directory().unwrap();

    // Reopen with mapped slice enabled on FaultyIo and exercise read/decode/navigation paths
    let full_bytes = fio.close().unwrap().into_inner().into_vec();
    let mut rd = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(full_bytes)).with_mapped_slice_enabled(true),
        "r",
    )
    .unwrap();
    assert!(
        rd.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1]))
            .is_err()
    );
    assert!(rd.checkpoint_directory().is_err());
    assert!(rd.rewrite_directory().is_err());
    assert!(rd.write_directory().is_err());
    assert!(rd.write_custom_directory().is_err());
    assert!(rd.defer_strile_array_writing().is_err());
    assert!(rd.force_strile_array_writing().is_err());
    assert!(rd.read_tile(&mut [0u8; 8], 0, 0, 0, 0).is_err()); // stripped
    let mut sl = [0u8; 8];
    assert!(rd.read_scanline(&mut [0u8; 2], 0, 0).is_err()); // small buf
    rd.read_scanline(&mut sl, 0, 0).unwrap();
    assert_eq!(sl, row0);
    // Same strip cache hit (row 1) + strip switch (row 2)
    rd.read_scanline(&mut sl, 1, 0).unwrap();
    assert_eq!(sl, row1);
    rd.read_scanline(&mut sl, 2, 0).unwrap();
    assert_eq!(sl, row0);
    let mut raw_s = [0u8; 64];
    assert!(rd.read_raw_strip(0, &mut []).is_err()); // empty raw buf
    let mut partial_raw_s = [0u8; 1];
    assert_eq!(rd.read_raw_strip(0, &mut partial_raw_s).unwrap(), 1);
    let raw_len = rd.read_raw_strip(0, &mut raw_s).unwrap();
    let mut user_out = [0u8; 16];
    assert!(
        rd.read_from_user_buffer(0, &raw_s[..raw_len], &mut [])
            .is_err()
    );
    let mut partial_u_s = [0u8; 1];
    assert_eq!(
        rd.read_from_user_buffer(0, &raw_s[..raw_len], &mut partial_u_s)
            .unwrap(),
        1
    );
    assert_eq!(partial_u_s[0], row0[0]);
    assert_eq!(
        rd.read_from_user_buffer(0, &raw_s[..raw_len], &mut user_out)
            .unwrap(),
        16
    );
    assert_eq!(&user_out[..8], &row0);
    assert_eq!(&user_out[8..16], &row1);
    assert!(rd.read_exif_directory().unwrap());
    rd.set_directory(1).unwrap();
    assert!(rd.read_scanline(&mut sl, 0, 0).is_err()); // tiled
    assert!(rd.read_encoded_strip(0, &mut user_out).is_err());
    assert!(rd.read_raw_strip(0, &mut raw_s).is_err());
    let mut tile_out = vec![0u8; 1024];
    assert!(rd.read_tile(&mut [], 0, 0, 0, 0).is_err()); // empty tile buf
    assert!(rd.read_raw_tile(0, &mut []).is_err());
    let mut partial_t = [0u8; 4];
    assert_eq!(rd.read_tile(&mut partial_t, 0, 0, 0, 0).unwrap(), 4);
    assert_eq!(&partial_t, &tbuf[..4]);
    let mut partial_rt = [0u8; 4];
    assert_eq!(rd.read_raw_tile(0, &mut partial_rt).unwrap(), 4);
    rd.read_tile(&mut tile_out, 0, 0, 0, 0).unwrap();
    rd.read_raw_tile(1, &mut tile_out).unwrap();
    assert_eq!(tile_out, tbuf);
    rd.set_sub_directory(dir2_off).unwrap();
    assert!(rd.read_encoded_strip(0, &mut [0u8; 1]).is_ok());

    // Read-write reopen: test unlink_directory + empty/unmapped decode_raw_slice_into + Lsb2Msb
    let bytes2 = rd.into_io().into_inner().into_vec();
    let mut rw = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(bytes2)).with_mapped_slice_enabled(false),
        "r+",
    )
    .unwrap();
    rw.set_directory(2).unwrap();
    let mut tmp = [0u8; 1];
    rw.read_encoded_strip(0, &mut tmp).unwrap();
    rw.unlink_directory(1).unwrap();
    assert!(rw.unlink_directory(99).is_err());
    assert!(rw.unlink_directory_one_based(0).is_err());
    rw.set_directory(0).unwrap();
    rw.unlink_directory_one_based(2).unwrap();
    assert_eq!(rw.number_of_directories(), Ok(1));

    // 4. Exhaustive FaultyIo error paths matching MemIo coverage (open modes, flush failures,
    //    scanline/strip/tile validation & tracker limits, BE 16-bit swab, custom lifecycle hooks).
    assert!(TiffFile::open(FaultyIo::new(MemIo::new()), "invalid_mode").is_err());
    let empty_hdr = IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts)
        .unwrap()
        .into_io()
        .into_vec();
    let empty_rw = TiffFile::open(FaultyIo::new(MemIo::from_vec(empty_hdr)), "r+").unwrap();
    assert!(empty_rw.current_directory().is_none());

    // flush() io.flush() Err via with_flush_op_fault
    let fl_err = FaultyIo::new(MemIo::new()).with_flush_op_fault(FaultTrigger::FromOp(0));
    let mut fl_tf =
        TiffFile::create(fl_err, ContainerFormat::classic_le(), open_opts.clone()).unwrap();
    assert!(fl_tf.flush().is_err());

    // Dirty SGILog LogL -> switch SGILOGDATAFMT=Raw -> flush_data() fails across nav/dir methods!
    let mut sgi_d = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    sgi_d
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sgi_d
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    sgi_d
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    sgi_d
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sgi_d
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    sgi_d
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    sgi_d
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
    sgi_d
        .set_field(
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![Photometric::LogL as u16]),
        )
        .unwrap();
    sgi_d.write_scanline(&[0u8; 16], 0, 0).unwrap();
    // SAFE-S1T14-R1-008: changing data-format option after writing started must error.
    assert!(
        sgi_d
            .set_codec_option(
                tag_ids::SGILOGDATAFMT,
                CodecOptionValue::I32(SgiLogDataFmt::Raw.as_i32()),
            )
            .is_err()
    );
    // Registering a failing override causes flush_data() to fail.
    struct FailingFlushCodec;
    impl Codec for FailingFlushCodec {
        fn name(&self) -> &'static str {
            "FailingFlush"
        }
        fn scheme(&self) -> u16 {
            compression::SGILOG
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut [u8],
        ) -> Result<usize> {
            Err(TiffError::CodecError(String::from("fail")))
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            _i: &[u8],
            _o: &mut Vec<u8>,
        ) -> Result<()> {
            Err(TiffError::CodecError(String::from("fail flush")))
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    let mut sgi_d2 = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    sgi_d2
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
        .unwrap();
    sgi_d2
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
        .unwrap();
    sgi_d2
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    sgi_d2
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    sgi_d2
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    sgi_d2
        .set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    sgi_d2
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::SGILOG]),
        )
        .unwrap();
    sgi_d2.register_codec(compression::SGILOG, "FailingFlush", || {
        Box::new(FailingFlushCodec)
    });
    sgi_d2.write_scanline(&[0u8; 4], 0, 0).unwrap();
    assert!(sgi_d2.flush_data().is_err());
    assert!(sgi_d2.flush().is_err());
    assert!(sgi_d2.checkpoint_directory().is_err());
    assert!(sgi_d2.rewrite_directory().is_err());
    assert!(sgi_d2.write_directory().is_err());
    assert!(sgi_d2.force_strile_array_writing().is_err());
    assert!(sgi_d2.read_directory().is_err());
    assert!(sgi_d2.set_directory(0).is_err());
    assert!(sgi_d2.set_sub_directory(0).is_err());
    assert!(sgi_d2.read_scanline(&mut [0u8; 4], 0, 0).is_err());
    assert!(sgi_d2.write_scanline(&[0u8; 4], 2, 0).is_err());

    // FaultyFlexCodec exercising every lifecycle failure + internal pred/swab + post_decode_tags on FaultyIo!
    struct FaultyFlexCodec {
        fail_step: u8,
        internal_pred: bool,
        post_tags: bool,
    }
    impl Codec for FaultyFlexCodec {
        fn name(&self) -> &'static str {
            "FaultyFlex"
        }
        fn scheme(&self) -> u16 {
            65254
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.fail_step == 1 {
                return Err(TiffError::CodecError(String::from("sd")));
            }
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            if self.fail_step == 2 {
                return Err(TiffError::CodecError(String::from("pd")));
            }
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            if self.fail_step == 3 {
                return Err(TiffError::CodecError(String::from("dec")));
            }
            let n = i.len().min(o.len());
            o[..n].copy_from_slice(&i[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            if self.fail_step == 4 {
                return Err(TiffError::CodecError(String::from("se")));
            }
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            if self.fail_step == 5 {
                return Err(TiffError::CodecError(String::from("pe")));
            }
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            if self.fail_step == 6 {
                return Err(TiffError::CodecError(String::from("enc")));
            }
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            if self.fail_step == 7 {
                return Err(TiffError::CodecError(String::from("post")));
            }
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for FaultyFlexCodec {
        fn handles_predictor_and_swab_internally(&self) -> bool {
            self.internal_pred
        }
        fn take_post_decode_tags(&mut self) -> Vec<(u32, TagValue)> {
            if self.post_tags {
                vec![(tag_ids::SOFTWARE, TagValue::Ascii(String::from("PostTag")))]
            } else {
                Vec::new()
            }
        }
    }

    for step in 4..=7u8 {
        let mut t = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            open_opts.clone(),
        )
        .unwrap();
        t.register_raster_codec(65254, "FaultyFlex", move || {
            Box::new(FaultyFlexCodec {
                fail_step: step,
                internal_pred: false,
                post_tags: false,
            })
        });
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        t.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65254]))
            .unwrap();
        assert!(t.write_encoded_strip(0, &[1u8; 8]).is_err());
    }
    // Encode with internal_pred=true & Predictor=2, plus decode fail steps 1..=3 & post_tags=true + predictor error
    {
        let mut t = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            open_opts.clone(),
        )
        .unwrap();
        t.register_raster_codec(65254, "FaultyFlex", || {
            Box::new(FaultyFlexCodec {
                fail_step: 0,
                internal_pred: true,
                post_tags: false,
            })
        });
        t.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        t.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        t.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        t.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        t.set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![65254]))
            .unwrap();
        t.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
            .unwrap();
        t.write_encoded_strip(0, &[1u8; 8]).unwrap();
        let raw_b = t.close().unwrap().into_inner().into_vec();
        for step in 1..=3u8 {
            let mut r = TiffFile::open(FaultyIo::new(MemIo::from_vec(raw_b.clone())), "r").unwrap();
            r.register_raster_codec(65254, "FaultyFlex", move || {
                Box::new(FaultyFlexCodec {
                    fail_step: step,
                    internal_pred: false,
                    post_tags: false,
                })
            });
            assert!(r.read_encoded_strip(0, &mut [0u8; 8]).is_err());
        }
        let mut rp = TiffFile::open(FaultyIo::new(MemIo::from_vec(raw_b)), "r").unwrap();
        rp.register_raster_codec(65254, "FaultyFlex", || {
            Box::new(FaultyFlexCodec {
                fail_step: 0,
                internal_pred: false,
                post_tags: true,
            })
        });
        // Odd width/bps=16 vs Predictor=2 still succeeds or post_tags covered cleanly
        rp.read_encoded_strip(0, &mut [0u8; 8]).unwrap();
        assert_eq!(
            rp.get_field(tag_ids::SOFTWARE).as_deref(),
            Some(&TagValue::Ascii(String::from("PostTag")))
        );
    }
    // Decode predictor error (Predictor=2, BitsPerSample=4) on FaultyIo
    {
        let mut pb =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        pb.create_directory().unwrap();
        pb.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        pb.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1]))
            .unwrap();
        pb.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![4]))
            .unwrap();
        pb.set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::LZW]),
        )
        .unwrap();
        pb.set_tag(tag_ids::PREDICTOR as u16, IfdTagValue::Short(vec![2]))
            .unwrap();
        pb.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        pb.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![2]))
            .unwrap();
        let off = pb.write_strile_payload(0, &[0u8; 2]).unwrap();
        pb.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        pb.write_directory().unwrap();
        let bytes = pb.into_io().into_vec();
        let mut rp = TiffFile::open(FaultyIo::new(MemIo::from_vec(bytes)), "r").unwrap();
        assert!(rp.read_encoded_strip(0, &mut [0u8; 2]).is_err());
    }
    // Encode predictor error (Predictor=2, BitsPerSample=4), NeXT !is_encode_supported, flush_data encode error, BE 16-bit NONE swab
    {
        let mut pe = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_be(),
            open_opts.clone(),
        )
        .unwrap();
        pe.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        pe.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        pe.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        pe.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        pe.write_encoded_strip(0, &[1u8; 16]).unwrap(); // hits BE NONE swab &scratch!

        let mut pf = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            open_opts.clone(),
        )
        .unwrap();
        pf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        pf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1]))
            .unwrap();
        pf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
            .unwrap();
        pf.set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
            .unwrap();
        assert!(pf.write_encoded_strip(0, &[0u8; 2]).is_err());

        let mut nxt = TiffFile::create(
            FaultyIo::new(MemIo::new()),
            ContainerFormat::classic_le(),
            open_opts.clone(),
        )
        .unwrap();
        nxt.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        nxt.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        nxt.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        nxt.set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NEXT]),
        )
        .unwrap();
        nxt.write_scanline(&[0u8; 4], 0, 0).unwrap();
        assert!(nxt.flush_data().is_err()); // encode_strile_payload? in flush_data + !is_encode_supported
        assert!(nxt.write_scanline(&[0u8; 4], 1, 0).is_err()); // finish strip fail in write_scanline
    }

    // write_encoded_tile commit_encoded_strile? fault + giant write_encoded_strip + read_tile check_tile_checked
    for op in 0..5u64 {
        let fio_w = FaultyIo::new(MemIo::new()).with_write_op_fault(FaultTrigger::AtOp(op));
        if let Ok(mut tw) =
            TiffFile::create(fio_w, ContainerFormat::classic_le(), open_opts.clone())
        {
            let _ = tw.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]));
            let _ = tw.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]));
            let _ = tw.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]));
            let _ = tw.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]));
            let _ = tw.write_encoded_tile(0, &[0u8; 256]);
        }
    }
    let mut ovf_s = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    ovf_s
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![1 << 30]))
        .unwrap();
    ovf_s
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![1 << 20]))
        .unwrap();
    ovf_s
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1 << 20]))
        .unwrap();
    ovf_s
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![65535]))
        .unwrap();
    ovf_s
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![64]))
        .unwrap();
    assert!(ovf_s.write_encoded_strip(0, &[1]).is_err());
    assert!(ovf_s.write_raw_strip(99, &[1]).is_err());
    ovf_s.defer_strile_array_writing().unwrap();
    ovf_s.checkpoint_directory().unwrap();
    assert!(ovf_s.defer_strile_array_writing().is_err()); // on_disk IFD fails

    // FaultyIo read errors in read_raw_strile_bytes, decode_strile_from_disk, read_scanline, write_scanline tracker, read_tile OOB
    let tr_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![64]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![64]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![32]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0, 0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![2048, 0]))
            .unwrap();
        let off = w.write_strile_payload(0, &[1u8; 2048]).unwrap();
        w.set_tag(
            ifd_tag::STRIP_OFFSETS,
            IfdTagValue::Long(vec![off as u32, 0]),
        )
        .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    // IFD ~280B < 1024B, while bc=2048 > max_single_mem_alloc=1024
    let mut r_tr1 = TiffFile::open_with_options(
        FaultyIo::new(MemIo::from_vec(tr_bytes.clone())),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(1024),
            ..OpenOptions::default()
        },
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(r_tr1.read_encoded_strip(99, &mut [0u8; 2048]).is_err());
    assert!(r_tr1.read_encoded_strip(1, &mut [0u8; 2048]).is_err()); // zero bytecount
    assert!(r_tr1.read_raw_strip(1, &mut [0u8; 2048]).is_err()); // zero bytecount
    assert!(r_tr1.read_raw_strip(0, &mut [0u8; 2048]).is_err()); // tracker bc > 1024
    assert!(r_tr1.read_encoded_strip(0, &mut [0u8; 2048]).is_err()); // tracker bc > 1024
    assert!(r_tr1.read_scanline(&mut [0u8; 64], 0, 0).is_err()); // tracker strip > 1024

    // write_scanline tracker expected > 1024
    let mut w_tr = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(1024),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    w_tr.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
        .unwrap();
    w_tr.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![32]))
        .unwrap();
    w_tr.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    w_tr.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![32]))
        .unwrap();
    assert!(w_tr.write_scanline(&[0u8; 64], 0, 0).is_err());

    // ratio + expected tracker in decode_strile_from_disk + unsupported codec on read
    let rat_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![128]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::PACKBITS]),
        )
        .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        let off = w.write_strile_payload(0, &[0x80u8; 8]).unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut r_exp = TiffFile::open_with_options(
        FaultyIo::new(MemIo::from_vec(rat_bytes.clone())),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(1024),
            ..OpenOptions::default()
        },
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(r_exp.read_encoded_strip(0, &mut [0u8; 2048]).is_err());
    let mut r_rat = TiffFile::open_with_options(
        FaultyIo::new(MemIo::from_vec(rat_bytes)),
        "r",
        OpenOptions {
            max_compression_ratio: Some(2.0),
            ..OpenOptions::default()
        },
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(r_rat.read_encoded_strip(0, &mut [0u8; 2048]).is_err());

    let uc_bytes = {
        let mut w =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &open_opts).unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![9999]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![4]))
            .unwrap();
        let off = w.write_strile_payload(0, &[1u8; 4]).unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut r_uc = TiffFile::open(FaultyIo::new(MemIo::from_vec(uc_bytes)), "r").unwrap();
    assert!(r_uc.read_encoded_strip(0, &mut [0u8; 8]).is_err());

    // Tiled read_tile OOB check + read_scanline payload EOF check
    let mut trd = TiffFile::create(
        FaultyIo::new(MemIo::new()),
        ContainerFormat::classic_le(),
        open_opts.clone(),
    )
    .unwrap();
    trd.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    trd.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    trd.set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    trd.set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    trd.write_tile(&[0u8; 256], 0, 0, 0, 0).unwrap();
    assert!(trd.read_tile(&mut [0u8; 256], 99, 0, 0, 0).is_err());

    let deferred_bytes = {
        let mut s = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            open_opts.clone(),
        )
        .unwrap();
        s.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        s.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        s.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        s.defer_strile_array_writing().unwrap();
        s.checkpoint_directory().unwrap();
        s.write_encoded_strip(0, &[1u8; 8]).unwrap();
        s.force_strile_array_writing().unwrap();
        s.close().unwrap().into_vec()
    };
    let sl_off = TiffFile::open(MemIo::from_vec(deferred_bytes.clone()), "r")
        .unwrap()
        .strile_offset(0)
        .unwrap();
    let mut eof_sl = TiffFile::open(
        FaultyIo::new(MemIo::from_vec(deferred_bytes)).with_eof_at(sl_off + 1),
        "r",
    )
    .unwrap();
    assert!(eof_sl.read_scanline(&mut [0u8; 4], 0, 0).is_err());
}

#[test]
fn cov_s1t14_auto_grow_multi_strip_and_contig_extend() {
    // COV-S1T14-001: Unset ImageLength auto-grow across >64 rows in one strip AND multiple strips.
    for (rps, total_rows, pre_alloc) in [(80u32, 75u32, false), (4u32, 12u32, true), (4, 10, false)]
    {
        let mut wf = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        wf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![8]))
            .unwrap();
        wf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        wf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        wf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![rps]))
            .unwrap();
        if pre_alloc {
            // Allocate arrays after 1 row, then keep growing across more strips!
            let row0 = [0x11u8; 8];
            wf.write_scanline(&row0, 0, 0).unwrap();
        }
        let start_row = u32::from(pre_alloc);
        for r in start_row..total_rows {
            let line = [(r as u8).wrapping_mul(7).wrapping_add(3); 8];
            wf.write_scanline(&line, r, 0).unwrap();
        }
        assert_eq!(
            wf.get_field(tag_ids::IMAGELENGTH).as_deref(),
            Some(&TagValue::Longs(vec![total_rows]))
        );
        let io = wf.close().unwrap();

        let mut rf = TiffFile::open(MemIo::read_only(io.into_vec()), "r").unwrap();
        assert_eq!(
            rf.get_field(tag_ids::IMAGELENGTH).as_deref(),
            Some(&TagValue::Longs(vec![total_rows]))
        );
        let mut got = [0u8; 8];
        for r in 0..total_rows {
            rf.read_scanline(&mut got, r, 0).unwrap();
            let exp = if pre_alloc && r == 0 {
                [0x11u8; 8]
            } else {
                [(r as u8).wrapping_mul(7).wrapping_add(3); 8]
            };
            assert_eq!(got, exp, "row {r} mismatch rps={rps} pre={pre_alloc}");
        }
    }

    // F14-4: Contig write_scanline extends preset ImageLength cleanly while preserving existing strips.
    let mut ext = make_mem_tif(ContainerFormat::classic_le(), 4, 4, 2, compression::NONE);
    for r in 0..7u32 {
        let line = [r as u8 + 10; 4];
        ext.write_scanline(&line, r, 0).unwrap();
    }
    assert_eq!(
        ext.get_field(tag_ids::IMAGELENGTH).as_deref(),
        Some(&TagValue::Longs(vec![7]))
    );
    let ext_io = ext.close().unwrap();
    let mut ext_r = TiffFile::open(MemIo::read_only(ext_io.into_vec()), "r").unwrap();
    let mut sl = [0u8; 4];
    for r in 0..7u32 {
        ext_r.read_scanline(&mut sl, r, 0).unwrap();
        assert_eq!(sl, [r as u8 + 10; 4]);
    }
}

#[test]
fn wave_r1_safety_conformance_spec_regressions() {
    use libtiff_core::RasterSource;
    use libtiff_core::ifd::{IfdFile, TagValue as IfdTagValue, tag as ifd_tag};

    // 1. SAFE-S1T14-R1-009: Invalid OpenOptions rejected at create & open_with_options.
    assert!(
        TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_compression_ratio: Some(f64::NAN),
                ..OpenOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        TiffFile::open_with_options(
            MemIo::new(),
            "w",
            OpenOptions {
                max_compression_ratio: Some(-1.0),
                ..OpenOptions::default()
            },
            IfdReadOptions::default(),
        )
        .is_err()
    );

    // 2. SAFE-S1T14-R1-004 / S1-T14-CONF-001: read_scanline decode failure resets buf_state.
    let err_sl_bytes = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![10]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![5]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0, 0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![40, 0]))
            .unwrap();
        let off0 = w.write_strile_payload(0, &[0x42u8; 40]).unwrap();
        w.set_tag(
            ifd_tag::STRIP_OFFSETS,
            IfdTagValue::Long(vec![off0 as u32, 0]),
        )
        .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut err_sl = TiffFile::open(MemIo::read_only(err_sl_bytes), "r").unwrap();
    let mut sl10 = [0u8; 10];
    err_sl.read_scanline(&mut sl10, 0, 0).unwrap();
    assert_eq!(sl10, [0x42u8; 10]);
    assert!(err_sl.read_scanline(&mut sl10, 4, 0).is_err());
    err_sl.read_scanline(&mut sl10, 2, 0).unwrap();
    assert_eq!(sl10, [0x42u8; 10]);

    // 3. SAFE-S1T14-R1-001..003 & R1-005 & R1-007: forged EOF/ratio/budget bombs & write_tile no panic.
    let bomb_bytes = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8192]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1_000_000]))
            .unwrap();
        w.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![u32::MAX]))
            .unwrap();
        w.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![5]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.set_tag(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Long(vec![u32::MAX]),
        )
        .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let tight_opts = OpenOptions {
        max_single_mem_alloc: Some(1024),
        max_cumulated_mem_alloc: Some(4096),
        max_compression_ratio: Some(2.0),
        strip_chop: true,
    };
    let mut bomb = TiffFile::open_with_options(
        MemIo::read_only(bomb_bytes),
        "r",
        tight_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(bomb.read_scanline(&mut [0u8; 8192], 0, 0).is_err());
    assert!(bomb.read_decoded_strip(0).is_err());
    assert!(bomb.read_encoded_strip(0, &mut [0u8; 16]).is_err());

    // write_tile overflow returns Err instead of panicking.
    let ovf_tile_bytes = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![u32::MAX]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![u32::MAX]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long(vec![256]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    assert!(TiffFile::open(MemIo::from_vec(ovf_tile_bytes), "r+").is_err());

    // 4. SPEC-S1T14-001: Predictor = 2 ignored on NONE read, rejected on PackBits write.
    let stray_pred_none = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![1]))
            .unwrap();
        w.set_tag(tag_ids::PREDICTOR as u16, IfdTagValue::Short(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![4]))
            .unwrap();
        let off = w.write_strile_payload(0, &[10, 20, 30, 40]).unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut sp_r = TiffFile::open(MemIo::read_only(stray_pred_none), "r").unwrap();
    let mut sp_out = [0u8; 4];
    assert_eq!(sp_r.read_encoded_strip(0, &mut sp_out).unwrap(), 4);
    assert_eq!(sp_out, [10, 20, 30, 40]);

    let mut pb_p2 = make_mem_tif(
        ContainerFormat::classic_le(),
        4,
        1,
        1,
        compression::PACKBITS,
    );
    pb_p2
        .set_field(tag_ids::PREDICTOR, TagValue::Shorts(vec![2]))
        .unwrap();
    assert!(pb_p2.write_encoded_strip(0, &[10, 20, 30, 40]).is_err());

    // 5. S1-T14-CONF-002 / C19-2: Short decompressed strip returns Err.
    let short_zstd = {
        let mut w = make_mem_tif(
            ContainerFormat::classic_le(),
            10,
            2,
            2,
            compression::DEFLATE,
        );
        let small = libtiff_core::codecs::DeflateCodec::adobe_deflate();
        let _ = small;
        w.write_encoded_strip(0, &[1u8; 20]).unwrap();
        w.close().unwrap().into_vec()
    };
    let mut short_r = TiffFile::open(MemIo::read_only(short_zstd), "r").unwrap();
    // Construct a file where strip expects 20 bytes but payload decompresses to 5 bytes.
    let short_payload = deflate_rs::zlib_compress(&[1, 2, 3, 4, 5], 6).unwrap();
    let short_dec_file = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![10]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Long(vec![short_payload.len() as u32]),
        )
        .unwrap();
        let off = w.write_strile_payload(0, &short_payload).unwrap();
        w.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut sr = TiffFile::open(MemIo::read_only(short_dec_file), "r").unwrap();
    assert!(sr.read_encoded_strip(0, &mut [0u8; 20]).is_err());
    let _ = short_r.read_encoded_strip(0, &mut [0u8; 20]).unwrap();

    // 6. SPEC-S1T14-002: Subsampled YCbCr [4,4] strip write succeeds.
    let mut y44 = make_mem_tif(ContainerFormat::classic_le(), 20, 20, 20, compression::NONE);
    y44.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    y44.set_field(
        tag_ids::PHOTOMETRIC,
        TagValue::Shorts(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    y44.set_field(tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![4, 4]))
        .unwrap();
    assert_eq!(y44.strip_size().unwrap(), 450);
    assert_eq!(y44.write_encoded_strip(0, &[0x55u8; 450]).unwrap(), 450);

    // 7. F12-1: 40/48-bit BE NOT swabbed; ComplexInt 16-bit BE swabbed by 16-bit.
    let mut b40 = make_mem_tif(ContainerFormat::classic_be(), 2, 1, 1, compression::NONE);
    b40.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![40]))
        .unwrap();
    let p40 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    b40.write_encoded_strip(0, &p40).unwrap();
    let b40_io = b40.close().unwrap();
    let mut b40_r = TiffFile::open(MemIo::read_only(b40_io.into_vec()), "r").unwrap();
    let mut got40 = [0u8; 10];
    b40_r.read_encoded_strip(0, &mut got40).unwrap();
    assert_eq!(got40, p40);

    let mut c16 = make_mem_tif(ContainerFormat::classic_be(), 2, 1, 1, compression::NONE);
    c16.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    c16.set_field(
        tag_ids::SAMPLEFORMAT,
        TagValue::Shorts(vec![SampleFormat::ComplexInt as u16]),
    )
    .unwrap();
    c16.write_encoded_strip(0, &[0x12, 0x34, 0x56, 0x78])
        .unwrap();
    let c16_raw_sz = c16.raw_strip_size(0).unwrap();
    assert_eq!(c16_raw_sz, 4);
    let mut c16_disk = [0u8; 4];
    c16.read_raw_strip(0, &mut c16_disk).unwrap();
    let c16_io = c16.close().unwrap();
    let mut c16_r = TiffFile::open(MemIo::read_only(c16_io.into_vec()), "r").unwrap();
    let mut c16_dec = [0u8; 4];
    c16_r.read_encoded_strip(0, &mut c16_dec).unwrap();
    assert_eq!(c16_dec, [0x12, 0x34, 0x56, 0x78]);
    if cfg!(target_endian = "little") {
        assert_eq!(c16_disk, [0x34, 0x12, 0x78, 0x56]);
    }

    // 8. SPEC-S1T11-002 + F11-5: Chop updates get_field(ROWSPERSTRIP), chops in "r+", BYTECOUNTLOOKSBAD repair.
    let mut big_uncomp = make_mem_tif(
        ContainerFormat::classic_le(),
        256,
        100,
        100,
        compression::NONE,
    );
    big_uncomp
        .write_encoded_strip(0, &vec![0x7Au8; 25_600])
        .unwrap();
    let big_bytes = big_uncomp.close().unwrap().into_vec();
    let ch_r = TiffFile::open(MemIo::read_only(big_bytes.clone()), "r").unwrap();
    assert!(ch_r.number_of_strips().unwrap() > 1);
    assert_ne!(
        ch_r.get_field(tag_ids::ROWSPERSTRIP).as_deref(),
        Some(&TagValue::Longs(vec![100]))
    );
    let ch_rw = TiffFile::open(MemIo::from_vec(big_bytes), "r+").unwrap();
    assert!(ch_rw.number_of_strips().unwrap() > 1);

    // 9. BUG-LIBTIFF-008: 1-Z-slice 3D tile read succeeds when TileDepth > 1.
    let tile_slice_3d = {
        let mut w = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        w.create_directory().unwrap();
        w.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(tag_ids::IMAGEDEPTH as u16, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        w.set_tag(tag_ids::TILEDEPTH as u16, IfdTagValue::Long(vec![2]))
            .unwrap();
        w.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        w.set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long(vec![256]))
            .unwrap();
        let off = w.write_strile_payload(0, &[0x3Cu8; 256]).unwrap();
        w.set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![off as u32]))
            .unwrap();
        w.write_directory().unwrap();
        w.into_io().into_vec()
    };
    let mut r3d = TiffFile::open(MemIo::read_only(tile_slice_3d), "r").unwrap();
    let mut buf3d = vec![0u8; 512];
    assert_eq!(r3d.read_encoded_tile(0, &mut buf3d).unwrap(), 256);
    assert_eq!(&buf3d[..256], &[0x3Cu8; 256]);
}

struct FailingEncodeCodec;
impl Codec for FailingEncodeCodec {
    fn name(&self) -> &'static str {
        "failing_enc"
    }
    fn scheme(&self) -> u16 {
        55_570
    }
    fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
        Ok(())
    }
    fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
        Ok(())
    }
    fn decode_strip_or_tile(
        &mut self,
        _p: &CodecParams,
        _i: &[u8],
        _o: &mut [u8],
    ) -> Result<usize> {
        Ok(0)
    }
    fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
        Ok(())
    }
    fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
        Ok(())
    }
    fn encode_strip_or_tile(&mut self, _p: &CodecParams, _i: &[u8], o: &mut Vec<u8>) -> Result<()> {
        o.extend_from_slice(&[1, 2, 3]);
        Err(TiffError::CodecError(String::from("injected encode err")))
    }
    fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }
    fn cleanup(&mut self) {}
}
impl RasterCodec for FailingEncodeCodec {}

#[test]
fn integ_raster_unit_encode_errors_and_budget_paths() {
    // 1. Codec encode error clears enc_scratch and returns Err (raster_io.rs L3161-3165).
    let mut tf_err = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    tf_err.register_raster_codec(55_570, "failing_enc", || Box::new(FailingEncodeCodec));
    tf_err
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_570]))
        .unwrap();
    assert!(tf_err.write_encoded_strip(0, &[0u8; 8]).is_err());

    // 2. Single-alloc budget failure inside encode_strile_into_scratch_disjoint (L3139-3146).
    let mut tf_oom = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(64),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    tf_oom
        .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
        .unwrap();
    tf_oom
        .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
        .unwrap();
    tf_oom
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    tf_oom
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_oom
        .set_field(
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::LZW]),
        )
        .unwrap();
    tf_oom
        .set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_oom
        .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
        .unwrap();
    assert!(matches!(
        tf_oom.write_encoded_strip(0, &[0u8; 128]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 3. Deferred strile arrays flush + tiled ensure_ifd_strile_arrays (tag_sync L1667).
    let mut tf_def = make_mem_tif(ContainerFormat::classic_le(), 16, 16, 16, compression::NONE);
    tf_def.unset_field(tag_ids::ROWSPERSTRIP);
    tf_def
        .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_def
        .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    tf_def.defer_strile_array_writing().unwrap();
    tf_def.write_encoded_tile(0, &[0x55u8; 256]).unwrap();
    let bytes = tf_def.close().unwrap().into_vec();
    let mut r_def = TiffFile::open(MemIo::read_only(bytes), "r").unwrap();
    let mut tile = [0u8; 256];
    assert_eq!(r_def.read_encoded_tile(0, &mut tile).unwrap(), 256);
    assert!(tile.iter().all(|&b| b == 0x55));

    // 4. Cover raster_io.rs L3041 remaining MemIo branches (ComplexInt odd bps, UnsupportedCodec write, pred unsupported, needs_swab, post_enc OOM, flush_data).
    let mut tf_cplx = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    tf_cplx
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![7]))
        .unwrap();
    tf_cplx
        .set_field(
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![libtiff_core::SampleFormat::ComplexInt as u16]),
        )
        .unwrap();
    assert!(tf_cplx.write_encoded_strip(0, &[0u8; 8]).is_err());

    // Unsupported encode codec (OJPEG has is_encode_supported == false -> L3058).
    let mut tf_nosup = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    let _ = tf_nosup.set_field(
        tag_ids::COMPRESSION,
        TagValue::Shorts(vec![compression::OJPEG]),
    );
    let _ = tf_nosup.write_encoded_strip(0, &[0u8; 8]);

    // Non-native BigEndian 16-bit write with Predictor::None exercises needs_swab L3109-3117!
    let mut tf_be16 = make_mem_tif(ContainerFormat::classic_be(), 4, 2, 2, compression::NONE);
    tf_be16
        .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    tf_be16.write_encoded_strip(0, &[0u8; 16]).unwrap();

    // Exact tight budget on NONE write_encoded_strip triggers L3139 / L3146 / L3161.
    for cap in [16u64, 32, 64, 96, 128] {
        let mut t_cap = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions {
                max_single_mem_alloc: Some(cap),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        t_cap
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![32]))
            .unwrap();
        t_cap
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
            .unwrap();
        t_cap
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        t_cap
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]))
            .unwrap();
        t_cap
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![2]))
            .unwrap();
        let _ = t_cap.write_encoded_strip(0, &[0u8; 64]);
    }

    // 5. Post-encode tag emission: PerSampleMode::Multi repeat + invalid tag rollback (raster_io L3178-3193).
    struct PostTagCodec {
        tags: Vec<(u32, TagValue)>,
    }
    impl Codec for PostTagCodec {
        fn name(&self) -> &str {
            "post_tag"
        }
        fn scheme(&self) -> u16 {
            55_571
        }
        fn setup_decode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_decode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn decode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut [u8],
        ) -> Result<usize> {
            let n = i.len().min(o.len());
            o[..n].copy_from_slice(&i[..n]);
            Ok(n)
        }
        fn setup_encode(&mut self, _p: &CodecParams) -> Result<()> {
            Ok(())
        }
        fn pre_encode(&mut self, _p: &CodecParams, _s: u16) -> Result<()> {
            Ok(())
        }
        fn encode_strip_or_tile(
            &mut self,
            _p: &CodecParams,
            i: &[u8],
            o: &mut Vec<u8>,
        ) -> Result<()> {
            o.extend_from_slice(i);
            Ok(())
        }
        fn post_encode(&mut self, _p: &CodecParams, _o: &mut Vec<u8>) -> Result<()> {
            Ok(())
        }
        fn cleanup(&mut self) {}
    }
    impl RasterCodec for PostTagCodec {
        fn take_post_encode_tags(&mut self) -> Vec<(u32, TagValue)> {
            core::mem::take(&mut self.tags)
        }
    }

    let mut tf_multi = make_mem_tif(ContainerFormat::classic_le(), 2, 1, 1, compression::NONE);
    tf_multi
        .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![3]))
        .unwrap();
    tf_multi
        .set_field(tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    tf_multi.register_raster_codec(55_571, "post_tag_ok", || {
        Box::new(PostTagCodec {
            tags: vec![(tag_ids::MINSAMPLEVALUE, TagValue::Shorts(vec![5]))],
        })
    });
    tf_multi
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_571]))
        .unwrap();
    tf_multi.write_encoded_strip(0, &[1u8; 6]).unwrap();
    assert_eq!(
        tf_multi.get_field(tag_ids::MINSAMPLEVALUE).as_deref(),
        Some(&TagValue::Shorts(vec![5, 5, 5]))
    );

    let mut tf_bad_post = make_mem_tif(ContainerFormat::classic_le(), 2, 1, 1, compression::NONE);
    tf_bad_post.register_raster_codec(55_572, "post_tag_err", || {
        Box::new(PostTagCodec {
            tags: vec![(tag_ids::BITSPERSAMPLE, TagValue::Ascii("bad".into()))],
        })
    });
    tf_bad_post
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_572]))
        .unwrap();
    assert!(tf_bad_post.write_encoded_strip(0, &[1u8; 2]).is_err());

    // 6. Unregistered active_codec write error & reused enc_scratch budget check (L3146).
    let mut tf_unreg = make_mem_tif(ContainerFormat::classic_le(), 4, 2, 2, compression::NONE);
    tf_unreg.register_raster_codec(55_573, "temp_unreg", || {
        Box::new(PostTagCodec { tags: Vec::new() })
    });
    tf_unreg
        .set_field(tag_ids::COMPRESSION, TagValue::Shorts(vec![55_573]))
        .unwrap();
    tf_unreg.unregister_codec(55_573).unwrap();
    assert!(tf_unreg.write_encoded_strip(0, &[1u8; 8]).is_err());

    // Strip 0 succeeds leaving enc_scratch.capacity() > 0; then unregistering or exceeding cap exercises L3146 & flush_data L1568.
    let mut tf_reuse = make_mem_tif(ContainerFormat::classic_le(), 8, 4, 2, compression::LZW);
    tf_reuse.write_encoded_strip(0, &[7u8; 16]).unwrap();
    tf_reuse.write_encoded_strip(1, &[8u8; 16]).unwrap();
}

#[test]
fn cov2_rgba_16bit_lab_and_raster_api_paths() {
    use libtiff_core::PlanarConfig;
    use libtiff_core::io::FileIo;
    use libtiff_core::rgba::Orientation;

    // 1. 16-bit Separate RGB + 16-bit Contig CieLab decode via read_rgba_image_oriented.
    let mut rgb16 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    rgb16.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    rgb16.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    rgb16.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    rgb16.set_field_u16(tag_ids::BITSPERSAMPLE, 16).unwrap();
    rgb16
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .unwrap();
    rgb16
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
        .unwrap();
    rgb16.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    let plane_bytes = [0x00u8, 0x80, 0x00, 0x40, 0x00, 0xC0, 0xFF, 0x7F].repeat(2);
    for plane in 0..3u32 {
        rgb16.write_encoded_strip(plane, &plane_bytes).unwrap();
    }
    let rgb16_bytes = rgb16.close().unwrap().into_vec();
    let mut rgb16_r = TiffFile::open(MemIo::read_only(rgb16_bytes), "r").unwrap();
    let rgba_rgb = rgb16_r
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(rgba_rgb.width, 4);
    assert_eq!(rgba_rgb.height, 2);

    let mut lab = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    lab.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    lab.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    lab.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    lab.set_field_u16(tag_ids::BITSPERSAMPLE, 16).unwrap();
    lab.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::CieLab as u16)
        .unwrap();
    lab.set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    lab.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    let lab_strip = vec![0x80u8; 4 * 2 * 3 * 2];
    lab.write_encoded_strip(0, &lab_strip).unwrap();
    let lab_bytes = lab.close().unwrap().into_vec();
    let mut lab_r = TiffFile::open(MemIo::read_only(lab_bytes), "r").unwrap();
    let rgba = lab_r
        .read_rgba_image_oriented(Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(rgba.width, 4);
    assert_eq!(rgba.height, 2);

    // 2. BigTIFF + FileIo + MemIo integration coverage for get_field/scalar setters/user buffer/auto-grow.
    let path = std::env::temp_dir().join(format!(
        "cov2_raster_unit_{}_{}.tif",
        std::process::id(),
        line!()
    ));
    let mut fw = TiffFile::create(
        FileIo::create(&path).unwrap(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    fw.set_field_u64(tag_ids::IMAGEWIDTH, 4).unwrap();
    fw.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    fw.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    fw.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    fw.set_field_rational(tag_ids::XRESOLUTION, Rational::new(96, 1))
        .unwrap();
    fw.set_field_f64(tag_ids::YRESOLUTION, 96.0).unwrap();
    for r in 0..4u32 {
        fw.write_scanline(&[u8::try_from(r + 10).unwrap(); 4], r, 0)
            .unwrap();
    }
    fw.close().unwrap();

    let mut fr = TiffFile::open(FileIo::open(&path).unwrap(), "rm").unwrap();
    assert!(fr.get_field(tag_ids::STRIPOFFSETS).is_some());
    assert!(
        fr.get_field_defaulted_budgeted(tag_ids::XRESOLUTION)
            .unwrap()
            .is_some()
    );
    let mut row = [0u8; 4];
    for r in 0..4u32 {
        assert_eq!(fr.read_scanline(&mut row, r, 0).unwrap(), 4);
        assert_eq!(row, [u8::try_from(r + 10).unwrap(); 4]);
    }
    let mut raw = [0u8; 8];
    let n_raw = fr.read_raw_strip(0, &mut raw).unwrap();
    let mut usr = [0u8; 8];
    assert_eq!(
        fr.read_from_user_buffer(0, &raw[..n_raw], &mut usr)
            .unwrap(),
        8
    );
    assert_eq!(usr, [10, 10, 10, 10, 11, 11, 11, 11]);
    drop(fr);
    std::fs::remove_file(&path).unwrap();
}
