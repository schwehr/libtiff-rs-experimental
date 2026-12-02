// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Targeted Slice B coverage tests for `tags/*`, `tag_sync`, and `ifd/*`.

#![forbid(unsafe_code)]

use core::fmt;
use std::sync::Arc;

use libtiff_core::common::{
    AllocTracker, ByteOrder, FillOrder, HeaderKind, OpenOptions, PredictorKind, Result,
    SampleFormat, TiffDataType, TiffIo,
};
use libtiff_core::ifd::{
    ContainerFormat, EntryWriteRecord, Ifd, IfdFile, IfdNodeSpec, IfdReadOptions, MemIo,
    StrileKind, TagValue as IfdTagValue, WrittenIfd, patch_strile_arrays_in_place, read_ifd_at,
    read_ifd_tree, scan_ifd_chain, tag as ifd_tag, try_update_ifd_in_place, write_ifd_at,
    write_ifd_tree,
};
use libtiff_core::strile::StrileLayout;
use libtiff_core::tag_sync::{
    RasterOpenMode, ensure_ifd_strile_arrays, load_ifd_into_state, sync_layout_from_store,
    sync_state_to_ifd_file, tag_value_to_codec_option, validate_and_stage_layout_tag,
};
use libtiff_core::tags::{
    CatalogGroup, FieldCount, FieldDomain, FieldInfo, FieldRegistry, PerSampleMode, PrintFlags,
    Rational, SetGetType, TagExtenderChain, TagStore, TagValue, entry_byte_len, fits_inline,
    format_directory, is_floating_point, is_rational, is_signed_integer, is_unsigned_integer,
    print_directory, tag_ids,
};

struct FailingWriter {
    remaining: usize,
}

impl fmt::Write for FailingWriter {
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

struct NoMmapIo(MemIo);

impl TiffIo for NoMmapIo {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.0.read_at(offset, buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
        self.0.write_at(offset, buf)
    }

    fn len(&self) -> Result<u64> {
        self.0.len()
    }

    fn truncate(&mut self, len: u64) -> Result<()> {
        self.0.truncate(len)
    }

    fn flush(&mut self) -> Result<()> {
        self.0.flush()
    }
}

#[test]
fn tags_values_registry_and_types_edge_paths() {
    let mut reg = FieldRegistry::default();
    let shared = FieldRegistry::shared_full();
    assert!(shared.find_field(tag_ids::IMAGEWIDTH, None).is_some());

    let mut chain = TagExtenderChain::new();
    assert!(chain.is_empty());
    assert_eq!(chain.len(), 0);
    chain.push(Arc::new(|r: &mut FieldRegistry| {
        r.merge_field_info(&[FieldInfo::custom(
            65200,
            "ChainTag",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            true,
        )]);
    }));
    assert!(!chain.is_empty());
    assert_eq!(chain.len(), 1);
    chain.apply(&mut reg);
    assert_eq!(reg.field_with_tag(65200).unwrap().name(), "ChainTag");

    assert_eq!(FieldCount::from_c_i16(0), Some(FieldCount::Zero));
    assert_eq!(FieldCount::from_c_i16(-1), Some(FieldCount::Variable));
    assert_eq!(
        FieldCount::from_c_i16(-2),
        Some(FieldCount::SamplesPerPixel)
    );
    assert_eq!(FieldCount::from_c_i16(-3), Some(FieldCount::Variable2));
    assert_eq!(FieldCount::from_c_i16(3), Some(FieldCount::Fixed(3)));
    assert_eq!(FieldCount::from_c_i16(-4), None);

    let pseudo = FieldInfo::new_static(
        65536,
        "Pseudo",
        TiffDataType::NoType,
        FieldCount::Zero,
        FieldCount::Zero,
        false,
        SetGetType::Uint32,
        true,
        0,
        FieldDomain::Codec,
        CatalogGroup::Codec(0),
    );
    assert!(pseudo.is_pseudo_tag());
    assert!(!reg.field_with_tag(256).unwrap().is_pseudo_tag());

    assert!(is_unsigned_integer(TiffDataType::Byte));
    assert!(!is_unsigned_integer(TiffDataType::SByte));
    assert!(is_signed_integer(TiffDataType::SLong8));
    assert!(!is_signed_integer(TiffDataType::Long8));
    assert!(is_floating_point(TiffDataType::Float));
    assert!(!is_floating_point(TiffDataType::Long));
    assert!(is_rational(TiffDataType::Rational));
    assert!(is_rational(TiffDataType::SRational));
    assert!(!is_rational(TiffDataType::Double));
    assert_eq!(entry_byte_len(TiffDataType::Short, 4), Some(8));
    assert_eq!(entry_byte_len(TiffDataType::NoType, 4), None);
    assert!(fits_inline(TiffDataType::Short, 2, HeaderKind::Classic));
    assert!(!fits_inline(TiffDataType::Short, 3, HeaderKind::Classic));
    assert!(fits_inline(TiffDataType::Short, 4, HeaderKind::BigTiff));

    let mut store = TagStore::default();
    // MultiAscii embedded NUL rejection
    assert!(
        store
            .set_field(
                &mut reg,
                tag_ids::INKNAMES,
                TagValue::MultiAscii(vec![String::from("ok"), String::from("bad\0nul")]),
            )
            .is_err()
    );

    // ReferenceBlackWhite defaults across bps = 1, 8, 12, 16, 32
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    );
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(vec![0.0, 255.0, 0.0, 255.0, 0.0, 255.0]))
    );
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
        .unwrap();
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(vec![
            0.0, 65535.0, 0.0, 65535.0, 0.0, 65535.0
        ]))
    );
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![12]))
        .unwrap();
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(vec![
            0.0, 4095.0, 0.0, 4095.0, 0.0, 4095.0
        ]))
    );
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
        .unwrap();
    #[allow(clippy::cast_precision_loss)]
    let max_f = u32::MAX as f32;
    assert_eq!(
        store
            .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
            .as_deref(),
        Some(&TagValue::Floats(vec![0.0, max_f, 0.0, max_f, 0.0, max_f]))
    );

    // TransferFunction default with ExtraSamples present
    store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![4]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![2]),
        )
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1]))
        .unwrap();
    let tf_single = store
        .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
        .unwrap();
    assert_eq!(tf_single.element_count(), 16);

    // unset_field when tag is absent from the supplied registry
    store
        .set_field(&mut reg, 33550, TagValue::Doubles(vec![1.0]))
        .unwrap();
    let core_reg = FieldRegistry::libtiff_core();
    assert!(store.unset_field(&core_reg, 33550));
    assert!(!store.unset_field(&reg, 65499));

    // bit_pos >= 128 in set_bit / clear_bit, Rational/SRational float/double coercion,
    // PERSAMPLE_MULTI / fixed ASCII / SamplesPerPixel validation, and defaults
    reg.merge_field_info(&[
        FieldInfo::new_static(
            65201,
            "HighBitTag",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            true,
            128,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
        FieldInfo::custom(
            65202,
            "CustomSRat",
            TiffDataType::SRational,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Other,
            true,
        ),
        FieldInfo::custom(
            65203,
            "CustomSpp",
            TiffDataType::Short,
            FieldCount::SamplesPerPixel,
            FieldCount::SamplesPerPixel,
            false,
            SetGetType::C0Uint16,
            true,
        ),
    ]);
    store
        .set_field(&mut reg, 65201, TagValue::Longs(vec![42]))
        .unwrap();
    assert!(!store.is_bit_set(128));
    assert!(store.unset_field(&reg, 65201));

    store
        .set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![72.0]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::YRESOLUTION,
            TagValue::Doubles(vec![72.0]),
        )
        .unwrap();
    store
        .set_field(&mut reg, 65202, TagValue::Floats(vec![-1.5]))
        .unwrap();
    store
        .set_field(&mut reg, 65202, TagValue::Doubles(vec![-2.5]))
        .unwrap();
    assert!(
        store
            .set_field(
                &mut reg,
                tag_ids::DATETIME,
                TagValue::Ascii(String::from("123456789012345678901"))
            )
            .is_err()
    );
    store
        .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    assert!(
        store
            .set_field(
                &mut reg,
                tag_ids::BITSPERSAMPLE,
                TagValue::Shorts(vec![8, 8, 8])
            )
            .is_err()
    );
    store
        .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Shorts(vec![0]))
        .unwrap();
    assert!(
        store
            .set_field(&mut reg, 65203, TagValue::Shorts(vec![1, 2, 3]))
            .is_err()
    );

    // Remaining get_field_defaulted paths (3-channel TransferFunction, Predictor, Group3/4, DotRange, unknown)
    let mut def_store = TagStore::default();
    def_store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    def_store
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![3]),
        )
        .unwrap();
    assert_eq!(
        def_store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .unwrap()
            .element_count(),
        256 * 3
    );
    def_store
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
        .unwrap();
    assert!(
        def_store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .is_none()
    );
    assert!(def_store.get_field_defaulted(tag_ids::PREDICTOR).is_none());
    def_store
        .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![5]))
        .unwrap();
    assert_eq!(
        def_store.get_field_defaulted(tag_ids::PREDICTOR).as_deref(),
        Some(&TagValue::Shorts(vec![1]))
    );
    assert!(
        def_store
            .get_field_defaulted(tag_ids::GROUP3OPTIONS)
            .is_none()
    );
    assert!(
        def_store
            .get_field_defaulted(tag_ids::GROUP4OPTIONS)
            .is_none()
    );
    def_store
        .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![3]))
        .unwrap();
    assert_eq!(
        def_store
            .get_field_defaulted(tag_ids::GROUP3OPTIONS)
            .as_deref(),
        Some(&TagValue::Longs(vec![0]))
    );
    def_store
        .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![4]))
        .unwrap();
    assert_eq!(
        def_store
            .get_field_defaulted(tag_ids::GROUP4OPTIONS)
            .as_deref(),
        Some(&TagValue::Longs(vec![0]))
    );
    assert!(def_store.get_field_defaulted(tag_ids::DOTRANGE).is_some());
    assert!(
        def_store
            .get_field_defaulted(tag_ids::EXTRASAMPLES)
            .is_some()
    );
    assert!(
        def_store
            .get_field_defaulted(tag_ids::YCBCRSUBSAMPLING)
            .is_some()
    );
    assert!(def_store.get_field_defaulted(tag_ids::ARTIST).is_none());
}

#[test]
fn tags_print_directory_all_remaining_branches() {
    let mut reg = FieldRegistry::full();
    reg.merge_field_info(&[
        FieldInfo::custom(
            65210,
            "FloatSpecials",
            TiffDataType::Double,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::C16Double,
            true,
        ),
        FieldInfo::custom(
            65211,
            "MultiStrTag",
            TiffDataType::Ascii,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::Ascii,
            true,
        ),
        FieldInfo::custom(
            65212,
            "MultiIfd",
            TiffDataType::Ifd,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::C16Uint32,
            true,
        ),
        FieldInfo::custom(
            65213,
            "MultiIfd8",
            TiffDataType::Ifd8,
            FieldCount::Variable,
            FieldCount::Variable,
            false,
            SetGetType::C16Ifd8,
            true,
        ),
    ]);

    let mut store = TagStore::default();
    store
        .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![0x7]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::THRESHHOLDING, TagValue::Shorts(vec![1]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::FILLORDER, TagValue::Shorts(vec![99]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::MINSAMPLEVALUE, TagValue::Shorts(vec![0]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::MAXSAMPLEVALUE,
            TagValue::Shorts(vec![255]),
        )
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::INKNAMES,
            TagValue::Ascii(String::from("OnlyOne")),
        )
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![7]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::JPEGQTABLES,
            TagValue::Longs(vec![10, 20]),
        )
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::JPEGDCTABLES, TagValue::Longs(vec![30]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::JPEGACTABLES, TagValue::Longs(vec![40]))
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::TILEOFFSETS, TagValue::Long8s(vec![512]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::TILEBYTECOUNTS,
            TagValue::Long8s(vec![256]),
        )
        .unwrap();
    store
        .set_field(
            &mut reg,
            65210,
            TagValue::Doubles(vec![
                f64::NAN,
                f64::NEG_INFINITY,
                f64::INFINITY,
                0.0,
                0.001,
                100.0,
                123_456.0,
                1e10,
                1.5e10,
                1e-8,
            ]),
        )
        .unwrap();
    store
        .set_field(
            &mut reg,
            65211,
            TagValue::MultiAscii(vec![String::from("alpha"), String::from("beta")]),
        )
        .unwrap();
    store
        .set_field(&mut reg, 65212, TagValue::Ifds(vec![0x10, 0x20]))
        .unwrap();
    store
        .set_field(&mut reg, 65213, TagValue::Ifd8s(vec![0x30, 0x40]))
        .unwrap();

    let out = format_directory(&store, &reg, PrintFlags::ALL, None);
    assert!(
        out.contains("reduced-resolution image/multi-page document/transparency mask (7 = 0x7)")
    );
    assert!(out.contains("Thresholding: bilevel art scan"));
    assert!(out.contains("  FillOrder: 99 (0x63)"));
    assert!(out.contains("Min Sample Value: 0"));
    assert!(out.contains("Max Sample Value: 255"));
    assert!(out.contains("Ink Names: OnlyOne"));
    assert!(out.contains("JPEG Q Tables: (2 entries)"));
    assert!(out.contains("JPEG DC Tables: (1 entries)"));
    assert!(out.contains("JPEG AC Tables: (1 entries)"));
    assert!(out.contains("1 Tiles:"));
    assert!(out.contains("nan,-inf,inf,0,0.001,100,123456,1e+10,1.5e+10,1e-08"));
    assert!(out.contains("MultiStrTag: alpha, beta"));
    assert!(out.contains("MultiIfd: 0x10,0x20"));
    assert!(out.contains("MultiIfd8: 0x30,0x40"));

    // Thresholding 2, 3, other + InkNames Bytes + non-Main domain
    for (th, expected) in [
        (2u16, "halftone or dithered scan"),
        (3u16, "error diffused"),
        (7u16, "7 (0x7)"),
    ] {
        store
            .set_field(&mut reg, tag_ids::THRESHHOLDING, TagValue::Shorts(vec![th]))
            .unwrap();
        let s = format_directory(&store, &reg, PrintFlags::NONE, None);
        assert!(s.contains(expected));
    }
    // Bytes on canonical Ascii InkNames normalizes to MultiAscii; raw Bytes via NoType override hits fallback printer.
    store
        .set_field(
            &mut reg,
            tag_ids::INKNAMES,
            TagValue::Bytes(vec![0x41, 0x42]),
        )
        .unwrap();
    let s_ascii_norm = format_directory(&store, &reg, PrintFlags::NONE, None);
    assert!(s_ascii_norm.contains("Ink Names: AB"));

    let mut reg_raw_ink = FieldRegistry::default();
    reg_raw_ink.merge_field_info(&[FieldInfo::custom(
        tag_ids::INKNAMES,
        "InkNames",
        TiffDataType::NoType,
        FieldCount::Variable,
        FieldCount::Variable,
        false,
        SetGetType::C16Ascii,
        true,
    )]);
    let mut store_raw_ink = TagStore::default();
    store_raw_ink
        .set_field(
            &mut reg_raw_ink,
            tag_ids::INKNAMES,
            TagValue::Bytes(vec![0x41, 0x42]),
        )
        .unwrap();
    let s_bytes = format_directory(&store_raw_ink, &reg, PrintFlags::NONE, None);
    assert!(s_bytes.contains("Ink Names: 0x41,0x42"));

    let mut exif_store = TagStore::new(FieldDomain::Exif);
    exif_store
        .set_field(
            &mut reg,
            33434,
            TagValue::Rationals(vec![Rational::new(1, 60)]),
        )
        .unwrap();
    let s_exif = format_directory(&exif_store, &reg, PrintFlags::NONE, None);
    assert!(!s_exif.contains("Planar Configuration:"));
    assert!(s_exif.contains("ExposureTime:"));

    // Cover SubfileType bit combinations, FillOrder=1/2, PageNumber, WhitePoint,
    // ResolutionUnit absent/1/2/3/4, BitsPerSample Shorts/Longs/Bytes, JpegTables, ColorMap,
    // TransferFunction, StripOffsets, and FailingWriter error propagation across all sections.
    let mut full_s = TagStore::default();
    full_s
        .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![0]))
        .unwrap();
    assert!(
        format_directory(&full_s, &reg, PrintFlags::NONE, None)
            .contains("Subfile Type:  (0 = 0x0)")
    );
    full_s
        .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![0x2]))
        .unwrap();
    assert!(
        format_directory(&full_s, &reg, PrintFlags::NONE, None)
            .contains("Subfile Type: multi-page document (2 = 0x2)")
    );
    full_s
        .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![0x7]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![64]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::IMAGEDEPTH, TagValue::Longs(vec![1]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::TILEWIDTH, TagValue::Longs(vec![16]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::TILELENGTH, TagValue::Longs(vec![16]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::TILEDEPTH, TagValue::Longs(vec![1]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::XRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::YRESOLUTION,
            TagValue::Rationals(vec![Rational::new(72, 1)]),
        )
        .unwrap();
    // Without ResolutionUnit
    assert!(
        format_directory(&full_s, &reg, PrintFlags::STRIPS, None).contains("Resolution: 72, 72\n")
    );
    for (unit, label) in [
        (1u16, "(unitless)"),
        (2, "pixels/inch"),
        (3, "pixels/cm"),
        (4, "72, 72\n"),
    ] {
        full_s
            .set_field(
                &mut reg,
                tag_ids::RESOLUTIONUNIT,
                TagValue::Shorts(vec![unit]),
            )
            .unwrap();
        assert!(format_directory(&full_s, &reg, PrintFlags::NONE, None).contains(label));
    }
    full_s
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Longs(vec![8]))
        .unwrap();
    assert!(format_directory(&full_s, &reg, PrintFlags::NONE, None).contains("Bits/Sample: 8"));
    full_s
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Bytes(vec![8]))
        .unwrap();
    assert!(format_directory(&full_s, &reg, PrintFlags::NONE, None).contains("Bits/Sample: 8"));
    full_s
        .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![1, 3]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::EXTRASAMPLES,
            TagValue::Shorts(vec![0, 1, 2]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::FILLORDER, TagValue::Shorts(vec![1]))
        .unwrap();
    assert!(
        format_directory(&full_s, &reg, PrintFlags::NONE, None).contains("  FillOrder: msb-to-lsb")
    );
    full_s
        .set_field(&mut reg, tag_ids::FILLORDER, TagValue::Shorts(vec![2]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::ORIENTATION, TagValue::Shorts(vec![1]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![3]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![16]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::PLANARCONFIG, TagValue::Shorts(vec![2]))
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::PAGENUMBER, TagValue::Shorts(vec![1, 4]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::WHITEPOINT,
            TagValue::Rationals(vec![Rational::new(3127, 10000), Rational::new(329, 1000)]),
        )
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::JPEGTABLES,
            TagValue::Undefined(vec![1, 2]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::COLORMAP, TagValue::Shorts(vec![0; 768]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::TRANSFERFUNCTION,
            TagValue::Shorts(vec![0, 65535]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::STRIPOFFSETS, TagValue::Longs(vec![100]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::STRIPBYTECOUNTS,
            TagValue::Longs(vec![50]),
        )
        .unwrap();
    full_s
        .set_field(&mut reg, tag_ids::TILEOFFSETS, TagValue::Long8s(vec![512]))
        .unwrap();
    full_s
        .set_field(
            &mut reg,
            tag_ids::TILEBYTECOUNTS,
            TagValue::Long8s(vec![256]),
        )
        .unwrap();
    let full_text = format_directory(&full_s, &reg, PrintFlags::ALL, Some(8));
    assert!(full_text.contains("Page Number: 1-4"));
    assert!(full_text.contains("White Point: 0.3127-0.329"));
    assert!(full_text.contains("JPEG Tables: (2 bytes)"));
    assert!(full_text.contains("Color Map: \n       0:     0     0     0\n"));
    assert!(full_text.contains("Response Curve (2 entries)"));
    assert!(full_text.contains("1 Strips:"));
    assert!(full_text.contains("1 Tiles:"));
    for limit in 0..=full_text.len() {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &full_s, &reg, PrintFlags::ALL, Some(8));
    }
    let out_len = out.len();
    for limit in 0..=out_len {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &store, &reg, PrintFlags::ALL, None);
    }

    // FailingWriter across remaining format branches: BitsPerSample Longs/Bytes,
    // Thresholding 1/2/3, FillOrder 1, InkNames Ascii
    let mut fw_s = TagStore::default();
    fw_s.set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Longs(vec![8]))
        .unwrap();
    fw_s.set_field(&mut reg, tag_ids::THRESHHOLDING, TagValue::Shorts(vec![1]))
        .unwrap();
    fw_s.set_field(&mut reg, tag_ids::FILLORDER, TagValue::Shorts(vec![1]))
        .unwrap();
    fw_s.set_field(
        &mut reg,
        tag_ids::INKNAMES,
        TagValue::Ascii(String::from("OneInk")),
    )
    .unwrap();
    let fw1 = format_directory(&fw_s, &reg, PrintFlags::NONE, None);
    for limit in 0..=fw1.len() {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &fw_s, &reg, PrintFlags::NONE, None);
    }
    fw_s.set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Bytes(vec![8]))
        .unwrap();
    fw_s.set_field(&mut reg, tag_ids::THRESHHOLDING, TagValue::Shorts(vec![2]))
        .unwrap();
    let fw2 = format_directory(&fw_s, &reg, PrintFlags::NONE, None);
    for limit in 0..=fw2.len() {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &fw_s, &reg, PrintFlags::NONE, None);
    }
    fw_s.set_field(&mut reg, tag_ids::THRESHHOLDING, TagValue::Shorts(vec![3]))
        .unwrap();
    let fw3 = format_directory(&fw_s, &reg, PrintFlags::NONE, None);
    for limit in 0..=fw3.len() {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &fw_s, &reg, PrintFlags::NONE, None);
    }

    // Cover all label arms and multi-element format_tag_value / first_float_or_rational in lib build
    let mut lbl_s = TagStore::default();
    for code in 1..=7u16 {
        lbl_s
            .set_field(
                &mut reg,
                tag_ids::SAMPLEFORMAT,
                TagValue::Shorts(vec![code]),
            )
            .unwrap();
        assert!(!format_directory(&lbl_s, &reg, PrintFlags::NONE, None).is_empty());
    }
    for code in [
        1u16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 32766, 32771, 32773, 32809, 32909, 32946, 34661, 34676,
        34677, 34887, 34925, 50000, 50001, 65432,
    ] {
        lbl_s
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![code]))
            .unwrap();
        assert!(!format_directory(&lbl_s, &reg, PrintFlags::NONE, None).is_empty());
    }
    for code in [
        0u16, 1, 2, 3, 4, 5, 6, 8, 9, 10, 32803, 32844, 32845, 34892, 65432,
    ] {
        lbl_s
            .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![code]))
            .unwrap();
        assert!(!format_directory(&lbl_s, &reg, PrintFlags::NONE, None).is_empty());
    }
    for code in 1..=9u16 {
        lbl_s
            .set_field(&mut reg, tag_ids::ORIENTATION, TagValue::Shorts(vec![code]))
            .unwrap();
        assert!(!format_directory(&lbl_s, &reg, PrintFlags::NONE, None).is_empty());
    }
    lbl_s
        .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![2]),
        )
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            tag_ids::BITSPERSAMPLE,
            TagValue::Longs(vec![8, 8]),
        )
        .unwrap();
    lbl_s
        .set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![72.0]))
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            tag_ids::YRESOLUTION,
            TagValue::Doubles(vec![96.0]),
        )
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            tag_ids::IMAGEDESCRIPTION,
            TagValue::Ascii(String::from("ctrl\x07\t")),
        )
        .unwrap();
    lbl_s
        .set_field(&mut reg, 65214, TagValue::Floats(vec![1.5, 2.5]))
        .unwrap();
    lbl_s
        .set_field(&mut reg, 65215, TagValue::Long8s(vec![7, 8]))
        .unwrap();
    lbl_s
        .set_field(&mut reg, 65216, TagValue::SLong8s(vec![-7, 8]))
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            65217,
            TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 0)]),
        )
        .unwrap();
    lbl_s
        .set_field(
            &mut reg,
            65218,
            TagValue::SRationals(vec![
                libtiff_core::tags::SRational::new(-1, 2),
                libtiff_core::tags::SRational::new(4, 0),
            ]),
        )
        .unwrap();
    let lbl_txt = format_directory(&lbl_s, &reg, PrintFlags::NONE, None);
    assert!(lbl_txt.contains("72, 96"));
    assert!(lbl_txt.contains("ctrl\\x07\t"));
    assert!(lbl_txt.contains("1.5,2.5"));
    assert!(lbl_txt.contains("0.5,3/0"));
    assert!(lbl_txt.contains("-0.5,4/0"));
    for limit in 0..=lbl_txt.len() {
        let mut w = FailingWriter { remaining: limit };
        let _ = print_directory(&mut w, &lbl_s, &reg, PrintFlags::NONE, None);
    }
}

#[test]
fn tag_sync_uniform_coerce_and_strile_paths() {
    let mut reg = FieldRegistry::full();
    let custom_specs = [
        (65300, "TByte", TiffDataType::Byte, false),
        (65301, "TShort", TiffDataType::Short, false),
        (65302, "TLong", TiffDataType::Long, false),
        (65303, "TIfd", TiffDataType::Ifd, false),
        (65304, "TLong8", TiffDataType::Long8, false),
        (65305, "TSByte", TiffDataType::SByte, false),
        (65306, "TSShort", TiffDataType::SShort, false),
        (65307, "TSLong", TiffDataType::SLong, false),
        (65308, "TSLong8", TiffDataType::SLong8, false),
        (65309, "TFloat", TiffDataType::Float, false),
        (65310, "TDouble", TiffDataType::Double, false),
        (65311, "TAsciiNoPass", TiffDataType::Ascii, false),
        (65312, "TRational", TiffDataType::Rational, false),
    ];
    let fields: Vec<FieldInfo> = custom_specs
        .iter()
        .map(|&(tag, name, dt, pass_count)| {
            FieldInfo::custom(
                tag,
                name,
                dt,
                FieldCount::Variable,
                FieldCount::Variable,
                pass_count,
                SetGetType::Other,
                true,
            )
        })
        .collect();
    reg.merge_field_info(&fields);

    let opts = OpenOptions::default();
    let mode = RasterOpenMode::parse("r", &opts).unwrap();
    let tracker = AllocTracker::new(&opts);

    // 1. Exercise is_uniform_tag_value across all variants via SMinSampleValue (340)
    let per_sample_variants = [
        IfdTagValue::SByte(vec![1, 1]),
        IfdTagValue::SShort(vec![2, 2]),
        IfdTagValue::SLong(vec![3, 3]),
        IfdTagValue::Long8(vec![4, 4]),
        IfdTagValue::Ifd8(vec![5, 5]),
        IfdTagValue::SLong8(vec![-6, -6]),
        IfdTagValue::Float(vec![1.5, 1.5]),
        IfdTagValue::Double(vec![2.5, 2.5]),
        IfdTagValue::Rational(vec![(1, 2), (1, 2)]),
        IfdTagValue::SRational(vec![(-1, 2), (-1, 2)]),
    ];
    for val in per_sample_variants {
        let mut ifd = Ifd::new();
        ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
        ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]));
        ifd.set(340, val);
        let loaded = load_ifd_into_state(
            &ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(
            loaded.store.persample_mode(),
            libtiff_core::tags::PerSampleMode::Merged
        );
    }

    // 2. Exercise coerce_tag_value_for_field, tag_value_as_u64_vec, tag_value_as_i64_vec
    let mut coerce_ifd = Ifd::new();
    coerce_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    coerce_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    coerce_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
    // Byte <- Short (u64 vec Shorts)
    coerce_ifd.set(65300, IfdTagValue::Short(vec![10, 20]));
    // Short <- SShort (u64 vec SShorts)
    coerce_ifd.set(65301, IfdTagValue::SShort(vec![11, 22]));
    // Long <- SLong (u64 vec SLongs)
    coerce_ifd.set(65302, IfdTagValue::SLong(vec![100, 200]));
    // Ifd <- Byte (u64 vec Bytes)
    coerce_ifd.set(65303, IfdTagValue::Byte(vec![7, 8]));
    // Long8 <- SLong8 (u64 vec SLong8s)
    coerce_ifd.set(65304, IfdTagValue::SLong8(vec![300, 400]));
    // SByte <- Short (i64 vec Shorts)
    coerce_ifd.set(65305, IfdTagValue::Short(vec![1, 2]));
    // SShort <- Long (i64 vec Longs)
    coerce_ifd.set(65306, IfdTagValue::Long(vec![3, 4]));
    // SLong <- Long8 (i64 vec Long8s)
    coerce_ifd.set(65307, IfdTagValue::Long8(vec![5, 6]));
    // SLong8 <- Byte (i64 vec Bytes)
    coerce_ifd.set(65308, IfdTagValue::Byte(vec![9, 10]));
    // Float <- Double (to_f64_lossy_vec -> Floats)
    coerce_ifd.set(65309, IfdTagValue::Double(vec![1.25, 2.5]));
    // Double <- Short (to_f64_lossy_vec -> Doubles)
    coerce_ifd.set(65310, IfdTagValue::Short(vec![12, 13]));
    // Ascii (!pass_count) <- Short (hits other => other)
    coerce_ifd.set(65311, IfdTagValue::Short(vec![1]));
    // Rational <- Short (hits _ => val)
    coerce_ifd.set(65312, IfdTagValue::Short(vec![1]));
    let loaded = load_ifd_into_state(
        &coerce_ifd,
        FieldDomain::Main,
        &opts,
        &mode,
        1024,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        loaded.store.get_field(65300),
        Some(&TagValue::Bytes(vec![10, 20]))
    );
    assert_eq!(
        loaded.store.get_field(65301),
        Some(&TagValue::Shorts(vec![11, 22]))
    );
    assert_eq!(
        loaded.store.get_field(65302),
        Some(&TagValue::Longs(vec![100, 200]))
    );
    assert_eq!(
        loaded.store.get_field(65303),
        Some(&TagValue::Ifds(vec![7, 8]))
    );
    assert_eq!(
        loaded.store.get_field(65304),
        Some(&TagValue::Long8s(vec![300, 400]))
    );
    assert_eq!(
        loaded.store.get_field(65305),
        Some(&TagValue::SBytes(vec![1, 2]))
    );
    assert_eq!(
        loaded.store.get_field(65306),
        Some(&TagValue::SShorts(vec![3, 4]))
    );
    assert_eq!(
        loaded.store.get_field(65307),
        Some(&TagValue::SLongs(vec![5, 6]))
    );
    assert_eq!(
        loaded.store.get_field(65308),
        Some(&TagValue::SLong8s(vec![9, 10]))
    );
    assert_eq!(
        loaded.store.get_field(65309),
        Some(&TagValue::Floats(vec![1.25, 2.5]))
    );
    assert_eq!(
        loaded.store.get_field(65310),
        Some(&TagValue::Doubles(vec![12.0, 13.0]))
    );

    // Additional u64/i64 vec branches: Longs/Ifds/Long8s/Ifd8s -> Byte (u64 vec),
    // SShorts/SLongs -> SByte (i64 vec), Float -> u64/i64 None, LERC_PARAMETERS overflow
    let set_req_raster = |ifd: &mut Ifd| {
        ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
    };
    let mut coerce2 = Ifd::new();
    set_req_raster(&mut coerce2);
    coerce2.set(65300, IfdTagValue::SByte(vec![5]));
    coerce2.set(65301, IfdTagValue::Long8(vec![6]));
    coerce2.set(65303, IfdTagValue::Long8(vec![7]));
    coerce2.set(65304, IfdTagValue::Float(vec![1.0]));
    coerce2.set(65308, IfdTagValue::Float(vec![1.0]));
    coerce2.set(65305, IfdTagValue::SLong8(vec![7]));
    coerce2.set(65306, IfdTagValue::SShort(vec![-8]));
    coerce2.set(65307, IfdTagValue::SLong(vec![-9]));
    let loaded2 = load_ifd_into_state(
        &coerce2,
        FieldDomain::Main,
        &opts,
        &mode,
        1024,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        loaded2.store.get_field(65300),
        Some(&TagValue::Bytes(vec![5]))
    );
    assert_eq!(
        loaded2.store.get_field(65305),
        Some(&TagValue::SBytes(vec![7]))
    );

    for extra_val in [
        IfdTagValue::Long(vec![11]),
        IfdTagValue::Ifd(vec![12]),
        IfdTagValue::Long8(vec![13]),
        IfdTagValue::Ifd8(vec![14]),
    ] {
        let mut c3 = Ifd::new();
        set_req_raster(&mut c3);
        c3.set(65300, extra_val);
        let l3 = load_ifd_into_state(
            &c3,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(matches!(
            l3.store.get_field(65300),
            Some(TagValue::Bytes(_))
        ));
    }
    let mut c3_undef = Ifd::new();
    set_req_raster(&mut c3_undef);
    c3_undef.set(65301, IfdTagValue::Undefined(vec![15]));
    let l3_undef = load_ifd_into_state(
        &c3_undef,
        FieldDomain::Main,
        &opts,
        &mode,
        1024,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        l3_undef.store.get_field(65301),
        Some(&TagValue::Shorts(vec![15]))
    );
    for extra_signed in [
        IfdTagValue::SShort(vec![-2]),
        IfdTagValue::SLong(vec![-3]),
        IfdTagValue::Ifd(vec![4]),
        IfdTagValue::Ifd8(vec![5]),
        IfdTagValue::Undefined(vec![6]),
    ] {
        let mut c4 = Ifd::new();
        set_req_raster(&mut c4);
        c4.set(65305, extra_signed);
        let l4 = load_ifd_into_state(
            &c4,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(matches!(
            l4.store.get_field(65305),
            Some(TagValue::SBytes(_))
        ));
    }
    for extra_ps in [
        IfdTagValue::Byte(vec![1, 1]),
        IfdTagValue::Undefined(vec![1, 1]),
        IfdTagValue::Long(vec![2, 2]),
        IfdTagValue::Ifd(vec![3, 3]),
    ] {
        let mut c5 = Ifd::new();
        set_req_raster(&mut c5);
        c5.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]));
        c5.set(340, extra_ps);
        let l5 = load_ifd_into_state(
            &c5,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(l5.store.persample_mode(), PerSampleMode::Merged);
    }
    assert!(
        tag_value_to_codec_option(
            tag_ids::LERC_PARAMETERS,
            &TagValue::Long8s(vec![u64::from(u32::MAX) + 1, 0])
        )
        .is_none()
    );
    assert!(
        tag_value_to_codec_option(
            tag_ids::LERC_PARAMETERS,
            &TagValue::Long8s(vec![0, u64::from(u32::MAX) + 1])
        )
        .is_none()
    );

    // 3. load_ifd_into_state error & fallback paths
    let mut empty_off_ifd = Ifd::new();
    empty_off_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    empty_off_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    empty_off_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![]));
    assert!(
        load_ifd_into_state(
            &empty_off_ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .is_err()
    );

    let mut zero_scanline_ifd = Ifd::new();
    zero_scanline_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    zero_scanline_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    zero_scanline_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![0]));
    zero_scanline_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
    assert!(
        load_ifd_into_state(
            &zero_scanline_ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            1024,
            &mut reg,
            &tracker,
        )
        .is_err()
    );

    // Multi-strip uncompressed with missing StripByteCounts and one offset == 0
    let mut multi_no_bc = Ifd::new();
    multi_no_bc.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    multi_no_bc.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
    multi_no_bc.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]));
    multi_no_bc.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
    multi_no_bc.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0, 128]));
    let loaded_no_bc = load_ifd_into_state(
        &multi_no_bc,
        FieldDomain::Main,
        &opts,
        &mode,
        1024,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(loaded_no_bc.layout.arrays.byte_counts(), &[0, 8]);

    // 4. Non-uniform BitsPerSample / SampleFormat in sync_layout_from_store & validate_and_stage_layout_tag
    let mut non_unif_store = TagStore::default();
    non_unif_store
        .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    non_unif_store
        .set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![2]),
        )
        .unwrap();
    non_unif_store
        .set_field(
            &mut reg,
            tag_ids::BITSPERSAMPLE,
            TagValue::Shorts(vec![8, 16]),
        )
        .unwrap();
    let mut layout = StrileLayout::default();
    let mut fo = FillOrder::Msb2Lsb;
    let mut sf = SampleFormat::Uint;
    let mut pred = PredictorKind::None;
    assert!(
        sync_layout_from_store(&non_unif_store, &mut layout, &mut fo, &mut sf, &mut pred).is_err()
    );

    non_unif_store
        .set_field(
            &mut reg,
            tag_ids::BITSPERSAMPLE,
            TagValue::Shorts(vec![8, 8]),
        )
        .unwrap();
    non_unif_store
        .set_field(
            &mut reg,
            tag_ids::SAMPLEFORMAT,
            TagValue::Shorts(vec![1, 2]),
        )
        .unwrap();
    assert!(
        sync_layout_from_store(&non_unif_store, &mut layout, &mut fo, &mut sf, &mut pred).is_err()
    );

    assert!(
        validate_and_stage_layout_tag(
            tag_ids::BITSPERSAMPLE,
            &TagValue::Shorts(vec![8, 16]),
            &mut layout,
            &mut fo,
            &mut sf,
            &mut pred,
        )
        .is_err()
    );
    assert!(
        validate_and_stage_layout_tag(
            tag_ids::SAMPLEFORMAT,
            &TagValue::Shorts(vec![1, 2]),
            &mut layout,
            &mut fo,
            &mut sf,
            &mut pred,
        )
        .is_err()
    );

    // 5. ensure_ifd_strile_arrays & sync_state_to_ifd_file with no active directory
    let mut mem = MemIo::new();
    ContainerFormat::classic_le()
        .write_header(&mut mem, 0)
        .unwrap();
    let mut header_only =
        IfdFile::open_header_only(mem, true, &opts, &IfdReadOptions::default()).unwrap();
    assert!(ensure_ifd_strile_arrays(&mut header_only, false, 1).is_err());
    let empty_store = TagStore::default();
    sync_state_to_ifd_file(&empty_store, &layout, true, false, &mut header_only).unwrap();

    // sync_layout_from_store YCbCrSubsampling / FillOrder errors + Classic u32 strile overflow
    let mut bad_sub_store = TagStore::default();
    bad_sub_store
        .set_field(
            &mut reg,
            tag_ids::PHOTOMETRIC,
            TagValue::Shorts(vec![libtiff_core::Photometric::YCbCr as u16]),
        )
        .unwrap();
    bad_sub_store
        .set_field(
            &mut reg,
            tag_ids::YCBCRSUBSAMPLING,
            TagValue::Shorts(vec![0, 0]),
        )
        .unwrap();
    assert!(
        sync_layout_from_store(&bad_sub_store, &mut layout, &mut fo, &mut sf, &mut pred).is_err()
    );
    let mut bad_fo_store = TagStore::default();
    bad_fo_store
        .set_field(&mut reg, tag_ids::FILLORDER, TagValue::Shorts(vec![99]))
        .unwrap();
    assert!(
        sync_layout_from_store(&bad_fo_store, &mut layout, &mut fo, &mut sf, &mut pred).is_err()
    );

    let mut classic_ifd_file =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
    let mut ov_layout = StrileLayout {
        image_width: 4,
        image_length: 4,
        samples_per_pixel: 1,
        bits_per_sample: 8,
        rows_per_strip: 4,
        ..StrileLayout::default()
    };
    ov_layout
        .arrays
        .load(vec![u64::from(u32::MAX) + 1], vec![16], 1)
        .unwrap();
    assert!(
        sync_state_to_ifd_file(&empty_store, &ov_layout, false, true, &mut classic_ifd_file)
            .is_err()
    );
    ov_layout
        .arrays
        .load(vec![16], vec![u64::from(u32::MAX) + 1], 1)
        .unwrap();
    assert!(
        sync_state_to_ifd_file(&empty_store, &ov_layout, false, true, &mut classic_ifd_file)
            .is_err()
    );
}

#[test]
fn ifd_striles_encode_and_force_patch_variants() {
    let opts = OpenOptions::default();

    // 1. patch_strile_arrays_in_place across Short, Long, Ifd, Long8, Ifd8 + errors
    let mut mem = MemIo::new();
    let fmt_c = ContainerFormat::classic_le();
    fmt_c.write_header(&mut mem, 0).unwrap();
    let mut ifd_s = Ifd::new();
    ifd_s.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    ifd_s.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![0, 0]));
    ifd_s.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Short(vec![0, 0]));
    let w_short = write_ifd_at(&mut mem, fmt_c, 8, &ifd_s, 0).unwrap();
    assert_eq!(
        patch_strile_arrays_in_place(&mut mem, fmt_c, &w_short, &[100, 200], &[16, 16]).unwrap(),
        StrileKind::Strips
    );
    assert!(patch_strile_arrays_in_place(&mut mem, fmt_c, &w_short, &[100], &[16]).is_err());
    assert!(
        patch_strile_arrays_in_place(&mut mem, fmt_c, &w_short, &[70_000, 200], &[16, 16]).is_err()
    );

    // BigTIFF Long8 / Ifd8 via patch_strile_arrays_in_place
    let mut mem_b = MemIo::new();
    let fmt_b = ContainerFormat::bigtiff_le();
    fmt_b.write_header(&mut mem_b, 0).unwrap();
    let mut ifd_b = Ifd::new();
    ifd_b.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    ifd_b.set(ifd_tag::TILE_OFFSETS, IfdTagValue::Ifd8(vec![0, 0]));
    ifd_b.set(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long8(vec![0, 0]));
    let w_big = write_ifd_at(&mut mem_b, fmt_b, 16, &ifd_b, 0).unwrap();
    assert_eq!(
        patch_strile_arrays_in_place(&mut mem_b, fmt_b, &w_big, &[1000, 2000], &[64, 64]).unwrap(),
        StrileKind::Tiles
    );

    // Unsupported datatype in EntryWriteRecord
    let bad_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 22,
        end_offset: 26,
        entries: vec![
            EntryWriteRecord {
                tag: ifd_tag::STRIP_OFFSETS,
                data_type: TiffDataType::Byte,
                count: 1,
                entry_file_offset: 10,
                value_field_offset: 18,
                out_of_line: None,
            },
            EntryWriteRecord {
                tag: ifd_tag::STRIP_BYTE_COUNTS,
                data_type: TiffDataType::Byte,
                count: 1,
                entry_file_offset: 22,
                value_field_offset: 30,
                out_of_line: None,
            },
        ],
    };
    assert!(patch_strile_arrays_in_place(&mut mem, fmt_c, &bad_written, &[1], &[1]).is_err());

    // 2. IfdFile::force_strile_array_writing exercising encode_strile_tag_value
    let mut file = IfdFile::create(MemIo::new(), fmt_b, &opts).unwrap();
    file.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    file.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0, 0]))
        .unwrap();
    file.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Short(vec![0, 0]))
        .unwrap();
    file.checkpoint_directory().unwrap();
    // Update with Short offsets (Long on disk <- Short in memory) & Long byte counts (Short on disk <- Long in memory)
    file.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![128, 256]))
        .unwrap();
    file.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![32, 64]))
        .unwrap();
    assert_eq!(
        file.force_strile_array_writing().unwrap(),
        StrileKind::Strips
    );

    // Count mismatch & overflow & unsupported TagValue
    file.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![128]))
        .unwrap();
    assert!(file.force_strile_array_writing().is_err());
    file.set_tag(
        ifd_tag::STRIP_OFFSETS,
        IfdTagValue::Long8(vec![u64::from(u32::MAX) + 1, 256]),
    )
    .unwrap();
    assert!(file.force_strile_array_writing().is_err());
    file.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Byte(vec![1, 2]))
        .unwrap();
    assert!(file.force_strile_array_writing().is_err());

    // BigTIFF Long8 on disk patched from Long / Short
    let mut file2 = IfdFile::create(MemIo::new(), fmt_b, &opts).unwrap();
    file2
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    file2
        .defer_strile_array_writing(StrileKind::Strips, 2)
        .unwrap();
    file2.checkpoint_directory().unwrap();
    file2
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![100, 200]))
        .unwrap();
    file2
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![50, 60]))
        .unwrap();
    assert_eq!(
        file2.force_strile_array_writing().unwrap(),
        StrileKind::Strips
    );

    // Ifd & Ifd8 variants + missing strile tags error in patch_strile_arrays_in_place
    file2
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Ifd(vec![100, 200]))
        .unwrap();
    file2
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Ifd8(vec![50, 60]))
        .unwrap();
    assert_eq!(
        file2.force_strile_array_writing().unwrap(),
        StrileKind::Strips
    );
    let empty_written = WrittenIfd {
        offset: 8,
        next_ifd_field_offset: 10,
        end_offset: 14,
        entries: Vec::new(),
    };
    assert!(patch_strile_arrays_in_place(&mut mem, fmt_c, &empty_written, &[], &[]).is_err());
}

#[test]
fn ifd_tree_reader_types_and_writer_edge_paths() {
    let opts = OpenOptions::default();
    let tracker = AllocTracker::new(&opts);
    let fmt_c = ContainerFormat::classic_le();
    let fmt_b = ContainerFormat::bigtiff_le();

    assert_eq!(fmt_c.ifd_next_size_usize(), 4);
    assert_eq!(fmt_b.ifd_next_size_usize(), 8);
    assert_eq!(
        IfdTagValue::Ascii(Vec::new())
            .as_ascii_strs()
            .unwrap()
            .unwrap(),
        Vec::<&str>::new()
    );

    // 1. SubIFD chain exceeding max_ifd_chain_len in read_ifd_tree
    let mut sub_mem = MemIo::new();
    let mut sub_child1 = Ifd::new();
    sub_child1.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![2]));
    let mut sub_child2 = Ifd::new();
    sub_child2.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
    fmt_c.write_header(&mut sub_mem, 0).unwrap();
    let w_sub2 = write_ifd_at(&mut sub_mem, fmt_c, 8, &sub_child2, 0).unwrap();
    let w_sub1 = write_ifd_at(
        &mut sub_mem,
        fmt_c,
        w_sub2.end_offset,
        &sub_child1,
        w_sub2.offset,
    )
    .unwrap();
    let mut main_ifd = Ifd::new();
    main_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    main_ifd.set(
        ifd_tag::SUB_IFDS,
        IfdTagValue::Ifd(vec![u32::try_from(w_sub1.offset).unwrap()]),
    );
    let w_main = write_ifd_at(&mut sub_mem, fmt_c, w_sub1.end_offset, &main_ifd, 0).unwrap();
    fmt_c.write_header(&mut sub_mem, w_main.offset).unwrap();
    let limit1_opts = IfdReadOptions {
        max_ifd_chain_len: Some(1),
        ..IfdReadOptions::default()
    };
    assert!(read_ifd_tree(&sub_mem, fmt_c, w_main.offset, &tracker, &limit1_opts).is_err());

    // 2. Empty IFD file (first_ifd_offset == 0), max_ifd_chain_len, cycle detection, corrupt IFD1
    let mut empty_mem = MemIo::new();
    fmt_c.write_header(&mut empty_mem, 0).unwrap();
    let mut empty_file =
        IfdFile::open(empty_mem, false, &opts, &IfdReadOptions::default()).unwrap();
    assert_eq!(empty_file.number_of_directories().unwrap(), 0);

    // Build 2-IFD file, test scan_ifd_chain + max_ifd_chain_len + cycle + corrupt IFD1
    let mut two_mem = MemIo::new();
    let mut spec0 = IfdNodeSpec::default();
    spec0
        .ifd
        .set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
    let mut spec1 = IfdNodeSpec::default();
    spec1
        .ifd
        .set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]));
    spec1.ifd.set(
        ifd_tag::IMAGE_DESCRIPTION,
        IfdTagValue::ascii("second").unwrap(),
    );
    let offs = write_ifd_tree(&mut two_mem, fmt_c, &[spec0, spec1]).unwrap();
    assert_eq!(
        scan_ifd_chain(
            &two_mem,
            fmt_c,
            offs[0],
            &tracker,
            &IfdReadOptions::default()
        )
        .unwrap(),
        offs
    );

    let mut f_lim = IfdFile::open_header_only(two_mem.clone(), false, &opts, &limit1_opts).unwrap();
    assert!(f_lim.number_of_directories().is_err());

    // Cycle: point IFD1's next_ifd back to IFD0
    let p1 = read_ifd_at(
        &two_mem,
        fmt_c,
        offs[1],
        &tracker,
        &IfdReadOptions::default(),
    )
    .unwrap();
    let mut cyc_mem = two_mem.clone();
    fmt_c
        .write_pointer_at(&mut cyc_mem, p1.next_ifd_field_offset, offs[0])
        .unwrap();
    let mut f_cyc_err =
        IfdFile::open(cyc_mem.clone(), true, &opts, &IfdReadOptions::strict()).unwrap();
    assert!(f_cyc_err.number_of_directories().is_err());
    assert!(f_cyc_err.unlink_directory(0).is_err());
    f_cyc_err.create_directory().unwrap();
    f_cyc_err
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    assert!(f_cyc_err.write_directory().is_err());

    let bad_opts = OpenOptions {
        max_compression_ratio: Some(-1.0),
        ..OpenOptions::default()
    };
    assert!(
        IfdFile::open_header_only(
            cyc_mem.clone(),
            false,
            &bad_opts,
            &IfdReadOptions::default()
        )
        .is_err()
    );
    let ignore_opts = IfdReadOptions {
        ignore_invalid_entries: true,
        ..IfdReadOptions::default()
    };
    let mut f_cyc_ok = IfdFile::open(cyc_mem.clone(), false, &opts, &ignore_opts).unwrap();
    assert_eq!(f_cyc_ok.number_of_directories().unwrap(), 2);

    // Broken-IFD guard (last_main_next_ifd != 0) when appending to cyclic/broken chain
    let mut f_broken_append = IfdFile::open(cyc_mem, true, &opts, &ignore_opts).unwrap();
    assert_eq!(f_broken_append.number_of_directories().unwrap(), 2);
    f_broken_append.create_directory().unwrap();
    f_broken_append
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![32]))
        .unwrap();
    assert!(f_broken_append.write_directory().is_err());

    // Corrupt secondary IFD (IFD1): make out-of-line offset odd while allow_odd_offsets=false
    let mut odd_mem = two_mem;
    let desc_raw = p1
        .raw_entries
        .iter()
        .find(|r| r.tag == ifd_tag::IMAGE_DESCRIPTION)
        .unwrap();
    let odd_off = u32::try_from(desc_raw.value_offset.unwrap() + 1).unwrap();
    odd_mem
        .write_at(
            desc_raw.value_field_offset,
            &ByteOrder::Little.write_u32(odd_off),
        )
        .unwrap();
    let odd_ignore_opts = IfdReadOptions {
        ignore_invalid_entries: true,
        allow_odd_offsets: false,
        ..IfdReadOptions::default()
    };
    let mut f_odd = IfdFile::open(odd_mem, false, &opts, &odd_ignore_opts).unwrap();
    assert!(!f_odd.set_directory(1).unwrap());
    assert_eq!(f_odd.number_of_directories().unwrap(), 1);

    // 3. set_strile_val_at promotion/OOB/overflow in IfdFile
    let mut strile_b = IfdFile::create(MemIo::new(), fmt_b, &opts).unwrap();
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long8(vec![0]))
        .unwrap();
    strile_b
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long8(vec![0]))
        .unwrap();
    assert!(strile_b.set_strile_entry(5, 10, 10).is_err());
    // Long -> Long8 promotion & Ifd/Ifd8 in set_strile_val_at
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Ifd8(vec![0]))
        .unwrap();
    strile_b.set_strile_entry(0, 42, 10).unwrap();
    assert_eq!(strile_b.strile_offset(0).unwrap(), 42);
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Ifd(vec![0]))
        .unwrap();
    strile_b.set_strile_entry(0, 43, 10).unwrap();
    assert_eq!(strile_b.strile_offset(0).unwrap(), 43);
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
        .unwrap();
    strile_b
        .set_strile_entry(0, u64::from(u32::MAX) + 7, 10)
        .unwrap();
    assert_eq!(strile_b.strile_offset(0).unwrap(), u64::from(u32::MAX) + 7);
    // Short -> Short, Short -> Long, Short -> Long8, Short OOB
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![0]))
        .unwrap();
    assert!(strile_b.set_strile_entry(3, 1, 1).is_err());
    strile_b.set_strile_entry(0, 100, 10).unwrap();
    strile_b.set_strile_entry(0, 70_000, 10).unwrap();
    strile_b
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![0]))
        .unwrap();
    strile_b
        .set_strile_entry(0, u64::from(u32::MAX) + 9, 10)
        .unwrap();

    // Classic Short overflow (> u32::MAX)
    let mut strile_c = IfdFile::create(MemIo::new(), fmt_c, &opts).unwrap();
    strile_c
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![0]))
        .unwrap();
    strile_c
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Short(vec![0]))
        .unwrap();
    assert!(
        strile_c
            .set_strile_entry(0, u64::from(u32::MAX) + 1, 10)
            .is_err()
    );

    // 4. reader.rs: missing next_ifd at EOF, BigTIFF elem_count/total_bytes/val_end overflow,
    // defer_strile_load, NoMmapIo out-of-line Long/Ascii decode
    let mut trunc_next = MemIo::new();
    fmt_c.write_header(&mut trunc_next, 8).unwrap();
    // 1 entry = 2 + 12 = 14 bytes, total 22 bytes (missing 4-byte next_ifd)
    trunc_next
        .write_at(8, &ByteOrder::Little.write_u16(1))
        .unwrap();
    trunc_next
        .write_at(10, &ByteOrder::Little.write_u16(ifd_tag::IMAGE_WIDTH))
        .unwrap();
    trunc_next
        .write_at(
            12,
            &ByteOrder::Little.write_u16(TiffDataType::Short.as_u16()),
        )
        .unwrap();
    trunc_next
        .write_at(14, &ByteOrder::Little.write_u32(1))
        .unwrap();
    trunc_next
        .write_at(18, &ByteOrder::Little.write_u32(42))
        .unwrap();
    assert!(read_ifd_at(&trunc_next, fmt_c, 8, &tracker, &IfdReadOptions::strict()).is_err());
    let p_trunc = read_ifd_at(&trunc_next, fmt_c, 8, &tracker, &ignore_opts).unwrap();
    assert_eq!(p_trunc.next_ifd, 0);

    // BigTIFF entry overflow branches with ignore_invalid_entries = true and false
    let mut big_ov = MemIo::new();
    fmt_b.write_header(&mut big_ov, 16).unwrap();
    let mut b_ifd = Ifd::new();
    b_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![10]));
    b_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![10]));
    b_ifd.set(
        ifd_tag::SOFTWARE,
        IfdTagValue::ascii("long_software_string").unwrap(),
    );
    b_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long8(vec![100, 200]));
    b_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long8(vec![10, 10]));
    let wb = write_ifd_at(&mut big_ov, fmt_b, 16, &b_ifd, 0).unwrap();
    // Test defer_strile_load + NoMmapIo
    let no_mmap = NoMmapIo(big_ov.clone());
    let defer_opts = IfdReadOptions {
        defer_strile_load: true,
        ..IfdReadOptions::default()
    };
    let p_defer = read_ifd_at(&no_mmap, fmt_b, wb.offset, &tracker, &defer_opts).unwrap();
    assert!(!p_defer.ifd.contains(ifd_tag::STRIP_OFFSETS));
    assert!(p_defer.ifd.contains(ifd_tag::SOFTWARE));

    // Trigger L399 in reader.rs: out-of-line non-Byte/Undefined decode error via NoMmapIo
    let mut unterminated_mem = big_ov.clone();
    let sw_off = wb
        .entries
        .iter()
        .find(|e| e.tag == ifd_tag::SOFTWARE)
        .unwrap()
        .out_of_line
        .unwrap()
        .0;
    let sw_len = "long_software_string".len() as u64;
    unterminated_mem.write_at(sw_off + sw_len, b"X").unwrap();
    let no_mmap_unterm = NoMmapIo(unterminated_mem);
    let strict_ascii = IfdReadOptions {
        allow_unterminated_ascii: false,
        ..IfdReadOptions::strict()
    };
    assert!(read_ifd_at(&no_mmap_unterm, fmt_b, wb.offset, &tracker, &strict_ascii).is_err());

    // Patch 3 entries in BigTIFF for elem_count*width overflow, total_bytes > isize::MAX, val_off+total overflow
    // Entry 0 (ImageWidth): elem_count = u64::MAX / 2, dt = Short -> mul overflow
    let e0_off = wb.entries[0].entry_file_offset;
    big_ov
        .write_at(
            e0_off + 2,
            &ByteOrder::Little.write_u16(TiffDataType::Short.as_u16()),
        )
        .unwrap();
    big_ov
        .write_at(e0_off + 4, &ByteOrder::Little.write_u64(u64::MAX / 2 + 1))
        .unwrap();
    // Entry 1 (ImageLength): elem_count = (isize::MAX as u64) + 1, dt = Byte -> total_usize error
    let e1_off = wb.entries[1].entry_file_offset;
    big_ov
        .write_at(
            e1_off + 2,
            &ByteOrder::Little.write_u16(TiffDataType::Byte.as_u16()),
        )
        .unwrap();
    big_ov
        .write_at(
            e1_off + 4,
            &ByteOrder::Little.write_u64((isize::MAX as u64) + 1),
        )
        .unwrap();
    // Entry 2 (StripOffsets): val_off = u64::MAX - 4, total_bytes = 16 -> val_end overflow
    let e2_off = wb.entries[2].entry_file_offset;
    big_ov
        .write_at(e2_off + 12, &ByteOrder::Little.write_u64(u64::MAX - 4))
        .unwrap();
    let p_ov = read_ifd_at(&big_ov, fmt_b, wb.offset, &tracker, &ignore_opts).unwrap();
    assert!(!p_ov.ifd.contains(ifd_tag::IMAGE_WIDTH));
    assert!(!p_ov.ifd.contains(ifd_tag::IMAGE_LENGTH));
    assert!(!p_ov.ifd.contains(ifd_tag::STRIP_OFFSETS));

    // Also test total_usize error with ignore_invalid_entries = false
    let mut big_ov2 = MemIo::new();
    fmt_b.write_header(&mut big_ov2, 16).unwrap();
    let mut b_single = Ifd::new();
    b_single.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Byte(vec![1]));
    let ws = write_ifd_at(&mut big_ov2, fmt_b, 16, &b_single, 0).unwrap();
    big_ov2
        .write_at(
            ws.entries[0].entry_file_offset + 4,
            &ByteOrder::Little.write_u64((isize::MAX as u64) + 1),
        )
        .unwrap();
    assert!(
        read_ifd_at(
            &big_ov2,
            fmt_b,
            ws.offset,
            &tracker,
            &IfdReadOptions::strict()
        )
        .is_err()
    );

    // 5. writer.rs: try_update_ifd_in_place invalid WrittenIfd guards
    let mut w_mem = MemIo::new();
    fmt_c.write_header(&mut w_mem, 8).unwrap();
    let mut w_ifd = Ifd::new();
    w_ifd.set(
        ifd_tag::SOFTWARE,
        IfdTagValue::ascii("libtiff-rs-writer-test").unwrap(),
    );
    let written = write_ifd_at(&mut w_mem, fmt_c, 8, &w_ifd, 0).unwrap();

    let mut bad_next = written.clone();
    bad_next.next_ifd_field_offset += 1;
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &bad_next, &w_ifd, 0).unwrap());

    let mut overflow_next = written.clone();
    overflow_next.offset = u64::MAX - fmt_c.ifd_count_size() - fmt_c.ifd_entry_size();
    overflow_next.next_ifd_field_offset = u64::MAX;
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &overflow_next, &w_ifd, 0).unwrap());

    let mut bad_entry_off = written.clone();
    bad_entry_off.entries[0].entry_file_offset += 1;
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &bad_entry_off, &w_ifd, 0).unwrap());

    let mut in_header = written.clone();
    in_header.entries[0].out_of_line = Some((2, 64));
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &in_header, &w_ifd, 0).unwrap());

    let mut cap_overflow = written.clone();
    cap_overflow.entries[0].out_of_line = Some((u64::MAX - 4, 64));
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &cap_overflow, &w_ifd, 0).unwrap());

    let mut overlaps_table = written;
    overlaps_table.entries[0].out_of_line = Some((8, 64));
    assert!(!try_update_ifd_in_place(&mut w_mem, fmt_c, &overlaps_table, &w_ifd, 0).unwrap());
}
