// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for Wave 3A Re-Review #2 fixes across `ifd/tree.rs`,
//! `ifd/writer.rs`, `tags/values.rs`, `tags/registry.rs`, `tags/mod.rs`,
//! `strile.rs`, and `tag_sync.rs`.

use libtiff_core::ROWSPERSTRIP_UNSET;
use libtiff_core::common::{AllocTracker, OpenOptions, TiffError, compression};
use libtiff_core::ifd::{
    ContainerFormat, Ifd, IfdFile, IfdReadOptions, StrileKind, TagValue as IfdTagValue,
    read_ifd_at, tag as ifd_tag, write_ifd_at,
};
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::strile::StrileLayout;
use libtiff_core::tag_sync::{
    RasterOpenMode, load_ifd_file_into_state, load_ifd_file_into_state_opts, load_ifd_into_state,
    sync_state_to_ifd_file,
};
use libtiff_core::tags::{
    FieldArg, FieldDomain, FieldRegistry, IntoFieldValue, PerSampleMode, Rational, TagStore,
    TagValue, field_bits, tag_ids,
};

fn assert_alloc_limit<T: core::fmt::Debug>(res: &libtiff_core::Result<T>) {
    assert!(
        matches!(res, Err(TiffError::AllocationLimitExceeded { .. })),
        "expected AllocationLimitExceeded, got {res:?}"
    );
}

fn sum_strile_bytecounts(layout: &StrileLayout) -> u64 {
    let count = u32::try_from(layout.arrays.len()).unwrap();
    (0..count)
        .map(|i| layout.arrays.strile_bytecount(i).unwrap())
        .sum()
}

#[test]
fn test_s1_t09_clear_current_releases_sub_visited_deferred_strile_and_payload_res() {
    let opts = OpenOptions {
        max_cumulated_mem_alloc: Some(128 * 1024),
        ..OpenOptions::default()
    };

    // 1. SubIFD chain + large non-strile payload + large strile arrays -> clear_current drops used_bytes to 0.
    let mut builder = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    builder.create_custom_directory().unwrap();
    builder
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
        .unwrap();
    let sub2_off = builder.write_custom_directory().unwrap();

    builder.create_custom_directory().unwrap();
    builder
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![32]))
        .unwrap();
    builder
        .set_tag(
            ifd_tag::SUB_IFDS,
            IfdTagValue::Ifd(vec![u32::try_from(sub2_off).unwrap()]),
        )
        .unwrap();
    let sub1_off = builder.write_custom_directory().unwrap();

    builder.create_directory().unwrap();
    builder
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![64]))
        .unwrap();
    builder
        .set_tag(
            u16::try_from(tag_ids::JPEGTABLES).unwrap(),
            IfdTagValue::Undefined(vec![0xAB; 4096]),
        )
        .unwrap();
    builder
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100; 128]))
        .unwrap();
    builder
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8; 128]))
        .unwrap();
    builder
        .set_tag(
            ifd_tag::SUB_IFDS,
            IfdTagValue::Ifd(vec![u32::try_from(sub1_off).unwrap()]),
        )
        .unwrap();
    builder.write_directory().unwrap();

    let raw = builder.into_io().into_vec();
    let mut file = IfdFile::open(
        MemIo::read_only(raw),
        false,
        &opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    // Main IFD holds 4096 non-strile + 1024 strile bytes.
    assert_eq!(file.tracker().used_bytes(), 4096 + 1024);

    // Traverse into SubIFD so sub_visited is non-empty too, then clear_current.
    assert!(file.read_sub_ifd(0).unwrap());
    file.set_sub_directory(sub2_off).unwrap();
    assert!(file.tracker().used_bytes() > 0);
    file.clear_current();
    assert!(file.current_ifd().is_none());
    assert!(file.current_directory().is_none());
    assert_eq!(file.tracker().used_bytes(), 0);

    // Re-loading dir 0 works cleanly after clear_current.
    assert!(file.set_directory(0).unwrap());
    assert_eq!(file.tracker().used_bytes(), 4096 + 1024);

    // 2. Active deferred directory + non-strile payload -> clear_current releases deferred_placeholder_res too.
    let mut def_file = IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &opts).unwrap();
    def_file
        .defer_strile_array_writing(StrileKind::Strips, 128)
        .unwrap();
    def_file
        .set_tag(
            u16::try_from(tag_ids::JPEGTABLES).unwrap(),
            IfdTagValue::Undefined(vec![0x55; 2048]),
        )
        .unwrap();
    assert_eq!(def_file.tracker().used_bytes(), 128 * 16 + 2048);
    def_file.clear_current();
    assert!(def_file.current_ifd().is_none());
    assert_eq!(def_file.tracker().used_bytes(), 0);
}

#[test]
fn test_s1_t10_registry_overrides_field_arg_and_hot_slots() {
    // 1. FieldRegistry::has_overrides
    let core_reg = FieldRegistry::libtiff_core();
    assert!(!core_reg.has_overrides());
    let full_reg = FieldRegistry::full();
    assert!(!full_reg.has_overrides());

    let mut ov_reg = FieldRegistry::libtiff_core();
    let mut custom_width = ov_reg.field_with_tag(tag_ids::IMAGEWIDTH).unwrap().clone();
    custom_width.name = "OverriddenWidth";
    ov_reg.merge_field_info(&[custom_width]);
    assert!(ov_reg.has_overrides());

    // 2. FieldArg & IntoFieldValue for all 7 impls
    assert!(matches!(42u16.into_field_arg(), FieldArg::U16(42)));
    assert!(matches!(1024u32.into_field_arg(), FieldArg::U32(1024)));
    assert!(matches!(99_999u64.into_field_arg(), FieldArg::U64(99_999)));
    assert!(matches!(
        3.5f64.into_field_arg(),
        FieldArg::F64(v) if (v - 3.5).abs() < f64::EPSILON
    ));
    let rat = Rational::new(300, 1);
    assert!(matches!(rat.into_field_arg(), FieldArg::Rational(r) if r == rat));
    assert!(matches!(
        "libtiff-rs".into_field_arg(),
        FieldArg::Str("libtiff-rs")
    ));
    assert!(matches!(
        TagValue::Ascii("libtiff-rs".to_owned()).into_field_arg(),
        FieldArg::Owned(TagValue::Ascii(s)) if s == "libtiff-rs"
    ));
    assert!(matches!(
        TagValue::Bytes(vec![1, 2]).into_field_arg(),
        FieldArg::Owned(TagValue::Bytes(v)) if v == [1, 2]
    ));
    let dbg_arg = format!("{:?}", 7u16.into_field_arg());
    assert!(dbg_arg.contains("U16"));

    // 3. TagStore hot slots: empty/len/insert/update/iter sort order/persample/unset/domain isolation
    let mut reg = FieldRegistry::full();
    let mut store = TagStore::new(FieldDomain::Main);
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
    assert_eq!(store.iter().count(), 0);

    // First scalar inserts miss try_update_hot_* and insert into hot_slots; second updates hit try_update_hot_*.
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 100, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 256, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::IMAGELENGTH, 128, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::IMAGELENGTH, 512, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::ROWSPERSTRIP, 16, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u32_with_ref(&reg, tag_ids::ROWSPERSTRIP, 32, None)
            .unwrap()
    );

    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::BITSPERSAMPLE, 8, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::BITSPERSAMPLE, 16, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::PHOTOMETRIC, 1, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::PHOTOMETRIC, 2, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::ORIENTATION, 1, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::ORIENTATION, 4, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::SAMPLESPERPIXEL, 1, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::SAMPLESPERPIXEL, 3, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::RESOLUTIONUNIT, 2, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::RESOLUTIONUNIT, 3, None)
            .unwrap()
    );

    assert!(
        store
            .set_field_rational_with_ref(&reg, tag_ids::XRESOLUTION, Rational::new(72, 1), None)
            .unwrap()
    );
    assert!(
        store
            .set_field_rational_with_ref(&reg, tag_ids::XRESOLUTION, Rational::new(300, 1), None)
            .unwrap()
    );
    assert!(
        store
            .set_field_f64_with_ref(&reg, tag_ids::YRESOLUTION, 72.0, None)
            .unwrap()
    );
    assert!(
        store
            .set_field_f64_with_ref(&reg, tag_ids::YRESOLUTION, 150.0, None)
            .unwrap()
    );
    // NaN propagates Rational::from_f64 error via try_update_hot_f64_rational.
    assert!(
        store
            .set_field_f64_with_ref(&reg, tag_ids::YRESOLUTION, f64::NAN, None)
            .is_err()
    );

    // Compression (slot 3) always goes through set_field_scalar_with_ref -> commit_field_value.
    store
        .set_field(
            &mut reg,
            tag_ids::COMPRESSION,
            TagValue::Shorts(vec![compression::NONE]),
        )
        .unwrap();

    // Non-hot entries interleaved around and between hot slots:
    store
        .set_field(&mut reg, tag_ids::SUBFILETYPE, TagValue::Longs(vec![0]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::DOCUMENTNAME,
            TagValue::Ascii(String::from("doc")),
        )
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::IMAGEDESCRIPTION,
            TagValue::Ascii(String::from("desc")),
        )
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]))
        .unwrap();
    store
        .set_field(
            &mut reg,
            tag_ids::SOFTWARE,
            TagValue::Ascii(String::from("sw")),
        )
        .unwrap();
    store
        .set_field(&mut reg, tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1]))
        .unwrap();

    assert!(!store.is_empty());
    assert_eq!(store.len(), 17);
    for &t in &[
        254u32, 256, 257, 258, 259, 262, 269, 270, 274, 277, 278, 282, 283, 284, 296, 305, 339,
    ] {
        assert!(store.has_field(t), "expected tag {t}");
    }
    assert_eq!(
        store.get_field(tag_ids::IMAGEWIDTH),
        Some(&TagValue::Longs(vec![256]))
    );
    assert_eq!(
        store.get_field(tag_ids::XRESOLUTION),
        Some(&TagValue::Rationals(vec![Rational::new(300, 1)]))
    );

    let ordered_tags: Vec<u16> = store.iter().map(|(k, _)| k).collect();
    assert_eq!(
        ordered_tags,
        vec![
            254, 256, 257, 258, 259, 262, 269, 270, 274, 277, 278, 282, 283, 284, 296, 305, 339
        ]
    );

    // PerSample Multi expands BITSPERSAMPLE (hot slot) and SAMPLEFORMAT (BTreeMap entry) to spp=3.
    store
        .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Shorts(vec![1]))
        .unwrap();
    assert_eq!(store.persample_mode(), PerSampleMode::Multi);
    assert_eq!(
        store.get_field(tag_ids::BITSPERSAMPLE),
        Some(&TagValue::Shorts(vec![16, 16, 16]))
    );
    assert_eq!(
        store.get_field(tag_ids::SAMPLEFORMAT),
        Some(&TagValue::Shorts(vec![1, 1, 1]))
    );
    // In Multi mode, 1-value BITSPERSAMPLE update falls through instead of hot-updating [16,16,16].
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::BITSPERSAMPLE, 8, None)
            .is_err()
    );
    store
        .set_field(
            &mut reg,
            tag_ids::BITSPERSAMPLE,
            TagValue::Shorts(vec![8, 8, 8]),
        )
        .unwrap();
    assert_eq!(
        store.get_field(tag_ids::BITSPERSAMPLE),
        Some(&TagValue::Shorts(vec![8, 8, 8]))
    );

    // Override registry & writing_started fallthrough checks.
    assert!(
        store
            .set_field_u32_with_ref(&ov_reg, tag_ids::IMAGEWIDTH, 300, None)
            .unwrap()
    );
    store.set_writing_started(true);
    assert!(
        store
            .set_field_u16_with_ref(&reg, tag_ids::ORIENTATION, 2, None)
            .unwrap()
    );
    store.set_writing_started(false);

    // Unset checks including shared bit_pos between entries (IMAGEDEPTH) & hot slots (IMAGEWIDTH/IMAGELENGTH).
    store
        .set_field(&mut reg, tag_ids::IMAGEDEPTH, TagValue::Longs(vec![1]))
        .unwrap();
    assert!(store.is_bit_set(field_bits::IMAGE_DIMENSIONS));
    assert!(store.unset_field(&reg, tag_ids::IMAGEWIDTH));
    assert!(!store.unset_field(&reg, tag_ids::IMAGEWIDTH));
    assert!(!store.unset_field(&reg, 70_000));
    assert!(store.is_bit_set(field_bits::IMAGE_DIMENSIONS));
    assert!(store.unset_field(&reg, tag_ids::IMAGEDEPTH));
    assert!(store.is_bit_set(field_bits::IMAGE_DIMENSIONS));
    assert!(store.unset_field(&reg, tag_ids::IMAGELENGTH));
    assert!(!store.is_bit_set(field_bits::IMAGE_DIMENSIONS));

    // Unset all remaining tags -> is_empty() becomes true.
    let rem: Vec<u32> = store.iter().map(|(k, _)| u32::from(k)).collect();
    for t in rem {
        assert!(store.unset_field(&reg, t));
    }
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);

    // Non-Main domain never touches hot_slots; try_update_hot_* safely returns false/Ok(false).
    let mut exif = TagStore::new(FieldDomain::Exif);
    assert!(exif.is_empty());
    assert!(!exif.has_field(tag_ids::IMAGEWIDTH));
    exif.set_auto_register_anonymous(false);
    assert!(
        exif.set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 10, None)
            .is_err()
    );
    exif.set_auto_register_anonymous(true);
    assert!(
        !exif
            .set_field_u16_with_ref(&reg, tag_ids::ORIENTATION, 1, None)
            .unwrap()
    );
    assert!(
        !exif
            .set_field_rational_with_ref(&reg, tag_ids::XRESOLUTION, Rational::new(72, 1), None)
            .unwrap()
    );
    assert!(
        !exif
            .set_field_f64_with_ref(&reg, tag_ids::XRESOLUTION, 72.0, None)
            .unwrap()
    );
    exif.set_field(
        &mut reg,
        33434,
        TagValue::Rationals(vec![Rational::new(1, 125)]),
    )
    .unwrap();
    assert_eq!(exif.len(), 1);
    assert!(!exif.is_empty());
    assert_eq!(exif.iter().count(), 1);
    assert!(exif.unset_field(&reg, 33434));
    assert!(exif.is_empty());
}

#[test]
fn test_s1_t10_ojpeg_jif_only_flag_and_absent_strile_tags() {
    let mut reg = FieldRegistry::full();
    let opts = OpenOptions::default();
    let tracker = AllocTracker::new(&opts);
    let mode = RasterOpenMode::parse("r", &opts).unwrap();

    // Single-strip Contig OJPEG with JPEGInterchangeFormat (no StripOffsets/StripByteCounts).
    let mut ifd_jif = Ifd::new();
    ifd_jif.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]));
    ifd_jif.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]));
    ifd_jif.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![16]));
    ifd_jif.set(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::OJPEG]),
    );
    ifd_jif.set(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![6]),
    ); // YCbCr
    ifd_jif.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]));
    ifd_jif.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 8, 8]));
    ifd_jif.set(513, IfdTagValue::Long(vec![128])); // JPEGInterchangeFormat
    ifd_jif.set(514, IfdTagValue::Long(vec![64])); // JPEGInterchangeFormatLength

    let loaded_jif = load_ifd_into_state(
        &ifd_jif,
        FieldDomain::Main,
        &opts,
        &mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(loaded_jif.ojpeg_jif_only);
    assert!(!loaded_jif.store.has_field(tag_ids::STRIPOFFSETS));
    assert!(!loaded_jif.store.has_field(tag_ids::STRIPBYTECOUNTS));
    assert_eq!(loaded_jif.layout.arrays.len(), 1);
    assert_eq!(loaded_jif.layout.arrays.strile_offset(0).unwrap(), 0);
    assert_eq!(loaded_jif.layout.arrays.strile_bytecount(0).unwrap(), 0);

    // OJPEG with explicit StripOffsets has ojpeg_jif_only == false.
    let mut ifd_with_off = ifd_jif;
    ifd_with_off.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![128]));
    ifd_with_off.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![64]));
    let loaded_std = load_ifd_into_state(
        &ifd_with_off,
        FieldDomain::Main,
        &opts,
        &mode,
        4096,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(!loaded_std.ojpeg_jif_only);
}

#[test]
fn test_s1_t11_bc150k_100k_oversized_short_and_sparse_across_open_modes() {
    let mut reg = FieldRegistry::full();
    let opts_chop = OpenOptions {
        strip_chop: true,
        ..OpenOptions::default()
    };
    let opts_nochop = OpenOptions {
        strip_chop: false,
        ..OpenOptions::default()
    };
    let tracker = AllocTracker::new(&opts_chop);

    // 1. Direct StrileLayout::chop_single_uncompressed_strip_with_tracker:
    //    100x1000 uncompressed NONE (total_estimated = 100_000), orig_bc = 150_000 -> clamps remaining to 100_000.
    let mut layout = StrileLayout::new_stripped(100, 1000, 8, 1, ROWSPERSTRIP_UNSET);
    layout.compression = compression::NONE;
    layout.strip_chop = true;
    layout.arrays.load(vec![8], vec![150_000], 1).unwrap();
    assert!(
        layout
            .chop_single_uncompressed_strip_with_tracker(None, Some(&tracker))
            .unwrap()
    );
    let total_chopped_bytes = sum_strile_bytecounts(&layout);
    assert_eq!(total_chopped_bytes, 100_000);

    // 2. load_ifd_into_state with 100x1000 NONE and StripByteCounts=[150_000]:
    let mut ifd_ov = Ifd::new();
    ifd_ov.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![100]));
    ifd_ov.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1000]));
    ifd_ov.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
    ifd_ov.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]));
    ifd_ov.set(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::NONE]),
    );
    ifd_ov.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]));
    ifd_ov.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![150_000]));

    // Truncated stream (off0 + 150_000 > stream_len=120_000) clamps counts[0] to 100_000 across r, r+, rc, rD.
    for (mode_str, opt) in [
        ("r", &opts_chop),
        ("r+", &opts_chop),
        ("rD", &opts_chop),
        ("rc", &opts_nochop),
    ] {
        let mode = RasterOpenMode::parse(mode_str, opt).unwrap();
        let st = load_ifd_into_state(
            &ifd_ov,
            FieldDomain::Main,
            opt,
            &mode,
            120_000,
            &mut reg,
            &tracker,
        )
        .unwrap();
        if mode_str == "rc" || !st.strip_chop_applied {
            assert_eq!(st.layout.arrays.strile_bytecount(0).unwrap(), 100_000);
        } else {
            assert_eq!(sum_strile_bytecounts(&st.layout), 100_000);
        }
    }

    // Generous stream (off0 + 150_000 <= stream_len=200_000): "rc" preserves 150_000, while strip_chop clamps remaining to 100_000.
    let mode_rc = RasterOpenMode::parse("rc", &opts_nochop).unwrap();
    let st_rc_gen = load_ifd_into_state(
        &ifd_ov,
        FieldDomain::Main,
        &opts_nochop,
        &mode_rc,
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        st_rc_gen.layout.arrays.strile_bytecount(0).unwrap(),
        150_000
    );

    let mode_r = RasterOpenMode::parse("r", &opts_chop).unwrap();
    let st_r_gen = load_ifd_into_state(
        &ifd_ov,
        FieldDomain::Main,
        &opts_chop,
        &mode_r,
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert!(st_r_gen.strip_chop_applied);
    assert_eq!(sum_strile_bytecounts(&st_r_gen.layout), 100_000);

    // 3. Short single strip (counts[0]=50_000 < 100_000): "r" clamps up to 100_000, "r+" preserves 50_000.
    let mut ifd_short = ifd_ov.clone();
    ifd_short.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![50_000]));
    let st_short_r = load_ifd_into_state(
        &ifd_short,
        FieldDomain::Main,
        &opts_nochop,
        &RasterOpenMode::parse("r", &opts_nochop).unwrap(),
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        st_short_r.layout.arrays.strile_bytecount(0).unwrap(),
        100_000
    );

    let st_short_rw_nochop = load_ifd_into_state(
        &ifd_short,
        FieldDomain::Main,
        &opts_nochop,
        &RasterOpenMode::parse("r+", &opts_nochop).unwrap(),
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(
        st_short_rw_nochop
            .layout
            .arrays
            .strile_bytecount(0)
            .unwrap(),
        50_000
    );

    let st_short_rw_chop = load_ifd_into_state(
        &ifd_short,
        FieldDomain::Main,
        &opts_chop,
        &RasterOpenMode::parse("r+", &opts_chop).unwrap(),
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(sum_strile_bytecounts(&st_short_rw_chop.layout), 50_000);

    // 4. Sparse (off0 == 0, count == 0) remains (0, 0).
    let mut ifd_sparse = ifd_ov;
    ifd_sparse.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]));
    ifd_sparse.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]));
    let st_sparse = load_ifd_into_state(
        &ifd_sparse,
        FieldDomain::Main,
        &opts_chop,
        &mode_r,
        200_000,
        &mut reg,
        &tracker,
    )
    .unwrap();
    assert_eq!(st_sparse.layout.arrays.strile_offset(0).unwrap(), 0);
    assert_eq!(st_sparse.layout.arrays.strile_bytecount(0).unwrap(), 0);
}

#[test]
fn test_s1_t11_sparse_128mib_rewrite_directory_and_writer_budget() {
    // 1. 128 MiB single-strip sparse Classic & BigTIFF (8192 x 16,384, NONE -> chopped into 16,384 strips)
    //    opened in "r+" under 300 KiB cap: Chopped caches (262,144 B) + committed_strips (16,384 B) = 278,528 B
    //    at rewrite_directory(); write_strile_arrays_to_state MUST reject cleanly without exceeding 300 KiB!
    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        let mut src = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
        src.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8192]))
            .unwrap();
        src.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16_384]))
            .unwrap();
        src.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        src.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
            .unwrap();
        src.set_tag(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::NONE]),
        )
        .unwrap();
        src.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![0]))
            .unwrap();
        src.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]))
            .unwrap();
        src.write_directory().unwrap();
        let raw = src.into_io().into_vec();

        let cap_opts = OpenOptions {
            max_cumulated_mem_alloc: Some(300 * 1024),
            strip_chop: true,
            ..OpenOptions::default()
        };
        let mut tf = TiffFile::open_with_options(
            MemIo::from_vec(raw),
            "r+",
            cap_opts,
            IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(tf.tracker().used_bytes(), 16_384);
        assert_alloc_limit(&tf.rewrite_directory());
        assert_eq!(tf.tracker().used_bytes(), 278_528);
        assert!(tf.tracker().used_bytes() <= 300 * 1024);
    }

    // 2. Classic u32 overflow check inside write_strile_arrays_to_state (validates BEFORE reserving/allocating).
    let mut classic_ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    let reg = FieldRegistry::libtiff_core();
    let mut store = TagStore::new(FieldDomain::Main);
    let mut layout = StrileLayout::new_stripped(8, 2, 8, 1, 1);
    layout
        .arrays
        .load(vec![u64::from(u32::MAX) + 1, 100], vec![8, 8], 2)
        .unwrap();
    assert!(matches!(
        sync_state_to_ifd_file(&store, &layout, false, true, &mut classic_ifd),
        Err(TiffError::Overflow(_))
    ));
    let mut layout_bad_bc = StrileLayout::new_stripped(8, 2, 8, 1, 1);
    layout_bad_bc
        .arrays
        .load(vec![100, 200], vec![8, u64::from(u32::MAX) + 1], 2)
        .unwrap();
    assert!(matches!(
        sync_state_to_ifd_file(&store, &layout_bad_bc, false, true, &mut classic_ifd),
        Err(TiffError::Overflow(_))
    ));
    assert_eq!(classic_ifd.tracker().used_bytes(), 0);
    // Tiled BigTIFF sync_state_to_ifd_file path (covers is_tiled == true & BigTIFF alloc)
    let mut big_tile_ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions {
            max_cumulated_mem_alloc: Some(64 * 1024),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let mut tile_layout = StrileLayout::new_tiled(16, 16, 16, 16, 8, 1);
    tile_layout.arrays.load(vec![500], vec![256], 1).unwrap();
    store
        .set_field(
            &mut FieldRegistry::libtiff_core(),
            tag_ids::IMAGEWIDTH,
            TagValue::Longs(vec![16]),
        )
        .unwrap();
    sync_state_to_ifd_file(&store, &tile_layout, true, true, &mut big_tile_ifd).unwrap();
    assert_eq!(big_tile_ifd.tracker().used_bytes(), 16);
    drop(reg);

    // 3. write_ifd_at / write_ifd_at_budgeted: two-write output parity + tight cumulative cap rejection.
    let mut ool_ifd = Ifd::new();
    ool_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![64]));
    ool_ifd.set(
        u16::try_from(tag_ids::JPEGTABLES).unwrap(),
        IfdTagValue::Undefined(vec![0xCD; 4096]),
    );
    let mut raw_mem = MemIo::new();
    let written =
        write_ifd_at(&mut raw_mem, ContainerFormat::classic_le(), 8, &ool_ifd, 0).unwrap();
    let parsed = read_ifd_at(
        &raw_mem,
        ContainerFormat::classic_le(),
        written.offset,
        &AllocTracker::new(&OpenOptions::default()),
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(parsed.ifd, ool_ifd);

    let tight_ifd_opts = OpenOptions {
        max_cumulated_mem_alloc: Some(4500),
        ..OpenOptions::default()
    };
    let mut capped_ifd =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &tight_ifd_opts).unwrap();
    capped_ifd
        .set_tag(
            u16::try_from(tag_ids::JPEGTABLES).unwrap(),
            IfdTagValue::Undefined(vec![0xEF; 4096]),
        )
        .unwrap();
    // current_payload_res = 4096 B; write_ifd_at_budgeted needs 4096 + table + records -> fails cleanly.
    assert_alloc_limit(&capped_ifd.rewrite_directory());
    assert_eq!(capped_ifd.tracker().used_bytes(), 4096);
    capped_ifd.clear_current();
    assert_eq!(capped_ifd.tracker().used_bytes(), 0);
}

#[test]
fn test_s1_t19_ifd_and_tag_store_960k_payload_budget_enforcement() {
    let mut reg = FieldRegistry::full();
    let mode_r = RasterOpenMode::parse("r", &OpenOptions::default()).unwrap();

    for fmt in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        // Build valid TIFF with 960 KB JPEGTABLES in IFD0 and 64 KB Software in IFD1.
        let mut builder = IfdFile::create(MemIo::new(), fmt, &OpenOptions::default()).unwrap();
        builder
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        builder
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![16]))
            .unwrap();
        builder
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        builder
            .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
            .unwrap();
        builder
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![16]))
            .unwrap();
        builder
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        builder
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![256]))
            .unwrap();
        builder
            .set_tag(
                u16::try_from(tag_ids::JPEGTABLES).unwrap(),
                IfdTagValue::Undefined(vec![0x42; 960_000]),
            )
            .unwrap();
        builder.write_directory().unwrap();

        builder
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
            .unwrap();
        builder
            .set_tag(ifd_tag::SOFTWARE, IfdTagValue::Ascii(vec![b'x'; 65_536]))
            .unwrap();
        builder.write_directory().unwrap();
        let raw = builder.into_io().into_vec();

        // 1. Cap = 1.5 MB: IfdFile::open charges 960 KB to current_payload_res;
        //    cloning 960 KB JPEGTABLES into TagStore MUST fail before allocating 1.92 MB!
        let cap_1_5mb = OpenOptions {
            max_cumulated_mem_alloc: Some(1_500_000),
            ..OpenOptions::default()
        };
        let mut f_1_5 = IfdFile::open(
            MemIo::read_only(raw.clone()),
            false,
            &cap_1_5mb,
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert_eq!(f_1_5.tracker().used_bytes(), 960_000);
        assert_alloc_limit(&load_ifd_file_into_state_opts(
            &f_1_5,
            FieldDomain::Main,
            &cap_1_5mb,
            &mode_r,
            raw.len() as u64,
            &mut reg,
            true,
        ));
        assert_eq!(f_1_5.tracker().used_bytes(), 960_000);

        // Switching to IFD1 (65,537 B NUL-terminated ASCII + 192 B main-chain index upgrade) updates current_payload_res downward.
        assert!(f_1_5.set_directory(1).unwrap());
        assert_eq!(f_1_5.tracker().used_bytes(), 65_537 + 192);
        // Reloading IFD0 under tight remaining budget checks 65,537 + 960,000 <= 1,500,000 -> succeeds.
        assert!(f_1_5.set_directory(0).unwrap());
        assert_eq!(f_1_5.tracker().used_bytes(), 960_000 + 192);
        f_1_5.clear_current();
        assert_eq!(f_1_5.tracker().used_bytes(), 192);

        // 2. Cap = 2.2 MB: load_ifd_file_into_state succeeds and holds 960 KB in tags_payload_res.
        let cap_2_2mb = OpenOptions {
            max_cumulated_mem_alloc: Some(2_200_000),
            ..OpenOptions::default()
        };
        let mut f_2_2 = IfdFile::open(
            MemIo::read_only(raw.clone()),
            false,
            &cap_2_2mb,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let loaded = load_ifd_file_into_state(
            &f_2_2,
            FieldDomain::Main,
            &cap_2_2mb,
            &mode_r,
            raw.len() as u64,
            &mut reg,
        )
        .unwrap();
        assert_eq!(loaded.tags_payload_res.bytes(), 960_000);
        assert_eq!(f_2_2.tracker().used_bytes(), 1_920_000 + 16);
        drop(loaded);
        assert_eq!(f_2_2.tracker().used_bytes(), 960_000);
        f_2_2.clear_current();
        assert_eq!(f_2_2.tracker().used_bytes(), 0);
    }

    // 3. set_tag & remove_tag maintain current_payload_res & strile_tags_res accurately under cap.
    let tag_opts = OpenOptions {
        max_cumulated_mem_alloc: Some(8192),
        ..OpenOptions::default()
    };
    let mut mut_f =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &tag_opts).unwrap();
    mut_f
        .set_tag(
            u16::try_from(tag_ids::JPEGTABLES).unwrap(),
            IfdTagValue::Undefined(vec![1; 4096]),
        )
        .unwrap();
    assert_eq!(mut_f.tracker().used_bytes(), 4096);
    mut_f
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100; 256]))
        .unwrap();
    assert_eq!(mut_f.tracker().used_bytes(), 4096 + 1024);
    assert_alloc_limit(&mut_f.set_tag(
        u16::try_from(tag_ids::JPEGTABLES).unwrap(),
        IfdTagValue::Undefined(vec![2; 7500]),
    ));
    assert_alloc_limit(&mut_f.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100; 1025])));
    assert!(mut_f.remove_tag(ifd_tag::STRIP_OFFSETS).unwrap().is_some());
    assert_eq!(mut_f.tracker().used_bytes(), 4096);
    assert!(
        mut_f
            .remove_tag(u16::try_from(tag_ids::JPEGTABLES).unwrap())
            .unwrap()
            .is_some()
    );
    assert_eq!(mut_f.tracker().used_bytes(), 0);

    // 4. Coerced / ASCII payload tag under load_ifd_file_into_state charges tags_payload_res accurately.
    let mut coerce_builder = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    coerce_builder
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![64]))
        .unwrap();
    coerce_builder
        .set_tag(ifd_tag::SOFTWARE, IfdTagValue::Ascii(vec![b'A'; 4096]))
        .unwrap();
    coerce_builder
        .set_tag(
            u16::try_from(tag_ids::COLORMAP).unwrap(),
            IfdTagValue::Byte(vec![7u8; 768]),
        )
        .unwrap();
    coerce_builder.write_directory().unwrap();
    let coerce_raw = coerce_builder.into_io().into_vec();
    let coerce_opts = OpenOptions {
        max_cumulated_mem_alloc: Some(32 * 1024),
        ..OpenOptions::default()
    };
    let mut cf = IfdFile::open(
        MemIo::read_only(coerce_raw.clone()),
        false,
        &coerce_opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    let loaded_coerce = load_ifd_file_into_state(
        &cf,
        FieldDomain::Main,
        &coerce_opts,
        &mode_r,
        coerce_raw.len() as u64,
        &mut reg,
    )
    .unwrap();
    // SOFTWARE = 4096 B (parse_single_ascii strips trailing NUL), COLORMAP = 768 * 2 = 1536 B (Byte -> Short).
    assert_eq!(loaded_coerce.tags_payload_res.bytes(), 4096 + 768 * 2);
    drop(loaded_coerce);
    cf.clear_current();
    assert_eq!(cf.tracker().used_bytes(), 0);
}
