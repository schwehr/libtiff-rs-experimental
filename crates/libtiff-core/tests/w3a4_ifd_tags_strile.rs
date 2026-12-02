// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Regression tests for Stage 4 Wave 3A fixes (`SAFE-S1T09-W3R3-001`,
//! `SAFE-S1T09-W3R3-002`, and `SAFE-S1T11-W3R3-001`) across `common.rs`,
//! `strile.rs`, `ifd/types.rs`, `ifd/writer.rs`, `ifd/tree.rs`, and `tag_sync.rs`.

use std::sync::Arc;

use libtiff_core::common::{AllocTracker, OpenOptions, TiffError, compression};
use libtiff_core::ifd::{
    ContainerFormat, IfdFile, IfdReadOptions, StrileKind, TagValue as IfdTagValue, tag as ifd_tag,
    write_ifd_at, writer::try_update_ifd_in_place_returning,
};
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::strile::{ROWSPERSTRIP_UNSET, StrileArrays};
use libtiff_core::tag_sync::{
    RasterOpenMode, ensure_ifd_strile_arrays, load_ifd_file_into_state, sync_state_to_ifd_file,
};
use libtiff_core::tags::{
    FieldDomain, FieldRegistry, PerSampleMode, Rational, SRational, TagStore, TagValue, tag_ids,
};

fn assert_alloc_limit<T>(res: &libtiff_core::Result<T>) {
    match res {
        Ok(_) => panic!("expected AllocationLimitExceeded, got Ok"),
        Err(TiffError::AllocationLimitExceeded { .. }) => {}
        Err(other) => panic!("expected AllocationLimitExceeded, got Err({other:?})"),
    }
}

#[test]
fn test_safe_s1t09_w3r3_002_aggregate_alloc_tracker_and_strile_arrays() {
    let tracker = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(100),
        max_cumulated_mem_alloc: Some(250),
        ..OpenOptions::default()
    }));

    // Individual check_single rejects >100, while aggregate methods allow 160 <= 250.
    assert_alloc_limit(&tracker.try_alloc(120));
    let agg_guard = tracker.try_alloc_aggregate(160).unwrap();
    assert_eq!(tracker.used_bytes(), 160);
    assert_alloc_limit(&tracker.try_alloc_aggregate(100));
    drop(agg_guard);
    assert_eq!(tracker.used_bytes(), 0);

    let mut owned = tracker.try_alloc_owned_aggregate(160).unwrap();
    assert_eq!(owned.bytes(), 160);
    assert_eq!(tracker.used_bytes(), 160);
    owned.resize_aggregate(160).unwrap(); // no-op
    owned.resize_aggregate(120).unwrap(); // shrink
    assert_eq!(tracker.used_bytes(), 120);
    owned.resize_aggregate(200).unwrap(); // grow <= 250
    assert_eq!(tracker.used_bytes(), 200);
    assert_alloc_limit(&owned.resize_aggregate(300)); // > 250 cumulated
    assert_eq!(tracker.used_bytes(), 200);
    tracker.try_alloc_delta_aggregate(50, 50).unwrap();
    drop(owned);
    assert_eq!(tracker.used_bytes(), 0);

    // StrileArrays enforces per-array max_single (count*8) rather than two-array sum (count*16).
    let strile_tracker = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(80),
        max_cumulated_mem_alloc: Some(256),
        ..OpenOptions::default()
    }));
    let mut arr = StrileArrays::new();
    arr.load(vec![10; 8], vec![20; 8], 8).unwrap(); // 64 B each, 128 B total (> 80 max_single)
    arr.set_tracker_checked(Arc::clone(&strile_tracker))
        .unwrap();
    assert_eq!(strile_tracker.used_bytes(), 128);
    // Re-attaching same tracker tests sync_persistent_budget with live_bytes=128, single_max=64.
    arr.set_tracker_checked(Arc::clone(&strile_tracker))
        .unwrap();
    assert_eq!(strile_tracker.used_bytes(), 128);
    arr.grow_strips(10, 10, Some(&strile_tracker)).unwrap(); // 80 B each, 160 B total
    assert_eq!(strile_tracker.used_bytes(), 160);
    assert_alloc_limit(&arr.grow_strips(11, 11, Some(&strile_tracker))); // 88 B > 80 max_single
    assert_eq!(strile_tracker.used_bytes(), 160);

    let mut arr2 = StrileArrays::new();
    arr2.set_tracker(Arc::clone(&strile_tracker));
    assert_alloc_limit(&arr2.allocate(8, 8, None)); // +128 B -> 288 > 256 fails cumulated!
}

#[test]
fn test_safe_s1t09_w3r3_002_strile_arrays_split_budget_and_open_repros() {
    let strile_tracker = Arc::new(AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(80),
        max_cumulated_mem_alloc: Some(256),
        ..OpenOptions::default()
    }));
    let mut arr = StrileArrays::new();
    arr.set_tracker(Arc::clone(&strile_tracker));
    arr.allocate(8, 8, None).unwrap(); // 64 B per vec <= 80, 128 B total <= 256
    assert_eq!(strile_tracker.used_bytes(), 128);
    arr.grow_strips(10, 10, None).unwrap(); // 80 B per vec <= 80, 160 B total <= 256
    assert_eq!(strile_tracker.used_bytes(), 160);
    assert_alloc_limit(&arr.grow_strips(11, 11, None)); // 88 B > 80
    assert_eq!(strile_tracker.used_bytes(), 160);
    let other_tracker = AllocTracker::new(&OpenOptions {
        max_single_mem_alloc: Some(80),
        max_cumulated_mem_alloc: Some(256),
        ..OpenOptions::default()
    });
    assert_alloc_limit(&arr.grow_strips(11, 11, Some(&other_tracker)));
    drop(arr);
    assert_eq!(strile_tracker.used_bytes(), 0);

    let cap_opts = OpenOptions {
        max_single_mem_alloc: Some(100 * 1024),
        max_cumulated_mem_alloc: Some(1024 * 1024),
        ..OpenOptions::default()
    };

    // 1. Classic TIFF with two 60 KiB tags (each <= 100 KiB, aggregate 120 KiB > 100 KiB).
    let mut classic_src = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    classic_src
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
        .unwrap();
    classic_src
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![64]))
        .unwrap();
    classic_src
        .set_tag(
            ifd_tag::IMAGE_DESCRIPTION,
            IfdTagValue::Ascii(vec![b'D'; 60 * 1024]),
        )
        .unwrap();
    classic_src
        .set_tag(ifd_tag::SOFTWARE, IfdTagValue::Ascii(vec![b'S'; 60 * 1024]))
        .unwrap();
    classic_src
        .set_tag(
            u16::try_from(tag_ids::ICCPROFILE).unwrap(),
            IfdTagValue::Undefined(vec![0x5A; 60 * 1024]),
        )
        .unwrap();
    classic_src.write_directory().unwrap();
    let classic_raw = classic_src.into_io().into_vec();

    let ifd_classic = IfdFile::open(
        MemIo::read_only(classic_raw.clone()),
        false,
        &cap_opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert!(
        ifd_classic
            .current_ifd()
            .unwrap()
            .get(ifd_tag::IMAGE_DESCRIPTION)
            .is_some()
    );
    drop(ifd_classic);

    let tf_classic = TiffFile::open_with_options(
        MemIo::read_only(classic_raw.clone()),
        "r",
        cap_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(tf_classic.has_field(tag_ids::IMAGEDESCRIPTION));
    assert!(tf_classic.has_field(tag_ids::SOFTWARE));
    assert!(tf_classic.has_field(tag_ids::ICCPROFILE));
    drop(tf_classic);

    // Writable IfdFile accepts two 60 KiB tags and rejects a single 120 KiB tag.
    let mut mut_ifd =
        IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &cap_opts).unwrap();
    mut_ifd
        .set_tag(
            ifd_tag::IMAGE_DESCRIPTION,
            IfdTagValue::Undefined(vec![1; 60 * 1024]),
        )
        .unwrap();
    mut_ifd
        .set_tag(
            ifd_tag::SOFTWARE,
            IfdTagValue::Undefined(vec![2; 60 * 1024]),
        )
        .unwrap();
    assert_alloc_limit(&mut_ifd.set_tag(
        u16::try_from(tag_ids::JPEGTABLES).unwrap(),
        IfdTagValue::Undefined(vec![3; 120 * 1024]),
    ));
    assert_eq!(mut_ifd.tracker().used_bytes(), 120 * 1024);
    assert!(mut_ifd.remove_tag(ifd_tag::SOFTWARE).unwrap().is_some());
    assert_eq!(mut_ifd.tracker().used_bytes(), 60 * 1024);

    // 2. 8,000-strip BigTIFF (64,000 B offsets + 64,000 B bytecounts = 128,000 B > 100 KiB single).
    let mut big_tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    big_tf.set_field(tag_ids::IMAGEWIDTH, 4u32).unwrap();
    big_tf.set_field(tag_ids::IMAGELENGTH, 8_000u32).unwrap();
    big_tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).unwrap();
    big_tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).unwrap();
    big_tf.set_field(tag_ids::ROWSPERSTRIP, 1u32).unwrap();
    big_tf
        .set_field(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    for s in 0..8_000u32 {
        big_tf
            .write_encoded_strip(s, &[u8::try_from(s & 0xFF).unwrap(); 4])
            .unwrap();
    }
    big_tf.write_directory().unwrap();
    let big_8k_raw = big_tf.into_io().into_vec();

    let ifd_8k = IfdFile::open(
        MemIo::read_only(big_8k_raw.clone()),
        false,
        &cap_opts,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        ifd_8k
            .current_ifd()
            .unwrap()
            .get(ifd_tag::STRIP_OFFSETS)
            .unwrap()
            .count(),
        8_000
    );
    drop(ifd_8k);

    let mut tf_8k = TiffFile::open_with_options(
        MemIo::read_only(big_8k_raw.clone()),
        "r",
        cap_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(tf_8k.number_of_strips().unwrap(), 8_000);
    let mut row = [0u8; 4];
    assert_eq!(tf_8k.read_encoded_strip(7_999, &mut row).unwrap(), 4);
    assert_eq!(row, [u8::try_from(7_999_u32 % 256).unwrap(); 4]);
    drop(tf_8k);

    // Deferred 8,000-strip BigTIFF creation also succeeds under max_single=100 KiB.
    let mut def_8k =
        IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &cap_opts).unwrap();
    def_8k
        .defer_strile_array_writing(StrileKind::Strips, 8_000)
        .unwrap();
    assert_eq!(def_8k.tracker().used_bytes(), 8_000 * 16);
    def_8k.clear_current();
    assert_eq!(def_8k.tracker().used_bytes(), 0);

    // 3. Single 120 KiB tag & single 15,000-strip (120,000 B) array MUST still be rejected!
    let mut single_120k = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    single_120k
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    single_120k
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    single_120k
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
        .unwrap();
    single_120k
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![64]))
        .unwrap();
    single_120k
        .set_tag(
            ifd_tag::IMAGE_DESCRIPTION,
            IfdTagValue::Ascii(vec![b'X'; 120 * 1024]),
        )
        .unwrap();
    single_120k.write_directory().unwrap();
    let single_120k_raw = single_120k.into_io().into_vec();
    assert_alloc_limit(&IfdFile::open(
        MemIo::read_only(single_120k_raw.clone()),
        false,
        &cap_opts,
        &IfdReadOptions::default(),
    ));
    assert_alloc_limit(&TiffFile::open_with_options(
        MemIo::read_only(single_120k_raw),
        "r",
        cap_opts.clone(),
        IfdReadOptions::default(),
    ));

    let mut big_15k = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    big_15k
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    big_15k
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![15_000]))
        .unwrap();
    big_15k
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long8(vec![8; 15_000]))
        .unwrap();
    big_15k
        .set_tag(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Long8(vec![4; 15_000]),
        )
        .unwrap();
    big_15k.write_directory().unwrap();
    let big_15k_raw = big_15k.into_io().into_vec();
    assert_alloc_limit(&IfdFile::open(
        MemIo::read_only(big_15k_raw.clone()),
        false,
        &cap_opts,
        &IfdReadOptions::default(),
    ));
    assert_alloc_limit(&TiffFile::open_with_options(
        MemIo::read_only(big_15k_raw),
        "r",
        cap_opts,
        IfdReadOptions::default(),
    ));
}

#[test]
fn test_safe_s1t09_w3r3_001_ascii_exact_in_place_and_sync_zero_clone() {
    // 1. Two-pass ascii / ascii_multi allocates exact capacity without doubling.
    let big_s = "A".repeat(262_143);
    let IfdTagValue::Ascii(v) = IfdTagValue::ascii(&big_s).unwrap() else {
        panic!("expected Ascii");
    };
    assert_eq!(v.len(), 262_144);
    assert_eq!(v.capacity(), 262_144);

    let IfdTagValue::Ascii(mv) =
        IfdTagValue::ascii_multi(&[&"B".repeat(100_000), &"C".repeat(162_142)]).unwrap()
    else {
        panic!("expected Ascii");
    };
    assert_eq!(mv.len(), 262_144);
    assert_eq!(mv.capacity(), 262_144);

    // 2. Build BigTIFF with 256 KiB ImageDescription (262,143 chars + NUL = 262,144 B).
    let mut builder = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        OpenOptions::default(),
    )
    .unwrap();
    builder.set_field(tag_ids::IMAGEWIDTH, 4u32).unwrap();
    builder.set_field(tag_ids::IMAGELENGTH, 4u32).unwrap();
    builder.set_field(tag_ids::BITSPERSAMPLE, 8u16).unwrap();
    builder.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).unwrap();
    builder.set_field(tag_ids::ROWSPERSTRIP, 4u32).unwrap();
    builder.set_field(tag_ids::ORIENTATION, 1u16).unwrap();
    builder
        .set_field(tag_ids::IMAGEDESCRIPTION, big_s.as_str())
        .unwrap();
    builder.write_encoded_strip(0, &[0x11; 16]).unwrap();
    builder.write_directory().unwrap();
    let raw_256k = builder.into_io().into_vec();

    // 2a. IfdFile::checkpoint_directory under cap = 280 KiB succeeds in-place (zero-copy raw_encoded_slice).
    let cap_280k = OpenOptions {
        max_cumulated_mem_alloc: Some(280 * 1024),
        ..OpenOptions::default()
    };
    let mut ifd_f = IfdFile::open(
        MemIo::from_vec(raw_256k.clone()),
        true,
        &cap_280k,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(ifd_f.tracker().used_bytes(), 262_144);
    ifd_f
        .set_tag(
            u16::try_from(tag_ids::ORIENTATION).unwrap(),
            IfdTagValue::Short(vec![6]),
        )
        .unwrap();
    let off = ifd_f.checkpoint_directory().unwrap();
    assert_eq!(off, 32);
    assert_eq!(ifd_f.tracker().used_bytes(), 262_144);
    let reopened = IfdFile::open(
        MemIo::read_only(ifd_f.into_io().into_vec()),
        false,
        &cap_280k,
        &IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        reopened
            .current_ifd()
            .unwrap()
            .get(u16::try_from(tag_ids::ORIENTATION).unwrap()),
        Some(&IfdTagValue::Short(vec![6]))
    );

    // 2b. TiffFile::checkpoint_directory under cap = 560 KiB succeeds in-place with zero-clone sync.
    let cap_560k = OpenOptions {
        max_cumulated_mem_alloc: Some(560 * 1024),
        ..OpenOptions::default()
    };
    let mut tf = TiffFile::open_with_options(
        MemIo::from_vec(raw_256k),
        "r+",
        cap_560k.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    let before_used = tf.tracker().used_bytes();
    assert_eq!(before_used, 524_304);
    tf.set_field(tag_ids::ORIENTATION, 3u16).unwrap();
    let cp_off = tf.checkpoint_directory().unwrap();
    assert_eq!(cp_off, 32);
    assert_eq!(tf.tracker().used_bytes(), 524_320);
    let tf_re = TiffFile::open_with_options(
        MemIo::read_only(tf.into_io().into_vec()),
        "r",
        cap_560k,
        IfdReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        tf_re.get_field(tag_ids::ORIENTATION).unwrap().first_u64(),
        Some(3)
    );

    // 3. Budgeted in-place writer scratch guard: non-raw Long8/unterminated Ascii vs raw Byte/Undefined/Ascii.
    let mut l8_src = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    l8_src
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    l8_src
        .set_tag(
            65_100,
            IfdTagValue::Long8(vec![0x1122_3344_5566_7788; 32_768]),
        )
        .unwrap(); // 256 KiB Long8 (requires out_scratch)
    l8_src
        .set_tag(
            65_101,
            IfdTagValue::Ascii(b"unterminated-ascii-long".to_vec()),
        )
        .unwrap();
    l8_src.write_directory().unwrap();
    let l8_raw = l8_src.into_io().into_vec();

    // Under cap = 280 KiB, in-place checkpoint on 256 KiB Long8 rejects cleanly on _scratch_guard.
    let mut l8_tight = IfdFile::open(
        MemIo::from_vec(l8_raw.clone()),
        true,
        &cap_280k,
        &IfdReadOptions::default(),
    )
    .unwrap();
    l8_tight
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
        .unwrap();
    assert_alloc_limit(&l8_tight.checkpoint_directory());

    // Under cap = 560 KiB, in-place checkpoint on 256 KiB Long8 + unterminated Ascii succeeds.
    let mut l8_ok = IfdFile::open(
        MemIo::from_vec(l8_raw),
        true,
        &OpenOptions {
            max_cumulated_mem_alloc: Some(560 * 1024),
            ..OpenOptions::default()
        },
        &IfdReadOptions::default(),
    )
    .unwrap();
    l8_ok
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![16]))
        .unwrap();
    assert_eq!(l8_ok.checkpoint_directory().unwrap(), 16);

    // Custom SubIFD slot budgeted in-place update (both success and tight scratch rejection).
    let mut cust = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions {
            max_cumulated_mem_alloc: Some(128 * 1024),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    cust.create_custom_directory().unwrap();
    cust.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    cust.set_tag(65_102, IfdTagValue::Long8(vec![7; 6_000])) // 48 KiB
        .unwrap();
    let cust_off = cust.checkpoint_directory().unwrap();
    assert!(cust_off >= 16);
    cust.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    assert_eq!(cust.checkpoint_directory().unwrap(), cust_off);

    // Direct uncapped try_update_ifd_in_place_returning on Byte/Undefined/Ascii.
    let mut direct_io = MemIo::new();
    let fmt = ContainerFormat::bigtiff_be();
    fmt.write_header(&mut direct_io, 16).unwrap();
    let mut d_ifd = libtiff_core::ifd::Ifd::new();
    d_ifd.set(65_110, IfdTagValue::Byte(vec![9; 32]));
    d_ifd.set(65_111, IfdTagValue::Undefined(vec![8; 32]));
    d_ifd.set(
        65_112,
        IfdTagValue::Ascii(b"not-nul-terminated-str".to_vec()),
    );
    let mut written = write_ifd_at(&mut direct_io, fmt, 16, &d_ifd, 0).unwrap();
    assert!(
        try_update_ifd_in_place_returning(&mut direct_io, fmt, &mut written, &d_ifd, 0).unwrap()
    );

    // 4. sync_state_to_ifd_file covers all TagValue variants (match skip vs transient budgeted replace).
    for format in [ContainerFormat::classic_le(), ContainerFormat::bigtiff_le()] {
        let mut reg = FieldRegistry::full();
        let mut store = TagStore::new(FieldDomain::Main);
        store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![3]),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::INKNAMES,
                TagValue::MultiAscii(vec![String::from("Cyan"), String::from("Magenta")]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::IMAGEDESCRIPTION,
                TagValue::Ascii(String::from("hello")),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::SUBIFD, TagValue::Ifds(vec![128]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::EXIFIFD, TagValue::Longs(vec![256]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::XRESOLUTION,
                TagValue::Rationals(vec![Rational::new(72, 1)]),
            )
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::DECODE,
                TagValue::SRationals(vec![SRational::new(-1, 2)]),
            )
            .unwrap();
        store
            .set_field(&mut reg, 65_200, TagValue::Bytes(vec![1, 2, 3, 4, 5]))
            .unwrap();
        store
            .set_field(&mut reg, 65_201, TagValue::Undefined(vec![5; 12]))
            .unwrap();
        store
            .set_field(&mut reg, 65_202, TagValue::SBytes(vec![-1, 2, -3, 4, -5]))
            .unwrap();
        store
            .set_field(&mut reg, 65_203, TagValue::SShorts(vec![-1, 2, -3, 4, -5]))
            .unwrap();
        store
            .set_field(&mut reg, 65_204, TagValue::SLongs(vec![-10, 20, -30]))
            .unwrap();
        store
            .set_field(&mut reg, 65_205, TagValue::Floats(vec![1.5, f32::NAN]))
            .unwrap();
        store
            .set_field(&mut reg, 65_206, TagValue::Doubles(vec![2.5, -0.0]))
            .unwrap();
        store
            .set_field(&mut reg, 65_207, TagValue::Long8s(vec![10, 20, 30]))
            .unwrap();
        store
            .set_field(&mut reg, 65_208, TagValue::SLong8s(vec![-10, 20, -30]))
            .unwrap();
        store
            .set_field(&mut reg, 65_209, TagValue::Ifd8s(vec![40, 50, 60]))
            .unwrap();
        store
            .set_field(&mut reg, 65_210, TagValue::Bytes(vec![7; 262_144]))
            .unwrap();

        let layout = libtiff_core::strile::StrileLayout::new_stripped(4, 4, 3, 8, 4);
        let mut sync_ifd = IfdFile::create(MemIo::new(), format, &OpenOptions::default()).unwrap();
        sync_state_to_ifd_file(&store, &layout, true, false, &mut sync_ifd).unwrap();

        // Second sync skips every tag cleanly without cloning the 256 KiB payload!
        // Only ~16 KiB headroom exists above current live bytes (`<< 256 KiB`).
        let open_cap = sync_ifd.tracker().used_bytes() + 16_384;
        let cap_tight_sync = OpenOptions {
            max_cumulated_mem_alloc: Some(open_cap),
            ..OpenOptions::default()
        };
        let raw_ifd = {
            sync_ifd.write_directory().unwrap();
            sync_ifd.into_io().into_vec()
        };
        let mut reopened = IfdFile::open(
            MemIo::from_vec(raw_ifd),
            true,
            &cap_tight_sync,
            &IfdReadOptions::default(),
        )
        .unwrap();
        sync_state_to_ifd_file(&store, &layout, true, false, &mut reopened).unwrap();

        // Changing a tag to 32 KiB exceeds remaining ~16 KiB headroom and fails cleanly BEFORE cloning.
        store
            .set_field(&mut reg, 65_201, TagValue::Undefined(vec![9; 32_768]))
            .unwrap();
        assert_alloc_limit(&sync_state_to_ifd_file(
            &store,
            &layout,
            true,
            false,
            &mut reopened,
        ));
    }
}

#[test]
fn test_safe_s1t11_w3r3_001_ensure_ifd_strile_arrays_single_alloc() {
    // 1. Direct BigTIFF ensure_ifd_strile_arrays(16_384) under cap = 300 KiB.
    let cap_300k = OpenOptions {
        max_cumulated_mem_alloc: Some(300 * 1024),
        ..OpenOptions::default()
    };
    let mut big_ifd =
        IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &cap_300k).unwrap();
    ensure_ifd_strile_arrays(&mut big_ifd, false, 16_384).unwrap();
    assert_eq!(big_ifd.tracker().used_bytes(), 16_384 * 16);
    // Calling again when already matching length is an instant no-op.
    ensure_ifd_strile_arrays(&mut big_ifd, false, 16_384).unwrap();
    assert_eq!(big_ifd.tracker().used_bytes(), 16_384 * 16);

    // Tight cap < 262,144 fails cleanly with 0 leaked bytes.
    let cap_200k = OpenOptions {
        max_cumulated_mem_alloc: Some(200 * 1024),
        ..OpenOptions::default()
    };
    let mut big_tight =
        IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &cap_200k).unwrap();
    assert_alloc_limit(&ensure_ifd_strile_arrays(&mut big_tight, false, 16_384));
    assert_eq!(big_tight.tracker().used_bytes(), 0);

    // 2. TiffFile "w8" (4x16384, rps=1) write_encoded_strip(0) under cap = 600 KiB.
    let cap_600k = OpenOptions {
        max_cumulated_mem_alloc: Some(600 * 1024),
        ..OpenOptions::default()
    };
    let mut tf =
        TiffFile::open_with_options(MemIo::new(), "w8", cap_600k, IfdReadOptions::default())
            .unwrap();
    tf.set_field(tag_ids::IMAGEWIDTH, 4u32).unwrap();
    tf.set_field(tag_ids::IMAGELENGTH, 16_384u32).unwrap();
    tf.set_field(tag_ids::BITSPERSAMPLE, 8u16).unwrap();
    tf.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).unwrap();
    tf.set_field(tag_ids::ROWSPERSTRIP, 1u32).unwrap();
    tf.set_field(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    assert_eq!(tf.write_encoded_strip(0, &[1, 2, 3, 4]).unwrap(), 4);
    assert!(tf.tracker().used_bytes() <= 600 * 1024);

    // 3. Classic & BigTIFF ensure_ifd_strile_arrays growing partial Short/Long/Ifd/Long8/Ifd8/invalid.
    let mut c_ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    c_ifd
        .set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Short(vec![16, 32]))
        .unwrap();
    c_ifd
        .set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long8(vec![8, 8]))
        .unwrap();
    ensure_ifd_strile_arrays(&mut c_ifd, true, 4).unwrap();
    assert_eq!(
        c_ifd.current_ifd().unwrap().get(ifd_tag::TILE_OFFSETS),
        Some(&IfdTagValue::Long(vec![16, 32, 0, 0]))
    );
    assert_eq!(
        c_ifd.current_ifd().unwrap().get(ifd_tag::TILE_BYTE_COUNTS),
        Some(&IfdTagValue::Long(vec![8, 8, 0, 0]))
    );

    // Classic > u32::MAX existing Long8 fails cleanly with Overflow without leaking.
    c_ifd
        .set_tag(
            ifd_tag::TILE_OFFSETS,
            IfdTagValue::Long8(vec![u64::from(u32::MAX) + 1]),
        )
        .unwrap();
    assert!(matches!(
        ensure_ifd_strile_arrays(&mut c_ifd, true, 5),
        Err(TiffError::Overflow(_))
    ));
    c_ifd
        .set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![16]))
        .unwrap();
    c_ifd
        .set_tag(
            ifd_tag::TILE_BYTE_COUNTS,
            IfdTagValue::Ifd8(vec![u64::from(u32::MAX) + 1]),
        )
        .unwrap();
    assert!(matches!(
        ensure_ifd_strile_arrays(&mut c_ifd, true, 5),
        Err(TiffError::Overflow(_))
    ));

    // Classic existing invalid Ascii type & BigTIFF existing Short/Long/Ifd8.
    c_ifd
        .set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Ascii(b"bad\0".to_vec()))
        .unwrap();
    c_ifd
        .set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Ifd(vec![12]))
        .unwrap();
    ensure_ifd_strile_arrays(&mut c_ifd, true, 3).unwrap();
    assert_eq!(
        c_ifd.current_ifd().unwrap().get(ifd_tag::TILE_OFFSETS),
        Some(&IfdTagValue::Long(vec![0, 0, 0]))
    );
    assert_eq!(
        c_ifd.current_ifd().unwrap().get(ifd_tag::TILE_BYTE_COUNTS),
        Some(&IfdTagValue::Long(vec![12, 0, 0]))
    );

    let mut b_grow = IfdFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    b_grow
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Short(vec![8]))
        .unwrap();
    b_grow
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Ifd(vec![16]))
        .unwrap();
    ensure_ifd_strile_arrays(&mut b_grow, false, 3).unwrap();
    assert_eq!(
        b_grow.current_ifd().unwrap().get(ifd_tag::STRIP_OFFSETS),
        Some(&IfdTagValue::Long8(vec![8, 0, 0]))
    );
    assert_eq!(
        b_grow
            .current_ifd()
            .unwrap()
            .get(ifd_tag::STRIP_BYTE_COUNTS),
        Some(&IfdTagValue::Long8(vec![16, 0, 0]))
    );
    b_grow
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long8(vec![8]))
        .unwrap();
    b_grow
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Ifd8(vec![16]))
        .unwrap();
    ensure_ifd_strile_arrays(&mut b_grow, false, 4).unwrap();
    assert_eq!(
        b_grow.current_ifd().unwrap().get(ifd_tag::STRIP_OFFSETS),
        Some(&IfdTagValue::Long8(vec![8, 0, 0, 0]))
    );
    assert_eq!(
        b_grow
            .current_ifd()
            .unwrap()
            .get(ifd_tag::STRIP_BYTE_COUNTS),
        Some(&IfdTagValue::Long8(vec![16, 0, 0, 0]))
    );
    b_grow
        .set_tag(
            ifd_tag::STRIP_OFFSETS,
            IfdTagValue::Ascii(b"bad\0".to_vec()),
        )
        .unwrap();
    ensure_ifd_strile_arrays(&mut b_grow, false, 5).unwrap();
    assert_eq!(
        b_grow.current_ifd().unwrap().get(ifd_tag::STRIP_OFFSETS),
        Some(&IfdTagValue::Long8(vec![0, 0, 0, 0, 0]))
    );

    // No active directory guard & single-array check_single failure in ensure_ifd_strile_arrays.
    c_ifd.clear_current();
    assert!(ensure_ifd_strile_arrays(&mut c_ifd, false, 2).is_err());

    let single_100k = OpenOptions {
        max_single_mem_alloc: Some(100 * 1024),
        max_cumulated_mem_alloc: Some(1024 * 1024),
        ..OpenOptions::default()
    };
    let mut b_single_fail =
        IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &single_100k).unwrap();
    assert_alloc_limit(&ensure_ifd_strile_arrays(&mut b_single_fail, false, 15_000));

    // Verify load_ifd_file_into_state & tag_store_val_payload_bytes under 100 KiB single + 1 MiB cum.
    let mut reg = FieldRegistry::full();
    let mode_r = RasterOpenMode::parse("r", &OpenOptions::default()).unwrap();
    let _ = PerSampleMode::Merged;
    let _ = ROWSPERSTRIP_UNSET;
    let mut ifd_for_load = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd_for_load
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd_for_load
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd_for_load
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd_for_load
        .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
        .unwrap();
    ifd_for_load
        .set_tag(ifd_tag::SOFTWARE, IfdTagValue::Ascii(vec![b'A'; 60 * 1024]))
        .unwrap();
    ifd_for_load
        .set_tag(
            ifd_tag::IMAGE_DESCRIPTION,
            IfdTagValue::Ascii(vec![b'B'; 60 * 1024]),
        )
        .unwrap();
    ifd_for_load.write_directory().unwrap();
    let raw_load = ifd_for_load.into_io().into_vec();
    let ro = IfdFile::open(
        MemIo::read_only(raw_load.clone()),
        false,
        &single_100k,
        &IfdReadOptions::default(),
    )
    .unwrap();
    let loaded = load_ifd_file_into_state(
        &ro,
        FieldDomain::Main,
        &single_100k,
        &mode_r,
        raw_load.len() as u64,
        &mut reg,
    )
    .unwrap();
    assert!(loaded.tags_payload_res.bytes() > 100 * 1024);
}
