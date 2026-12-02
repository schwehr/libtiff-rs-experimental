// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage 4 Sub-Phase 4B regression tests covering `raster_io.rs`,
//! `tags/values.rs`, and `codec_bridge.rs` fixes for `S1-T10`, `S1-T14`,
//! and `S1-T19` (`SAFE-S1T10-W3R3-001`, `SAFE-S1T14-W3R3-001`..`005`,
//! `S1-T14-CONF-W3A4-001`..`002`, `SPEC-S1T14-W3R3-001`,
//! `S1-T19-CONF-W3A4-001`, `SAFE-S1T19-W3R3-004`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use libtiff_core::codec_bridge::{BasicCodecAdapter, CodecOptionValue, RasterCodec};
use libtiff_core::codecs::dump::DumpModeCodec;
use libtiff_core::common::{
    AllocTracker, FillOrder, OpenOptions, Photometric, PlanarConfig, TiffError, TiffIo, compression,
};
use libtiff_core::ifd::{
    ContainerFormat, IfdFile, IfdReadOptions, TagValue as IfdTagValue, tag as ifd_tag,
};
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::tags::{Rational, TagValue, tag_ids};

fn capped_opts(single: u64, cum: u64) -> OpenOptions {
    OpenOptions {
        max_single_mem_alloc: Some(single),
        max_cumulated_mem_alloc: Some(cum),
        ..OpenOptions::default()
    }
}

fn assert_alloc_limit<T>(res: libtiff_core::Result<T>) {
    match res {
        Ok(_) => panic!("expected AllocationLimitExceeded, got Ok"),
        Err(TiffError::AllocationLimitExceeded { .. }) => {}
        Err(other) => panic!("expected AllocationLimitExceeded, got Err({other:?})"),
    }
}

fn com_padded_jpegtables(total_bytes: usize) -> Vec<u8> {
    assert!(total_bytes >= 6);
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&[0xFF, 0xD8]);
    let mut remaining = total_bytes - 4;
    while remaining > 0 {
        let seg_total = remaining.min(65535);
        assert!(seg_total >= 4 || remaining == 0);
        let payload = seg_total - 2;
        out.extend_from_slice(&[0xFF, 0xFE]);
        out.extend_from_slice(&(u16::try_from(payload).unwrap()).to_be_bytes());
        out.resize(out.len() + payload - 2, 0x41);
        remaining -= seg_total;
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    assert_eq!(out.len(), total_bytes);
    out
}

fn configure_minimal_gray_write(tif: &mut TiffFile<MemIo>, w: u32, h: u32, rps: u32) {
    tif.set_field(tag_ids::IMAGEWIDTH, w).unwrap();
    tif.set_field(tag_ids::IMAGELENGTH, h).unwrap();
    tif.set_field(tag_ids::BITSPERSAMPLE, 8u16).unwrap();
    tif.set_field(tag_ids::SAMPLESPERPIXEL, 1u16).unwrap();
    tif.set_field(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    tif.set_field(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tif.set_field(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    tif.set_field(tag_ids::ROWSPERSTRIP, rps).unwrap();
}

#[test]
fn test_safe_s1t10_str_zero_alloc_overwrite_shrink_and_unset_budget() {
    let mut tif = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        capped_opts(100_000, 100_000),
    )
    .unwrap();
    let baseline = tif.tracker().used_bytes();

    // Oversized borrowed &str fails BEFORE allocating 300 KiB String.
    let huge_str = "X".repeat(300_000);
    assert_alloc_limit(tif.set_field(tag_ids::IMAGEDESCRIPTION, huge_str.as_str()));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Pre-allocation validation error paths on &str leave tracker untouched.
    assert!(tif.set_field(tag_ids::PERSAMPLE, "merged").is_err());
    assert!(
        tif.set_field(tag_ids::IMAGEDESCRIPTION, "bad\0nul")
            .is_err()
    );
    assert!(tif.set_field(70_000, "tag-too-wide").is_err());
    assert!(tif.set_field(tag_ids::IMAGEWIDTH, "not-a-u32").is_err());
    assert!(
        tif.set_field(tag_ids::DATETIME, "123456789012345678901")
            .is_err()
    );
    assert!(tif.set_field(tag_ids::JPEGCOLORMODE, "rgb").is_err());
    assert!(tif.set_field(tag_ids::STRIPOFFSETS, "bad").is_err());
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Overwrite 60 KiB -> 50 KiB -> 60 KiB under 100 KiB cumulated cap without 2x spike.
    let s60a = "A".repeat(60_000);
    let s50 = "B".repeat(50_000);
    let s60b = "C".repeat(60_000);
    tif.set_field(tag_ids::IMAGEDESCRIPTION, s60a.as_str())
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 60_000);
    tif.set_field(tag_ids::IMAGEDESCRIPTION, s50.as_str())
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 50_000);
    tif.set_field(tag_ids::IMAGEDESCRIPTION, s60b.as_str())
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 60_000);

    // Inline shrink (<= 4 B in Classic) returns reservation to baseline and drops huge String cap.
    tif.set_field(tag_ids::IMAGEDESCRIPTION, "ok").unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Anonymous non-Ascii tag overwritten with &str under 100 KiB cap drops old buffer first.
    tif.set_field(65_000, TagValue::Bytes(vec![7u8; 60_000]))
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 60_000);
    tif.set_field(65_000, s60a.as_str()).unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 60_000);
    // Overwriting a large anonymous tag with an inline scalar drops tags_payload_res cleanly.
    tif.set_field(65_000, 42u32).unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline);
    assert!(tif.unset_field(65_000));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Brand-new anonymous tag set directly from &str auto-registers and tracks payload budget.
    tif.set_field(65_001, "brand-new-anon").unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 14);
    assert!(tif.unset_field(65_001));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Type promotion (Shorts -> Longs) keeps tags_payload_res aligned with stored payload.
    tif.set_field(tag_ids::ROWSPERSTRIP, TagValue::Shorts(vec![4]))
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // OOM rollback on scalar > inline_limit (Classic Rational 8 B) & non-scalar TagValue error.
    let mut tif_tight = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        capped_opts(100, 14),
    )
    .unwrap();
    let tight_base = tif_tight.tracker().used_bytes();
    tif_tight
        .set_field(tag_ids::IMAGEDESCRIPTION, "12345678")
        .unwrap();
    assert_alloc_limit(tif_tight.set_field(tag_ids::XRESOLUTION, Rational::new(72, 1)));
    assert_eq!(tif_tight.tracker().used_bytes(), tight_base + 8);
    assert!(
        tif_tight
            .set_field(tag_ids::COPYRIGHT, TagValue::Shorts(vec![1, 2, 3]))
            .is_err()
    );
    assert_eq!(tif_tight.tracker().used_bytes(), tight_base + 8);

    // Unset large Undefined tag releases budget completely so budget can be reused.
    tif.set_field(
        tag_ids::ICCPROFILE,
        TagValue::Undefined(vec![0x5A; 100_000]),
    )
    .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 100_000);
    assert!(tif.unset_field(tag_ids::ICCPROFILE));
    assert_eq!(tif.tracker().used_bytes(), baseline);
    tif.set_field(
        tag_ids::ICCPROFILE,
        TagValue::Undefined(vec![0x11; 100_000]),
    )
    .unwrap();
    assert!(tif.unset_field(tag_ids::ICCPROFILE));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Classic Rational (8 B > 4 inline_limit) + promotion + layout-rollback preserve tags_payload_res.
    tif.set_field(tag_ids::XRESOLUTION, Rational::new(300, 1))
        .unwrap();
    assert_eq!(tif.tracker().used_bytes(), baseline + 8);
    assert!(tif.unset_field(tag_ids::XRESOLUTION));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    configure_minimal_gray_write(&mut tif, 4, 2, 2);
    assert!(!tif.unset_field(65_432));
    assert_eq!(tif.tracker().used_bytes(), baseline);

    // Setting a non-ok_to_change ASCII tag after writing started fails before allocating,
    // and unsetting non-changeable tags returns false leaving tracker intact.
    tif.write_encoded_strip(0, &[0u8; 8]).unwrap();
    let used_after_write = tif.tracker().used_bytes();
    assert!(!tif.unset_field(tag_ids::IMAGEWIDTH));
    assert!(tif.has_field(tag_ids::IMAGEWIDTH));
    assert_eq!(tif.tracker().used_bytes(), used_after_write);
    assert!(tif.set_field(tag_ids::IMAGEWIDTH, "late").is_err());

    // Read-only handle rejects borrowed &str write before allocating.
    let raw = {
        tif.checkpoint_directory().unwrap();
        tif.into_io().into_vec()
    };
    let mut ro = TiffFile::open(MemIo::read_only(raw), "r").unwrap();
    assert!(matches!(
        ro.set_field(tag_ids::IMAGEDESCRIPTION, "ro"),
        Err(TiffError::ReadOnly)
    ));
}

#[test]
fn test_safe_s1t14_001_reload_directory_oom_preserves_dir0() {
    let mut ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();

    // Directory 0: uncompressed 4x4 gray with 50 KiB ImageDescription + valid strip.
    let strip_off = 4096u64;
    ifd.io_mut().write_at(strip_off, &[0x3Cu8; 16]).unwrap();
    ifd.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![1]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::STRIP_OFFSETS,
        IfdTagValue::Long(vec![u32::try_from(strip_off).unwrap()]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::IMAGE_DESCRIPTION,
        IfdTagValue::Ascii(b"dir0".to_vec()),
    )
    .unwrap();
    ifd.write_directory().unwrap();

    // Directory 1: JPEG with 75 KiB JPEGTABLES so Dir1 tags load into new_state under 120 KiB cap,
    // while new_state.refresh_active_codec parsing JPEGTABLES pushes cum > 120 KiB.
    ifd.create_directory().unwrap();
    let jtables = com_padded_jpegtables(75_000);
    ifd.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::JPEG]),
    )
    .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![2]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::STRIP_OFFSETS,
        IfdTagValue::Long(vec![u32::try_from(strip_off).unwrap()]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
        .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::JPEGTABLES).unwrap(),
        IfdTagValue::Undefined(jtables),
    )
    .unwrap();
    ifd.write_directory().unwrap();

    // Directory 2: unknown compression scheme (custom 44444) still switches cleanly.
    ifd.create_directory().unwrap();
    ifd.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd.set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![44_444]))
        .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![1]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::STRIP_OFFSETS,
        IfdTagValue::Long(vec![u32::try_from(strip_off).unwrap()]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]))
        .unwrap();
    ifd.write_directory().unwrap();

    // Calibrate Dir1 resident budget so load_ifd_file_into_state_opts succeeds,
    // then new_state.refresh_active_codec (+512 B JPEG parse ws) hits AllocationLimitExceeded.
    let raw = ifd.into_io().into_vec();
    let mut probe_tif = TiffFile::open_with_options(
        MemIo::read_only(raw.clone()),
        "r",
        capped_opts(10_000_000, 10_000_000),
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(probe_tif.set_directory(1).unwrap());
    let dir1_resident = probe_tif.tracker().used_bytes();
    drop(probe_tif);

    let mut tif = TiffFile::open_with_options(
        MemIo::read_only(raw),
        "r",
        capped_opts(100_000, dir1_resident + 200),
        IfdReadOptions::default(),
    )
    .unwrap();

    assert_eq!(tif.current_directory(), Some(0));
    assert_alloc_limit(tif.set_directory(1));
    assert_eq!(tif.current_directory(), Some(0));
    match tif.get_field(tag_ids::IMAGEDESCRIPTION) {
        Some(cow) => match cow.as_ref() {
            TagValue::Ascii(s) => assert_eq!(s, "dir0"),
            other => panic!("unexpected tag value {other:?}"),
        },
        None => panic!("Dir 0 IMAGEDESCRIPTION was dropped after Dir 1 OOM"),
    }
    let mut row = [0u8; 4];
    tif.read_scanline(&mut row, 0, 0).unwrap();
    assert_eq!(row, [0x3C; 4]);

    // Unsupported codec scheme on Dir 2 still succeeds set_directory.
    assert!(tif.set_directory(2).unwrap());
    assert_eq!(tif.current_directory(), Some(2));
}

#[test]
fn test_safe_s1t14_002_partial_slice_mm_swab_and_fill_order_2() {
    // 1) Big-Endian (MM) 16-bit declaring 64 x 1_000_000 (128 MiB strip), 385 B on disk.
    let strip_off = 512u64;
    let mut strip_bytes = Vec::with_capacity(385);
    for i in 0..192u16 {
        strip_bytes.extend_from_slice(&(0x1000u16 + i).to_be_bytes());
    }
    strip_bytes.push(0xAA);

    let mut ifd_mm = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_be(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd_mm.io_mut().write_at(strip_off, &strip_bytes).unwrap();
    ifd_mm
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![64]))
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1_000_000]))
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![16]))
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd_mm
        .set_tag(
            u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
            IfdTagValue::Short(vec![1]),
        )
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![500_000]))
        .unwrap();
    ifd_mm
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![512, 512]))
        .unwrap();
    ifd_mm
        .set_tag(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Long(vec![385, 385]),
        )
        .unwrap();
    ifd_mm.write_directory().unwrap();
    let raw_mm = ifd_mm.into_io().into_vec();

    for mode in ["r", "rm"] {
        let mut tif = TiffFile::open_with_options(
            MemIo::read_only(raw_mm.clone()),
            mode,
            capped_opts(65_536, 65_536),
            IfdReadOptions::default(),
        )
        .unwrap();
        let mut row0 = [0u8; 128];
        tif.read_scanline(&mut row0, 0, 0).unwrap();
        let expected0: Vec<u8> = (0..64u16)
            .flat_map(|v| (0x1000u16 + v).to_ne_bytes())
            .collect();
        assert_eq!(&row0[..], &expected0[..]);

        let mut row2 = [0u8; 128];
        tif.read_scanline(&mut row2, 2, 0).unwrap();
        let expected2: Vec<u8> = (128..192u16)
            .flat_map(|v| (0x1000u16 + v).to_ne_bytes())
            .collect();
        assert_eq!(&row2[..], &expected2[..]);
        assert!(tif.read_scanline(&mut row2, 3, 0).is_err());
    }

    // 2) Little-Endian 8-bit FillOrder=2 (Lsb2Msb) declaring 64 x 1_000_000 (64 MiB), 192 B on disk.
    let mut fo_bytes = vec![0u8; 192];
    for (idx, b) in fo_bytes.iter_mut().enumerate() {
        *b = (u8::try_from(idx).unwrap()).reverse_bits();
    }
    let mut ifd_fo = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd_fo.io_mut().write_at(strip_off, &fo_bytes).unwrap();
    ifd_fo
        .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![64]))
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![1_000_000]))
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::COMPRESSION, IfdTagValue::Short(vec![1]))
        .unwrap();
    ifd_fo
        .set_tag(
            u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
            IfdTagValue::Short(vec![1]),
        )
        .unwrap();
    ifd_fo
        .set_tag(
            u16::try_from(tag_ids::FILLORDER).unwrap(),
            IfdTagValue::Short(vec![FillOrder::Lsb2Msb as u16]),
        )
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![500_000]))
        .unwrap();
    ifd_fo
        .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![512, 512]))
        .unwrap();
    ifd_fo
        .set_tag(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Long(vec![192, 192]),
        )
        .unwrap();
    ifd_fo.write_directory().unwrap();
    let raw_fo = ifd_fo.into_io().into_vec();

    let mut tif_fo = TiffFile::open_with_options(
        MemIo::read_only(raw_fo),
        "r",
        capped_opts(65_536, 65_536),
        IfdReadOptions::default(),
    )
    .unwrap();
    let mut row = [0u8; 64];
    tif_fo.read_scanline(&mut row, 1, 0).unwrap();
    let expected_row: Vec<u8> = (64u8..128u8).collect();
    assert_eq!(&row[..], &expected_row[..]);
}

#[test]
fn test_s1t14_conf_002_clear_read_buf_state_preserves_write_strip() {
    let mut tif = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    configure_minimal_gray_write(&mut tif, 4, 4, 2);

    // Partial strip write leaves StripBufState::WriteStrip { strip: 0, dirty: true }.
    tif.write_scanline(&[10, 11, 12, 13], 0, 0).unwrap();
    // Mutating codec/format pseudo or observed tags invokes clear_read_buf_state() mid-strip.
    tif.set_fax_fill_func(None).unwrap();
    tif.set_field(tag_ids::ORIENTATION, 1u16).unwrap();
    tif.write_scanline(&[20, 21, 22, 23], 1, 0).unwrap();
    tif.write_scanline(&[30, 31, 32, 33], 2, 0).unwrap();
    tif.write_scanline(&[40, 41, 42, 43], 3, 0).unwrap();
    tif.checkpoint_directory().unwrap();

    let raw = tif.into_io().into_vec();
    let mut ro = TiffFile::open(MemIo::read_only(raw), "r").unwrap();
    let mut row = [0u8; 4];
    ro.read_scanline(&mut row, 0, 0).unwrap();
    assert_eq!(row, [10, 11, 12, 13]);
    ro.read_scanline(&mut row, 1, 0).unwrap();
    assert_eq!(row, [20, 21, 22, 23]);
}

#[test]
fn test_safe_s1t14_004_ojpeg_jif_only_readwrite_preserves_absence_of_striles() {
    let mut ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd.io_mut().write_at(512, &[0xABu8; 16]).unwrap();
    ifd.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::OJPEG]),
    )
    .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![Photometric::YCbCr as u16]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::JPEGIFOFFSET).unwrap(),
        IfdTagValue::Long(vec![512]),
    )
    .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::JPEGIFBYTECOUNT).unwrap(),
        IfdTagValue::Long(vec![16]),
    )
    .unwrap();
    ifd.write_directory().unwrap();
    let raw = ifd.into_io().into_vec();

    // 1) "r+" metadata checkpoint keeps STRIPOFFSETS / STRIPBYTECOUNTS absent on disk.
    let mut rw = TiffFile::open(MemIo::from_vec(raw), "r+").unwrap();
    assert!(!rw.has_field(tag_ids::STRIPOFFSETS));
    assert!(!rw.has_field(tag_ids::STRIPBYTECOUNTS));
    rw.set_field(tag_ids::IMAGEDESCRIPTION, "ojpeg-meta")
        .unwrap();
    rw.checkpoint_directory().unwrap();
    let after_cp = rw.into_io().into_vec();

    let ro = TiffFile::open(MemIo::read_only(after_cp.clone()), "r").unwrap();
    assert!(!ro.has_field(tag_ids::STRIPOFFSETS));
    assert!(!ro.has_field(tag_ids::STRIPBYTECOUNTS));
    assert!(ro.has_field(tag_ids::JPEGIFOFFSET));
    assert!(ro.has_field(tag_ids::JPEGIFBYTECOUNT));
    drop(ro);

    // 2) "r+" rewrite_directory and write_directory on metadata edit likewise keep striles absent on disk.
    let mut rw2 = TiffFile::open(MemIo::from_vec(after_cp.clone()), "r+").unwrap();
    rw2.set_field(tag_ids::SOFTWARE, "ojpeg-rw").unwrap();
    rw2.rewrite_directory().unwrap();
    let after_rw = rw2.into_io().into_vec();

    let ro2 = TiffFile::open(MemIo::read_only(after_rw.clone()), "r").unwrap();
    assert!(!ro2.has_field(tag_ids::STRIPOFFSETS));
    assert!(!ro2.has_field(tag_ids::STRIPBYTECOUNTS));
    drop(ro2);

    let mut rw_wd = TiffFile::open(MemIo::from_vec(after_cp), "r+").unwrap();
    rw_wd.set_field(tag_ids::SOFTWARE, "ojpeg-wd").unwrap();
    rw_wd.write_directory().unwrap();
    let after_wd = rw_wd.into_io().into_vec();
    let ro_wd = TiffFile::open(MemIo::read_only(after_wd), "r").unwrap();
    assert!(!ro_wd.has_field(tag_ids::STRIPOFFSETS));
    assert!(!ro_wd.has_field(tag_ids::STRIPBYTECOUNTS));
    drop(ro_wd);

    // 3) Switching COMPRESSION and writing striles clears ojpeg_jif_only and writes real striles.
    let mut rw3 = TiffFile::open(MemIo::from_vec(after_rw), "r+").unwrap();
    rw3.set_field(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    rw3.set_field(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .unwrap();
    let pixels = vec![0x55u8; 4 * 4 * 3];
    rw3.write_encoded_strip(0, &pixels).unwrap();
    rw3.checkpoint_directory().unwrap();
    let after_px = rw3.into_io().into_vec();
    let mut ro3 = TiffFile::open(MemIo::read_only(after_px), "r").unwrap();
    assert!(ro3.has_field(tag_ids::STRIPOFFSETS));
    assert!(ro3.has_field(tag_ids::STRIPBYTECOUNTS));
    let mut out = vec![0u8; 4 * 4 * 3];
    assert_eq!(ro3.read_encoded_strip(0, &mut out).unwrap(), out.len());
    assert_eq!(out, pixels);
}

#[test]
fn test_s1t19_codec_bridge_zero_alloc_and_jpegtables_and_pending_opts() {
    // 1) Default RasterCodec::set_bytes_option_tracked returns Ok(false) with zero charges.
    let tr_64 = Arc::new(AllocTracker::new(&capped_opts(64, 64)));
    let mut dump = BasicCodecAdapter::new(Box::new(DumpModeCodec::new()));
    assert!(
        !dump
            .set_bytes_option_tracked(tag_ids::JPEGTABLES, &[0xFF; 512], false, &tr_64)
            .unwrap()
    );
    assert_eq!(tr_64.used_bytes(), 0);

    // 2) Corrupt/non-EOI JPEGTABLES on JPEG directory does NOT fail refresh_active_codec with UnsupportedCodec.
    let bad_tables = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x10];
    let mut ifd = IfdFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        &OpenOptions::default(),
    )
    .unwrap();
    ifd.io_mut()
        .write_at(512, &[0xFF, 0xD8, 0xFF, 0xD9])
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]))
        .unwrap();
    ifd.set_tag(
        ifd_tag::COMPRESSION,
        IfdTagValue::Short(vec![compression::JPEG]),
    )
    .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
        IfdTagValue::Short(vec![6]),
    )
    .unwrap();
    ifd.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]))
        .unwrap();
    ifd.set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![512]))
        .unwrap();
    ifd.set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![4]))
        .unwrap();
    ifd.set_tag(
        u16::try_from(tag_ids::JPEGTABLES).unwrap(),
        IfdTagValue::Undefined(bad_tables.clone()),
    )
    .unwrap();
    ifd.write_directory().unwrap();
    let raw_bad = ifd.into_io().into_vec();

    let mut tif_bad = TiffFile::open(MemIo::from_vec(raw_bad), "r+").unwrap();
    // Active JPEG codec is installed cleanly even with corrupt JPEGTABLES.
    tif_bad
        .set_codec_option(tag_ids::JPEGQUALITY, CodecOptionValue::I32(85))
        .unwrap();
    assert_eq!(
        tif_bad.get_codec_option(tag_ids::JPEGQUALITY),
        Some(CodecOptionValue::I32(85))
    );
    assert_eq!(
        tif_bad.get_codec_option(tag_ids::JPEGTABLES),
        Some(CodecOptionValue::Bytes(bad_tables))
    );

    // 3) Large ICCPROFILE + JPEG on non-JPEG compression / tight budget does zero throwaway Bytes clones.
    let mut tif_icc = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        capped_opts(110_000, 130_000),
    )
    .unwrap();
    let icc_base = tif_icc.tracker().used_bytes();
    tif_icc
        .set_field(tag_ids::COMPRESSION, compression::DEFLATE)
        .unwrap();
    tif_icc
        .set_field(
            tag_ids::ICCPROFILE,
            TagValue::Undefined(vec![0x33; 100_000]),
        )
        .unwrap();
    // Codec refresh must NOT clone ICCPROFILE into CodecOptionValue::Bytes (100k + 100k > 130k!).
    tif_icc
        .set_field(tag_ids::COMPRESSION, compression::LZW)
        .unwrap();
    assert!(tif_icc.unset_field(tag_ids::ICCPROFILE));
    assert_eq!(tif_icc.tracker().used_bytes(), icc_base);

    // 4) JPEGTABLES tracking on JPEG codec + pending_codec_opts_res enforcement.
    let mut tif_jpg = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        capped_opts(100_000, 120_000),
    )
    .unwrap();
    tif_jpg
        .set_field(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    let base_jpg = tif_jpg.tracker().used_bytes();
    let big_tables = com_padded_jpegtables(120_000);
    assert_alloc_limit(
        tif_jpg.set_field(tag_ids::JPEGTABLES, TagValue::Undefined(big_tables.clone())),
    );
    assert_eq!(tif_jpg.tracker().used_bytes(), base_jpg);
    assert_alloc_limit(
        tif_jpg.set_codec_option(tag_ids::JPEGTABLES, CodecOptionValue::Bytes(big_tables)),
    );
    assert_eq!(tif_jpg.tracker().used_bytes(), base_jpg);

    let mid_tables = com_padded_jpegtables(50_000);
    tif_jpg
        .set_codec_option(tag_ids::JPEGQUALITY, CodecOptionValue::I32(80))
        .unwrap();
    tif_jpg
        .set_codec_option(
            tag_ids::JPEGTABLES,
            CodecOptionValue::Bytes(mid_tables.clone()),
        )
        .unwrap();
    // pending_codec_options holds 50k + JpegCodec holds parsed tables cleanly within 120k cap.
    assert!(tif_jpg.tracker().used_bytes() >= base_jpg + 50_000);
    assert_eq!(
        tif_jpg.get_codec_option(tag_ids::JPEGTABLES),
        Some(CodecOptionValue::Bytes(mid_tables))
    );
    // Refreshing codec via unset_field(PHOTOMETRIC) replays both I32 and JPEGTABLES pending opts.
    tif_jpg
        .set_field(tag_ids::PHOTOMETRIC, Photometric::YCbCr as u16)
        .unwrap();
    assert!(tif_jpg.unset_field(tag_ids::PHOTOMETRIC));
    // Overwriting pending JPEGTABLES shrinks/updates pending_codec_opts_res cleanly.
    let small_tables = com_padded_jpegtables(16_000);
    tif_jpg
        .set_codec_option(
            tag_ids::JPEGTABLES,
            CodecOptionValue::Bytes(small_tables.clone()),
        )
        .unwrap();
    assert_eq!(
        tif_jpg.get_codec_option(tag_ids::JPEGTABLES),
        Some(CodecOptionValue::Bytes(small_tables.clone()))
    );
    // Rejects invalid JPEGTABLES via set_codec_option and rolls back pending_codec_opts_res.
    let used_before_bad_opt = tif_jpg.tracker().used_bytes();
    assert!(
        tif_jpg
            .set_codec_option(
                tag_ids::JPEGTABLES,
                CodecOptionValue::Bytes(vec![0x12, 0x34, 0x56, 0x78]),
            )
            .is_err()
    );
    assert_eq!(tif_jpg.tracker().used_bytes(), used_before_bad_opt);

    // Unsetting JPEGTABLES shrinks both tags_payload_res and pending_codec_opts_res cleanly.
    tif_jpg
        .set_field(tag_ids::JPEGTABLES, TagValue::Undefined(small_tables))
        .unwrap();
    assert!(tif_jpg.unset_field(tag_ids::JPEGTABLES));
    assert_eq!(tif_jpg.tracker().used_bytes(), base_jpg);

    // Rejects invalid JPEG tables via set_field and rolls back tags_payload_res.
    let used_before_bad = tif_jpg.tracker().used_bytes();
    assert!(
        tif_jpg
            .set_field(
                tag_ids::JPEGTABLES,
                TagValue::Undefined(vec![0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC]),
            )
            .is_err()
    );
    assert_eq!(tif_jpg.tracker().used_bytes(), used_before_bad);

    // Pending JPEGTABLES replay runs inside refresh_active_codec when PHOTOMETRIC is unset (both Ok and OOM).
    tif_jpg
        .set_codec_option(
            tag_ids::JPEGTABLES,
            CodecOptionValue::Bytes(com_padded_jpegtables(50_000)),
        )
        .unwrap();
    tif_jpg
        .set_field(tag_ids::PHOTOMETRIC, Photometric::YCbCr as u16)
        .unwrap();
    let icc_fill = usize::try_from(120_000 - tif_jpg.tracker().used_bytes() - 200).unwrap();
    tif_jpg
        .set_field(
            tag_ids::ICCPROFILE,
            TagValue::Undefined(vec![0x77; icc_fill]),
        )
        .unwrap();
    assert!(tif_jpg.unset_field(tag_ids::PHOTOMETRIC));
    assert!(tif_jpg.unset_field(tag_ids::ICCPROFILE));
    // Unsetting COMPRESSION clears ojpeg_jif_only + pending_codec_opts_res cleanly.
    assert!(tif_jpg.unset_field(tag_ids::COMPRESSION));
    assert_eq!(tif_jpg.tracker().used_bytes(), base_jpg);
    assert!(matches!(
        tif_jpg.set_codec_option(tag_ids::JPEGTABLES, CodecOptionValue::Bytes(vec![0xFF; 64])),
        Err(TiffError::InvalidTag(_))
    ));
    assert_eq!(tif_jpg.tracker().used_bytes(), base_jpg);
}
