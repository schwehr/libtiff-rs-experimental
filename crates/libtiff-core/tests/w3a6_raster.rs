// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage 6 integration tests for Wave 3A S1-T10 & S1-T14 safety remediation.

#![forbid(unsafe_code)]

use libtiff_core::codecs::CodecParams;
use libtiff_core::common::{
    FillOrder, OpenOptions, Photometric, PlanarConfig, PredictorKind, Result, SampleFormat,
    TiffDataType, TiffError, compression,
};
use libtiff_core::ifd::{ContainerFormat, IfdReadOptions};
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::rgba::{Orientation, RasterSource};
use libtiff_core::tags::{
    CatalogGroup, FieldCount, FieldDomain, FieldInfo, PerSampleMode, Rational, SetGetType,
    TagValue, tag_ids,
};
use libtiff_core::{Codec, CodecOptionValue, RasterCodec};

#[derive(Clone, Copy)]
enum SynVal {
    InlineU16(u16),
    InlineU32(u32),
    InlineOff(u64),
}

fn build_synthetic_tiff(
    bigtiff: bool,
    mut raw_entries: Vec<(u32, u16, u64, SynVal)>,
    data_blob: &[u8],
) -> (Vec<u8>, u64) {
    raw_entries.sort_by_key(|(tag, _, _, _)| *tag);
    let mut out = Vec::new();
    let inline_limit = if bigtiff { 8usize } else { 4usize };
    if bigtiff {
        out.extend_from_slice(b"II");
        out.extend_from_slice(&43u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&16u64.to_le_bytes());
    } else {
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
    }

    let entry_size = if bigtiff { 20usize } else { 12usize };
    let header_len = if bigtiff { 8usize } else { 2usize };
    let next_ifd_len = if bigtiff { 8usize } else { 4usize };
    let extra_start = out.len() + header_len + raw_entries.len() * entry_size + next_ifd_len;

    if bigtiff {
        out.extend_from_slice(&(raw_entries.len() as u64).to_le_bytes());
    } else {
        out.extend_from_slice(&u16::try_from(raw_entries.len()).unwrap().to_le_bytes());
    }

    for (tag, dt, count, val) in raw_entries {
        out.extend_from_slice(&u16::try_from(tag).unwrap().to_le_bytes());
        out.extend_from_slice(&dt.to_le_bytes());
        if bigtiff {
            out.extend_from_slice(&count.to_le_bytes());
        } else {
            out.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
        }
        let mut field_bytes = [0u8; 8];
        match val {
            SynVal::InlineU16(v) => field_bytes[..2].copy_from_slice(&v.to_le_bytes()),
            SynVal::InlineU32(v) => field_bytes[..4].copy_from_slice(&v.to_le_bytes()),
            SynVal::InlineOff(v) => {
                if bigtiff {
                    field_bytes[..8].copy_from_slice(&v.to_le_bytes());
                } else {
                    field_bytes[..4].copy_from_slice(&u32::try_from(v).unwrap().to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&field_bytes[..inline_limit]);
    }
    if bigtiff {
        out.extend_from_slice(&0u64.to_le_bytes());
    } else {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(out.len(), extra_start);
    if !out.len().is_multiple_of(2) {
        out.push(0);
    }
    let data_off = out.len() as u64;
    out.extend_from_slice(data_blob);
    (out, data_off)
}

const fn data_offset_for_entries(bigtiff: bool, count: usize) -> u64 {
    let ifd_start = if bigtiff { 16usize } else { 8usize };
    let header_len = if bigtiff { 8usize } else { 2usize };
    let entry_size = if bigtiff { 20usize } else { 12usize };
    let next_ifd_len = if bigtiff { 8usize } else { 4usize };
    let end = ifd_start + header_len + count * entry_size + next_ifd_len;
    let aligned = if end.is_multiple_of(2) { end } else { end + 1 };
    aligned as u64
}

struct CustomDumpCodec;

impl Codec for CustomDumpCodec {
    fn scheme(&self) -> u16 {
        compression::NONE
    }

    fn name(&self) -> &'static str {
        "custom-none-w3a6"
    }

    fn is_encode_supported(&self) -> bool {
        true
    }

    fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_decode(&mut self, _params: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_encode(&mut self, _params: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {}

    fn decode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let n = input.len().min(output.len());
        output[..n].copy_from_slice(&input[..n]);
        output[n..].fill(0x5A);
        Ok(output.len())
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        output.extend_from_slice(input);
        Ok(())
    }
}

struct RejectYResCodec;

impl Codec for RejectYResCodec {
    fn scheme(&self) -> u16 {
        55_582
    }

    fn name(&self) -> &'static str {
        "reject-yres-w3a6"
    }

    fn is_encode_supported(&self) -> bool {
        true
    }

    fn setup_decode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_decode(&mut self, _params: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }

    fn setup_encode(&mut self, _params: &CodecParams) -> Result<()> {
        Ok(())
    }

    fn pre_encode(&mut self, _params: &CodecParams, _plane: u16) -> Result<()> {
        Ok(())
    }

    fn post_encode(&mut self, _params: &CodecParams, _output: &mut Vec<u8>) -> Result<()> {
        Ok(())
    }

    fn cleanup(&mut self) {}

    fn decode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<usize> {
        let n = input.len().min(output.len());
        output[..n].copy_from_slice(&input[..n]);
        Ok(n)
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        output.extend_from_slice(input);
        Ok(())
    }
}

impl RasterCodec for RejectYResCodec {
    fn set_option(&mut self, tag: u32, value: &CodecOptionValue) -> Result<bool> {
        if tag == tag_ids::YRESOLUTION && matches!(value, CodecOptionValue::F64(v) if *v > 900.0) {
            return Err(TiffError::InvalidParameter(String::from(
                "rejected YRESOLUTION option",
            )));
        }
        Ok(false)
    }
}

#[test]
fn s1t10_set_field_prepared_commit_shrink_replace_and_reject_paths() {
    // 1. 300K -> 1B shrink under 320K cap (Undefined & Bytes)
    let cap_320k = 320 * 1024u64;
    let opts_320k = OpenOptions {
        max_single_mem_alloc: Some(cap_320k),
        max_cumulated_mem_alloc: Some(cap_320k),
        ..Default::default()
    };
    let mut tf1 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        opts_320k.clone(),
    )
    .unwrap();
    tf1.set_field(
        tag_ids::ICCPROFILE,
        TagValue::Undefined(vec![0xAAu8; 300 * 1024]),
    )
    .unwrap();
    assert_eq!(tf1.tracker().used_bytes(), 307_200);
    tf1.set_field(tag_ids::ICCPROFILE, TagValue::Bytes(vec![0xBBu8; 1]))
        .unwrap();
    assert_eq!(tf1.tracker().used_bytes(), 0);
    assert_eq!(
        tf1.get_field(tag_ids::ICCPROFILE).as_deref(),
        Some(&TagValue::Undefined(vec![0xBB]))
    );

    // 2. 200K -> 210K replace under 220K cap
    let cap_220k = 220 * 1024u64;
    let mut tf2 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(cap_220k),
            max_cumulated_mem_alloc: Some(cap_220k),
            ..Default::default()
        },
    )
    .unwrap();
    tf2.set_field(
        tag_ids::ICCPROFILE,
        TagValue::Undefined(vec![1u8; 200 * 1024]),
    )
    .unwrap();
    assert_eq!(tf2.tracker().used_bytes(), 204_800);
    tf2.set_field(
        tag_ids::ICCPROFILE,
        TagValue::Undefined(vec![2u8; 210 * 1024]),
    )
    .unwrap();
    assert_eq!(tf2.tracker().used_bytes(), 215_040);

    // 3. Typed scalar shrink across large (>64 cap) Shorts/Longs/Long8s/Doubles/Rationals vectors
    let mut tf3 = TiffFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), opts_320k).unwrap();
    tf3.set_field(60_500, TagValue::Shorts(vec![7u16; 150 * 1024]))
        .unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 307_200);
    tf3.set_field_u16(60_500, 2).unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 0);
    assert_eq!(
        tf3.get_field(60_500).as_deref(),
        Some(&TagValue::Shorts(vec![2]))
    );

    tf3.set_field(60_501, TagValue::Longs(vec![9u32; 75 * 1024]))
        .unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 307_200);
    tf3.set_field_u32(60_501, 42).unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 0);

    tf3.set_field(60_502, TagValue::Long8s(vec![11u64; 37 * 1024]))
        .unwrap();
    tf3.set_field_u64(60_502, u64::from(u32::MAX) + 1).unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 0);

    tf3.set_field(60_503, TagValue::Doubles(vec![1.5f64; 37 * 1024]))
        .unwrap();
    tf3.set_field_f64(60_503, 2.5).unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 0);

    tf3.set_field(
        60_504,
        TagValue::Rationals(vec![Rational::new(1, 2); 37 * 1024]),
    )
    .unwrap();
    tf3.set_field_rational(60_504, Rational::new(3, 4)).unwrap();
    assert_eq!(tf3.tracker().used_bytes(), 0);

    // 4. Rejected BITSPERSAMPLE scalar in PERSAMPLE_MULTI under 140K cap + accepted Multi via set_field
    let cap_140k = 140 * 1024u64;
    let mut tf4 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(cap_140k),
            max_cumulated_mem_alloc: Some(cap_140k),
            ..Default::default()
        },
    )
    .unwrap();
    tf4.set_field_u16(tag_ids::SAMPLESPERPIXEL, 65_535).unwrap();
    tf4.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf4.set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16)
        .unwrap();
    assert_eq!(tf4.tracker().used_bytes(), 131_070);
    assert!(matches!(
        tf4.set_field_u16(tag_ids::BITSPERSAMPLE, 16),
        Err(TiffError::InvalidParameter(_))
    ));
    assert_eq!(tf4.tracker().used_bytes(), 131_070);
    assert_eq!(
        tf4.get_field(tag_ids::BITSPERSAMPLE)
            .map(|v| v.element_count()),
        Some(65_535)
    );

    // 5. Rejected coercion 24K -> 28K under 30,000 B cap
    let mut tf5 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(30_000),
            max_cumulated_mem_alloc: Some(30_000),
            ..Default::default()
        },
    )
    .unwrap();
    tf5.merge_field_info(&[FieldInfo::new_static(
        65_010,
        "CustomLong8",
        TiffDataType::Long8,
        FieldCount::Variable,
        FieldCount::Variable,
        true,
        SetGetType::C32Uint64,
        true,
        65,
        FieldDomain::Main,
        CatalogGroup::UserMerged,
    )]);
    tf5.set_field(65_010, TagValue::Bytes(vec![2u8; 3_000]))
        .unwrap();
    assert_eq!(tf5.tracker().used_bytes(), 24_000);
    assert!(matches!(
        tf5.set_field(65_010, TagValue::Bytes(vec![3u8; 3_500])),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert_eq!(tf5.tracker().used_bytes(), 24_000);
    assert_eq!(
        tf5.get_field(65_010).as_deref(),
        Some(&TagValue::Long8s(vec![2u64; 3_000]))
    );
}

#[test]
fn s1t10_ascii_coercion_budget_jpegtables_and_scalar_edge_paths() {
    // 1. parse_single_ascii coercion budget in prepare_field_value (NUL-terminated vs uncapped OOM)
    let mut tf_ascii = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(32),
            ..Default::default()
        },
    )
    .unwrap();
    // 100 bytes with early NUL at index 3 -> only 3 bytes allocated, succeeds under 32 B cap
    let mut padded = vec![b'a', b'b', b'c', 0];
    padded.resize(100, b'z');
    tf_ascii
        .set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Bytes(padded))
        .unwrap();
    assert_eq!(
        tf_ascii.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(&TagValue::Ascii(String::from("abc")))
    );
    // 64 bytes without NUL -> rejected before allocation
    assert!(matches!(
        tf_ascii.set_field(tag_ids::IMAGEDESCRIPTION, TagValue::Bytes(vec![b'x'; 64])),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert_eq!(
        tf_ascii.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(&TagValue::Ascii(String::from("abc")))
    );

    // 2. JPEGTABLES budget error rollback (with prev_res == next_res and prev_res != next_res)
    let mut jt_seed = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    jt_seed.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    jt_seed.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
    jt_seed.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    jt_seed.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    jt_seed
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    jt_seed
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    jt_seed.write_encoded_strip(0, &[10u8; 64]).unwrap();
    let real_jt = match jt_seed.get_field(tag_ids::JPEGTABLES).as_deref() {
        Some(TagValue::Bytes(b) | TagValue::Undefined(b)) => b.clone(),
        other => panic!("unexpected JPEGTABLES: {other:?}"),
    };
    let jt_len = real_jt.len() as u64;

    // Under cap = jt_len * 2 - 1: codec.set_bytes_option_tracked fails when next_res != prev_res
    let mut tf_jt = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(jt_len + 16),
            max_cumulated_mem_alloc: Some(jt_len * 2 - 1),
            ..Default::default()
        },
    )
    .unwrap();
    tf_jt
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    assert!(matches!(
        tf_jt.set_field(tag_ids::JPEGTABLES, TagValue::Bytes(real_jt.clone())),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert_eq!(tf_jt.tracker().used_bytes(), 0);
    assert!(!tf_jt.has_field(tag_ids::JPEGTABLES));

    // Test runtime codec pseudo-tag rejections (`LERC_MAXZERROR`, `JPEGQUALITY`)
    let mut tf_lerc = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    tf_lerc
        .set_field_u16(tag_ids::COMPRESSION, compression::LERC)
        .unwrap();
    tf_lerc
        .set_field_f64(tag_ids::LERC_MAXZERROR, 0.25)
        .unwrap();
    assert_eq!(tf_lerc.tracker().used_bytes(), 0);
    assert!(
        tf_lerc
            .set_field_f64(tag_ids::LERC_MAXZERROR, -1.0)
            .is_err()
    );
    assert_eq!(
        tf_lerc.get_field(tag_ids::LERC_MAXZERROR).as_deref(),
        Some(&TagValue::Doubles(vec![0.25]))
    );
    tf_lerc
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    assert!(
        tf_lerc
            .set_field(tag_ids::JPEGQUALITY, TagValue::Longs(vec![999]))
            .is_err()
    );
    assert!(!tf_lerc.has_field(tag_ids::JPEGQUALITY));

    // Test real tracked tag (`YRESOLUTION`, 8B > 4B inline) codec.set_option rollback
    // for both `next_res != prev_res` and `next_res == prev_res`.
    let mut tf_rej = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    tf_rej.register_raster_codec(55_582, "reject-yres-w3a6", || Box::new(RejectYResCodec));
    tf_rej.set_field_u16(tag_ids::COMPRESSION, 55_582).unwrap();
    assert!(
        tf_rej
            .set_field_rational(tag_ids::YRESOLUTION, Rational::new(999, 1))
            .is_err()
    );
    assert_eq!(tf_rej.tracker().used_bytes(), 0);
    assert!(!tf_rej.has_field(tag_ids::YRESOLUTION));

    tf_rej
        .set_field_rational(tag_ids::YRESOLUTION, Rational::new(300, 1))
        .unwrap();
    assert_eq!(tf_rej.tracker().used_bytes(), 8);
    assert!(
        tf_rej
            .set_field_rational(tag_ids::YRESOLUTION, Rational::new(999, 1))
            .is_err()
    );
    assert_eq!(tf_rej.tracker().used_bytes(), 8);
    assert_eq!(
        tf_rej.get_field(tag_ids::YRESOLUTION).as_deref(),
        Some(&TagValue::Rationals(vec![Rational::new(300, 1)]))
    );

    // 3. Capped scalar anonymous tag fallback (prepare_field_for_commit -> None -> prepare_field_for_commit_mut)
    let mut tf_anon = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    tf_anon.set_field_u16(61_200, 123).unwrap();
    assert_eq!(
        tf_anon.get_field(61_200).as_deref(),
        Some(&TagValue::Shorts(vec![123]))
    );

    // 4. Uncapped scalar anonymous tag (!handled -> set_field_budgeted) + u64 > 4B -> new_bytes != old_bytes
    let mut tf_uncapped = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_uncapped
        .set_field_u64(61_201, u64::from(u32::MAX) + 5)
        .unwrap();
    assert_eq!(
        tf_uncapped.get_field(61_201).as_deref(),
        Some(&TagValue::Long8s(vec![u64::from(u32::MAX) + 5]))
    );
}

#[test]
fn s1t14_rgba_image_precheck_stripped_tiled_planar_and_edges() {
    // 1. 1,268 B truncated BigTIFF read_rgba_image_oriented(TopLeft, true) & read_rgba_image(true)
    let arr_off = data_offset_for_entries(true, 9);
    let data_off = arr_off + 32;
    let mut payload = Vec::new();
    payload.extend_from_slice(&data_off.to_le_bytes());
    payload.extend_from_slice(&data_off.to_le_bytes());
    payload.extend_from_slice(&1u64.to_le_bytes());
    payload.extend_from_slice(&1u64.to_le_bytes());
    payload.push(0xAA);
    let (trunc_big, actual_off) = build_synthetic_tiff(
        true,
        vec![
            (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(1024)),
            (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(100_000)),
            (tag_ids::BITSPERSAMPLE, 3, 1, SynVal::InlineU16(8)),
            (
                tag_ids::COMPRESSION,
                3,
                1,
                SynVal::InlineU16(compression::NONE),
            ),
            (
                tag_ids::PHOTOMETRIC,
                3,
                1,
                SynVal::InlineU16(Photometric::MinIsBlack as u16),
            ),
            (tag_ids::STRIPOFFSETS, 16, 2, SynVal::InlineOff(arr_off)),
            (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
            (tag_ids::ROWSPERSTRIP, 4, 1, SynVal::InlineU32(50_000)),
            (
                tag_ids::STRIPBYTECOUNTS,
                16,
                2,
                SynVal::InlineOff(arr_off + 16),
            ),
        ],
        &payload,
    );
    assert_eq!(actual_off, arr_off);
    assert_eq!(trunc_big.len(), 245);

    let mut tf_trunc = TiffFile::open(MemIo::from_vec(trunc_big.clone()), "r").unwrap();
    let used0 = tf_trunc.tracker().used_bytes();
    assert!(matches!(
        tf_trunc.read_rgba_image_oriented(Orientation::TopLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_trunc.read_rgba_image(true),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_trunc.tracker().used_bytes(), used0);

    // Under 1 MB cap: rejects with AllocationLimitExceeded before trying 409.6 MB alloc
    let mut tf_trunc_cap = TiffFile::open_with_options(
        MemIo::from_vec(trunc_big),
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(1_000_000),
            max_cumulated_mem_alloc: Some(1_000_000),
            ..Default::default()
        },
        IfdReadOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        tf_trunc_cap.read_rgba_image_oriented(Orientation::TopLeft, true),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 2. Multi-strip where strip 0 is valid and strip 1 is truncated -> rejects before alloc
    let mut tf_s1 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_s1.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    tf_s1.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
    tf_s1.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_s1.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_s1
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_s1.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
    tf_s1.write_encoded_strip(0, &[0x44u8; 32]).unwrap();
    tf_s1.write_raw_strip(1, &[0x44u8; 10]).unwrap();
    let s1_bytes = tf_s1.close().unwrap().into_vec();
    let mut ro_s1 = TiffFile::open(MemIo::from_vec(s1_bytes.clone()), "r").unwrap();
    assert!(matches!(
        ro_s1.read_rgba_image_oriented(Orientation::TopLeft, true),
        Err(TiffError::CodecError(_))
    ));
    // stop_on_err = false skips precheck and succeeds with read_errors
    let img_tol = ro_s1
        .read_rgba_image_oriented(Orientation::TopLeft, false)
        .unwrap();
    assert_eq!(img_tol.pixels.len(), 64);
    assert!(!img_tol.read_errors.is_empty());

    // Custom NONE codec skips precheck and succeeds
    let mut ro_cust = TiffFile::open(MemIo::from_vec(s1_bytes), "r").unwrap();
    ro_cust.register_codec(compression::NONE, "custom-none", || {
        Box::new(CustomDumpCodec)
    });
    assert_eq!(
        ro_cust
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap()
            .pixels
            .len(),
        64
    );

    // 3. Planar Separate stripped (RGB) with plane 2 truncated
    let mut tf_sep = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_sep.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_sep.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
    tf_sep.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_sep.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    tf_sep
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
        .unwrap();
    tf_sep
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Rgb as u16)
        .unwrap();
    tf_sep.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
    tf_sep.write_encoded_strip(0, &[1u8; 16]).unwrap();
    tf_sep.write_encoded_strip(1, &[2u8; 16]).unwrap();
    tf_sep.write_raw_strip(2, &[3u8; 4]).unwrap();
    let sep_bytes = tf_sep.close().unwrap().into_vec();
    let mut ro_sep = TiffFile::open(MemIo::from_vec(sep_bytes), "r").unwrap();
    assert!(matches!(
        ro_sep.read_rgba_image_oriented(Orientation::TopLeft, true),
        Err(TiffError::CodecError(_))
    ));

    // 4. Tiled uncompressed valid & truncated (multi-tile + Separate planar)
    let mut tf_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGEWIDTH, 32).unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGELENGTH, 32).unwrap();
    tf_tile.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_tile.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_tile.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_tile
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    for t in 0..3 {
        tf_tile.write_encoded_tile(t, &[0x22u8; 256]).unwrap();
    }
    tf_tile.write_raw_tile(3, &[0x22u8; 10]).unwrap();
    let trunc_tile_bytes = tf_tile.close().unwrap().into_vec();
    let mut ro_tile = TiffFile::open(MemIo::from_vec(trunc_tile_bytes), "r").unwrap();
    assert!(matches!(
        ro_tile.read_rgba_image_oriented(Orientation::BotLeft, true),
        Err(TiffError::CodecError(_))
    ));

    // Valid tiled image read_rgba_image_oriented(TopLeft, true) + writable flush path
    let mut tf_tile_ok = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile_ok.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_tile_ok.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_tile_ok.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_tile_ok.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_tile_ok.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_tile_ok
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_tile_ok
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_tile_ok.write_encoded_tile(0, &[0x80u8; 256]).unwrap();
    assert_eq!(
        tf_tile_ok
            .read_rgba_image_oriented(Orientation::TopLeft, true)
            .unwrap()
            .pixels
            .len(),
        256
    );

    // 5. Compressed (PackBits), no active IFD ("rh"), invalid rgba_image_ok (Photometric::Mask),
    //    and ROWSPERSTRIP_UNSET path
    let mut tf_pb = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_pb.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_pb.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
    tf_pb.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_pb.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_pb
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_pb
        .set_field_u16(tag_ids::COMPRESSION, compression::PACKBITS)
        .unwrap();
    tf_pb.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
    tf_pb.write_encoded_strip(0, &[0x11u8; 16]).unwrap();
    let pb_bytes = tf_pb.close().unwrap().into_vec();
    let mut ro_pb = TiffFile::open(MemIo::from_vec(pb_bytes.clone()), "r").unwrap();
    assert_eq!(ro_pb.read_rgba_image(true).unwrap().pixels.len(), 16);

    let mut no_ifd = TiffFile::open(MemIo::from_vec(pb_bytes), "rh").unwrap();
    assert!(no_ifd.read_rgba_image(true).is_err());

    let mut tf_mask = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_mask.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_mask.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
    tf_mask.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    tf_mask
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Mask as u16)
        .unwrap();
    assert!(matches!(
        tf_mask.read_rgba_image(true),
        Err(TiffError::InvalidParameter(_))
    ));
}

#[test]
fn s1t14_3d_single_slice_uncompressed_fast_and_slow_paths_under_tight_cap() {
    // 1. Valid single-slice 3D uncompressed tile (64x64, ImageDepth=10_000, TileDepth=10_000, bc0=4096)
    let data_off = data_offset_for_entries(true, 12);
    let tile_data = vec![0x5Au8; 4096];
    let (raw_3d, actual_off) = build_synthetic_tiff(
        true,
        vec![
            (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::BITSPERSAMPLE, 3, 1, SynVal::InlineU16(8)),
            (
                tag_ids::COMPRESSION,
                3,
                1,
                SynVal::InlineU16(compression::NONE),
            ),
            (
                tag_ids::PHOTOMETRIC,
                3,
                1,
                SynVal::InlineU16(Photometric::MinIsBlack as u16),
            ),
            (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
            (tag_ids::TILEWIDTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::TILELENGTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::TILEOFFSETS, 16, 1, SynVal::InlineOff(data_off)),
            (tag_ids::TILEBYTECOUNTS, 16, 1, SynVal::InlineU32(4096)),
            (tag_ids::IMAGEDEPTH, 4, 1, SynVal::InlineU32(10_000)),
            (tag_ids::TILEDEPTH, 4, 1, SynVal::InlineU32(10_000)),
        ],
        &tile_data,
    );
    assert_eq!(actual_off, data_off);

    let tight_opts = OpenOptions {
        max_single_mem_alloc: Some(32 * 1024),
        max_cumulated_mem_alloc: Some(64 * 1024),
        ..Default::default()
    };
    let mut tf_3d = TiffFile::open_with_options(
        MemIo::from_vec(raw_3d),
        "r",
        tight_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    let mut tile_buf = Vec::new();
    assert_eq!(
        tf_3d.read_decoded_tile_into(0, &mut tile_buf).unwrap(),
        4096
    );
    assert_eq!(tile_buf, tile_data);
    assert_eq!(tf_3d.read_decoded_tile(0).unwrap(), tile_data);

    let mut slice_buf = vec![0u8; 4096];
    assert_eq!(tf_3d.read_encoded_tile(0, &mut slice_buf).unwrap(), 4096);
    assert_eq!(slice_buf, tile_data);

    let mut prefix_buf = vec![0u8; 16];
    assert_eq!(tf_3d.read_encoded_tile(0, &mut prefix_buf).unwrap(), 16);
    assert_eq!(prefix_buf, vec![0x5Au8; 16]);

    // Uncapped read_rgba_tile still avoids 40.96 MB tile buffer allocation
    let mut tf_rgba_3d = TiffFile::open(MemIo::from_vec(tf_3d.into_io().into_vec()), "r").unwrap();
    let rgba_img = tf_rgba_3d
        .read_rgba_tile(0, 0, Orientation::TopLeft, true)
        .unwrap();
    assert_eq!(rgba_img.pixels.len(), 4096);
    assert_eq!(rgba_img.pixels[0], 0xFF5A_5A5A);

    // 2. Slow paths on single-slice 3D uncompressed tile under 32 KiB cap:
    //    (a) 16-bit BigEndian swab + Horizontal predictor + Lsb2Msb
    let mut tf_slow = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_be(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_slow.set_field_u32(tag_ids::IMAGEWIDTH, 32).unwrap();
    tf_slow.set_field_u32(tag_ids::IMAGELENGTH, 32).unwrap();
    tf_slow.set_field_u32(tag_ids::IMAGEDEPTH, 10_000).unwrap();
    tf_slow.set_field_u32(tag_ids::TILEWIDTH, 32).unwrap();
    tf_slow.set_field_u32(tag_ids::TILELENGTH, 32).unwrap();
    tf_slow.set_field_u32(tag_ids::TILEDEPTH, 10_000).unwrap();
    tf_slow.set_field_u16(tag_ids::BITSPERSAMPLE, 16).unwrap();
    tf_slow.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_slow
        .set_field_u16(tag_ids::SAMPLEFORMAT, SampleFormat::Uint as u16)
        .unwrap();
    tf_slow
        .set_field_u16(tag_ids::PREDICTOR, PredictorKind::Horizontal as u16)
        .unwrap();
    tf_slow
        .set_field_u16(tag_ids::FILLORDER, FillOrder::Lsb2Msb as u16)
        .unwrap();
    tf_slow.write_raw_tile(0, &[0x12u8; 2048]).unwrap();
    let slow_bytes = tf_slow.close().unwrap().into_vec();

    for mode in ["r", "rm"] {
        let mut ro_slow = TiffFile::open_with_options(
            MemIo::from_vec(slow_bytes.clone()),
            mode,
            tight_opts.clone(),
            IfdReadOptions::default(),
        )
        .unwrap();
        let mut dec = Vec::new();
        assert_eq!(ro_slow.read_decoded_tile_into(0, &mut dec).unwrap(), 2048);
        assert_eq!(dec.len(), 2048);

        let mut enc_slice = vec![0u8; 2048];
        assert_eq!(ro_slow.read_encoded_tile(0, &mut enc_slice).unwrap(), 2048);
        assert_eq!(enc_slice, dec);
    }

    //    (b) 32-bit FloatingPoint predictor BigEndian single-slice 3D tile under 32 KiB cap
    let mut tf_fp = TiffFile::create(
        MemIo::new(),
        ContainerFormat::bigtiff_be(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_fp.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_fp.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_fp.set_field_u32(tag_ids::IMAGEDEPTH, 10_000).unwrap();
    tf_fp.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_fp.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_fp.set_field_u32(tag_ids::TILEDEPTH, 10_000).unwrap();
    tf_fp.set_field_u16(tag_ids::BITSPERSAMPLE, 32).unwrap();
    tf_fp.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_fp
        .set_field_u16(tag_ids::SAMPLEFORMAT, SampleFormat::IeeeFp as u16)
        .unwrap();
    tf_fp
        .set_field_u16(tag_ids::PREDICTOR, PredictorKind::FloatingPoint as u16)
        .unwrap();
    // 16 * 16 * 4 = 1024 B single Z-slice
    tf_fp.write_raw_tile(0, &[0x3Fu8; 1024]).unwrap();
    let fp_bytes = tf_fp.close().unwrap().into_vec();

    let mut ro_fp = TiffFile::open_with_options(
        MemIo::from_vec(fp_bytes),
        "r",
        tight_opts.clone(),
        IfdReadOptions::default(),
    )
    .unwrap();
    let mut fp_dec = Vec::new();
    assert_eq!(ro_fp.read_decoded_tile_into(0, &mut fp_dec).unwrap(), 1024);
    assert_eq!(fp_dec.len(), 1024);

    // 3. Truncated 3D tile (bc0 = 100 < slice_expected = 4096) rejects before allocating 3D buffer
    let trunc_3d_off = data_offset_for_entries(true, 12);
    let (trunc_3d_raw, _) = build_synthetic_tiff(
        true,
        vec![
            (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::BITSPERSAMPLE, 3, 1, SynVal::InlineU16(8)),
            (
                tag_ids::COMPRESSION,
                3,
                1,
                SynVal::InlineU16(compression::NONE),
            ),
            (
                tag_ids::PHOTOMETRIC,
                3,
                1,
                SynVal::InlineU16(Photometric::MinIsBlack as u16),
            ),
            (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
            (tag_ids::TILEWIDTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::TILELENGTH, 4, 1, SynVal::InlineU32(64)),
            (tag_ids::TILEOFFSETS, 16, 1, SynVal::InlineOff(trunc_3d_off)),
            (tag_ids::TILEBYTECOUNTS, 16, 1, SynVal::InlineU32(100)),
            (tag_ids::IMAGEDEPTH, 4, 1, SynVal::InlineU32(10_000)),
            (tag_ids::TILEDEPTH, 4, 1, SynVal::InlineU32(10_000)),
        ],
        &[0x11u8; 100],
    );
    let mut ro_trunc_3d = TiffFile::open_with_options(
        MemIo::from_vec(trunc_3d_raw),
        "r",
        tight_opts,
        IfdReadOptions::default(),
    )
    .unwrap();
    let mut unused = Vec::new();
    assert!(matches!(
        ro_trunc_3d.read_decoded_tile_into(0, &mut unused),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 4. Custom NONE codec on 3D tile keeps full expected output length
    let mut tf_cust_3d = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_cust_3d.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_cust_3d.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_cust_3d.set_field_u32(tag_ids::IMAGEDEPTH, 2).unwrap();
    tf_cust_3d.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_cust_3d.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_cust_3d.set_field_u32(tag_ids::TILEDEPTH, 2).unwrap();
    tf_cust_3d.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_cust_3d
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_cust_3d.write_raw_tile(0, &[0x22u8; 10]).unwrap();
    let cust_bytes = tf_cust_3d.close().unwrap().into_vec();
    let mut ro_cust_3d = TiffFile::open(MemIo::from_vec(cust_bytes), "r").unwrap();
    ro_cust_3d.register_codec(compression::NONE, "custom-none", || {
        Box::new(CustomDumpCodec)
    });
    let mut cust_buf = Vec::new();
    assert_eq!(
        ro_cust_3d.read_decoded_tile_into(0, &mut cust_buf).unwrap(),
        512
    );
    assert_eq!(&cust_buf[..10], &[0x22u8; 10]);
    assert_eq!(&cust_buf[10..], &[0x5Au8; 502]);
}
