// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stage 5 integration tests for Wave 3A S1-T10 & S1-T14 remediation.

#![forbid(unsafe_code)]

use libtiff_core::Codec;
use libtiff_core::codec_bridge::CodecOptionValue;
use libtiff_core::codecs::CodecParams;
use libtiff_core::common::{
    OpenOptions, Photometric, PlanarConfig, PredictorKind, Result, TiffDataType, TiffError,
    compression,
};
use libtiff_core::ifd::{ContainerFormat, IfdReadOptions};
use libtiff_core::io::MemIo;
use libtiff_core::raster_io::TiffFile;
use libtiff_core::rgba::{ExtraSample, Orientation};
use libtiff_core::tags::{
    CatalogGroup, FieldCount, FieldDomain, FieldInfo, PerSampleMode, SetGetType, TagValue, tag_ids,
};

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

    let ifd_start = out.len();
    let entry_size = if bigtiff { 20usize } else { 12usize };
    let header_len = if bigtiff { 8usize } else { 2usize };
    let next_ifd_len = if bigtiff { 8usize } else { 4usize };
    let extra_start = ifd_start + header_len + raw_entries.len() * entry_size + next_ifd_len;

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
            SynVal::InlineU16(v) => {
                field_bytes[..2].copy_from_slice(&v.to_le_bytes());
            }
            SynVal::InlineU32(v) => {
                field_bytes[..4].copy_from_slice(&v.to_le_bytes());
            }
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

fn make_real_jpeg_8x8_strip() -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .expect("create jpeg helper");
    tf.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    tf.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
    tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf.set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    tf.set_field_u32(tag_ids::JPEGTABLESMODE, 0).unwrap();
    tf.set_field_u32(tag_ids::ROWSPERSTRIP, 8).unwrap();
    let pixels: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(3)).collect();
    assert_eq!(tf.write_encoded_strip(0, &pixels).unwrap(), 64);
    tf.checkpoint_directory().unwrap();
    let io = tf.close().unwrap();
    let mut ro = TiffFile::open(io, "r").unwrap();
    let bc = ro.raw_strip_size(0).unwrap();
    let mut raw = vec![0u8; bc];
    let n = ro.read_raw_strip(0, &mut raw).unwrap();
    raw.truncate(n);
    raw
}

struct CustomDumpCodec;

impl Codec for CustomDumpCodec {
    fn scheme(&self) -> u16 {
        compression::NONE
    }

    fn name(&self) -> &'static str {
        "custom-none-test"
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
        output[n..].fill(0xAA);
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

#[test]
fn persample_loop_tracks_expanded_tags_and_prevents_underflow() {
    let opts = OpenOptions {
        max_single_mem_alloc: Some(80_000),
        max_cumulated_mem_alloc: Some(80_000),
        ..Default::default()
    };
    let mut tf =
        TiffFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), opts.clone()).unwrap();
    tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 15_000).unwrap();

    for i in 0u32..35 {
        tf.set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Merged as u16)
            .unwrap();
        tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        let add_res = tf.set_field(60_000 + i, TagValue::Bytes(vec![0x11; 30_000]));
        if i <= 1 {
            add_res.expect("first two 30k tags fit within 80k");
        } else {
            assert!(matches!(
                add_res,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
        }
        let expand_res = tf.set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16);
        if i == 0 {
            expand_res.expect("first iteration expansion fits within 80k");
            assert_eq!(tf.tracker().used_bytes(), 60_000);
            assert!(tf.unset_field(tag_ids::BITSPERSAMPLE));
            assert_eq!(tf.tracker().used_bytes(), 30_000);
        } else {
            assert!(matches!(
                expand_res,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
            assert_eq!(tf.tracker().used_bytes(), 60_000);
            assert_eq!(
                tf.get_field(tag_ids::PERSAMPLE).as_deref(),
                Some(&TagValue::Shorts(vec![PerSampleMode::Merged as u16]))
            );
            assert_eq!(
                tf.get_field(tag_ids::BITSPERSAMPLE).as_deref(),
                Some(&TagValue::Shorts(vec![8]))
            );
        }
    }
    assert_eq!(tf.tracker().used_bytes(), 60_000);

    // Non-underflow over 35 iterations with 15_000 B tags across Classic TIFF:
    let mut tf2 = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts).unwrap();
    tf2.set_field_u16(tag_ids::SAMPLESPERPIXEL, 15_000).unwrap();
    let mut expected_live = 0u64;
    for i in 0u32..35 {
        tf2.set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Merged as u16)
            .unwrap();
        tf2.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        if expected_live + 15_000 <= 80_000 {
            tf2.set_field(61_000 + i, TagValue::Bytes(vec![0x22; 15_000]))
                .unwrap();
            expected_live += 15_000;
        } else {
            assert!(matches!(
                tf2.set_field(61_000 + i, TagValue::Bytes(vec![0x22; 15_000])),
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
        }
        let res = tf2.set_field(
            tag_ids::PERSAMPLE,
            TagValue::Shorts(vec![PerSampleMode::Multi as u16]),
        );
        if expected_live + 30_000 <= 80_000 {
            res.unwrap();
            assert_eq!(tf2.tracker().used_bytes(), expected_live + 30_000);
            assert!(tf2.unset_field(tag_ids::BITSPERSAMPLE));
        } else {
            assert!(matches!(
                res,
                Err(TiffError::AllocationLimitExceeded { .. })
            ));
        }
        assert!(tf2.tracker().used_bytes() >= expected_live);
        assert_eq!(tf2.tracker().used_bytes(), expected_live);
    }
}

#[test]
fn persample_edge_cases_multi_tag_max_single_ascii_and_invalid() {
    let opts_single = OpenOptions {
        max_single_mem_alloc: Some(25_000),
        max_cumulated_mem_alloc: Some(80_000),
        ..Default::default()
    };
    let mut tf =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts_single).unwrap();
    tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 15_000).unwrap();
    tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    assert!(matches!(
        tf.set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let opts_multi = OpenOptions {
        max_single_mem_alloc: Some(35_000),
        max_cumulated_mem_alloc: Some(80_000),
        ..Default::default()
    };
    let mut tf_multi =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts_multi).unwrap();
    assert!(tf_multi.set_field_f64(tag_ids::PERSAMPLE, 1.5).is_err());
    assert!(tf_multi.set_field_u16(tag_ids::PERSAMPLE, 99).is_err());

    // spp == 1 skips expansion
    tf_multi.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_multi
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16)
        .unwrap();
    tf_multi
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Merged as u16)
        .unwrap();

    // spp == 2 -> raw=4 <= inline_limit (4), new_k == 0
    tf_multi.set_field_u16(tag_ids::SAMPLESPERPIXEL, 2).unwrap();
    tf_multi
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16)
        .unwrap();
    assert_eq!(tf_multi.tracker().used_bytes(), 0);

    // Merged -> Multi with multi-tag expansion, Ascii(""), and multi-elem Doubles
    tf_multi
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Merged as u16)
        .unwrap();
    tf_multi
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 15_000)
        .unwrap();
    tf_multi.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_multi.set_field_u16(tag_ids::SAMPLEFORMAT, 1).unwrap();
    tf_multi
        .set_field(tag_ids::SMINSAMPLEVALUE, TagValue::Ascii(String::new()))
        .unwrap();
    tf_multi
        .set_field(tag_ids::SMAXSAMPLEVALUE, TagValue::Doubles(vec![0.0, 1.0]))
        .unwrap();
    tf_multi
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16)
        .unwrap();
    assert_eq!(tf_multi.tracker().used_bytes(), 60_016);
}

#[test]
fn set_field_coercion_growth_shrink_and_rollback() {
    let opts = OpenOptions {
        max_single_mem_alloc: Some(35_000),
        max_cumulated_mem_alloc: Some(40_000),
        ..Default::default()
    };
    let mut tf = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts).unwrap();
    let custom_tag = 65_010u32;
    let custom_short = 65_011u32;
    tf.merge_field_info(&[
        FieldInfo::new_static(
            custom_tag,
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
        ),
        FieldInfo::new_static(
            custom_short,
            "CustomShort",
            TiffDataType::Short,
            FieldCount::Variable,
            FieldCount::Variable,
            true,
            SetGetType::C32Uint16,
            true,
            65,
            FieldDomain::Main,
            CatalogGroup::UserMerged,
        ),
    ]);

    // Shrink coercion: Long8s([64]) (8 B > 4) -> Longs([64]) (4 B <= 4 => 0)
    tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Long8s(vec![64]))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), 0);
    // Shrink array coercion: Longs([1,2,3,4]) (16 B) -> Shorts (8 B)
    tf.set_field(custom_short, TagValue::Longs(vec![1, 2, 3, 4]))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), 8);

    // Growth within cap: 1000 Bytes (1000 B) -> Long8s (8000 B)
    tf.set_field(custom_tag, TagValue::Bytes(vec![1u8; 1000]))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), 8_008);

    // Growth exceeding cap via coercion must fail and preserve previous value & budget
    tf.set_field(custom_tag, TagValue::Bytes(vec![2u8; 3000]))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), 24_008);
    let grow_oom = tf.set_field(custom_tag, TagValue::Bytes(vec![3u8; 5000]));
    assert!(matches!(
        grow_oom,
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert_eq!(tf.tracker().used_bytes(), 24_008);
    assert_eq!(
        tf.get_field(custom_tag).as_deref(),
        Some(&TagValue::Long8s(vec![2u64; 3000]))
    );

    // Expanded BITSPERSAMPLE in Multi mode via PERSAMPLE=Multi + scalar OOM rollback on Classic
    let opts_big = OpenOptions {
        max_single_mem_alloc: Some(35_000),
        max_cumulated_mem_alloc: Some(40_000),
        ..Default::default()
    };
    let mut tf_big =
        TiffFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), opts_big).unwrap();
    tf_big
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 15_000)
        .unwrap();
    tf_big.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_big
        .set_field_u16(tag_ids::PERSAMPLE, PerSampleMode::Multi as u16)
        .unwrap();
    assert_eq!(tf_big.tracker().used_bytes(), 30_000);
    // Expanding scalar XResolution/YResolution in Classic TIFF hits 8-byte payload OOM rollback
    let opts_sc = OpenOptions {
        max_single_mem_alloc: Some(40_000),
        max_cumulated_mem_alloc: Some(40_000),
        ..Default::default()
    };
    let mut tf_sc = TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts_sc).unwrap();
    tf_sc
        .set_field(tag_ids::YRESOLUTION, TagValue::Doubles(vec![72.0]))
        .unwrap();
    tf_sc
        .set_field(62_001, TagValue::Bytes(vec![0u8; 39_992]))
        .unwrap();
    assert_eq!(tf_sc.tracker().used_bytes(), 40_000);
    assert!(matches!(
        tf_sc.set_field_f64(tag_ids::XRESOLUTION, 96.0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(tf_sc.get_field(tag_ids::XRESOLUTION).is_none());
    assert_eq!(tf_sc.tracker().used_bytes(), 40_000);
}

struct NoTablesJpegCodec;

impl Codec for NoTablesJpegCodec {
    fn scheme(&self) -> u16 {
        compression::JPEG
    }

    fn name(&self) -> &'static str {
        "no-tables-jpeg-test"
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
        _input: &[u8],
        _output: &mut [u8],
    ) -> Result<usize> {
        Ok(0)
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        _input: &[u8],
        _output: &mut Vec<u8>,
    ) -> Result<()> {
        Ok(())
    }
}

#[test]
fn pending_codec_options_pruned_and_jpegtables_get_codec_option_gated() {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    let mut stale = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00];
    stale.extend_from_slice(&[16u8; 64]);
    stale.extend_from_slice(&[0xFF, 0xD9]);
    let stale_len = stale.len() as u64;
    tf.set_codec_option(tag_ids::JPEGTABLES, CodecOptionValue::Bytes(stale))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), stale_len);

    let mut fresh = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00];
    fresh.extend_from_slice(&[32u8; 64]);
    fresh.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x01]);
    fresh.extend_from_slice(&[24u8; 64]);
    fresh.extend_from_slice(&[0xFF, 0xD9]);
    let fresh_len = fresh.len() as u64;
    tf.set_field(tag_ids::JPEGTABLES, TagValue::Bytes(fresh.clone()))
        .unwrap();
    assert_eq!(tf.tracker().used_bytes(), fresh_len);
    // Unsetting an unrelated observed tag forces refresh_active_codec and must not replay stale tables
    tf.set_field_f64(tag_ids::YRESOLUTION, 72.0).unwrap();
    assert!(tf.unset_field(tag_ids::YRESOLUTION));
    assert_eq!(
        tf.get_codec_option(tag_ids::JPEGTABLES),
        Some(CodecOptionValue::Bytes(fresh))
    );

    let mut tf_fax = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_fax
        .set_field_u16(tag_ids::COMPRESSION, compression::CCITT_FAX3)
        .unwrap();
    tf_fax
        .set_codec_option(tag_ids::GROUP3OPTIONS, CodecOptionValue::U32(4))
        .unwrap();
    tf_fax.set_field_u32(tag_ids::GROUP3OPTIONS, 1).unwrap();
    tf_fax.set_field_u16(tag_ids::FILLORDER, 2).unwrap();
    assert_eq!(
        tf_fax.get_codec_option(tag_ids::GROUP3OPTIONS),
        Some(CodecOptionValue::U32(1))
    );

    let mut tf_none = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_none
        .set_field(tag_ids::JPEGTABLES, TagValue::Bytes(vec![0xCC; 32]))
        .unwrap();
    assert_eq!(tf_none.get_codec_option(tag_ids::JPEGTABLES), None);

    let mut tf_oj = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(8),
            ..Default::default()
        },
    )
    .unwrap();
    tf_oj.register_codec(compression::JPEG, "no-tables-jpeg", || {
        Box::new(NoTablesJpegCodec)
    });
    tf_oj
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    tf_oj
        .set_field(
            tag_ids::JPEGTABLES,
            TagValue::Bytes(vec![0xFF, 0xD8, 0xFF, 0xD9]),
        )
        .unwrap();
    assert_eq!(
        tf_oj.get_codec_option(tag_ids::JPEGTABLES),
        Some(CodecOptionValue::Bytes(vec![0xFF, 0xD8, 0xFF, 0xD9]))
    );

    let mut tf_cap = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    tf_cap.register_codec(compression::JPEG, "no-tables-jpeg", || {
        Box::new(NoTablesJpegCodec)
    });
    tf_cap
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    tf_cap
        .set_field(
            tag_ids::JPEGTABLES,
            TagValue::Bytes(vec![0xFF, 0xD8, 0xFF, 0xD9]),
        )
        .unwrap();
    assert_eq!(tf_cap.get_codec_option(tag_ids::JPEGTABLES), None);
}

#[test]
fn truncated_none_51mb_rejects_before_alloc_across_all_read_paths() {
    let width = 1024u32;
    let height = 100_000u32;
    let rps = 50_000u32;
    let arr_off = data_offset_for_entries(true, 9);
    let data_off = arr_off + 32;
    let mut payload = Vec::with_capacity(32 + 100);
    payload.extend_from_slice(&data_off.to_le_bytes());
    payload.extend_from_slice(&data_off.to_le_bytes());
    payload.extend_from_slice(&100u64.to_le_bytes());
    payload.extend_from_slice(&100u64.to_le_bytes());
    payload.extend_from_slice(&[0u8; 100]);
    let entries = vec![
        (tag_ids::IMAGEWIDTH, 4u16, 1u64, SynVal::InlineU32(width)),
        (tag_ids::IMAGELENGTH, 4u16, 1u64, SynVal::InlineU32(height)),
        (tag_ids::BITSPERSAMPLE, 3u16, 1u64, SynVal::InlineU16(8)),
        (
            tag_ids::COMPRESSION,
            3u16,
            1u64,
            SynVal::InlineU16(compression::NONE),
        ),
        (
            tag_ids::PHOTOMETRIC,
            3u16,
            1u64,
            SynVal::InlineU16(Photometric::MinIsBlack as u16),
        ),
        (
            tag_ids::STRIPOFFSETS,
            16u16,
            2u64,
            SynVal::InlineOff(arr_off),
        ),
        (tag_ids::SAMPLESPERPIXEL, 3u16, 1u64, SynVal::InlineU16(1)),
        (tag_ids::ROWSPERSTRIP, 4u16, 1u64, SynVal::InlineU32(rps)),
        (
            tag_ids::STRIPBYTECOUNTS,
            16u16,
            2u64,
            SynVal::InlineOff(arr_off + 16),
        ),
    ];
    let (raw_bytes, actual_off) = build_synthetic_tiff(true, entries, &payload);
    assert_eq!(actual_off, arr_off);

    // First verify uncapped open: truncated NONE rejects with CodecError and 0 buffer bytes allocated
    let mut tf_uncapped = TiffFile::open_with_options(
        MemIo::from_vec(raw_bytes.clone()),
        "r",
        OpenOptions::default(),
        IfdReadOptions::default(),
    )
    .unwrap();
    let baseline_used = tf_uncapped.tracker().used_bytes();
    assert!(
        baseline_used < 16_384,
        "unexpected metadata used {baseline_used}"
    );

    let mut row_buf = vec![0u8; width as usize];
    assert!(matches!(
        tf_uncapped.read_scanline(&mut row_buf, 0, 0),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_uncapped.tracker().used_bytes(), baseline_used);

    let mut prefix = vec![0u8; 16];
    assert!(matches!(
        tf_uncapped.read_encoded_strip(0, &mut prefix),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_uncapped.tracker().used_bytes(), baseline_used);

    assert!(matches!(
        tf_uncapped.read_rgba_strip(0, Orientation::BotLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_uncapped.tracker().used_bytes(), baseline_used);

    // Next verify capped open rejects before allocating 51.2 MB / 204.8 MB
    let mut tf_capped = TiffFile::open_with_options(
        MemIo::from_vec(raw_bytes),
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
        tf_capped.read_scanline(&mut row_buf, 0, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_capped.read_rgba_strip(0, Orientation::BotLeft, true),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
}

#[test]
fn truncated_none_predictor_tiled_rgba_separate_3d_and_custom_codec() {
    // 2 strips of 16x4 with Predictor::Horizontal, strip 0 has 32 < 64 B (>= 16 row_bytes)
    let arr_off = data_offset_for_entries(false, 10);
    let data_off = arr_off + 16;
    let mut payload_p = Vec::with_capacity(16 + 64);
    for v in [
        u32::try_from(data_off).unwrap(),
        u32::try_from(data_off).unwrap(),
        32u32,
        64u32,
    ] {
        payload_p.extend_from_slice(&v.to_le_bytes());
    }
    payload_p.extend_from_slice(&[0u8; 64]);
    let entries_pred = vec![
        (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(16)),
        (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(8)),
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
        (tag_ids::STRIPOFFSETS, 4, 2, SynVal::InlineOff(arr_off)),
        (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
        (tag_ids::ROWSPERSTRIP, 4, 1, SynVal::InlineU32(4)),
        (
            tag_ids::STRIPBYTECOUNTS,
            4,
            2,
            SynVal::InlineOff(arr_off + 8),
        ),
        (
            tag_ids::PREDICTOR,
            3,
            1,
            SynVal::InlineU16(PredictorKind::Horizontal as u16),
        ),
    ];
    let (pred_tiff, actual_p) = build_synthetic_tiff(false, entries_pred, &payload_p);
    assert_eq!(actual_p, arr_off);
    let mut tf_p = TiffFile::open(MemIo::from_vec(pred_tiff), "r").unwrap();
    let used_p = tf_p.tracker().used_bytes();
    let mut row = vec![0u8; 16];
    assert!(matches!(
        tf_p.read_scanline(&mut row, 0, 0),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_p.tracker().used_bytes(), used_p);
    let mut full = vec![0u8; 64];
    assert!(matches!(
        tf_p.read_encoded_strip(0, &mut full),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_p.tracker().used_bytes(), used_p);

    // Tiled NONE truncated
    let t_off = data_offset_for_entries(false, 10);
    let tile_entries = vec![
        (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(16)),
        (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(16)),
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
        (tag_ids::TILEWIDTH, 4, 1, SynVal::InlineU32(16)),
        (tag_ids::TILELENGTH, 4, 1, SynVal::InlineU32(16)),
        (tag_ids::TILEOFFSETS, 4, 1, SynVal::InlineOff(t_off)),
        (tag_ids::TILEBYTECOUNTS, 4, 1, SynVal::InlineU32(100)),
    ];
    let (tile_bytes, actual_t_off) = build_synthetic_tiff(false, tile_entries, &[0x55u8; 100]);
    assert_eq!(actual_t_off, t_off);
    let mut tf_tile = TiffFile::open(MemIo::from_vec(tile_bytes), "r").unwrap();
    let tile_used = tf_tile.tracker().used_bytes();
    let mut tile_full = vec![0u8; 256];
    let mut tile_pref = vec![0u8; 32];
    assert!(matches!(
        tf_tile.read_encoded_tile(0, &mut tile_full),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_tile.read_encoded_tile(0, &mut tile_pref),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_tile.read_rgba_tile(0, 0, Orientation::TopLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_tile.read_rgba_tile_clipped(0, 0, Orientation::TopLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_tile.tracker().used_bytes(), tile_used);

    assert!(matches!(
        tf_tile.read_rgba_strip(0, Orientation::TopLeft, true),
        Err(TiffError::InvalidParameter(_))
    ));
    assert!(
        tf_tile
            .read_rgba_tile(999, 0, Orientation::TopLeft, true)
            .is_err()
    );
    let _res_partial = tf_tile.read_rgba_tile(0, 0, Orientation::TopLeft, false);

    // Separate RGBA planes: Gray, Gray+Alpha, RGB, RGB+Alpha, CMYK
    for (photometric, spp, has_alpha) in [
        (Photometric::MinIsBlack, 1u16, false),
        (Photometric::MinIsBlack, 2u16, true),
        (Photometric::Rgb, 3u16, false),
        (Photometric::Rgb, 4u16, true),
        (Photometric::Separated, 4u16, false),
    ] {
        let mut tf_sep = TiffFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            OpenOptions::default(),
        )
        .unwrap();
        tf_sep.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
        tf_sep.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
        tf_sep.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
        tf_sep.set_field_u16(tag_ids::SAMPLESPERPIXEL, spp).unwrap();
        tf_sep
            .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
            .unwrap();
        tf_sep
            .set_field_u16(tag_ids::PHOTOMETRIC, photometric as u16)
            .unwrap();
        tf_sep.set_field_u32(tag_ids::ROWSPERSTRIP, 8).unwrap();
        if has_alpha {
            tf_sep
                .set_field(
                    tag_ids::EXTRASAMPLES,
                    TagValue::Shorts(vec![ExtraSample::AssociatedAlpha as u16]),
                )
                .unwrap();
        }
        let full_plane = vec![128u8; 64];
        let total_strips = u32::from(spp) * 2;
        for strip_idx in 0..total_strips {
            if strip_idx == (u32::from(spp) - 1) * 2 {
                tf_sep.write_raw_strip(strip_idx, &[1u8; 10]).unwrap();
            } else {
                tf_sep.write_encoded_strip(strip_idx, &full_plane).unwrap();
            }
        }
        tf_sep.checkpoint_directory().unwrap();
        let mut ro_sep = TiffFile::open(tf_sep.close().unwrap(), "r").unwrap();
        let res_sep = ro_sep.read_rgba_strip(0, Orientation::BotLeft, true);
        assert!(
            matches!(res_sep, Err(TiffError::CodecError(_))),
            "unexpected result for {photometric:?} spp={spp} alpha={has_alpha}: {res_sep:?}"
        );
        assert!(
            ro_sep
                .read_rgba_strip(999, Orientation::BotLeft, true)
                .is_err()
        );
    }

    // Buffered dirty scanline flushed before RGBA precheck in writable handle
    let mut tf_w = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_w.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_w.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    tf_w.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_w.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_w.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_w.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    tf_w.write_scanline(&[10, 20, 30, 40], 0, 0).unwrap();
    tf_w.write_scanline(&[50, 60, 70, 80], 1, 0).unwrap();
    let img = tf_w.read_rgba_strip(0, Orientation::TopLeft, true).unwrap();
    assert_eq!(img.width, 4);

    // No active IFD & invalid rgba_image_ok edge paths
    let mut no_ifd = TiffFile::open(MemIo::from_vec(make_minimal_valid_tiff()), "rh").unwrap();
    assert!(
        no_ifd
            .read_rgba_strip(0, Orientation::TopLeft, true)
            .is_err()
    );

    let mut tf_bad_rgba = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_bad_rgba.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_bad_rgba.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
    tf_bad_rgba
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 3)
        .unwrap();
    tf_bad_rgba
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::Mask as u16)
        .unwrap();
    assert!(
        tf_bad_rgba
            .read_rgba_strip(0, Orientation::TopLeft, true)
            .is_err()
    );

    // Custom NONE codec override bypasses DumpMode truncation precheck
    let mut tf_cust = TiffFile::open(MemIo::from_vec(make_truncated_small_tiff()), "r").unwrap();
    tf_cust.register_codec(compression::NONE, "custom-none", || {
        Box::new(CustomDumpCodec)
    });
    let mut out = vec![0u8; 64];
    assert_eq!(tf_cust.read_encoded_strip(0, &mut out).unwrap(), 64);
    assert_eq!(&out[..10], &[7u8; 10]);

    // 3D 1-slice legacy compatibility
    let mut tf_3d = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_3d.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_3d.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_3d.set_field_u32(tag_ids::IMAGEDEPTH, 2).unwrap();
    tf_3d.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_3d.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_3d.set_field_u32(tag_ids::TILEDEPTH, 2).unwrap();
    tf_3d.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_3d.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_3d
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_3d.write_raw_tile(0, &[0x33u8; 256]).unwrap();
    tf_3d.checkpoint_directory().unwrap();
    let mut ro_3d = TiffFile::open(tf_3d.close().unwrap(), "r").unwrap();
    let mut full_3d = vec![0u8; 512];
    assert_eq!(ro_3d.read_encoded_tile(0, &mut full_3d).unwrap(), 256);
    let mut pref_3d = vec![0u8; 16];
    assert_eq!(ro_3d.read_encoded_tile(0, &mut pref_3d).unwrap(), 16);
}

fn make_minimal_valid_tiff() -> Vec<u8> {
    let mut tf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    tf.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf.set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    tf.write_encoded_strip(0, &[1u8; 8]).unwrap();
    tf.close().unwrap().into_vec()
}

fn make_truncated_small_tiff() -> Vec<u8> {
    let arr_off = data_offset_for_entries(false, 9);
    let off = arr_off + 16;
    let mut payload = Vec::with_capacity(26);
    for v in [
        u32::try_from(off).unwrap(),
        u32::try_from(off).unwrap(),
        10u32,
        10u32,
    ] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    payload.extend_from_slice(&[7u8; 10]);
    let entries = vec![
        (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(16)),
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
        (tag_ids::STRIPOFFSETS, 4, 2, SynVal::InlineOff(arr_off)),
        (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
        (tag_ids::ROWSPERSTRIP, 4, 1, SynVal::InlineU32(8)),
        (
            tag_ids::STRIPBYTECOUNTS,
            4,
            2,
            SynVal::InlineOff(arr_off + 8),
        ),
    ];
    build_synthetic_tiff(false, entries, &payload).0
}

struct FailDecodeCodec;

impl Codec for FailDecodeCodec {
    fn scheme(&self) -> u16 {
        compression::ADOBE_DEFLATE
    }

    fn name(&self) -> &'static str {
        "fail-decode-test"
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
        _input: &[u8],
        _output: &mut [u8],
    ) -> Result<usize> {
        Err(TiffError::CodecError(String::from("forced decode error")))
    }

    fn encode_strip_or_tile(
        &mut self,
        _params: &CodecParams,
        _input: &[u8],
        _output: &mut Vec<u8>,
    ) -> Result<()> {
        Ok(())
    }
}

#[test]
fn scanline_error_shrinks_newly_grown_strip_buf_and_releases_budget() {
    let off_bad = data_offset_for_entries(false, 9);
    let entries_corrupt = vec![
        (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(4096)),
        (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::BITSPERSAMPLE, 3, 1, SynVal::InlineU16(8)),
        (
            tag_ids::COMPRESSION,
            3,
            1,
            SynVal::InlineU16(compression::ADOBE_DEFLATE),
        ),
        (
            tag_ids::PHOTOMETRIC,
            3,
            1,
            SynVal::InlineU16(Photometric::MinIsBlack as u16),
        ),
        (tag_ids::STRIPOFFSETS, 4, 1, SynVal::InlineOff(off_bad)),
        (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
        (tag_ids::ROWSPERSTRIP, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::STRIPBYTECOUNTS, 4, 1, SynVal::InlineU32(8)),
    ];
    let corrupt_bytes = build_synthetic_tiff(false, entries_corrupt, &[0xFFu8; 8]).0;

    // (a) prev_buf_cap == 0 -> released completely (FailDecodeCodec isolates strip_buf_res)
    let mut tf_a = TiffFile::open(MemIo::from_vec(corrupt_bytes.clone()), "r").unwrap();
    tf_a.register_codec(compression::ADOBE_DEFLATE, "fail-dec", || {
        Box::new(FailDecodeCodec)
    });
    let base_a = tf_a.tracker().used_bytes();
    let mut row_a = vec![0u8; 4096];
    assert!(matches!(
        tf_a.read_scanline(&mut row_a, 0, 0),
        Err(TiffError::CodecError(_))
    ));
    assert_eq!(tf_a.tracker().used_bytes(), base_a);

    // (b) 0 < prev_buf_cap (32) < alloc_len (32_768) -> shrunk back to <= warm_used
    let mut tf_b = TiffFile::open(MemIo::from_vec(corrupt_bytes.clone()), "r").unwrap();
    tf_b.register_codec(compression::ADOBE_DEFLATE, "fail-dec", || {
        Box::new(FailDecodeCodec)
    });
    tf_b.read_buffer_setup(Some(32)).unwrap();
    let warm_used = tf_b.tracker().used_bytes();
    assert!(tf_b.read_scanline(&mut row_a, 0, 0).is_err());
    assert_eq!(tf_b.tracker().used_bytes(), warm_used);

    // (c) prev_buf_cap >= alloc_len -> no growth
    let mut tf_c = TiffFile::open(MemIo::from_vec(corrupt_bytes), "r").unwrap();
    tf_c.register_codec(compression::ADOBE_DEFLATE, "fail-dec", || {
        Box::new(FailDecodeCodec)
    });
    tf_c.read_buffer_setup(Some(65_536)).unwrap();
    let large_used = tf_c.tracker().used_bytes();
    assert!(tf_c.read_scanline(&mut row_a, 0, 0).is_err());
    assert_eq!(tf_c.tracker().used_bytes(), large_used);
}

#[test]
fn ojpeg_jif_only_rejected_writes_preserve_ifd_and_valid_writes_work() {
    let jpeg_payload = make_real_jpeg_8x8_strip();
    let jif_len = u32::try_from(jpeg_payload.len()).unwrap();
    let jif_off = data_offset_for_entries(false, 9);
    let entries = vec![
        (tag_ids::IMAGEWIDTH, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::IMAGELENGTH, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::BITSPERSAMPLE, 3, 1, SynVal::InlineU16(8)),
        (
            tag_ids::COMPRESSION,
            3,
            1,
            SynVal::InlineU16(compression::OJPEG),
        ),
        (
            tag_ids::PHOTOMETRIC,
            3,
            1,
            SynVal::InlineU16(Photometric::MinIsBlack as u16),
        ),
        (tag_ids::SAMPLESPERPIXEL, 3, 1, SynVal::InlineU16(1)),
        (tag_ids::ROWSPERSTRIP, 4, 1, SynVal::InlineU32(8)),
        (tag_ids::JPEGIFOFFSET, 4, 1, SynVal::InlineOff(jif_off)),
        (tag_ids::JPEGIFBYTECOUNT, 4, 1, SynVal::InlineU32(jif_len)),
    ];
    let (ojpeg_tiff, actual_off) = build_synthetic_tiff(false, entries, &jpeg_payload);
    assert_eq!(actual_off, jif_off);

    let mut tf = TiffFile::open(MemIo::from_vec(ojpeg_tiff.clone()), "r+").unwrap();
    assert!(!tf.has_field(tag_ids::STRIPOFFSETS));
    assert!(!tf.has_field(tag_ids::STRIPBYTECOUNTS));

    assert!(matches!(
        tf.write_encoded_strip(0, &[0u8; 64]),
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    ));
    assert!(matches!(
        tf.write_scanline(&[0u8; 8], 0, 0),
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    ));
    assert!(matches!(
        tf.write_raw_strip(999, &jpeg_payload),
        Err(TiffError::OutOfBounds(_))
    ));
    assert!(matches!(
        tf.write_encoded_strip(0, &[]),
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    ));
    assert!(!tf.has_field(tag_ids::STRIPOFFSETS));
    assert!(!tf.has_field(tag_ids::STRIPBYTECOUNTS));
    assert!(matches!(
        tf.read_raw_strip(0, &mut [0u8; 64]),
        Err(TiffError::OutOfBounds(_))
    ));
    let mut decoded = vec![0u8; 64];
    assert_eq!(tf.read_encoded_strip(0, &mut decoded).unwrap(), 64);

    tf.set_field(tag_ids::IMAGEDESCRIPTION, "jif-preserved")
        .unwrap();
    tf.checkpoint_directory().unwrap();
    let mut ro_mut = TiffFile::open(tf.close().unwrap(), "r").unwrap();
    assert!(!ro_mut.has_field(tag_ids::STRIPOFFSETS));
    assert!(!ro_mut.has_field(tag_ids::STRIPBYTECOUNTS));
    assert_eq!(
        ro_mut.get_field(tag_ids::IMAGEDESCRIPTION).as_deref(),
        Some(&TagValue::Ascii(String::from("jif-preserved")))
    );
    let mut decoded2 = vec![0u8; 64];
    assert_eq!(ro_mut.read_encoded_strip(0, &mut decoded2).unwrap(), 64);

    let mut tf_raw = TiffFile::open(MemIo::from_vec(ojpeg_tiff.clone()), "r+").unwrap();
    assert_eq!(
        tf_raw.write_raw_strip(0, &jpeg_payload).unwrap(),
        jpeg_payload.len()
    );
    assert!(tf_raw.has_field(tag_ids::STRIPOFFSETS));
    assert!(tf_raw.has_field(tag_ids::STRIPBYTECOUNTS));

    let mut tf_none = TiffFile::open(MemIo::from_vec(ojpeg_tiff), "r+").unwrap();
    tf_none
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    assert_eq!(tf_none.write_encoded_strip(0, &[5u8; 64]).unwrap(), 64);
    assert!(tf_none.has_field(tag_ids::STRIPOFFSETS));
}

#[test]
fn write_preconditions_validate_before_mutating_state() {
    let mut tf_dec = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_dec.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    tf_dec.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
    tf_dec
        .set_field_u16(tag_ids::COMPRESSION, compression::OJPEG)
        .unwrap();
    assert!(matches!(
        tf_dec.write_scanline(&[0u8; 8], 0, 0),
        Err(TiffError::UnsupportedCodec(compression::OJPEG))
    ));
    assert!(tf_dec.get_field(tag_ids::IMAGELENGTH).is_none());
    assert!(!tf_dec.has_field(tag_ids::STRIPOFFSETS));

    let mut tf_empty = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_empty.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    tf_empty.set_field_u32(tag_ids::IMAGELENGTH, 4).unwrap();
    tf_empty.set_field_u32(tag_ids::ROWSPERSTRIP, 4).unwrap();
    assert!(matches!(
        tf_empty.write_encoded_strip(0, &[]),
        Err(TiffError::InvalidDimensions(_))
    ));
    assert!(!tf_empty.has_field(tag_ids::STRIPOFFSETS));

    let mut tf_grow = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_grow.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_grow.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    tf_grow.write_scanline(&[1, 2, 3, 4], 0, 0).unwrap();
    assert_eq!(
        tf_grow.get_field(tag_ids::IMAGELENGTH).as_deref(),
        Some(&TagValue::Longs(vec![1]))
    );

    let mut tf_sep0 = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_sep0.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_sep0.set_field_u16(tag_ids::SAMPLESPERPIXEL, 3).unwrap();
    tf_sep0
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Separate as u16)
        .unwrap();
    tf_sep0.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    assert!(matches!(
        tf_sep0.write_scanline(&[1, 2, 3, 4], 0, 0),
        Err(TiffError::InvalidDimensions(_))
    ));
    assert!(!tf_sep0.has_field(tag_ids::STRIPOFFSETS));

    let mut tf_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_tile.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_tile.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    assert!(matches!(
        tf_tile.write_encoded_tile(999, &[0u8; 256]),
        Err(TiffError::OutOfBounds(_))
    ));
    assert!(matches!(
        tf_tile.write_encoded_tile(0, &[0u8; 10]),
        Err(TiffError::InvalidDimensions(_))
    ));
    assert!(matches!(
        tf_tile.write_raw_tile(999, &[0u8; 10]),
        Err(TiffError::OutOfBounds(_))
    ));
    assert!(matches!(
        tf_tile.write_tile(&[0u8; 256], 999, 0, 0, 0),
        Err(TiffError::OutOfBounds(_))
    ));
    assert!(matches!(
        tf_tile.write_tile(&[0u8; 10], 0, 0, 0, 0),
        Err(TiffError::InvalidDimensions(_))
    ));
    assert!(!tf_tile.has_field(tag_ids::TILEOFFSETS));
    assert_eq!(tf_tile.write_tile(&[0x77u8; 256], 0, 0, 0, 0).unwrap(), 256);

    let mut ro_mut = TiffFile::open(MemIo::from_vec(make_minimal_valid_tiff()), "r").unwrap();
    assert!(matches!(
        ro_mut.write_encoded_strip(0, &[1u8; 8]),
        Err(TiffError::ReadOnly)
    ));
    assert!(matches!(
        ro_mut.write_raw_tile(0, &[1u8; 8]),
        Err(TiffError::ReadOnly)
    ));

    let mut rplus_d = TiffFile::open(MemIo::from_vec(make_minimal_valid_tiff()), "r+D").unwrap();
    assert!(matches!(
        rplus_d.write_encoded_strip(999, &[1u8; 8]),
        Err(TiffError::OutOfBounds(_))
    ));
    assert_eq!(rplus_d.write_encoded_strip(0, &[9u8; 8]).unwrap(), 8);
}

#[test]
fn coverage_closure_remaining_modified_branches() {
    // 1. set_field_scalar_inner: fallback set_field_budgeted error on mismatched type.
    let mut tf_mismatch = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(
        tf_mismatch
            .set_field_u16(tag_ids::IMAGEDESCRIPTION, 1)
            .is_err()
    );

    // 2. set_field_scalar_inner & set_field_inner: type coercion grows 2-byte inline scalar/short
    // into 8-byte Double (SMINSAMPLEVALUE) past max_single / max_cumulated -> rollback.
    let single_cap_opts = OpenOptions {
        max_single_mem_alloc: Some(6),
        max_cumulated_mem_alloc: Some(100),
        ..Default::default()
    };
    let mut tf_single =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), single_cap_opts).unwrap();
    assert!(matches!(
        tf_single.set_field_f64(tag_ids::XRESOLUTION, 72.0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_single.set_field_u64(62_000, 1),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_single.set_field_f64(tag_ids::SMINSAMPLEVALUE, 1.0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    tf_single
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 4)
        .unwrap();
    assert!(matches!(
        tf_single.set_field(tag_ids::BITSPERSAMPLE, TagValue::Bytes(vec![8, 8, 8, 8])),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(!tf_single.has_field(tag_ids::BITSPERSAMPLE));
    assert_eq!(tf_single.tracker().used_bytes(), 0);

    let cum_cap_opts = OpenOptions {
        max_single_mem_alloc: Some(100),
        max_cumulated_mem_alloc: Some(10),
        ..Default::default()
    };
    let mut tf_cum =
        TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), cum_cap_opts).unwrap();
    tf_cum.set_field_u16(tag_ids::SAMPLESPERPIXEL, 4).unwrap();
    tf_cum
        .set_field(62_000, TagValue::Bytes(vec![0xAA; 6]))
        .unwrap();
    assert!(matches!(
        tf_cum.set_field(tag_ids::BITSPERSAMPLE, TagValue::Bytes(vec![8, 8, 8, 8])),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(!tf_cum.has_field(tag_ids::BITSPERSAMPLE));
    assert_eq!(tf_cum.tracker().used_bytes(), 6);

    // 3. validate_write_preconditions: number_of_tiles() overflow.
    let mut tf_tile_ovf = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile_ovf
        .set_field_u32(tag_ids::IMAGEWIDTH, u32::MAX)
        .unwrap();
    tf_tile_ovf
        .set_field_u32(tag_ids::IMAGELENGTH, u32::MAX)
        .unwrap();
    tf_tile_ovf.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_tile_ovf.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_tile_ovf
        .set_field_u16(tag_ids::BITSPERSAMPLE, 8)
        .unwrap();
    tf_tile_ovf
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_tile_ovf
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_tile_ovf
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    tf_tile_ovf
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    assert!(matches!(
        tf_tile_ovf.write_encoded_tile(0, &[0u8; 256]),
        Err(TiffError::Overflow(_))
    ));

    // 4. "r+D" deferred tiled write_check(true).
    let mut tf_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_tile.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_tile.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_tile.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_tile
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_tile
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    tf_tile
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    assert_eq!(tf_tile.write_encoded_tile(0, &[0x11u8; 256]).unwrap(), 256);
    tf_tile.flush().unwrap();
    let tile_io = tf_tile.close().unwrap();
    let mut rplus_tile = TiffFile::open(tile_io, "r+D").unwrap();
    assert_eq!(
        rplus_tile.write_encoded_tile(0, &[0x22u8; 256]).unwrap(),
        256
    );

    // 5. read_scanline reserve_len_owned allocation limit exceeded.
    let mut tf_lzw = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_lzw.set_field_u32(tag_ids::IMAGEWIDTH, 256).unwrap();
    tf_lzw.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
    tf_lzw.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_lzw.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_lzw
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_lzw
        .set_field_u16(tag_ids::COMPRESSION, compression::LZW)
        .unwrap();
    tf_lzw.set_field_u32(tag_ids::ROWSPERSTRIP, 8).unwrap();
    for r in 0..8 {
        tf_lzw.write_scanline(&[0x33u8; 256], r, 0).unwrap();
    }
    tf_lzw.flush().unwrap();
    let lzw_io = tf_lzw.close().unwrap();
    let mut ro_lzw = TiffFile::open_with_options(
        lzw_io,
        "r",
        OpenOptions {
            max_single_mem_alloc: Some(8192),
            max_cumulated_mem_alloc: Some(1000),
            ..Default::default()
        },
        IfdReadOptions::default(),
    )
    .unwrap();
    let mut row_buf = [0u8; 256];
    assert!(matches!(
        ro_lzw.read_scanline(&mut row_buf, 0, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 6. write_check(false) & write_check(true) allocation limit exceeded in write_scanline,
    // write_encoded_strip, write_encoded_tile, write_raw_tile.
    let tight_write_opts = OpenOptions {
        max_single_mem_alloc: Some(40_000),
        max_cumulated_mem_alloc: Some(40_000),
        ..Default::default()
    };
    let mut tf_w_strip = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        tight_write_opts.clone(),
    )
    .unwrap();
    tf_w_strip.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_w_strip.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    tf_w_strip.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_w_strip
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_w_strip
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_w_strip
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    tf_w_strip.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    tf_w_strip
        .set_field(62_000, TagValue::Bytes(vec![0x11; 39_999]))
        .unwrap();
    assert!(matches!(
        tf_w_strip.write_scanline(&[0u8; 4], 0, 0),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_w_strip.write_encoded_strip(0, &[0u8; 8]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let mut tf_w_tile = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        tight_write_opts,
    )
    .unwrap();
    tf_w_tile.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_w_tile.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_w_tile.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_w_tile.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_w_tile.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_w_tile
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_w_tile
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_w_tile
        .set_field_u16(tag_ids::PLANARCONFIG, PlanarConfig::Contig as u16)
        .unwrap();
    tf_w_tile
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    tf_w_tile
        .set_field(62_000, TagValue::Bytes(vec![0x11; 39_999]))
        .unwrap();
    assert!(matches!(
        tf_w_tile.write_encoded_tile(0, &[0u8; 256]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        tf_w_tile.write_raw_tile(0, &[0u8; 8]),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 7. rgba_used_planes with ExtraSample::UnassociatedAlpha and ExtraSample::Unspecified.
    let build_4spp_separate = |extra_kind: u16, plane3_strip0_bc: u32| -> Vec<u8> {
        let arr_off = data_offset_for_entries(false, 11);
        // 4 shorts (8 B) + 8 strip offsets (32 B) + 8 strip bytecounts (32 B) + 64 B data.
        let bps_off = u32::try_from(arr_off).unwrap();
        let off_off = bps_off + 8;
        let bc_off = off_off + 32;
        let data_off = bc_off + 32;
        let mut blob = Vec::new();
        for _ in 0..4 {
            blob.extend_from_slice(&8u16.to_le_bytes());
        }
        for s in 0..8u32 {
            blob.extend_from_slice(&(data_off + s * 8).to_le_bytes());
        }
        for s in 0..8u32 {
            let bc = if s == 6 { plane3_strip0_bc } else { 8u32 };
            blob.extend_from_slice(&bc.to_le_bytes());
        }
        blob.extend_from_slice(&[0x7Fu8; 64]);
        let entries = vec![
            (tag_ids::IMAGEWIDTH, 4u16, 1u64, SynVal::InlineU32(4)),
            (tag_ids::IMAGELENGTH, 4u16, 1u64, SynVal::InlineU32(4)),
            (
                tag_ids::BITSPERSAMPLE,
                3u16,
                4u64,
                SynVal::InlineOff(u64::from(bps_off)),
            ),
            (
                tag_ids::COMPRESSION,
                3u16,
                1u64,
                SynVal::InlineU16(compression::NONE),
            ),
            (
                tag_ids::PHOTOMETRIC,
                3u16,
                1u64,
                SynVal::InlineU16(Photometric::Rgb as u16),
            ),
            (
                tag_ids::STRIPOFFSETS,
                4u16,
                8u64,
                SynVal::InlineOff(u64::from(off_off)),
            ),
            (tag_ids::SAMPLESPERPIXEL, 3u16, 1u64, SynVal::InlineU16(4)),
            (tag_ids::ROWSPERSTRIP, 4u16, 1u64, SynVal::InlineU32(2)),
            (
                tag_ids::STRIPBYTECOUNTS,
                4u16,
                8u64,
                SynVal::InlineOff(u64::from(bc_off)),
            ),
            (
                tag_ids::PLANARCONFIG,
                3u16,
                1u64,
                SynVal::InlineU16(PlanarConfig::Separate as u16),
            ),
            (
                tag_ids::EXTRASAMPLES,
                3u16,
                1u64,
                SynVal::InlineU16(extra_kind),
            ),
        ];
        build_synthetic_tiff(false, entries, &blob).0
    };

    let unassoc_bytes = build_4spp_separate(2, 4);
    let mut tf_unassoc = TiffFile::open(MemIo::from_vec(unassoc_bytes), "r").unwrap();
    assert!(matches!(
        tf_unassoc.read_rgba_strip(0, Orientation::BotLeft, true),
        Err(TiffError::CodecError(_))
    ));

    let unspec_bytes = build_4spp_separate(0, 8);
    let mut tf_unspec = TiffFile::open(MemIo::from_vec(unspec_bytes), "r").unwrap();
    let rgba_out = tf_unspec
        .read_rgba_strip(0, Orientation::BotLeft, true)
        .unwrap();
    assert!(rgba_out.read_errors.is_empty() && !rgba_out.pixels.is_empty());

    // 8. set_field_budgeted OOM on unregistered scalar & precheck_uncompressed_strile_len strile_loc Err.
    let mut tf_u64_oom = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(100),
            max_cumulated_mem_alloc: Some(4),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        tf_u64_oom.set_field_u64(62_500, 1),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    let mut tf_reg_mismatch = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_reg_mismatch
        .set_field(62_501, TagValue::Ascii(String::from("hi")))
        .unwrap();
    assert!(tf_reg_mismatch.set_field_u64(62_501, 1).is_err());
    assert!(tf_reg_mismatch.set_field_u16(62_501, 1).is_err());

    let mut tf_ascii_grow = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(4),
            max_cumulated_mem_alloc: Some(100),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        tf_ascii_grow.set_field(tag_ids::SUBIFD, TagValue::Shorts(vec![1, 2])),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));
    assert!(!tf_ascii_grow.has_field(tag_ids::SUBIFD));
    assert_eq!(tf_ascii_grow.tracker().used_bytes(), 0);

    // 2-strip RGB Contig 4x4 (rps=2) with only 1 StripOffset/StripByteCount entry -> strile_loc(1) Err.
    let short_off = data_offset_for_entries(false, 9);
    let short_entries = vec![
        (tag_ids::IMAGEWIDTH, 4u16, 1u64, SynVal::InlineU32(4)),
        (tag_ids::IMAGELENGTH, 4u16, 1u64, SynVal::InlineU32(4)),
        (
            tag_ids::BITSPERSAMPLE,
            3u16,
            3u64,
            SynVal::InlineOff(short_off),
        ),
        (
            tag_ids::COMPRESSION,
            3u16,
            1u64,
            SynVal::InlineU16(compression::NONE),
        ),
        (
            tag_ids::PHOTOMETRIC,
            3u16,
            1u64,
            SynVal::InlineU16(Photometric::Rgb as u16),
        ),
        (
            tag_ids::STRIPOFFSETS,
            4u16,
            1u64,
            SynVal::InlineOff(short_off + 6),
        ),
        (tag_ids::SAMPLESPERPIXEL, 3u16, 1u64, SynVal::InlineU16(3)),
        (tag_ids::ROWSPERSTRIP, 4u16, 1u64, SynVal::InlineU32(2)),
        (tag_ids::STRIPBYTECOUNTS, 4u16, 1u64, SynVal::InlineU32(24)),
    ];
    let mut short_blob = Vec::new();
    short_blob.extend_from_slice(&8u16.to_le_bytes());
    short_blob.extend_from_slice(&8u16.to_le_bytes());
    short_blob.extend_from_slice(&8u16.to_le_bytes());
    short_blob.extend_from_slice(&[0x55u8; 24]);
    let short_tiff_res = build_synthetic_tiff(false, short_entries, &short_blob).0;
    let mut tf_short = TiffFile::open(MemIo::from_vec(short_tiff_res), "r").unwrap();
    assert!(
        tf_short
            .read_rgba_strip(2, Orientation::BotLeft, true)
            .is_err()
    );
}

#[test]
fn stage5_set_field_and_rgba_tile_precheck_edge_branches() {
    // 1. `set_field_str` OOM + embedded-NUL validation failure rollback.
    let mut tf_str_oom = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(100),
            max_cumulated_mem_alloc: Some(12),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        tf_str_oom.set_field(tag_ids::IMAGEDESCRIPTION, "0123456789ABCDEF"),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    let mut tf_str_nul = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    assert!(
        tf_str_nul
            .set_field(tag_ids::IMAGEDESCRIPTION, "hello\0world")
            .is_err()
    );
    assert!(!tf_str_nul.has_field(tag_ids::IMAGEDESCRIPTION));

    // 3. `set_codec_option` failing `refresh_active_codec` with AllocationLimitExceeded (`active_codec == None`).
    let mut tf_jt_ref = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_jt_ref.set_field_u32(tag_ids::IMAGEWIDTH, 8).unwrap();
    tf_jt_ref.set_field_u32(tag_ids::IMAGELENGTH, 8).unwrap();
    tf_jt_ref.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_jt_ref
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_jt_ref
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_jt_ref
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    let jt_bytes = match tf_jt_ref.get_codec_option(tag_ids::JPEGTABLES) {
        Some(CodecOptionValue::Bytes(b)) if !b.is_empty() => b,
        _ => {
            tf_jt_ref.write_encoded_strip(0, &[42u8; 64]).unwrap();
            match tf_jt_ref.get_field(tag_ids::JPEGTABLES).as_deref() {
                Some(TagValue::Bytes(b) | TagValue::Undefined(b)) => b.clone(),
                other => panic!("unexpected JPEGTABLES: {other:?}"),
            }
        }
    };
    let tight_jt_cap = u64::try_from(jt_bytes.len() + 16).unwrap();
    let mut tf_no_codec = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions {
            max_single_mem_alloc: Some(tight_jt_cap),
            max_cumulated_mem_alloc: Some(tight_jt_cap),
            ..Default::default()
        },
    )
    .unwrap();
    libtiff_core::register_external_codecs_on_file(&mut tf_no_codec);
    tf_no_codec
        .set_field(tag_ids::JPEGTABLES, TagValue::Bytes(jt_bytes))
        .unwrap();
    tf_no_codec
        .set_field_u16(tag_ids::COMPRESSION, compression::JPEG)
        .unwrap();
    assert!(matches!(
        tf_no_codec.set_codec_option(tag_ids::JPEGQUALITY, CodecOptionValue::U32(85)),
        Err(TiffError::AllocationLimitExceeded { .. })
    ));

    // 4. `write_tile` OOB coordinates before `write_check`, plus `read_rgba_tile[_clipped]` precheck & `"w+"` flush.
    let mut tf_wt = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_wt.set_field_u32(tag_ids::IMAGEWIDTH, 16).unwrap();
    tf_wt.set_field_u32(tag_ids::IMAGELENGTH, 16).unwrap();
    tf_wt.set_field_u32(tag_ids::TILEWIDTH, 16).unwrap();
    tf_wt.set_field_u32(tag_ids::TILELENGTH, 16).unwrap();
    tf_wt.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_wt.set_field_u16(tag_ids::SAMPLESPERPIXEL, 1).unwrap();
    tf_wt
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_wt
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    assert!(tf_wt.write_tile(&[0u8; 256], 99, 0, 0, 0).is_err());

    let mut tf_w_seed = TiffFile::create(
        MemIo::new(),
        ContainerFormat::classic_le(),
        OpenOptions::default(),
    )
    .unwrap();
    tf_w_seed.set_field_u32(tag_ids::IMAGEWIDTH, 4).unwrap();
    tf_w_seed.set_field_u32(tag_ids::IMAGELENGTH, 2).unwrap();
    tf_w_seed.set_field_u16(tag_ids::BITSPERSAMPLE, 8).unwrap();
    tf_w_seed
        .set_field_u16(tag_ids::SAMPLESPERPIXEL, 1)
        .unwrap();
    tf_w_seed
        .set_field_u16(tag_ids::PHOTOMETRIC, Photometric::MinIsBlack as u16)
        .unwrap();
    tf_w_seed
        .set_field_u16(tag_ids::COMPRESSION, compression::NONE)
        .unwrap();
    tf_w_seed.set_field_u32(tag_ids::ROWSPERSTRIP, 2).unwrap();
    tf_w_seed.write_encoded_strip(0, &[0x11u8; 8]).unwrap();
    let seed_io = tf_w_seed.close().unwrap();

    let mut tf_wplus = TiffFile::open(seed_io, "r+").unwrap();
    tf_wplus.write_encoded_strip(0, &[0x55u8; 8]).unwrap();
    assert_eq!(
        tf_wplus
            .read_rgba_strip(0, Orientation::BotLeft, true)
            .unwrap()
            .pixels
            .len(),
        8
    );

    // Truncated NONE tiled TIFF -> `read_rgba_tile` & `read_rgba_tile_clipped` hit `compute_tile` precheck & OOB coords.
    let tile_off = data_offset_for_entries(false, 10);
    let tile_entries = vec![
        (tag_ids::IMAGEWIDTH, 4u16, 1u64, SynVal::InlineU32(16)),
        (tag_ids::IMAGELENGTH, 4u16, 1u64, SynVal::InlineU32(16)),
        (tag_ids::BITSPERSAMPLE, 3u16, 1u64, SynVal::InlineU16(8)),
        (
            tag_ids::COMPRESSION,
            3u16,
            1u64,
            SynVal::InlineU16(compression::NONE),
        ),
        (
            tag_ids::PHOTOMETRIC,
            3u16,
            1u64,
            SynVal::InlineU16(Photometric::MinIsBlack as u16),
        ),
        (tag_ids::SAMPLESPERPIXEL, 3u16, 1u64, SynVal::InlineU16(1)),
        (tag_ids::TILEWIDTH, 4u16, 1u64, SynVal::InlineU32(16)),
        (tag_ids::TILELENGTH, 4u16, 1u64, SynVal::InlineU32(16)),
        (
            tag_ids::TILEOFFSETS,
            4u16,
            1u64,
            SynVal::InlineOff(tile_off),
        ),
        (tag_ids::TILEBYTECOUNTS, 4u16, 1u64, SynVal::InlineU32(4)),
    ];
    let (trunc_tile_tiff, _) = build_synthetic_tiff(false, tile_entries, &[0x33u8; 4]);
    let mut tf_tt = TiffFile::open(MemIo::from_vec(trunc_tile_tiff), "r").unwrap();
    assert!(matches!(
        tf_tt.read_rgba_tile(0, 0, Orientation::BotLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert!(matches!(
        tf_tt.read_rgba_tile_clipped(0, 0, Orientation::BotLeft, true),
        Err(TiffError::CodecError(_))
    ));
    assert!(
        tf_tt
            .read_rgba_tile(99, 0, Orientation::BotLeft, true)
            .is_err()
    );
}
