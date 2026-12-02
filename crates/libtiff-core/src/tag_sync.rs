// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Bidirectional tag synchronization between [`crate::ifd::IfdFile`], [`TagStore`],
//! [`StrileLayout`], open-mode parsing, and active [`RasterCodec`] options.

use crate::common::{
    AllocReservation, AllocTracker, ByteOrder, FillOrder, HeaderKind, OpenOptions,
    OwnedAllocReservation, Photometric, PlanarConfig, PredictorKind, Result, SampleFormat,
    TiffDataType, TiffError, TiffIo, compression,
};
use crate::ifd::tree::IfdFileState;
use crate::ifd::{ContainerFormat, Ifd, IfdFile, StrileKind, tag as ifd_tag};
use crate::strile::{OpenModeInfo, StrileLayout};
use crate::tags::values::{repeat_tag_value_to_spp_fallible, tag_value_estimated_bytes};
use crate::tags::{
    FieldDomain, FieldInfo, FieldRegistry, PerSampleMode, Rational, SRational, TagStore, TagValue,
    parse_multi_ascii, parse_single_ascii, tag_ids,
};

use crate::codec_bridge::CodecOptionValue;

/// Parsed `TIFFOpen`-compatible open mode flags and stream format overrides.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RasterOpenMode {
    /// Original mode string passed to `open`.
    pub raw: String,
    /// Whether the handle permits writes or mutations (`'w'`, `'a'`, or `'+'`).
    pub is_write: bool,
    /// Whether opening truncates/creates a brand new stream (`'w'`).
    pub truncate_create: bool,
    /// Whether opening in append mode (`'a'`).
    pub append: bool,
    /// Explicit container variant override (`Some(true)` on `'8'`).
    pub bigtiff: Option<bool>,
    /// Explicit byte-order override (`'l'` = Little, `'b'` = Big).
    pub byte_order: Option<ByteOrder>,
    /// Host bit-fill order (`'L'` = `Lsb2Msb`, `'B'`/`'H'` or default = `Msb2Lsb`).
    pub host_fill_order: FillOrder,
    /// Whether automatic single-strip uncompressed `STRIPCHOP` is enabled.
    pub strip_chop: bool,
    /// Whether directory `0` should NOT be read automatically on open (`'h'`).
    pub no_header_read: bool,
    /// Whether strile load deferral was requested (`'D'`).
    pub defer_strile_load: bool,
    /// Whether `TiffIo::mapped_slice` zero-copy reads are disabled (`'m'`).
    pub disable_mmap: bool,
}

impl RasterOpenMode {
    /// Parses a `TIFFOpen` mode string (`"r"`, `"r+"`, `"w"`, `"w8l"`, `"rc"`, `"rD"`, `"rm"`, `"a"`, etc.)
    /// layered onto `opts`.
    pub fn parse(mode: &str, opts: &OpenOptions) -> Result<Self> {
        let Some(&first) = mode.as_bytes().first() else {
            return Err(TiffError::InvalidParameter(String::from(
                "open mode must not be empty",
            )));
        };
        let (truncate_create, append) = match first {
            b'r' => (false, false),
            b'w' => (true, false),
            b'a' => (false, true),
            other => {
                return Err(TiffError::InvalidParameter(format!(
                    "unsupported TIFF open mode prefix '{}'",
                    char::from(other)
                )));
            }
        };

        let strile_info = OpenModeInfo::parse(mode, opts);
        let mut parsed = Self {
            raw: mode.to_owned(),
            is_write: strile_info.is_write,
            truncate_create,
            append,
            bigtiff: None,
            byte_order: None,
            host_fill_order: FillOrder::Msb2Lsb,
            strip_chop: strile_info.strip_chop,
            no_header_read: false,
            defer_strile_load: strile_info.defer_strile_load,
            disable_mmap: false,
        };

        for ch in mode.bytes() {
            match ch {
                b'8' => parsed.bigtiff = Some(true),
                b'4' => parsed.bigtiff = Some(false),
                b'l' => parsed.byte_order = Some(ByteOrder::Little),
                b'b' => parsed.byte_order = Some(ByteOrder::Big),
                b'L' => parsed.host_fill_order = FillOrder::Lsb2Msb,
                b'B' | b'H' => parsed.host_fill_order = FillOrder::Msb2Lsb,
                b'h' => parsed.no_header_read = true,
                b'm' => parsed.disable_mmap = true,
                b'M' => parsed.disable_mmap = false,
                _ => {}
            }
        }
        Ok(parsed)
    }

    /// Constructs open mode flags directly for [`crate::raster_io::TiffFile::create`].
    #[must_use]
    pub fn for_create(bigtiff: bool, byte_order: ByteOrder, opts: &OpenOptions) -> Self {
        let strile_info = OpenModeInfo::parse("w", opts);
        Self {
            raw: if bigtiff { "w8" } else { "w" }.to_owned(),
            is_write: true,
            truncate_create: true,
            append: false,
            bigtiff: Some(bigtiff),
            byte_order: Some(byte_order),
            host_fill_order: FillOrder::Msb2Lsb,
            strip_chop: strile_info.strip_chop,
            no_header_read: false,
            defer_strile_load: strile_info.defer_strile_load,
            disable_mmap: false,
        }
    }

    /// Resolves the [`ContainerFormat`] to create when opening in `'w'` mode.
    #[must_use]
    pub fn resolve_create_format(&self) -> ContainerFormat {
        ContainerFormat {
            byte_order: self.byte_order.unwrap_or_else(ByteOrder::native),
            kind: if self.bigtiff == Some(true) {
                HeaderKind::BigTiff
            } else {
                HeaderKind::Classic
            },
        }
    }
}

/// Returns `true` for per-sample directory tags whose uniform multi-sample values
/// collapse to 1 element in [`PerSampleMode::Merged`] inside [`TagStore`].
#[must_use]
pub const fn is_per_sample_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::BITSPERSAMPLE
            | tag_ids::MINSAMPLEVALUE
            | tag_ids::MAXSAMPLEVALUE
            | tag_ids::SAMPLEFORMAT
            | tag_ids::SMINSAMPLEVALUE
            | tag_ids::SMAXSAMPLEVALUE
    )
}

/// Returns `true` for strip/tile offset & bytecount tags managed outside [`TagStore`].
#[must_use]
pub const fn is_strile_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::STRIPOFFSETS
            | tag_ids::STRIPBYTECOUNTS
            | tag_ids::TILEOFFSETS
            | tag_ids::TILEBYTECOUNTS
    )
}

fn is_multi_ascii_field(tag: u16, info: Option<&FieldInfo>) -> bool {
    u32::from(tag) == tag_ids::INKNAMES
        || matches!(
            info,
            Some(f) if matches!(f.data_type, TiffDataType::Ascii) && f.pass_count
        )
}

fn multi_ascii_estimated_bytes(bytes: &[u8]) -> u64 {
    let slice = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    if slice.is_empty() {
        return 0;
    }
    let mut segs = 1usize;
    for &b in slice {
        if b == 0 {
            segs = segs.saturating_add(1);
        }
    }
    let str_headers = (segs as u64).saturating_mul(size_of::<String>() as u64);
    (slice.len() as u64).saturating_add(str_headers)
}

/// Converts a raw [`crate::ifd::TagValue`] parsed from disk into a high-level [`crate::tags::TagValue`].
#[must_use]
pub fn ifd_value_to_tag_value(
    tag: u16,
    val: &crate::ifd::TagValue,
    info: Option<&FieldInfo>,
) -> TagValue {
    match val {
        crate::ifd::TagValue::Byte(v) => TagValue::Bytes(v.clone()),
        crate::ifd::TagValue::Ascii(bytes) => {
            if is_multi_ascii_field(tag, info) {
                TagValue::MultiAscii(parse_multi_ascii(bytes))
            } else {
                TagValue::Ascii(parse_single_ascii(bytes))
            }
        }
        crate::ifd::TagValue::Short(v) => TagValue::Shorts(v.clone()),
        crate::ifd::TagValue::Long(v) => TagValue::Longs(v.clone()),
        crate::ifd::TagValue::Rational(v) => {
            let mut out = Vec::with_capacity(v.len());
            for &(num, den) in v {
                out.push(Rational::new(num, den));
            }
            TagValue::Rationals(out)
        }
        crate::ifd::TagValue::SByte(v) => TagValue::SBytes(v.clone()),
        crate::ifd::TagValue::Undefined(v) => TagValue::Undefined(v.clone()),
        crate::ifd::TagValue::SShort(v) => TagValue::SShorts(v.clone()),
        crate::ifd::TagValue::SLong(v) => TagValue::SLongs(v.clone()),
        crate::ifd::TagValue::SRational(v) => {
            let mut out = Vec::with_capacity(v.len());
            for &(num, den) in v {
                out.push(SRational::new(num, den));
            }
            TagValue::SRationals(out)
        }
        crate::ifd::TagValue::Float(v) => TagValue::Floats(v.clone()),
        crate::ifd::TagValue::Double(v) => TagValue::Doubles(v.clone()),
        crate::ifd::TagValue::Ifd(v) => TagValue::Ifds(v.clone()),
        crate::ifd::TagValue::Long8(v) => TagValue::Long8s(v.clone()),
        crate::ifd::TagValue::SLong8(v) => TagValue::SLong8s(v.clone()),
        crate::ifd::TagValue::Ifd8(v) => TagValue::Ifd8s(v.clone()),
    }
}

fn collapse_slice<T: Copy>(vec: &mut Vec<T>, eq_fn: fn(&T, &T) -> bool) -> bool {
    if !slice_is_uniform(vec, eq_fn) {
        return false;
    }
    vec.truncate(1);
    true
}

fn widen_u32_vec(vals: &[u32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(vals.len());
    for &x in vals {
        out.push(u64::from(x));
    }
    out
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn f32_bits_eq(a: &f32, b: &f32) -> bool {
    a.to_bits() == b.to_bits()
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn f64_bits_eq(a: &f64, b: &f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// Collapses uniform multi-sample values inside `val` to length 1 when all elements match.
///
/// Returns `true` if uniform (compatible with [`PerSampleMode::Merged`]), or `false` if distinct
/// elements exist (requiring [`PerSampleMode::Multi`]).
pub fn collapse_uniform_per_sample(val: &mut TagValue) -> bool {
    match val {
        TagValue::Bytes(v) | TagValue::Undefined(v) => collapse_slice(v, u8::eq),
        TagValue::SBytes(v) => collapse_slice(v, i8::eq),
        TagValue::Shorts(v) => collapse_slice(v, u16::eq),
        TagValue::SShorts(v) => collapse_slice(v, i16::eq),
        TagValue::Longs(v) | TagValue::Ifds(v) => collapse_slice(v, u32::eq),
        TagValue::SLongs(v) => collapse_slice(v, i32::eq),
        TagValue::Long8s(v) | TagValue::Ifd8s(v) => collapse_slice(v, u64::eq),
        TagValue::SLong8s(v) => collapse_slice(v, i64::eq),
        TagValue::Floats(v) => collapse_slice(v, f32_bits_eq),
        TagValue::Doubles(v) => collapse_slice(v, f64_bits_eq),
        TagValue::Rationals(v) => collapse_slice(v, Rational::eq),
        TagValue::SRationals(v) => collapse_slice(v, SRational::eq),
        TagValue::Ascii(_) | TagValue::MultiAscii(_) => true,
    }
}

fn first_u32(val: &TagValue) -> Option<u32> {
    u32::try_from(val.first_u64()?).ok()
}

fn first_u16(val: &TagValue) -> Option<u16> {
    u16::try_from(val.first_u64()?).ok()
}

fn narrow_u32_slice(vals: &[u64], ctx: &'static str) -> Result<Vec<u32>> {
    for &v in vals {
        if u32::try_from(v).is_err() {
            return Err(TiffError::Overflow(ctx));
        }
    }
    let bytes = u64::try_from(vals.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(4);
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, vals.len(), bytes)?;
    for &v in vals {
        let Ok(v32) = u32::try_from(v) else {
            return Err(TiffError::Overflow(ctx));
        };
        out.push(v32);
    }
    Ok(out)
}

fn narrow_i32_slice(vals: &[i64], ctx: &'static str) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {
        let Ok(v32) = i32::try_from(v) else {
            return Err(TiffError::Overflow(ctx));
        };
        out.push(v32);
    }
    Ok(out)
}

fn is_ifd_pointer_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::SUBIFD | tag_ids::GLOBALPARAMETERSIFD | tag_ids::INTEROPERABILITYIFD
    )
}

fn is_long_pointer_tag(tag: u32) -> bool {
    matches!(tag, tag_ids::EXIFIFD | tag_ids::GPSIFD)
}

/// Converts a high-level [`crate::tags::TagValue`] into an on-disk [`crate::ifd::TagValue`],
/// expanding merged per-sample values when `spp > 1` and adapting 64-bit offsets for Classic TIFF.
pub fn tag_value_to_ifd_value(
    tag: u16,
    val: &TagValue,
    spp: u16,
    _persample: PerSampleMode,
    format: ContainerFormat,
) -> Result<crate::ifd::TagValue> {
    let tag_u32 = u32::from(tag);
    let expanded_storage;
    let effective = if is_per_sample_tag(tag_u32) && spp > 1 && val.element_count() == 1 {
        expanded_storage = repeat_tag_value_to_spp_fallible(val, usize::from(spp))?;
        &expanded_storage
    } else {
        val
    };

    if is_ifd_pointer_tag(tag_u32) || is_long_pointer_tag(tag_u32) {
        let offsets: Vec<u64> = match effective {
            TagValue::Ifds(v) | TagValue::Longs(v) => widen_u32_vec(v),
            TagValue::Ifd8s(v) | TagValue::Long8s(v) => v.clone(),
            _ => {
                return Err(TiffError::InvalidParameter(format!(
                    "IFD pointer tag {tag} requires offset integer array"
                )));
            }
        };
        return if is_long_pointer_tag(tag_u32) {
            if format.is_bigtiff() {
                Ok(crate::ifd::TagValue::Long8(offsets))
            } else {
                Ok(crate::ifd::TagValue::Long(narrow_u32_slice(
                    &offsets,
                    "Classic IFD pointer exceeds u32::MAX",
                )?))
            }
        } else if format.is_bigtiff() {
            Ok(crate::ifd::TagValue::Ifd8(offsets))
        } else {
            Ok(crate::ifd::TagValue::Ifd(narrow_u32_slice(
                &offsets,
                "Classic IFD pointer exceeds u32::MAX",
            )?))
        };
    }

    match effective {
        TagValue::Bytes(v) => Ok(crate::ifd::TagValue::Byte(v.clone())),
        TagValue::Ascii(s) => crate::ifd::TagValue::ascii(s),
        TagValue::MultiAscii(items) => crate::ifd::TagValue::ascii_multi_strings(items),
        TagValue::Shorts(v) => Ok(crate::ifd::TagValue::Short(v.clone())),
        TagValue::Longs(v) => Ok(crate::ifd::TagValue::Long(v.clone())),
        TagValue::Rationals(v) => {
            let mut out = Vec::with_capacity(v.len());
            for r in v {
                out.push((r.num, r.den));
            }
            Ok(crate::ifd::TagValue::Rational(out))
        }
        TagValue::SBytes(v) => Ok(crate::ifd::TagValue::SByte(v.clone())),
        TagValue::Undefined(v) => Ok(crate::ifd::TagValue::Undefined(v.clone())),
        TagValue::SShorts(v) => Ok(crate::ifd::TagValue::SShort(v.clone())),
        TagValue::SLongs(v) => Ok(crate::ifd::TagValue::SLong(v.clone())),
        TagValue::SRationals(v) => {
            let mut out = Vec::with_capacity(v.len());
            for r in v {
                out.push((r.num, r.den));
            }
            Ok(crate::ifd::TagValue::SRational(out))
        }
        TagValue::Floats(v) => Ok(crate::ifd::TagValue::Float(v.clone())),
        TagValue::Doubles(v) => Ok(crate::ifd::TagValue::Double(v.clone())),
        TagValue::Ifds(v) => {
            if format.is_bigtiff() {
                Ok(crate::ifd::TagValue::Ifd8(widen_u32_vec(v)))
            } else {
                Ok(crate::ifd::TagValue::Ifd(v.clone()))
            }
        }
        TagValue::Long8s(v) => {
            if format.is_bigtiff() {
                Ok(crate::ifd::TagValue::Long8(v.clone()))
            } else {
                Ok(crate::ifd::TagValue::Long(narrow_u32_slice(
                    v,
                    "Classic LONG exceeds u32::MAX",
                )?))
            }
        }
        TagValue::SLong8s(v) => {
            if format.is_bigtiff() {
                Ok(crate::ifd::TagValue::SLong8(v.clone()))
            } else {
                Ok(crate::ifd::TagValue::SLong(narrow_i32_slice(
                    v,
                    "Classic SLONG overflows i32",
                )?))
            }
        }
        TagValue::Ifd8s(v) => {
            if format.is_bigtiff() {
                Ok(crate::ifd::TagValue::Ifd8(v.clone()))
            } else {
                Ok(crate::ifd::TagValue::Ifd(narrow_u32_slice(
                    v,
                    "Classic IFD exceeds u32::MAX",
                )?))
            }
        }
    }
}

fn u64_to_i32_opt(u: u64) -> Option<CodecOptionValue> {
    i32::try_from(u).ok().map(CodecOptionValue::I32)
}

fn u64_to_u32_or_u64_opt(u: u64) -> CodecOptionValue {
    match u32::try_from(u) {
        Ok(u32_v) => CodecOptionValue::U32(u32_v),
        Err(_) => CodecOptionValue::U64(u),
    }
}

fn ycbcr_pair_from_u64s(h: u64, v_sub: u64) -> Option<CodecOptionValue> {
    let h8 = u8::try_from(h).ok()?;
    let v8 = u8::try_from(v_sub).ok()?;
    Some(CodecOptionValue::Bytes(vec![h8, v8]))
}

/// Parses a `TagValue` passed to `set_field` into a typed [`CodecOptionValue`].
#[must_use]
pub fn tag_value_to_codec_option(tag: u32, val: &TagValue) -> Option<CodecOptionValue> {
    match (tag, val) {
        (_, TagValue::Floats(v)) => v.first().copied().map(f64::from).map(CodecOptionValue::F64),
        (_, TagValue::Doubles(v)) => v.first().copied().map(CodecOptionValue::F64),
        (_, TagValue::Rationals(v)) => {
            let r = v.first()?;
            Some(CodecOptionValue::F64(r.to_f64_or_zero()))
        }
        (_, TagValue::SRationals(v)) => {
            let r = v.first()?;
            Some(CodecOptionValue::F64(r.to_f64_or_zero()))
        }
        (tag_ids::JPEGTABLES, TagValue::Bytes(v) | TagValue::Undefined(v)) => {
            Some(CodecOptionValue::Bytes(v.clone()))
        }
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(v)) if v.len() >= 2 => {
            ycbcr_pair_from_u64s(u64::from(v[0]), u64::from(v[1]))
        }
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Longs(v) | TagValue::Ifds(v)) if v.len() >= 2 => {
            ycbcr_pair_from_u64s(u64::from(v[0]), u64::from(v[1]))
        }
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Long8s(v) | TagValue::Ifd8s(v)) if v.len() >= 2 => {
            ycbcr_pair_from_u64s(v[0], v[1])
        }
        (tag_ids::YCBCRSUBSAMPLING, TagValue::Bytes(v) | TagValue::Undefined(v))
            if v.len() >= 2 =>
        {
            Some(CodecOptionValue::Bytes(vec![v[0], v[1]]))
        }
        (tag_ids::YCBCRSUBSAMPLING, _) => None,
        (tag_ids::LERC_PARAMETERS, TagValue::Longs(v)) if v.len() >= 2 => Some(
            CodecOptionValue::U64(u64::from(v[0]) | (u64::from(v[1]) << 32)),
        ),
        (tag_ids::LERC_PARAMETERS, TagValue::Shorts(v)) if v.len() >= 2 => Some(
            CodecOptionValue::U64(u64::from(v[0]) | (u64::from(v[1]) << 32)),
        ),
        (tag_ids::LERC_PARAMETERS, TagValue::Long8s(v)) if v.len() >= 2 => {
            let lo = u32::try_from(v[0]).ok()?;
            let hi = u32::try_from(v[1]).ok()?;
            Some(CodecOptionValue::U64(u64::from(lo) | (u64::from(hi) << 32)))
        }
        (_, TagValue::Bytes(v) | TagValue::Undefined(v)) if v.len() > 1 => {
            Some(CodecOptionValue::Bytes(v.clone()))
        }
        (_, TagValue::SLongs(v)) => v.first().copied().map(CodecOptionValue::I32),
        (_, TagValue::SShorts(v)) => v.first().copied().map(i32::from).map(CodecOptionValue::I32),
        (_, TagValue::SBytes(v)) => v.first().copied().map(i32::from).map(CodecOptionValue::I32),
        (_, TagValue::SLong8s(v)) => {
            let x = *v.first()?;
            i32::try_from(x).ok().map(CodecOptionValue::I32)
        }
        (
            tag_ids::PIXARLOGQUALITY
            | tag_ids::PIXARLOGDATAFMT
            | tag_ids::SGILOGDATAFMT
            | tag_ids::SGILOGENCODE
            | tag_ids::ZIPQUALITY
            | tag_ids::ZSTD_LEVEL,
            _,
        ) => val.first_u64().and_then(u64_to_i32_opt),
        _ => val.first_u64().map(u64_to_u32_or_u64_opt),
    }
}

/// Converts a [`CodecOptionValue`] queried from an active codec back into a [`TagValue`].
#[must_use]
pub fn codec_option_to_tag_value(tag: u32, opt: &CodecOptionValue) -> Option<TagValue> {
    match opt {
        CodecOptionValue::U32(v) => Some(TagValue::Longs(vec![*v])),
        CodecOptionValue::I32(v) => {
            if matches!(tag, tag_ids::SGILOGDATAFMT | tag_ids::PIXARLOGDATAFMT)
                && let Ok(u) = u16::try_from(*v)
            {
                Some(TagValue::Shorts(vec![u]))
            } else {
                Some(TagValue::SLongs(vec![*v]))
            }
        }
        CodecOptionValue::U64(v) => Some(TagValue::Long8s(vec![*v])),
        CodecOptionValue::F64(v) => Some(TagValue::Doubles(vec![*v])),
        CodecOptionValue::Bytes(v) => {
            if tag == tag_ids::LERC_PARAMETERS && v.len() >= 8 {
                let lo = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                let hi = u32::from_le_bytes([v[4], v[5], v[6], v[7]]);
                Some(TagValue::Longs(vec![lo, hi]))
            } else {
                Some(TagValue::Undefined(v.clone()))
            }
        }
        CodecOptionValue::FaxFillFunc(_) => None,
    }
}

/// Snapshot of parsed directory state produced by [`load_ifd_into_state`].
#[derive(Debug)]
pub struct LoadedIfdState {
    /// Populated directory tag store.
    pub store: TagStore,
    /// Computed strip/tile layout and arrays.
    pub layout: StrileLayout,
    /// Parsed `FillOrder`.
    pub fill_order: FillOrder,
    /// Parsed `SampleFormat`.
    pub sample_format: SampleFormat,
    /// Parsed `Predictor`.
    pub predictor: PredictorKind,
    /// Whether `STRIPCHOP` split a single uncompressed strip on read.
    pub strip_chop_applied: bool,
    /// Persistent budget reservation covering non-inline tag payloads held in `store`.
    pub tags_payload_res: OwnedAllocReservation,
    /// Whether single-strip Contig OJPEG relies on `JPEGInterchangeFormat` without on-disk `StripOffsets`.
    pub ojpeg_jif_only: bool,
}

fn slice_is_uniform<T: Copy>(slice: &[T], eq_fn: fn(&T, &T) -> bool) -> bool {
    if slice.len() <= 1 {
        return true;
    }
    let first = slice[0];
    for item in &slice[1..] {
        if !eq_fn(&first, item) {
            return false;
        }
    }
    true
}

fn is_uniform_tag_value(val: &TagValue) -> bool {
    match val {
        TagValue::Bytes(v) | TagValue::Undefined(v) => slice_is_uniform(v, u8::eq),
        TagValue::SBytes(v) => slice_is_uniform(v, i8::eq),
        TagValue::Shorts(v) => slice_is_uniform(v, u16::eq),
        TagValue::SShorts(v) => slice_is_uniform(v, i16::eq),
        TagValue::Longs(v) | TagValue::Ifds(v) => slice_is_uniform(v, u32::eq),
        TagValue::SLongs(v) => slice_is_uniform(v, i32::eq),
        TagValue::Long8s(v) | TagValue::Ifd8s(v) => slice_is_uniform(v, u64::eq),
        TagValue::SLong8s(v) => slice_is_uniform(v, i64::eq),
        TagValue::Floats(v) => slice_is_uniform(v, f32_bits_eq),
        TagValue::Doubles(v) => slice_is_uniform(v, f64_bits_eq),
        TagValue::Rationals(v) => slice_is_uniform(v, Rational::eq),
        TagValue::SRationals(v) => slice_is_uniform(v, SRational::eq),
        TagValue::Ascii(_) | TagValue::MultiAscii(_) => true,
    }
}

const fn is_critical_raster_tag(tag: u32) -> bool {
    matches!(
        tag,
        tag_ids::IMAGEWIDTH
            | tag_ids::IMAGELENGTH
            | tag_ids::IMAGEDEPTH
            | tag_ids::TILEWIDTH
            | tag_ids::TILELENGTH
            | tag_ids::TILEDEPTH
            | tag_ids::ROWSPERSTRIP
            | tag_ids::SAMPLESPERPIXEL
            | tag_ids::BITSPERSAMPLE
            | tag_ids::COMPRESSION
            | tag_ids::PHOTOMETRIC
            | tag_ids::PLANARCONFIG
            | tag_ids::FILLORDER
            | tag_ids::SAMPLEFORMAT
            | tag_ids::PREDICTOR
    )
}

fn try_reserve_vec_budgeted<T>(vec: &mut Vec<T>, len: usize, bytes: u64) -> Result<()> {
    if vec.try_reserve_exact(len).is_err() {
        return Err(TiffError::AllocationLimitExceeded {
            requested: bytes,
            limit: bytes,
        });
    }
    Ok(())
}

fn is_uniform_ifd_value(val: &crate::ifd::TagValue) -> bool {
    match val {
        crate::ifd::TagValue::Byte(v)
        | crate::ifd::TagValue::Ascii(v)
        | crate::ifd::TagValue::Undefined(v) => slice_is_uniform(v, u8::eq),
        crate::ifd::TagValue::SByte(v) => slice_is_uniform(v, i8::eq),
        crate::ifd::TagValue::Short(v) => slice_is_uniform(v, u16::eq),
        crate::ifd::TagValue::SShort(v) => slice_is_uniform(v, i16::eq),
        crate::ifd::TagValue::Long(v) | crate::ifd::TagValue::Ifd(v) => {
            slice_is_uniform(v, u32::eq)
        }
        crate::ifd::TagValue::SLong(v) => slice_is_uniform(v, i32::eq),
        crate::ifd::TagValue::Long8(v) | crate::ifd::TagValue::Ifd8(v) => {
            slice_is_uniform(v, u64::eq)
        }
        crate::ifd::TagValue::SLong8(v) => slice_is_uniform(v, i64::eq),
        crate::ifd::TagValue::Float(v) => slice_is_uniform(v, f32_bits_eq),
        crate::ifd::TagValue::Double(v) => slice_is_uniform(v, f64_bits_eq),
        crate::ifd::TagValue::Rational(v) => {
            v.len() <= 1 || v[1..].iter().all(|item| *item == v[0])
        }
        crate::ifd::TagValue::SRational(v) => {
            v.len() <= 1 || v[1..].iter().all(|item| *item == v[0])
        }
    }
}

fn ifd_value_estimated_bytes(val: &crate::ifd::TagValue) -> u64 {
    let elem = match val {
        crate::ifd::TagValue::Byte(_)
        | crate::ifd::TagValue::Ascii(_)
        | crate::ifd::TagValue::Undefined(_)
        | crate::ifd::TagValue::SByte(_) => 1u64,
        crate::ifd::TagValue::Short(_) | crate::ifd::TagValue::SShort(_) => 2,
        crate::ifd::TagValue::Long(_)
        | crate::ifd::TagValue::Ifd(_)
        | crate::ifd::TagValue::SLong(_)
        | crate::ifd::TagValue::Float(_) => 4,
        crate::ifd::TagValue::Rational(_)
        | crate::ifd::TagValue::SRational(_)
        | crate::ifd::TagValue::Double(_)
        | crate::ifd::TagValue::Long8(_)
        | crate::ifd::TagValue::SLong8(_)
        | crate::ifd::TagValue::Ifd8(_) => 8,
    };
    val.count().saturating_mul(elem)
}

fn ifd_value_estimated_bytes_for_field(
    tag: u16,
    val: &crate::ifd::TagValue,
    info: Option<&FieldInfo>,
) -> u64 {
    if let crate::ifd::TagValue::Ascii(bytes) = val
        && is_multi_ascii_field(tag, info)
    {
        return multi_ascii_estimated_bytes(bytes);
    }
    ifd_value_estimated_bytes(val)
}

enum TagIntSlice<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
}

struct TagIntCursor<'a> {
    slice: TagIntSlice<'a>,
    idx: usize,
}

fn signed_opt_to_u64(v: Option<i64>, tag: u16) -> Result<Option<u64>> {
    let Some(x) = v else {
        return Ok(None);
    };
    if x < 0 {
        Err(TiffError::InvalidTag(tag))
    } else {
        Ok(Some(x.cast_unsigned()))
    }
}

fn u64_opt_to_i64(v: Option<u64>, tag: u16) -> Result<Option<i64>> {
    let Some(x) = v else {
        return Ok(None);
    };
    match i64::try_from(x) {
        Ok(i) => Ok(Some(i)),
        Err(_) => Err(TiffError::InvalidTag(tag)),
    }
}

impl<'a> TagIntCursor<'a> {
    fn new(val: &'a TagValue, tag: u16) -> Result<Self> {
        let slice = match val {
            TagValue::Bytes(v) | TagValue::Undefined(v) => TagIntSlice::U8(v),
            TagValue::Shorts(v) => TagIntSlice::U16(v),
            TagValue::Longs(v) | TagValue::Ifds(v) => TagIntSlice::U32(v),
            TagValue::Long8s(v) | TagValue::Ifd8s(v) => TagIntSlice::U64(v),
            TagValue::SBytes(v) => TagIntSlice::I8(v),
            TagValue::SShorts(v) => TagIntSlice::I16(v),
            TagValue::SLongs(v) => TagIntSlice::I32(v),
            TagValue::SLong8s(v) => TagIntSlice::I64(v),
            _ => return Err(TiffError::InvalidTag(tag)),
        };
        Ok(Self { slice, idx: 0 })
    }

    fn next_u64(&mut self, tag: u16) -> Result<Option<u64>> {
        let i = self.idx;
        self.idx = i.saturating_add(1);
        match self.slice {
            TagIntSlice::U8(v) => Ok(v.get(i).copied().map(u64::from)),
            TagIntSlice::U16(v) => Ok(v.get(i).copied().map(u64::from)),
            TagIntSlice::U32(v) => Ok(v.get(i).copied().map(u64::from)),
            TagIntSlice::U64(v) => Ok(v.get(i).copied()),
            TagIntSlice::I8(v) => signed_opt_to_u64(v.get(i).copied().map(i64::from), tag),
            TagIntSlice::I16(v) => signed_opt_to_u64(v.get(i).copied().map(i64::from), tag),
            TagIntSlice::I32(v) => signed_opt_to_u64(v.get(i).copied().map(i64::from), tag),
            TagIntSlice::I64(v) => signed_opt_to_u64(v.get(i).copied(), tag),
        }
    }

    fn next_i64(&mut self, tag: u16) -> Result<Option<i64>> {
        let i = self.idx;
        self.idx = i.saturating_add(1);
        match self.slice {
            TagIntSlice::U8(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::U16(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::U32(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::U64(v) => u64_opt_to_i64(v.get(i).copied(), tag),
            TagIntSlice::I8(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::I16(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::I32(v) => Ok(v.get(i).copied().map(i64::from)),
            TagIntSlice::I64(v) => Ok(v.get(i).copied()),
        }
    }
}

fn coerce_unsigned_budgeted<D>(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
    conv: fn(u64) -> Option<D>,
) -> Result<Vec<D>> {
    let mut cur = TagIntCursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(u) = cur.next_u64(tag)? {
        let Some(converted) = conv(u) else {
            return Err(TiffError::InvalidTag(tag));
        };
        out.push(converted);
    }
    Ok(out)
}

fn coerce_to_u64_budgeted(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
) -> Result<Vec<u64>> {
    let mut cur = TagIntCursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(u) = cur.next_u64(tag)? {
        out.push(u);
    }
    Ok(out)
}

fn coerce_signed_budgeted<D>(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
    conv: fn(i64) -> Option<D>,
) -> Result<Vec<D>> {
    let mut cur = TagIntCursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(i) = cur.next_i64(tag)? {
        let Some(converted) = conv(i) else {
            return Err(TiffError::InvalidTag(tag));
        };
        out.push(converted);
    }
    Ok(out)
}

fn coerce_to_i64_budgeted(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
) -> Result<Vec<i64>> {
    let mut cur = TagIntCursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(i) = cur.next_i64(tag)? {
        out.push(i);
    }
    Ok(out)
}

enum TagFloatSlice<'a> {
    U8(&'a [u8]),
    I8(&'a [i8]),
    U16(&'a [u16]),
    I16(&'a [i16]),
    U32(&'a [u32]),
    I32(&'a [i32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
    Rat(&'a [Rational]),
    SRat(&'a [SRational]),
    U64(&'a [u64]),
    I64(&'a [i64]),
}

struct TagF64Cursor<'a> {
    slice: TagFloatSlice<'a>,
    idx: usize,
}

#[allow(clippy::cast_precision_loss)]
fn u64_to_f64(x: u64) -> f64 {
    x as f64
}

#[allow(clippy::cast_precision_loss)]
fn i64_to_f64(x: i64) -> f64 {
    x as f64
}

impl<'a> TagF64Cursor<'a> {
    fn new(val: &'a TagValue, tag: u16) -> Result<Self> {
        let slice = match val {
            TagValue::Bytes(v) => TagFloatSlice::U8(v),
            TagValue::SBytes(v) => TagFloatSlice::I8(v),
            TagValue::Shorts(v) => TagFloatSlice::U16(v),
            TagValue::SShorts(v) => TagFloatSlice::I16(v),
            TagValue::Longs(v) | TagValue::Ifds(v) => TagFloatSlice::U32(v),
            TagValue::SLongs(v) => TagFloatSlice::I32(v),
            TagValue::Floats(v) => TagFloatSlice::F32(v),
            TagValue::Doubles(v) => TagFloatSlice::F64(v),
            TagValue::Rationals(v) => TagFloatSlice::Rat(v),
            TagValue::SRationals(v) => TagFloatSlice::SRat(v),
            TagValue::Long8s(v) | TagValue::Ifd8s(v) => TagFloatSlice::U64(v),
            TagValue::SLong8s(v) => TagFloatSlice::I64(v),
            _ => return Err(TiffError::InvalidTag(tag)),
        };
        Ok(Self { slice, idx: 0 })
    }

    fn next_f64(&mut self) -> Option<f64> {
        let i = self.idx;
        self.idx = i.saturating_add(1);
        match self.slice {
            TagFloatSlice::U8(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::I8(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::U16(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::I16(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::U32(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::I32(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::F32(v) => v.get(i).copied().map(f64::from),
            TagFloatSlice::F64(v) => v.get(i).copied(),
            TagFloatSlice::Rat(v) => v.get(i).copied().map(Rational::to_f64_or_zero),
            TagFloatSlice::SRat(v) => v.get(i).copied().map(SRational::to_f64_or_zero),
            TagFloatSlice::U64(v) => v.get(i).copied().map(u64_to_f64),
            TagFloatSlice::I64(v) => v.get(i).copied().map(i64_to_f64),
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn coerce_f32_budgeted(val: &TagValue, count: usize, est_bytes: u64, tag: u16) -> Result<Vec<f32>> {
    let mut cur = TagF64Cursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(f) = cur.next_f64() {
        out.push(f as f32);
    }
    Ok(out)
}

fn coerce_f64_budgeted(val: &TagValue, count: usize, est_bytes: u64, tag: u16) -> Result<Vec<f64>> {
    let mut cur = TagF64Cursor::new(val, tag)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    while let Some(f) = cur.next_f64() {
        out.push(f);
    }
    Ok(out)
}

fn coerce_rational_budgeted(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
) -> Result<TagValue> {
    if let TagValue::Rationals(v) = val {
        return Ok(TagValue::Rationals(v.clone()));
    }
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    match val {
        TagValue::SRationals(v) => {
            for r in v {
                let item = if r.num >= 0 && r.den >= 0 {
                    Rational::new(r.num.cast_unsigned(), r.den.cast_unsigned())
                } else {
                    let Ok(f) = r.to_f64() else {
                        return Err(TiffError::InvalidTag(tag));
                    };
                    let Ok(rat) = Rational::from_f64(f) else {
                        return Err(TiffError::InvalidTag(tag));
                    };
                    rat
                };
                out.push(item);
            }
        }
        TagValue::Floats(v) => {
            for &f in v {
                let Ok(rat) = Rational::from_f64(f64::from(f)) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(rat);
            }
        }
        TagValue::Doubles(v) => {
            for &d in v {
                let Ok(rat) = Rational::from_f64(d) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(rat);
            }
        }
        TagValue::Undefined(_) => return Err(TiffError::InvalidTag(tag)),
        _ => {
            let mut cur = TagIntCursor::new(val, tag)?;
            while let Some(u) = cur.next_u64(tag)? {
                let Ok(n) = u32::try_from(u) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(Rational::new(n, 1));
            }
        }
    }
    Ok(TagValue::Rationals(out))
}

fn coerce_srational_budgeted(
    val: &TagValue,
    count: usize,
    est_bytes: u64,
    tag: u16,
) -> Result<TagValue> {
    if let TagValue::SRationals(v) = val {
        return Ok(TagValue::SRationals(v.clone()));
    }
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, count, est_bytes)?;
    match val {
        TagValue::Rationals(v) => {
            for r in v {
                let item = if let (Ok(n), Ok(d)) = (i32::try_from(r.num), i32::try_from(r.den)) {
                    SRational::new(n, d)
                } else {
                    let Ok(f) = r.to_f64() else {
                        return Err(TiffError::InvalidTag(tag));
                    };
                    let Ok(rat) = SRational::from_f64(f) else {
                        return Err(TiffError::InvalidTag(tag));
                    };
                    rat
                };
                out.push(item);
            }
        }
        TagValue::Floats(v) => {
            for &f in v {
                let Ok(rat) = SRational::from_f64(f64::from(f)) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(rat);
            }
        }
        TagValue::Doubles(v) => {
            for &d in v {
                let Ok(rat) = SRational::from_f64(d) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(rat);
            }
        }
        TagValue::Undefined(_) => return Err(TiffError::InvalidTag(tag)),
        _ => {
            let mut cur = TagIntCursor::new(val, tag)?;
            while let Some(i) = cur.next_i64(tag)? {
                let Ok(n) = i32::try_from(i) else {
                    return Err(TiffError::InvalidTag(tag));
                };
                out.push(SRational::new(n, 1));
            }
        }
    }
    Ok(TagValue::SRationals(out))
}

fn u64_to_u8_opt(x: u64) -> Option<u8> {
    u8::try_from(x).ok()
}

fn u64_to_u16_opt(x: u64) -> Option<u16> {
    u16::try_from(x).ok()
}

fn u64_to_u32_opt(x: u64) -> Option<u32> {
    u32::try_from(x).ok()
}

fn i64_to_i8_opt(x: i64) -> Option<i8> {
    i8::try_from(x).ok()
}

fn i64_to_i16_opt(x: i64) -> Option<i16> {
    i16::try_from(x).ok()
}

fn i64_to_i32_opt(x: i64) -> Option<i32> {
    i32::try_from(x).ok()
}

fn coerce_tag_value_for_field_budgeted<'a>(
    tag: u16,
    val: TagValue,
    info: Option<&FieldInfo>,
    tracker: &'a AllocTracker,
) -> Result<(TagValue, Option<AllocReservation<'a>>)> {
    let Some(field) = info else {
        return Ok((val, None));
    };
    if field.data_type == TiffDataType::NoType || val.data_type() == field.data_type {
        return Ok((val, None));
    }
    let count = val.element_count();
    let target_elem_bytes = u64::from(field.data_type.byte_width()).max(1);
    let est_bytes = match (field.data_type, &val) {
        (TiffDataType::Ascii, TagValue::Bytes(v) | TagValue::Undefined(v))
            if is_multi_ascii_field(tag, Some(field)) =>
        {
            multi_ascii_estimated_bytes(v)
        }
        _ => (count as u64).saturating_mul(target_elem_bytes),
    };
    let res = tracker.try_alloc(est_bytes)?;

    let coerced = match field.data_type {
        TiffDataType::Byte => match val {
            TagValue::Undefined(v) => TagValue::Bytes(v),
            other => TagValue::Bytes(coerce_unsigned_budgeted(
                &other,
                count,
                est_bytes,
                tag,
                u64_to_u8_opt,
            )?),
        },
        TiffDataType::Undefined | TiffDataType::NoType => match val {
            TagValue::Bytes(v) => TagValue::Undefined(v),
            other => other,
        },
        TiffDataType::Ascii => match val {
            TagValue::Bytes(v) | TagValue::Undefined(v) => {
                if is_multi_ascii_field(tag, Some(field)) {
                    TagValue::MultiAscii(parse_multi_ascii(&v))
                } else {
                    TagValue::Ascii(parse_single_ascii(&v))
                }
            }
            other => other,
        },
        TiffDataType::Short => TagValue::Shorts(coerce_unsigned_budgeted(
            &val,
            count,
            est_bytes,
            tag,
            u64_to_u16_opt,
        )?),
        TiffDataType::Long => match val {
            TagValue::Ifds(v) => TagValue::Longs(v),
            other => TagValue::Longs(coerce_unsigned_budgeted(
                &other,
                count,
                est_bytes,
                tag,
                u64_to_u32_opt,
            )?),
        },
        TiffDataType::Ifd => match val {
            TagValue::Longs(v) => TagValue::Ifds(v),
            other => TagValue::Ifds(coerce_unsigned_budgeted(
                &other,
                count,
                est_bytes,
                tag,
                u64_to_u32_opt,
            )?),
        },
        TiffDataType::Long8 => match val {
            TagValue::Ifd8s(v) => TagValue::Long8s(v),
            other => TagValue::Long8s(coerce_to_u64_budgeted(&other, count, est_bytes, tag)?),
        },
        TiffDataType::Ifd8 => match val {
            TagValue::Long8s(v) => TagValue::Ifd8s(v),
            other => TagValue::Ifd8s(coerce_to_u64_budgeted(&other, count, est_bytes, tag)?),
        },
        TiffDataType::SByte => TagValue::SBytes(coerce_signed_budgeted(
            &val,
            count,
            est_bytes,
            tag,
            i64_to_i8_opt,
        )?),
        TiffDataType::SShort => TagValue::SShorts(coerce_signed_budgeted(
            &val,
            count,
            est_bytes,
            tag,
            i64_to_i16_opt,
        )?),
        TiffDataType::SLong => TagValue::SLongs(coerce_signed_budgeted(
            &val,
            count,
            est_bytes,
            tag,
            i64_to_i32_opt,
        )?),
        TiffDataType::SLong8 => {
            TagValue::SLong8s(coerce_to_i64_budgeted(&val, count, est_bytes, tag)?)
        }
        TiffDataType::Rational => coerce_rational_budgeted(&val, count, est_bytes, tag)?,
        TiffDataType::SRational => coerce_srational_budgeted(&val, count, est_bytes, tag)?,
        TiffDataType::Float => TagValue::Floats(coerce_f32_budgeted(&val, count, est_bytes, tag)?),
        TiffDataType::Double => {
            TagValue::Doubles(coerce_f64_budgeted(&val, count, est_bytes, tag)?)
        }
    };
    Ok((coerced, Some(res)))
}

const MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES: u64 = 1 << 20;
const MAX_TOLERATED_MISMATCHED_STRILES: u32 = 1_000_000;

fn validate_strile_offset_count(
    layout: &StrileLayout,
    has_tiles: bool,
    actual_count: u64,
) -> Result<(u32, u32)> {
    let per_plane = if has_tiles {
        layout.tiles_per_plane()?
    } else {
        layout.strips_per_plane()?
    };
    if per_plane == 0 {
        return Err(TiffError::InvalidDimensions(String::from(
            "strile plane count must be positive",
        )));
    }
    let expected_striles = match layout.planar_config {
        PlanarConfig::Contig => per_plane,
        PlanarConfig::Separate => per_plane
            .checked_mul(u32::from(layout.samples_per_pixel))
            .ok_or(TiffError::Overflow("strile count"))?,
    };
    if expected_striles > MAX_TOLERATED_MISMATCHED_STRILES
        && actual_count < u64::from(expected_striles)
    {
        let tag_name = if has_tiles {
            "TileOffsets"
        } else {
            "StripOffsets"
        };
        return Err(TiffError::InvalidDimensions(format!(
            "incorrect count for \"{tag_name}\": expected {expected_striles}, got {actual_count}"
        )));
    }
    Ok((expected_striles, per_plane))
}

#[allow(clippy::too_many_arguments)]
fn validate_and_load_strile_arrays(
    layout: &mut StrileLayout,
    domain: FieldDomain,
    mode: &RasterOpenMode,
    stream_len: u64,
    has_tiles: bool,
    offsets: Vec<u64>,
    bcs: Option<Vec<u64>>,
    store: &mut TagStore,
    registry: &mut FieldRegistry,
    tracker: &AllocTracker,
) -> Result<bool> {
    if offsets.is_empty() {
        return Err(TiffError::InvalidDimensions(String::from(
            "strile offset array must not be empty",
        )));
    }
    let offsets_count = u64::try_from(offsets.len()).unwrap_or(u64::MAX);
    let (_expected_striles, per_plane) =
        validate_strile_offset_count(layout, has_tiles, offsets_count)?;
    if domain == FieldDomain::Main
        && layout.image_width > 0
        && layout.image_length > 0
        && !has_tiles
        && layout.scanline_size64()? == 0
    {
        return Err(TiffError::InvalidDimensions(String::from(
            "scanline byte size must be positive",
        )));
    }

    let mut counts = if let Some(c) = bcs {
        c
    } else {
        let count_bytes = (offsets.len() as u64).saturating_mul(8);
        let _count_res = tracker.try_alloc(count_bytes)?;
        let mut synthesized = Vec::new();
        try_reserve_vec_budgeted(&mut synthesized, offsets.len(), count_bytes)?;
        if !has_tiles && layout.compression == compression::NONE {
            if offsets.len() == 1 {
                let expected = layout.expected_strip_size64(0).unwrap_or(0);
                if offsets[0] != 0
                    && offsets[0].saturating_add(expected) > stream_len
                    && expected > MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES
                {
                    return Err(TiffError::InvalidDimensions(format!(
                        "synthesized StripByteCounts[0] ({expected} bytes) exceeds stream length {stream_len}"
                    )));
                }
                synthesized.push(expected);
            } else {
                for (i, &off) in offsets.iter().enumerate() {
                    if off == 0 {
                        synthesized.push(0);
                    } else {
                        let idx = u32::try_from(i).unwrap_or(u32::MAX);
                        let expected = layout.expected_strip_size64(idx).unwrap_or(0);
                        if off.saturating_add(expected) > stream_len
                            && expected > MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES
                        {
                            return Err(TiffError::InvalidDimensions(format!(
                                "synthesized StripByteCounts[{i}] ({expected} bytes) exceeds stream length {stream_len}"
                            )));
                        }
                        synthesized.push(expected);
                    }
                }
            }
        } else {
            synthesized.resize(offsets.len(), 0);
        }
        synthesized
    };

    if !has_tiles && offsets.len() == 1 && counts.len() == 1 {
        let off0 = offsets[0];
        if off0 != 0 {
            if layout.compression == compression::NONE {
                let expected = layout.expected_strip_size64(0).unwrap_or(0);
                let fits_or_small = off0.saturating_add(expected) <= stream_len
                    || expected <= MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES;
                if fits_or_small
                    && (counts[0] == 0
                        || (!mode.is_write && counts[0] < expected)
                        || (counts[0] > expected && off0.saturating_add(counts[0]) > stream_len))
                {
                    counts[0] = expected;
                }
            } else if counts[0] == 0 {
                counts[0] = stream_len.saturating_sub(off0);
            }
        }
    }

    let chop_off0 = offsets.first().copied().unwrap_or(0);
    layout.arrays.load(offsets, counts, per_plane)?;

    let mut strip_chop_applied = false;
    let allow_chop = !mode.truncate_create && !mode.append;
    if allow_chop && layout.can_strip_chop() {
        let avail = Some(stream_len.saturating_sub(chop_off0));
        strip_chop_applied =
            layout.chop_single_uncompressed_strip_with_tracker(avail, Some(tracker))?;
        if strip_chop_applied {
            store
                .set_field(
                    registry,
                    tag_ids::ROWSPERSTRIP,
                    TagValue::Longs(vec![layout.rows_per_strip]),
                )
                .expect("RowsPerStrip is always valid in fresh TagStore");
        }
    }
    Ok(strip_chop_applied)
}

fn read_u64_vec_budgeted<'a>(
    ifd_val: &crate::ifd::TagValue,
    tracker: &'a AllocTracker,
) -> Result<(Vec<u64>, AllocReservation<'a>)> {
    let len = usize::try_from(ifd_val.count()).map_err(|_| TiffError::Overflow("strile count"))?;
    let bytes = (len as u64).saturating_mul(8);
    let res = tracker.try_alloc(bytes)?;
    let mut out = Vec::new();
    try_reserve_vec_budgeted(&mut out, len, bytes)?;
    match ifd_val {
        crate::ifd::TagValue::Short(v) => out.extend(v.iter().map(|&x| u64::from(x))),
        crate::ifd::TagValue::Long(v) | crate::ifd::TagValue::Ifd(v) => {
            out.extend(v.iter().map(|&x| u64::from(x)));
        }
        crate::ifd::TagValue::Long8(v) | crate::ifd::TagValue::Ifd8(v) => out.extend_from_slice(v),
        _ => {
            return Err(TiffError::InvalidTag(ifd_tag::STRIP_OFFSETS));
        }
    }
    Ok((out, res))
}

const fn ifd_val_data_type(val: &crate::ifd::TagValue) -> TiffDataType {
    match val {
        crate::ifd::TagValue::Byte(_) => TiffDataType::Byte,
        crate::ifd::TagValue::Ascii(_) => TiffDataType::Ascii,
        crate::ifd::TagValue::Short(_) => TiffDataType::Short,
        crate::ifd::TagValue::Long(_) => TiffDataType::Long,
        crate::ifd::TagValue::Rational(_) => TiffDataType::Rational,
        crate::ifd::TagValue::SByte(_) => TiffDataType::SByte,
        crate::ifd::TagValue::Undefined(_) => TiffDataType::Undefined,
        crate::ifd::TagValue::SShort(_) => TiffDataType::SShort,
        crate::ifd::TagValue::SLong(_) => TiffDataType::SLong,
        crate::ifd::TagValue::SRational(_) => TiffDataType::SRational,
        crate::ifd::TagValue::Float(_) => TiffDataType::Float,
        crate::ifd::TagValue::Double(_) => TiffDataType::Double,
        crate::ifd::TagValue::Ifd(_) => TiffDataType::Ifd,
        crate::ifd::TagValue::Long8(_) => TiffDataType::Long8,
        crate::ifd::TagValue::SLong8(_) => TiffDataType::SLong8,
        crate::ifd::TagValue::Ifd8(_) => TiffDataType::Ifd8,
    }
}

pub(crate) fn tag_store_val_payload_bytes(val: &TagValue, inline_limit: u64) -> u64 {
    let bytes = tag_value_estimated_bytes(val);
    if bytes > inline_limit { bytes } else { 0 }
}

#[allow(clippy::too_many_arguments)]
fn load_one_ifd_tag<'a>(
    tag: u16,
    val: &crate::ifd::TagValue,
    domain: FieldDomain,
    has_multi_persample: bool,
    store: &mut TagStore,
    registry: &mut FieldRegistry,
    tracker: &'a AllocTracker,
    has_tracker_arc: bool,
    inline_limit: u64,
    live_reservations: &mut Vec<AllocReservation<'a>>,
    tags_payload_res: &mut OwnedAllocReservation,
) -> Result<()> {
    let tag_u32 = u32::from(tag);
    let is_critical = is_critical_raster_tag(tag_u32);
    if val.count() == 0 {
        if is_per_sample_tag(tag_u32)
            || matches!(
                tag_u32,
                tag_ids::IMAGEWIDTH
                    | tag_ids::IMAGELENGTH
                    | tag_ids::TILEWIDTH
                    | tag_ids::TILELENGTH
                    | tag_ids::COMPRESSION
                    | tag_ids::SAMPLESPERPIXEL
                    | tag_ids::ROWSPERSTRIP
                    | tag_ids::PLANARCONFIG
            )
        {
            return Err(TiffError::InvalidTag(tag));
        }
        return Ok(());
    }
    let info = registry.find_field_in(domain, tag_u32, None);
    let est_conv = ifd_value_estimated_bytes_for_field(tag, val, info);
    let direct_payload = has_tracker_arc
        && est_conv > inline_limit
        && info.is_none_or(|f| {
            f.data_type == TiffDataType::NoType || ifd_val_data_type(val) == f.data_type
        })
        && !matches!(val, crate::ifd::TagValue::Ascii(_))
        && !(domain == FieldDomain::Main && is_per_sample_tag(tag_u32));

    if direct_payload {
        tracker.check_single(est_conv)?;
        let prev_res = tags_payload_res.bytes();
        tags_payload_res.resize_aggregate(prev_res.saturating_add(est_conv))?;
        let tv = ifd_value_to_tag_value(tag, val, info);
        if let Err(err) = store.set_field_from_ifd(registry, tag_u32, tv) {
            let _ = tags_payload_res.resize_aggregate(prev_res);
            if is_critical {
                return Err(err);
            }
        }
        return Ok(());
    }

    let conv_res = tracker.try_alloc(est_conv)?;
    let conv = ifd_value_to_tag_value(tag, val, info);
    let (mut tv, coerced_res) = match coerce_tag_value_for_field_budgeted(tag, conv, info, tracker)
    {
        Ok(pair) => pair,
        Err(err) => {
            if is_critical {
                return Err(err);
            }
            return Ok(());
        }
    };
    let mut active_tag_res = if let Some(cr) = coerced_res {
        drop(conv_res);
        cr
    } else {
        conv_res
    };

    if domain == FieldDomain::Main && is_per_sample_tag(tag_u32) {
        if !has_multi_persample {
            let _ = collapse_uniform_per_sample(&mut tv);
        } else if tv.element_count() == 1 {
            let spp = store
                .get_field(tag_ids::SAMPLESPERPIXEL)
                .and_then(first_u16)
                .unwrap_or(1);
            if spp > 1 {
                let rep_bytes = tag_value_estimated_bytes(&tv).saturating_mul(u64::from(spp));
                let rep_res = tracker.try_alloc(rep_bytes)?;
                tv = repeat_tag_value_to_spp_fallible(&tv, usize::from(spp))?;
                drop(active_tag_res);
                active_tag_res = rep_res;
            }
        }
    }
    let tv_payload_bytes = if has_tracker_arc {
        tag_store_val_payload_bytes(&tv, inline_limit)
    } else {
        0
    };
    if let Err(err) = store.set_field_from_ifd(registry, tag_u32, tv) {
        if is_critical {
            return Err(err);
        }
        return Ok(());
    }
    if has_tracker_arc {
        drop(active_tag_res);
        if tv_payload_bytes > 0 {
            tracker.check_single(tv_payload_bytes)?;
            let next = tags_payload_res.bytes().saturating_add(tv_payload_bytes);
            tags_payload_res.resize_aggregate(next)?;
        }
    } else {
        live_reservations.push(active_tag_res);
    }
    Ok(())
}

/// Populates [`TagStore`], [`StrileLayout`], and raster decode attributes from a disk [`Ifd`].
pub fn load_ifd_into_state(
    ifd: &Ifd,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
    tracker: &AllocTracker,
) -> Result<LoadedIfdState> {
    load_ifd_into_state_opts(
        ifd, domain, open_opts, mode, stream_len, registry, tracker, true,
    )
}

/// Like [`load_ifd_into_state`], controlling whether mandatory raster dimensions and
/// strile arrays (`ImageWidth > 0`, `StripOffsets`/`TileOffsets`) are enforced on read.
#[allow(clippy::too_many_arguments)]
pub fn load_ifd_into_state_opts(
    ifd: &Ifd,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
    tracker: &AllocTracker,
    require_striles: bool,
) -> Result<LoadedIfdState> {
    load_ifd_into_state_inner(
        ifd,
        domain,
        open_opts,
        mode,
        stream_len,
        registry,
        tracker,
        None,
        4,
        require_striles,
        None,
    )
}

/// Like [`load_ifd_into_state`], accepting an [`IfdFile`] so deferred `'D'` mode can verify
/// on-disk strile tags via [`IfdFile::has_disk_entry`].
pub fn load_ifd_file_into_state<I: TiffIo>(
    ifd_file: &IfdFile<I>,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
) -> Result<LoadedIfdState> {
    load_ifd_file_state_into_state_opts(
        ifd_file.state(),
        domain,
        open_opts,
        mode,
        stream_len,
        registry,
        true,
    )
}

/// Like [`load_ifd_into_state_opts`], accepting an [`IfdFile`] so deferred `'D'` mode checks
/// [`IfdFile::has_disk_entry`] for `StripOffsets` / `TileOffsets`.
#[allow(clippy::too_many_arguments)]
pub fn load_ifd_file_into_state_opts<I: TiffIo>(
    ifd_file: &IfdFile<I>,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
    require_striles: bool,
) -> Result<LoadedIfdState> {
    load_ifd_file_state_into_state_opts(
        ifd_file.state(),
        domain,
        open_opts,
        mode,
        stream_len,
        registry,
        require_striles,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_ifd_file_state_into_state_opts(
    state: &IfdFileState,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
    require_striles: bool,
) -> Result<LoadedIfdState> {
    let Some(ifd) = state.current_ifd() else {
        return Err(TiffError::InvalidParameter(String::from(
            "no active directory",
        )));
    };
    let mut loaded = load_ifd_into_state_inner(
        ifd,
        domain,
        open_opts,
        mode,
        stream_len,
        registry,
        &state.tracker,
        Some(&state.tracker),
        state.format.inline_limit() as u64,
        require_striles,
        Some(&|tag| state.has_disk_entry(tag)),
    )?;
    loaded
        .layout
        .arrays
        .set_tracker_checked(std::sync::Arc::clone(&state.tracker))?;
    Ok(loaded)
}

#[allow(clippy::too_many_arguments)]
fn load_ifd_into_state_inner(
    ifd: &Ifd,
    domain: FieldDomain,
    open_opts: &OpenOptions,
    mode: &RasterOpenMode,
    stream_len: u64,
    registry: &mut FieldRegistry,
    tracker: &AllocTracker,
    tracker_arc: Option<&std::sync::Arc<AllocTracker>>,
    inline_limit: u64,
    require_striles: bool,
    has_disk_strile: Option<&dyn Fn(u16) -> bool>,
) -> Result<LoadedIfdState> {
    let mut store = TagStore::new(domain);
    let mut layout = StrileLayout {
        strip_chop: mode.strip_chop,
        ..StrileLayout::default()
    };
    let mut fill_order = FillOrder::Msb2Lsb;
    let mut sample_format = SampleFormat::Uint;
    let mut predictor = PredictorKind::None;
    let mut live_reservations: Vec<AllocReservation<'_>> = Vec::new();
    let has_tracker_arc = tracker_arc.is_some();
    let mut tags_payload_res = OwnedAllocReservation::zero(tracker_arc.map_or_else(
        || std::sync::Arc::new(AllocTracker::new(&OpenOptions::default())),
        std::sync::Arc::clone,
    ));

    let mut has_multi_persample = false;
    if domain == FieldDomain::Main {
        for (tag, val) in ifd.iter() {
            let tag_u32 = u32::from(tag);
            if is_per_sample_tag(tag_u32) && !is_uniform_ifd_value(val) {
                has_multi_persample = true;
                break;
            }
        }
        if has_multi_persample {
            store.set_persample_mode(PerSampleMode::Multi);
        }
    }

    if let Some(comp_val) = ifd.get(ifd_tag::COMPRESSION) {
        load_one_ifd_tag(
            ifd_tag::COMPRESSION,
            comp_val,
            domain,
            has_multi_persample,
            &mut store,
            registry,
            tracker,
            has_tracker_arc,
            inline_limit,
            &mut live_reservations,
            &mut tags_payload_res,
        )?;
    }
    if let Some(spp_val) = ifd.get(ifd_tag::SAMPLES_PER_PIXEL) {
        load_one_ifd_tag(
            ifd_tag::SAMPLES_PER_PIXEL,
            spp_val,
            domain,
            has_multi_persample,
            &mut store,
            registry,
            tracker,
            has_tracker_arc,
            inline_limit,
            &mut live_reservations,
            &mut tags_payload_res,
        )?;
    }

    for (tag, val) in ifd.iter() {
        let tag_u32 = u32::from(tag);
        if matches!(tag_u32, tag_ids::COMPRESSION | tag_ids::SAMPLESPERPIXEL)
            || is_strile_tag(tag_u32)
        {
            continue;
        }
        load_one_ifd_tag(
            tag,
            val,
            domain,
            has_multi_persample,
            &mut store,
            registry,
            tracker,
            has_tracker_arc,
            inline_limit,
            &mut live_reservations,
            &mut tags_payload_res,
        )?;
    }

    sync_layout_from_store(
        &store,
        &mut layout,
        &mut fill_order,
        &mut sample_format,
        &mut predictor,
    )?;

    let enforce_raster_tags = require_striles
        && domain == FieldDomain::Main
        && !mode.truncate_create
        && !(mode.is_write && ifd.is_empty());
    if enforce_raster_tags {
        if layout.image_width == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "ImageWidth must be positive",
            )));
        }
        if layout.image_length == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "ImageLength must be positive",
            )));
        }
    }

    let has_tiles = ifd.contains(ifd_tag::TILE_OFFSETS)
        || has_disk_strile.is_some_and(|check| check(ifd_tag::TILE_OFFSETS))
        || layout.is_tiled;
    let (off_tag, bc_tag) = if has_tiles {
        (ifd_tag::TILE_OFFSETS, ifd_tag::TILE_BYTE_COUNTS)
    } else {
        (ifd_tag::STRIP_OFFSETS, ifd_tag::STRIP_BYTE_COUNTS)
    };

    let _ = open_opts;
    let mut strip_chop_applied = false;
    let mut ojpeg_jif_only = false;
    if let Some(off_ifd_val) = ifd.get(off_tag) {
        if !matches!(
            off_ifd_val,
            crate::ifd::TagValue::Short(_)
                | crate::ifd::TagValue::Long(_)
                | crate::ifd::TagValue::Ifd(_)
                | crate::ifd::TagValue::Long8(_)
                | crate::ifd::TagValue::Ifd8(_)
        ) {
            return Err(TiffError::InvalidTag(off_tag));
        }
        let (offsets, off_res) = read_u64_vec_budgeted(off_ifd_val, tracker)?;
        let bcs_pair = match ifd.get(bc_tag) {
            Some(bc_ifd_val) => {
                if matches!(
                    bc_ifd_val,
                    crate::ifd::TagValue::Short(_)
                        | crate::ifd::TagValue::Long(_)
                        | crate::ifd::TagValue::Ifd(_)
                        | crate::ifd::TagValue::Long8(_)
                        | crate::ifd::TagValue::Ifd8(_)
                ) {
                    Some(read_u64_vec_budgeted(bc_ifd_val, tracker)?)
                } else {
                    None
                }
            }
            None => None,
        };
        let (bcs, bc_res) = match bcs_pair {
            Some((v, r)) => (Some(v), Some(r)),
            None => (None, None),
        };
        strip_chop_applied = validate_and_load_strile_arrays(
            &mut layout,
            domain,
            mode,
            stream_len,
            has_tiles,
            offsets,
            bcs,
            &mut store,
            registry,
            tracker,
        )?;
        drop(bc_res);
        drop(off_res);
    } else {
        let expected_nstrips = if has_tiles {
            0
        } else {
            layout.number_of_strips().unwrap_or(0)
        };
        let is_ojpeg_jif =
            layout.compression == compression::OJPEG && !has_tiles && expected_nstrips == 1;
        let has_disk_off = has_disk_strile.is_some_and(|check| check(off_tag));
        if is_ojpeg_jif && !has_disk_off {
            // Single-strip Contig OJPEG without StripOffsets is valid per C TIFFReadDirectory
            // (JPEGInterchangeFormat provides the JPEG payload). Populate a 1-entry (0, 0)
            // strile array without inserting StripOffsets into TagStore.
            let oj_res = tracker.try_alloc(16)?;
            layout.arrays.load(vec![0], vec![0], 1)?;
            drop(oj_res);
            ojpeg_jif_only = true;
        } else if mode.defer_strile_load {
            if !has_disk_off && has_disk_strile.is_some() && enforce_raster_tags {
                return Err(TiffError::InvalidDimensions(String::from(
                    "directory lacks StripOffsets or TileOffsets",
                )));
            }
            layout.arrays.defer()?;
        } else if enforce_raster_tags {
            return Err(TiffError::InvalidDimensions(String::from(
                "directory lacks StripOffsets or TileOffsets",
            )));
        }
    }

    Ok(LoadedIfdState {
        store,
        layout,
        fill_order,
        sample_format,
        predictor,
        strip_chop_applied,
        tags_payload_res,
        ojpeg_jif_only,
    })
}

/// Materializes deferred strile arrays (`'D'` open mode) from `ifd_file` into `layout`/`store`.
/// Returns `Ok(true)` if `STRIPCHOP` was applied during lazy materialization.
pub fn ensure_deferred_striles_loaded<I: TiffIo>(
    ifd_file: &IfdFile<I>,
    mode: &RasterOpenMode,
    store: &mut TagStore,
    registry: &mut FieldRegistry,
    layout: &mut StrileLayout,
) -> Result<bool> {
    ensure_deferred_striles_loaded_inner(ifd_file.io_and_state(), mode, store, registry, layout)
}

fn ensure_deferred_striles_loaded_inner(
    io_and_state: (&dyn TiffIo, &IfdFileState),
    mode: &RasterOpenMode,
    store: &mut TagStore,
    registry: &mut FieldRegistry,
    layout: &mut StrileLayout,
) -> Result<bool> {
    let (io, state) = io_and_state;
    if !layout.arrays.is_deferred() {
        return Ok(false);
    }
    let has_tiles = layout.is_tiled || state.has_disk_entry(ifd_tag::TILE_OFFSETS);
    let (off_tag, bc_tag) = if has_tiles {
        (ifd_tag::TILE_OFFSETS, ifd_tag::TILE_BYTE_COUNTS)
    } else {
        (ifd_tag::STRIP_OFFSETS, ifd_tag::STRIP_BYTE_COUNTS)
    };
    if let Some(disk_count) = state
        .active_written_ifd()
        .and_then(|w| w.entries.iter().find(|e| e.tag == off_tag))
        .map(|e| e.count)
    {
        let _ = validate_strile_offset_count(layout, has_tiles, disk_count)?;
    }
    let Some(offsets) = state.read_full_strile_tag_from_disk(io, off_tag)? else {
        return Err(TiffError::InvalidDimensions(String::from(
            "deferred strile offset array missing",
        )));
    };
    let off_bytes = u64::try_from(offsets.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(8);
    let off_guard = state.tracker.try_alloc(off_bytes)?;
    let bcs = state.read_full_strile_tag_from_disk(io, bc_tag)?;
    drop(off_guard);
    let stream_len = io.len()?;
    validate_and_load_strile_arrays(
        layout,
        store.domain(),
        mode,
        stream_len,
        has_tiles,
        offsets,
        bcs,
        store,
        registry,
        &state.tracker,
    )
}

/// Returns `(offset, byte_count)` for `strile_idx`, reading single entries directly from disk
/// when `layout.arrays` is still in [`crate::strile::StrileState::Deferred`].
pub fn read_strile_entry_or_deferred<I: TiffIo>(
    ifd_file: &IfdFile<I>,
    layout: &StrileLayout,
    strile_idx: u32,
) -> Result<(u64, u64)> {
    read_strile_entry_or_deferred_inner(ifd_file.io_and_state(), layout, strile_idx)
}

fn read_strile_entry_or_deferred_inner(
    io_and_state: (&dyn TiffIo, &IfdFileState),
    layout: &StrileLayout,
    strile_idx: u32,
) -> Result<(u64, u64)> {
    let (io, state) = io_and_state;
    if !layout.arrays.is_deferred() {
        return Ok((
            layout.arrays.strile_offset(strile_idx)?,
            layout.arrays.strile_bytecount(strile_idx)?,
        ));
    }
    let has_tiles = layout.is_tiled || state.has_disk_entry(ifd_tag::TILE_OFFSETS);
    let (off_tag, bc_tag) = if has_tiles {
        (ifd_tag::TILE_OFFSETS, ifd_tag::TILE_BYTE_COUNTS)
    } else {
        (ifd_tag::STRIP_OFFSETS, ifd_tag::STRIP_BYTE_COUNTS)
    };
    let total_striles = state
        .active_written_ifd()
        .and_then(|w| w.entries.iter().find(|e| e.tag == off_tag))
        .map_or(0, |e| e.count);
    if total_striles > 0 {
        let _ = validate_strile_offset_count(layout, has_tiles, total_striles)?;
    }
    let Some(offset) = state.read_single_strile_entry_from_disk(io, off_tag, strile_idx)? else {
        return Err(TiffError::OutOfBounds(format!(
            "strile offset {strile_idx} missing"
        )));
    };
    let mut byte_count = match state.read_single_strile_entry_from_disk(io, bc_tag, strile_idx)? {
        Some(bc) => bc,
        None => {
            if !has_tiles && layout.compression == compression::NONE {
                if offset == 0 {
                    0
                } else {
                    let exp = layout.expected_strip_size64(strile_idx).unwrap_or(0);
                    let stream_len = io.len()?;
                    if offset.saturating_add(exp) > stream_len
                        && exp > MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES
                    {
                        return Err(TiffError::InvalidDimensions(format!(
                            "synthesized StripByteCounts[{strile_idx}] ({exp} bytes) exceeds stream length {stream_len}"
                        )));
                    }
                    exp
                }
            } else {
                0
            }
        }
    };
    if !has_tiles && strile_idx == 0 && total_striles == 1 && offset != 0 && byte_count == 0 {
        byte_count = if layout.compression == compression::NONE {
            let exp = layout.expected_strip_size64(0).unwrap_or(0);
            let stream_len = io.len()?;
            if offset.saturating_add(exp) <= stream_len
                || exp <= MAX_SYNTHESIZED_TRUNCATED_STRILE_BYTES
            {
                exp
            } else {
                0
            }
        } else {
            let stream_len = io.len()?;
            stream_len.saturating_sub(offset)
        };
    }
    Ok((offset, byte_count))
}

fn required_u32_if_present(store: &TagStore, tag: u32, default: u32) -> Result<u32> {
    match store.get_field(tag) {
        Some(v) => first_u32(v).ok_or(TiffError::InvalidTag(
            u16::try_from(tag).unwrap_or(u16::MAX),
        )),
        None => Ok(default),
    }
}

fn required_u16_if_present(store: &TagStore, tag: u32, default: u16) -> Result<u16> {
    match store.get_field(tag) {
        Some(v) => first_u16(v).ok_or(TiffError::InvalidTag(
            u16::try_from(tag).unwrap_or(u16::MAX),
        )),
        None => Ok(default),
    }
}

fn tag_value_as_u16_pair(val: &TagValue) -> Option<[u16; 2]> {
    match val {
        TagValue::Shorts(v) if v.len() >= 2 => Some([v[0], v[1]]),
        TagValue::Bytes(v) | TagValue::Undefined(v) if v.len() >= 2 => {
            Some([u16::from(v[0]), u16::from(v[1])])
        }
        TagValue::Longs(v) | TagValue::Ifds(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        TagValue::Long8s(v) | TagValue::Ifd8s(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        TagValue::SBytes(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        TagValue::SShorts(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        TagValue::SLongs(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        TagValue::SLong8s(v) if v.len() >= 2 => {
            Some([u16::try_from(v[0]).ok()?, u16::try_from(v[1]).ok()?])
        }
        _ => None,
    }
}

/// Synchronizes [`StrileLayout`] and pixel interpretation fields from [`TagStore`].
pub fn sync_layout_from_store(
    store: &TagStore,
    layout: &mut StrileLayout,
    fill_order: &mut FillOrder,
    sample_format: &mut SampleFormat,
    predictor: &mut PredictorKind,
) -> Result<()> {
    layout.image_width = required_u32_if_present(store, tag_ids::IMAGEWIDTH, 0)?;
    layout.image_length = required_u32_if_present(store, tag_ids::IMAGELENGTH, 0)?;
    let depth = required_u32_if_present(store, tag_ids::IMAGEDEPTH, 1)?;
    layout.image_depth = if depth == 0 { 1 } else { depth };

    let tw = required_u32_if_present(store, tag_ids::TILEWIDTH, 0)?;
    let tl = required_u32_if_present(store, tag_ids::TILELENGTH, 0)?;
    if (tw > 0) != (tl > 0) {
        return Err(TiffError::InvalidDimensions(String::from(
            "TileWidth and TileLength must both be positive when tiled",
        )));
    }
    layout.tile_width = tw;
    layout.tile_length = tl;
    layout.is_tiled = tw > 0 && tl > 0;
    let td = required_u32_if_present(store, tag_ids::TILEDEPTH, 1)?;
    layout.tile_depth = if td == 0 { 1 } else { td };

    layout.rows_per_strip = required_u32_if_present(store, tag_ids::ROWSPERSTRIP, u32::MAX)?;
    if !layout.is_tiled && layout.rows_per_strip == 0 {
        return Err(TiffError::InvalidTag(278));
    }
    if let Some(bps_val) = store.get_field(tag_ids::BITSPERSAMPLE)
        && !is_uniform_tag_value(bps_val)
    {
        return Err(TiffError::InvalidTag(258));
    }
    if let Some(sf_val) = store.get_field(tag_ids::SAMPLEFORMAT)
        && !is_uniform_tag_value(sf_val)
    {
        return Err(TiffError::InvalidTag(339));
    }
    layout.samples_per_pixel = required_u16_if_present(store, tag_ids::SAMPLESPERPIXEL, 1)?;
    layout.bits_per_sample = required_u16_if_present(store, tag_ids::BITSPERSAMPLE, 1)?;
    layout.compression = required_u16_if_present(store, tag_ids::COMPRESSION, compression::NONE)?;

    layout.planar_config =
        PlanarConfig::from_u16(required_u16_if_present(store, tag_ids::PLANARCONFIG, 1)?)?;
    let photo_raw = required_u16_if_present(store, tag_ids::PHOTOMETRIC, 1)?;
    layout.photometric = Photometric::from_u16(photo_raw)?;

    if layout.photometric == Photometric::YCbCr
        && let Some(sub_val) = store.get_field(tag_ids::YCBCRSUBSAMPLING)
    {
        let pair = tag_value_as_u16_pair(sub_val).ok_or(TiffError::InvalidTag(530))?;
        layout.set_ycbcr_subsampling(pair[0], pair[1])?;
    } else {
        layout.ycbcr_subsampling = [2, 2];
    }

    *fill_order = FillOrder::from_u16(required_u16_if_present(store, tag_ids::FILLORDER, 1)?)?;
    *sample_format =
        SampleFormat::from_u16(required_u16_if_present(store, tag_ids::SAMPLEFORMAT, 1)?)?;
    let pred_raw = required_u16_if_present(store, tag_ids::PREDICTOR, 1)?;
    *predictor = PredictorKind::from_u16(pred_raw)?;

    Ok(())
}

/// Validates and applies one incoming tag update directly to [`StrileLayout`] and pixel attributes
/// before committing it to [`TagStore`].
pub fn validate_and_stage_layout_tag(
    tag: u32,
    val: &TagValue,
    layout: &mut StrileLayout,
    fill_order: &mut FillOrder,
    sample_format: &mut SampleFormat,
    predictor: &mut PredictorKind,
) -> Result<()> {
    match tag {
        tag_ids::IMAGEWIDTH => {
            let Some(w) = first_u32(val).filter(|&w| w > 0) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "ImageWidth must be positive u32",
                )));
            };
            layout.image_width = w;
        }
        tag_ids::IMAGELENGTH => {
            let Some(h) = first_u32(val).filter(|&h| h > 0) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "ImageLength must be positive u32",
                )));
            };
            layout.image_length = h;
        }
        tag_ids::IMAGEDEPTH => {
            let Some(d) = first_u32(val).filter(|&d| d > 0) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "ImageDepth must be positive u32",
                )));
            };
            layout.image_depth = d;
        }
        tag_ids::TILEWIDTH => {
            let Some(tw) = first_u32(val).filter(|&w| w > 0 && w.is_multiple_of(16)) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "TileWidth must be a positive multiple of 16",
                )));
            };
            layout.tile_width = tw;
            layout.is_tiled = true;
        }
        tag_ids::TILELENGTH => {
            let Some(tl) = first_u32(val).filter(|&h| h > 0 && h.is_multiple_of(16)) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "TileLength must be a positive multiple of 16",
                )));
            };
            layout.tile_length = tl;
            layout.is_tiled = true;
        }
        tag_ids::TILEDEPTH => {
            let Some(td) = first_u32(val).filter(|&d| d > 0) else {
                return Err(TiffError::InvalidDimensions(String::from(
                    "TileDepth must be positive u32",
                )));
            };
            layout.tile_depth = td;
        }
        tag_ids::ROWSPERSTRIP => {
            let rps = first_u32(val).ok_or(TiffError::InvalidTag(278))?;
            layout.set_rows_per_strip(rps)?;
        }
        tag_ids::SAMPLESPERPIXEL => {
            let spp = first_u16(val)
                .filter(|&s| s > 0)
                .ok_or(TiffError::InvalidTag(277))?;
            layout.samples_per_pixel = spp;
        }
        tag_ids::BITSPERSAMPLE => {
            if !is_uniform_tag_value(val) {
                return Err(TiffError::InvalidTag(258));
            }
            let bps = first_u16(val)
                .filter(|&b| b > 0)
                .ok_or(TiffError::InvalidTag(258))?;
            layout.bits_per_sample = bps;
        }
        tag_ids::COMPRESSION => {
            let scheme = first_u16(val).ok_or(TiffError::InvalidTag(259))?;
            layout.compression = scheme;
        }
        tag_ids::PHOTOMETRIC => {
            let p = first_u16(val).ok_or(TiffError::InvalidTag(262))?;
            layout.photometric = Photometric::from_u16(p)?;
        }
        tag_ids::PLANARCONFIG => {
            let raw = first_u16(val).ok_or(TiffError::InvalidTag(284))?;
            layout.planar_config = PlanarConfig::from_u16(raw)?;
        }
        tag_ids::FILLORDER => {
            let raw = first_u16(val).ok_or(TiffError::InvalidTag(266))?;
            *fill_order = FillOrder::from_u16(raw)?;
        }
        tag_ids::SAMPLEFORMAT => {
            if !is_uniform_tag_value(val) {
                return Err(TiffError::InvalidTag(339));
            }
            let raw = first_u16(val).ok_or(TiffError::InvalidTag(339))?;
            *sample_format = SampleFormat::from_u16(raw)?;
        }
        tag_ids::PREDICTOR => {
            let raw = first_u16(val).ok_or(TiffError::InvalidTag(317))?;
            *predictor = PredictorKind::from_u16(raw)?;
        }
        tag_ids::YCBCRSUBSAMPLING => {
            if val.element_count() != 2 {
                return Err(TiffError::InvalidTag(530));
            }
            let pair = tag_value_as_u16_pair(val).ok_or(TiffError::InvalidTag(530))?;
            layout.set_ycbcr_subsampling(pair[0], pair[1])?;
        }
        _ => {}
    }
    Ok(())
}

fn is_strile_ifd_tag_val(val: &crate::ifd::TagValue) -> bool {
    matches!(
        val,
        crate::ifd::TagValue::Short(_)
            | crate::ifd::TagValue::Long(_)
            | crate::ifd::TagValue::Ifd(_)
            | crate::ifd::TagValue::Long8(_)
            | crate::ifd::TagValue::Ifd8(_)
    )
}

fn ifd_has_strile_len(ifd: &Ifd, tag: u16, count: usize) -> bool {
    let Some(val) = ifd.get(tag) else {
        return false;
    };
    is_strile_ifd_tag_val(val) && val.count() == count as u64
}

fn collect_stale_ifd_keys(ifd: &Ifd, store: &TagStore) -> Vec<u16> {
    let mut stale = Vec::new();
    for (k, _) in ifd.iter() {
        let tag_u32 = u32::from(k);
        if !is_strile_tag(tag_u32) && !store.has_field(tag_u32) {
            stale.push(k);
        }
    }
    stale
}

fn write_strile_arrays_to_state(
    state: &mut IfdFileState,
    is_tiled: bool,
    offs: &[u64],
    bcs: &[u64],
) -> Result<()> {
    let _ = state
        .current_ifd()
        .ok_or_else(|| TiffError::InvalidParameter(String::from("no active directory")))?;
    let is_bigtiff = state.format.is_bigtiff();
    let elem_bytes = if is_bigtiff { 8u64 } else { 4u64 };
    let off_bytes = u64::try_from(offs.len())
        .ok()
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or(TiffError::Overflow("strile offset array byte size"))?;
    let bc_bytes = u64::try_from(bcs.len())
        .ok()
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or(TiffError::Overflow("strile bytecount array byte size"))?;
    let total_bytes = off_bytes
        .checked_add(bc_bytes)
        .ok_or(TiffError::Overflow("strile arrays total byte size"))?;

    if !is_bigtiff {
        for &v in offs {
            if u32::try_from(v).is_err() {
                return Err(TiffError::Overflow("Classic strile offset exceeds u32"));
            }
        }
        for &v in bcs {
            if u32::try_from(v).is_err() {
                return Err(TiffError::Overflow("Classic strile bytecount exceeds u32"));
            }
        }
    }

    state.tracker.check_single(off_bytes)?;
    state.tracker.check_single(bc_bytes)?;
    let new_res = state.tracker.try_alloc_owned_aggregate(total_bytes)?;

    let (off_val, bc_val) = if is_bigtiff {
        let mut offs64 = Vec::new();
        try_reserve_vec_budgeted(&mut offs64, offs.len(), off_bytes)?;
        offs64.extend_from_slice(offs);
        let mut bcs64 = Vec::new();
        try_reserve_vec_budgeted(&mut bcs64, bcs.len(), bc_bytes)?;
        bcs64.extend_from_slice(bcs);
        (
            crate::ifd::TagValue::Long8(offs64),
            crate::ifd::TagValue::Long8(bcs64),
        )
    } else {
        let offs32 = narrow_u32_slice(offs, "Classic strile offset exceeds u32")?;
        let bcs32 = narrow_u32_slice(bcs, "Classic strile bytecount exceeds u32")?;
        (
            crate::ifd::TagValue::Long(offs32),
            crate::ifd::TagValue::Long(bcs32),
        )
    };
    state.replace_strile_tags(is_tiled, off_val, bc_val, new_res)
}

/// Inserts zeroed or materialized strile offset/bytecount placeholder arrays directly into `ifd_file`'s
/// active directory when absent, enabling [`IfdFile::write_strile_payload`].
pub fn ensure_ifd_strile_arrays<I: TiffIo>(
    ifd_file: &mut IfdFile<I>,
    is_tiled: bool,
    count: usize,
) -> Result<()> {
    ensure_ifd_strile_arrays_inner(ifd_file.state_mut(), is_tiled, count)
}

fn populate_strile_u64(src: Option<&crate::ifd::TagValue>, dst: &mut Vec<u64>, count: usize) {
    if let Some(val) = src {
        match val {
            crate::ifd::TagValue::Short(v) => {
                dst.extend(v.iter().take(count).map(|&x| u64::from(x)));
            }
            crate::ifd::TagValue::Long(v) | crate::ifd::TagValue::Ifd(v) => {
                dst.extend(v.iter().take(count).map(|&x| u64::from(x)));
            }
            crate::ifd::TagValue::Long8(v) | crate::ifd::TagValue::Ifd8(v) => {
                dst.extend(v.iter().take(count).copied());
            }
            _ => {}
        }
    }
    if dst.len() < count {
        dst.resize(count, 0);
    }
}

fn populate_strile_u32(
    src: Option<&crate::ifd::TagValue>,
    dst: &mut Vec<u32>,
    count: usize,
    overflow_msg: &'static str,
) -> Result<()> {
    if let Some(val) = src {
        match val {
            crate::ifd::TagValue::Short(v) => {
                dst.extend(v.iter().take(count).map(|&x| u32::from(x)));
            }
            crate::ifd::TagValue::Long(v) | crate::ifd::TagValue::Ifd(v) => {
                dst.extend(v.iter().take(count).copied());
            }
            crate::ifd::TagValue::Long8(v) | crate::ifd::TagValue::Ifd8(v) => {
                for &x in v.iter().take(count) {
                    let v32 = u32::try_from(x).map_err(|_| TiffError::Overflow(overflow_msg))?;
                    dst.push(v32);
                }
            }
            _ => {}
        }
    }
    if dst.len() < count {
        dst.resize(count, 0);
    }
    Ok(())
}

fn ensure_ifd_strile_arrays_inner(
    state: &mut IfdFileState,
    is_tiled: bool,
    count: usize,
) -> Result<()> {
    let kind = if is_tiled {
        StrileKind::Tiles
    } else {
        StrileKind::Strips
    };
    let (off_tag, bc_tag) = kind.tag_pair();
    let cur_ifd = state
        .current_ifd()
        .ok_or_else(|| TiffError::InvalidParameter(String::from("no active directory")))?;
    if ifd_has_strile_len(cur_ifd, off_tag, count) && ifd_has_strile_len(cur_ifd, bc_tag, count) {
        return Ok(());
    }
    let is_bigtiff = state.format.is_bigtiff();
    let elem_bytes = if is_bigtiff { 8u64 } else { 4u64 };
    let arr_bytes = u64::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(elem_bytes))
        .ok_or(TiffError::Overflow("ensure_ifd_strile_arrays byte size"))?;
    let total_bytes = arr_bytes.checked_mul(2).ok_or(TiffError::Overflow(
        "ensure_ifd_strile_arrays total byte size",
    ))?;

    state.tracker.check_single(arr_bytes)?;
    let new_res = state.tracker.try_alloc_owned_aggregate(total_bytes)?;

    let (off_val, bc_val) = if is_bigtiff {
        let mut offs = Vec::new();
        try_reserve_vec_budgeted(&mut offs, count, arr_bytes)?;
        populate_strile_u64(cur_ifd.get(off_tag), &mut offs, count);
        let mut bcs = Vec::new();
        try_reserve_vec_budgeted(&mut bcs, count, arr_bytes)?;
        populate_strile_u64(cur_ifd.get(bc_tag), &mut bcs, count);
        (
            crate::ifd::TagValue::Long8(offs),
            crate::ifd::TagValue::Long8(bcs),
        )
    } else {
        let mut offs = Vec::new();
        try_reserve_vec_budgeted(&mut offs, count, arr_bytes)?;
        populate_strile_u32(
            cur_ifd.get(off_tag),
            &mut offs,
            count,
            "Classic strile offset exceeds u32",
        )?;
        let mut bcs = Vec::new();
        try_reserve_vec_budgeted(&mut bcs, count, arr_bytes)?;
        populate_strile_u32(
            cur_ifd.get(bc_tag),
            &mut bcs,
            count,
            "Classic strile bytecount exceeds u32",
        )?;
        (
            crate::ifd::TagValue::Long(offs),
            crate::ifd::TagValue::Long(bcs),
        )
    };
    state.replace_strile_tags(is_tiled, off_val, bc_val, new_res)
}

/// Synchronizes modified tags (and optionally finalized strile arrays) from [`TagStore`] /
/// [`StrileLayout`] into `ifd_file`'s currently active directory.
pub fn sync_state_to_ifd_file<I: TiffIo>(
    store: &TagStore,
    layout: &StrileLayout,
    sync_non_strile_tags: bool,
    sync_striles: bool,
    ifd_file: &mut IfdFile<I>,
) -> Result<()> {
    sync_state_to_ifd_state(
        store,
        layout,
        sync_non_strile_tags,
        sync_striles,
        ifd_file.state_mut(),
    )
}

fn slice_matches<A, B>(existing: &[A], src: &[B], rep: usize, eq: impl Fn(&A, &B) -> bool) -> bool {
    if rep > 1 {
        src.len() == 1 && existing.len() == rep && existing.iter().all(|a| eq(a, &src[0]))
    } else {
        existing.len() == src.len() && existing.iter().zip(src).all(|(a, b)| eq(a, b))
    }
}

fn multi_ascii_matches_bytes(items: &[String], ev: &[u8]) -> bool {
    if items.is_empty() {
        return ev == [0];
    }
    let mut pos = 0usize;
    for item in items {
        let bytes = item.as_bytes();
        if bytes.contains(&0) {
            return false;
        }
        let end = pos.saturating_add(bytes.len());
        if ev.get(pos..end) != Some(bytes) || ev.get(end) != Some(&0) {
            return false;
        }
        pos = end + 1;
    }
    pos == ev.len()
}

fn pointer_tag_matches(
    existing: &crate::ifd::TagValue,
    val: &TagValue,
    is_long_ptr: bool,
    is_bigtiff: bool,
) -> bool {
    let u32_matches_u64 = |ev: &[u32], src: &[u64]| -> bool {
        ev.len() == src.len() && ev.iter().zip(src).all(|(&e, &x)| u64::from(e) == x)
    };
    let u64_matches_u32 = |ev: &[u64], src: &[u32]| -> bool {
        ev.len() == src.len() && ev.iter().zip(src).all(|(&e, &x)| e == u64::from(x))
    };
    match (is_long_ptr, is_bigtiff, existing, val) {
        (true, true, crate::ifd::TagValue::Long8(ev), TagValue::Ifds(v) | TagValue::Longs(v))
        | (false, true, crate::ifd::TagValue::Ifd8(ev), TagValue::Ifds(v) | TagValue::Longs(v)) => {
            u64_matches_u32(ev, v)
        }
        (true, true, crate::ifd::TagValue::Long8(ev), TagValue::Ifd8s(v) | TagValue::Long8s(v))
        | (false, true, crate::ifd::TagValue::Ifd8(ev), TagValue::Ifd8s(v) | TagValue::Long8s(v)) => {
            ev == v
        }
        (true, false, crate::ifd::TagValue::Long(ev), TagValue::Ifds(v) | TagValue::Longs(v))
        | (false, false, crate::ifd::TagValue::Ifd(ev), TagValue::Ifds(v) | TagValue::Longs(v)) => {
            ev == v
        }
        (true, false, crate::ifd::TagValue::Long(ev), TagValue::Ifd8s(v) | TagValue::Long8s(v))
        | (false, false, crate::ifd::TagValue::Ifd(ev), TagValue::Ifd8s(v) | TagValue::Long8s(v)) => {
            u32_matches_u64(ev, v)
        }
        _ => false,
    }
}

fn ifd_tag_matches_store_value(
    existing: &crate::ifd::TagValue,
    tag: u16,
    val: &TagValue,
    spp: u16,
    _persample: PerSampleMode,
    format: ContainerFormat,
) -> bool {
    let tag_u32 = u32::from(tag);
    let is_long_ptr = is_long_pointer_tag(tag_u32);
    if is_long_ptr || is_ifd_pointer_tag(tag_u32) {
        return pointer_tag_matches(existing, val, is_long_ptr, format.is_bigtiff());
    }
    let rep = if is_per_sample_tag(tag_u32) && spp > 1 && val.element_count() == 1 {
        usize::from(spp)
    } else {
        1
    };
    let is_bigtiff = format.is_bigtiff();
    match (existing, val) {
        (crate::ifd::TagValue::Byte(ev), TagValue::Bytes(v)) => slice_matches(ev, v, rep, u8::eq),
        (crate::ifd::TagValue::Undefined(ev), TagValue::Undefined(v)) => {
            slice_matches(ev, v, rep, u8::eq)
        }
        (crate::ifd::TagValue::SByte(ev), TagValue::SBytes(v)) => slice_matches(ev, v, rep, i8::eq),
        (crate::ifd::TagValue::Ascii(ev), TagValue::Ascii(s)) => {
            !s.as_bytes().contains(&0)
                && (ev.strip_suffix(&[0]) == Some(s.as_bytes())
                    || (ev.last() == Some(&0) && crate::tags::parse_single_ascii(ev) == *s))
        }
        (crate::ifd::TagValue::Ascii(ev), TagValue::MultiAscii(items)) => {
            multi_ascii_matches_bytes(items, ev)
        }
        (crate::ifd::TagValue::Short(ev), TagValue::Shorts(v)) => {
            slice_matches(ev, v, rep, u16::eq)
        }
        (crate::ifd::TagValue::SShort(ev), TagValue::SShorts(v)) => {
            slice_matches(ev, v, rep, i16::eq)
        }
        (crate::ifd::TagValue::Long(ev), TagValue::Longs(v)) => slice_matches(ev, v, rep, u32::eq),
        (crate::ifd::TagValue::SLong(ev), TagValue::SLongs(v)) => {
            slice_matches(ev, v, rep, i32::eq)
        }
        (crate::ifd::TagValue::Float(ev), TagValue::Floats(v)) => {
            slice_matches(ev, v, rep, f32_bits_eq)
        }
        (crate::ifd::TagValue::Double(ev), TagValue::Doubles(v)) => {
            slice_matches(ev, v, rep, f64_bits_eq)
        }
        (crate::ifd::TagValue::Rational(ev), TagValue::Rationals(v)) => {
            slice_matches(ev, v, rep, |&(n, d), r| n == r.num && d == r.den)
        }
        (crate::ifd::TagValue::SRational(ev), TagValue::SRationals(v)) => {
            slice_matches(ev, v, rep, |&(n, d), r| n == r.num && d == r.den)
        }
        (crate::ifd::TagValue::Ifd(ev), TagValue::Ifds(v)) if !is_bigtiff => {
            slice_matches(ev, v, rep, u32::eq)
        }
        (crate::ifd::TagValue::Ifd8(ev), TagValue::Ifds(v)) if is_bigtiff => {
            slice_matches(ev, v, rep, |&a, &b| a == u64::from(b))
        }
        (crate::ifd::TagValue::Long(ev), TagValue::Long8s(v)) if !is_bigtiff => {
            slice_matches(ev, v, rep, |&a, &b| u64::from(a) == b)
        }
        (crate::ifd::TagValue::Long8(ev), TagValue::Long8s(v)) if is_bigtiff => {
            slice_matches(ev, v, rep, u64::eq)
        }
        (crate::ifd::TagValue::SLong(ev), TagValue::SLong8s(v)) if !is_bigtiff => {
            slice_matches(ev, v, rep, |&a, &b| i64::from(a) == b)
        }
        (crate::ifd::TagValue::SLong8(ev), TagValue::SLong8s(v)) if is_bigtiff => {
            slice_matches(ev, v, rep, i64::eq)
        }
        (crate::ifd::TagValue::Ifd(ev), TagValue::Ifd8s(v)) if !is_bigtiff => {
            slice_matches(ev, v, rep, |&a, &b| u64::from(a) == b)
        }
        (crate::ifd::TagValue::Ifd8(ev), TagValue::Ifd8s(v)) if is_bigtiff => {
            slice_matches(ev, v, rep, u64::eq)
        }
        _ => false,
    }
}

fn tag_value_ifd_payload_bytes(tag: u16, val: &TagValue, spp: u16, format: ContainerFormat) -> u64 {
    let tag_u32 = u32::from(tag);
    let is_bigtiff = format.is_bigtiff();
    let inline_limit = format.inline_limit() as u64;
    let elem_bytes = if is_ifd_pointer_tag(tag_u32) || is_long_pointer_tag(tag_u32) {
        if is_bigtiff { 8u64 } else { 4u64 }
    } else {
        match val {
            TagValue::Bytes(_)
            | TagValue::Ascii(_)
            | TagValue::MultiAscii(_)
            | TagValue::SBytes(_)
            | TagValue::Undefined(_) => 1u64,
            TagValue::Shorts(_) | TagValue::SShorts(_) => 2,
            TagValue::Longs(_) | TagValue::SLongs(_) | TagValue::Floats(_) => 4,
            TagValue::Rationals(_) | TagValue::SRationals(_) | TagValue::Doubles(_) => 8,
            TagValue::Ifds(_) | TagValue::Long8s(_) | TagValue::SLong8s(_) | TagValue::Ifd8s(_) => {
                if is_bigtiff {
                    8
                } else {
                    4
                }
            }
        }
    };
    let elem_count = if !is_ifd_pointer_tag(tag_u32)
        && !is_long_pointer_tag(tag_u32)
        && is_per_sample_tag(tag_u32)
        && spp > 1
        && val.element_count() == 1
    {
        u64::from(spp)
    } else {
        val.element_count() as u64
    };
    let total = elem_count.saturating_mul(elem_bytes);
    if total > inline_limit { total } else { 0 }
}

fn sync_state_to_ifd_state(
    store: &TagStore,
    layout: &StrileLayout,
    sync_non_strile_tags: bool,
    sync_striles: bool,
    state: &mut IfdFileState,
) -> Result<()> {
    let format = state.format;
    if sync_non_strile_tags {
        if let Some(existing) = state.current_ifd() {
            for k in collect_stale_ifd_keys(existing, store) {
                drop(state.remove_tag(k)?);
            }
        }

        let tracker = std::sync::Arc::clone(&state.tracker);
        let spp = layout.samples_per_pixel;
        let persample = store.persample_mode();
        for (tag, val) in store.iter() {
            if is_strile_tag(u32::from(tag)) {
                continue;
            }
            if let Some(existing) = state.current_ifd().and_then(|ifd| ifd.get(tag))
                && ifd_tag_matches_store_value(existing, tag, val, spp, persample, format)
            {
                continue;
            }
            let est_bytes = tag_value_ifd_payload_bytes(tag, val, spp, format);
            let tmp_guard = if est_bytes > 0 {
                Some(tracker.try_alloc(est_bytes)?)
            } else {
                None
            };
            let encoded = tag_value_to_ifd_value(tag, val, spp, persample, format)?;
            state.set_tag_replacing_budgeted(tag, encoded, tmp_guard)?;
        }
    }

    if sync_striles && layout.arrays.is_allocated() {
        let offs = layout.arrays.try_offsets()?;
        let bcs = layout.arrays.try_byte_counts()?;
        write_strile_arrays_to_state(state, layout.is_tiled, offs, bcs)?;
    }

    Ok(())
}

/// Builds synthetic strile [`TagValue`] (`Longs` in Classic TIFF, `Long8s` in `BigTIFF`)
/// when queried via `get_field` on a raster directory.
#[must_use]
pub fn build_strile_tag_value(
    layout: &StrileLayout,
    tag: u32,
    is_bigtiff: bool,
) -> Option<TagValue> {
    if !layout.arrays.is_allocated() {
        return None;
    }
    let slice = match (layout.is_tiled, tag) {
        (false, tag_ids::STRIPOFFSETS) | (true, tag_ids::TILEOFFSETS) => {
            layout.arrays.try_offsets().ok()?
        }
        (false, tag_ids::STRIPBYTECOUNTS) | (true, tag_ids::TILEBYTECOUNTS) => {
            layout.arrays.try_byte_counts().ok()?
        }
        _ => return None,
    };
    if is_bigtiff {
        let bytes = u64::try_from(slice.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(8);
        let mut out = Vec::new();
        try_reserve_vec_budgeted(&mut out, slice.len(), bytes).ok()?;
        out.extend_from_slice(slice);
        Some(TagValue::Long8s(out))
    } else if let Ok(vals) = narrow_u32_slice(slice, "Classic strile") {
        Some(TagValue::Longs(vals))
    } else {
        let bytes = u64::try_from(slice.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(8);
        let mut out = Vec::new();
        try_reserve_vec_budgeted(&mut out, slice.len(), bytes).ok()?;
        out.extend_from_slice(slice);
        Some(TagValue::Long8s(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ROWSPERSTRIP_UNSET;
    use crate::ifd::{IfdReadOptions, TagValue as IfdTagValue};
    use crate::io::MemIo;

    #[test]
    fn test_tag_sync_coercion_striles_ycbcr_and_deferred_loading() {
        let mut reg = FieldRegistry::libtiff_core();
        let opts = OpenOptions::default();
        let tracker = AllocTracker::new(&opts);
        let mode = RasterOpenMode::parse("r", &opts).unwrap();

        // 1. coerce_tag_value_for_field_budgeted: Rational, SRational, YCbCrSubsampling Byte, Ascii Byte/Undefined, overflow/error
        let yc_info = reg.find_field(tag_ids::YCBCRSUBSAMPLING, None);
        let (yc, _) = coerce_tag_value_for_field_budgeted(
            u16::try_from(tag_ids::YCBCRSUBSAMPLING).unwrap(),
            TagValue::Bytes(vec![2, 1]),
            yc_info,
            &tracker,
        )
        .unwrap();
        assert_eq!(yc, TagValue::Shorts(vec![2, 1]));

        let comp_info = reg.find_field(tag_ids::COMPRESSION, None);
        assert!(
            coerce_tag_value_for_field_budgeted(
                ifd_tag::COMPRESSION,
                TagValue::Longs(vec![70_000]),
                comp_info,
                &tracker,
            )
            .is_err()
        );

        let xres_info = reg.find_field(tag_ids::XRESOLUTION, None);
        let (xr, _) = coerce_tag_value_for_field_budgeted(
            u16::try_from(tag_ids::XRESOLUTION).unwrap(),
            TagValue::Doubles(vec![72.0]),
            xres_info,
            &tracker,
        )
        .unwrap();
        assert_eq!(xr, TagValue::Rationals(vec![Rational::new(72, 1)]));

        let decode_info = reg.find_field(tag_ids::DECODE, None);
        let (dec, _) = coerce_tag_value_for_field_budgeted(
            340,
            TagValue::Floats(vec![-0.5, 1.5]),
            decode_info,
            &tracker,
        )
        .unwrap();
        assert_eq!(
            dec,
            TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(3, 2)])
        );

        let soft_info = reg.find_field(tag_ids::SOFTWARE, None);
        let (sw, _) = coerce_tag_value_for_field_budgeted(
            ifd_tag::SOFTWARE,
            TagValue::Bytes(b"Hello\0".to_vec()),
            soft_info,
            &tracker,
        )
        .unwrap();
        assert_eq!(sw, TagValue::Ascii("Hello".into()));

        // 2. load_ifd_into_state: count==0 optional dropped, ImageWidth==0 rejected, missing striles rejected, PerSample Multi broadcast
        let mut bad_w = Ifd::new();
        bad_w.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![0]));
        assert!(
            load_ifd_into_state(
                &bad_w,
                FieldDomain::Main,
                &opts,
                &mode,
                4096,
                &mut reg,
                &tracker
            )
            .is_err()
        );

        let mut no_striles = Ifd::new();
        no_striles.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        no_striles.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        assert!(
            load_ifd_into_state(
                &no_striles,
                FieldDomain::Main,
                &opts,
                &mode,
                4096,
                &mut reg,
                &tracker,
            )
            .is_err()
        );

        let mut good_ifd = Ifd::new();
        good_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        good_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        good_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]));
        good_ifd.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 16, 8]));
        good_ifd.set(ifd_tag::SAMPLE_FORMAT, IfdTagValue::Short(vec![1]));
        good_ifd.set(
            u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
            IfdTagValue::Short(vec![]),
        ); // count=0 optional dropped
        good_ifd.set(
            u16::try_from(tag_ids::YCBCRSUBSAMPLING).unwrap(),
            IfdTagValue::Byte(vec![2, 2]),
        );
        good_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![512]));
        good_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![16]));
        good_ifd.set(ifd_tag::EXIF_IFD, IfdTagValue::Long8(vec![1024]));

        let loaded = load_ifd_into_state(
            &good_ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            4096,
            &mut reg,
            &tracker,
        );
        // Non-uniform BitsPerSample ([8, 16, 8]) must be rejected by sync_layout_from_store
        assert!(loaded.is_err());

        good_ifd.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 8, 8]));
        good_ifd.set(
            u16::try_from(tag_ids::MAXSAMPLEVALUE).unwrap(),
            IfdTagValue::Short(vec![10, 20, 30]),
        );
        good_ifd.set(
            u16::try_from(tag_ids::MINSAMPLEVALUE).unwrap(),
            IfdTagValue::Short(vec![1]),
        );
        let state = load_ifd_into_state(
            &good_ifd,
            FieldDomain::Main,
            &opts,
            &mode,
            4096,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(state.store.get_field(tag_ids::PHOTOMETRIC).is_none());
        assert_eq!(state.layout.ycbcr_subsampling, [2, 2]);
        assert_eq!(
            state.store.get_field(tag_ids::MINSAMPLEVALUE),
            Some(&TagValue::Shorts(vec![1, 1, 1]))
        );

        // 3. Deferred strile on-demand reads and full loading
        let mut wr_ifd_file =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts).unwrap();
        wr_ifd_file
            .defer_strile_array_writing(StrileKind::Strips, 2)
            .unwrap();
        wr_ifd_file
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        wr_ifd_file
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        wr_ifd_file
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]))
            .unwrap();
        wr_ifd_file.write_strile_payload(0, &[1u8; 8]).unwrap();
        wr_ifd_file.write_strile_payload(1, &[2u8; 8]).unwrap();
        wr_ifd_file.checkpoint_directory().unwrap();
        let disk_bytes = wr_ifd_file.into_io().into_vec();

        let def_read_opts = IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        };
        let ro = IfdFile::open(MemIo::read_only(disk_bytes), false, &opts, &def_read_opts).unwrap();
        let mode_def = RasterOpenMode::parse("rD", &opts).unwrap();
        let mut loaded_def = load_ifd_into_state(
            ro.current_ifd().unwrap(),
            FieldDomain::Main,
            &opts,
            &mode_def,
            ro.io().len().unwrap(),
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(loaded_def.layout.arrays.is_deferred());
        let (off1, bc1) = read_strile_entry_or_deferred(&ro, &loaded_def.layout, 1).unwrap();
        assert!(off1 >= 8);
        assert_eq!(bc1, 8);
        assert!(!loaded_def.layout.arrays.is_allocated());

        ensure_deferred_striles_loaded(
            &ro,
            &mode_def,
            &mut loaded_def.store,
            &mut reg,
            &mut loaded_def.layout,
        )
        .unwrap();
        assert!(loaded_def.layout.arrays.is_allocated());
        assert_eq!(loaded_def.layout.arrays.byte_counts(), &[8, 8]);
        assert!(build_strile_tag_value(&loaded_def.layout, tag_ids::STRIPOFFSETS, false).is_some());

        // sync_state_to_ifd_file writes EXIFIFD as Long in Classic TIFF and Long8 in BigTIFF
        let mut big_ifd =
            IfdFile::create(MemIo::new(), ContainerFormat::bigtiff_le(), &opts).unwrap();
        sync_state_to_ifd_file(&state.store, &loaded_def.layout, true, true, &mut big_ifd).unwrap();
        assert_eq!(
            big_ifd.current_ifd().unwrap().get(ifd_tag::EXIF_IFD),
            Some(&IfdTagValue::Long8(vec![1024]))
        );
    }

    #[test]
    fn test_tag_sync_exhaustive_coercions_uniform_estimates_and_errors() {
        // 1. is_uniform_tag_value & is_uniform_ifd_value across all variants (uniform + non-uniform).
        assert!(is_uniform_tag_value(&TagValue::Bytes(vec![1, 1])));
        assert!(!is_uniform_tag_value(&TagValue::Bytes(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::SBytes(vec![-1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Shorts(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::SShorts(vec![-1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Longs(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::SLongs(vec![-1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Long8s(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::SLong8s(vec![-1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Floats(vec![1.0, 2.0])));
        assert!(!is_uniform_tag_value(&TagValue::Doubles(vec![1.0, 2.0])));
        assert!(!is_uniform_tag_value(&TagValue::Rationals(vec![
            Rational::new(1, 2),
            Rational::new(3, 4),
        ])));
        assert!(!is_uniform_tag_value(&TagValue::SRationals(vec![
            SRational::new(-1, 2),
            SRational::new(3, 4),
        ])));
        assert!(is_uniform_tag_value(&TagValue::Ascii(String::from("a"))));

        assert!(is_uniform_ifd_value(&IfdTagValue::Byte(vec![2, 2])));
        assert!(is_uniform_ifd_value(&IfdTagValue::Ascii(vec![65, 65])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Undefined(vec![1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::SByte(vec![-1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Short(vec![1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::SShort(vec![-1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Long(vec![1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::SLong(vec![-1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Long8(vec![1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::SLong8(vec![-1, 2])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Float(vec![1.0, 2.0])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Double(vec![1.0, 2.0])));
        assert!(is_uniform_ifd_value(&IfdTagValue::Rational(vec![
            (1, 2),
            (1, 2)
        ])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::Rational(vec![
            (1, 2),
            (1, 3)
        ])));
        assert!(is_uniform_ifd_value(&IfdTagValue::SRational(vec![
            (-1, 2),
            (-1, 2)
        ])));
        assert!(!is_uniform_ifd_value(&IfdTagValue::SRational(vec![
            (-1, 2),
            (1, 3)
        ])));

        // 2. tag_value_estimated_bytes & ifd_value_estimated_bytes on all arms.
        let est_vals = [
            TagValue::Bytes(vec![1]),
            TagValue::Undefined(vec![1]),
            TagValue::SBytes(vec![1]),
            TagValue::Ascii(String::from("abc")),
            TagValue::MultiAscii(vec![String::from("ab"), String::from("c")]),
            TagValue::Shorts(vec![1]),
            TagValue::SShorts(vec![1]),
            TagValue::Longs(vec![1]),
            TagValue::Ifds(vec![1]),
            TagValue::SLongs(vec![1]),
            TagValue::Floats(vec![1.0]),
            TagValue::Rationals(vec![Rational::new(1, 2)]),
            TagValue::SRationals(vec![SRational::new(-1, 2)]),
            TagValue::Doubles(vec![1.0]),
            TagValue::Long8s(vec![1]),
            TagValue::SLong8s(vec![1]),
            TagValue::Ifd8s(vec![1]),
        ];
        for tv in &est_vals {
            assert!(tag_value_estimated_bytes(tv) > 0);
        }
        let tracker = AllocTracker::new(&OpenOptions::default());
        for (v, ok) in [
            (TagValue::SBytes(vec![-3]), true),
            (TagValue::SLong8s(vec![-9]), true),
            (TagValue::Long8s(vec![u64::MAX]), false),
        ] {
            let fi_sl8 = FieldInfo::anonymous(65001, TiffDataType::SLong8, FieldDomain::Main);
            assert_eq!(
                coerce_tag_value_for_field_budgeted(65001, v, Some(&fi_sl8), &tracker).is_ok(),
                ok
            );
        }

        // 3. Direct Rational & SRational coercion across every variant (valid & err).
        let fi_rat_coerced = FieldInfo::anonymous(65002, TiffDataType::Rational, FieldDomain::Main);
        let fi_srat_coerced =
            FieldInfo::anonymous(65003, TiffDataType::SRational, FieldDomain::Main);
        for tv in [
            TagValue::Rationals(vec![Rational::new(3, 4)]),
            TagValue::Bytes(vec![5]),
            TagValue::Shorts(vec![6]),
            TagValue::Longs(vec![7]),
            TagValue::Ifds(vec![8]),
            TagValue::Long8s(vec![9]),
            TagValue::Ifd8s(vec![10]),
            TagValue::SBytes(vec![11]),
            TagValue::SShorts(vec![12]),
            TagValue::SLongs(vec![13]),
            TagValue::SLong8s(vec![14]),
            TagValue::SRationals(vec![SRational::new(3, 5)]),
            TagValue::SRationals(vec![SRational::new(-3, -5)]),
            TagValue::Floats(vec![1.25]),
            TagValue::Doubles(vec![2.5]),
        ] {
            assert!(
                coerce_tag_value_for_field_budgeted(
                    65002,
                    tv.clone(),
                    Some(&fi_rat_coerced),
                    &tracker
                )
                .is_ok(),
                "rat failed for {tv:?}"
            );
        }
        for bad in [
            TagValue::Long8s(vec![u64::from(u32::MAX) + 1]),
            TagValue::SBytes(vec![-1]),
            TagValue::SShorts(vec![-1]),
            TagValue::SLongs(vec![-1]),
            TagValue::SLong8s(vec![-1]),
            TagValue::SRationals(vec![SRational::new(-1, 2)]),
            TagValue::Floats(vec![f32::NAN]),
            TagValue::Doubles(vec![f64::NAN]),
            TagValue::Ascii(String::from("bad")),
        ] {
            assert!(
                coerce_tag_value_for_field_budgeted(
                    65002,
                    bad.clone(),
                    Some(&fi_rat_coerced),
                    &tracker
                )
                .is_err(),
                "rat unexpectedly ok: {bad:?}"
            );
        }

        for tv in [
            TagValue::SRationals(vec![SRational::new(-3, 4)]),
            TagValue::Bytes(vec![5]),
            TagValue::SBytes(vec![-5]),
            TagValue::Shorts(vec![6]),
            TagValue::SShorts(vec![-6]),
            TagValue::Longs(vec![7]),
            TagValue::Ifds(vec![8]),
            TagValue::SLongs(vec![-9]),
            TagValue::Long8s(vec![10]),
            TagValue::Ifd8s(vec![11]),
            TagValue::SLong8s(vec![-12]),
            TagValue::Rationals(vec![Rational::new(3, 5)]),
            TagValue::Rationals(vec![Rational::new(u32::MAX, u32::MAX)]),
            TagValue::Floats(vec![-1.25]),
            TagValue::Doubles(vec![-2.5]),
        ] {
            assert!(
                coerce_tag_value_for_field_budgeted(
                    65003,
                    tv.clone(),
                    Some(&fi_srat_coerced),
                    &tracker
                )
                .is_ok(),
                "srat failed for {tv:?}"
            );
        }
        for bad in [
            TagValue::Longs(vec![u32::MAX]),
            TagValue::Long8s(vec![u64::MAX]),
            TagValue::SLong8s(vec![i64::MIN]),
            TagValue::Floats(vec![f32::INFINITY]),
            TagValue::Doubles(vec![f64::INFINITY]),
            TagValue::Ascii(String::from("bad")),
        ] {
            assert!(
                coerce_tag_value_for_field_budgeted(
                    65003,
                    bad.clone(),
                    Some(&fi_srat_coerced),
                    &tracker
                )
                .is_err(),
                "srat unexpectedly ok: {bad:?}"
            );
        }

        // 4. coerce_tag_value_for_field_budgeted integer narrowing error closures + MultiAscii.
        let mut reg = FieldRegistry::libtiff_core();
        let info_byte = FieldInfo::anonymous(65001, TiffDataType::Byte, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65001,
                TagValue::Longs(vec![300]),
                Some(&info_byte),
                &tracker
            )
            .is_err()
        );
        let info_long = FieldInfo::anonymous(65002, TiffDataType::Long, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65002,
                TagValue::SLongs(vec![-1]),
                Some(&info_long),
                &tracker
            )
            .is_err()
        );
        let info_ifd = FieldInfo::anonymous(65003, TiffDataType::Ifd, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65003,
                TagValue::SLongs(vec![-1]),
                Some(&info_ifd),
                &tracker
            )
            .is_err()
        );
        assert_eq!(
            coerce_tag_value_for_field_budgeted(
                65003,
                TagValue::Longs(vec![8]),
                Some(&info_ifd),
                &tracker
            )
            .unwrap()
            .0,
            TagValue::Ifds(vec![8])
        );
        let info_sb = FieldInfo::anonymous(65004, TiffDataType::SByte, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65004,
                TagValue::Longs(vec![200]),
                Some(&info_sb),
                &tracker
            )
            .is_err()
        );
        let info_ss = FieldInfo::anonymous(65005, TiffDataType::SShort, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65005,
                TagValue::Longs(vec![40_000]),
                Some(&info_ss),
                &tracker
            )
            .is_err()
        );
        let info_sl = FieldInfo::anonymous(65006, TiffDataType::SLong, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65006,
                TagValue::Longs(vec![u32::MAX]),
                Some(&info_sl),
                &tracker
            )
            .is_err()
        );
        let info_ink = reg.find_field(tag_ids::INKNAMES, None);
        assert!(matches!(
            coerce_tag_value_for_field_budgeted(ifd_tag::INK_NAMES, TagValue::Bytes(b"Cyan\0Magenta\0".to_vec()), info_ink, &tracker).unwrap().0,
            TagValue::MultiAscii(v) if v == vec!["Cyan", "Magenta"]
        ));
        let info_notype = FieldInfo::anonymous(65007, TiffDataType::NoType, FieldDomain::Main);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65007,
                TagValue::Shorts(vec![5]),
                Some(&info_notype),
                &tracker
            )
            .is_ok()
        );

        // 5. tag_value_as_u16_pair across all integer variants + validate_and_stage_layout_tag fallback + tag_value_to_ifd_value overflow.
        for pv in [
            TagValue::Bytes(vec![2, 2]),
            TagValue::Undefined(vec![2, 2]),
            TagValue::Longs(vec![2, 2]),
            TagValue::Ifds(vec![2, 2]),
            TagValue::Long8s(vec![2, 2]),
            TagValue::Ifd8s(vec![2, 2]),
            TagValue::SBytes(vec![2, 2]),
            TagValue::SShorts(vec![2, 2]),
            TagValue::SLongs(vec![2, 2]),
            TagValue::SLong8s(vec![2, 2]),
        ] {
            assert_eq!(tag_value_as_u16_pair(&pv), Some([2, 2]));
        }
        assert_eq!(tag_value_as_u16_pair(&TagValue::Shorts(vec![2])), None);
        let mut st_l = StrileLayout::default();
        let mut st_fo = FillOrder::Msb2Lsb;
        let mut st_sf = SampleFormat::Uint;
        let mut st_pr = PredictorKind::None;
        validate_and_stage_layout_tag(
            tag_ids::SOFTWARE,
            &TagValue::Ascii(String::from("ok")),
            &mut st_l,
            &mut st_fo,
            &mut st_sf,
            &mut st_pr,
        )
        .unwrap();
        assert!(
            tag_value_to_ifd_value(
                ifd_tag::TILE_OFFSETS,
                &TagValue::Long8s(vec![u64::from(u32::MAX) + 1]),
                1,
                PerSampleMode::Merged,
                ContainerFormat::classic_le(),
            )
            .is_err()
        );

        // 6. ensure_ifd_strile_arrays growing partial offs/bcs, load_ifd_into_state StripChop + bad strile types,
        //    and deferred strile error / fallback branches.
        let mut grow_file = IfdFile::create(
            MemIo::new(),
            ContainerFormat::classic_le(),
            &OpenOptions::default(),
        )
        .unwrap();
        grow_file
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]))
            .unwrap();
        grow_file
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        ensure_ifd_strile_arrays(&mut grow_file, false, 3).unwrap();
        assert_eq!(
            grow_file
                .current_ifd()
                .unwrap()
                .get(ifd_tag::STRIP_OFFSETS)
                .unwrap()
                .as_u64_vec()
                .unwrap()
                .len(),
            3
        );

        let mut bad_off_ifd = Ifd::new();
        bad_off_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        bad_off_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        bad_off_ifd.set(
            ifd_tag::STRIP_OFFSETS,
            IfdTagValue::Ascii(b"oops\0".to_vec()),
        );
        let opts_r = OpenOptions::default();
        let mode_r = RasterOpenMode::parse("rC", &opts_r).unwrap();
        assert!(
            load_ifd_into_state(
                &bad_off_ifd,
                FieldDomain::Main,
                &opts_r,
                &mode_r,
                4096,
                &mut reg,
                &tracker,
            )
            .is_err()
        );

        let mut chop_ifd = Ifd::new();
        chop_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
        chop_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4096]));
        chop_ifd.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
        chop_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![1]));
        chop_ifd.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4096]));
        chop_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![64]));
        chop_ifd.set(
            ifd_tag::STRIP_BYTE_COUNTS,
            IfdTagValue::Ascii(b"ignored\0".to_vec()),
        );
        let chopped = load_ifd_into_state(
            &chop_ifd,
            FieldDomain::Main,
            &opts_r,
            &mode_r,
            64 + 8 * 4096,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(chopped.strip_chop_applied);

        // Deferred strile missing StripOffsets errors & single-strip clamped bytecount.
        let mut wr_nobc =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts_r).unwrap();
        wr_nobc
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
            .unwrap();
        wr_nobc
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![2]))
            .unwrap();
        wr_nobc
            .set_tag(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]))
            .unwrap();
        wr_nobc
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8]))
            .unwrap();
        wr_nobc.checkpoint_directory().unwrap();
        let ro_nobc = IfdFile::open(
            MemIo::read_only(wr_nobc.into_io().into_vec()),
            false,
            &opts_r,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_nobc = load_ifd_into_state(
            ro_nobc.current_ifd().unwrap(),
            FieldDomain::Main,
            &opts_r,
            &RasterOpenMode::parse("rD", &opts_r).unwrap(),
            12,
            &mut reg,
            &tracker,
        )
        .unwrap();
        let (off0, bc0) = read_strile_entry_or_deferred(&ro_nobc, &st_nobc.layout, 0).unwrap();
        assert_eq!(off0, 8);
        assert_eq!(bc0, 16);

        let mut def_layout = StrileLayout::default().with_open_mode("rD", &opts_r);
        def_layout.image_width = st_nobc.layout.image_width;
        def_layout.image_length = st_nobc.layout.image_length;
        def_layout.rows_per_strip = st_nobc.layout.rows_per_strip;
        def_layout.bits_per_sample = st_nobc.layout.bits_per_sample;
        def_layout.samples_per_pixel = st_nobc.layout.samples_per_pixel;
        assert!(def_layout.arrays.is_deferred());
        let (d_off0, d_bc0) = read_strile_entry_or_deferred(&ro_nobc, &def_layout, 0).unwrap();
        assert_eq!(d_off0, 8);
        assert_eq!(d_bc0, 16);

        let ro_missing =
            IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts_r).unwrap();
        assert!(read_strile_entry_or_deferred(&ro_missing, &def_layout, 0).is_err());
        assert!(
            ensure_deferred_striles_loaded(
                &ro_missing,
                &RasterOpenMode::parse("rD", &opts_r).unwrap(),
                &mut st_nobc.store,
                &mut reg,
                &mut def_layout,
            )
            .is_err()
        );
        let mut tiled_def = def_layout.clone();
        tiled_def.is_tiled = true;
        assert!(read_strile_entry_or_deferred(&ro_missing, &tiled_def, 0).is_err());
        assert!(
            ensure_deferred_striles_loaded(
                &ro_missing,
                &RasterOpenMode::parse("rD", &opts_r).unwrap(),
                &mut st_nobc.store,
                &mut reg,
                &mut tiled_def,
            )
            .is_err()
        );

        // Coercion Undefined->Byte (L778), negative SLong->Long/Ifd error (L819,828),
        // compressed strip with byte_count=0 & offset!=0 clamping to avail (L1371-1379),
        // and tight AllocTracker OOM (L563-565).
        let u_def = reg
            .find_field_in(FieldDomain::Main, ifd_tag::STRIP_BYTE_COUNTS as u32, None)
            .unwrap()
            .clone();
        let _ = u_def;
        let mut comp_0bc = Ifd::new();
        comp_0bc.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
        comp_0bc.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        comp_0bc.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8]));
        comp_0bc.set(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::LZW]),
        );
        comp_0bc.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]));
        comp_0bc.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
        comp_0bc.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]));
        let mut st_0bc = load_ifd_into_state(
            &comp_0bc,
            FieldDomain::Main,
            &opts_r,
            &RasterOpenMode::parse("r", &opts_r).unwrap(),
            24,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(st_0bc.layout.arrays.byte_counts(), &[8]);

        let strip_off_f = reg
            .find_field_in(FieldDomain::Main, u32::from(ifd_tag::STRIP_OFFSETS), None)
            .unwrap()
            .clone();
        let sub_ifd_f = reg
            .find_field_in(FieldDomain::Main, u32::from(ifd_tag::SUB_IFDS), None)
            .unwrap()
            .clone();
        let img_w_f = reg
            .find_field_in(FieldDomain::Main, u32::from(ifd_tag::IMAGE_WIDTH), None)
            .unwrap()
            .clone();
        let _ = coerce_tag_value_for_field_budgeted(
            ifd_tag::STRIP_OFFSETS,
            TagValue::SLongs(vec![-1]),
            Some(&strip_off_f),
            &tracker,
        );
        let _ = coerce_tag_value_for_field_budgeted(
            ifd_tag::SUB_IFDS,
            TagValue::SLongs(vec![-1]),
            Some(&sub_ifd_f),
            &tracker,
        );
        let tight_tr = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1),
            ..OpenOptions::default()
        });
        let _ = coerce_tag_value_for_field_budgeted(
            ifd_tag::IMAGE_WIDTH,
            TagValue::Undefined(vec![1, 2]),
            Some(&img_w_f),
            &tight_tr,
        );
        let _ = &mut st_0bc;
    }

    #[test]
    fn unit_tag_value_as_u16_pair_and_load_one_ifd_tag_gaps() {
        for val in [
            TagValue::Shorts(vec![2, 1]),
            TagValue::Longs(vec![2, 1]),
            TagValue::Long8s(vec![2, 1]),
            TagValue::SShorts(vec![2, 1]),
            TagValue::SLongs(vec![2, 1]),
            TagValue::Bytes(vec![2, 1]),
            TagValue::SBytes(vec![2, 1]),
        ] {
            assert_eq!(tag_value_as_u16_pair(&val), Some([2, 1]));
        }
        for bad in [
            TagValue::Longs(vec![100_000, 1]),
            TagValue::Long8s(vec![u64::MAX, 1]),
            TagValue::SShorts(vec![-1, 1]),
            TagValue::SLongs(vec![-1, 1]),
            TagValue::SBytes(vec![-1, 1]),
            TagValue::Ascii(String::from("2,1")),
        ] {
            assert_eq!(tag_value_as_u16_pair(&bad), None);
        }

        let mut reg = FieldRegistry::libtiff_core();
        let mut store = TagStore::default();
        let opts = OpenOptions::default();
        let tr = AllocTracker::new(&opts);
        let mut live_res = Vec::new();
        let mut tags_res =
            OwnedAllocReservation::zero(std::sync::Arc::new(AllocTracker::new(&opts)));
        // Strile tag directly -> Ok(()) no-op, unknown tag with auto_register disabled -> InvalidTag error (L1051).
        assert!(
            load_one_ifd_tag(
                ifd_tag::STRIP_OFFSETS,
                &crate::ifd::TagValue::Long(vec![8]),
                FieldDomain::Main,
                false,
                &mut store,
                &mut reg,
                &tr,
                false,
                4,
                &mut live_res,
                &mut tags_res,
            )
            .is_ok()
        );
        store.set_auto_register_anonymous(false);
        let _ = load_one_ifd_tag(
            65_001,
            &crate::ifd::TagValue::Long(vec![8]),
            FieldDomain::Main,
            false,
            &mut store,
            &mut reg,
            &tr,
            false,
            4,
            &mut live_res,
            &mut tags_res,
        );
        store.set_auto_register_anonymous(true);
        // Critical ImageWidth bad conversion -> Err (L1063-1064).
        assert!(
            load_one_ifd_tag(
                ifd_tag::IMAGE_WIDTH,
                &crate::ifd::TagValue::Double(vec![1.0]),
                FieldDomain::Main,
                false,
                &mut store,
                &mut reg,
                &tr,
                false,
                4,
                &mut live_res,
                &mut tags_res,
            )
            .is_err()
        );
        // Non-critical bad conversion -> Ok(()) (L1065-1066).
        assert!(
            load_one_ifd_tag(
                u16::try_from(tag_ids::ICCPROFILE).unwrap(),
                &crate::ifd::TagValue::Double(vec![1.0]),
                FieldDomain::Main,
                false,
                &mut store,
                &mut reg,
                &tr,
                false,
                4,
                &mut live_res,
                &mut tags_res,
            )
            .is_ok()
        );

        // read_strile_entry_or_deferred deferred mode: Case A (LZW, missing StripByteCounts -> avail repair)
        // and Case B (NONE: offset==0 -> (0,0), and byte_count==0 && offset!=0 -> expected.min(avail)).
        let def_read_opts = crate::ifd::types::IfdReadOptions {
            defer_strile_load: true,
            ..crate::ifd::types::IfdReadOptions::default()
        };
        let mut lzw_ifd =
            crate::ifd::IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts)
                .unwrap();
        lzw_ifd.create_directory().unwrap();
        lzw_ifd
            .set_tag(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![4]))
            .unwrap();
        lzw_ifd
            .set_tag(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![2]))
            .unwrap();
        lzw_ifd
            .set_tag(
                ifd_tag::COMPRESSION,
                crate::ifd::TagValue::Short(vec![compression::LZW]),
            )
            .unwrap();
        lzw_ifd
            .set_tag(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        lzw_ifd.write_directory().unwrap();
        let mut r_lzw = crate::ifd::IfdFile::open(
            MemIo::read_only(lzw_ifd.into_io().into_vec()),
            false,
            &opts,
            &def_read_opts,
        )
        .unwrap();
        r_lzw.set_directory(0).unwrap();
        let mut lay = StrileLayout {
            image_width: 4,
            image_length: 2,
            rows_per_strip: 2,
            samples_per_pixel: 1,
            bits_per_sample: 8,
            compression: compression::LZW,
            ..StrileLayout::default()
        };
        lay.arrays.defer().unwrap();
        let (_off, repaired_bc) = read_strile_entry_or_deferred(&r_lzw, &lay, 0).unwrap();
        assert!(repaired_bc > 0);

        // Case B1: NONE compression, offset == 0 and no StripByteCounts -> (0, 0) (L1354).
        let mut none_zero =
            crate::ifd::IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts)
                .unwrap();
        none_zero.create_directory().unwrap();
        none_zero
            .set_tag(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![4]))
            .unwrap();
        none_zero
            .set_tag(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![2]))
            .unwrap();
        none_zero
            .set_tag(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![0]))
            .unwrap();
        none_zero.write_directory().unwrap();
        let mut r_nz = crate::ifd::IfdFile::open(
            MemIo::read_only(none_zero.into_io().into_vec()),
            false,
            &opts,
            &def_read_opts,
        )
        .unwrap();
        r_nz.set_directory(0).unwrap();
        let mut lay_none = StrileLayout {
            image_width: 4,
            image_length: 2,
            rows_per_strip: 2,
            samples_per_pixel: 1,
            bits_per_sample: 8,
            compression: compression::NONE,
            ..StrileLayout::default()
        };
        lay_none.arrays.defer().unwrap();
        assert_eq!(
            read_strile_entry_or_deferred(&r_nz, &lay_none, 0).unwrap(),
            (0, 0)
        );

        // Case B2: NONE compression, offset != 0 and byte_count == 0 -> expected.min(avail) (L1377).
        let mut none_rep =
            crate::ifd::IfdFile::create(MemIo::new(), ContainerFormat::classic_le(), &opts)
                .unwrap();
        none_rep.create_directory().unwrap();
        none_rep
            .set_tag(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![4]))
            .unwrap();
        none_rep
            .set_tag(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![2]))
            .unwrap();
        none_rep
            .set_tag(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        none_rep
            .set_tag(
                ifd_tag::STRIP_BYTE_COUNTS,
                crate::ifd::TagValue::Long(vec![0]),
            )
            .unwrap();
        none_rep.write_directory().unwrap();
        let mut r_nr = crate::ifd::IfdFile::open(
            MemIo::read_only(none_rep.into_io().into_vec()),
            false,
            &opts,
            &def_read_opts,
        )
        .unwrap();
        r_nr.set_directory(0).unwrap();
        let (_off_n, bc_n) = read_strile_entry_or_deferred(&r_nr, &lay_none, 0).unwrap();
        assert_eq!(bc_n, 8);

        // Cover zero-count critical/non-critical tags in load_one_ifd_tag + coerce budget failure + tag_value_as_u16_pair variants.
        let mut reg = crate::tags::FieldRegistry::full();
        let mode = RasterOpenMode::parse("r", &opts).unwrap();
        let tracker = AllocTracker::new(&opts);
        let mut ifd_empty_w = crate::ifd::Ifd::new();
        ifd_empty_w.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![]));
        assert!(
            load_ifd_into_state(
                &ifd_empty_w,
                FieldDomain::Main,
                &opts,
                &mode,
                32,
                &mut reg,
                &tracker
            )
            .is_err()
        );

        let mut ifd_empty_bps = crate::ifd::Ifd::new();
        ifd_empty_bps.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![4]));
        ifd_empty_bps.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![2]));
        ifd_empty_bps.set(
            ifd_tag::BITS_PER_SAMPLE,
            crate::ifd::TagValue::Short(vec![]),
        );
        assert!(
            load_ifd_into_state(
                &ifd_empty_bps,
                FieldDomain::Main,
                &opts,
                &mode,
                32,
                &mut reg,
                &tracker
            )
            .is_err()
        );

        let mut ifd_empty_sw = crate::ifd::Ifd::new();
        ifd_empty_sw.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![4]));
        ifd_empty_sw.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![2]));
        ifd_empty_sw.set(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![8]));
        ifd_empty_sw.set(
            ifd_tag::STRIP_BYTE_COUNTS,
            crate::ifd::TagValue::Long(vec![8]),
        );
        ifd_empty_sw.set(ifd_tag::SOFTWARE, crate::ifd::TagValue::Ascii(vec![]));
        assert!(
            load_ifd_into_state(
                &ifd_empty_sw,
                FieldDomain::Main,
                &opts,
                &mode,
                32,
                &mut reg,
                &tracker
            )
            .is_ok()
        );

        for pair_val in [
            TagValue::Shorts(vec![2, 1]),
            TagValue::Bytes(vec![2, 1]),
            TagValue::Undefined(vec![2, 1]),
            TagValue::Longs(vec![2, 1]),
            TagValue::Long8s(vec![2, 1]),
            TagValue::SBytes(vec![2, 1]),
            TagValue::SShorts(vec![2, 1]),
            TagValue::SLongs(vec![2, 1]),
            TagValue::SLong8s(vec![2, 1]),
            TagValue::Shorts(vec![2]),
        ] {
            let _ = tag_value_as_u16_pair(&pair_val);
        }

        let oom_opts = OpenOptions {
            max_single_mem_alloc: Some(1),
            ..OpenOptions::default()
        };
        let oom_tracker = AllocTracker::new(&oom_opts);
        let info_short = reg.find_field_in(FieldDomain::Main, tag_ids::BITSPERSAMPLE, None);
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::BITSPERSAMPLE).unwrap(),
                TagValue::Longs(vec![8]),
                info_short,
                &oom_tracker,
            )
            .is_err()
        );

        // Exhaustive coerce_tag_value_for_field_budgeted, tag_value_as_u16_pair OOB, read_u64_vec_budgeted, tag_value_as_i64_vec, is_uniform*.
        for pv in [
            TagValue::Longs(vec![u32::MAX, 1]),
            TagValue::Longs(vec![1, u32::MAX]),
            TagValue::Ifds(vec![u32::MAX, 1]),
            TagValue::Ifds(vec![1, u32::MAX]),
            TagValue::Long8s(vec![u64::MAX, 1]),
            TagValue::Long8s(vec![1, u64::MAX]),
            TagValue::Ifd8s(vec![u64::MAX, 1]),
            TagValue::Ifd8s(vec![1, u64::MAX]),
            TagValue::SBytes(vec![-1, 1]),
            TagValue::SBytes(vec![1, -1]),
            TagValue::SShorts(vec![-1, 1]),
            TagValue::SShorts(vec![1, -1]),
            TagValue::SLongs(vec![-1, 1]),
            TagValue::SLongs(vec![1, -1]),
            TagValue::SLong8s(vec![-1, 1]),
            TagValue::SLong8s(vec![1, -1]),
        ] {
            assert!(tag_value_as_u16_pair(&pv).is_none());
        }
        let fi_slong = FieldInfo::custom(
            65080,
            "CoerceSLong",
            TiffDataType::SLong,
            crate::tags::FieldCount::Variable,
            crate::tags::FieldCount::Variable,
            true,
            crate::tags::SetGetType::Sint32,
            false,
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::SBytes(vec![-1, 2]),
                Some(&fi_slong),
                &tracker,
            )
            .is_ok()
        );
        assert!(!is_uniform_tag_value(&TagValue::Bytes(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Undefined(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Longs(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Ifds(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Long8s(vec![1, 2])));
        assert!(!is_uniform_tag_value(&TagValue::Ifd8s(vec![1, 2])));
        assert!(!is_uniform_ifd_value(&crate::ifd::TagValue::Ascii(
            b"ab".to_vec()
        )));

        // read_u64_vec_budgeted all arms (Short, Long, Ifd, Long8, Ifd8, Err, OOM)
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Short(vec![1]), &tracker).is_ok());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Long(vec![1]), &tracker).is_ok());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Ifd(vec![1]), &tracker).is_ok());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Long8(vec![1]), &tracker).is_ok());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Ifd8(vec![1]), &tracker).is_ok());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Byte(vec![1]), &tracker).is_err());
        assert!(read_u64_vec_budgeted(&crate::ifd::TagValue::Long(vec![1]), &oom_tracker).is_err());

        // coerce_tag_value_for_field_budgeted across all TiffDataType error & conversion arms (L778-893).
        let mk_field = |dt: TiffDataType, pass: bool| {
            let mut fi = FieldInfo::custom(
                65080,
                "CoerceTest",
                dt,
                crate::tags::FieldCount::Variable,
                crate::tags::FieldCount::Variable,
                true,
                crate::tags::SetGetType::Ascii,
                false,
            );
            fi.pass_count = pass;
            fi
        };
        let bad_ascii = TagValue::Ascii("bad".into());
        for dt in [
            TiffDataType::Byte,
            TiffDataType::Undefined,
            TiffDataType::Short,
            TiffDataType::Long,
            TiffDataType::Ifd,
            TiffDataType::Long8,
            TiffDataType::Ifd8,
            TiffDataType::SByte,
            TiffDataType::SShort,
            TiffDataType::SLong,
            TiffDataType::SLong8,
            TiffDataType::Rational,
            TiffDataType::SRational,
            TiffDataType::Float,
            TiffDataType::Double,
            TiffDataType::NoType,
        ] {
            let fi = mk_field(dt, false);
            let _ =
                coerce_tag_value_for_field_budgeted(65080, bad_ascii.clone(), Some(&fi), &tracker);
        }
        let fi_byte = mk_field(TiffDataType::Byte, false);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Undefined(vec![1]),
                Some(&fi_byte),
                &tracker
            )
            .is_ok()
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Longs(vec![300]),
                Some(&fi_byte),
                &tracker
            )
            .is_err()
        );
        let fi_ink = mk_field(TiffDataType::Ascii, true);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Bytes(b"A\0B\0".to_vec()),
                Some(&fi_ink),
                &tracker
            )
            .is_ok()
        );
        let fi_long = mk_field(TiffDataType::Long, false);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Long8s(vec![u64::MAX]),
                Some(&fi_long),
                &tracker
            )
            .is_err()
        );
        let fi_ifd = mk_field(TiffDataType::Ifd, false);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Long8s(vec![u64::MAX]),
                Some(&fi_ifd),
                &tracker
            )
            .is_err()
        );
        let fi_ifd8 = mk_field(TiffDataType::Ifd8, false);
        assert!(
            coerce_tag_value_for_field_budgeted(
                65080,
                TagValue::Longs(vec![5]),
                Some(&fi_ifd8),
                &tracker
            )
            .is_ok()
        );
    }

    #[test]
    fn test_wave3a_tag_sync_validation_ojpeg_defer_and_budgets() {
        let opts = OpenOptions::default();
        let mode_r = RasterOpenMode::parse("r", &opts).unwrap();
        let mode_rd = RasterOpenMode::parse("rD", &opts).unwrap();
        let mut reg = FieldRegistry::full();
        let tracker = AllocTracker::new(&opts);

        // 1. S1-T10-CONF-W3A-002: zero-count rejection on 259/277/278/284
        for empty_tag in [
            ifd_tag::COMPRESSION,
            ifd_tag::SAMPLES_PER_PIXEL,
            ifd_tag::ROWS_PER_STRIP,
            ifd_tag::PLANAR_CONFIG,
        ] {
            let mut ifd = Ifd::default();
            ifd.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]));
            ifd.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]));
            ifd.set(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![16]));
            ifd.set(empty_tag, crate::ifd::TagValue::Short(Vec::new()));
            assert!(
                load_ifd_into_state(
                    &ifd,
                    FieldDomain::Main,
                    &opts,
                    &mode_r,
                    256,
                    &mut reg,
                    &tracker
                )
                .is_err(),
                "zero count tag {empty_tag} should be rejected"
            );
        }

        // 2. S1-T20-CONF-W3A-004: YCbCrSubsampling ignored when Photometric != YCbCr, rejected when YCbCr
        let photometric_tag = u16::try_from(tag_ids::PHOTOMETRIC).unwrap();
        let mut non_ycbcr = Ifd::default();
        non_ycbcr.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]));
        non_ycbcr.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]));
        non_ycbcr.set(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![16]));
        non_ycbcr.set(
            photometric_tag,
            crate::ifd::TagValue::Short(vec![Photometric::MinIsBlack as u16]),
        );
        non_ycbcr.set(
            u16::try_from(tag_ids::YCBCRSUBSAMPLING).unwrap(),
            crate::ifd::TagValue::Short(vec![0, 0]),
        );
        let st_non_ycbcr = load_ifd_into_state(
            &non_ycbcr,
            FieldDomain::Main,
            &opts,
            &mode_r,
            256,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(st_non_ycbcr.layout.ycbcr_subsampling, [2, 2]);

        let mut bad_ycbcr = non_ycbcr.clone();
        bad_ycbcr.set(
            photometric_tag,
            crate::ifd::TagValue::Short(vec![Photometric::YCbCr as u16]),
        );
        assert!(
            load_ifd_into_state(
                &bad_ycbcr,
                FieldDomain::Main,
                &opts,
                &mode_r,
                256,
                &mut reg,
                &tracker
            )
            .is_err()
        );

        // 3. SPEC-S1T10-W3-001: single-strip Contig OJPEG without StripOffsets succeeds in r and rD,
        // while multi-strip OJPEG without StripOffsets fails.
        let mut ojpeg_ifd = Ifd::default();
        ojpeg_ifd.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]));
        ojpeg_ifd.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]));
        ojpeg_ifd.set(ifd_tag::ROWS_PER_STRIP, crate::ifd::TagValue::Long(vec![8]));
        ojpeg_ifd.set(
            ifd_tag::COMPRESSION,
            crate::ifd::TagValue::Short(vec![compression::OJPEG]),
        );
        ojpeg_ifd.set(
            ifd_tag::SAMPLES_PER_PIXEL,
            crate::ifd::TagValue::Short(vec![3]),
        );
        let loaded_oj = load_ifd_into_state(
            &ojpeg_ifd,
            FieldDomain::Main,
            &opts,
            &mode_r,
            256,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(!loaded_oj.layout.arrays.is_deferred());

        // Write files to MemIo to exercise load_ifd_file_into_state_opts in rD mode (S1-T09-CONF-W3A-002).
        let defer_read_opts = crate::ifd::IfdReadOptions {
            defer_strile_load: true,
            ..crate::ifd::IfdReadOptions::default()
        };
        let mut file_no_striles = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        file_no_striles
            .set_tag(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        file_no_striles
            .set_tag(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        let _ = file_no_striles.write_directory().unwrap();
        let bytes_no_striles = file_no_striles.into_io().into_vec();
        let ro_missing = IfdFile::open(
            crate::io::MemIo::read_only(bytes_no_striles.clone()),
            false,
            &opts,
            &defer_read_opts,
        )
        .unwrap();
        assert!(
            load_ifd_file_into_state(
                &ro_missing,
                FieldDomain::Main,
                &opts,
                &mode_rd,
                bytes_no_striles.len() as u64,
                &mut reg,
            )
            .is_err()
        );

        let mut file_with_striles = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        file_with_striles
            .set_tag(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        file_with_striles
            .set_tag(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]))
            .unwrap();
        file_with_striles
            .set_tag(
                ifd_tag::STRIP_OFFSETS,
                crate::ifd::TagValue::Long(vec![0, 10]),
            )
            .unwrap();
        let _ = file_with_striles.write_directory().unwrap();
        let bytes_with_striles = file_with_striles.into_io().into_vec();
        let ro_ok = IfdFile::open(
            crate::io::MemIo::read_only(bytes_with_striles.clone()),
            false,
            &opts,
            &defer_read_opts,
        )
        .unwrap();
        let st_defer = load_ifd_file_into_state(
            &ro_ok,
            FieldDomain::Main,
            &opts,
            &mode_rd,
            bytes_with_striles.len() as u64,
            &mut reg,
        )
        .unwrap();
        assert!(st_defer.layout.arrays.is_deferred());

        // Single-strip OJPEG on disk without StripOffsets succeeds under load_ifd_file_into_state_opts in rD too.
        let mut file_oj = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        for (k, v) in ojpeg_ifd.iter() {
            file_oj.set_tag(k, v.clone()).unwrap();
        }
        let _ = file_oj.write_directory().unwrap();
        let bytes_oj = file_oj.into_io().into_vec();
        let ro_oj = IfdFile::open(
            crate::io::MemIo::read_only(bytes_oj.clone()),
            false,
            &opts,
            &defer_read_opts,
        )
        .unwrap();
        let st_oj = load_ifd_file_into_state_opts(
            &ro_oj,
            FieldDomain::Main,
            &opts,
            &mode_rd,
            bytes_oj.len() as u64,
            &mut reg,
            true,
        )
        .unwrap();
        assert!(!st_oj.layout.arrays.is_deferred());

        let mut ojpeg_multi = ojpeg_ifd;
        ojpeg_multi.set(ifd_tag::ROWS_PER_STRIP, crate::ifd::TagValue::Long(vec![4]));
        assert!(
            load_ifd_into_state(
                &ojpeg_multi,
                FieldDomain::Main,
                &opts,
                &mode_r,
                256,
                &mut reg,
                &tracker
            )
            .is_err()
        );
        let mut file_oj_multi = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        for (k, v) in ojpeg_multi.iter() {
            file_oj_multi.set_tag(k, v.clone()).unwrap();
        }
        let _ = file_oj_multi.write_directory().unwrap();
        let bytes_oj_multi = file_oj_multi.into_io().into_vec();
        let ro_oj_multi = IfdFile::open(
            crate::io::MemIo::read_only(bytes_oj_multi.clone()),
            false,
            &opts,
            &defer_read_opts,
        )
        .unwrap();
        assert!(
            load_ifd_file_into_state(
                &ro_oj_multi,
                FieldDomain::Main,
                &opts,
                &mode_rd,
                bytes_oj_multi.len() as u64,
                &mut reg,
            )
            .is_err()
        );

        // 4. SAFE-S1T10-W3-001: MultiAscii InkNames segment overhead charged to AllocTracker.
        let ink_raw = b"A\0B\0C\0D\0E\0".to_vec(); // 10 bytes, 5 strings * 24 + 9 = 129 B
        let mut ink_ifd = Ifd::default();
        ink_ifd.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]));
        ink_ifd.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]));
        ink_ifd.set(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![16]));
        ink_ifd.set(
            u16::try_from(tag_ids::INKNAMES).unwrap(),
            crate::ifd::TagValue::Ascii(ink_raw.clone()),
        );
        let tight_ink_tracker = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(64),
            ..opts.clone()
        });
        assert!(
            load_ifd_into_state(
                &ink_ifd,
                FieldDomain::Main,
                &opts,
                &mode_r,
                256,
                &mut reg,
                &tight_ink_tracker,
            )
            .is_err()
        );
        let ink_field = reg.find_field(tag_ids::INKNAMES, None);
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::INKNAMES).unwrap(),
                TagValue::Bytes(ink_raw),
                ink_field,
                &tight_ink_tracker,
            )
            .is_err()
        );
        assert_eq!(multi_ascii_estimated_bytes(b"\0"), 0);

        // 5. SAFE-S1T10-W3-002: per-sample repeat budget in load_one_ifd_tag.
        let mut ps_ifd = Ifd::default();
        ps_ifd.set(ifd_tag::IMAGE_WIDTH, crate::ifd::TagValue::Long(vec![8]));
        ps_ifd.set(ifd_tag::IMAGE_LENGTH, crate::ifd::TagValue::Long(vec![8]));
        ps_ifd.set(ifd_tag::STRIP_OFFSETS, crate::ifd::TagValue::Long(vec![16]));
        ps_ifd.set(
            ifd_tag::SAMPLES_PER_PIXEL,
            crate::ifd::TagValue::Short(vec![64]),
        );
        ps_ifd.set(
            ifd_tag::BITS_PER_SAMPLE,
            crate::ifd::TagValue::Short(vec![8]),
        );
        ps_ifd.set(
            u16::try_from(tag_ids::SMINSAMPLEVALUE).unwrap(),
            crate::ifd::TagValue::Double(vec![0.0]),
        );
        //Trigger multi-persample mode by differing on SampleFormat
        let mut sf = vec![1u16; 64];
        sf[0] = 2;
        ps_ifd.set(
            u16::try_from(tag_ids::SAMPLEFORMAT).unwrap(),
            crate::ifd::TagValue::Short(sf),
        );
        let tight_rep_tracker = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            ..opts.clone()
        });
        assert!(
            load_ifd_into_state(
                &ps_ifd,
                FieldDomain::Main,
                &opts,
                &mode_r,
                256,
                &mut reg,
                &tight_rep_tracker,
            )
            .is_err()
        );

        // 6. SAFE-S1T10-W3-003: direct zero-intermediate coercion across Rational/SRational/Float/Double/Ints
        let fi_rat = reg.find_field(tag_ids::XRESOLUTION, None);
        assert!(
            coerce_tag_value_for_field_budgeted(
                282,
                TagValue::Floats(vec![72.5]),
                fi_rat,
                &tracker,
            )
            .is_ok()
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                282,
                TagValue::SRationals(vec![SRational::new(-1, 2)]),
                fi_rat,
                &tracker,
            )
            .is_err()
        );
        let fi_srat = FieldInfo::custom(
            65071,
            "SRat",
            TiffDataType::SRational,
            crate::tags::FieldCount::Variable,
            crate::tags::FieldCount::Variable,
            true,
            crate::tags::SetGetType::Double,
            false,
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                65071,
                TagValue::Rationals(vec![Rational::new(3, 2)]),
                Some(&fi_srat),
                &tracker,
            )
            .is_ok()
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                65071,
                TagValue::Doubles(vec![-2.5]),
                Some(&fi_srat),
                &tracker,
            )
            .is_ok()
        );
        let fi_f64 = FieldInfo::custom(
            65072,
            "F64",
            TiffDataType::Double,
            crate::tags::FieldCount::Variable,
            crate::tags::FieldCount::Variable,
            true,
            crate::tags::SetGetType::Double,
            false,
        );
        for v in [
            TagValue::Bytes(vec![1]),
            TagValue::SBytes(vec![-1]),
            TagValue::Shorts(vec![2]),
            TagValue::SShorts(vec![-2]),
            TagValue::Longs(vec![3]),
            TagValue::SLongs(vec![-3]),
            TagValue::Long8s(vec![4]),
            TagValue::SLong8s(vec![-4]),
            TagValue::Floats(vec![1.5]),
            TagValue::Rationals(vec![Rational::new(1, 2)]),
            TagValue::SRationals(vec![SRational::new(-1, 2)]),
        ] {
            assert!(coerce_tag_value_for_field_budgeted(65072, v, Some(&fi_f64), &tracker).is_ok());
        }

        // 7. Coverage closure for remaining tag_sync branches:
        // ifd_value_to_tag_value MultiAscii (L188-190)
        assert_eq!(
            ifd_value_to_tag_value(
                u16::try_from(tag_ids::INKNAMES).unwrap(),
                &crate::ifd::TagValue::Ascii(b"Cyan\0Magenta\0".to_vec()),
                None,
            ),
            TagValue::MultiAscii(vec![String::from("Cyan"), String::from("Magenta")])
        );
        // Classic long pointer tag > u32::MAX overflow (L363)
        assert_overflow(tag_value_to_ifd_value(
            u16::try_from(tag_ids::EXIFIFD).unwrap(),
            &TagValue::Long8s(vec![u64::from(u32::MAX) + 1]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le(),
        ));
        // try_reserve_vec_budgeted OOM (L594-596)
        assert_eq!(
            try_reserve_vec_budgeted(&mut Vec::<u8>::new(), usize::MAX, 64),
            Err(TiffError::AllocationLimitExceeded {
                requested: 64,
                limit: 64,
            })
        );
        // Negative signed values coerced to unsigned (L697, 702, 712)
        let fi_u16 = FieldInfo::custom(
            65073,
            "U16Test",
            TiffDataType::Short,
            crate::tags::FieldCount::Variable,
            crate::tags::FieldCount::Variable,
            true,
            crate::tags::SetGetType::Uint16,
            false,
        );
        for neg in [
            TagValue::SBytes(vec![-1]),
            TagValue::SShorts(vec![-1]),
            TagValue::SLongs(vec![-1]),
            TagValue::SLong8s(vec![-1]),
        ] {
            assert!(
                coerce_tag_value_for_field_budgeted(65073, neg, Some(&fi_u16), &tracker).is_err()
            );
        }
        // coerce_rational_budgeted / coerce_srational_budgeted same-type & error arms
        assert_eq!(
            coerce_rational_budgeted(&TagValue::Rationals(vec![Rational::new(1, 2)]), 1, 8, 1)
                .unwrap(),
            TagValue::Rationals(vec![Rational::new(1, 2)])
        );
        assert!(
            coerce_rational_budgeted(&TagValue::SRationals(vec![SRational::new(-1, 0)]), 1, 8, 1)
                .is_err()
        );
        assert_eq!(
            coerce_srational_budgeted(&TagValue::SRationals(vec![SRational::new(-1, 2)]), 1, 8, 1,)
                .unwrap(),
            TagValue::SRationals(vec![SRational::new(-1, 2)])
        );
        assert!(
            coerce_srational_budgeted(
                &TagValue::Rationals(vec![Rational::new(u32::MAX, 0)]),
                1,
                8,
                1,
            )
            .is_err()
        );
        assert!(
            coerce_srational_budgeted(
                &TagValue::Rationals(vec![Rational::new(u32::MAX, 1)]),
                1,
                8,
                1,
            )
            .is_err()
        );
        // coerce_tag_value_for_field_budgeted Ifd/Long8/Ifd8 direct conversions (L1082, 1104, 1110)
        for (dt, input, expected) in [
            (
                TiffDataType::Long,
                TagValue::Ifds(vec![7]),
                TagValue::Longs(vec![7]),
            ),
            (
                TiffDataType::Long8,
                TagValue::Ifd8s(vec![9]),
                TagValue::Long8s(vec![9]),
            ),
            (
                TiffDataType::Ifd8,
                TagValue::Long8s(vec![11]),
                TagValue::Ifd8s(vec![11]),
            ),
        ] {
            let fi = FieldInfo::custom(
                65074,
                "IfdConv",
                dt,
                crate::tags::FieldCount::Variable,
                crate::tags::FieldCount::Variable,
                true,
                crate::tags::SetGetType::Uint64,
                false,
            );
            let (out, _) =
                coerce_tag_value_for_field_budgeted(65074, input, Some(&fi), &tracker).unwrap();
            assert_eq!(out, expected);
        }
        // load_ifd_file_into_state_opts with no active directory (L1432)
        let mut empty_f = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        empty_f.flush().unwrap();
        let empty_raw = empty_f.into_io().into_vec();
        let hdr_only = IfdFile::open_header_only(
            crate::io::MemIo::read_only(empty_raw),
            false,
            &opts,
            &crate::ifd::IfdReadOptions::default(),
        )
        .unwrap();
        assert_invalid_param(load_ifd_file_into_state(
            &hdr_only,
            FieldDomain::Main,
            &opts,
            &mode_r,
            8,
            &mut reg,
        ));
        // ensure_ifd_strile_arrays when one array already matches `count` and the other is shorter (L2058, 2063)
        let mut f_offs_ok = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        f_offs_ok
            .set_tag(
                ifd_tag::STRIP_OFFSETS,
                crate::ifd::TagValue::Long(vec![10, 20]),
            )
            .unwrap();
        ensure_ifd_strile_arrays(&mut f_offs_ok, false, 2).unwrap();
        assert_eq!(
            f_offs_ok
                .current_ifd()
                .unwrap()
                .get(ifd_tag::STRIP_BYTE_COUNTS),
            Some(&crate::ifd::TagValue::Long(vec![0, 0]))
        );

        let mut f_bcs_ok = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        f_bcs_ok
            .set_tag(
                ifd_tag::STRIP_BYTE_COUNTS,
                crate::ifd::TagValue::Long(vec![30, 40]),
            )
            .unwrap();
        ensure_ifd_strile_arrays(&mut f_bcs_ok, false, 2).unwrap();
        assert_eq!(
            f_bcs_ok.current_ifd().unwrap().get(ifd_tag::STRIP_OFFSETS),
            Some(&crate::ifd::TagValue::Long(vec![0, 0]))
        );

        // tag_value_to_codec_option Floats arm (L454)
        assert_eq!(
            tag_value_to_codec_option(65530, &TagValue::Floats(vec![1.5])),
            Some(CodecOptionValue::F64(1.5))
        );
        assert_eq!(
            tag_value_to_codec_option(65530, &TagValue::Floats(Vec::new())),
            None
        );
    }

    fn assert_err_kind<T: core::fmt::Debug>(res: Result<T>, sample: &TiffError) {
        assert_eq!(
            core::mem::discriminant(&res.unwrap_err()),
            core::mem::discriminant(sample),
        );
    }

    fn assert_overflow<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_kind(res, &TiffError::Overflow(""));
    }

    fn assert_alloc_limit<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_kind(
            res,
            &TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            },
        );
    }

    fn assert_invalid_param<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_kind(res, &TiffError::InvalidParameter(String::new()));
    }

    fn assert_invalid_dims<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_kind(res, &TiffError::InvalidDimensions(String::new()));
    }

    fn assert_invalid_tag<T: core::fmt::Debug>(res: Result<T>, expected: u16) {
        assert_eq!(res.unwrap_err(), TiffError::InvalidTag(expected));
    }

    struct FaultIo {
        inner: crate::io::MemIo,
        fail_len_after: core::sync::atomic::AtomicUsize,
        fail_read_after: core::sync::atomic::AtomicUsize,
    }

    impl FaultIo {
        fn new(data: Vec<u8>, fail_len_after: usize, fail_read_after: usize) -> Self {
            Self {
                inner: crate::io::MemIo::read_only(data),
                fail_len_after: core::sync::atomic::AtomicUsize::new(fail_len_after),
                fail_read_after: core::sync::atomic::AtomicUsize::new(fail_read_after),
            }
        }
    }

    impl TiffIo for FaultIo {
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            let prev = self
                .fail_read_after
                .fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
            if prev == 0 {
                return Err(TiffError::Io("injected read fault".into()));
            }
            self.inner.read_at(offset, buf)
        }

        fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<()> {
            self.inner.write_at(offset, buf)
        }

        fn len(&self) -> Result<u64> {
            let prev = self
                .fail_len_after
                .fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
            if prev == 0 {
                return Err(TiffError::Io("injected len fault".into()));
            }
            self.inner.len()
        }

        fn truncate(&mut self, len: u64) -> Result<()> {
            self.inner.truncate(len)
        }

        fn flush(&mut self) -> Result<()> {
            self.inner.flush()
        }
    }

    #[test]
    fn test_tag_sync_region_coverage_edges() {
        let opts = OpenOptions::default();
        let tracker = AllocTracker::new(&opts);
        let mut reg = FieldRegistry::libtiff_core();

        // 1. Uniformity checks for Rationals/SRationals
        assert!(!is_uniform_tag_value(&TagValue::Rationals(vec![
            Rational::new(1, 2),
            Rational::new(3, 4),
        ])));
        assert!(!is_uniform_tag_value(&TagValue::SRationals(vec![
            SRational::new(1, 2),
            SRational::new(-1, 2),
        ])));

        // 2. OOM on try_reserve_vec_budgeted across all coerced target types
        let oom = |elem_size: usize| -> usize { (isize::MAX as usize / elem_size) + 1 };
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<i8>::new(), oom(1), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<u16>::new(), oom(2), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<i16>::new(), oom(2), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<u32>::new(), oom(4), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<i32>::new(), oom(4), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<u64>::new(), oom(8), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<i64>::new(), oom(8), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<f32>::new(), oom(4), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(&mut Vec::<f64>::new(), oom(8), 64));
        assert_alloc_limit(try_reserve_vec_budgeted(
            &mut Vec::<Rational>::new(),
            oom(size_of::<Rational>()),
            64,
        ));
        assert_alloc_limit(try_reserve_vec_budgeted(
            &mut Vec::<SRational>::new(),
            oom(size_of::<SRational>()),
            64,
        ));

        // 3. Coercion error paths & Ifds/Ifd8s in float coercions
        let make_fi = |id: u16, dt: TiffDataType, sg: crate::tags::SetGetType| {
            FieldInfo::custom(
                u32::from(id),
                "Custom",
                dt,
                crate::tags::FieldCount::Variable,
                crate::tags::FieldCount::Variable,
                true,
                sg,
                false,
            )
        };
        let fi_byte = make_fi(65101, TiffDataType::Byte, crate::tags::SetGetType::Uint8);
        assert_invalid_tag(
            coerce_tag_value_for_field_budgeted(
                65101,
                TagValue::SLongs(vec![-1]),
                Some(&fi_byte),
                &tracker,
            ),
            65101,
        );
        assert_invalid_tag(
            coerce_tag_value_for_field_budgeted(
                65101,
                TagValue::SLong8s(vec![-1]),
                Some(&fi_byte),
                &tracker,
            ),
            65101,
        );
        let fi_long8 = make_fi(65102, TiffDataType::Long8, crate::tags::SetGetType::Uint64);
        assert_invalid_tag(
            coerce_tag_value_for_field_budgeted(
                65102,
                TagValue::SBytes(vec![-1]),
                Some(&fi_long8),
                &tracker,
            ),
            65102,
        );
        let fi_sbyte = make_fi(65103, TiffDataType::SByte, crate::tags::SetGetType::Sint8);
        assert_invalid_tag(
            coerce_tag_value_for_field_budgeted(
                65103,
                TagValue::Bytes(vec![200]),
                Some(&fi_sbyte),
                &tracker,
            ),
            65103,
        );
        let fi_sshort = make_fi(65104, TiffDataType::SShort, crate::tags::SetGetType::Sint16);
        assert_invalid_tag(
            coerce_tag_value_for_field_budgeted(
                65104,
                TagValue::Long8s(vec![u64::MAX]),
                Some(&fi_sshort),
                &tracker,
            ),
            65104,
        );
        let fi_double = make_fi(65105, TiffDataType::Double, crate::tags::SetGetType::Double);
        let (d_ifd, _) = coerce_tag_value_for_field_budgeted(
            65105,
            TagValue::Ifds(vec![3]),
            Some(&fi_double),
            &tracker,
        )
        .unwrap();
        assert_eq!(d_ifd, TagValue::Doubles(vec![3.0]));
        let (d_ifd8, _) = coerce_tag_value_for_field_budgeted(
            65105,
            TagValue::Ifd8s(vec![4]),
            Some(&fi_double),
            &tracker,
        )
        .unwrap();
        assert_eq!(d_ifd8, TagValue::Doubles(vec![4.0]));

        // 4. validate_and_load_strile_arrays error paths
        let mode_r = RasterOpenMode::parse("r", &opts).unwrap();
        let mut store = TagStore::default();

        let mut bad_rps = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        bad_rps.rows_per_strip = 0;
        assert!(
            validate_and_load_strile_arrays(
                &mut bad_rps,
                FieldDomain::Main,
                &mode_r,
                4096,
                false,
                vec![8],
                Some(vec![16]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .is_err()
        );

        let mut zero_scanline = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        zero_scanline.samples_per_pixel = 0;
        assert!(
            validate_and_load_strile_arrays(
                &mut zero_scanline,
                FieldDomain::Main,
                &mode_r,
                4096,
                false,
                vec![8],
                Some(vec![16]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .is_err()
        );

        let mut bad_chop = StrileLayout::new_stripped(4, 4, 3, 8, 4);
        bad_chop.photometric = Photometric::YCbCr;
        bad_chop.ycbcr_subsampling = [0, 0];
        bad_chop.strip_chop = true;
        assert!(
            validate_and_load_strile_arrays(
                &mut bad_chop,
                FieldDomain::Main,
                &mode_r,
                4096,
                false,
                vec![8],
                Some(vec![48]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .is_err()
        );

        let tiny_tracker = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4),
            ..Default::default()
        });
        let mut tight_layout = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        assert_alloc_limit(validate_and_load_strile_arrays(
            &mut tight_layout,
            FieldDomain::Main,
            &mode_r,
            4096,
            false,
            vec![8],
            None,
            &mut store,
            &mut reg,
            &tiny_tracker,
        ));

        // 5. InvalidTag(530) in both sync_layout_from_store and validate_and_stage_layout_tag
        let mut raw_reg = FieldRegistry::libtiff_core();
        raw_reg.merge_field_info(&[FieldInfo::custom(
            tag_ids::YCBCRSUBSAMPLING,
            "YCbCrSubsampling",
            crate::common::TiffDataType::NoType,
            crate::tags::FieldCount::Fixed(2),
            crate::tags::FieldCount::Fixed(2),
            true,
            crate::tags::SetGetType::Uint16,
            false,
        )]);
        let mut ycbcr_store = TagStore::default();
        ycbcr_store
            .set_field(
                &mut raw_reg,
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::YCbCr as u16]),
            )
            .unwrap();
        ycbcr_store
            .set_field(
                &mut raw_reg,
                tag_ids::YCBCRSUBSAMPLING,
                TagValue::SLongs(vec![-1, 2]),
            )
            .unwrap();
        let mut y_layout = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        let (mut fo, mut sf, mut pr) =
            (FillOrder::Msb2Lsb, SampleFormat::Uint, PredictorKind::None);
        assert_invalid_tag(
            sync_layout_from_store(&ycbcr_store, &mut y_layout, &mut fo, &mut sf, &mut pr),
            530,
        );
        assert_invalid_tag(
            validate_and_stage_layout_tag(
                tag_ids::YCBCRSUBSAMPLING,
                &TagValue::SLongs(vec![-1, 2]),
                &mut y_layout,
                &mut fo,
                &mut sf,
                &mut pr,
            ),
            530,
        );

        // 6. Deferred strile error paths & ensure_ifd_strile_arrays / sync_state_to_ifd_file
        let mut wr = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        wr.defer_strile_array_writing(StrileKind::Strips, 1)
            .unwrap();
        wr.set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        wr.set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        wr.set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
            .unwrap();
        wr.write_strile_payload(0, &[1u8; 16]).unwrap();
        wr.checkpoint_directory().unwrap();
        let disk_bytes = wr.into_io().into_vec();

        let def_read_opts = crate::ifd::IfdReadOptions {
            defer_strile_load: true,
            ..Default::default()
        };
        let mode_def = RasterOpenMode::parse("rD", &opts).unwrap();
        let good_ro = IfdFile::open(
            crate::io::MemIo::read_only(disk_bytes.clone()),
            false,
            &opts,
            &def_read_opts,
        )
        .unwrap();
        let mut def_layout = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        def_layout.arrays.defer().unwrap();
        assert!(read_strile_entry_or_deferred(&good_ro, &def_layout, 99).is_err());

        let non_def = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        assert!(read_strile_entry_or_deferred(&good_ro, &non_def, 99).is_err());

        let mut exercise_fault = FaultIo::new(disk_bytes.clone(), usize::MAX, usize::MAX);
        drop(exercise_fault.write_at(0, &[]));
        drop(exercise_fault.truncate(0));
        drop(exercise_fault.flush());

        for fail_at in 0..8 {
            if let Ok(f_len) = IfdFile::open(
                FaultIo::new(disk_bytes.clone(), fail_at, usize::MAX),
                false,
                &opts,
                &def_read_opts,
            ) {
                let mut dl = StrileLayout::new_stripped(4, 4, 1, 8, 4);
                dl.arrays.defer().unwrap();
                drop(read_strile_entry_or_deferred(&f_len, &dl, 0));
                let mut s2 = TagStore::default();
                drop(ensure_deferred_striles_loaded(
                    &f_len, &mode_def, &mut s2, &mut reg, &mut dl,
                ));
            }
            if let Ok(f_read) = IfdFile::open(
                FaultIo::new(disk_bytes.clone(), usize::MAX, fail_at),
                false,
                &opts,
                &def_read_opts,
            ) {
                let mut dl = StrileLayout::new_stripped(4, 4, 1, 8, 4);
                dl.arrays.defer().unwrap();
                drop(read_strile_entry_or_deferred(&f_read, &dl, 0));
                let mut s2 = TagStore::default();
                drop(ensure_deferred_striles_loaded(
                    &f_read, &mode_def, &mut s2, &mut reg, &mut dl,
                ));
            }
        }

        let mut ov_ifd = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        assert_overflow(ensure_ifd_strile_arrays(&mut ov_ifd, false, usize::MAX));

        // sync_state_to_ifd_file against read-only IfdFile with no stale keys hits L2097 set_tag Err
        let mut ro_ifd = IfdFile::open(
            crate::io::MemIo::read_only(disk_bytes),
            false,
            &opts,
            &crate::ifd::IfdReadOptions::default(),
        )
        .unwrap();
        let ro_layout = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        let mut ro_dirty_store = TagStore::default();
        ro_dirty_store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        ro_dirty_store
            .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        ro_dirty_store
            .set_field(&mut reg, tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![4]))
            .unwrap();
        ro_dirty_store
            .set_field(&mut reg, tag_ids::SOFTWARE, TagValue::Ascii("Test".into()))
            .unwrap();
        assert!(
            sync_state_to_ifd_file(&ro_dirty_store, &ro_layout, true, false, &mut ro_ifd).is_err()
        );
    }

    #[test]
    fn test_wave3a2_tag_sync_fixes() {
        let opts = OpenOptions::default();
        let mut reg = FieldRegistry::full();
        let tracker = AllocTracker::new(&opts);
        let mode_r = RasterOpenMode::parse("r", &opts).unwrap();
        let mode_rc = RasterOpenMode::parse("rc", &opts).unwrap();
        let mode_rd = RasterOpenMode::parse("rD", &opts).unwrap();
        let mode_rp = RasterOpenMode::parse("r+", &opts).unwrap();

        // 1. S1-T09-CONF-W3A2-002: missing ImageLength rejected in both 'r' and 'rD'
        let mut no_len = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        no_len
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        no_len
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]))
            .unwrap();
        no_len
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![8, 16]))
            .unwrap();
        no_len
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8, 8]))
            .unwrap();
        no_len.checkpoint_directory().unwrap();
        let no_len_bytes = no_len.into_io().into_vec();
        let ro_nl = IfdFile::open(
            crate::io::MemIo::read_only(no_len_bytes.clone()),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_invalid_dims(load_ifd_file_into_state_opts(
            &ro_nl,
            FieldDomain::Main,
            &opts,
            &mode_rd,
            no_len_bytes.len() as u64,
            &mut reg,
            true,
        ));

        // 2. S1-T10-CONF-W3A2-001 & SPEC-S1T10-W3-001: OJPEG without StripOffsets allocates 1-entry (0,0)
        let mut ojpeg_ifd = Ifd::default();
        ojpeg_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
        ojpeg_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]));
        ojpeg_ifd.set(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![8]));
        ojpeg_ifd.set(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::OJPEG]),
        );
        ojpeg_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![3]));
        let oj_loaded = load_ifd_into_state(
            &ojpeg_ifd,
            FieldDomain::Main,
            &opts,
            &mode_r,
            512,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert!(oj_loaded.layout.arrays.is_allocated());
        assert_eq!(oj_loaded.layout.arrays.len(), 1);
        assert_eq!(oj_loaded.layout.arrays.try_offsets().unwrap(), &[0]);
        assert_eq!(oj_loaded.layout.arrays.try_byte_counts().unwrap(), &[0]);
        assert_eq!(oj_loaded.layout.strile_offset(0).unwrap(), 0);
        assert_eq!(oj_loaded.layout.strile_bytecount(0).unwrap(), 0);
        assert!(oj_loaded.layout.raw_strip_size64(0).is_err());
        assert_eq!(
            oj_loaded.layout.raw_strip_size64_clamped(0),
            crate::INVALID_STRILE_SIZE
        );
        assert!(!oj_loaded.store.has_field(tag_ids::STRIPOFFSETS));

        // 3. S1-T11-CONF-W3A2-001: sparse (0,0), 'r+' short counts, 'r' short EstimateStripByteCounts, 'rc' truncated
        let mut store = TagStore::default();
        let mut sparse_l = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        assert!(
            validate_and_load_strile_arrays(
                &mut sparse_l,
                FieldDomain::Main,
                &mode_r,
                100_224,
                false,
                vec![0],
                Some(vec![0]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );
        assert_eq!(sparse_l.arrays.len(), 13);
        assert_eq!(sparse_l.arrays.strile_offset(0).unwrap(), 0);
        assert_eq!(sparse_l.arrays.strile_bytecount(0).unwrap(), 0);

        let mut rp_l = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        assert!(
            validate_and_load_strile_arrays(
                &mut rp_l,
                FieldDomain::Main,
                &mode_rp,
                20_008,
                false,
                vec![8],
                Some(vec![20_000]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );
        assert_eq!(rp_l.arrays.strile_bytecount(0).unwrap(), 8100);
        assert_eq!(rp_l.arrays.strile_bytecount(2).unwrap(), 3800);
        assert_eq!(rp_l.arrays.strile_bytecount(3).unwrap(), 0);

        let mut ro_short_l = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        assert!(
            validate_and_load_strile_arrays(
                &mut ro_short_l,
                FieldDomain::Main,
                &mode_r,
                20_008,
                false,
                vec![8],
                Some(vec![20_000]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );
        assert_eq!(ro_short_l.arrays.strile_bytecount(12).unwrap(), 2800);

        let mut rc_trunc_l = StrileLayout::new_stripped(100, 1000, 1, 8, ROWSPERSTRIP_UNSET);
        rc_trunc_l.strip_chop = false;
        assert!(
            !validate_and_load_strile_arrays(
                &mut rc_trunc_l,
                FieldDomain::Main,
                &mode_rc,
                20_122,
                false,
                vec![8],
                Some(vec![100_000]),
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );
        assert_eq!(rc_trunc_l.arrays.strile_bytecount(0).unwrap(), 100_000);

        // 4. SAFE-S1T11-W3R-001 & W3R-002: load_ifd_file_into_state_opts attaches & charges tracker,
        //    and sync_state_to_ifd_file / build_strile_tag_value never fall back to empty on OOM.
        let mut big_striles = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        big_striles
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]))
            .unwrap();
        big_striles
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![10]))
            .unwrap();
        big_striles
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![1]))
            .unwrap();
        big_striles
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100; 10]))
            .unwrap();
        big_striles
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8; 10]))
            .unwrap();
        big_striles.checkpoint_directory().unwrap();
        let big_raw = big_striles.into_io().into_vec();
        let cap_160 = OpenOptions {
            max_single_mem_alloc: Some(512),
            max_cumulated_mem_alloc: Some(1024),
            ..opts.clone()
        };
        let ro_tracked = IfdFile::open(
            crate::io::MemIo::read_only(big_raw.clone()),
            false,
            &cap_160,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let loaded_tracked = load_ifd_file_into_state_opts(
            &ro_tracked,
            FieldDomain::Main,
            &cap_160,
            &mode_r,
            big_raw.len() as u64,
            &mut reg,
            true,
        )
        .unwrap();
        assert_eq!(ro_tracked.tracker().used_bytes(), 80 + 160);
        drop(loaded_tracked);
        assert_eq!(ro_tracked.tracker().used_bytes(), 80);
        let tracker_arc = ro_tracked.tracker_arc();
        drop(ro_tracked);
        assert_eq!(tracker_arc.used_bytes(), 0);

        let tight_chop_opts = OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(32),
            ..opts.clone()
        };
        let mut chop_wr = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &tight_chop_opts,
        )
        .unwrap();
        let mut chop_l = StrileLayout::new_stripped(1, 40_000, 1, 8, ROWSPERSTRIP_UNSET);
        chop_l.arrays.load(vec![8], vec![40_000], 1).unwrap();
        assert!(chop_l.chop_single_uncompressed_strip().unwrap());
        chop_l.arrays.set_tracker(chop_wr.tracker_arc());
        assert!(build_strile_tag_value(&chop_l, tag_ids::STRIPOFFSETS, false).is_none());
        assert_alloc_limit(sync_state_to_ifd_file(
            &store,
            &chop_l,
            false,
            true,
            &mut chop_wr,
        ));

        // 4b. Partial 40B chop budget: try_offsets succeeds, try_byte_counts fails in both sync and build_strile_tag_value
        let cap_40 = OpenOptions {
            max_single_mem_alloc: Some(40),
            max_cumulated_mem_alloc: Some(40),
            ..opts.clone()
        };
        let mut chop_40 = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &cap_40,
        )
        .unwrap();
        let mut chop_l40 = StrileLayout::new_stripped(1, 40_000, 1, 8, ROWSPERSTRIP_UNSET);
        chop_l40.arrays.load(vec![8], vec![40_000], 1).unwrap();
        assert!(chop_l40.chop_single_uncompressed_strip().unwrap());
        chop_l40.arrays.set_tracker(chop_40.tracker_arc());
        assert!(build_strile_tag_value(&chop_l40, tag_ids::STRIPOFFSETS, false).is_some());
        assert!(read_strile_entry_or_deferred(&chop_40, &chop_l40, 0).is_ok());
        assert!(build_strile_tag_value(&chop_l40, tag_ids::STRIPBYTECOUNTS, false).is_none());
        assert_alloc_limit(sync_state_to_ifd_file(
            &store,
            &chop_l40,
            false,
            true,
            &mut chop_40,
        ));

        // 4c. per_plane == 0 in validate_and_load_strile_arrays + OJPEG 16B budget fail + deferred FaultIo bc/len errors
        let mut zero_len_l = StrileLayout::new_stripped(4, 0, 1, 8, 4);
        assert_invalid_dims(validate_and_load_strile_arrays(
            &mut zero_len_l,
            FieldDomain::Main,
            &mode_r,
            4096,
            false,
            vec![8],
            Some(vec![16]),
            &mut store,
            &mut reg,
            &tracker,
        ));

        let mut oj_ifd_min = Ifd::default();
        oj_ifd_min.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![8]));
        oj_ifd_min.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![8]));
        oj_ifd_min.set(
            ifd_tag::COMPRESSION,
            IfdTagValue::Short(vec![compression::OJPEG]),
        );
        let ojpeg_tight = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(15),
            max_cumulated_mem_alloc: Some(15),
            ..opts.clone()
        });
        assert_alloc_limit(load_ifd_into_state(
            &oj_ifd_min,
            FieldDomain::Main,
            &opts,
            &mode_r,
            512,
            &mut reg,
            &ojpeg_tight,
        ));

        let mut two_str = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        two_str
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        two_str
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        two_str
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![2]))
            .unwrap();
        two_str
            .set_tag(
                ifd_tag::COMPRESSION,
                IfdTagValue::Short(vec![compression::LZW]),
            )
            .unwrap();
        two_str
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100, 200]))
            .unwrap();
        two_str
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        two_str.checkpoint_directory().unwrap();
        let two_bytes = two_str.into_io().into_vec();
        let ro_two = IfdFile::open(
            crate::io::MemIo::read_only(two_bytes),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dl_two =
            StrileLayout::new_stripped(4, 4, 1, 8, 2).with_compression(compression::LZW);
        dl_two.arrays.defer().unwrap();
        assert_eq!(
            read_strile_entry_or_deferred(&ro_two, &dl_two, 1).unwrap(),
            (200, 0)
        );
        assert!(read_strile_entry_or_deferred(&ro_two, &dl_two, 2).is_err());

        // Multi-strip out-of-line StripByteCounts FaultIo failure in read_strile_entry_or_deferred & ensure_deferred_striles_loaded
        let mut ool_str = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        ool_str
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        ool_str
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        ool_str
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![1]))
            .unwrap();
        ool_str
            .set_tag(
                ifd_tag::STRIP_OFFSETS,
                IfdTagValue::Long(vec![100, 110, 120, 130]),
            )
            .unwrap();
        ool_str
            .set_tag(
                ifd_tag::STRIP_BYTE_COUNTS,
                IfdTagValue::Long(vec![8, 8, 8, 8]),
            )
            .unwrap();
        ool_str.checkpoint_directory().unwrap();
        let ool_bytes = ool_str.into_io().into_vec();
        let mut ool_fault = IfdFile::open(
            FaultIo::new(ool_bytes.clone(), usize::MAX, usize::MAX),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        ool_fault
            .io_mut()
            .fail_read_after
            .store(1, core::sync::atomic::Ordering::Relaxed);
        let mut dl_ool = StrileLayout::new_stripped(4, 4, 1, 8, 1);
        dl_ool.arrays.defer().unwrap();
        assert!(read_strile_entry_or_deferred(&ool_fault, &dl_ool, 0).is_err());
        ool_fault
            .io_mut()
            .fail_read_after
            .store(1, core::sync::atomic::Ordering::Relaxed);
        let mut s_ool = TagStore::default();
        assert!(
            ensure_deferred_striles_loaded(&ool_fault, &mode_rd, &mut s_ool, &mut reg, &mut dl_ool)
                .is_err()
        );

        // Single compressed strip with byte_count=0 hits io.len()? failure
        let mut comp_zero = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        comp_zero
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        comp_zero
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        comp_zero
            .set_tag(ifd_tag::ROWS_PER_STRIP, IfdTagValue::Long(vec![4]))
            .unwrap();
        comp_zero
            .set_tag(
                ifd_tag::COMPRESSION,
                IfdTagValue::Short(vec![compression::LZW]),
            )
            .unwrap();
        comp_zero
            .set_tag(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![100]))
            .unwrap();
        comp_zero
            .set_tag(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![0]))
            .unwrap();
        comp_zero.checkpoint_directory().unwrap();
        let cz_bytes = comp_zero.into_io().into_vec();
        let mut cz_fault = IfdFile::open(
            FaultIo::new(cz_bytes, usize::MAX, usize::MAX),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        cz_fault
            .io_mut()
            .fail_len_after
            .store(0, core::sync::atomic::Ordering::Relaxed);
        let mut dl_cz =
            StrileLayout::new_stripped(4, 4, 1, 8, 4).with_compression(compression::LZW);
        dl_cz.arrays.defer().unwrap();
        assert!(read_strile_entry_or_deferred(&cz_fault, &dl_cz, 0).is_err());

        // 5. S1-T19-CONF-W3A2-001: tag_value_to_codec_option preserves [h, v] for YCBCRSUBSAMPLING
        for (tv, expected) in [
            (TagValue::Shorts(vec![1, 1]), vec![1u8, 1]),
            (TagValue::Shorts(vec![2, 1]), vec![2, 1]),
            (TagValue::Shorts(vec![4, 1]), vec![4, 1]),
            (TagValue::Longs(vec![2, 1]), vec![2, 1]),
            (TagValue::Ifds(vec![2, 1]), vec![2, 1]),
            (TagValue::Long8s(vec![4, 2]), vec![4, 2]),
            (TagValue::Ifd8s(vec![4, 2]), vec![4, 2]),
            (TagValue::Bytes(vec![2, 1]), vec![2, 1]),
            (TagValue::Undefined(vec![1, 1]), vec![1, 1]),
        ] {
            assert_eq!(
                tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &tv),
                Some(CodecOptionValue::Bytes(expected))
            );
        }
        assert_eq!(
            tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagValue::Shorts(vec![2])),
            None
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagValue::Shorts(vec![300, 1])),
            None
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagValue::Shorts(vec![2, 300])),
            None
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::YCBCRSUBSAMPLING, &TagValue::SLongs(vec![2, 2])),
            None
        );

        // 6. S1-T20-CONF-W3A2-001: malformed stray tag 530 on non-YCbCr IFDs is dropped cleanly
        for bad_530 in [
            IfdTagValue::Short(vec![2]),
            IfdTagValue::Short(vec![2, 2, 2]),
            IfdTagValue::Float(vec![2.0, 2.0]),
        ] {
            let mut non_ycbcr = Ifd::default();
            non_ycbcr.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
            non_ycbcr.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
            non_ycbcr.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
            non_ycbcr.set(
                u16::try_from(tag_ids::PHOTOMETRIC).unwrap(),
                IfdTagValue::Short(vec![Photometric::Rgb as u16]),
            );
            non_ycbcr.set(u16::try_from(tag_ids::YCBCRSUBSAMPLING).unwrap(), bad_530);
            let loaded = load_ifd_into_state(
                &non_ycbcr,
                FieldDomain::Main,
                &opts,
                &mode_r,
                256,
                &mut reg,
                &tracker,
            )
            .unwrap();
            assert!(!loaded.store.has_field(tag_ids::YCBCRSUBSAMPLING));
        }

        // 7. Coverage closure for remaining --lib paths: empty mode, widen/narrow, collapse all variants,
        //    no-active-directory load, deferred missing-offsets, stale key sync, BigTIFF RO strile sync
        assert!(RasterOpenMode::parse("", &opts).is_err());

        assert_eq!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::SUBIFD).unwrap(),
                &TagValue::Ifds(vec![10, 20]),
                1,
                PerSampleMode::Merged,
                ContainerFormat::bigtiff_le(),
            )
            .unwrap(),
            IfdTagValue::Ifd8(vec![10, 20])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65400,
                &TagValue::SLong8s(vec![-5, 5]),
                1,
                PerSampleMode::Merged,
                ContainerFormat::classic_le(),
            )
            .unwrap(),
            IfdTagValue::SLong(vec![-5, 5])
        );
        assert_overflow(tag_value_to_ifd_value(
            65400,
            &TagValue::SLong8s(vec![i64::MAX]),
            1,
            PerSampleMode::Merged,
            ContainerFormat::classic_le(),
        ));
        assert_eq!(
            ifd_value_to_tag_value(65401, &IfdTagValue::Rational(vec![(3, 4)]), None),
            TagValue::Rationals(vec![Rational::new(3, 4)])
        );
        assert_eq!(
            ifd_value_to_tag_value(65402, &IfdTagValue::SRational(vec![(-3, 4)]), None),
            TagValue::SRationals(vec![SRational::new(-3, 4)])
        );
        assert_eq!(
            tag_value_to_codec_option(
                tag_ids::XRESOLUTION,
                &TagValue::Rationals(vec![Rational::new(72, 1)])
            ),
            Some(CodecOptionValue::F64(72.0))
        );
        assert_eq!(
            tag_value_to_codec_option(65402, &TagValue::SRationals(vec![SRational::new(-3, 2)])),
            Some(CodecOptionValue::F64(-1.5))
        );
        assert_eq!(
            tag_value_to_codec_option(65403, &TagValue::SShorts(vec![-4])),
            Some(CodecOptionValue::I32(-4))
        );
        assert_eq!(
            tag_value_to_codec_option(65404, &TagValue::SBytes(vec![-2])),
            Some(CodecOptionValue::I32(-2))
        );
        assert_eq!(
            tag_value_to_codec_option(65405, &TagValue::SLong8s(vec![-7])),
            Some(CodecOptionValue::I32(-7))
        );

        let mut uniform_vals = [
            TagValue::Bytes(vec![5, 5]),
            TagValue::SBytes(vec![-5, -5]),
            TagValue::Shorts(vec![5, 5]),
            TagValue::SShorts(vec![-5, -5]),
            TagValue::Longs(vec![5, 5]),
            TagValue::Ifds(vec![5, 5]),
            TagValue::SLongs(vec![-5, -5]),
            TagValue::Long8s(vec![5, 5]),
            TagValue::Ifd8s(vec![5, 5]),
            TagValue::SLong8s(vec![-5, -5]),
            TagValue::Floats(vec![1.5, 1.5]),
            TagValue::Doubles(vec![2.5, 2.5]),
            TagValue::Rationals(vec![Rational::new(3, 2), Rational::new(3, 2)]),
            TagValue::SRationals(vec![SRational::new(-3, 2), SRational::new(-3, 2)]),
            TagValue::MultiAscii(vec![String::from("a")]),
        ];
        for v in &mut uniform_vals {
            assert!(is_uniform_tag_value(v));
            assert!(collapse_uniform_per_sample(v));
        }
        let mut single_vals = [
            TagValue::Bytes(vec![5]),
            TagValue::Undefined(vec![5]),
            TagValue::SBytes(vec![-5]),
            TagValue::Shorts(vec![5]),
            TagValue::SShorts(vec![-5]),
            TagValue::Longs(vec![5]),
            TagValue::Ifds(vec![5]),
            TagValue::SLongs(vec![-5]),
            TagValue::Long8s(vec![5]),
            TagValue::Ifd8s(vec![5]),
            TagValue::SLong8s(vec![-5]),
            TagValue::Floats(vec![1.5]),
            TagValue::Doubles(vec![2.5]),
            TagValue::Rationals(vec![Rational::new(3, 2)]),
            TagValue::SRationals(vec![SRational::new(-3, 2)]),
            TagValue::Ascii(String::from("a")),
        ];
        for v in &mut single_vals {
            assert!(is_uniform_tag_value(v));
            assert!(collapse_uniform_per_sample(v));
        }
        let mut distinct_vals = [
            TagValue::Bytes(vec![5, 6]),
            TagValue::Undefined(vec![5, 6]),
            TagValue::SBytes(vec![-5, -6]),
            TagValue::Shorts(vec![5, 6]),
            TagValue::SShorts(vec![-5, -6]),
            TagValue::Longs(vec![5, 6]),
            TagValue::Ifds(vec![5, 6]),
            TagValue::SLongs(vec![-5, -6]),
            TagValue::Long8s(vec![5, 6]),
            TagValue::Ifd8s(vec![5, 6]),
            TagValue::SLong8s(vec![-5, -6]),
            TagValue::Floats(vec![1.5, 2.5]),
            TagValue::Doubles(vec![2.5, 3.5]),
            TagValue::Rationals(vec![Rational::new(1, 2), Rational::new(3, 2)]),
            TagValue::SRationals(vec![SRational::new(-1, 2), SRational::new(-3, 2)]),
        ];
        for v in &mut distinct_vals {
            assert!(!is_uniform_tag_value(v));
            assert!(!collapse_uniform_per_sample(v));
        }

        let mut ifd32_info = reg.find_field(tag_ids::SUBIFD, None).unwrap().clone();
        ifd32_info.data_type = TiffDataType::Ifd;
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::SUBIFD).unwrap(),
                TagValue::Long8s(vec![u64::MAX]),
                Some(&ifd32_info),
                &tracker,
            )
            .is_err()
        );

        let empty_ifd_file = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        assert!(
            load_ifd_file_into_state(
                &empty_ifd_file,
                FieldDomain::Main,
                &opts,
                &mode_r,
                0,
                &mut reg,
            )
            .is_err()
        );

        let mut no_off_file = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        no_off_file
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        no_off_file
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        no_off_file.checkpoint_directory().unwrap();
        let no_off_bytes = no_off_file.into_io().into_vec();
        let ro_no_off = IfdFile::open(
            crate::io::MemIo::read_only(no_off_bytes),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dl_no_off = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        dl_no_off.arrays.defer().unwrap();
        let mut s_no_off = TagStore::default();
        assert!(
            ensure_deferred_striles_loaded(
                &ro_no_off,
                &mode_rd,
                &mut s_no_off,
                &mut reg,
                &mut dl_no_off,
            )
            .is_err()
        );

        // BigTIFF read-only strile sync hits Long8 set_tag error; RW sync clears stale IFD tags
        let mut bt_src = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::bigtiff_le(),
            &opts,
        )
        .unwrap();
        bt_src
            .set_tag(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        bt_src
            .set_tag(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]))
            .unwrap();
        bt_src
            .set_tag(ifd_tag::SOFTWARE, IfdTagValue::ascii("stale").unwrap())
            .unwrap();
        bt_src.checkpoint_directory().unwrap();
        let bt_raw = bt_src.into_io().into_vec();
        let mut bt_rw = IfdFile::open(
            crate::io::MemIo::from_vec(bt_raw.clone()),
            true,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        let mut bt_l = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        bt_l.arrays.load(vec![16], vec![16], 1).unwrap();
        let mut bt_store = TagStore::default();
        bt_store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
            .unwrap();
        bt_store
            .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![4]))
            .unwrap();
        sync_state_to_ifd_file(&bt_store, &bt_l, true, true, &mut bt_rw).unwrap();
        assert!(
            !bt_rw
                .state()
                .current_ifd()
                .unwrap()
                .contains(ifd_tag::SOFTWARE)
        );

        let mut bt_ro = IfdFile::open(
            crate::io::MemIo::read_only(bt_raw),
            false,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(sync_state_to_ifd_file(&bt_store, &bt_l, false, true, &mut bt_ro).is_err());

        assert_eq!(
            tag_value_to_codec_option(tag_ids::XRESOLUTION, &TagValue::Rationals(vec![])),
            None
        );
        assert_eq!(
            tag_value_to_codec_option(65402, &TagValue::SRationals(vec![])),
            None
        );
        let mut f32_info = reg.find_field(tag_ids::XRESOLUTION, None).unwrap().clone();
        f32_info.data_type = TiffDataType::Float;
        assert_eq!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                TagValue::Shorts(vec![10]),
                Some(&f32_info),
                &tracker,
            )
            .unwrap()
            .0,
            TagValue::Floats(vec![10.0])
        );
        assert!(try_reserve_vec_budgeted(&mut Vec::<u64>::new(), usize::MAX, 8).is_err());

        // 8. Close remaining --lib paths: rational zero-den errors, deferred off_guard OOM,
        //    empty-dir ensure_ifd_strile_arrays, Tiles->Strips tag replacement, CustomIo/FaultyIo<MemIo>
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                TagValue::SRationals(vec![SRational::new(-1, 0)]),
                reg.find_field(tag_ids::XRESOLUTION, None),
                &tracker,
            )
            .is_err()
        );
        let mut srat_info = reg.find_field(tag_ids::XRESOLUTION, None).unwrap().clone();
        srat_info.data_type = TiffDataType::SRational;
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                TagValue::Rationals(vec![Rational::new(u32::MAX, 0)]),
                Some(&srat_info),
                &tracker,
            )
            .is_err()
        );

        let mut empty_wr = IfdFile::open(
            crate::io::MemIo::from_vec(b"II\x2a\x00\0\0\0\0".to_vec()),
            true,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        assert!(
            load_ifd_file_into_state(&empty_wr, FieldDomain::Main, &opts, &mode_r, 8, &mut reg,)
                .is_err()
        );
        assert!(ensure_ifd_strile_arrays(&mut empty_wr, false, 1).is_err());

        let mut tile_then_strip = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &opts,
        )
        .unwrap();
        tile_then_strip
            .set_tag(ifd_tag::TILE_OFFSETS, IfdTagValue::Long(vec![16]))
            .unwrap();
        tile_then_strip
            .set_tag(ifd_tag::TILE_BYTE_COUNTS, IfdTagValue::Long(vec![8]))
            .unwrap();
        sync_state_to_ifd_file(&bt_store, &bt_l, false, true, &mut tile_then_strip).unwrap();
        assert!(
            !tile_then_strip
                .state()
                .current_ifd()
                .unwrap()
                .contains(ifd_tag::TILE_OFFSETS)
        );
        assert!(
            !tile_then_strip
                .state()
                .current_ifd()
                .unwrap()
                .contains(ifd_tag::TILE_BYTE_COUNTS)
        );

        // Deferred off_guard OOM in ensure_deferred_striles_loaded
        let off_16_opts = OpenOptions {
            max_single_mem_alloc: Some(16),
            max_cumulated_mem_alloc: Some(64),
            ..opts.clone()
        };
        let mut wr_off16 = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &off_16_opts,
        )
        .unwrap();
        wr_off16
            .set_tag(
                ifd_tag::STRIP_OFFSETS,
                IfdTagValue::Long(vec![100, 110, 120, 130]),
            )
            .unwrap();
        let mut dl_off16 = StrileLayout::new_stripped(4, 4, 1, 8, 1);
        dl_off16.arrays.defer().unwrap();
        let mut s_off16 = TagStore::default();
        assert_alloc_limit(ensure_deferred_striles_loaded(
            &wr_off16,
            &mode_rd,
            &mut s_off16,
            &mut reg,
            &mut dl_off16,
        ));

        // Cover CustomIo & FaultyIo<MemIo> instantiations in --lib
        let ro_bytes_shared = ool_bytes;
        let mut fio = IfdFile::open(
            crate::io::FaultyIo::new(crate::io::MemIo::from_vec(ro_bytes_shared.clone())),
            true,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dl_f = StrileLayout::new_stripped(4, 4, 1, 8, 1);
        dl_f.arrays.defer().unwrap();
        let mut s_f = TagStore::default();
        assert!(
            ensure_deferred_striles_loaded(&fio, &mode_rd, &mut s_f, &mut reg, &mut dl_f).is_ok()
        );
        sync_state_to_ifd_file(&bt_store, &bt_l, false, true, &mut fio).unwrap();

        let cio_ro = IfdFile::open(
            crate::io::CustomIo::from_reader(std::io::Cursor::new(ro_bytes_shared.clone())),
            false,
            &opts,
            &IfdReadOptions {
                defer_strile_load: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dl_c = StrileLayout::new_stripped(4, 4, 1, 8, 1);
        dl_c.arrays.defer().unwrap();
        let mut s_c = TagStore::default();
        assert!(
            ensure_deferred_striles_loaded(&cio_ro, &mode_rd, &mut s_c, &mut reg, &mut dl_c)
                .is_ok()
        );
        let shared_buf = std::sync::Arc::new(std::sync::Mutex::new(ro_bytes_shared));
        let b_r = std::sync::Arc::clone(&shared_buf);
        let b_l = std::sync::Arc::clone(&shared_buf);
        let b_w = std::sync::Arc::clone(&shared_buf);
        let b_t = std::sync::Arc::clone(&shared_buf);
        let mut cio_rw = IfdFile::open(
            crate::io::CustomIo::from_callbacks(
                move |off, out| {
                    let g = b_r.lock().unwrap();
                    let s = usize::try_from(off).unwrap();
                    out.copy_from_slice(&g[s..s + out.len()]);
                    Ok(())
                },
                move || Ok(u64::try_from(b_l.lock().unwrap().len()).unwrap()),
            )
            .with_writer(move |off, data| {
                let mut g = b_w.lock().unwrap();
                let s = usize::try_from(off).unwrap();
                if s + data.len() > g.len() {
                    g.resize(s + data.len(), 0);
                }
                g[s..s + data.len()].copy_from_slice(data);
                Ok(())
            })
            .with_truncate(move |len| {
                b_t.lock().unwrap().resize(usize::try_from(len).unwrap(), 0);
                Ok(())
            })
            .with_flush(|| Ok(())),
            true,
            &opts,
            &IfdReadOptions::default(),
        )
        .unwrap();
        sync_state_to_ifd_file(&bt_store, &bt_l, false, true, &mut cio_rw).unwrap();
        cio_rw.checkpoint_directory().unwrap();
        let rw_len = cio_rw.io().len().unwrap();
        let mut hdr = [0u8; 4];
        cio_rw.io().read_at(0, &mut hdr).unwrap();
        cio_rw.io_mut().write_at(0, &[0x49, 0x49]).unwrap();
        cio_rw.io_mut().write_at(rw_len, &[1, 2, 3, 4]).unwrap();
        cio_rw.io_mut().truncate(rw_len).unwrap();
        cio_rw.io_mut().flush().unwrap();

        // Undefined coercion rejections in coerce_rational_budgeted / coerce_srational_budgeted
        let xres_info = reg.find_field(tag_ids::XRESOLUTION, None);
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                TagValue::Undefined(vec![1]),
                xres_info,
                &tracker,
            )
            .is_err()
        );
        assert!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                TagValue::Undefined(vec![1]),
                Some(&srat_info),
                &tracker,
            )
            .is_err()
        );

        // Direct count=usize::MAX OOM checks across all coerce_*_budgeted helpers
        assert_alloc_limit(coerce_unsigned_budgeted::<u16>(
            &TagValue::Shorts(vec![1]),
            usize::MAX,
            16,
            258,
            u64_to_u16_opt,
        ));
        assert_alloc_limit(coerce_to_u64_budgeted(
            &TagValue::Long8s(vec![1]),
            usize::MAX,
            16,
            273,
        ));
        assert_alloc_limit(coerce_signed_budgeted::<i16>(
            &TagValue::SShorts(vec![1]),
            usize::MAX,
            16,
            65001,
            i64_to_i16_opt,
        ));
        assert_alloc_limit(coerce_to_i64_budgeted(
            &TagValue::SLong8s(vec![1]),
            usize::MAX,
            16,
            65002,
        ));
        assert_alloc_limit(coerce_f32_budgeted(
            &TagValue::Floats(vec![1.0]),
            usize::MAX,
            16,
            65003,
        ));
        assert_alloc_limit(coerce_f64_budgeted(
            &TagValue::Doubles(vec![1.0]),
            usize::MAX,
            16,
            65004,
        ));
        assert_alloc_limit(coerce_rational_budgeted(
            &TagValue::Shorts(vec![1]),
            usize::MAX,
            16,
            282,
        ));
        assert_alloc_limit(coerce_srational_budgeted(
            &TagValue::SShorts(vec![-1]),
            usize::MAX,
            16,
            65005,
        ));

        // ensure_ifd_strile_arrays try_reserve_vec_budgeted OOM on uncapped IfdFile
        let unlim_opts = OpenOptions {
            max_single_mem_alloc: None,
            max_cumulated_mem_alloc: None,
            ..opts
        };
        let mut unlim_rw = IfdFile::create(
            crate::io::MemIo::new(),
            ContainerFormat::classic_le(),
            &unlim_opts,
        )
        .unwrap();
        assert_alloc_limit(ensure_ifd_strile_arrays(&mut unlim_rw, false, 1usize << 59));
    }

    #[test]
    fn test_tag_sync_lib_remaining_branches() {
        let opts = OpenOptions::default();
        let tracker = AllocTracker::new(&opts);
        let mut reg = FieldRegistry::full();

        // RasterOpenMode::parse flags '4', 'l', 'M' and invalid prefix
        assert!(RasterOpenMode::parse("z", &opts).is_err());
        let parsed = RasterOpenMode::parse("r4lM", &opts).unwrap();
        assert_eq!(parsed.bigtiff, Some(false));
        assert_eq!(parsed.byte_order, Some(ByteOrder::Little));
        assert!(!parsed.disable_mmap);

        // ifd_value_to_tag_value remaining variants
        assert_eq!(
            ifd_value_to_tag_value(
                ifd_tag::SOFTWARE,
                &IfdTagValue::Ascii(b"hi\0".to_vec()),
                None
            ),
            TagValue::Ascii(String::from("hi"))
        );
        assert_eq!(
            ifd_value_to_tag_value(65400, &IfdTagValue::SByte(vec![-1]), None),
            TagValue::SBytes(vec![-1])
        );
        assert_eq!(
            ifd_value_to_tag_value(65401, &IfdTagValue::SShort(vec![-2]), None),
            TagValue::SShorts(vec![-2])
        );
        assert_eq!(
            ifd_value_to_tag_value(65402, &IfdTagValue::SLong(vec![-3]), None),
            TagValue::SLongs(vec![-3])
        );
        assert_eq!(
            ifd_value_to_tag_value(65403, &IfdTagValue::Ifd(vec![4]), None),
            TagValue::Ifds(vec![4])
        );
        assert_eq!(
            ifd_value_to_tag_value(65404, &IfdTagValue::SLong8(vec![-5]), None),
            TagValue::SLong8s(vec![-5])
        );
        assert_eq!(
            ifd_value_to_tag_value(65405, &IfdTagValue::Ifd8(vec![6]), None),
            TagValue::Ifd8s(vec![6])
        );

        // tag_value_to_ifd_value remaining variants + Classic/pointer/overflow errors
        let classic = ContainerFormat::classic_le();
        let bigtiff = ContainerFormat::bigtiff_le();
        assert!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::SUBIFD).unwrap(),
                &TagValue::Shorts(vec![1]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .is_err()
        );
        assert!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::SUBIFD).unwrap(),
                &TagValue::Ifd8s(vec![u64::from(u32::MAX) + 1]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .is_err()
        );
        assert_eq!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::SUBIFD).unwrap(),
                &TagValue::Ifds(vec![16]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Ifd(vec![16])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::INKNAMES).unwrap(),
                &TagValue::MultiAscii(Vec::new()),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Ascii(vec![0])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::INKNAMES).unwrap(),
                &TagValue::MultiAscii(vec![String::from("a"), String::from("b")]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Ascii(b"a\0b\0".to_vec())
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65410,
                &TagValue::Bytes(vec![1]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Byte(vec![1])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                ifd_tag::SOFTWARE,
                &TagValue::Ascii(String::from("ab")),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Ascii(b"ab\0".to_vec())
        );
        assert_eq!(
            tag_value_to_ifd_value(
                u16::try_from(tag_ids::XRESOLUTION).unwrap(),
                &TagValue::Rationals(vec![Rational::new(72, 1)]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Rational(vec![(72, 1)])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65411,
                &TagValue::SBytes(vec![-1]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::SByte(vec![-1])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65412,
                &TagValue::SShorts(vec![-2]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::SShort(vec![-2])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65413,
                &TagValue::SLongs(vec![-3]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::SLong(vec![-3])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65414,
                &TagValue::SRationals(vec![SRational::new(-3, 2)]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::SRational(vec![(-3, 2)])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65415,
                &TagValue::Floats(vec![1.5]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Float(vec![1.5])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65416,
                &TagValue::Doubles(vec![2.5]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Double(vec![2.5])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65417,
                &TagValue::Ifds(vec![8]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Ifd(vec![8])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65417,
                &TagValue::Ifds(vec![8]),
                1,
                PerSampleMode::Merged,
                bigtiff,
            )
            .unwrap(),
            IfdTagValue::Ifd8(vec![8])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65418,
                &TagValue::Long8s(vec![9]),
                1,
                PerSampleMode::Merged,
                bigtiff,
            )
            .unwrap(),
            IfdTagValue::Long8(vec![9])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65419,
                &TagValue::SLong8s(vec![-9]),
                1,
                PerSampleMode::Merged,
                bigtiff,
            )
            .unwrap(),
            IfdTagValue::SLong8(vec![-9])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65420,
                &TagValue::Ifd8s(vec![10]),
                1,
                PerSampleMode::Merged,
                bigtiff,
            )
            .unwrap(),
            IfdTagValue::Ifd8(vec![10])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                65421,
                &TagValue::Undefined(vec![7]),
                1,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Undefined(vec![7])
        );
        assert_eq!(
            tag_value_to_ifd_value(
                ifd_tag::BITS_PER_SAMPLE,
                &TagValue::Shorts(vec![8]),
                2,
                PerSampleMode::Merged,
                classic,
            )
            .unwrap(),
            IfdTagValue::Short(vec![8, 8])
        );

        // tag_value_to_codec_option & codec_option_to_tag_value remaining arms
        assert_eq!(
            tag_value_to_codec_option(
                tag_ids::STRIPOFFSETS,
                &TagValue::Long8s(vec![u64::from(u32::MAX) + 1])
            ),
            Some(CodecOptionValue::U64(u64::from(u32::MAX) + 1))
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::LERC_PARAMETERS, &TagValue::Longs(vec![1, 2])),
            Some(CodecOptionValue::U64(1 | (2u64 << 32)))
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::LERC_PARAMETERS, &TagValue::Shorts(vec![3, 4])),
            Some(CodecOptionValue::U64(3 | (4u64 << 32)))
        );
        assert_eq!(
            tag_value_to_codec_option(tag_ids::LERC_PARAMETERS, &TagValue::Long8s(vec![5, 6])),
            Some(CodecOptionValue::U64(5 | (6u64 << 32)))
        );
        assert_eq!(
            tag_value_to_codec_option(65422, &TagValue::Bytes(vec![1, 2])),
            Some(CodecOptionValue::Bytes(vec![1, 2]))
        );
        assert_eq!(
            codec_option_to_tag_value(tag_ids::SGILOGDATAFMT, &CodecOptionValue::I32(2)),
            Some(TagValue::Shorts(vec![2]))
        );
        assert_eq!(
            codec_option_to_tag_value(tag_ids::PIXARLOGDATAFMT, &CodecOptionValue::I32(-1)),
            Some(TagValue::SLongs(vec![-1]))
        );
        assert_eq!(
            codec_option_to_tag_value(65423, &CodecOptionValue::U64(99)),
            Some(TagValue::Long8s(vec![99]))
        );
        assert_eq!(
            codec_option_to_tag_value(65424, &CodecOptionValue::F64(1.5)),
            Some(TagValue::Doubles(vec![1.5]))
        );
        assert_eq!(
            codec_option_to_tag_value(
                tag_ids::LERC_PARAMETERS,
                &CodecOptionValue::Bytes(vec![1, 0, 0, 0, 2, 0, 0, 0])
            ),
            Some(TagValue::Longs(vec![1, 2]))
        );
        assert_eq!(
            codec_option_to_tag_value(
                tag_ids::JPEGTABLES,
                &CodecOptionValue::Bytes(vec![0xff, 0xd8])
            ),
            Some(TagValue::Undefined(vec![0xff, 0xd8]))
        );
        assert_eq!(
            codec_option_to_tag_value(tag_ids::FAXFILLFUNC, &CodecOptionValue::FaxFillFunc(None)),
            None
        );

        // coerce_f64_budgeted on Doubles, coerce Undefined<-Bytes & Ascii<-Ascii
        assert_eq!(
            coerce_f64_budgeted(&TagValue::Doubles(vec![2.5]), 1, 8, 65425).unwrap(),
            vec![2.5]
        );
        let undef_info = reg.find_field(tag_ids::JPEGTABLES, None);
        assert_eq!(
            coerce_tag_value_for_field_budgeted(
                u16::try_from(tag_ids::JPEGTABLES).unwrap(),
                TagValue::Bytes(vec![1, 2]),
                undef_info,
                &tracker,
            )
            .unwrap()
            .0,
            TagValue::Undefined(vec![1, 2])
        );
        let soft_info = reg.find_field(tag_ids::SOFTWARE, None);
        assert_eq!(
            coerce_tag_value_for_field_budgeted(
                ifd_tag::SOFTWARE,
                TagValue::Ascii(String::from("ok")),
                soft_info,
                &tracker,
            )
            .unwrap()
            .0,
            TagValue::Ascii(String::from("ok"))
        );

        // validate_and_load_strile_arrays ImageLength == 0 & bcs == None multi-strip variants
        let mut store = TagStore::default();
        let mut bad_h = StrileLayout::new_stripped(4, 0, 1, 8, 4);
        assert_invalid_dims(validate_and_load_strile_arrays(
            &mut bad_h,
            FieldDomain::Main,
            &parsed,
            256,
            false,
            vec![16],
            Some(vec![16]),
            &mut store,
            &mut reg,
            &tracker,
        ));
        let mut ms_uncomp = StrileLayout::new_stripped(4, 4, 1, 8, 2);
        assert!(
            !validate_and_load_strile_arrays(
                &mut ms_uncomp,
                FieldDomain::Main,
                &parsed,
                256,
                false,
                vec![0, 16],
                None,
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );
        assert_eq!(ms_uncomp.arrays.try_byte_counts().unwrap(), &[0, 8]);
        let mut ms_comp =
            StrileLayout::new_stripped(4, 4, 1, 8, 2).with_compression(compression::LZW);
        assert!(
            !validate_and_load_strile_arrays(
                &mut ms_comp,
                FieldDomain::Main,
                &parsed,
                256,
                false,
                vec![16, 32],
                None,
                &mut store,
                &mut reg,
                &tracker,
            )
            .unwrap()
        );

        // validate_and_stage_layout_tag error paths & sync_layout_from_store non-uniform BPS
        let mut l = StrileLayout::default();
        let mut fo = FillOrder::Msb2Lsb;
        let mut sf = SampleFormat::Uint;
        let mut pr = PredictorKind::None;
        let ascii_v = TagValue::Ascii(String::from("bad"));
        for (t, v) in [
            (tag_ids::IMAGEWIDTH, TagValue::Longs(vec![0])),
            (tag_ids::IMAGELENGTH, TagValue::Longs(vec![0])),
            (tag_ids::IMAGEDEPTH, TagValue::Longs(vec![0])),
            (tag_ids::TILEWIDTH, TagValue::Longs(vec![15])),
            (tag_ids::TILELENGTH, TagValue::Longs(vec![15])),
            (tag_ids::TILEDEPTH, TagValue::Longs(vec![0])),
            (tag_ids::ROWSPERSTRIP, ascii_v.clone()),
            (tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![0])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8, 16])),
            (tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![0])),
            (tag_ids::COMPRESSION, ascii_v.clone()),
            (tag_ids::PHOTOMETRIC, ascii_v.clone()),
            (tag_ids::PLANARCONFIG, ascii_v.clone()),
            (tag_ids::FILLORDER, ascii_v.clone()),
            (tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![1, 3])),
            (tag_ids::SAMPLEFORMAT, ascii_v.clone()),
            (tag_ids::PREDICTOR, ascii_v),
            (tag_ids::YCBCRSUBSAMPLING, TagValue::Shorts(vec![2])),
            (tag_ids::YCBCRSUBSAMPLING, TagValue::SLongs(vec![-1, 2])),
        ] {
            assert!(
                validate_and_stage_layout_tag(t, &v, &mut l, &mut fo, &mut sf, &mut pr).is_err()
            );
        }
        let mut ok_td = StrileLayout::default();
        assert!(
            validate_and_stage_layout_tag(
                tag_ids::TILEDEPTH,
                &TagValue::Longs(vec![2]),
                &mut ok_td,
                &mut fo,
                &mut sf,
                &mut pr,
            )
            .is_ok()
        );
        assert_eq!(ok_td.tile_depth, 2);

        // build_strile_tag_value: !is_allocated, BigTIFF, Classic >u32::MAX fallback, unknown tag
        let unalloc = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        assert_eq!(
            build_strile_tag_value(&unalloc, tag_ids::STRIPOFFSETS, false),
            None
        );
        let mut huge_off = StrileLayout::new_stripped(4, 4, 1, 8, 4);
        huge_off
            .arrays
            .load(vec![u64::from(u32::MAX) + 8], vec![16], 1)
            .unwrap();
        assert_eq!(
            build_strile_tag_value(&huge_off, tag_ids::STRIPOFFSETS, true),
            Some(TagValue::Long8s(vec![u64::from(u32::MAX) + 8]))
        );
        assert_eq!(
            build_strile_tag_value(&huge_off, tag_ids::STRIPOFFSETS, false),
            Some(TagValue::Long8s(vec![u64::from(u32::MAX) + 8]))
        );
        assert_eq!(
            build_strile_tag_value(&huge_off, tag_ids::IMAGEWIDTH, false),
            None
        );

        // load_ifd_into_state: has_multi_persample=true with 1-elem MINSAMPLEVALUE + invalid tag
        let mut ms_ifd = Ifd::default();
        ms_ifd.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        ms_ifd.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        ms_ifd.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
        ms_ifd.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![32]));
        ms_ifd.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]));
        ms_ifd.set(
            u16::try_from(tag_ids::MINSAMPLEVALUE).unwrap(),
            IfdTagValue::Short(vec![1]),
        );
        ms_ifd.set(
            u16::try_from(tag_ids::MAXSAMPLEVALUE).unwrap(),
            IfdTagValue::Short(vec![10, 20]),
        );
        let ms_loaded = load_ifd_into_state(
            &ms_ifd,
            FieldDomain::Main,
            &opts,
            &parsed,
            64,
            &mut reg,
            &tracker,
        )
        .unwrap();
        assert_eq!(
            ms_loaded.store.get_field(tag_ids::MINSAMPLEVALUE),
            Some(&TagValue::Shorts(vec![1, 1]))
        );

        let mut nu_bps = Ifd::default();
        nu_bps.set(ifd_tag::IMAGE_WIDTH, IfdTagValue::Long(vec![4]));
        nu_bps.set(ifd_tag::IMAGE_LENGTH, IfdTagValue::Long(vec![4]));
        nu_bps.set(ifd_tag::STRIP_OFFSETS, IfdTagValue::Long(vec![16]));
        nu_bps.set(ifd_tag::STRIP_BYTE_COUNTS, IfdTagValue::Long(vec![32]));
        nu_bps.set(ifd_tag::SAMPLES_PER_PIXEL, IfdTagValue::Short(vec![2]));
        nu_bps.set(ifd_tag::BITS_PER_SAMPLE, IfdTagValue::Short(vec![8, 16]));
        assert!(
            load_ifd_into_state(
                &nu_bps,
                FieldDomain::Main,
                &opts,
                &parsed,
                64,
                &mut reg,
                &tracker
            )
            .is_err()
        );

        // Zero-alloc match comparator, rollback, and pointer tag branches.
        assert!(multi_ascii_matches_bytes(&[], &[0]));
        assert!(!multi_ascii_matches_bytes(&[], &[1]));
        assert!(!multi_ascii_matches_bytes(
            &[String::from("a\0b")],
            b"a\0b\0"
        ));
        assert!(!multi_ascii_matches_bytes(&[String::from("a")], b"ab\0"));
        assert!(!multi_ascii_matches_bytes(&[String::from("a")], b"a"));
        assert!(!multi_ascii_matches_bytes(&[String::from("a")], b"a\0x\0"));

        assert!(pointer_tag_matches(
            &IfdTagValue::Long8(vec![16]),
            &TagValue::Ifds(vec![16]),
            true,
            true
        ));
        assert!(pointer_tag_matches(
            &IfdTagValue::Ifd8(vec![16]),
            &TagValue::Longs(vec![16]),
            false,
            true
        ));
        assert!(pointer_tag_matches(
            &IfdTagValue::Ifd8(vec![16]),
            &TagValue::Ifd8s(vec![16]),
            false,
            true
        ));
        assert!(pointer_tag_matches(
            &IfdTagValue::Ifd(vec![16]),
            &TagValue::Ifds(vec![16]),
            false,
            false
        ));
        assert!(pointer_tag_matches(
            &IfdTagValue::Long(vec![16]),
            &TagValue::Long8s(vec![16]),
            true,
            false
        ));
        assert!(pointer_tag_matches(
            &IfdTagValue::Ifd(vec![16]),
            &TagValue::Ifd8s(vec![16]),
            false,
            false
        ));
        assert!(!pointer_tag_matches(
            &IfdTagValue::Short(vec![16]),
            &TagValue::Ifds(vec![16]),
            false,
            false
        ));

        assert!(ifd_tag_matches_store_value(
            &IfdTagValue::Ifd(vec![10]),
            65_420,
            &TagValue::Ifds(vec![10]),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(ifd_tag_matches_store_value(
            &IfdTagValue::Ifd8(vec![10]),
            65_420,
            &TagValue::Ifds(vec![10]),
            1,
            PerSampleMode::Merged,
            bigtiff,
        ));
        assert!(!ifd_tag_matches_store_value(
            &IfdTagValue::Long(vec![10]),
            65_420,
            &TagValue::Shorts(vec![10]),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(ifd_tag_matches_store_value(
            &IfdTagValue::Ascii(b"abc\0".to_vec()),
            u16::try_from(tag_ids::IMAGEDESCRIPTION).unwrap(),
            &TagValue::Ascii(String::from("abc")),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(!ifd_tag_matches_store_value(
            &IfdTagValue::Ascii(b"a\0b\0".to_vec()),
            u16::try_from(tag_ids::IMAGEDESCRIPTION).unwrap(),
            &TagValue::Ascii(String::from("a\0b")),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(!ifd_tag_matches_store_value(
            &IfdTagValue::Ascii(b"abc".to_vec()),
            u16::try_from(tag_ids::IMAGEDESCRIPTION).unwrap(),
            &TagValue::Ascii(String::from("abc")),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(ifd_tag_matches_store_value(
            &IfdTagValue::Ascii(b"R\xe9seau|WGS 84|\0".to_vec()),
            34_737,
            &TagValue::Ascii(String::from("R\u{FFFD}seau|WGS 84|")),
            1,
            PerSampleMode::Merged,
            classic,
        ));
        assert!(!ifd_tag_matches_store_value(
            &IfdTagValue::Ascii(b"R\xe9seau|WGS 84|\0".to_vec()),
            34_737,
            &TagValue::Ascii(String::from("Reseau|WGS 84|")),
            1,
            PerSampleMode::Merged,
            classic,
        ));

        // direct_payload set_field_from_ifd failure rollback in load_one_ifd_tag (critical & non-critical).
        let tracker_arc = std::sync::Arc::new(AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(1024),
            ..OpenOptions::default()
        }));
        let mut bad_store = TagStore::new(FieldDomain::Main);
        let mut payload_res = OwnedAllocReservation::zero(std::sync::Arc::clone(&tracker_arc));
        let mut live_res = Vec::new();
        let bad_crit = IfdTagValue::Long(vec![16, 32]);
        assert!(
            load_one_ifd_tag(
                u16::try_from(tag_ids::TILELENGTH).unwrap(),
                &bad_crit,
                FieldDomain::Main,
                false,
                &mut bad_store,
                &mut reg,
                tracker_arc.as_ref(),
                true,
                4,
                &mut live_res,
                &mut payload_res,
            )
            .is_err()
        );
        assert_eq!(payload_res.bytes(), 0);
        let bad_noncrit = IfdTagValue::Rational(vec![(1, 2)]); // count=1 != expected 2, 8 B > 4
        load_one_ifd_tag(
            u16::try_from(tag_ids::WHITEPOINT).unwrap(),
            &bad_noncrit,
            FieldDomain::Main,
            false,
            &mut bad_store,
            &mut reg,
            tracker_arc.as_ref(),
            true,
            4,
            &mut live_res,
            &mut payload_res,
        )
        .unwrap();
        assert_eq!(payload_res.bytes(), 0);

        // sync_state_to_ifd_file skips strile tags stored in TagStore when sync_non_strile_tags is true.
        bad_store
            .set_field(&mut reg, tag_ids::STRIPOFFSETS, TagValue::Longs(vec![8]))
            .unwrap();
        let mut skip_ifd = IfdFile::create(MemIo::new(), classic, &OpenOptions::default()).unwrap();
        sync_state_to_ifd_file(
            &bad_store,
            &StrileLayout::new_stripped(4, 4, 1, 8, 4),
            true,
            false,
            &mut skip_ifd,
        )
        .unwrap();
        assert!(
            skip_ifd
                .current_ifd()
                .unwrap()
                .get(ifd_tag::STRIP_OFFSETS)
                .is_none()
        );
    }
}
