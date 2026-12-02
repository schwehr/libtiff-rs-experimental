// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Typed TIFF tag value representation, `RATIONAL`/`SRATIONAL` safe math,
//! multi-NUL `ASCII` (`InkNames`), `PERSAMPLE` (`MERGED`/`MULTI`) support,
//! `TagStore` (`get_field`, `get_field_defaulted`, `set_field`, `unset_field`),
//! and binary serialization/deserialization.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use crate::common::{AllocTracker, ByteOrder, HeaderKind, TiffDataType};

use crate::tags::catalog::tag_ids;
use crate::tags::registry::FieldRegistry;
use crate::tags::types::{
    FieldCount, FieldDomain, FieldInfo, Result, TiffError, can_promote_on_read,
    container_write_type,
};

/// Unsigned TIFF `RATIONAL` (`5`) fraction (`numerator / denominator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    /// Unsigned numerator.
    pub num: u32,
    /// Unsigned denominator (may be `0` in malformed files; handled safely without panic).
    pub den: u32,
}

impl Rational {
    /// Creates a new [`Rational`].
    #[must_use]
    pub const fn new(num: u32, den: u32) -> Self {
        Self { num, den }
    }

    /// Returns `true` when `den == 0`.
    #[must_use]
    pub const fn is_zero_denominator(self) -> bool {
        self.den == 0
    }

    /// Converts to `f64`, returning an error when `den == 0`.
    pub fn to_f64(self) -> Result<f64> {
        if self.den == 0 {
            return Err(TiffError::InvalidParameter(
                "rational denominator is zero".into(),
            ));
        }
        Ok(f64::from(self.num) / f64::from(self.den))
    }

    /// Converts to `f64`, safely returning `0.0` when `den == 0`.
    #[must_use]
    pub fn to_f64_or_zero(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            f64::from(self.num) / f64::from(self.den)
        }
    }

    /// Converts to `f32`, returning an error when `den == 0`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_f32(self) -> Result<f32> {
        self.to_f64().map(|v| v as f32)
    }

    /// Converts to `f32`, safely returning `0.0` when `den == 0`.
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub fn to_f32_or_zero(self) -> f32 {
        self.to_f64_or_zero() as f32
    }

    /// Approximates a non-negative finite `f64` as a [`Rational`] using continued fractions.
    pub fn from_f64(value: f64) -> Result<Self> {
        if !value.is_finite() || value < 0.0 {
            return Err(TiffError::InvalidParameter(format!(
                "invalid unsigned rational float value {value}"
            )));
        }
        let (num, den) = approximate_rational(value, 1_000_000)?;
        Ok(Self { num, den })
    }
}

fn approximate_rational(value: f64, max_den: u32) -> Result<(u32, u32)> {
    if value == 0.0 {
        return Ok((0, 1));
    }
    if value > f64::from(u32::MAX) {
        return Err(TiffError::Overflow("rational float exceeds u32::MAX"));
    }
    let mut x = value;
    let mut h0: u64 = 0;
    let mut h1: u64 = 1;
    let mut k0: u64 = 1;
    let mut k1: u64 = 0;
    let max_d = u64::from(max_den);
    let max_n = u64::from(u32::MAX);

    for _ in 0..32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let a = x.floor() as u64;
        let h2 = a.saturating_mul(h1).saturating_add(h0);
        let k2 = a.saturating_mul(k1).saturating_add(k0);
        if k2 > max_d || h2 > max_n {
            break;
        }
        h0 = h1;
        h1 = h2;
        k0 = k1;
        k1 = k2;
        #[allow(clippy::cast_precision_loss)]
        let frac = x - (a as f64);
        if frac.abs() < 1e-12 {
            break;
        }
        x = 1.0 / frac;
    }

    #[allow(clippy::cast_possible_truncation)]
    Ok((h1 as u32, k1.max(1) as u32))
}

/// Signed TIFF `SRATIONAL` (`10`) fraction (`numerator / denominator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SRational {
    /// Signed numerator.
    pub num: i32,
    /// Signed denominator (may be `0` in malformed files; handled safely without panic).
    pub den: i32,
}

impl SRational {
    /// Creates a new [`SRational`].
    #[must_use]
    pub const fn new(num: i32, den: i32) -> Self {
        Self { num, den }
    }

    /// Returns `true` when `den == 0`.
    #[must_use]
    pub const fn is_zero_denominator(self) -> bool {
        self.den == 0
    }

    /// Converts to `f64`, returning an error when `den == 0`.
    pub fn to_f64(self) -> Result<f64> {
        if self.den == 0 {
            return Err(TiffError::InvalidParameter(
                "signed rational denominator is zero".into(),
            ));
        }
        Ok(f64::from(self.num) / f64::from(self.den))
    }

    /// Converts to `f64`, safely returning `0.0` when `den == 0`.
    #[must_use]
    pub fn to_f64_or_zero(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            f64::from(self.num) / f64::from(self.den)
        }
    }

    /// Converts to `f32`, returning an error when `den == 0`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_f32(self) -> Result<f32> {
        self.to_f64().map(|v| v as f32)
    }

    /// Converts to `f32`, safely returning `0.0` when `den == 0`.
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub fn to_f32_or_zero(self) -> f32 {
        self.to_f64_or_zero() as f32
    }

    /// Approximates a finite `f64` as an [`SRational`] using continued fractions.
    pub fn from_f64(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(TiffError::InvalidParameter(format!(
                "invalid signed rational float value {value}"
            )));
        }
        let neg = value < 0.0;
        let (num_u, den_u) = approximate_rational(value.abs(), 1_000_000)?;
        let num_i =
            i32::try_from(num_u).map_err(|_| TiffError::Overflow("signed rational numerator"))?;
        #[allow(clippy::cast_possible_wrap)]
        let den_i = den_u as i32;
        Ok(Self {
            num: if neg { -num_i } else { num_i },
            den: den_i,
        })
    }
}

/// Parses a single NUL-terminated TIFF `ASCII` byte slice, stripping trailing NUL bytes.
#[must_use]
pub fn parse_single_ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Encodes a single TIFF `ASCII` string with a trailing NUL byte.
#[must_use]
pub fn encode_single_ascii(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 1);
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    out
}

fn checked_multi_ascii_bytes(seg_count: usize, slice_len: usize) -> Result<u64> {
    let header_bytes = checked_elem_bytes(seg_count, size_of::<String>())?;
    header_bytes
        .checked_add(u64::try_from(slice_len).unwrap_or(u64::MAX))
        .ok_or(TiffError::Overflow("MultiAscii byte size"))
}

/// Parses a multi-NUL TIFF `ASCII` byte buffer (such as `InkNames`, tag `333`),
/// enforcing `tracker` limits and fallible `try_reserve_exact` allocations.
pub fn parse_multi_ascii_budgeted(
    bytes: &[u8],
    tracker: Option<&AllocTracker>,
) -> Result<Vec<String>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let slice = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    if slice.is_empty() {
        return Ok(Vec::new());
    }
    let mut seg_count = 1usize;
    for &b in slice {
        if b == 0 {
            seg_count += 1;
        }
    }
    let total_bytes = checked_multi_ascii_bytes(seg_count, slice.len())?;
    let _guard = tracker.map(|t| t.try_alloc(total_bytes)).transpose()?;

    let mut out = try_alloc_vec_for_slice::<String>(seg_count)?;
    for part in slice.split(|&b| b == 0) {
        let s = match String::from_utf8_lossy(part) {
            Cow::Borrowed(valid) => {
                let mut buf = try_alloc_vec_for_slice::<u8>(valid.len())?;
                buf.extend_from_slice(valid.as_bytes());
                String::from_utf8(buf).expect("Cow::Borrowed slice is valid UTF-8")
            }
            Cow::Owned(owned) => owned,
        };
        out.push(s);
    }
    Ok(out)
}

/// Parses a multi-NUL TIFF `ASCII` byte buffer (such as `InkNames`, tag `333`).
#[must_use]
pub fn parse_multi_ascii(bytes: &[u8]) -> Vec<String> {
    parse_multi_ascii_budgeted(bytes, None).unwrap_or_default()
}

/// Encodes a slice of strings into a NUL-delimited, NUL-terminated TIFF `ASCII` byte buffer.
#[must_use]
pub fn encode_multi_ascii(items: &[String]) -> Vec<u8> {
    if items.is_empty() {
        return vec![0];
    }
    let total: usize = items.iter().map(|s| s.len() + 1).sum();
    let mut out = Vec::with_capacity(total);
    for item in items {
        out.extend_from_slice(item.as_bytes());
        out.push(0);
    }
    out
}

/// Behavior for per-sample tags (`TIFFTAG_PERSAMPLE = 65563`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PerSampleMode {
    /// Scalar uniform value across all samples (`PERSAMPLE_MERGED = 0`).
    #[default]
    Merged = 0,
    /// Distinct value per sample (`PERSAMPLE_MULTI = 1`).
    Multi = 1,
}

impl PerSampleMode {
    /// Parses a numeric `PERSAMPLE` mode (`0` or `1`).
    pub const fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            0 => Ok(Self::Merged),
            1 => Ok(Self::Multi),
            _ => Err(TiffError::InvalidTag(u16::MAX)),
        }
    }
}

/// Strongly-typed value stored in a TIFF directory entry.
#[derive(Debug, Clone, PartialEq)]
pub enum TagValue {
    /// `BYTE` (`1`).
    Bytes(Vec<u8>),
    /// Single NUL-terminated `ASCII` (`2`).
    Ascii(String),
    /// Multi-NUL `ASCII` (`2`, e.g., `InkNames`).
    MultiAscii(Vec<String>),
    /// `SHORT` (`3`).
    Shorts(Vec<u16>),
    /// `LONG` (`4`).
    Longs(Vec<u32>),
    /// `RATIONAL` (`5`).
    Rationals(Vec<Rational>),
    /// `SBYTE` (`6`).
    SBytes(Vec<i8>),
    /// `UNDEFINED` (`7`).
    Undefined(Vec<u8>),
    /// `SSHORT` (`8`).
    SShorts(Vec<i16>),
    /// `SLONG` (`9`).
    SLongs(Vec<i32>),
    /// `SRATIONAL` (`10`).
    SRationals(Vec<SRational>),
    /// `FLOAT` (`11`).
    Floats(Vec<f32>),
    /// `DOUBLE` (`12`).
    Doubles(Vec<f64>),
    /// `IFD` (`13`).
    Ifds(Vec<u32>),
    /// `LONG8` (`16`).
    Long8s(Vec<u64>),
    /// `SLONG8` (`17`).
    SLong8s(Vec<i64>),
    /// `IFD8` (`18`).
    Ifd8s(Vec<u64>),
}

impl TagValue {
    /// Returns the canonical [`TiffDataType`] of this value.
    #[must_use]
    pub const fn data_type(&self) -> TiffDataType {
        match self {
            Self::Bytes(_) => TiffDataType::Byte,
            Self::Ascii(_) | Self::MultiAscii(_) => TiffDataType::Ascii,
            Self::Shorts(_) => TiffDataType::Short,
            Self::Longs(_) => TiffDataType::Long,
            Self::Rationals(_) => TiffDataType::Rational,
            Self::SBytes(_) => TiffDataType::SByte,
            Self::Undefined(_) => TiffDataType::Undefined,
            Self::SShorts(_) => TiffDataType::SShort,
            Self::SLongs(_) => TiffDataType::SLong,
            Self::SRationals(_) => TiffDataType::SRational,
            Self::Floats(_) => TiffDataType::Float,
            Self::Doubles(_) => TiffDataType::Double,
            Self::Ifds(_) => TiffDataType::Ifd,
            Self::Long8s(_) => TiffDataType::Long8,
            Self::SLong8s(_) => TiffDataType::SLong8,
            Self::Ifd8s(_) => TiffDataType::Ifd8,
        }
    }

    /// Returns the TIFF IFD entry element count (byte length including NULs for `ASCII`).
    #[must_use]
    pub fn element_count(&self) -> usize {
        match self {
            Self::Bytes(v) | Self::Undefined(v) => v.len(),
            Self::Ascii(s) => s.len() + 1,
            Self::MultiAscii(items) => {
                if items.is_empty() {
                    1
                } else {
                    items.iter().map(|s| s.len() + 1).sum()
                }
            }
            Self::Shorts(v) => v.len(),
            Self::Longs(v) | Self::Ifds(v) => v.len(),
            Self::Rationals(v) => v.len(),
            Self::SBytes(v) => v.len(),
            Self::SShorts(v) => v.len(),
            Self::SLongs(v) => v.len(),
            Self::SRationals(v) => v.len(),
            Self::Floats(v) => v.len(),
            Self::Doubles(v) => v.len(),
            Self::Long8s(v) | Self::Ifd8s(v) => v.len(),
            Self::SLong8s(v) => v.len(),
        }
    }

    /// Returns `true` when the value has zero elements (empty `MultiAscii` still has count 0).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Ascii(_) => false,
            Self::MultiAscii(v) => v.is_empty(),
            _ => self.element_count() == 0,
        }
    }

    /// Serializes this value into raw bytes using `order` and `container` rules.
    pub fn to_bytes(
        &self,
        order: ByteOrder,
        container: HeaderKind,
    ) -> Result<(TiffDataType, usize, Vec<u8>)> {
        let target_dt = container_write_type(self.data_type(), container);
        let mut buf = Vec::new();
        match self {
            Self::Bytes(v) | Self::Undefined(v) => buf.extend_from_slice(v),
            Self::Ascii(s) => buf = encode_single_ascii(s),
            Self::MultiAscii(items) => buf = encode_multi_ascii(items),
            Self::SBytes(v) => buf.extend(v.iter().map(|&x| x.cast_unsigned())),
            Self::Shorts(v) => {
                buf.reserve(v.len() * 2);
                for &x in v {
                    buf.extend_from_slice(&order.write_u16(x));
                }
            }
            Self::SShorts(v) => {
                buf.reserve(v.len() * 2);
                for &x in v {
                    buf.extend_from_slice(&order.write_u16(x.cast_unsigned()));
                }
            }
            Self::Longs(v) | Self::Ifds(v) => {
                buf.reserve(v.len() * 4);
                for &x in v {
                    buf.extend_from_slice(&order.write_u32(x));
                }
            }
            Self::SLongs(v) => {
                buf.reserve(v.len() * 4);
                for &x in v {
                    buf.extend_from_slice(&order.write_u32(x.cast_unsigned()));
                }
            }
            Self::Rationals(v) => {
                buf.reserve(v.len() * 8);
                for r in v {
                    buf.extend_from_slice(&order.write_u32(r.num));
                    buf.extend_from_slice(&order.write_u32(r.den));
                }
            }
            Self::SRationals(v) => {
                buf.reserve(v.len() * 8);
                for r in v {
                    buf.extend_from_slice(&order.write_u32(r.num.cast_unsigned()));
                    buf.extend_from_slice(&order.write_u32(r.den.cast_unsigned()));
                }
            }
            Self::Floats(v) => {
                buf.reserve(v.len() * 4);
                for &x in v {
                    buf.extend_from_slice(&order.write_u32(x.to_bits()));
                }
            }
            Self::Doubles(v) => {
                buf.reserve(v.len() * 8);
                for &x in v {
                    buf.extend_from_slice(&order.write_u64(x.to_bits()));
                }
            }
            Self::Long8s(v) | Self::Ifd8s(v) => {
                if container.is_bigtiff() {
                    buf.reserve(v.len() * 8);
                    for &x in v {
                        buf.extend_from_slice(&order.write_u64(x));
                    }
                } else {
                    buf.reserve(v.len() * 4);
                    for &x in v {
                        let narrowed = u32::try_from(x)
                            .map_err(|_| TiffError::Overflow("64-bit value in Classic TIFF"))?;
                        buf.extend_from_slice(&order.write_u32(narrowed));
                    }
                }
            }
            Self::SLong8s(v) => {
                if container.is_bigtiff() {
                    buf.reserve(v.len() * 8);
                    for &x in v {
                        buf.extend_from_slice(&order.write_u64(x.cast_unsigned()));
                    }
                } else {
                    buf.reserve(v.len() * 4);
                    for &x in v {
                        let narrowed = i32::try_from(x).map_err(|_| {
                            TiffError::Overflow("64-bit signed value in Classic TIFF")
                        })?;
                        buf.extend_from_slice(&order.write_u32(narrowed.cast_unsigned()));
                    }
                }
            }
        }
        let count = self.element_count();
        Ok((target_dt, count, buf))
    }

    /// Deserializes raw IFD entry bytes into a [`TagValue`].
    pub fn from_bytes(
        dt: TiffDataType,
        order: ByteOrder,
        bytes: &[u8],
        is_multi_ascii: bool,
    ) -> Result<Self> {
        let width = usize::from(dt.byte_width());
        if width > 0 && !bytes.len().is_multiple_of(width) {
            return Err(TiffError::CorruptIfd(format!(
                "byte length {} is not a multiple of element width {}",
                bytes.len(),
                width
            )));
        }
        match dt {
            TiffDataType::NoType => Err(TiffError::InvalidDataType(0)),
            TiffDataType::Byte => Ok(Self::Bytes(bytes.to_vec())),
            TiffDataType::Undefined => Ok(Self::Undefined(bytes.to_vec())),
            TiffDataType::Ascii => {
                if is_multi_ascii {
                    Ok(Self::MultiAscii(parse_multi_ascii(bytes)))
                } else {
                    Ok(Self::Ascii(parse_single_ascii(bytes)))
                }
            }
            TiffDataType::SByte => Ok(Self::SBytes(
                bytes.iter().map(|&b| b.cast_signed()).collect(),
            )),
            TiffDataType::Short => Ok(Self::Shorts(
                bytes
                    .chunks_exact(2)
                    .map(|c| order.read_u16([c[0], c[1]]))
                    .collect(),
            )),
            TiffDataType::SShort => Ok(Self::SShorts(
                bytes
                    .chunks_exact(2)
                    .map(|c| order.read_i16([c[0], c[1]]))
                    .collect(),
            )),
            TiffDataType::Long => Ok(Self::Longs(
                bytes
                    .chunks_exact(4)
                    .map(|c| order.read_u32([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            TiffDataType::Ifd => Ok(Self::Ifds(
                bytes
                    .chunks_exact(4)
                    .map(|c| order.read_u32([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            TiffDataType::SLong => Ok(Self::SLongs(
                bytes
                    .chunks_exact(4)
                    .map(|c| order.read_i32([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            TiffDataType::Float => Ok(Self::Floats(
                bytes
                    .chunks_exact(4)
                    .map(|c| order.read_f32([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )),
            TiffDataType::Rational => Ok(Self::Rationals(
                bytes
                    .chunks_exact(8)
                    .map(|c| {
                        Rational::new(
                            order.read_u32([c[0], c[1], c[2], c[3]]),
                            order.read_u32([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect(),
            )),
            TiffDataType::SRational => Ok(Self::SRationals(
                bytes
                    .chunks_exact(8)
                    .map(|c| {
                        SRational::new(
                            order.read_i32([c[0], c[1], c[2], c[3]]),
                            order.read_i32([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect(),
            )),
            TiffDataType::Double => Ok(Self::Doubles(
                bytes
                    .chunks_exact(8)
                    .map(|c| order.read_f64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )),
            TiffDataType::Long8 => Ok(Self::Long8s(
                bytes
                    .chunks_exact(8)
                    .map(|c| order.read_u64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )),
            TiffDataType::SLong8 => Ok(Self::SLong8s(
                bytes
                    .chunks_exact(8)
                    .map(|c| order.read_i64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )),
            TiffDataType::Ifd8 => Ok(Self::Ifd8s(
                bytes
                    .chunks_exact(8)
                    .map(|c| order.read_u64([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect(),
            )),
        }
    }

    /// Extracts scalar or first `u64` value across unsigned integer types.
    #[must_use]
    pub fn first_u64(&self) -> Option<u64> {
        match self {
            Self::Bytes(v) => v.first().copied().map(u64::from),
            Self::Shorts(v) => v.first().copied().map(u64::from),
            Self::Longs(v) | Self::Ifds(v) => v.first().copied().map(u64::from),
            Self::Long8s(v) | Self::Ifd8s(v) => v.first().copied(),
            _ => None,
        }
    }

    /// Extracts `f64` values across numeric and rational types (zero denominator maps to `0.0`).
    #[must_use]
    pub fn to_f64_lossy_vec(&self) -> Option<Vec<f64>> {
        match self {
            Self::Bytes(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::SBytes(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Shorts(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::SShorts(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Longs(v) | Self::Ifds(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::SLongs(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Floats(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Doubles(v) => Some(v.clone()),
            Self::Rationals(v) => Some(v.iter().map(|r| r.to_f64_or_zero()).collect()),
            Self::SRationals(v) => Some(v.iter().map(|r| r.to_f64_or_zero()).collect()),
            #[allow(clippy::cast_precision_loss)]
            Self::Long8s(v) | Self::Ifd8s(v) => Some(v.iter().map(|&x| x as f64).collect()),
            #[allow(clippy::cast_precision_loss)]
            Self::SLong8s(v) => Some(v.iter().map(|&x| x as f64).collect()),
            _ => None,
        }
    }
}

const fn default_tag_mask(tag: u32) -> u32 {
    match tag {
        tag_ids::SUBFILETYPE => 1 << 0,
        tag_ids::BITSPERSAMPLE => 1 << 1,
        tag_ids::COMPRESSION => 1 << 2,
        tag_ids::THRESHHOLDING => 1 << 3,
        tag_ids::FILLORDER => 1 << 4,
        tag_ids::ORIENTATION => 1 << 5,
        tag_ids::SAMPLESPERPIXEL => 1 << 6,
        tag_ids::ROWSPERSTRIP => 1 << 7,
        tag_ids::MINSAMPLEVALUE => 1 << 8,
        tag_ids::MAXSAMPLEVALUE => 1 << 9,
        tag_ids::PLANARCONFIG => 1 << 10,
        tag_ids::RESOLUTIONUNIT => 1 << 11,
        tag_ids::TRANSFERFUNCTION => 1 << 12,
        tag_ids::PREDICTOR => 1 << 13,
        tag_ids::WHITEPOINT => 1 << 14,
        tag_ids::NUMBEROFINKS => 1 << 15,
        tag_ids::DOTRANGE => 1 << 16,
        tag_ids::EXTRASAMPLES => 1 << 17,
        tag_ids::SAMPLEFORMAT => 1 << 18,
        tag_ids::YCBCRCOEFFICIENTS => 1 << 19,
        tag_ids::YCBCRSUBSAMPLING => 1 << 20,
        tag_ids::YCBCRPOSITIONING => 1 << 21,
        tag_ids::REFERENCEBLACKWHITE => 1 << 22,
        tag_ids::GROUP3OPTIONS => 1 << 23,
        tag_ids::GROUP4OPTIONS => 1 << 24,
        tag_ids::MATTEING => 1 << 25,
        tag_ids::DATATYPE => 1 << 26,
        tag_ids::IMAGEDEPTH => 1 << 27,
        tag_ids::TILEDEPTH => 1 << 28,
        _ => 0,
    }
}

#[allow(clippy::cast_possible_truncation)]
const PER_SAMPLE_VALUE_TAGS: [u16; 6] = [
    tag_ids::BITSPERSAMPLE as u16,
    tag_ids::MINSAMPLEVALUE as u16,
    tag_ids::MAXSAMPLEVALUE as u16,
    tag_ids::SAMPLEFORMAT as u16,
    tag_ids::SMINSAMPLEVALUE as u16,
    tag_ids::SMAXSAMPLEVALUE as u16,
];

pub(crate) fn tag_value_estimated_bytes(val: &TagValue) -> u64 {
    match val {
        TagValue::Bytes(_) | TagValue::Undefined(_) | TagValue::SBytes(_) => {
            val.element_count() as u64
        }
        TagValue::Ascii(s) => s.len() as u64,
        TagValue::MultiAscii(items) => items
            .iter()
            .map(|s| (s.len() as u64).saturating_add(size_of::<String>() as u64))
            .sum(),
        TagValue::Shorts(_) | TagValue::SShorts(_) => {
            (val.element_count() as u64).saturating_mul(2)
        }
        TagValue::Longs(_) | TagValue::Ifds(_) | TagValue::SLongs(_) | TagValue::Floats(_) => {
            (val.element_count() as u64).saturating_mul(4)
        }
        TagValue::Rationals(_)
        | TagValue::SRationals(_)
        | TagValue::Doubles(_)
        | TagValue::Long8s(_)
        | TagValue::SLong8s(_)
        | TagValue::Ifd8s(_) => (val.element_count() as u64).saturating_mul(8),
    }
}

fn checked_elem_bytes(count: usize, elem_size: usize) -> Result<u64> {
    let elem_u64 = u64::try_from(elem_size).unwrap_or(u64::MAX);
    u64::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(elem_u64))
        .ok_or(TiffError::Overflow("tag element byte size"))
}

fn try_alloc_vec_for_slice<T>(count: usize) -> Result<Vec<T>> {
    let bytes = checked_elem_bytes(count, size_of::<T>())?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: bytes,
            limit: bytes,
        })?;
    Ok(out)
}

fn try_repeat_elem<T: Clone>(elem: T, spp: usize) -> Result<Vec<T>> {
    let mut out = try_alloc_vec_for_slice(spp)?;
    out.resize(spp, elem);
    Ok(out)
}

pub(crate) fn repeat_tag_value_to_spp_fallible(val: &TagValue, spp: usize) -> Result<TagValue> {
    if spp <= 1 || val.element_count() != 1 {
        return Ok(val.clone());
    }
    Ok(match val {
        TagValue::Bytes(v) => TagValue::Bytes(try_repeat_elem(v[0], spp)?),
        TagValue::Undefined(v) => TagValue::Undefined(try_repeat_elem(v[0], spp)?),
        TagValue::SBytes(v) => TagValue::SBytes(try_repeat_elem(v[0], spp)?),
        TagValue::Shorts(v) => TagValue::Shorts(try_repeat_elem(v[0], spp)?),
        TagValue::SShorts(v) => TagValue::SShorts(try_repeat_elem(v[0], spp)?),
        TagValue::Longs(v) => TagValue::Longs(try_repeat_elem(v[0], spp)?),
        TagValue::SLongs(v) => TagValue::SLongs(try_repeat_elem(v[0], spp)?),
        TagValue::Ifds(v) => TagValue::Ifds(try_repeat_elem(v[0], spp)?),
        TagValue::Long8s(v) => TagValue::Long8s(try_repeat_elem(v[0], spp)?),
        TagValue::SLong8s(v) => TagValue::SLong8s(try_repeat_elem(v[0], spp)?),
        TagValue::Ifd8s(v) => TagValue::Ifd8s(try_repeat_elem(v[0], spp)?),
        TagValue::Rationals(v) => TagValue::Rationals(try_repeat_elem(v[0], spp)?),
        TagValue::SRationals(v) => TagValue::SRationals(try_repeat_elem(v[0], spp)?),
        TagValue::Floats(v) => TagValue::Floats(try_repeat_elem(v[0], spp)?),
        TagValue::Doubles(v) => TagValue::Doubles(try_repeat_elem(v[0], spp)?),
        TagValue::Ascii(_) | TagValue::MultiAscii(_) => val.clone(),
    })
}

pub(crate) fn repeat_tag_value_to_spp(val: &TagValue, spp: usize) -> TagValue {
    repeat_tag_value_to_spp_fallible(val, spp).unwrap_or_else(|_| val.clone())
}

pub(crate) const HOT_SLOT_IMAGEWIDTH: usize = 0;
pub(crate) const HOT_SLOT_IMAGELENGTH: usize = 1;
pub(crate) const HOT_SLOT_BITSPERSAMPLE: usize = 2;
pub(crate) const HOT_SLOT_COMPRESSION: usize = 3;
pub(crate) const HOT_SLOT_PHOTOMETRIC: usize = 4;
pub(crate) const HOT_SLOT_ORIENTATION: usize = 5;
pub(crate) const HOT_SLOT_SAMPLESPERPIXEL: usize = 6;
pub(crate) const HOT_SLOT_ROWSPERSTRIP: usize = 7;
pub(crate) const HOT_SLOT_XRESOLUTION: usize = 8;
pub(crate) const HOT_SLOT_YRESOLUTION: usize = 9;
pub(crate) const HOT_SLOT_RESOLUTIONUNIT: usize = 10;

const HOT_SLOT_TAGS: [u16; 11] = [
    256, // IMAGEWIDTH
    257, // IMAGELENGTH
    258, // BITSPERSAMPLE
    259, // COMPRESSION
    262, // PHOTOMETRIC
    274, // ORIENTATION
    277, // SAMPLESPERPIXEL
    278, // ROWSPERSTRIP
    282, // XRESOLUTION
    283, // YRESOLUTION
    296, // RESOLUTIONUNIT
];

#[inline]
const fn hot_slot_index(tag: u16) -> Option<usize> {
    match tag {
        256 => Some(HOT_SLOT_IMAGEWIDTH),
        257 => Some(HOT_SLOT_IMAGELENGTH),
        258 => Some(HOT_SLOT_BITSPERSAMPLE),
        259 => Some(HOT_SLOT_COMPRESSION),
        262 => Some(HOT_SLOT_PHOTOMETRIC),
        274 => Some(HOT_SLOT_ORIENTATION),
        277 => Some(HOT_SLOT_SAMPLESPERPIXEL),
        278 => Some(HOT_SLOT_ROWSPERSTRIP),
        282 => Some(HOT_SLOT_XRESOLUTION),
        283 => Some(HOT_SLOT_YRESOLUTION),
        296 => Some(HOT_SLOT_RESOLUTIONUNIT),
        _ => None,
    }
}

/// Polymorphic tag field value accepted by fast typed setters.
#[derive(Debug)]
pub enum FieldArg<'a> {
    /// 16-bit unsigned integer (`SHORT`).
    U16(u16),
    /// 32-bit unsigned integer (`LONG`).
    U32(u32),
    /// 64-bit unsigned integer (`LONG8`).
    U64(u64),
    /// 64-bit floating-point value (`DOUBLE` or `RATIONAL`).
    F64(f64),
    /// Unsigned rational pair (`RATIONAL`).
    Rational(Rational),
    /// Borrowed string slice (`ASCII`).
    Str(&'a str),
    /// Pre-built owned [`TagValue`].
    Owned(TagValue),
}

/// Trait converting scalar primitives, strings, or [`TagValue`] into [`FieldArg`].
pub trait IntoFieldValue<'a> {
    /// Converts `self` into [`FieldArg`] without intermediate `Vec` or `String` allocation for scalars or `&str`.
    fn into_field_arg(self) -> FieldArg<'a>;
}

impl<'a> IntoFieldValue<'a> for TagValue {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::Owned(self)
    }
}

impl<'a> IntoFieldValue<'a> for u16 {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::U16(self)
    }
}

impl<'a> IntoFieldValue<'a> for u32 {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::U32(self)
    }
}

impl<'a> IntoFieldValue<'a> for u64 {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::U64(self)
    }
}

impl<'a> IntoFieldValue<'a> for f64 {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::F64(self)
    }
}

impl<'a> IntoFieldValue<'a> for Rational {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::Rational(self)
    }
}

impl<'a> IntoFieldValue<'a> for &'a str {
    #[inline]
    fn into_field_arg(self) -> FieldArg<'a> {
        FieldArg::Str(self)
    }
}

/// Typed directory tag store supporting `get_field`, `get_field_defaulted`,
/// `set_field`, `unset_field`, `PERSAMPLE`, and field-set bitmask tracking.
#[derive(Debug, Clone)]
pub struct TagStore {
    domain: FieldDomain,
    hot_slots: [Option<TagValue>; 11],
    entries: BTreeMap<u16, TagValue>,
    persample: PerSampleMode,
    writing_started: bool,
    auto_register_anonymous: bool,
    field_bits: [u64; 2],
    default_set_mask: u32,
}

impl Default for TagStore {
    fn default() -> Self {
        Self::new(FieldDomain::Main)
    }
}

#[derive(Clone, Copy)]
enum ScalarFieldInput {
    U64(u64),
    F64(f64),
    Rational(Rational),
}

impl ScalarFieldInput {
    fn into_tag_value(self) -> TagValue {
        match self {
            Self::U64(v) => {
                if let Ok(u) = u16::try_from(v) {
                    TagValue::Shorts(vec![u])
                } else if let Ok(u) = u32::try_from(v) {
                    TagValue::Longs(vec![u])
                } else {
                    TagValue::Long8s(vec![v])
                }
            }
            Self::F64(d) => TagValue::Doubles(vec![d]),
            Self::Rational(r) => TagValue::Rationals(vec![r]),
        }
    }
}

#[inline]
fn set_single_vec_entry<T: Copy>(dst: &mut Vec<T>, val: T) {
    if dst.len() == 1 {
        dst[0] = val;
    } else {
        dst.clear();
        if dst.capacity() > 64 {
            dst.shrink_to_fit();
        }
        dst.push(val);
    }
}

impl TagStore {
    /// Creates an empty [`TagStore`] scoped to `domain`.
    #[must_use]
    pub const fn new(domain: FieldDomain) -> Self {
        Self {
            domain,
            hot_slots: [const { None }; 11],
            entries: BTreeMap::new(),
            persample: PerSampleMode::Merged,
            writing_started: false,
            auto_register_anonymous: true,
            field_bits: [0, 0],
            default_set_mask: 0,
        }
    }

    #[inline]
    fn get_entry_ref(&self, tag_u16: u16) -> Option<&TagValue> {
        if self.domain == FieldDomain::Main
            && let Some(idx) = hot_slot_index(tag_u16)
        {
            return self.hot_slots[idx].as_ref();
        }
        self.entries.get(&tag_u16)
    }

    #[inline]
    fn get_entry_mut(&mut self, tag_u16: u16) -> Option<&mut TagValue> {
        if self.domain == FieldDomain::Main
            && let Some(idx) = hot_slot_index(tag_u16)
        {
            return self.hot_slots[idx].as_mut();
        }
        self.entries.get_mut(&tag_u16)
    }

    /// Attempts a zero-lookup in-place update of a single-element `LONG` hot Main tag.
    #[inline]
    pub(crate) fn try_update_hot_u32(&mut self, slot: usize, val: u32) -> bool {
        if self.domain != FieldDomain::Main {
            return false;
        }
        if let Some(Some(TagValue::Longs(v))) = self.hot_slots.get_mut(slot)
            && v.len() == 1
        {
            v[0] = val;
            return true;
        }
        false
    }

    /// Attempts a zero-lookup in-place update of a single-element `SHORT` hot Main tag.
    #[inline]
    pub(crate) fn try_update_hot_u16(&mut self, slot: usize, val: u16) -> bool {
        if self.domain != FieldDomain::Main {
            return false;
        }
        if let Some(Some(TagValue::Shorts(v))) = self.hot_slots.get_mut(slot)
            && v.len() == 1
        {
            v[0] = val;
            return true;
        }
        false
    }

    /// Attempts a zero-lookup in-place update of a single-element `RATIONAL` hot Main tag.
    #[inline]
    pub(crate) fn try_update_hot_rational(&mut self, slot: usize, val: Rational) -> bool {
        if self.domain != FieldDomain::Main {
            return false;
        }
        if let Some(Some(TagValue::Rationals(v))) = self.hot_slots.get_mut(slot)
            && v.len() == 1
        {
            v[0] = val;
            return true;
        }
        false
    }

    /// Attempts a zero-lookup in-place update of a single-element `RATIONAL` hot Main tag from `f64`.
    #[inline]
    pub(crate) fn try_update_hot_f64_rational(&mut self, slot: usize, val: f64) -> Result<bool> {
        if self.domain != FieldDomain::Main {
            return Ok(false);
        }
        if let Some(Some(TagValue::Rationals(v))) = self.hot_slots.get_mut(slot)
            && v.len() == 1
        {
            v[0] = Rational::from_f64(val)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Returns the directory domain of this store.
    #[must_use]
    pub const fn domain(&self) -> FieldDomain {
        self.domain
    }

    /// Returns the current `PERSAMPLE` mode (`Merged` or `Multi`).
    #[must_use]
    pub const fn persample_mode(&self) -> PerSampleMode {
        self.persample
    }

    /// Sets the `PERSAMPLE` mode directly (`Merged` or `Multi`).
    pub const fn set_persample_mode(&mut self, mode: PerSampleMode) {
        self.persample = mode;
    }

    /// Marks whether raster writing has started (enforcing `FieldInfo::ok_to_change`).
    pub const fn set_writing_started(&mut self, started: bool) {
        self.writing_started = started;
    }

    /// Configures whether unknown tags are auto-registered as anonymous (`true` by default).
    pub const fn set_auto_register_anonymous(&mut self, enabled: bool) {
        self.auto_register_anonymous = enabled;
    }

    /// Returns `true` if `bit_pos` (`0..=127`) is marked set in the directory bitset.
    #[must_use]
    pub const fn is_bit_set(&self, bit_pos: u16) -> bool {
        if bit_pos < 64 {
            (self.field_bits[0] & (1u64 << bit_pos)) != 0
        } else if bit_pos < 128 {
            (self.field_bits[1] & (1u64 << (bit_pos - 64))) != 0
        } else {
            false
        }
    }

    fn set_bit(&mut self, bit_pos: u16) {
        let word = usize::from(bit_pos / 64);
        if let Some(slot) = self.field_bits.get_mut(word) {
            *slot |= 1u64 << (bit_pos % 64);
        }
    }

    fn clear_bit(&mut self, bit_pos: u16) {
        let word = usize::from(bit_pos / 64);
        if let Some(slot) = self.field_bits.get_mut(word) {
            *slot &= !(1u64 << (bit_pos % 64));
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldSetMeta {
    data_type: TiffDataType,
    bit_pos: u16,
    write_count: FieldCount,
    pass_count: bool,
}

fn alloc_budgeted_vec<D>(
    count: usize,
    tracker: Option<&AllocTracker>,
) -> Result<(Vec<D>, Option<crate::common::AllocReservation<'_>>)> {
    let est = checked_elem_bytes(count, size_of::<D>())?;
    let guard = tracker.map(|t| t.try_alloc(est)).transpose()?;
    let out = try_alloc_vec_for_slice::<D>(count)?;
    Ok((out, guard))
}

fn convert_u64_iter<D>(
    count: usize,
    iter: &mut dyn Iterator<Item = u64>,
    tag: u32,
    tracker: Option<&AllocTracker>,
    conv: fn(u64) -> Option<D>,
) -> Result<Vec<D>> {
    let (mut out, _guard) = alloc_budgeted_vec(count, tracker)?;
    for x in iter {
        let Some(converted) = conv(x) else {
            return Err(TiffError::InvalidParameter(format!(
                "integer value out of range for tag {tag}"
            )));
        };
        out.push(converted);
    }
    Ok(out)
}

fn convert_unsigned_target<D>(
    val: &TagValue,
    tag: u32,
    tracker: Option<&AllocTracker>,
    conv: fn(u64) -> Option<D>,
) -> Result<Option<Vec<D>>> {
    let res = match val {
        TagValue::Bytes(v) => convert_u64_iter(
            v.len(),
            &mut v.iter().map(|&x| u64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::Shorts(v) => convert_u64_iter(
            v.len(),
            &mut v.iter().map(|&x| u64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::Longs(v) | TagValue::Ifds(v) => convert_u64_iter(
            v.len(),
            &mut v.iter().map(|&x| u64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::Long8s(v) | TagValue::Ifd8s(v) => {
            convert_u64_iter(v.len(), &mut v.iter().copied(), tag, tracker, conv)
        }
        _ => return Ok(None),
    };
    res.map(Some)
}

fn convert_to_u64_vec(val: &TagValue, tracker: Option<&AllocTracker>) -> Result<Option<Vec<u64>>> {
    let count = val.element_count();
    let copy_iter = |iter: &mut dyn Iterator<Item = u64>| -> Result<Vec<u64>> {
        let (mut out, _guard) = alloc_budgeted_vec(count, tracker)?;
        out.extend(iter);
        Ok(out)
    };
    Ok(Some(match val {
        TagValue::Bytes(v) => copy_iter(&mut v.iter().map(|&x| u64::from(x)))?,
        TagValue::Shorts(v) => copy_iter(&mut v.iter().map(|&x| u64::from(x)))?,
        TagValue::Longs(v) | TagValue::Ifds(v) => copy_iter(&mut v.iter().map(|&x| u64::from(x)))?,
        TagValue::Long8s(v) | TagValue::Ifd8s(v) => copy_iter(&mut v.iter().copied())?,
        _ => return Ok(None),
    }))
}

fn convert_i64_iter<D>(
    count: usize,
    iter: &mut dyn Iterator<Item = i64>,
    tag: u32,
    tracker: Option<&AllocTracker>,
    conv: fn(i64) -> Option<D>,
) -> Result<Vec<D>> {
    let (mut out, _guard) = alloc_budgeted_vec(count, tracker)?;
    for x in iter {
        let Some(converted) = conv(x) else {
            return Err(TiffError::InvalidParameter(format!(
                "integer value out of range for tag {tag}"
            )));
        };
        out.push(converted);
    }
    Ok(out)
}

fn convert_signed_target<D>(
    val: &TagValue,
    tag: u32,
    tracker: Option<&AllocTracker>,
    conv: fn(i64) -> Option<D>,
) -> Result<Option<Vec<D>>> {
    let res = match val {
        TagValue::SBytes(v) => convert_i64_iter(
            v.len(),
            &mut v.iter().map(|&x| i64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::SShorts(v) => convert_i64_iter(
            v.len(),
            &mut v.iter().map(|&x| i64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::SLongs(v) => convert_i64_iter(
            v.len(),
            &mut v.iter().map(|&x| i64::from(x)),
            tag,
            tracker,
            conv,
        ),
        TagValue::SLong8s(v) => {
            convert_i64_iter(v.len(), &mut v.iter().copied(), tag, tracker, conv)
        }
        _ => return Ok(None),
    };
    res.map(Some)
}

fn convert_to_i64_vec(val: &TagValue, tracker: Option<&AllocTracker>) -> Result<Option<Vec<i64>>> {
    let count = val.element_count();
    let copy_iter = |iter: &mut dyn Iterator<Item = i64>| -> Result<Vec<i64>> {
        let (mut out, _guard) = alloc_budgeted_vec(count, tracker)?;
        out.extend(iter);
        Ok(out)
    };
    Ok(Some(match val {
        TagValue::SBytes(v) => copy_iter(&mut v.iter().map(|&x| i64::from(x)))?,
        TagValue::SShorts(v) => copy_iter(&mut v.iter().map(|&x| i64::from(x)))?,
        TagValue::SLongs(v) => copy_iter(&mut v.iter().map(|&x| i64::from(x)))?,
        TagValue::SLong8s(v) => copy_iter(&mut v.iter().copied())?,
        _ => return Ok(None),
    }))
}

fn convert_float_slice<S: Copy, D>(
    src: &[S],
    tracker: Option<&AllocTracker>,
    conv: fn(S) -> Result<D>,
) -> Result<Vec<D>> {
    let (mut out, _guard) = alloc_budgeted_vec(src.len(), tracker)?;
    for &x in src {
        out.push(conv(x)?);
    }
    Ok(out)
}

fn convert_f32_to_f64_vec(src: &[f32], tracker: Option<&AllocTracker>) -> Result<Vec<f64>> {
    let (mut out, _guard) = alloc_budgeted_vec(src.len(), tracker)?;
    out.extend(src.iter().map(|&f| f64::from(f)));
    Ok(out)
}

#[inline]
fn reuse_slot_cap(cap: usize, needed_len: usize) -> bool {
    cap >= needed_len && (cap <= 64 || cap <= needed_len.saturating_mul(2))
}

fn overwrite_vec_slot<T: Copy>(dst: &mut Vec<T>, src: Vec<T>) {
    if reuse_slot_cap(dst.capacity(), src.len()) {
        dst.clear();
        dst.extend_from_slice(&src);
    } else {
        *dst = src;
    }
}

fn update_tag_slot_in_place(slot: &mut TagValue, value: TagValue) {
    match (slot, value) {
        (TagValue::Bytes(dst), TagValue::Bytes(src))
        | (TagValue::Undefined(dst), TagValue::Undefined(src)) => overwrite_vec_slot(dst, src),
        (TagValue::SBytes(dst), TagValue::SBytes(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Shorts(dst), TagValue::Shorts(src)) => overwrite_vec_slot(dst, src),
        (TagValue::SShorts(dst), TagValue::SShorts(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Longs(dst), TagValue::Longs(src))
        | (TagValue::Ifds(dst), TagValue::Ifds(src)) => overwrite_vec_slot(dst, src),
        (TagValue::SLongs(dst), TagValue::SLongs(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Long8s(dst), TagValue::Long8s(src))
        | (TagValue::Ifd8s(dst), TagValue::Ifd8s(src)) => overwrite_vec_slot(dst, src),
        (TagValue::SLong8s(dst), TagValue::SLong8s(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Rationals(dst), TagValue::Rationals(src)) => overwrite_vec_slot(dst, src),
        (TagValue::SRationals(dst), TagValue::SRationals(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Floats(dst), TagValue::Floats(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Doubles(dst), TagValue::Doubles(src)) => overwrite_vec_slot(dst, src),
        (TagValue::Ascii(dst), TagValue::Ascii(src))
            if reuse_slot_cap(dst.capacity(), src.len()) =>
        {
            dst.clear();
            dst.push_str(&src);
        }
        (dst, src) => *dst = src,
    }
}

/// Validated, normalized tag update ready for infallible in-place commit into [`TagStore`].
#[derive(Debug)]
pub(crate) struct PreparedTagCommit {
    tag: u32,
    tag_u16: u16,
    bit_pos: u16,
    value: TagValue,
    merge_codec: Option<u16>,
}

impl PreparedTagCommit {
    #[inline]
    pub(crate) const fn value(&self) -> &TagValue {
        &self.value
    }

    #[inline]
    pub(crate) const fn merge_codec(&self) -> Option<u16> {
        self.merge_codec
    }
}

impl TagStore {
    /// Sets a field (`TIFFSetField`) enforcing `tracker` limits on expanded values.
    pub fn set_field_budgeted(
        &mut self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        self.set_field_inner(registry, tag, value, false, tracker)
    }

    fn field_set_meta(&self, tag: u32, field: &FieldInfo) -> Result<FieldSetMeta> {
        if self.writing_started && !field.ok_to_change {
            return Err(TiffError::InvalidParameter(format!(
                "cannot modify tag {} (`{}`) after writing started",
                tag,
                field.name()
            )));
        }
        Ok(FieldSetMeta {
            data_type: field.data_type,
            bit_pos: field.bit_pos,
            write_count: field.write_count,
            pass_count: field.pass_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_prepare_commit(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        tag_u16: u16,
        meta: FieldSetMeta,
        value: TagValue,
        allow_oversized_ascii: bool,
        tracker: Option<&AllocTracker>,
    ) -> Result<PreparedTagCommit> {
        let normalized =
            self.prepare_field_value(registry, tag, value, allow_oversized_ascii, meta, tracker)?;
        let merge_codec = if self.domain == FieldDomain::Main && tag == tag_ids::COMPRESSION {
            normalized
                .first_u64()
                .and_then(|v| u16::try_from(v).ok())
                .filter(|&scheme| {
                    !registry.has_all_fields(crate::tags::catalog::codec_fields(scheme))
                })
        } else {
            None
        };
        Ok(PreparedTagCommit {
            tag,
            tag_u16,
            bit_pos: meta.bit_pos,
            value: normalized,
            merge_codec,
        })
    }

    /// Validates and prepares a tag update without mutating `self` or `registry`.
    /// Returns `Ok(None)` when `&mut FieldRegistry` is required (`auto_register_anonymous` or
    /// missing `Compression` codec fields).
    pub(crate) fn prepare_field_for_commit(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        value: TagValue,
        tracker: Option<&AllocTracker>,
    ) -> Result<Option<PreparedTagCommit>> {
        Self::validate_ascii_no_nul(&value)?;
        let tag_u16 = u16::try_from(tag).map_err(|_| TiffError::InvalidTag(u16::MAX))?;
        let Some(field) = registry.find_field_in_preferred(self.domain, tag, value.data_type())
        else {
            if self.auto_register_anonymous {
                return Ok(None);
            }
            return Err(TiffError::InvalidTag(tag_u16));
        };
        let meta = self.field_set_meta(tag, field)?;
        let prepared =
            self.finish_prepare_commit(registry, tag, tag_u16, meta, value, false, tracker)?;
        if prepared.merge_codec.is_some() {
            return Ok(None);
        }
        Ok(Some(prepared))
    }

    /// Validates and prepares a tag update (registering anonymous tags if needed) without mutating `self`.
    pub(crate) fn prepare_field_for_commit_mut(
        &self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
        tracker: Option<&AllocTracker>,
    ) -> Result<PreparedTagCommit> {
        self.prepare_field_for_commit_mut_inner(registry, tag, value, false, tracker)
    }

    fn prepare_field_for_commit_mut_inner(
        &self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
        allow_oversized_ascii: bool,
        tracker: Option<&AllocTracker>,
    ) -> Result<PreparedTagCommit> {
        Self::validate_ascii_no_nul(&value)?;
        let tag_u16 = u16::try_from(tag).map_err(|_| TiffError::InvalidTag(u16::MAX))?;
        let meta = {
            let field = match registry.find_field_in_preferred(self.domain, tag, value.data_type())
            {
                Some(f) => f,
                None if self.auto_register_anonymous => {
                    registry.register_anonymous(self.domain, tag, value.data_type())
                }
                None => return Err(TiffError::InvalidTag(tag_u16)),
            };
            self.field_set_meta(tag, field)?
        };
        self.finish_prepare_commit(
            registry,
            tag,
            tag_u16,
            meta,
            value,
            allow_oversized_ascii,
            tracker,
        )
    }

    /// Commits a previously prepared tag update infallibly, dropping any replaced value in place.
    pub(crate) fn commit_prepared_field(
        &mut self,
        registry: Option<&mut FieldRegistry>,
        prepared: PreparedTagCommit,
    ) {
        if let Some(scheme) = prepared.merge_codec
            && let Some(reg) = registry
        {
            reg.merge_codec_fields(scheme);
        }
        self.commit_field_value(
            prepared.tag,
            prepared.tag_u16,
            prepared.bit_pos,
            prepared.value,
        );
    }

    /// Attempts to set a field without mutable registry access, returning `Ok(false)` when
    /// `&mut FieldRegistry` is required (anonymous registration or missing `Compression` codec fields).
    pub fn set_field_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        value: TagValue,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if tag == tag_ids::PERSAMPLE {
            self.set_persample_inner(&value, tracker)?;
            return Ok(true);
        }
        let Some(prepared) = self.prepare_field_for_commit(registry, tag, value, tracker)? else {
            return Ok(false);
        };
        self.commit_prepared_field(None, prepared);
        Ok(true)
    }

    /// Fast-path `u16` scalar setter without caller heap `Vec` allocation when updating an
    /// existing scalar slot.
    #[inline]
    pub fn set_field_u16_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        val: u16,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if !self.writing_started && !registry.has_overrides() {
            let slot = match tag {
                tag_ids::BITSPERSAMPLE if self.persample != PerSampleMode::Multi => {
                    Some(HOT_SLOT_BITSPERSAMPLE)
                }
                tag_ids::PHOTOMETRIC => Some(HOT_SLOT_PHOTOMETRIC),
                tag_ids::ORIENTATION => Some(HOT_SLOT_ORIENTATION),
                tag_ids::SAMPLESPERPIXEL => Some(HOT_SLOT_SAMPLESPERPIXEL),
                tag_ids::RESOLUTIONUNIT => Some(HOT_SLOT_RESOLUTIONUNIT),
                _ => None,
            };
            if let Some(slot) = slot
                && self.try_update_hot_u16(slot, val)
            {
                return Ok(true);
            }
        }
        self.set_field_scalar_with_ref(
            registry,
            tag,
            ScalarFieldInput::U64(u64::from(val)),
            TiffDataType::Short,
            tracker,
        )
    }

    /// Fast-path `u32` scalar setter without caller heap `Vec` allocation when updating an
    /// existing scalar slot.
    #[inline]
    pub fn set_field_u32_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        val: u32,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if !self.writing_started && !registry.has_overrides() {
            let slot = match tag {
                tag_ids::IMAGEWIDTH => Some(HOT_SLOT_IMAGEWIDTH),
                tag_ids::IMAGELENGTH => Some(HOT_SLOT_IMAGELENGTH),
                tag_ids::ROWSPERSTRIP => Some(HOT_SLOT_ROWSPERSTRIP),
                _ => None,
            };
            if let Some(slot) = slot
                && self.try_update_hot_u32(slot, val)
            {
                return Ok(true);
            }
        }
        self.set_field_scalar_with_ref(
            registry,
            tag,
            ScalarFieldInput::U64(u64::from(val)),
            TiffDataType::Long,
            tracker,
        )
    }

    /// Fast-path `u64` scalar setter without caller heap `Vec` allocation when updating an
    /// existing scalar slot.
    #[inline]
    pub fn set_field_u64_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        val: u64,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        let preferred_dt = if u16::try_from(val).is_ok() {
            TiffDataType::Short
        } else if u32::try_from(val).is_ok() {
            TiffDataType::Long
        } else {
            TiffDataType::Long8
        };
        self.set_field_scalar_with_ref(
            registry,
            tag,
            ScalarFieldInput::U64(val),
            preferred_dt,
            tracker,
        )
    }

    /// Fast-path `f64` scalar setter without caller heap `Vec` allocation when updating an
    /// existing scalar slot.
    #[inline]
    pub fn set_field_f64_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        val: f64,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if !self.writing_started && !registry.has_overrides() {
            let slot = match tag {
                tag_ids::XRESOLUTION => Some(HOT_SLOT_XRESOLUTION),
                tag_ids::YRESOLUTION => Some(HOT_SLOT_YRESOLUTION),
                _ => None,
            };
            if let Some(slot) = slot
                && self.try_update_hot_f64_rational(slot, val)?
            {
                return Ok(true);
            }
        }
        self.set_field_scalar_with_ref(
            registry,
            tag,
            ScalarFieldInput::F64(val),
            TiffDataType::Double,
            tracker,
        )
    }

    /// Fast-path [`Rational`] scalar setter without caller heap `Vec` allocation when updating an
    /// existing rational slot.
    #[inline]
    pub fn set_field_rational_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        val: Rational,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if !self.writing_started && !registry.has_overrides() {
            let slot = match tag {
                tag_ids::XRESOLUTION => Some(HOT_SLOT_XRESOLUTION),
                tag_ids::YRESOLUTION => Some(HOT_SLOT_YRESOLUTION),
                _ => None,
            };
            if let Some(slot) = slot
                && self.try_update_hot_rational(slot, val)
            {
                return Ok(true);
            }
        }
        self.set_field_scalar_with_ref(
            registry,
            tag,
            ScalarFieldInput::Rational(val),
            TiffDataType::Rational,
            tracker,
        )
    }

    #[inline]
    fn commit_scalar_in_place_or_insert(
        &mut self,
        tag: u32,
        tag_u16: u16,
        bit_pos: u16,
        dt: TiffDataType,
        input: ScalarFieldInput,
    ) -> Result<Option<bool>> {
        enum ResolvedScalar {
            Byte(u8),
            Short(u16),
            Long(u32),
            Ifd(u32),
            Long8(u64),
            Ifd8(u64),
            Rational(Rational),
            SRational(SRational),
            Double(f64),
        }

        let resolved = match (input, dt) {
            (ScalarFieldInput::U64(v), TiffDataType::Byte) => {
                let Ok(u) = u8::try_from(v) else {
                    return Ok(None);
                };
                ResolvedScalar::Byte(u)
            }
            (ScalarFieldInput::U64(v), TiffDataType::Short) => {
                let Ok(u) = u16::try_from(v) else {
                    return Ok(None);
                };
                ResolvedScalar::Short(u)
            }
            (ScalarFieldInput::U64(v), TiffDataType::Long) => {
                let Ok(u) = u32::try_from(v) else {
                    return Ok(None);
                };
                ResolvedScalar::Long(u)
            }
            (ScalarFieldInput::U64(v), TiffDataType::Ifd) => {
                let Ok(u) = u32::try_from(v) else {
                    return Ok(None);
                };
                ResolvedScalar::Ifd(u)
            }
            (ScalarFieldInput::U64(v), TiffDataType::Long8) => ResolvedScalar::Long8(v),
            (ScalarFieldInput::U64(v), TiffDataType::Ifd8) => ResolvedScalar::Ifd8(v),
            (ScalarFieldInput::U64(v), TiffDataType::NoType) => {
                if let Ok(u) = u16::try_from(v) {
                    ResolvedScalar::Short(u)
                } else if let Ok(u) = u32::try_from(v) {
                    ResolvedScalar::Long(u)
                } else {
                    ResolvedScalar::Long8(v)
                }
            }
            (ScalarFieldInput::Rational(r), TiffDataType::Rational | TiffDataType::NoType) => {
                ResolvedScalar::Rational(r)
            }
            (ScalarFieldInput::F64(d), TiffDataType::Rational) => {
                ResolvedScalar::Rational(Rational::from_f64(d)?)
            }
            (ScalarFieldInput::F64(d), TiffDataType::SRational) => {
                ResolvedScalar::SRational(SRational::from_f64(d)?)
            }
            (ScalarFieldInput::F64(d), TiffDataType::Double | TiffDataType::NoType) => {
                ResolvedScalar::Double(d)
            }
            _ => return Ok(None),
        };

        let updated = match (self.get_entry_mut(tag_u16), resolved) {
            (Some(TagValue::Bytes(dst)), ResolvedScalar::Byte(u)) => {
                set_single_vec_entry(dst, u);
                true
            }
            (Some(TagValue::Shorts(dst)), ResolvedScalar::Short(u)) => {
                set_single_vec_entry(dst, u);
                true
            }
            (Some(TagValue::Longs(dst)), ResolvedScalar::Long(u))
            | (Some(TagValue::Ifds(dst)), ResolvedScalar::Ifd(u)) => {
                set_single_vec_entry(dst, u);
                true
            }
            (Some(TagValue::Long8s(dst)), ResolvedScalar::Long8(u))
            | (Some(TagValue::Ifd8s(dst)), ResolvedScalar::Ifd8(u)) => {
                set_single_vec_entry(dst, u);
                true
            }
            (Some(TagValue::Rationals(dst)), ResolvedScalar::Rational(r)) => {
                set_single_vec_entry(dst, r);
                true
            }
            (Some(TagValue::SRationals(dst)), ResolvedScalar::SRational(r)) => {
                set_single_vec_entry(dst, r);
                true
            }
            (Some(TagValue::Doubles(dst)), ResolvedScalar::Double(d)) => {
                set_single_vec_entry(dst, d);
                true
            }
            (_, other) => {
                let tv = match other {
                    ResolvedScalar::Byte(u) => TagValue::Bytes(vec![u]),
                    ResolvedScalar::Short(u) => TagValue::Shorts(vec![u]),
                    ResolvedScalar::Long(u) => TagValue::Longs(vec![u]),
                    ResolvedScalar::Ifd(u) => TagValue::Ifds(vec![u]),
                    ResolvedScalar::Long8(u) => TagValue::Long8s(vec![u]),
                    ResolvedScalar::Ifd8(u) => TagValue::Ifd8s(vec![u]),
                    ResolvedScalar::Rational(r) => TagValue::Rationals(vec![r]),
                    ResolvedScalar::SRational(r) => TagValue::SRationals(vec![r]),
                    ResolvedScalar::Double(d) => TagValue::Doubles(vec![d]),
                };
                self.commit_field_value(tag, tag_u16, bit_pos, tv);
                return Ok(Some(true));
            }
        };
        debug_assert!(updated);
        self.default_set_mask |= default_tag_mask(tag);
        self.set_bit(bit_pos);
        Ok(Some(true))
    }

    #[inline]
    fn set_field_scalar_with_ref(
        &mut self,
        registry: &FieldRegistry,
        tag: u32,
        input: ScalarFieldInput,
        preferred_dt: TiffDataType,
        tracker: Option<&AllocTracker>,
    ) -> Result<bool> {
        if tag == tag_ids::PERSAMPLE {
            return self.set_field_with_ref(registry, tag, input.into_tag_value(), tracker);
        }
        let tag_u16 = u16::try_from(tag).map_err(|_| TiffError::InvalidTag(u16::MAX))?;
        let Some(field) = registry.find_field_in_preferred(self.domain, tag, preferred_dt) else {
            if self.auto_register_anonymous {
                return Ok(false);
            }
            return Err(TiffError::InvalidTag(tag_u16));
        };
        if self.writing_started && !field.ok_to_change {
            return Err(TiffError::InvalidParameter(format!(
                "cannot modify tag {} (`{}`) after writing started",
                tag,
                field.name()
            )));
        }
        let is_persample_multi = self.persample == PerSampleMode::Multi
            && matches!(
                tag,
                tag_ids::BITSPERSAMPLE
                    | tag_ids::MINSAMPLEVALUE
                    | tag_ids::MAXSAMPLEVALUE
                    | tag_ids::SAMPLEFORMAT
                    | tag_ids::SMINSAMPLEVALUE
                    | tag_ids::SMAXSAMPLEVALUE
            )
            && self.samples_per_pixel().unwrap_or(1) > 1;
        let single_ok = !is_persample_multi
            && matches!(
                field.write_count,
                FieldCount::Fixed(1)
                    | FieldCount::Variable
                    | FieldCount::Variable2
                    | FieldCount::SamplesPerPixel
            );
        if single_ok
            && !(self.domain == FieldDomain::Main && tag == tag_ids::COMPRESSION)
            && let Some(done) = self.commit_scalar_in_place_or_insert(
                tag,
                tag_u16,
                field.bit_pos,
                field.data_type,
                input,
            )?
        {
            return Ok(done);
        }
        self.set_field_with_ref(registry, tag, input.into_tag_value(), tracker)
    }

    /// Sets a tag value (`TIFFSetField`), validating field rules, `ok_to_change`,
    /// `PERSAMPLE`, and auto-registering anonymous tags when enabled.
    pub fn set_field(
        &mut self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
    ) -> Result<()> {
        self.set_field_inner(registry, tag, value, false, None)
    }

    pub(crate) fn set_field_from_ifd(
        &mut self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
    ) -> Result<()> {
        self.set_field_inner(registry, tag, value, true, None)
    }

    fn validate_ascii_no_nul(value: &TagValue) -> Result<()> {
        match value {
            TagValue::Ascii(s) if s.contains('\0') => Err(TiffError::InvalidParameter(
                "ASCII tag value contains embedded NUL byte".into(),
            )),
            TagValue::MultiAscii(items) if items.iter().any(|s| s.contains('\0')) => {
                Err(TiffError::InvalidParameter(
                    "MultiAscii tag value contains embedded NUL byte".into(),
                ))
            }
            _ => Ok(()),
        }
    }

    fn set_persample_inner(
        &mut self,
        value: &TagValue,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        let mode_raw = value
            .first_u64()
            .and_then(|v| u16::try_from(v).ok())
            .ok_or_else(|| TiffError::InvalidParameter("PERSAMPLE expects integer".into()))?;
        let next_mode = PerSampleMode::from_u16(mode_raw)?;
        if self.persample == PerSampleMode::Merged
            && next_mode == PerSampleMode::Multi
            && let Some(spp) = self.samples_per_pixel().filter(|&s| s > 1)
        {
            let spp_usize = usize::from(spp);
            let mut keys = [0u16; 6];
            let mut n_keys = 0usize;
            let mut total_bytes = 0u64;
            for k in PER_SAMPLE_VALUE_TAGS {
                if let Some(v) = self.get_entry_ref(k).filter(|v| v.element_count() == 1) {
                    let est = tag_value_estimated_bytes(v).saturating_mul(u64::from(spp));
                    total_bytes = total_bytes.saturating_add(est);
                    keys[n_keys] = k;
                    n_keys += 1;
                }
            }
            if n_keys > 0 {
                let _guard = tracker.map(|t| t.try_alloc(total_bytes)).transpose()?;
                let mut expanded = [const { TagValue::Bytes(Vec::new()) }; 6];
                for (i, &k) in keys[..n_keys].iter().enumerate() {
                    let src = self
                        .get_entry_ref(k)
                        .expect("collected persample key must exist");
                    expanded[i] = repeat_tag_value_to_spp_fallible(src, spp_usize)?;
                }
                for (k, rep) in keys[..n_keys].iter().zip(expanded) {
                    if self.domain == FieldDomain::Main
                        && let Some(idx) = hot_slot_index(*k)
                    {
                        self.hot_slots[idx] = Some(rep);
                    } else {
                        self.entries.insert(*k, rep);
                    }
                }
            }
        }
        self.persample = next_mode;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_field_value(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        value: TagValue,
        allow_oversized_ascii: bool,
        meta: FieldSetMeta,
        tracker: Option<&AllocTracker>,
    ) -> Result<TagValue> {
        let value = if meta.data_type == TiffDataType::NoType || value.data_type() == meta.data_type
        {
            value
        } else {
            match (meta.data_type, value) {
                (TiffDataType::Rational, TagValue::Floats(fs)) => {
                    TagValue::Rationals(convert_float_slice(&fs, tracker, |f| {
                        Rational::from_f64(f64::from(f))
                    })?)
                }
                (TiffDataType::Rational, TagValue::Doubles(ds)) => {
                    TagValue::Rationals(convert_float_slice(&ds, tracker, Rational::from_f64)?)
                }
                (TiffDataType::SRational, TagValue::Floats(fs)) => {
                    TagValue::SRationals(convert_float_slice(&fs, tracker, |f| {
                        SRational::from_f64(f64::from(f))
                    })?)
                }
                (TiffDataType::SRational, TagValue::Doubles(ds)) => {
                    TagValue::SRationals(convert_float_slice(&ds, tracker, SRational::from_f64)?)
                }
                (TiffDataType::Double, TagValue::Floats(fs)) => {
                    TagValue::Doubles(convert_f32_to_f64_vec(&fs, tracker)?)
                }
                (TiffDataType::Ascii, TagValue::Bytes(b) | TagValue::Undefined(b)) => {
                    if meta.pass_count || tag == tag_ids::INKNAMES {
                        TagValue::MultiAscii(parse_multi_ascii_budgeted(&b, tracker)?)
                    } else {
                        let end = b.iter().position(|&ch| ch == 0).unwrap_or(b.len());
                        let _guard = tracker
                            .map(|t| t.try_alloc(u64::try_from(end).unwrap_or(u64::MAX)))
                            .transpose()?;
                        TagValue::Ascii(parse_single_ascii(&b[..end]))
                    }
                }
                (TiffDataType::Byte, TagValue::Undefined(b)) => TagValue::Bytes(b),
                (TiffDataType::Undefined, TagValue::Bytes(b)) => TagValue::Undefined(b),
                (TiffDataType::Long, TagValue::Ifds(v)) => TagValue::Longs(v),
                (TiffDataType::Ifd, TagValue::Longs(v)) => TagValue::Ifds(v),
                (TiffDataType::Long8, TagValue::Ifd8s(v)) => TagValue::Long8s(v),
                (TiffDataType::Ifd8, TagValue::Long8s(v)) => TagValue::Ifd8s(v),
                (TiffDataType::Byte, other) => {
                    convert_unsigned_target(&other, tag, tracker, |x| u8::try_from(x).ok())?
                        .map_or(other, TagValue::Bytes)
                }
                (TiffDataType::Short, other) => {
                    convert_unsigned_target(&other, tag, tracker, |x| u16::try_from(x).ok())?
                        .map_or(other, TagValue::Shorts)
                }
                (TiffDataType::Long, other) => {
                    convert_unsigned_target(&other, tag, tracker, |x| u32::try_from(x).ok())?
                        .map_or(other, TagValue::Longs)
                }
                (TiffDataType::Ifd, other) => {
                    convert_unsigned_target(&other, tag, tracker, |x| u32::try_from(x).ok())?
                        .map_or(other, TagValue::Ifds)
                }
                (TiffDataType::Long8, other) => {
                    convert_to_u64_vec(&other, tracker)?.map_or(other, TagValue::Long8s)
                }
                (TiffDataType::Ifd8, other) => {
                    convert_to_u64_vec(&other, tracker)?.map_or(other, TagValue::Ifd8s)
                }
                (TiffDataType::SByte, other) => {
                    convert_signed_target(&other, tag, tracker, |x| i8::try_from(x).ok())?
                        .map_or(other, TagValue::SBytes)
                }
                (TiffDataType::SShort, other) => {
                    convert_signed_target(&other, tag, tracker, |x| i16::try_from(x).ok())?
                        .map_or(other, TagValue::SShorts)
                }
                (TiffDataType::SLong, other) => {
                    convert_signed_target(&other, tag, tracker, |x| i32::try_from(x).ok())?
                        .map_or(other, TagValue::SLongs)
                }
                (TiffDataType::SLong8, other) => {
                    convert_to_i64_vec(&other, tracker)?.map_or(other, TagValue::SLong8s)
                }
                (_, other) => other,
            }
        };

        if !can_promote_on_read(value.data_type(), meta.data_type) {
            let name = registry
                .find_field_in(self.domain, tag, None)
                .map_or("", FieldInfo::name);
            return Err(TiffError::InvalidParameter(format!(
                "tag {} (`{name}`) incompatible value type {:?}",
                tag,
                value.data_type()
            )));
        }

        self.validate_count_parts(
            registry,
            tag,
            meta.write_count,
            &value,
            allow_oversized_ascii,
        )?;
        Ok(value)
    }

    fn commit_field_value(&mut self, tag: u32, tag_u16: u16, bit_pos: u16, value: TagValue) {
        if self.domain == FieldDomain::Main
            && let Some(idx) = hot_slot_index(tag_u16)
        {
            match &mut self.hot_slots[idx] {
                Some(slot) => update_tag_slot_in_place(slot, value),
                slot @ None => *slot = Some(value),
            }
        } else if let Some(slot) = self.entries.get_mut(&tag_u16) {
            update_tag_slot_in_place(slot, value);
        } else {
            self.entries.insert(tag_u16, value);
        }
        self.default_set_mask |= default_tag_mask(tag);
        self.set_bit(bit_pos);
    }

    fn set_field_inner(
        &mut self,
        registry: &mut FieldRegistry,
        tag: u32,
        value: TagValue,
        allow_oversized_ascii: bool,
        tracker: Option<&AllocTracker>,
    ) -> Result<()> {
        if tag == tag_ids::PERSAMPLE {
            return self.set_persample_inner(&value, tracker);
        }
        let prepared = self.prepare_field_for_commit_mut_inner(
            registry,
            tag,
            value,
            allow_oversized_ascii,
            tracker,
        )?;
        self.commit_prepared_field(Some(registry), prepared);
        Ok(())
    }

    pub(crate) fn validate_ascii_str_set(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        s: &str,
    ) -> Result<(u16, Option<FieldSetMeta>)> {
        if tag == tag_ids::PERSAMPLE {
            return Err(TiffError::InvalidParameter(
                "PERSAMPLE expects integer".into(),
            ));
        }
        if s.contains('\0') {
            return Err(TiffError::InvalidParameter(
                "ASCII tag value contains embedded NUL byte".into(),
            ));
        }
        let tag_u16 = u16::try_from(tag).map_err(|_| TiffError::InvalidTag(u16::MAX))?;
        let Some(field) = registry.find_field_in_preferred(self.domain, tag, TiffDataType::Ascii)
        else {
            if self.auto_register_anonymous {
                return Ok((tag_u16, None));
            }
            return Err(TiffError::InvalidTag(tag_u16));
        };
        if self.writing_started && !field.ok_to_change {
            return Err(TiffError::InvalidParameter(format!(
                "cannot modify tag {} (`{}`) after writing started",
                tag,
                field.name()
            )));
        }
        let meta = FieldSetMeta {
            data_type: field.data_type,
            bit_pos: field.bit_pos,
            write_count: field.write_count,
            pass_count: field.pass_count,
        };
        if !can_promote_on_read(TiffDataType::Ascii, meta.data_type) {
            return Err(TiffError::InvalidParameter(format!(
                "tag {} (`{}`) incompatible value type {:?}",
                tag,
                field.name(),
                TiffDataType::Ascii
            )));
        }
        self.validate_count_raw(
            registry,
            tag,
            meta.write_count,
            true,
            s.len().saturating_add(1),
            false,
        )?;
        Ok((tag_u16, Some(meta)))
    }

    pub(crate) fn set_ascii_str_validated(
        &mut self,
        registry: &mut Arc<FieldRegistry>,
        tag: u32,
        tag_u16: u16,
        meta: Option<FieldSetMeta>,
        s: &str,
    ) -> Result<()> {
        let meta = if let Some(m) = meta {
            m
        } else {
            let field =
                Arc::make_mut(registry).register_anonymous(self.domain, tag, TiffDataType::Ascii);
            FieldSetMeta {
                data_type: field.data_type,
                bit_pos: field.bit_pos,
                write_count: field.write_count,
                pass_count: field.pass_count,
            }
        };
        if let Some(slot) = self.get_entry_mut(tag_u16) {
            let need_alloc = match &mut *slot {
                TagValue::Ascii(dst) if reuse_slot_cap(dst.capacity(), s.len()) => {
                    dst.clear();
                    dst.push_str(s);
                    false
                }
                TagValue::Ascii(dst) => {
                    *dst = String::new();
                    true
                }
                other => {
                    *other = TagValue::Ascii(String::new());
                    true
                }
            };
            if need_alloc && let TagValue::Ascii(dst) = slot {
                let bytes = u64::try_from(s.len()).unwrap_or(u64::MAX);
                dst.try_reserve_exact(s.len())
                    .map_err(|_| TiffError::AllocationLimitExceeded {
                        requested: bytes,
                        limit: bytes,
                    })?;
                dst.push_str(s);
            }
            self.default_set_mask |= default_tag_mask(tag);
            self.set_bit(meta.bit_pos);
            return Ok(());
        }
        let mut owned = String::new();
        let bytes = u64::try_from(s.len()).unwrap_or(u64::MAX);
        owned
            .try_reserve_exact(s.len())
            .map_err(|_| TiffError::AllocationLimitExceeded {
                requested: bytes,
                limit: bytes,
            })?;
        owned.push_str(s);
        self.commit_field_value(tag, tag_u16, meta.bit_pos, TagValue::Ascii(owned));
        Ok(())
    }

    fn validate_count_parts(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        write_count: FieldCount,
        value: &TagValue,
        allow_oversized_ascii: bool,
    ) -> Result<()> {
        self.validate_count_raw(
            registry,
            tag,
            write_count,
            matches!(value, TagValue::Ascii(_) | TagValue::MultiAscii(_)),
            value.element_count(),
            allow_oversized_ascii,
        )
    }

    fn validate_count_raw(
        &self,
        registry: &FieldRegistry,
        tag: u32,
        write_count: FieldCount,
        is_ascii: bool,
        count: usize,
        allow_oversized_ascii: bool,
    ) -> Result<()> {
        let is_persample_tag = matches!(
            tag,
            tag_ids::BITSPERSAMPLE
                | tag_ids::MINSAMPLEVALUE
                | tag_ids::MAXSAMPLEVALUE
                | tag_ids::SAMPLEFORMAT
                | tag_ids::SMINSAMPLEVALUE
                | tag_ids::SMAXSAMPLEVALUE
        );
        let spp = self.samples_per_pixel();

        if is_persample_tag && self.persample == PerSampleMode::Multi {
            if let Some(expected_spp) = spp
                && count != usize::from(expected_spp)
            {
                return Err(TiffError::InvalidParameter(format!(
                    "tag {tag} in PERSAMPLE_MULTI mode expects {expected_spp} values, got {count}"
                )));
            }
            return Ok(());
        }

        match write_count {
            FieldCount::Fixed(expected) => {
                let exp = usize::from(expected);
                if is_ascii {
                    if !allow_oversized_ascii && count > exp {
                        return Err(TiffError::InvalidParameter(format!(
                            "ASCII tag {tag} exceeds fixed max length {exp}: got {count}"
                        )));
                    }
                } else if count != exp {
                    let name = registry
                        .find_field_in(self.domain, tag, None)
                        .map_or("", FieldInfo::name);
                    return Err(TiffError::InvalidParameter(format!(
                        "tag {tag} (`{name}`) expects {exp} values, got {count}"
                    )));
                }
            }
            FieldCount::SamplesPerPixel => {
                let exp = usize::from(spp.unwrap_or(1));
                if count != exp && count != 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "tag {tag} expects {exp} (SamplesPerPixel) values, got {count}"
                    )));
                }
            }
            FieldCount::Variable | FieldCount::Variable2 | FieldCount::Zero => {}
        }
        Ok(())
    }
}

static DEF_LONGS_0: LazyLock<TagValue> = LazyLock::new(|| TagValue::Longs(vec![0]));
static DEF_LONGS_1: LazyLock<TagValue> = LazyLock::new(|| TagValue::Longs(vec![1]));
static DEF_LONGS_U32_MAX: LazyLock<TagValue> = LazyLock::new(|| TagValue::Longs(vec![u32::MAX]));
static DEF_SHORTS_0: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(vec![0]));
static DEF_SHORTS_1: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(vec![1]));
static DEF_SHORTS_2: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(vec![2]));
static DEF_SHORTS_4: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(vec![4]));
static DEF_SHORTS_EMPTY: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(Vec::new()));
static DEF_SHORTS_2_2: LazyLock<TagValue> = LazyLock::new(|| TagValue::Shorts(vec![2, 2]));
static DEF_WHITEPOINT: LazyLock<TagValue> = LazyLock::new(|| {
    TagValue::Floats(vec![
        f32::from_bits(0x3eb1_0516),
        f32::from_bits(0x3eb7_953c),
    ])
});
static DEF_YCBCR_COEFFS: LazyLock<TagValue> =
    LazyLock::new(|| TagValue::Floats(vec![0.299, 0.587, 0.114]));
static DEF_RBW_YCBCR: LazyLock<TagValue> =
    LazyLock::new(|| TagValue::Floats(vec![0.0, 255.0, 128.0, 255.0, 128.0, 255.0]));
static DEF_RBW_1: LazyLock<TagValue> =
    LazyLock::new(|| TagValue::Floats(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
static DEF_RBW_8: LazyLock<TagValue> =
    LazyLock::new(|| TagValue::Floats(vec![0.0, 255.0, 0.0, 255.0, 0.0, 255.0]));
static DEF_RBW_16: LazyLock<TagValue> =
    LazyLock::new(|| TagValue::Floats(vec![0.0, 65535.0, 0.0, 65535.0, 0.0, 65535.0]));

impl TagStore {
    /// Returns the raw stored [`TagValue`] if present (`TIFFGetField`).
    #[inline]
    #[must_use]
    pub fn get_field(&self, tag: u32) -> Option<&TagValue> {
        let tag_u16 = u16::try_from(tag).ok()?;
        self.get_entry_ref(tag_u16)
    }

    /// Returns the stored [`TagValue`], or the canonical `LibTIFF` 4.7.2 default (`TIFFGetFieldDefaulted`).
    ///
    /// Unbudgeted `TransferFunction` synthesis is capped at `BitsPerSample <= 16`; use
    /// [`Self::get_field_defaulted_budgeted`] when `AllocTracker` enforcement up to `bps <= 24` is needed.
    #[inline]
    #[must_use]
    pub fn get_field_defaulted(&self, tag: u32) -> Option<Cow<'_, TagValue>> {
        let mask = default_tag_mask(tag);
        if mask != 0 && self.domain == FieldDomain::Main && (self.default_set_mask & mask) == 0 {
            return self.default_value_cow(tag);
        }
        if let Some(val) = self.get_field(tag) {
            return Some(Cow::Borrowed(val));
        }
        if self.domain != FieldDomain::Main {
            return None;
        }
        self.default_value_cow(tag)
    }

    /// Allocation-budgeted variant of [`Self::get_field_defaulted`] enforcing `tracker` before
    /// synthesizing large defaults such as high-bit-depth `TransferFunction` ramps (up to `bps <= 24`).
    #[inline]
    pub fn get_field_defaulted_budgeted(
        &self,
        tag: u32,
        tracker: Option<&AllocTracker>,
    ) -> Result<Option<Cow<'_, TagValue>>> {
        let mask = default_tag_mask(tag);
        if (mask == 0 || self.domain != FieldDomain::Main || (self.default_set_mask & mask) != 0)
            && let Some(val) = self.get_field(tag)
        {
            return Ok(Some(Cow::Borrowed(val)));
        }
        if self.domain != FieldDomain::Main {
            return Ok(None);
        }
        if tag == tag_ids::TRANSFERFUNCTION {
            let bps = self.bits_per_sample();
            if bps > 24 {
                return Ok(None);
            }
            return self
                .synthesize_transfer_function(bps, tracker)
                .map(|v| Some(Cow::Owned(v)));
        }
        Ok(self.default_value_cow(tag))
    }

    fn synthesize_transfer_function(
        &self,
        bps: u16,
        tracker: Option<&AllocTracker>,
    ) -> Result<TagValue> {
        let len = 1usize << bps;
        let extra = self.get_field(tag_ids::EXTRASAMPLES).map_or(0u16, |v| {
            u16::try_from(v.element_count()).unwrap_or(u16::MAX)
        });
        let spp = self.samples_per_pixel().unwrap_or(1);
        let channels = if spp.saturating_sub(extra) > 1 {
            3usize
        } else {
            1usize
        };
        let total_elems = len
            .checked_mul(channels)
            .ok_or(TiffError::Overflow("TransferFunction element count"))?;
        let bytes = checked_elem_bytes(total_elems, 2)?;
        let _guard = tracker.map(|t| t.try_alloc(bytes)).transpose()?;
        let mut table = try_alloc_vec_for_slice::<u16>(total_elems)?;
        #[allow(clippy::cast_precision_loss)]
        let max_i = (len - 1) as f64;
        for i in 0..len {
            #[allow(clippy::cast_precision_loss)]
            let norm = (i as f64) / max_i;
            let v = (norm.powf(2.2) * 65535.0).round();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            table.push(v as u16);
        }
        if channels == 3 {
            table.extend_from_within(0..len);
            table.extend_from_within(0..len);
        }
        Ok(TagValue::Shorts(table))
    }

    fn bits_per_sample(&self) -> u16 {
        self.get_field(tag_ids::BITSPERSAMPLE)
            .and_then(TagValue::first_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(1)
    }

    fn samples_per_pixel(&self) -> Option<u16> {
        self.get_field(tag_ids::SAMPLESPERPIXEL)
            .and_then(TagValue::first_u64)
            .and_then(|v| u16::try_from(v).ok())
    }

    fn max_sample_value_for_bps(&self) -> u16 {
        let bps = self.bits_per_sample();
        if bps >= 16 {
            u16::MAX
        } else {
            let max = (1u32 << bps) - 1;
            u16::try_from(max).unwrap_or(u16::MAX)
        }
    }

    #[inline]
    fn default_value_cow(&self, tag: u32) -> Option<Cow<'static, TagValue>> {
        match tag {
            tag_ids::SUBFILETYPE => Some(Cow::Borrowed(&DEF_LONGS_0)),
            tag_ids::BITSPERSAMPLE
            | tag_ids::COMPRESSION
            | tag_ids::THRESHHOLDING
            | tag_ids::FILLORDER
            | tag_ids::ORIENTATION
            | tag_ids::SAMPLESPERPIXEL
            | tag_ids::PLANARCONFIG
            | tag_ids::INKSET
            | tag_ids::SAMPLEFORMAT
            | tag_ids::YCBCRPOSITIONING => Some(Cow::Borrowed(&DEF_SHORTS_1)),
            tag_ids::ROWSPERSTRIP => Some(Cow::Borrowed(&DEF_LONGS_U32_MAX)),
            tag_ids::MINSAMPLEVALUE | tag_ids::MATTEING | tag_ids::DATATYPE => {
                Some(Cow::Borrowed(&DEF_SHORTS_0))
            }
            tag_ids::MAXSAMPLEVALUE => Some(Cow::Owned(TagValue::Shorts(vec![
                self.max_sample_value_for_bps(),
            ]))),
            tag_ids::RESOLUTIONUNIT => Some(Cow::Borrowed(&DEF_SHORTS_2)),
            tag_ids::TRANSFERFUNCTION => {
                let bps = self.bits_per_sample();
                if bps > 16 {
                    return None;
                }
                self.synthesize_transfer_function(bps, None)
                    .ok()
                    .map(Cow::Owned)
            }
            tag_ids::PREDICTOR => {
                let comp = self
                    .get_field(tag_ids::COMPRESSION)
                    .and_then(TagValue::first_u64)
                    .unwrap_or(1);
                if matches!(comp, 5 | 8 | 32909 | 32946 | 34925 | 50000) {
                    Some(Cow::Borrowed(&DEF_SHORTS_1))
                } else {
                    None
                }
            }
            tag_ids::GROUP3OPTIONS => {
                let comp = self
                    .get_field(tag_ids::COMPRESSION)
                    .and_then(TagValue::first_u64)
                    .unwrap_or(1);
                (comp == 3).then_some(Cow::Borrowed(&DEF_LONGS_0))
            }
            tag_ids::GROUP4OPTIONS => {
                let comp = self
                    .get_field(tag_ids::COMPRESSION)
                    .and_then(TagValue::first_u64)
                    .unwrap_or(1);
                (comp == 4).then_some(Cow::Borrowed(&DEF_LONGS_0))
            }
            tag_ids::WHITEPOINT => Some(Cow::Borrowed(&DEF_WHITEPOINT)),
            tag_ids::NUMBEROFINKS => Some(Cow::Borrowed(&DEF_SHORTS_4)),
            tag_ids::DOTRANGE => Some(Cow::Owned(TagValue::Shorts(vec![
                0,
                self.max_sample_value_for_bps(),
            ]))),
            tag_ids::EXTRASAMPLES => Some(Cow::Borrowed(&DEF_SHORTS_EMPTY)),
            tag_ids::YCBCRCOEFFICIENTS => Some(Cow::Borrowed(&DEF_YCBCR_COEFFS)),
            tag_ids::YCBCRSUBSAMPLING => Some(Cow::Borrowed(&DEF_SHORTS_2_2)),
            tag_ids::REFERENCEBLACKWHITE => {
                let photometric = self
                    .get_field(tag_ids::PHOTOMETRIC)
                    .and_then(TagValue::first_u64)
                    .unwrap_or(1);
                if photometric == 6 {
                    Some(Cow::Borrowed(&DEF_RBW_YCBCR))
                } else {
                    let bps = self.bits_per_sample();
                    match bps {
                        1 => Some(Cow::Borrowed(&DEF_RBW_1)),
                        8 => Some(Cow::Borrowed(&DEF_RBW_8)),
                        16 => Some(Cow::Borrowed(&DEF_RBW_16)),
                        _ => {
                            #[allow(clippy::cast_precision_loss)]
                            let nv = if bps >= 32 {
                                u32::MAX as f32
                            } else {
                                ((1u32 << bps) - 1) as f32
                            };
                            Some(Cow::Owned(TagValue::Floats(vec![
                                0.0, nv, 0.0, nv, 0.0, nv,
                            ])))
                        }
                    }
                }
            }
            tag_ids::IMAGEDEPTH | tag_ids::TILEDEPTH => Some(Cow::Borrowed(&DEF_LONGS_1)),
            _ => None,
        }
    }

    /// Removes `tag` from the store (`TIFFUnsetField`), returning `true` if it was present.
    pub fn unset_field(&mut self, registry: &FieldRegistry, tag: u32) -> bool {
        let Ok(tag_u16) = u16::try_from(tag) else {
            return false;
        };
        let removed = if self.domain == FieldDomain::Main
            && let Some(idx) = hot_slot_index(tag_u16)
        {
            self.hot_slots[idx].take().is_some()
        } else {
            self.entries.remove(&tag_u16).is_some()
        };
        if !removed {
            return false;
        }
        self.default_set_mask &= !default_tag_mask(tag);
        if let Some(field) = registry.find_field_in(self.domain, tag, None) {
            let bit = field.bit_pos;
            let mut still_used = self.entries.keys().any(|&other| {
                registry
                    .find_field_in(self.domain, u32::from(other), None)
                    .is_some_and(|f| f.bit_pos == bit)
            });
            if !still_used && self.domain == FieldDomain::Main {
                still_used = self.hot_slots.iter().enumerate().any(|(idx, slot)| {
                    slot.is_some()
                        && registry
                            .find_field_in(self.domain, u32::from(HOT_SLOT_TAGS[idx]), None)
                            .is_some_and(|f| f.bit_pos == bit)
                });
            }
            if !still_used {
                self.clear_bit(bit);
            }
        }
        true
    }

    /// Returns `true` if `tag` has an explicitly set value.
    #[must_use]
    pub fn has_field(&self, tag: u32) -> bool {
        u16::try_from(tag).is_ok_and(|t| self.get_entry_ref(t).is_some())
    }

    /// Returns the number of explicitly set tags.
    #[must_use]
    pub fn len(&self) -> usize {
        let hot_count = if self.domain == FieldDomain::Main {
            self.hot_slots.iter().filter(|s| s.is_some()).count()
        } else {
            0
        };
        hot_count + self.entries.len()
    }

    /// Returns `true` if no tags have been explicitly set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
            && (self.domain != FieldDomain::Main || self.hot_slots.iter().all(Option::is_none))
    }

    /// Iterates over all explicitly set `(tag, value)` pairs in ascending tag order.
    pub fn iter(&self) -> impl Iterator<Item = (u16, &TagValue)> {
        let hot_idx = if self.domain == FieldDomain::Main {
            0
        } else {
            HOT_SLOT_TAGS.len()
        };
        TagStoreIter {
            hot_slots: &self.hot_slots,
            hot_idx,
            entries: self.entries.iter().peekable(),
        }
    }
}

struct TagStoreIter<'a> {
    hot_slots: &'a [Option<TagValue>; 11],
    hot_idx: usize,
    entries: std::iter::Peekable<std::collections::btree_map::Iter<'a, u16, TagValue>>,
}

impl<'a> Iterator for TagStoreIter<'a> {
    type Item = (u16, &'a TagValue);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.hot_idx < HOT_SLOT_TAGS.len() && self.hot_slots[self.hot_idx].is_none() {
            self.hot_idx += 1;
        }
        let next_hot = self
            .hot_slots
            .get(self.hot_idx)
            .and_then(|slot| slot.as_ref().map(|v| (HOT_SLOT_TAGS[self.hot_idx], v)));
        match (next_hot, self.entries.peek()) {
            (Some((htag, hval)), Some(&(&etag, _))) => {
                if htag < etag {
                    self.hot_idx += 1;
                    Some((htag, hval))
                } else {
                    self.entries.next().map(|(&k, v)| (k, v))
                }
            }
            (Some((htag, hval)), None) => {
                self.hot_idx += 1;
                Some((htag, hval))
            }
            (None, Some(_)) => self.entries.next().map(|(&k, v)| (k, v)),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::types::ALL_DATA_TYPES;

    #[test]
    fn test_rationals_and_zero_denominator_safety() {
        let r_ok = Rational::new(300, 1);
        assert!(!r_ok.is_zero_denominator());
        assert!((r_ok.to_f64().unwrap() - 300.0).abs() < 1e-12);
        assert!((r_ok.to_f32().unwrap() - 300.0).abs() < 1e-6);

        let r_zero = Rational::new(42, 0);
        assert!(r_zero.is_zero_denominator());
        assert!(r_zero.to_f64().is_err());
        assert!(r_zero.to_f32().is_err());
        assert_eq!(r_zero.to_f64_or_zero().to_bits(), 0);
        assert_eq!(r_zero.to_f32_or_zero().to_bits(), 0);

        let sr_ok = SRational::new(-15, 2);
        assert!(!sr_ok.is_zero_denominator());
        assert!((sr_ok.to_f64().unwrap() + 7.5).abs() < 1e-12);
        assert!((sr_ok.to_f32().unwrap() + 7.5).abs() < 1e-6);

        let sr_zero = SRational::new(-15, 0);
        assert!(sr_zero.is_zero_denominator());
        assert!(sr_zero.to_f64().is_err());
        assert!(sr_zero.to_f32().is_err());
        assert_eq!(sr_zero.to_f64_or_zero().to_bits(), 0);
        assert_eq!(sr_zero.to_f32_or_zero().to_bits(), 0);

        assert_eq!(Rational::from_f64(0.0).unwrap(), Rational::new(0, 1));
        assert_eq!(Rational::from_f64(72.0).unwrap(), Rational::new(72, 1));
        assert_eq!(Rational::from_f64(0.299).unwrap(), Rational::new(299, 1000));
        let pi_rat = Rational::from_f64(core::f64::consts::PI).unwrap();
        assert!((pi_rat.to_f64().unwrap() - core::f64::consts::PI).abs() < 1e-9);
        assert!(Rational::from_f64(-1.0).is_err());
        assert!(Rational::from_f64(f64::NAN).is_err());
        assert!(Rational::from_f64(1e20).is_err());
        assert_eq!(SRational::from_f64(-1.5).unwrap(), SRational::new(-3, 2));
        assert!(SRational::from_f64(f64::INFINITY).is_err());
        assert!(SRational::from_f64(3_000_000_000.0).is_err());
        assert!(SRational::from_f64(1e20).is_err());
    }

    #[test]
    fn test_ascii_and_ink_names_multi_nul() {
        assert_eq!(parse_single_ascii(b"Hello\0World\0"), "Hello");
        assert_eq!(encode_single_ascii("TIFF"), b"TIFF\0");

        let inks = vec![
            String::from("Cyan"),
            String::from("Magenta"),
            String::from("Yellow"),
            String::from("Black"),
        ];
        let raw = encode_multi_ascii(&inks);
        assert_eq!(raw, b"Cyan\0Magenta\0Yellow\0Black\0");
        assert_eq!(parse_multi_ascii(&raw), inks);
        assert!(parse_multi_ascii(b"").is_empty());
        assert!(parse_multi_ascii(b"\0").is_empty());
        assert_eq!(encode_multi_ascii(&[]), vec![0]);
    }

    #[test]
    fn test_all_17_value_round_trips_classic_and_bigtiff() {
        let samples = vec![
            TagValue::Bytes(vec![1, 2, 3]),
            TagValue::Ascii(String::from("Google")),
            TagValue::MultiAscii(vec![String::from("Cyan"), String::from("Black")]),
            TagValue::Shorts(vec![10, 20, 30]),
            TagValue::Longs(vec![100_000, 200_000]),
            TagValue::Rationals(vec![Rational::new(72, 1), Rational::new(5, 0)]),
            TagValue::SBytes(vec![-5, 0, 127]),
            TagValue::Undefined(vec![0xDE, 0xAD, 0xBE, 0xEF]),
            TagValue::SShorts(vec![-300, 300]),
            TagValue::SLongs(vec![-100_000, 100_000]),
            TagValue::SRationals(vec![SRational::new(-3, 2), SRational::new(1, 0)]),
            TagValue::Floats(vec![1.5, -2.25]),
            TagValue::Doubles(vec![3.125, -4.5]),
            TagValue::Ifds(vec![64, 128]),
            TagValue::Long8s(vec![1, 42]),
            TagValue::SLong8s(vec![-10, 10]),
            TagValue::Ifd8s(vec![8, 1024]),
        ];

        for order in [ByteOrder::Little, ByteOrder::Big] {
            for container in [HeaderKind::Classic, HeaderKind::BigTiff] {
                for val in &samples {
                    let is_multi = matches!(val, TagValue::MultiAscii(_));
                    let (dt, count, bytes) = val.to_bytes(order, container).unwrap();
                    assert_eq!(count, val.element_count());
                    assert!(!val.is_empty());
                    let decoded = TagValue::from_bytes(dt, order, &bytes, is_multi).unwrap();
                    if container.is_bigtiff() {
                        assert_eq!(&decoded, val);
                    }
                    let _ = val.to_f64_lossy_vec();
                    let _ = val.first_u64();
                }
            }
        }

        // Classic overflow on >32-bit values
        assert!(
            TagValue::Long8s(vec![u64::MAX])
                .to_bytes(ByteOrder::Little, HeaderKind::Classic)
                .is_err()
        );
        assert!(
            TagValue::SLong8s(vec![i64::MIN])
                .to_bytes(ByteOrder::Little, HeaderKind::Classic)
                .is_err()
        );
        // NoType & misaligned bytes errors
        assert!(TagValue::from_bytes(TiffDataType::NoType, ByteOrder::Little, &[], false).is_err());
        assert!(
            TagValue::from_bytes(TiffDataType::Short, ByteOrder::Little, &[1, 2, 3], false)
                .is_err()
        );

        let empty_multi = TagValue::MultiAscii(Vec::new());
        assert!(empty_multi.is_empty());
        assert_eq!(empty_multi.element_count(), 1);
        assert!(empty_multi.to_f64_lossy_vec().is_none());
        let _ = ALL_DATA_TYPES;
    }

    #[test]
    fn test_tag_store_persample_defaults_unset_and_validation() {
        let mut reg = FieldRegistry::libtiff_core();
        let mut store = TagStore::default();
        assert_eq!(store.domain(), FieldDomain::Main);
        assert!(store.is_empty());

        // Defaults
        assert_eq!(
            store.get_field_defaulted(tag_ids::COMPRESSION).as_deref(),
            Some(&TagValue::Shorts(vec![1]))
        );
        assert_eq!(
            store.get_field_defaulted(tag_ids::ROWSPERSTRIP).as_deref(),
            Some(&TagValue::Longs(vec![u32::MAX]))
        );
        assert!(store.get_field_defaulted(tag_ids::PREDICTOR).is_none());
        assert!(store.get_field_defaulted(tag_ids::GROUP3OPTIONS).is_none());
        assert!(store.get_field_defaulted(tag_ids::GROUP4OPTIONS).is_none());

        // Setting Compression=5 merges Predictor and enables default Predictor=1
        store
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![5]))
            .unwrap();
        assert_eq!(
            store.get_field_defaulted(tag_ids::PREDICTOR).as_deref(),
            Some(&TagValue::Shorts(vec![1]))
        );

        // Fax options defaults
        store
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![3]))
            .unwrap();
        assert_eq!(
            store.get_field_defaulted(tag_ids::GROUP3OPTIONS).as_deref(),
            Some(&TagValue::Longs(vec![0]))
        );
        store
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Shorts(vec![4]))
            .unwrap();
        assert_eq!(
            store.get_field_defaulted(tag_ids::GROUP4OPTIONS).as_deref(),
            Some(&TagValue::Longs(vec![0]))
        );

        // BitsPerSample=8 updates MaxSampleValue, DotRange, TransferFunction
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        assert_eq!(
            store
                .get_field_defaulted(tag_ids::MAXSAMPLEVALUE)
                .as_deref(),
            Some(&TagValue::Shorts(vec![255]))
        );
        assert_eq!(
            store.get_field_defaulted(tag_ids::DOTRANGE).as_deref(),
            Some(&TagValue::Shorts(vec![0, 255]))
        );
        let tf = store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .expect("TransferFunction default expected");
        assert_eq!(tf.element_count(), 256);

        // YCbCr vs RGB ReferenceBlackWhite
        store
            .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![6]))
            .unwrap();
        assert_eq!(
            store
                .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
                .as_deref(),
            Some(&TagValue::Floats(vec![
                0.0, 255.0, 128.0, 255.0, 128.0, 255.0
            ]))
        );
        store
            .set_field(&mut reg, tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]))
            .unwrap();
        assert_eq!(
            store
                .get_field_defaulted(tag_ids::REFERENCEBLACKWHITE)
                .as_deref(),
            Some(&TagValue::Floats(vec![0.0, 255.0, 0.0, 255.0, 0.0, 255.0]))
        );

        // PERSAMPLE_MULTI
        store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![3]),
            )
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Longs(vec![1]))
            .unwrap();
        assert_eq!(store.persample_mode(), PerSampleMode::Multi);
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::BITSPERSAMPLE,
                    TagValue::Shorts(vec![8, 16, 8])
                )
                .is_ok()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::BITSPERSAMPLE,
                    TagValue::Shorts(vec![8, 8])
                )
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Longs(vec![2]))
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, tag_ids::PERSAMPLE, TagValue::Ascii("bad".into()))
                .is_err()
        );

        // ok_to_change after writing started
        store.set_writing_started(true);
        assert!(
            store
                .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![10]))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::IMAGEDESCRIPTION,
                    TagValue::Ascii("ok".into())
                )
                .is_ok()
        );
        store.set_writing_started(false);

        // Anonymous auto-registration vs disabled
        store
            .set_field(&mut reg, 65055, TagValue::Longs(vec![99]))
            .unwrap();
        assert!(reg.field_with_tag(65055).unwrap().is_anonymous);
        assert!(store.is_bit_set(crate::tags::types::field_bits::CUSTOM));

        store.set_auto_register_anonymous(false);
        assert!(
            store
                .set_field(&mut reg, 65056, TagValue::Longs(vec![1]))
                .is_err()
        );

        // Unset field & bitset clearing
        assert!(store.unset_field(&reg, 65055));
        assert!(!store.unset_field(&reg, 65055));
        assert!(!store.unset_field(&reg, 100_000));
        assert!(!store.has_field(65055));
        assert!(!store.is_bit_set(999));

        // Validation errors (wrong type, fixed count mismatch, SPP mismatch, ASCII too long)
        assert!(
            store
                .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Ascii("x".into()))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::WHITEPOINT,
                    TagValue::Rationals(vec![Rational::new(1, 3)])
                )
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::MINSAMPLEVALUE,
                    TagValue::Shorts(vec![1, 2])
                )
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::DATETIME,
                    TagValue::Ascii("123456789012345678901".into())
                )
                .is_err()
        );

        // EXIF store returns None on get_field_defaulted
        let mut exif_store = TagStore::new(FieldDomain::Exif);
        assert!(exif_store.get_field_defaulted(33434).is_none());
        exif_store
            .set_field(
                &mut reg,
                33434,
                TagValue::Rationals(vec![Rational::new(1, 125)]),
            )
            .unwrap();
        assert_eq!(exif_store.len(), 1);
        assert!(exif_store.iter().next().is_some());
        assert!(exif_store.unset_field(&reg, 33434));

        // Float/Double to Rational/SRational set_field normalization + errors
        store
            .set_field(
                &mut reg,
                tag_ids::XRESOLUTION,
                TagValue::Doubles(vec![300.0]),
            )
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::XRESOLUTION),
            Some(&TagValue::Rationals(vec![Rational::new(300, 1)]))
        );
        store
            .set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![72.0]))
            .unwrap();
        assert!(
            store
                .set_field(&mut reg, tag_ids::XRESOLUTION, TagValue::Floats(vec![-1.0]))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::XRESOLUTION,
                    TagValue::Doubles(vec![-1.0])
                )
                .is_err()
        );
        store
            .set_field(&mut reg, tag_ids::DECODE, TagValue::Floats(vec![-0.5, 1.5]))
            .unwrap();
        store
            .set_field(
                &mut reg,
                tag_ids::DECODE,
                TagValue::Doubles(vec![-0.25, 0.75]),
            )
            .unwrap();
        assert!(
            store
                .set_field(&mut reg, tag_ids::DECODE, TagValue::Floats(vec![f32::NAN]))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::DECODE,
                    TagValue::Doubles(vec![f64::INFINITY])
                )
                .is_err()
        );

        // Additional coverage: PerSampleMode::from_u16(0), set_persample_mode, >65535 tag errors,
        // shared bit_pos unset behavior, 16-bit max_sample_value, and SamplesPerPixel count validation
        assert_eq!(PerSampleMode::from_u16(0), Ok(PerSampleMode::Merged));
        store.set_persample_mode(PerSampleMode::Merged);
        assert_eq!(store.persample_mode(), PerSampleMode::Merged);
        assert!(
            store
                .set_field(&mut reg, 70_000, TagValue::Longs(vec![1]))
                .is_err()
        );
        assert!(store.get_field(70_000).is_none());

        store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![100]))
            .unwrap();
        store
            .set_field(&mut reg, tag_ids::IMAGELENGTH, TagValue::Longs(vec![200]))
            .unwrap();
        assert!(store.is_bit_set(crate::tags::types::field_bits::IMAGE_DIMENSIONS));
        assert!(store.unset_field(&reg, tag_ids::IMAGEWIDTH));
        // Still used by ImageLength
        assert!(store.is_bit_set(crate::tags::types::field_bits::IMAGE_DIMENSIONS));
        assert!(store.unset_field(&reg, tag_ids::IMAGELENGTH));
        assert!(!store.is_bit_set(crate::tags::types::field_bits::IMAGE_DIMENSIONS));

        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        assert_eq!(
            store.get_field_defaulted(tag_ids::BITSPERSAMPLE).as_deref(),
            Some(&TagValue::Shorts(vec![16]))
        );
        assert_eq!(
            store
                .get_field_defaulted(tag_ids::MAXSAMPLEVALUE)
                .as_deref(),
            Some(&TagValue::Shorts(vec![u16::MAX]))
        );

        for def_tag in [
            tag_ids::SUBFILETYPE,
            tag_ids::MINSAMPLEVALUE,
            tag_ids::RESOLUTIONUNIT,
            tag_ids::WHITEPOINT,
            tag_ids::NUMBEROFINKS,
            tag_ids::EXTRASAMPLES,
            tag_ids::YCBCRCOEFFICIENTS,
            tag_ids::YCBCRSUBSAMPLING,
            tag_ids::IMAGEDEPTH,
            tag_ids::TILEDEPTH,
        ] {
            assert!(store.get_field_defaulted(def_tag).is_some());
        }
        assert!(store.get_field_defaulted(tag_ids::ARTIST).is_none());

        // Custom FieldCount::SamplesPerPixel validation
        reg.merge_field_info(&[crate::tags::types::FieldInfo::custom(
            65111,
            "SppCustom",
            TiffDataType::Short,
            FieldCount::SamplesPerPixel,
            FieldCount::SamplesPerPixel,
            false,
            crate::tags::types::SetGetType::C0Uint16,
            true,
        )]);
        assert!(
            store
                .set_field(&mut reg, 65111, TagValue::Shorts(vec![1, 2]))
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, 65111, TagValue::Shorts(vec![1, 2, 3]))
                .is_ok()
        );

        // Wave R1 checks: cached Cow::Borrowed defaults, TransferFunction bps>24 / 3-channel,
        // and NUL rejection in Ascii.
        assert_eq!(
            store.get_field_defaulted(tag_ids::PLANARCONFIG),
            Some(Cow::Borrowed(&TagValue::Shorts(vec![1])))
        );
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        let tf_rgb = store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .expect("RGB TransferFunction");
        assert_eq!(tf_rgb.element_count(), 256 * 3);
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
            .unwrap();
        assert!(
            store
                .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
                .is_none()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::IMAGEDESCRIPTION,
                    TagValue::Ascii(String::from("bad\0nul"))
                )
                .is_err()
        );

        // Unbudgeted get_field_defaulted caps TransferFunction at bps <= 16;
        // budgeted helper supports up to bps <= 24 and honors AllocTracker limits.
        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![16]))
            .unwrap();
        let tf16 = store
            .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
            .expect("bps=16 TransferFunction");
        assert_eq!(tf16.element_count(), 65536 * 3);

        store
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![24]))
            .unwrap();
        assert!(
            store
                .get_field_defaulted(tag_ids::TRANSFERFUNCTION)
                .is_none()
        );
        let tight_opts = crate::common::OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            ..Default::default()
        };
        let tight_tracker = AllocTracker::new(&tight_opts);
        assert!(
            store
                .get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&tight_tracker))
                .is_err()
        );
        // Non-TransferFunction path on get_field_defaulted_budgeted + 1-channel bps=24 budget check.
        assert!(
            store
                .get_field_defaulted_budgeted(tag_ids::COMPRESSION, Some(&tight_tracker))
                .unwrap()
                .is_some()
        );
        store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![1]),
            )
            .unwrap();
        let one_ch_opts = crate::common::OpenOptions {
            max_single_mem_alloc: Some(64 * 1024 * 1024),
            max_cumulated_mem_alloc: Some(64 * 1024 * 1024),
            ..Default::default()
        };
        let one_ch_tracker = AllocTracker::new(&one_ch_opts);
        let tf24 = store
            .get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&one_ch_tracker))
            .unwrap()
            .expect("1ch bps=24 TransferFunction fits in 64 MiB");
        assert_eq!(tf24.element_count(), 1usize << 24);

        // set_field_from_ifd permits oversized ASCII on read while set_field still rejects it.
        let long_dt = "2026:11:24 20:00:00 extra-bytes";
        assert!(
            store
                .set_field(&mut reg, tag_ids::DATETIME, TagValue::Ascii(long_dt.into()))
                .is_err()
        );
        store
            .set_field_from_ifd(&mut reg, tag_ids::DATETIME, TagValue::Ascii(long_dt.into()))
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::DATETIME),
            Some(&TagValue::Ascii(long_dt.into()))
        );

        // Merged -> Multi PerSample expansion for 1-element per-sample tags + repeat_tag_value_to_spp
        let mut ps_store = TagStore::default();
        ps_store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![3]),
            )
            .unwrap();
        ps_store
            .set_field(&mut reg, tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![2]))
            .unwrap();
        ps_store
            .set_field(
                &mut reg,
                tag_ids::PERSAMPLE,
                TagValue::Shorts(vec![PerSampleMode::Multi as u16]),
            )
            .unwrap();
        assert_eq!(
            ps_store.get_field(tag_ids::SAMPLEFORMAT),
            Some(&TagValue::Shorts(vec![2, 2, 2]))
        );
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Bytes(vec![7]), 3),
            TagValue::Bytes(v) if v == [7, 7, 7]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Longs(vec![9]), 2),
            TagValue::Longs(v) if v == [9, 9]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Rationals(vec![Rational::new(1, 2)]), 2),
            TagValue::Rationals(v) if v.len() == 2
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::SRationals(vec![SRational::new(-1, 2)]), 2),
            TagValue::SRationals(v) if v.len() == 2
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Doubles(vec![1.5]), 2),
            TagValue::Doubles(v) if v.len() == 2
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Undefined(vec![5]), 2),
            TagValue::Undefined(v) if v == [5, 5]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Ascii(String::from("x")), 3),
            TagValue::Ascii(s) if s == "x"
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Ifds(vec![3]), 2),
            TagValue::Ifds(v) if v == [3, 3]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Long8s(vec![4]), 2),
            TagValue::Long8s(v) if v == [4, 4]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::SLong8s(vec![-4]), 2),
            TagValue::SLong8s(v) if v == [-4, -4]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Ifd8s(vec![5]), 2),
            TagValue::Ifd8s(v) if v == [5, 5]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::MultiAscii(vec![String::from("a")]), 2),
            TagValue::MultiAscii(v) if v.len() == 1
        ));
        let exif_store = TagStore::new(FieldDomain::Exif);
        assert_eq!(
            exif_store
                .get_field_defaulted_budgeted(tag_ids::IMAGEWIDTH, None)
                .unwrap(),
            None
        );
        let mut high_bps = TagStore::default();
        high_bps
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
            .unwrap();
        assert_eq!(
            high_bps
                .get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, None)
                .unwrap(),
            None
        );

        // Additional repeat_tag_value_to_spp variants (L674-687), default REFERENCEBLACKWHITE bps (L1222-1234),
        // unset_field with shared bit_pos (L1263), and TRANSFERFUNCTION OOM closure (L1104-1106).
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::SBytes(vec![-2]), 2),
            TagValue::SBytes(v) if v == [-2, -2]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::SShorts(vec![-3]), 2),
            TagValue::SShorts(v) if v == [-3, -3]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::SLongs(vec![-4]), 2),
            TagValue::SLongs(v) if v == [-4, -4]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Floats(vec![1.5]), 2),
            TagValue::Floats(v) if v == [1.5, 1.5]
        ));
        assert!(matches!(
            repeat_tag_value_to_spp(&TagValue::Ascii(String::from("x")), 2),
            TagValue::Ascii(s) if s == "x"
        ));
        for bps in [1u16, 8, 16, 12] {
            let mut rbw_st = TagStore::default();
            rbw_st
                .set_field(
                    &mut reg,
                    tag_ids::BITSPERSAMPLE,
                    TagValue::Shorts(vec![bps]),
                )
                .unwrap();
            assert!(
                rbw_st
                    .get_field_defaulted_budgeted(tag_ids::REFERENCEBLACKWHITE, None)
                    .unwrap()
                    .is_some()
            );
        }
        let mut rbw_tr = TagStore::default();
        rbw_tr
            .set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        let tight = crate::common::AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(1),
            ..crate::common::OpenOptions::default()
        });
        assert!(
            rbw_tr
                .get_field_defaulted_budgeted(tag_ids::TRANSFERFUNCTION, Some(&tight))
                .is_err()
        );

        let mut shared = TagStore::default();
        shared
            .set_field(&mut reg, 65010, TagValue::Longs(vec![1]))
            .unwrap();
        shared
            .set_field(&mut reg, 65011, TagValue::Longs(vec![2]))
            .unwrap();
        assert!(shared.unset_field(&reg, 65010));
    }

    #[test]
    fn test_wave3a_narrowing_normalization_budgeted_and_with_ref() {
        let mut reg = FieldRegistry::libtiff_core();
        reg.merge_field_info(&[
            FieldInfo::custom(
                65210,
                "ByteCustom",
                TiffDataType::Byte,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::C0Uint8,
                true,
            ),
            FieldInfo::custom(
                65211,
                "Long8Custom",
                TiffDataType::Long8,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Uint64,
                true,
            ),
            FieldInfo::custom(
                65212,
                "SByteCustom",
                TiffDataType::SByte,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Sint8,
                true,
            ),
            FieldInfo::custom(
                65213,
                "SShortCustom",
                TiffDataType::SShort,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Sint16,
                true,
            ),
            FieldInfo::custom(
                65214,
                "SLongCustom",
                TiffDataType::SLong,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Sint32,
                true,
            ),
            FieldInfo::custom(
                65215,
                "DoubleCustom",
                TiffDataType::Double,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Double,
                true,
            ),
            FieldInfo::custom(
                65216,
                "IfdCustom",
                TiffDataType::Ifd,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Uint32,
                true,
            ),
            FieldInfo::custom(
                65217,
                "Ifd8Custom",
                TiffDataType::Ifd8,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                crate::tags::types::SetGetType::Uint64,
                true,
            ),
        ]);

        let mut store = TagStore::default();
        // Promotion normalization to canonical field_dt
        store
            .set_field(
                &mut reg,
                tag_ids::YCBCRSUBSAMPLING,
                TagValue::Bytes(vec![2, 1]),
            )
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::YCBCRSUBSAMPLING),
            Some(&TagValue::Shorts(vec![2, 1]))
        );
        store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Shorts(vec![640]))
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::IMAGEWIDTH),
            Some(&TagValue::Longs(vec![640]))
        );
        store
            .set_field(&mut reg, 65211, TagValue::Shorts(vec![42]))
            .unwrap();
        assert_eq!(store.get_field(65211), Some(&TagValue::Long8s(vec![42])));
        store
            .set_field(&mut reg, tag_ids::COMPRESSION, TagValue::Longs(vec![1]))
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::COMPRESSION),
            Some(&TagValue::Shorts(vec![1]))
        );

        // In-range narrowing + Bytes/Undefined/Float/IFD normalizations
        store
            .set_field(&mut reg, 65210, TagValue::Longs(vec![200]))
            .unwrap();
        assert_eq!(store.get_field(65210), Some(&TagValue::Bytes(vec![200])));
        store
            .set_field(&mut reg, 65212, TagValue::SLongs(vec![-12]))
            .unwrap();
        assert_eq!(store.get_field(65212), Some(&TagValue::SBytes(vec![-12])));
        store
            .set_field(&mut reg, 65213, TagValue::SLong8s(vec![-300]))
            .unwrap();
        assert_eq!(store.get_field(65213), Some(&TagValue::SShorts(vec![-300])));
        store
            .set_field(&mut reg, 65214, TagValue::SLong8s(vec![123_456]))
            .unwrap();
        assert_eq!(
            store.get_field(65214),
            Some(&TagValue::SLongs(vec![123_456]))
        );
        store
            .set_field(&mut reg, 65215, TagValue::Floats(vec![2.5]))
            .unwrap();
        assert_eq!(store.get_field(65215), Some(&TagValue::Doubles(vec![2.5])));
        store
            .set_field(&mut reg, 65216, TagValue::Longs(vec![1024]))
            .unwrap();
        assert_eq!(store.get_field(65216), Some(&TagValue::Ifds(vec![1024])));
        store
            .set_field(&mut reg, 65217, TagValue::Long8s(vec![4096]))
            .unwrap();
        assert_eq!(store.get_field(65217), Some(&TagValue::Ifd8s(vec![4096])));
        store
            .set_field(
                &mut reg,
                tag_ids::SOFTWARE,
                TagValue::Bytes(b"Soft\0".to_vec()),
            )
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::SOFTWARE),
            Some(&TagValue::Ascii(String::from("Soft")))
        );
        // Same-slot in-place overwrite with larger ASCII string
        store
            .set_field(
                &mut reg,
                tag_ids::SOFTWARE,
                TagValue::Ascii(String::from("MuchLongerSoftwareString")),
            )
            .unwrap();
        // Shorter overwrite reuses capacity
        store
            .set_field(
                &mut reg,
                tag_ids::SOFTWARE,
                TagValue::Ascii(String::from("S")),
            )
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::SOFTWARE),
            Some(&TagValue::Ascii(String::from("S")))
        );

        // Out-of-range integer narrowing MUST fail
        assert!(
            store
                .set_field(&mut reg, 65210, TagValue::Longs(vec![300]))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::COMPRESSION,
                    TagValue::Longs(vec![70_000])
                )
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::IMAGEWIDTH,
                    TagValue::Long8s(vec![u64::from(u32::MAX) + 1])
                )
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, 65212, TagValue::SLongs(vec![200]))
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, 65213, TagValue::SLongs(vec![40_000]))
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, 65214, TagValue::SLong8s(vec![i64::MAX]))
                .is_err()
        );
        assert!(
            store
                .set_field(
                    &mut reg,
                    tag_ids::WHITEPOINT,
                    TagValue::Undefined(vec![1, 2])
                )
                .is_err()
        );

        // parse_multi_ascii_budgeted: tight budget failure & valid/lossy UTF-8
        let tiny = AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(8),
            ..Default::default()
        });
        assert!(parse_multi_ascii_budgeted(b"Cyan\0Magenta\0", Some(&tiny)).is_err());
        let ok_lossy = parse_multi_ascii_budgeted(b"A\0\xFF\0", None).unwrap();
        assert_eq!(ok_lossy.len(), 2);

        // set_field_budgeted PERSAMPLE Merged -> Multi atomic check against tight tracker
        let mut ps = TagStore::default();
        ps.set_field(
            &mut reg,
            tag_ids::SAMPLESPERPIXEL,
            TagValue::Shorts(vec![4]),
        )
        .unwrap();
        ps.set_field(&mut reg, tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
            .unwrap();
        let tight_ps = AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(4),
            ..Default::default()
        });
        assert!(
            ps.set_field_budgeted(
                &mut reg,
                tag_ids::PERSAMPLE,
                TagValue::Shorts(vec![PerSampleMode::Multi as u16]),
                Some(&tight_ps),
            )
            .is_err()
        );
        assert_eq!(ps.persample_mode(), PerSampleMode::Merged);
        assert_eq!(
            ps.get_field(tag_ids::BITSPERSAMPLE),
            Some(&TagValue::Shorts(vec![8]))
        );

        // set_field_with_ref paths
        let core_ref = FieldRegistry::libtiff_core();
        let full_ref = FieldRegistry::full();
        let mut ref_store = TagStore::default();
        assert!(
            ref_store
                .set_field_with_ref(
                    &core_ref,
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![1]),
                    None
                )
                .unwrap()
        );
        assert!(
            !ref_store
                .set_field_with_ref(
                    &core_ref,
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![5]),
                    None
                )
                .unwrap()
        );
        assert_eq!(
            ref_store.get_field(tag_ids::COMPRESSION),
            Some(&TagValue::Shorts(vec![1]))
        );
        assert!(
            ref_store
                .set_field_with_ref(
                    &full_ref,
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![5]),
                    None
                )
                .unwrap()
        );
        assert_eq!(
            ref_store.get_field(tag_ids::COMPRESSION),
            Some(&TagValue::Shorts(vec![5]))
        );
        assert!(
            ref_store
                .set_field_with_ref(
                    &full_ref,
                    tag_ids::SMINSAMPLEVALUE,
                    TagValue::Doubles(vec![0.0]),
                    None
                )
                .unwrap()
        );
        assert!(
            !ref_store
                .set_field_with_ref(&full_ref, 65432, TagValue::Longs(vec![9]), None)
                .unwrap()
        );
        assert!(
            ref_store
                .set_field_with_ref(
                    &full_ref,
                    tag_ids::PERSAMPLE,
                    TagValue::Shorts(vec![0]),
                    None
                )
                .unwrap()
        );

        // Additional coverage gaps:
        // 1. try_alloc_vec_for_slice failure branch
        assert_alloc_limit(try_alloc_vec_for_slice::<u8>((isize::MAX as usize) + 1));
        // 2. repeat_tag_value_to_spp on element_count()==1 Ascii/MultiAscii (L777) & fallback (L782)
        assert_eq!(
            repeat_tag_value_to_spp(&TagValue::Ascii(String::new()), 2),
            TagValue::Ascii(String::new())
        );
        assert_eq!(
            repeat_tag_value_to_spp(&TagValue::MultiAscii(Vec::new()), 2),
            TagValue::MultiAscii(Vec::new())
        );
        assert_eq!(
            repeat_tag_value_to_spp(&TagValue::Bytes(vec![7]), usize::MAX),
            TagValue::Bytes(vec![7])
        );
        // 3. convert_signed_target SBytes -> SShort (L933)
        store
            .set_field(&mut reg, 65213, TagValue::SBytes(vec![-5]))
            .unwrap();
        assert_eq!(store.get_field(65213), Some(&TagValue::SShorts(vec![-5])));
        // 4. set_field_with_ref anonymous disabled & writing_started !ok_to_change
        ref_store.set_auto_register_anonymous(false);
        assert_invalid_tag(
            ref_store.set_field_with_ref(&full_ref, 65499, TagValue::Longs(vec![1]), None),
            65499,
        );
        ref_store.set_writing_started(true);
        assert_invalid_param(ref_store.set_field_with_ref(
            &full_ref,
            tag_ids::IMAGEWIDTH,
            TagValue::Longs(vec![10]),
            None,
        ));
        // 5. prepare_field_value Undefined->Byte (L1181), Ifd->Long (L1183), and Ifd conversion (L1211-1218)
        store
            .set_field(&mut reg, 65210, TagValue::Undefined(vec![77]))
            .unwrap();
        assert_eq!(store.get_field(65210), Some(&TagValue::Bytes(vec![77])));
        store
            .set_field(&mut reg, tag_ids::IMAGEWIDTH, TagValue::Ifds(vec![64]))
            .unwrap();
        assert_eq!(
            store.get_field(tag_ids::IMAGEWIDTH),
            Some(&TagValue::Longs(vec![64]))
        );
        store
            .set_field(&mut reg, 65216, TagValue::Shorts(vec![512]))
            .unwrap();
        assert_eq!(store.get_field(65216), Some(&TagValue::Ifds(vec![512])));
        assert!(
            store
                .set_field(&mut reg, 65216, TagValue::Long8s(vec![u64::MAX]))
                .is_err()
        );
        assert!(
            store
                .set_field(&mut reg, 65216, TagValue::Ascii(String::from("bad")))
                .is_err()
        );

        // 6. Budgeted signed/float conversions & SLong8 target (L913, 922, 925, 938, 1240-1242)
        let gen_tracker = AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(64 * 1024),
            max_cumulated_mem_alloc: Some(64 * 1024),
            ..Default::default()
        });
        reg.merge_field_info(&[
            FieldInfo::custom(
                65220,
                "UndefAny",
                TiffDataType::Undefined,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Other,
                true,
            ),
            FieldInfo::custom(
                65221,
                "SByteAny",
                TiffDataType::SByte,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Sint8,
                true,
            ),
            FieldInfo::custom(
                65222,
                "SLongAny",
                TiffDataType::SLong,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Sint32,
                true,
            ),
            FieldInfo::custom(
                65223,
                "Long8Any",
                TiffDataType::Long8,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Uint64,
                true,
            ),
            FieldInfo::custom(
                65224,
                "Ifd8Any",
                TiffDataType::Ifd8,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Uint64,
                true,
            ),
            FieldInfo::custom(
                65225,
                "SLong8Any",
                TiffDataType::SLong8,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Sint64,
                true,
            ),
            FieldInfo::custom(
                65226,
                "FloatAny",
                TiffDataType::Float,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Float,
                true,
            ),
            FieldInfo::custom(
                65227,
                "DoubleAny",
                TiffDataType::Double,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                crate::tags::types::SetGetType::Double,
                true,
            ),
        ]);
        store
            .set_field_budgeted(
                &mut reg,
                65221,
                TagValue::SLongs(vec![-3, 4]),
                Some(&gen_tracker),
            )
            .unwrap();
        assert_eq!(store.get_field(65221), Some(&TagValue::SBytes(vec![-3, 4])));
        store
            .set_field_budgeted(
                &mut reg,
                65225,
                TagValue::SShorts(vec![-7, 42]),
                Some(&gen_tracker),
            )
            .unwrap();
        assert_eq!(
            store.get_field(65225),
            Some(&TagValue::SLong8s(vec![-7, 42]))
        );
        assert!(
            store
                .set_field_budgeted(&mut reg, 65225, TagValue::Bytes(vec![1]), None)
                .is_err()
        );
        store
            .set_field_budgeted(
                &mut reg,
                tag_ids::XRESOLUTION,
                TagValue::Doubles(vec![72.0]),
                Some(&gen_tracker),
            )
            .unwrap();

        // 7. In-place slot overwrite both capacity-grow (*dst = src) and capacity-reuse paths (L951-971)
        let mut ow = TagStore::default();
        ow.set_field(&mut reg, 65220, TagValue::Undefined(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65220, TagValue::Undefined(vec![2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65221, TagValue::SBytes(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65221, TagValue::SBytes(vec![-2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65222, TagValue::SLongs(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65222, TagValue::SLongs(vec![-2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65223, TagValue::Long8s(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65223, TagValue::Long8s(vec![2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65224, TagValue::Ifd8s(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65224, TagValue::Ifd8s(vec![2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65225, TagValue::SLong8s(vec![1]))
            .unwrap();
        ow.set_field(&mut reg, 65225, TagValue::SLong8s(vec![-2; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65226, TagValue::Floats(vec![1.0]))
            .unwrap();
        ow.set_field(&mut reg, 65226, TagValue::Floats(vec![2.0; 24]))
            .unwrap();
        ow.set_field(&mut reg, 65227, TagValue::Doubles(vec![1.0]))
            .unwrap();
        ow.set_field(&mut reg, 65227, TagValue::Doubles(vec![2.0; 24]))
            .unwrap();
        assert_eq!(ow.get_field(65227), Some(&TagValue::Doubles(vec![2.0; 24])));

        // 8. PERSAMPLE Merged -> Multi success completes L1123
        ps.set_field(
            &mut reg,
            tag_ids::PERSAMPLE,
            TagValue::Shorts(vec![PerSampleMode::Multi as u16]),
        )
        .unwrap();
        assert_eq!(ps.persample_mode(), PerSampleMode::Multi);
        assert_eq!(
            ps.get_field(tag_ids::BITSPERSAMPLE),
            Some(&TagValue::Shorts(vec![8, 8, 8, 8]))
        );
    }

    fn assert_err_kind<T>(res: Result<T>, sample: &TiffError) {
        let err = res.err().expect("expected Err result");
        assert_eq!(
            core::mem::discriminant(&err),
            core::mem::discriminant(sample),
        );
    }

    fn assert_alloc_limit<T>(res: Result<T>) {
        assert_err_kind(
            res,
            &TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            },
        );
    }

    fn assert_overflow<T>(res: Result<T>) {
        assert_err_kind(res, &TiffError::Overflow(""));
    }

    fn assert_invalid_tag<T: core::fmt::Debug>(res: Result<T>, expected: u16) {
        assert_eq!(res.unwrap_err(), TiffError::InvalidTag(expected));
    }

    fn assert_invalid_param<T>(res: Result<T>) {
        assert_err_kind(res, &TiffError::InvalidParameter(String::new()));
    }

    #[test]
    fn test_values_region_coverage_edges() {
        use crate::tags::types::SetGetType;
        let mut reg = FieldRegistry::libtiff_core();
        let custom_infos = [
            (
                65301u32,
                "CByte",
                TiffDataType::Byte,
                SetGetType::Uint8,
                false,
            ),
            (
                65302,
                "CShort",
                TiffDataType::Short,
                SetGetType::Uint16,
                false,
            ),
            (
                65303,
                "CLong",
                TiffDataType::Long,
                SetGetType::Uint32,
                false,
            ),
            (65304, "CIfd", TiffDataType::Ifd, SetGetType::Ifd8, false),
            (
                65305,
                "CLong8",
                TiffDataType::Long8,
                SetGetType::Uint64,
                false,
            ),
            (65306, "CIfd8", TiffDataType::Ifd8, SetGetType::Ifd8, false),
            (
                65307,
                "CSByte",
                TiffDataType::SByte,
                SetGetType::Sint8,
                false,
            ),
            (
                65308,
                "CSShort",
                TiffDataType::SShort,
                SetGetType::Sint16,
                false,
            ),
            (
                65309,
                "CSLong",
                TiffDataType::SLong,
                SetGetType::Sint32,
                false,
            ),
            (
                65310,
                "CSLong8",
                TiffDataType::SLong8,
                SetGetType::Sint64,
                false,
            ),
            (
                65311,
                "CDouble",
                TiffDataType::Double,
                SetGetType::Double,
                false,
            ),
            (
                65312,
                "CRat",
                TiffDataType::Rational,
                SetGetType::Double,
                false,
            ),
            (
                65313,
                "CSRat",
                TiffDataType::SRational,
                SetGetType::Double,
                false,
            ),
            (
                65314,
                "CMultiAscii",
                TiffDataType::Ascii,
                SetGetType::Ascii,
                true,
            ),
        ];
        let infos: Vec<_> = custom_infos
            .into_iter()
            .map(|(id, name, dt, sg, pass_count)| {
                crate::tags::types::FieldInfo::custom(
                    id,
                    name,
                    dt,
                    crate::tags::types::FieldCount::Variable,
                    crate::tags::types::FieldCount::Variable,
                    true,
                    sg,
                    pass_count,
                )
            })
            .collect();
        reg.merge_field_info(&infos);

        // 1. Overflow helpers
        assert_overflow(checked_multi_ascii_bytes(usize::MAX, 1));
        let near_max_segs =
            usize::try_from(u64::MAX / u64::try_from(size_of::<String>()).unwrap()).unwrap();
        assert_overflow(checked_multi_ascii_bytes(near_max_segs, 100));
        assert_overflow(checked_elem_bytes(usize::MAX, 2));

        // 2. OOM on try_alloc_vec_for_slice & repeat_tag_value_to_spp_fallible across all types
        let oom_count = |elem_size: usize| -> usize { (isize::MAX as usize / elem_size) + 1 };
        assert_alloc_limit(try_alloc_vec_for_slice::<String>(oom_count(size_of::<
            String,
        >())));
        assert_alloc_limit(try_alloc_vec_for_slice::<u8>(oom_count(1)));
        assert_alloc_limit(try_alloc_vec_for_slice::<i8>(oom_count(1)));
        assert_alloc_limit(try_alloc_vec_for_slice::<u16>(oom_count(2)));
        assert_alloc_limit(try_alloc_vec_for_slice::<i16>(oom_count(2)));
        assert_alloc_limit(try_alloc_vec_for_slice::<u32>(oom_count(4)));
        assert_alloc_limit(try_alloc_vec_for_slice::<i32>(oom_count(4)));
        assert_alloc_limit(try_alloc_vec_for_slice::<u64>(oom_count(8)));
        assert_alloc_limit(try_alloc_vec_for_slice::<i64>(oom_count(8)));
        assert_alloc_limit(try_alloc_vec_for_slice::<f32>(oom_count(4)));
        assert_alloc_limit(try_alloc_vec_for_slice::<f64>(oom_count(8)));
        assert_alloc_limit(try_alloc_vec_for_slice::<Rational>(oom_count(size_of::<
            Rational,
        >())));
        assert_alloc_limit(try_alloc_vec_for_slice::<SRational>(oom_count(size_of::<
            SRational,
        >())));
        assert_overflow(try_alloc_vec_for_slice::<u16>(usize::MAX));
        assert_overflow(alloc_budgeted_vec::<u16>(usize::MAX, None));
        assert_alloc_limit(alloc_budgeted_vec::<u16>(oom_count(2), None));

        let one_vals = [
            (TagValue::Bytes(vec![1]), 1),
            (TagValue::Undefined(vec![1]), 1),
            (TagValue::SBytes(vec![1]), 1),
            (TagValue::Shorts(vec![1]), 2),
            (TagValue::SShorts(vec![1]), 2),
            (TagValue::Longs(vec![1]), 4),
            (TagValue::SLongs(vec![1]), 4),
            (TagValue::Ifds(vec![1]), 4),
            (TagValue::Long8s(vec![1]), 8),
            (TagValue::SLong8s(vec![1]), 8),
            (TagValue::Ifd8s(vec![1]), 8),
            (
                TagValue::Rationals(vec![Rational::new(1, 1)]),
                size_of::<Rational>(),
            ),
            (
                TagValue::SRationals(vec![SRational::new(1, 1)]),
                size_of::<SRational>(),
            ),
            (TagValue::Floats(vec![1.0]), 4),
            (TagValue::Doubles(vec![1.0]), 8),
        ];
        for (val, elem_sz) in one_vals {
            assert_alloc_limit(repeat_tag_value_to_spp_fallible(&val, oom_count(elem_sz)));
        }

        // 3. Budgeted conversions (success + tight tracker + range errors)
        let tiny = AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(1),
            ..Default::default()
        });
        let mut store = TagStore::default();
        for (src, tag_u64, expected_u64) in [
            (TagValue::Bytes(vec![1, 2]), 65305, vec![1u64, 2]),
            (TagValue::Shorts(vec![3, 4]), 65305, vec![3, 4]),
            (TagValue::Longs(vec![5, 6]), 65305, vec![5, 6]),
            (TagValue::Ifds(vec![7, 8]), 65305, vec![7, 8]),
        ] {
            assert_alloc_limit(store.set_field_budgeted(
                &mut reg,
                tag_u64,
                src.clone(),
                Some(&tiny),
            ));
            store
                .set_field_budgeted(&mut reg, tag_u64, src, None)
                .unwrap();
            assert_eq!(
                store.get_field(tag_u64),
                Some(&TagValue::Long8s(expected_u64))
            );
        }
        store
            .set_field_budgeted(&mut reg, 65305, TagValue::Ifd8s(vec![9, 10]), None)
            .unwrap();
        assert_eq!(store.get_field(65305), Some(&TagValue::Long8s(vec![9, 10])));
        for (src, expected) in [
            (TagValue::Bytes(vec![1, 2]), vec![1u64, 2]),
            (TagValue::Shorts(vec![3, 4]), vec![3, 4]),
            (TagValue::Longs(vec![5, 6]), vec![5, 6]),
            (TagValue::Ifds(vec![7, 8]), vec![7, 8]),
        ] {
            assert_alloc_limit(store.set_field_budgeted(&mut reg, 65306, src.clone(), Some(&tiny)));
            store
                .set_field_budgeted(&mut reg, 65306, src, None)
                .unwrap();
            assert_eq!(store.get_field(65306), Some(&TagValue::Ifd8s(expected)));
        }
        store
            .set_field_budgeted(&mut reg, 65306, TagValue::Long8s(vec![9, 10]), None)
            .unwrap();
        assert_eq!(store.get_field(65306), Some(&TagValue::Ifd8s(vec![9, 10])));
        // Signed 64-bit coercions + budget failure
        for (src, expected) in [
            (TagValue::SBytes(vec![-1, 2]), vec![-1i64, 2]),
            (TagValue::SShorts(vec![-3, 4]), vec![-3, 4]),
            (TagValue::SLongs(vec![-5, 6]), vec![-5, 6]),
        ] {
            assert_alloc_limit(store.set_field_budgeted(&mut reg, 65310, src.clone(), Some(&tiny)));
            store
                .set_field_budgeted(&mut reg, 65310, src, None)
                .unwrap();
            assert_eq!(store.get_field(65310), Some(&TagValue::SLong8s(expected)));
        }
        assert_alloc_limit(store.set_field_budgeted(
            &mut reg,
            65308,
            TagValue::SBytes(vec![-1, 2]),
            Some(&tiny),
        ));
        assert_invalid_param(store.set_field(&mut reg, 65307, TagValue::SShorts(vec![300])));
        assert_invalid_param(store.set_field(&mut reg, 65308, TagValue::SLongs(vec![100_000])));
        assert_invalid_param(store.set_field(&mut reg, 65309, TagValue::SLong8s(vec![i64::MAX])));
        assert_alloc_limit(store.set_field_budgeted(
            &mut reg,
            65302,
            TagValue::Bytes(vec![1, 2]),
            Some(&tiny),
        ));

        // Floats -> Doubles + Rationals/SRationals tight tracker & errors + MultiAscii Bytes/Undefined
        assert_alloc_limit(store.set_field_budgeted(
            &mut reg,
            65311,
            TagValue::Floats(vec![1.5, 2.5]),
            Some(&tiny),
        ));
        store
            .set_field_budgeted(&mut reg, 65311, TagValue::Floats(vec![1.5, 2.5]), None)
            .unwrap();
        assert_eq!(
            store.get_field(65311),
            Some(&TagValue::Doubles(vec![1.5, 2.5]))
        );

        assert_alloc_limit(store.set_field_budgeted(
            &mut reg,
            65312,
            TagValue::Doubles(vec![0.5, 1.5]),
            Some(&tiny),
        ));
        assert_invalid_param(store.set_field(&mut reg, 65312, TagValue::Floats(vec![-1.0])));
        assert_invalid_param(store.set_field(&mut reg, 65313, TagValue::Doubles(vec![f64::NAN])));

        assert_alloc_limit(store.set_field_budgeted(
            &mut reg,
            65314,
            TagValue::Undefined(b"A\0B\0".to_vec()),
            Some(&tiny),
        ));
        store
            .set_field_budgeted(&mut reg, 65314, TagValue::Bytes(b"C\0D\0".to_vec()), None)
            .unwrap();
        assert_eq!(
            store.get_field(65314),
            Some(&TagValue::MultiAscii(vec!["C".into(), "D".into()]))
        );

        // 4. set_field_with_ref PERSAMPLE, tag > u16::MAX, prepare_field_value errors
        assert_invalid_param(store.set_field_with_ref(
            &reg,
            tag_ids::PERSAMPLE,
            TagValue::Ascii("bad".into()),
            None,
        ));
        assert_invalid_tag(
            store.set_field_with_ref(
                &reg,
                u32::from(u16::MAX) + 1,
                TagValue::Bytes(vec![1]),
                None,
            ),
            u16::MAX,
        );
        assert_invalid_param(store.set_field_with_ref(
            &reg,
            tag_ids::COMPRESSION,
            TagValue::Ascii("bad".into()),
            None,
        ));
        assert_invalid_param(store.set_field_with_ref(
            &reg,
            tag_ids::IMAGEWIDTH,
            TagValue::Long8s(vec![u64::from(u32::MAX) + 1]),
            None,
        ));

        // 5. synthesize_transfer_function overflow, OOM, and tight-tracker failure
        let mut tf_store = TagStore::default();
        assert_alloc_limit(tf_store.synthesize_transfer_function(8, Some(&tiny)));
        assert_alloc_limit(tf_store.synthesize_transfer_function(62, None));
        assert_overflow(tf_store.synthesize_transfer_function(63, None));
        tf_store
            .set_field(
                &mut reg,
                tag_ids::SAMPLESPERPIXEL,
                TagValue::Shorts(vec![3]),
            )
            .unwrap();
        assert_overflow(tf_store.synthesize_transfer_function(63, None));
        assert_invalid_param(store.set_field(&mut reg, 65305, TagValue::Ascii("bad".into())));
        assert_invalid_param(store.set_field(&mut reg, 65309, TagValue::Ascii("bad".into())));
        assert_invalid_param(store.set_field(&mut reg, 65310, TagValue::Ascii("bad".into())));

        // Cover Ifds/Ifd8s unsigned target coercions, Long8s/SLong8s direct vec coercions, and NUL ASCII in set_field_with_ref
        store
            .set_field(&mut reg, 65301, TagValue::Ifds(vec![1]))
            .unwrap();
        assert_eq!(store.get_field(65301), Some(&TagValue::Bytes(vec![1])));
        store
            .set_field(&mut reg, 65301, TagValue::Ifd8s(vec![2]))
            .unwrap();
        assert_eq!(store.get_field(65301), Some(&TagValue::Bytes(vec![2])));
        assert_eq!(
            convert_to_u64_vec(&TagValue::Long8s(vec![11]), None).unwrap(),
            Some(vec![11])
        );
        assert_eq!(
            convert_to_i64_vec(&TagValue::SLong8s(vec![-11]), None).unwrap(),
            Some(vec![-11])
        );
        assert_invalid_param(store.set_field_with_ref(
            &reg,
            tag_ids::SOFTWARE,
            TagValue::Ascii("a\0b".into()),
            None,
        ));
    }

    #[test]
    fn test_wave3a2_typed_scalar_set_field_with_ref_and_defaulted() {
        use crate::tags::types::SetGetType;
        let mut reg = FieldRegistry::full();
        reg.merge_field_info(&[
            FieldInfo::custom(
                65401,
                "TByte",
                TiffDataType::Byte,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Uint8,
                true,
            ),
            FieldInfo::custom(
                65402,
                "TIfd",
                TiffDataType::Ifd,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Ifd8,
                true,
            ),
            FieldInfo::custom(
                65403,
                "TLong8",
                TiffDataType::Long8,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Uint64,
                true,
            ),
            FieldInfo::custom(
                65404,
                "TIfd8",
                TiffDataType::Ifd8,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Ifd8,
                true,
            ),
            FieldInfo::custom(
                65405,
                "TNoType",
                TiffDataType::NoType,
                FieldCount::Variable,
                FieldCount::Variable,
                false,
                SetGetType::Double,
                true,
            ),
            FieldInfo::custom(
                65406,
                "TSRat",
                TiffDataType::SRational,
                FieldCount::Fixed(1),
                FieldCount::Fixed(1),
                false,
                SetGetType::Double,
                true,
            ),
        ]);

        let mut store = TagStore::default();
        // Fast typed insert + 0-alloc overwrite
        assert!(
            store
                .set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 640, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 800, None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(tag_ids::IMAGEWIDTH),
            Some(&TagValue::Longs(vec![800]))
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
        assert_eq!(
            store.get_field(tag_ids::BITSPERSAMPLE),
            Some(&TagValue::Shorts(vec![16]))
        );

        assert!(store.set_field_u64_with_ref(&reg, 65401, 42, None).unwrap());
        assert!(store.set_field_u64_with_ref(&reg, 65401, 99, None).unwrap());
        assert_eq!(store.get_field(65401), Some(&TagValue::Bytes(vec![99])));

        assert!(
            store
                .set_field_u32_with_ref(&reg, 65402, 128, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_u32_with_ref(&reg, 65402, 256, None)
                .unwrap()
        );
        assert_eq!(store.get_field(65402), Some(&TagValue::Ifds(vec![256])));

        assert!(
            store
                .set_field_u64_with_ref(&reg, 65403, u64::from(u32::MAX) + 7, None)
                .unwrap()
        );
        assert!(store.set_field_u64_with_ref(&reg, 65403, 9, None).unwrap());
        assert_eq!(store.get_field(65403), Some(&TagValue::Long8s(vec![9])));

        assert!(
            store
                .set_field_u64_with_ref(&reg, 65404, 512, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_u64_with_ref(&reg, 65404, 1024, None)
                .unwrap()
        );
        assert_eq!(store.get_field(65404), Some(&TagValue::Ifd8s(vec![1024])));

        assert!(
            store
                .set_field_rational_with_ref(
                    &reg,
                    tag_ids::XRESOLUTION,
                    Rational::new(300, 1),
                    None
                )
                .unwrap()
        );
        assert!(
            store
                .set_field_rational_with_ref(&reg, tag_ids::XRESOLUTION, Rational::new(72, 1), None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(tag_ids::XRESOLUTION),
            Some(&TagValue::Rationals(vec![Rational::new(72, 1)]))
        );

        assert!(
            store
                .set_field_f64_with_ref(&reg, tag_ids::YRESOLUTION, 96.0, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_f64_with_ref(&reg, tag_ids::YRESOLUTION, 150.0, None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(tag_ids::YRESOLUTION),
            Some(&TagValue::Rationals(vec![Rational::new(150, 1)]))
        );

        assert!(
            store
                .set_field_f64_with_ref(&reg, 65406, -1.5, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_f64_with_ref(&reg, 65406, 2.5, None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(65406),
            Some(&TagValue::SRationals(vec![SRational::new(5, 2)]))
        );

        assert!(
            store
                .set_field_f64_with_ref(&reg, 65405, 1.25, None)
                .unwrap()
        );
        assert!(
            store
                .set_field_f64_with_ref(&reg, 65405, 2.5, None)
                .unwrap()
        );
        assert_eq!(store.get_field(65405), Some(&TagValue::Doubles(vec![2.5])));

        // Variable slot shrinking from len 2 -> 1 reuses vec capacity
        store
            .set_field(&mut reg, 65405, TagValue::Shorts(vec![1, 2]))
            .unwrap();
        assert!(store.set_field_u16_with_ref(&reg, 65405, 7, None).unwrap());
        assert_eq!(store.get_field(65405), Some(&TagValue::Shorts(vec![7])));

        // Out-of-range fallback & error cases
        assert_invalid_param(store.set_field_u32_with_ref(
            &reg,
            tag_ids::BITSPERSAMPLE,
            70_000,
            None,
        ));
        assert_invalid_param(store.set_field_u64_with_ref(
            &reg,
            tag_ids::IMAGEWIDTH,
            u64::MAX,
            None,
        ));
        assert_invalid_param(store.set_field_u64_with_ref(&reg, 65401, 300, None));
        assert_invalid_param(store.set_field_u64_with_ref(&reg, 65402, u64::MAX, None));
        assert_invalid_param(store.set_field_f64_with_ref(&reg, tag_ids::XRESOLUTION, -1.0, None));
        assert_invalid_param(store.set_field_u16_with_ref(
            &reg,
            tag_ids::YCBCRSUBSAMPLING,
            2,
            None,
        ));
        assert!(
            store
                .set_field_u16_with_ref(&reg, tag_ids::PERSAMPLE, 0, None)
                .unwrap()
        );
        assert!(!store.set_field_u16_with_ref(&reg, 65498, 1, None).unwrap());

        // Borrowed unset Orientation under 0-byte single-alloc cap
        let zero_cap = AllocTracker::new(&crate::common::OpenOptions {
            max_single_mem_alloc: Some(0),
            max_cumulated_mem_alloc: Some(0),
            ..Default::default()
        });
        let def_orient = store
            .get_field_defaulted_budgeted(tag_ids::ORIENTATION, Some(&zero_cap))
            .unwrap()
            .unwrap();
        assert_eq!(def_orient.as_ref(), &TagValue::Shorts(vec![1]));
        assert_eq!(zero_cap.used_bytes(), 0);

        // Typed scalar fast-path remaining branches: u64->Long, NoType u32/Long8, SRational NaN,
        // ScalarFieldInput::{F64, Rational} into_tag_value, invalid tag/anon/writing_started/persample_multi
        assert!(
            store
                .set_field_u64_with_ref(&reg, tag_ids::IMAGEWIDTH, 70_000, None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(tag_ids::IMAGEWIDTH),
            Some(&TagValue::Longs(vec![70_000]))
        );
        assert!(
            store
                .set_field_u32_with_ref(&reg, 65405, 70_000, None)
                .unwrap()
        );
        assert_eq!(store.get_field(65405), Some(&TagValue::Longs(vec![70_000])));
        assert!(
            store
                .set_field_u64_with_ref(&reg, 65405, u64::from(u32::MAX) + 5, None)
                .unwrap()
        );
        assert_eq!(
            store.get_field(65405),
            Some(&TagValue::Long8s(vec![u64::from(u32::MAX) + 5]))
        );
        assert_invalid_param(store.set_field_f64_with_ref(&reg, 65406, f64::NAN, None));
        assert_invalid_param(store.set_field_f64_with_ref(&reg, tag_ids::IMAGEWIDTH, 1.5, None));
        assert_invalid_param(store.set_field_f64_with_ref(
            &reg,
            tag_ids::YCBCRSUBSAMPLING,
            2.0,
            None,
        ));
        assert_invalid_param(store.set_field_rational_with_ref(
            &reg,
            tag_ids::WHITEPOINT,
            Rational::new(1, 3),
            None,
        ));
        assert_invalid_tag(
            store.set_field_u16_with_ref(&reg, u32::from(u16::MAX) + 1, 1, None),
            u16::MAX,
        );
        store.set_auto_register_anonymous(false);
        assert_invalid_tag(store.set_field_u16_with_ref(&reg, 65498, 1, None), 65498);
        assert_invalid_tag(store.validate_ascii_str_set(&reg, 65498, "no-anon"), 65498);
        store.set_writing_started(true);
        assert_invalid_param(store.set_field_u32_with_ref(&reg, tag_ids::IMAGEWIDTH, 10, None));

        let mut ps_multi = TagStore::default();
        ps_multi
            .set_field_u16_with_ref(&reg, tag_ids::SAMPLESPERPIXEL, 3, None)
            .unwrap();
        ps_multi
            .set_field_u16_with_ref(&reg, tag_ids::PERSAMPLE, PerSampleMode::Multi as u16, None)
            .unwrap();
        assert_invalid_param(ps_multi.set_field_u16_with_ref(
            &reg,
            tag_ids::BITSPERSAMPLE,
            8,
            None,
        ));
    }

    #[test]
    fn test_w3a6_prepared_tag_commit_and_shrink_capacity() {
        let core_reg = FieldRegistry::libtiff_core();
        let mut reg = FieldRegistry::libtiff_core();
        let mut store = TagStore::default();

        // 1. prepare_field_for_commit validation & Ok(None) on anonymous & missing codec fields
        assert_invalid_param(store.prepare_field_for_commit(
            &core_reg,
            tag_ids::IMAGEDESCRIPTION,
            TagValue::Ascii(String::from("bad\0nul")),
            None,
        ));
        assert_invalid_tag(
            store.prepare_field_for_commit(
                &core_reg,
                u32::from(u16::MAX) + 1,
                TagValue::Shorts(vec![1]),
                None,
            ),
            u16::MAX,
        );
        assert!(
            store
                .prepare_field_for_commit(&core_reg, 65_123, TagValue::Shorts(vec![1]), None)
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .prepare_field_for_commit(
                    &core_reg,
                    tag_ids::COMPRESSION,
                    TagValue::Shorts(vec![5]),
                    None,
                )
                .unwrap()
                .is_none()
        );

        // 2. prepare_field_for_commit_mut merges codec fields via commit_prepared_field(Some)
        let prep_comp = store
            .prepare_field_for_commit_mut(
                &mut reg,
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![5]),
                None,
            )
            .unwrap();
        assert_eq!(prep_comp.merge_codec(), Some(5));
        assert_eq!(prep_comp.value(), &TagValue::Shorts(vec![5]));
        store.commit_prepared_field(Some(&mut reg), prep_comp);
        assert!(reg.find_field(tag_ids::PREDICTOR, None).is_some());

        // 3. prepare_field_for_commit Ok(Some) + commit_prepared_field(None) + auto_register=false/writing_started
        let prep_w = store
            .prepare_field_for_commit(&reg, tag_ids::IMAGEWIDTH, TagValue::Longs(vec![64]), None)
            .unwrap()
            .unwrap();
        assert_eq!(prep_w.merge_codec(), None);
        store.commit_prepared_field(None, prep_w);

        let prep_anon = store
            .prepare_field_for_commit_mut(&mut reg, 65_124, TagValue::Shorts(vec![1; 100]), None)
            .unwrap();
        store.commit_prepared_field(None, prep_anon);
        assert!(store.set_field_u16_with_ref(&reg, 65_124, 9, None).unwrap());
        assert_eq!(store.get_field(65_124), Some(&TagValue::Shorts(vec![9])));

        store.set_auto_register_anonymous(false);
        assert_invalid_tag(
            store.prepare_field_for_commit(&reg, 65_125, TagValue::Shorts(vec![1]), None),
            65_125,
        );
        assert_invalid_tag(
            store.prepare_field_for_commit_mut(&mut reg, 65_125, TagValue::Shorts(vec![1]), None),
            65_125,
        );

        store.set_writing_started(true);
        assert_invalid_param(store.prepare_field_for_commit(
            &reg,
            tag_ids::IMAGEWIDTH,
            TagValue::Longs(vec![32]),
            None,
        ));
        assert_invalid_param(store.prepare_field_for_commit_mut(
            &mut reg,
            tag_ids::IMAGEWIDTH,
            TagValue::Longs(vec![32]),
            None,
        ));

        let mut exif = TagStore::new(FieldDomain::Exif);
        let prep_exif_comp = exif
            .prepare_field_for_commit_mut(
                &mut reg,
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![5]),
                None,
            )
            .unwrap();
        assert_eq!(prep_exif_comp.merge_codec(), None);
        exif.commit_prepared_field(Some(&mut reg), prep_exif_comp);
    }
}
