// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Host tag read/write abstraction, `TagType`, `TagData`, error reporting,
//! and safe callback/memory host adapters (`S2-T05`).

use core::fmt;
use std::collections::BTreeMap;

use libtiff_core::{Rational as TiffRational, TagValue as TiffTagValue, TiffFile, TiffIo};

/// Canonical TIFF tag IDs belonging to `GeoTIFF` metadata (`33550..=34737`).
pub const GEOTIFF_TIFF_TAGS: &[u32] = &[
    crate::xtiff::tags::TIFFTAG_GEOPIXELSCALE as u32,
    crate::xtiff::tags::TIFFTAG_INTERGRAPH_MATRIX as u32,
    crate::xtiff::tags::TIFFTAG_GEOTIEPOINTS as u32,
    crate::xtiff::tags::TIFFTAG_JPL_CARTO_IFD as u32,
    crate::xtiff::tags::TIFFTAG_GEOTRANSMATRIX as u32,
    crate::xtiff::tags::TIFFTAG_GEOKEYDIRECTORY as u32,
    crate::xtiff::tags::TIFFTAG_GEODOUBLEPARAMS as u32,
    crate::xtiff::tags::TIFFTAG_GEOASCIIPARAMS as u32,
];

/// Native [`GeoTiffHost`] adapter backed directly by a [`libtiff_core::TiffFile`].
pub struct TiffFileHost<'a, I: TiffIo>(pub &'a mut TiffFile<I>);

impl<I: TiffIo> TiffFileHost<'_, I> {
    fn convert_tiff_value(tag: u16, val: &TiffTagValue) -> Result<TagData, GeoTiffError> {
        let converted = match val {
            TiffTagValue::Bytes(v) | TiffTagValue::Undefined(v) => TagData::Byte(v.clone()),
            TiffTagValue::Shorts(v) => TagData::Short(v.clone()),
            TiffTagValue::Longs(v) => TagData::Long(v.clone()),
            TiffTagValue::Rationals(v) => {
                TagData::Rational(v.iter().map(|r| [r.num, r.den]).collect())
            }
            // `TagStore` strips trailing NUL on ASCII strings; `GeoTiff` expects trailing NUL.
            TiffTagValue::Ascii(s) => TagData::from_ascii_str(s),
            TiffTagValue::Floats(v) => TagData::Float(v.clone()),
            TiffTagValue::Doubles(v) => TagData::Double(v.clone()),
            TiffTagValue::SBytes(v) => TagData::SByte(v.clone()),
            TiffTagValue::SShorts(v) => TagData::SShort(v.clone()),
            TiffTagValue::SLongs(v) => TagData::SLong(v.clone()),
            other => {
                return Err(GeoTiffError::HostError(format!(
                    "unsupported TIFF tag {tag} value type {:?}",
                    other.data_type()
                )));
            }
        };
        Ok(converted)
    }
}

impl<I: TiffIo> GeoTiffHost for TiffFileHost<'_, I> {
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        if tag == crate::xtiff::tags::TIFFTAG_GEOASCIIPARAMS
            && let Some(raw) = self.0.get_raw_ascii_field(tag)
        {
            let mut bytes = raw.to_vec();
            if bytes.last() != Some(&0) {
                bytes.push(0);
            }
            return Ok(Some(TagData::Ascii(bytes)));
        }
        let Some(val) = self.0.get_field(u32::from(tag)) else {
            return Ok(None);
        };
        Self::convert_tiff_value(tag, val.as_ref()).map(Some)
    }

    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        let Some(val) = self.0.get_field(u32::from(tag)) else {
            return Ok(None);
        };
        if let TiffTagValue::Doubles(v) = val.as_ref() {
            let copy_len = v.len().min(out.len());
            out[..copy_len].copy_from_slice(&v[..copy_len]);
            return Ok(Some(v.len()));
        }
        let data = Self::convert_tiff_value(tag, val.as_ref())?;
        Err(GeoTiffError::TypeMismatch {
            expected: TagType::Double,
            actual: data.tag_type(),
        })
    }

    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError> {
        let tv = match data {
            TagData::Byte(v) => TiffTagValue::Bytes(v),
            TagData::Short(v) => TiffTagValue::Shorts(v),
            TagData::Long(v) => TiffTagValue::Longs(v),
            TagData::Rational(v) => TiffTagValue::Rationals(
                v.into_iter()
                    .map(|[num, den]| TiffRational::new(num, den))
                    .collect(),
            ),
            TagData::Ascii(mut bytes) => {
                if bytes.last() == Some(&0) {
                    let _ = bytes.pop();
                }
                let text = String::from_utf8(bytes).map_err(|_| {
                    GeoTiffError::InvalidArgument("ASCII tag payload must be valid UTF-8")
                })?;
                TiffTagValue::Ascii(text)
            }
            TagData::Float(v) => TiffTagValue::Floats(v),
            TagData::Double(v) => TiffTagValue::Doubles(v),
            TagData::SByte(v) => TiffTagValue::SBytes(v),
            TagData::SShort(v) => TiffTagValue::SShorts(v),
            TagData::SLong(v) => TiffTagValue::SLongs(v),
        };
        self.0
            .set_field(u32::from(tag), tv)
            .map_err(|e| GeoTiffError::HostError(e.to_string()))
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        Ok(self.0.unset_field(u32::from(tag)))
    }

    fn tag_type(&self, tag: u16) -> TagType {
        default_geotiff_tag_type(tag)
    }
}

/// Byte sizes per element indexed by [`TagType`] numeric discriminant (`0..=11`),
/// matching C `libgeotiff`'s `_gtiff_size[]`.
pub const GTIFF_TYPE_SIZES: [usize; 12] = [0, 1, 2, 4, 8, 1, 4, 8, 1, 2, 4, 1];

/// `GeoTIFF` tag / key data types matching `tagtype_t` in `geotiff.h`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagType {
    /// Unsigned 8-bit integer (`TYPE_BYTE = 1`).
    Byte = 1,
    /// Unsigned 16-bit integer (`TYPE_SHORT = 2`).
    Short = 2,
    /// Unsigned 32-bit integer (`TYPE_LONG = 3`).
    Long = 3,
    /// Unsigned rational pair (`TYPE_RATIONAL = 4`, 8 bytes).
    Rational = 4,
    /// NUL-terminated 7-bit ASCII string (`TYPE_ASCII = 5`).
    Ascii = 5,
    /// IEEE 754 32-bit float (`TYPE_FLOAT = 6`).
    Float = 6,
    /// IEEE 754 64-bit float (`TYPE_DOUBLE = 7`).
    Double = 7,
    /// Signed 8-bit integer (`TYPE_SBYTE = 8`).
    SByte = 8,
    /// Signed 16-bit integer (`TYPE_SSHORT = 9`).
    SShort = 9,
    /// Signed 32-bit integer (`TYPE_SLONG = 10`).
    SLong = 10,
    /// Unknown / placeholder type (`TYPE_UNKNOWN = 11`).
    Unknown = 11,
}

impl TagType {
    /// Converts a raw `tagtype_t` numeric value (`1..=11`) into [`TagType`].
    #[must_use]
    pub const fn from_raw(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Byte),
            2 => Some(Self::Short),
            3 => Some(Self::Long),
            4 => Some(Self::Rational),
            5 => Some(Self::Ascii),
            6 => Some(Self::Float),
            7 => Some(Self::Double),
            8 => Some(Self::SByte),
            9 => Some(Self::SShort),
            10 => Some(Self::SLong),
            11 => Some(Self::Unknown),
            _ => None,
        }
    }

    /// Converts a raw `i32` `tagtype_t` value (`1..=11`) into [`TagType`].
    #[must_use]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            1 => Some(Self::Byte),
            2 => Some(Self::Short),
            3 => Some(Self::Long),
            4 => Some(Self::Rational),
            5 => Some(Self::Ascii),
            6 => Some(Self::Float),
            7 => Some(Self::Double),
            8 => Some(Self::SByte),
            9 => Some(Self::SShort),
            10 => Some(Self::SLong),
            11 => Some(Self::Unknown),
            _ => None,
        }
    }

    /// Returns the numeric discriminant (`1..=11`).
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Returns the raw `i32` discriminant matching C `tagtype_t`.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Returns the single-element byte size matching `_gtiff_size[]`.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        GTIFF_TYPE_SIZES[self as usize]
    }

    /// Maps a TIFF `TIFFDataType` code (`1..=13`) into a `GeoTIFF` [`TagType`].
    #[must_use]
    pub const fn from_tiff_data_type(tiff_type: u16) -> Self {
        match tiff_type {
            1 => Self::Byte,
            2 => Self::Ascii,
            3 => Self::Short,
            4 | 13 => Self::Long,
            5 => Self::Rational,
            6 => Self::SByte,
            8 => Self::SShort,
            9 => Self::SLong,
            11 => Self::Float,
            12 => Self::Double,
            _ => Self::Unknown,
        }
    }

    /// Maps a `GeoTIFF` [`TagType`] into its corresponding TIFF `TIFFDataType` code.
    #[must_use]
    pub const fn to_tiff_data_type(self) -> u16 {
        match self {
            Self::Byte => 1,
            Self::Ascii => 2,
            Self::Short => 3,
            Self::Long => 4,
            Self::Rational => 5,
            Self::SByte => 6,
            Self::SShort => 8,
            Self::SLong => 9,
            Self::Float => 11,
            Self::Double => 12,
            Self::Unknown => 0,
        }
    }
}

/// Owned typed TIFF tag payload transferred across [`GeoTiffHost`].
#[derive(Debug, Clone, PartialEq)]
pub enum TagData {
    /// Unsigned 8-bit values.
    Byte(Vec<u8>),
    /// Unsigned 16-bit values.
    Short(Vec<u16>),
    /// Unsigned 32-bit values.
    Long(Vec<u32>),
    /// Unsigned `(numerator, denominator)` rational pairs.
    Rational(Vec<[u32; 2]>),
    /// Raw ASCII tag bytes (typically `|`-delimited and NUL-terminated for `34737`).
    Ascii(Vec<u8>),
    /// IEEE 754 `f32` values.
    Float(Vec<f32>),
    /// IEEE 754 `f64` values.
    Double(Vec<f64>),
    /// Signed 8-bit values.
    SByte(Vec<i8>),
    /// Signed 16-bit values.
    SShort(Vec<i16>),
    /// Signed 32-bit values.
    SLong(Vec<i32>),
}

impl TagData {
    /// Creates a NUL-terminated [`TagData::Ascii`] payload from a Rust string slice.
    #[must_use]
    pub fn from_ascii_str(s: &str) -> Self {
        let mut bytes = s.as_bytes().to_vec();
        if bytes.last() != Some(&0) {
            bytes.push(0);
        }
        Self::Ascii(bytes)
    }

    /// Returns the `GeoTIFF` [`TagType`] corresponding to this payload.
    #[must_use]
    pub const fn tag_type(&self) -> TagType {
        match self {
            Self::Byte(_) => TagType::Byte,
            Self::Short(_) => TagType::Short,
            Self::Long(_) => TagType::Long,
            Self::Rational(_) => TagType::Rational,
            Self::Ascii(_) => TagType::Ascii,
            Self::Float(_) => TagType::Float,
            Self::Double(_) => TagType::Double,
            Self::SByte(_) => TagType::SByte,
            Self::SShort(_) => TagType::SShort,
            Self::SLong(_) => TagType::SLong,
        }
    }

    /// Returns the number of elements in this tag payload.
    #[must_use]
    pub fn count(&self) -> usize {
        match self {
            Self::Byte(v) | Self::Ascii(v) => v.len(),
            Self::Short(v) => v.len(),
            Self::Long(v) => v.len(),
            Self::Rational(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::SByte(v) => v.len(),
            Self::SShort(v) => v.len(),
            Self::SLong(v) => v.len(),
        }
    }

    /// Returns `true` if this tag payload has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    /// Returns the underlying `u16` slice when this payload is [`TagData::Short`].
    #[must_use]
    pub fn as_shorts(&self) -> Option<&[u16]> {
        match self {
            Self::Short(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the underlying `f64` slice when this payload is [`TagData::Double`].
    #[must_use]
    pub fn as_doubles(&self) -> Option<&[f64]> {
        match self {
            Self::Double(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the raw byte slice when this payload is [`TagData::Ascii`].
    #[must_use]
    pub fn as_ascii_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Ascii(v) => Some(v),
            _ => None,
        }
    }
}

/// Severity level passed to [`ErrorCallback`], matching `LIBGEOTIFF_WARNING` and `LIBGEOTIFF_ERROR`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorLevel {
    /// Recoverable diagnostic warning (`0`).
    Warning = 0,
    /// Fatal `GeoTIFF` error (`1`).
    Error = 1,
}

/// Optional callback invoked when `GeoTIFF` warnings or errors occur (`GTErrorCallback`).
pub type ErrorCallback = Box<dyn FnMut(ErrorLevel, &str)>;

/// Errors returned by `GeoTIFF` host, `SimpleTags`, `GeoKey`, and transform operations.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoTiffError {
    /// Invalid caller parameter (e.g., out-of-range index or empty slice).
    InvalidArgument(&'static str),
    /// Error propagated from the underlying [`GeoTiffHost`].
    HostError(String),
    /// Tag or key type did not match the expected [`TagType`].
    TypeMismatch {
        /// Expected type.
        expected: TagType,
        /// Actual type present.
        actual: TagType,
    },
    /// Requested `GeoKey` ID is not present.
    KeyNotFound(u16),
    /// `GeoKeyDirectoryTag` header specifies an unsupported version (`!= 1`).
    UnsupportedVersion(u16),
    /// `GeoKeyDirectoryTag` is truncated relative to its header or `num_keys`.
    TruncatedDirectory {
        /// Actual `u16` length present.
        len: usize,
        /// Minimum required `u16` length.
        expected_min: usize,
    },
    /// `GeoKeyDirectoryTag` or referenced parameter tag is structurally invalid.
    CorruptDirectory(String),
    /// Exceeded `MAX_KEYS` (`100`) keys in a directory.
    TooManyKeys {
        /// Attempted count.
        count: usize,
        /// Maximum supported keys.
        max: usize,
    },
    /// Exceeded `MAX_VALUES` (`1000`) values in a single key or parameter array.
    TooManyValues {
        /// Attempted count.
        count: usize,
        /// Maximum supported values.
        max: usize,
    },
    /// Caller buffer was too small to receive the key value.
    BufferTooSmall {
        /// Required buffer length in bytes/elements.
        required: usize,
        /// Provided buffer length.
        available: usize,
    },
    /// No valid georeferencing tags (`34264`, `33550`+`33922`, or `>= 3` tiepoints) exist.
    MissingGeoreference,
    /// `ModelTiepointTag` has fewer than 3 tiepoints when no scale or matrix is present.
    InsufficientTiepoints(usize),
    /// Transform matrix or tiepoint system is singular / non-invertible.
    SingularMatrix(&'static str),
    /// Transform input or tag coefficient is NaN or infinite.
    NonFiniteValue(&'static str),
}

impl fmt::Display for GeoTiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::HostError(msg) => write!(f, "host error: {msg}"),
            Self::TypeMismatch { expected, actual } => {
                write!(f, "type mismatch: expected {expected:?}, got {actual:?}")
            }
            Self::KeyNotFound(key) => write!(f, "GeoKey {key} not found"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported GeoTIFF version {ver}"),
            Self::TruncatedDirectory { len, expected_min } => {
                write!(
                    f,
                    "truncated GeoKeyDirectory: len={len}, expected at least {expected_min}"
                )
            }
            Self::CorruptDirectory(msg) => write!(f, "corrupt GeoKeyDirectory: {msg}"),
            Self::TooManyKeys { count, max } => {
                write!(f, "too many GeoKeys: {count} exceeds limit {max}")
            }
            Self::TooManyValues { count, max } => {
                write!(f, "too many GeoKey values: {count} exceeds limit {max}")
            }
            Self::BufferTooSmall {
                required,
                available,
            } => write!(
                f,
                "buffer too small: required {required}, available {available}"
            ),
            Self::MissingGeoreference => {
                f.write_str("no georeferencing tags found for coordinate transform")
            }
            Self::InsufficientTiepoints(n) => {
                write!(
                    f,
                    "insufficient tiepoints without ModelPixelScaleTag: got {n}, need >= 3"
                )
            }
            Self::SingularMatrix(ctx) => write!(f, "singular coordinate transform: {ctx}"),
            Self::NonFiniteValue(ctx) => write!(f, "non-finite floating-point value in {ctx}"),
        }
    }
}

impl std::error::Error for GeoTiffError {}

/// Abstract TIFF tag backend supporting `libtiff` handles, custom `TIFFMethod`
/// callbacks, and in-memory `SimpleTags`.
pub trait GeoTiffHost {
    /// Reads TIFF tag `tag`, returning `Ok(None)` if the tag is absent.
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError>;

    /// Copies up to `out.len()` `f64` elements from `DOUBLE` tag `tag` into `out` without
    /// allocating when overridden, returning `Ok(None)` if absent or `Ok(Some(total_len))`
    /// with the full element count of the tag.
    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        match self.get_tag(tag)? {
            None => Ok(None),
            Some(TagData::Double(vals)) => {
                let copy_len = vals.len().min(out.len());
                out[..copy_len].copy_from_slice(&vals[..copy_len]);
                Ok(Some(vals.len()))
            }
            Some(other) => Err(GeoTiffError::TypeMismatch {
                expected: TagType::Double,
                actual: other.tag_type(),
            }),
        }
    }

    /// Writes or replaces TIFF tag `tag` with `data`.
    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError>;

    /// Removes TIFF tag `tag` if present, returning `Ok(true)` if removed.
    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError>;

    /// Queries the `GeoTIFF` [`TagType`] associated with `tag`.
    fn tag_type(&self, tag: u16) -> TagType;
}

impl<T: GeoTiffHost + ?Sized> GeoTiffHost for &mut T {
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        (**self).get_tag(tag)
    }

    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        (**self).get_double_tag_into(tag, out)
    }

    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError> {
        (**self).set_tag(tag, data)
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        (**self).remove_tag(tag)
    }

    fn tag_type(&self, tag: u16) -> TagType {
        (**self).tag_type(tag)
    }
}

/// Pure-Rust in-memory TIFF tag store implementing [`GeoTiffHost`] for arbitrary TIFF tags.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MemoryTiffHost {
    tags: BTreeMap<u16, TagData>,
}

impl MemoryTiffHost {
    /// Creates an empty [`MemoryTiffHost`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of stored TIFF tags.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Returns `true` when no TIFF tags are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }
}

impl GeoTiffHost for MemoryTiffHost {
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        Ok(self.tags.get(&tag).cloned())
    }

    fn get_double_tag_into(
        &mut self,
        tag: u16,
        out: &mut [f64],
    ) -> Result<Option<usize>, GeoTiffError> {
        let Some(data) = self.tags.get(&tag) else {
            return Ok(None);
        };
        match data {
            TagData::Double(vals) => {
                let copy_len = vals.len().min(out.len());
                out[..copy_len].copy_from_slice(&vals[..copy_len]);
                Ok(Some(vals.len()))
            }
            other => Err(GeoTiffError::TypeMismatch {
                expected: TagType::Double,
                actual: other.tag_type(),
            }),
        }
    }

    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError> {
        self.tags.insert(tag, data);
        Ok(())
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        Ok(self.tags.remove(&tag).is_some())
    }

    fn tag_type(&self, tag: u16) -> TagType {
        if let Some(data) = self.tags.get(&tag) {
            return data.tag_type();
        }
        default_geotiff_tag_type(tag)
    }
}

/// Returns the default `GeoTIFF` [`TagType`] for well-known `GeoTIFF` TIFF tags.
#[must_use]
pub const fn default_geotiff_tag_type(tag: u16) -> TagType {
    match tag {
        33550 | 33920 | 33922 | 34264 | 34736 => TagType::Double,
        34263 => TagType::Long,
        34735 => TagType::Short,
        34737 => TagType::Ascii,
        _ => TagType::Unknown,
    }
}

type GetHook<'a> = Box<dyn FnMut(u16) -> Result<Option<TagData>, GeoTiffError> + 'a>;
type SetHook<'a> = Box<dyn FnMut(u16, TagData) -> Result<(), GeoTiffError> + 'a>;
type RemoveHook<'a> = Box<dyn FnMut(u16) -> Result<bool, GeoTiffError> + 'a>;
type TypeHook<'a> = Box<dyn Fn(u16) -> TagType + 'a>;

/// Safe callback-vtable [`GeoTiffHost`] adapter mirroring C `TIFFMethod` (`GTIFNewWithMethods`).
pub struct CallbackHost<'a> {
    get: GetHook<'a>,
    set: SetHook<'a>,
    remove: RemoveHook<'a>,
    tag_type: TypeHook<'a>,
}

impl<'a> CallbackHost<'a> {
    /// Constructs a [`CallbackHost`] from safe closures for `get`, `set`, `remove`, and `tag_type`.
    pub fn new(
        get_fn: impl FnMut(u16) -> Result<Option<TagData>, GeoTiffError> + 'a,
        set_fn: impl FnMut(u16, TagData) -> Result<(), GeoTiffError> + 'a,
        remove_fn: impl FnMut(u16) -> Result<bool, GeoTiffError> + 'a,
        type_fn: impl Fn(u16) -> TagType + 'a,
    ) -> Self {
        Self {
            get: Box::new(get_fn),
            set: Box::new(set_fn),
            remove: Box::new(remove_fn),
            tag_type: Box::new(type_fn),
        }
    }
}

impl GeoTiffHost for CallbackHost<'_> {
    fn get_tag(&mut self, tag: u16) -> Result<Option<TagData>, GeoTiffError> {
        (self.get)(tag)
    }

    fn set_tag(&mut self, tag: u16, data: TagData) -> Result<(), GeoTiffError> {
        (self.set)(tag, data)
    }

    fn remove_tag(&mut self, tag: u16) -> Result<bool, GeoTiffError> {
        (self.remove)(tag)
    }

    fn tag_type(&self, tag: u16) -> TagType {
        (self.tag_type)(tag)
    }
}
