// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! TIFF field data types, count specifiers, `SetGet` ABI classifications,
//! type-compatibility helpers, and `FieldInfo` metadata descriptors.

use core::fmt;

pub use crate::common::{HeaderKind, Result, TiffDataType, TiffError};

/// All 17 defined TIFF / `BigTIFF` field data types (numeric IDs `0..=13`, `16..=18`).
///
/// Note: in C `<tiff.h>`, numeric discriminants span `0..=18` with codes `14` and `15`
/// permanently unassigned; [`TiffDataType::NoType`] (`0`) also acts as the `TIFF_ANY`
/// wildcard sentinel in field lookup queries.
pub const ALL_DATA_TYPES: [TiffDataType; 17] = [
    TiffDataType::NoType,
    TiffDataType::Byte,
    TiffDataType::Ascii,
    TiffDataType::Short,
    TiffDataType::Long,
    TiffDataType::Rational,
    TiffDataType::SByte,
    TiffDataType::Undefined,
    TiffDataType::SShort,
    TiffDataType::SLong,
    TiffDataType::SRational,
    TiffDataType::Float,
    TiffDataType::Double,
    TiffDataType::Ifd,
    TiffDataType::Long8,
    TiffDataType::SLong8,
    TiffDataType::Ifd8,
];

/// Returns the byte width of one element of `dt` (`0` for `NoType`).
///
/// Note: upstream C `libtiff` `TIFFDataWidth(TIFF_NOTYPE)` (`0`) returns `1` as a
/// historical quirk; [`crate::common::TiffDataType::byte_width`] and this helper
/// return `0` for `NoType` and match C `libtiff` `1`/`2`/`4`/`8` across all concrete
/// types (`1..=13`, `16..=18`).
#[must_use]
pub const fn tiff_data_width(dt: TiffDataType) -> u8 {
    dt.byte_width()
}

/// Returns the byte width of a raw numeric TIFF data type ID, or `0` if unknown or `NoType`.
#[must_use]
pub const fn tiff_data_width_raw(raw: u16) -> u8 {
    match TiffDataType::from_u16(raw) {
        Some(dt) => dt.byte_width(),
        None => 0,
    }
}

/// Returns the canonical TIFF specification name for `dt`.
#[must_use]
pub const fn tiff_data_type_name(dt: TiffDataType) -> &'static str {
    match dt {
        TiffDataType::NoType => "NOTYPE",
        TiffDataType::Byte => "BYTE",
        TiffDataType::Ascii => "ASCII",
        TiffDataType::Short => "SHORT",
        TiffDataType::Long => "LONG",
        TiffDataType::Rational => "RATIONAL",
        TiffDataType::SByte => "SBYTE",
        TiffDataType::Undefined => "UNDEFINED",
        TiffDataType::SShort => "SSHORT",
        TiffDataType::SLong => "SLONG",
        TiffDataType::SRational => "SRATIONAL",
        TiffDataType::Float => "FLOAT",
        TiffDataType::Double => "DOUBLE",
        TiffDataType::Ifd => "IFD",
        TiffDataType::Long8 => "LONG8",
        TiffDataType::SLong8 => "SLONG8",
        TiffDataType::Ifd8 => "IFD8",
    }
}

/// Returns `true` if `dt` is permitted as an on-disk IFD entry type in `container`.
#[must_use]
pub const fn is_valid_in_container(dt: TiffDataType, container: HeaderKind) -> bool {
    match dt {
        TiffDataType::NoType => false,
        TiffDataType::Long8 | TiffDataType::SLong8 | TiffDataType::Ifd8 => container.is_bigtiff(),
        _ => true,
    }
}

/// Returns `true` for unsigned integer TIFF data types (`Byte`, `Short`, `Long`, `Long8`).
#[must_use]
pub const fn is_unsigned_integer(dt: TiffDataType) -> bool {
    matches!(
        dt,
        TiffDataType::Byte | TiffDataType::Short | TiffDataType::Long | TiffDataType::Long8
    )
}

/// Returns `true` for signed integer TIFF data types (`SByte`, `SShort`, `SLong`, `SLong8`).
#[must_use]
pub const fn is_signed_integer(dt: TiffDataType) -> bool {
    matches!(
        dt,
        TiffDataType::SByte | TiffDataType::SShort | TiffDataType::SLong | TiffDataType::SLong8
    )
}

/// Returns `true` for floating-point TIFF data types (`Float`, `Double`).
#[must_use]
pub const fn is_floating_point(dt: TiffDataType) -> bool {
    matches!(dt, TiffDataType::Float | TiffDataType::Double)
}

/// Returns `true` for rational TIFF data types (`Rational`, `SRational`).
#[must_use]
pub const fn is_rational(dt: TiffDataType) -> bool {
    matches!(dt, TiffDataType::Rational | TiffDataType::SRational)
}

/// Returns `true` when an on-disk entry of type `on_disk` can be safely read/promoted
/// into a field expecting `expected`.
///
/// Mirrors TIFF 6.0 / `BigTIFF` / `libtiff` promotion rules:
/// - `NoType` (`TIFF_ANY`) accepts any concrete on-disk type.
/// - Unsigned integer tags promote upward (`BYTE` -> `SHORT` -> `LONG` -> `LONG8`).
/// - Signed integer tags promote upward (`SBYTE` -> `SSHORT` -> `SLONG` -> `SLONG8`).
/// - IFD offset tags (`IFD`, `IFD8`, `LONG`, `LONG8`) interoperate cleanly across Classic/`BigTIFF`.
/// - `FLOAT` promotes upward to `DOUBLE`; `RATIONAL` promotes to `FLOAT`/`DOUBLE`/`SRATIONAL`.
/// - `BYTE` / `UNDEFINED` / `ASCII` tolerate real-world UTF-8 / binary metadata mismatches.
#[must_use]
pub const fn can_promote_on_read(on_disk: TiffDataType, expected: TiffDataType) -> bool {
    if matches!(on_disk, TiffDataType::NoType) {
        return false;
    }
    if matches!(expected, TiffDataType::NoType) {
        return true;
    }
    if matches!(
        (on_disk, expected),
        (TiffDataType::Byte, TiffDataType::Byte)
            | (TiffDataType::Ascii, TiffDataType::Ascii)
            | (TiffDataType::Short, TiffDataType::Short)
            | (TiffDataType::Long, TiffDataType::Long)
            | (TiffDataType::Rational, TiffDataType::Rational)
            | (TiffDataType::SByte, TiffDataType::SByte)
            | (TiffDataType::Undefined, TiffDataType::Undefined)
            | (TiffDataType::SShort, TiffDataType::SShort)
            | (TiffDataType::SLong, TiffDataType::SLong)
            | (TiffDataType::SRational, TiffDataType::SRational)
            | (TiffDataType::Float, TiffDataType::Float)
            | (TiffDataType::Double, TiffDataType::Double)
            | (TiffDataType::Ifd, TiffDataType::Ifd)
            | (TiffDataType::Long8, TiffDataType::Long8)
            | (TiffDataType::SLong8, TiffDataType::SLong8)
            | (TiffDataType::Ifd8, TiffDataType::Ifd8)
    ) {
        return true;
    }

    matches!(
        (on_disk, expected),
        // Unsigned integer widening (and Classic SHORT <-> LONG compatibility like ImageWidth)
        (
            TiffDataType::Byte,
            TiffDataType::Short | TiffDataType::Long | TiffDataType::Long8
        ) | (
            TiffDataType::Short,
            TiffDataType::Long | TiffDataType::Long8
        ) | (TiffDataType::Long, TiffDataType::Long8 | TiffDataType::Short)
            // Signed integer widening
            | (
                TiffDataType::SByte,
                TiffDataType::SShort | TiffDataType::SLong | TiffDataType::SLong8
            )
            | (
                TiffDataType::SShort,
                TiffDataType::SLong | TiffDataType::SLong8
            )
            | (TiffDataType::SLong, TiffDataType::SLong8)
            // IFD offset compatibility across Classic (LONG/IFD) and BigTIFF (LONG8/IFD8)
            | (
                TiffDataType::Long | TiffDataType::Ifd,
                TiffDataType::Ifd | TiffDataType::Long | TiffDataType::Ifd8 | TiffDataType::Long8
            )
            | (
                TiffDataType::Long8 | TiffDataType::Ifd8,
                TiffDataType::Ifd8 | TiffDataType::Long8
            )
            // Floating-point and rational promotion
            | (TiffDataType::Float, TiffDataType::Double)
            | (
                TiffDataType::Rational | TiffDataType::SRational,
                TiffDataType::Float | TiffDataType::Double
            )
            // UTF-8 / raw byte metadata flexibility (DNG LocalizedCameraModel / MakerNote / XMP)
            | (
                TiffDataType::Byte | TiffDataType::Ascii | TiffDataType::Undefined,
                TiffDataType::Byte | TiffDataType::Ascii | TiffDataType::Undefined
            )
    )
}

/// Maps a logical field data type to the appropriate on-disk type for `container`.
///
/// Downgrades `BigTIFF`-only 64-bit types (`Long8` -> `Long`, `SLong8` -> `SLong`,
/// `Ifd8` -> `Ifd`) when targeting Classic TIFF or MDI.
#[must_use]
pub const fn container_write_type(dt: TiffDataType, container: HeaderKind) -> TiffDataType {
    if container.is_bigtiff() {
        dt
    } else {
        match dt {
            TiffDataType::Long8 => TiffDataType::Long,
            TiffDataType::SLong8 => TiffDataType::SLong,
            TiffDataType::Ifd8 => TiffDataType::Ifd,
            other => other,
        }
    }
}

/// Computes the total serialized byte length of `count` elements of `dt`, checking overflow.
#[must_use]
pub const fn entry_byte_len(dt: TiffDataType, count: u64) -> Option<u64> {
    let width = dt.byte_width() as u64;
    if width == 0 {
        return None;
    }
    count.checked_mul(width)
}

/// Returns `true` if `count` elements of `dt` fit inline inside an IFD entry
/// (`<= 4` bytes in Classic TIFF / MDI, `<= 8` bytes in `BigTIFF`).
#[must_use]
pub const fn fits_inline(dt: TiffDataType, count: u64, container: HeaderKind) -> bool {
    let Some(total) = entry_byte_len(dt, count) else {
        return false;
    };
    let limit = if container.is_bigtiff() { 8 } else { 4 };
    total <= limit
}

/// Standard `FIELD_*` directory bit-set indices matching `libtiff` `td_fieldsset`.
pub mod field_bits {
    /// Pseudo-tag bit (`0`, never serialized on disk).
    pub const PSEUDO: u16 = 0;
    /// `ImageWidth` / `ImageLength` / `ImageDepth`.
    pub const IMAGE_DIMENSIONS: u16 = 1;
    /// `TileWidth` / `TileLength` / `TileDepth`.
    pub const TILE_DIMENSIONS: u16 = 2;
    /// `CellWidth` / `CellLength`.
    pub const CELL_DIMENSIONS: u16 = 3;
    /// `XResolution` / `YResolution`.
    pub const RESOLUTION: u16 = 4;
    /// `XPosition` / `YPosition`.
    pub const POSITION: u16 = 5;
    /// `SubfileType`.
    pub const SUBFILE_TYPE: u16 = 6;
    /// `BitsPerSample`.
    pub const BITS_PER_SAMPLE: u16 = 7;
    /// `Compression`.
    pub const COMPRESSION: u16 = 8;
    /// `PhotometricInterpretation`.
    pub const PHOTOMETRIC: u16 = 9;
    /// `Threshholding`.
    pub const THRESHHOLDING: u16 = 10;
    /// `FillOrder`.
    pub const FILL_ORDER: u16 = 11;
    /// `Orientation`.
    pub const ORIENTATION: u16 = 15;
    /// `SamplesPerPixel`.
    pub const SAMPLES_PER_PIXEL: u16 = 16;
    /// `RowsPerStrip`.
    pub const ROWS_PER_STRIP: u16 = 17;
    /// `MinSampleValue`.
    pub const MIN_SAMPLE_VALUE: u16 = 18;
    /// `MaxSampleValue`.
    pub const MAX_SAMPLE_VALUE: u16 = 19;
    /// `PlanarConfiguration`.
    pub const PLANAR_CONFIG: u16 = 20;
    /// `ResolutionUnit`.
    pub const RESOLUTION_UNIT: u16 = 22;
    /// `PageNumber`.
    pub const PAGE_NUMBER: u16 = 23;
    /// `StripByteCounts` / `TileByteCounts`.
    pub const STRIP_BYTECOUNTS: u16 = 24;
    /// `StripOffsets` / `TileOffsets`.
    pub const STRIP_OFFSETS: u16 = 25;
    /// `ColorMap`.
    pub const COLOR_MAP: u16 = 26;
    /// `ExtraSamples`.
    pub const EXTRA_SAMPLES: u16 = 31;
    /// `SampleFormat`.
    pub const SAMPLE_FORMAT: u16 = 32;
    /// `SMinSampleValue`.
    pub const SMIN_SAMPLE_VALUE: u16 = 33;
    /// `SMaxSampleValue`.
    pub const SMAX_SAMPLE_VALUE: u16 = 34;
    /// `ImageDepth`.
    pub const IMAGE_DEPTH: u16 = 35;
    /// `TileDepth`.
    pub const TILE_DEPTH: u16 = 36;
    /// `HalftoneHints`.
    pub const HALFTONE_HINTS: u16 = 37;
    /// `YCbCrSubsampling`.
    pub const YCBCR_SUBSAMPLING: u16 = 39;
    /// `YCbCrPositioning`.
    pub const YCBCR_POSITIONING: u16 = 40;
    /// `ReferenceBlackWhite`.
    pub const REFERENCE_BLACK_WHITE: u16 = 41;
    /// `TransferFunction`.
    pub const TRANSFER_FUNCTION: u16 = 44;
    /// `InkSet`.
    pub const INK_SET: u16 = 46;
    /// `NumberOfInks`.
    pub const NUMBER_OF_INKS: u16 = 47;
    /// `SubIFDs`.
    pub const SUBIFD: u16 = 49;
    /// `Predictor` (`FIELD_CODEC` start).
    pub const CODEC_BASE: u16 = 66;
    /// Custom and anonymous tag slot (`FIELD_CUSTOM = 65`).
    pub const CUSTOM: u16 = 65;
}

/// Tag count expectation mirroring `libtiff`'s `field_readcount` / `field_writecount`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldCount {
    /// Pseudo-tag / zero count (`0`).
    Zero,
    /// Fixed number of elements (`> 0`).
    Fixed(u16),
    /// Variable element count fitting in `u16` (`TIFF_VARIABLE = -1`).
    Variable,
    /// Equals `SamplesPerPixel` (`TIFF_SPP = -2`).
    SamplesPerPixel,
    /// Variable element count fitting in `u32` (`TIFF_VARIABLE2 = -3`).
    Variable2,
}

impl FieldCount {
    /// Converts to the C `libtiff` signed count convention (`>0`, `0`, `-1`, `-2`, `-3`).
    #[must_use]
    pub const fn to_c_i16(self) -> i16 {
        match self {
            Self::Zero => 0,
            Self::Fixed(n) => {
                if n > i16::MAX as u16 {
                    i16::MAX
                } else {
                    n.cast_signed()
                }
            }
            Self::Variable => -1,
            Self::SamplesPerPixel => -2,
            Self::Variable2 => -3,
        }
    }

    /// Parses a C `libtiff` count convention (`>0`, `0`, `-1`, `-2`, `-3`).
    #[must_use]
    pub const fn from_c_i16(raw: i16) -> Option<Self> {
        match raw {
            0 => Some(Self::Zero),
            -1 => Some(Self::Variable),
            -2 => Some(Self::SamplesPerPixel),
            -3 => Some(Self::Variable2),
            n if n > 0 => Some(Self::Fixed(n.cast_unsigned())),
            _ => None,
        }
    }
}

/// C `TIFFSetField` / `TIFFGetField` argument marshaling descriptor (`TIFFSetGetFieldType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetGetType {
    /// Unused / empty (`0`).
    None,
    /// NUL-terminated ASCII string without count parameter (`sgs = 1, sgcs = 0`).
    Ascii,
    /// Scalar `u8` (`sgs = 1, sgcs = 0`).
    Uint8,
    /// Scalar `i8` (`sgs = 1, sgcs = 0`).
    Sint8,
    /// Scalar `u16` (`sgs = 2, sgcs = 0`).
    Uint16,
    /// Scalar `i16` (`sgs = 2, sgcs = 0`).
    Sint16,
    /// Pair of `u16` arguments (`sgs = 4, sgcs = 0`), e.g. `PageNumber`, `YCbCrSubsampling`.
    Uint16Pair,
    /// Scalar `u32` (`sgs = 4, sgcs = 0`).
    Uint32,
    /// Scalar `i32` (`sgs = 4, sgcs = 0`).
    Sint32,
    /// Scalar `u64` (`sgs = 8, sgcs = 0`).
    Uint64,
    /// Scalar `i64` (`sgs = 8, sgcs = 0`).
    Sint64,
    /// Scalar `f32` (`sgs = 4, sgcs = 0`).
    Float,
    /// Scalar `f64` (`sgs = 8, sgcs = 0`).
    Double,
    /// Scalar `u64` IFD offset (`sgs = 8, sgcs = 0`).
    Ifd8,
    /// Array of `u8` with zero count arg (`sgs = 1, sgcs = 0`).
    C0Uint8,
    /// Array of `u16` with zero count arg (`sgs = 2, sgcs = 0`).
    C0Uint16,
    /// Array of `u32` with zero count arg (`sgs = 4, sgcs = 0`).
    C0Uint32,
    /// Array of `f32` with zero count arg (`sgs = 4, sgcs = 0`).
    C0Float,
    /// Array of `f64` with zero count arg (`sgs = 8, sgcs = 0`).
    C0Double,
    /// `u16` count + ASCII string (`sgs = 1, sgcs = 2`).
    C16Ascii,
    /// `u16` count + `u8` slice (`sgs = 1, sgcs = 2`).
    C16Uint8,
    /// `u16` count + `u16` slice (`sgs = 2, sgcs = 2`).
    C16Uint16,
    /// `u16` count + `u32` slice (`sgs = 4, sgcs = 2`).
    C16Uint32,
    /// `u16` count + `f32` slice (`sgs = 4, sgcs = 2`).
    C16Float,
    /// `u16` count + `f64` slice (`sgs = 8, sgcs = 2`).
    C16Double,
    /// `u16` count + `u64` IFD offsets (`sgs = 8, sgcs = 2`).
    C16Ifd8,
    /// `u32` count + ASCII string (`sgs = 1, sgcs = 4`).
    C32Ascii,
    /// `u32` count + `u8` slice (`sgs = 1, sgcs = 4`).
    C32Uint8,
    /// `u32` count + `i8` slice (`sgs = 1, sgcs = 4`).
    C32Sint8,
    /// `u32` count + `u16` slice (`sgs = 2, sgcs = 4`).
    C32Uint16,
    /// `u32` count + `i16` slice (`sgs = 2, sgcs = 4`).
    C32Sint16,
    /// `u32` count + `u32` slice (`sgs = 4, sgcs = 4`).
    C32Uint32,
    /// `u32` count + `i32` slice (`sgs = 4, sgcs = 4`).
    C32Sint32,
    /// `u32` count + `u64` slice (`sgs = 8, sgcs = 4`).
    C32Uint64,
    /// `u32` count + `i64` slice (`sgs = 8, sgcs = 4`).
    C32Sint64,
    /// `u32` count + `f32` slice (`sgs = 4, sgcs = 4`).
    C32Float,
    /// `u32` count + `f64` slice (`sgs = 8, sgcs = 4`).
    C32Double,
    /// `u32` count + `u64` IFD offsets (`sgs = 8, sgcs = 4`).
    C32Ifd8,
    /// Special/legacy field handling (`sgs = 1, sgcs = 0`).
    Other,
}

impl SetGetType {
    /// Returns the element size returned by `TIFFFieldSetGetSize`.
    #[must_use]
    pub const fn element_size(self) -> usize {
        match self {
            Self::None => 0,
            Self::Ascii
            | Self::Uint8
            | Self::Sint8
            | Self::C0Uint8
            | Self::C16Ascii
            | Self::C16Uint8
            | Self::C32Ascii
            | Self::C32Uint8
            | Self::C32Sint8
            | Self::Other => 1,
            Self::Uint16
            | Self::Sint16
            | Self::C0Uint16
            | Self::C16Uint16
            | Self::C32Uint16
            | Self::C32Sint16 => 2,
            Self::Uint16Pair
            | Self::Uint32
            | Self::Sint32
            | Self::Float
            | Self::C0Uint32
            | Self::C0Float
            | Self::C16Uint32
            | Self::C16Float
            | Self::C32Uint32
            | Self::C32Sint32
            | Self::C32Float => 4,
            Self::Uint64
            | Self::Sint64
            | Self::Double
            | Self::Ifd8
            | Self::C0Double
            | Self::C16Double
            | Self::C16Ifd8
            | Self::C32Uint64
            | Self::C32Sint64
            | Self::C32Double
            | Self::C32Ifd8 => 8,
        }
    }

    /// Returns the count-argument byte width returned by `TIFFFieldSetGetCountSize` (`0`, `2`, or `4`).
    #[must_use]
    pub const fn count_size(self) -> usize {
        match self {
            Self::C16Ascii
            | Self::C16Uint8
            | Self::C16Uint16
            | Self::C16Uint32
            | Self::C16Float
            | Self::C16Double
            | Self::C16Ifd8 => 2,
            Self::C32Ascii
            | Self::C32Uint8
            | Self::C32Sint8
            | Self::C32Uint16
            | Self::C32Sint16
            | Self::C32Uint32
            | Self::C32Sint32
            | Self::C32Uint64
            | Self::C32Sint64
            | Self::C32Float
            | Self::C32Double
            | Self::C32Ifd8 => 4,
            _ => 0,
        }
    }

    /// Derives the `SetGetType` used by `libtiff` when auto-registering an anonymous tag.
    #[must_use]
    pub const fn from_anonymous_data_type(dt: TiffDataType) -> Self {
        match dt {
            TiffDataType::NoType => Self::None,
            TiffDataType::Byte | TiffDataType::Undefined => Self::C32Uint8,
            TiffDataType::Ascii => Self::C32Ascii,
            TiffDataType::SByte => Self::C32Sint8,
            TiffDataType::Short => Self::C32Uint16,
            TiffDataType::SShort => Self::C32Sint16,
            TiffDataType::Long | TiffDataType::Ifd => Self::C32Uint32,
            TiffDataType::SLong => Self::C32Sint32,
            TiffDataType::Rational | TiffDataType::SRational | TiffDataType::Float => {
                Self::C32Float
            }
            TiffDataType::Double => Self::C32Double,
            TiffDataType::Long8 => Self::C32Uint64,
            TiffDataType::SLong8 => Self::C32Sint64,
            TiffDataType::Ifd8 => Self::C32Ifd8,
        }
    }
}

/// Directory domain in which a tag is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FieldDomain {
    /// Main image IFD (`IFD0`, `SubIFDs`, multipage IFDs).
    Main,
    /// `EXIF` sub-IFD (`34665`).
    Exif,
    /// `GPS` sub-IFD (`34853`).
    Gps,
    /// Interoperability sub-IFD (`40965`).
    Interop,
    /// Codec-specific or pseudo-tag slot.
    Codec,
}

/// Catalog provenance group for a [`FieldInfo`] entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogGroup {
    /// Baseline, Extended, Adobe Tech Notes 1-4, FX, Photoshop/XMP/ICC/IPTC, DNG 1.0-1.2.
    CoreMain,
    /// `EXIF` sub-IFD tag (`34665`).
    Exif,
    /// `GPS` sub-IFD tag (`34853`).
    Gps,
    /// Interoperability sub-IFD tag (`40965`).
    Interop,
    /// Codec-specific tag registered for compression scheme `u16` (`0` = generic pseudo).
    Codec(u16),
    /// Extended `DNG` 1.2-1.7 tag.
    DngExtended,
    /// Extended `TIFF/EP` / `PageMaker` tag.
    TiffEpExtended,
    /// `GDAL` geospatial tag (`42112`, `42113`, `50844`).
    Gdal,
    /// `DGIWG` geospatial tag (`50908`, `50909`).
    Dgiwg,
    /// `GeoTIFF` tag (`33550..=34737`).
    GeoTiff,
    /// Merged via `merge_field_info` or `TagExtender`.
    UserMerged,
    /// Auto-registered unknown tag (`is_anonymous == true`).
    Anonymous,
}

/// Complete descriptor of a TIFF tag field, mirroring C `libtiff`'s `TIFFField`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldInfo {
    /// Numeric tag ID (`0..=65535` on disk, `>= 65536` for pseudo-tags).
    pub tag: u32,
    /// Canonical field name (e.g., `"ImageWidth"` or `"Tag 65000"`).
    pub name: &'static str,
    /// Owned dynamic name when created at runtime (empty when static).
    pub owned_name: Option<String>,
    /// Primary `TIFFDataType` expected on disk/memory.
    pub data_type: TiffDataType,
    /// Expected count when reading from an IFD (`TIFFFieldReadCount`).
    pub read_count: FieldCount,
    /// Expected count when writing to an IFD (`TIFFFieldWriteCount`).
    pub write_count: FieldCount,
    /// Whether `get_field`/`set_field` passes an explicit element count (`TIFFFieldPassCount`).
    pub pass_count: bool,
    /// C `TIFFSetField`/`TIFFGetField` argument marshaling descriptor.
    pub setget_type: SetGetType,
    /// Whether this field can be modified after raster writing begins (`field_oktochange`).
    pub ok_to_change: bool,
    /// Bit index in directory field-set tracking (`field_bit`, e.g. `65` = `FIELD_CUSTOM`).
    pub bit_pos: u16,
    /// Directory domain where this tag is valid.
    pub domain: FieldDomain,
    /// Catalog provenance group.
    pub group: CatalogGroup,
    /// Whether this field was auto-registered as an unknown/anonymous tag.
    pub is_anonymous: bool,
}

impl FieldInfo {
    /// Constructs a static catalog [`FieldInfo`] entry.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_static(
        tag: u32,
        name: &'static str,
        data_type: TiffDataType,
        read_count: FieldCount,
        write_count: FieldCount,
        pass_count: bool,
        setget_type: SetGetType,
        ok_to_change: bool,
        bit_pos: u16,
        domain: FieldDomain,
        group: CatalogGroup,
    ) -> Self {
        Self {
            tag,
            name,
            owned_name: None,
            data_type,
            read_count,
            write_count,
            pass_count,
            setget_type,
            ok_to_change,
            bit_pos,
            domain,
            group,
            is_anonymous: false,
        }
    }

    /// Constructs a custom user-defined [`FieldInfo`] entry for [`merge_field_info`](crate::tags::registry::FieldRegistry::merge_field_info).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn custom(
        tag: u32,
        name: impl Into<String>,
        data_type: TiffDataType,
        read_count: FieldCount,
        write_count: FieldCount,
        pass_count: bool,
        setget_type: SetGetType,
        ok_to_change: bool,
    ) -> Self {
        Self {
            tag,
            name: "",
            owned_name: Some(name.into()),
            data_type,
            read_count,
            write_count,
            pass_count,
            setget_type,
            ok_to_change,
            bit_pos: field_bits::CUSTOM,
            domain: FieldDomain::Main,
            group: CatalogGroup::UserMerged,
            is_anonymous: false,
        }
    }

    /// Constructs an anonymous [`FieldInfo`] entry matching `libtiff` `_TIFFCreateAnonField`.
    #[must_use]
    pub fn anonymous(tag: u32, data_type: TiffDataType, domain: FieldDomain) -> Self {
        Self {
            tag,
            name: "",
            owned_name: Some(format!("Tag {tag}")),
            data_type,
            read_count: FieldCount::Variable2,
            write_count: FieldCount::Variable2,
            pass_count: true,
            setget_type: SetGetType::from_anonymous_data_type(data_type),
            ok_to_change: true,
            bit_pos: field_bits::CUSTOM,
            domain,
            group: CatalogGroup::Anonymous,
            is_anonymous: true,
        }
    }

    /// Returns the human-readable field name (`TIFFFieldName`).
    #[must_use]
    pub fn name(&self) -> &str {
        self.owned_name.as_deref().unwrap_or(self.name)
    }

    /// Returns `true` if `tag` is an in-memory pseudo-tag (`>= 65536`) never written to IFDs.
    #[must_use]
    pub const fn is_pseudo_tag(&self) -> bool {
        self.tag >= 65536
    }

    /// Returns the C `TIFFFieldSetGetSize` value.
    #[must_use]
    pub const fn setget_size(&self) -> usize {
        self.setget_type.element_size()
    }

    /// Returns the C `TIFFFieldSetGetCountSize` value (`0`, `2`, or `4`).
    #[must_use]
    pub const fn setget_count_size(&self) -> usize {
        self.setget_type.count_size()
    }
}

impl fmt::Display for FieldInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Field({} \"{}\", type={}, rc={}, wc={})",
            self.tag,
            self.name(),
            tiff_data_type_name(self.data_type),
            self.read_count.to_c_i16(),
            self.write_count.to_c_i16()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_data_types_widths_and_names() {
        assert_eq!(ALL_DATA_TYPES.len(), 17);
        for dt in ALL_DATA_TYPES {
            assert_eq!(tiff_data_width(dt), dt.byte_width());
            assert_eq!(tiff_data_width_raw(dt.as_u16()), dt.byte_width());
            assert!(!tiff_data_type_name(dt).is_empty());
        }
        assert_eq!(tiff_data_width(TiffDataType::NoType), 0);
        assert_eq!(tiff_data_width(TiffDataType::Byte), 1);
        assert_eq!(tiff_data_width(TiffDataType::Ascii), 1);
        assert_eq!(tiff_data_width(TiffDataType::Short), 2);
        assert_eq!(tiff_data_width(TiffDataType::Long), 4);
        assert_eq!(tiff_data_width(TiffDataType::Rational), 8);
        assert_eq!(tiff_data_width(TiffDataType::SByte), 1);
        assert_eq!(tiff_data_width(TiffDataType::Undefined), 1);
        assert_eq!(tiff_data_width(TiffDataType::SShort), 2);
        assert_eq!(tiff_data_width(TiffDataType::SLong), 4);
        assert_eq!(tiff_data_width(TiffDataType::SRational), 8);
        assert_eq!(tiff_data_width(TiffDataType::Float), 4);
        assert_eq!(tiff_data_width(TiffDataType::Double), 8);
        assert_eq!(tiff_data_width(TiffDataType::Ifd), 4);
        assert_eq!(tiff_data_width(TiffDataType::Long8), 8);
        assert_eq!(tiff_data_width(TiffDataType::SLong8), 8);
        assert_eq!(tiff_data_width(TiffDataType::Ifd8), 8);
        assert_eq!(tiff_data_width_raw(14), 0);
        assert_eq!(tiff_data_width_raw(15), 0);
        assert_eq!(tiff_data_width_raw(999), 0);
    }

    #[test]
    fn test_type_classification_and_promotion() {
        assert!(!is_valid_in_container(
            TiffDataType::NoType,
            HeaderKind::Classic
        ));
        assert!(!is_valid_in_container(
            TiffDataType::Long8,
            HeaderKind::Classic
        ));
        assert!(!is_valid_in_container(
            TiffDataType::SLong8,
            HeaderKind::Mdi
        ));
        assert!(is_valid_in_container(
            TiffDataType::Ifd8,
            HeaderKind::BigTiff
        ));
        assert!(is_valid_in_container(
            TiffDataType::Short,
            HeaderKind::Classic
        ));

        assert!(is_unsigned_integer(TiffDataType::Long8));
        assert!(!is_unsigned_integer(TiffDataType::SLong8));
        assert!(is_signed_integer(TiffDataType::SLong));
        assert!(!is_signed_integer(TiffDataType::Long));
        assert!(is_floating_point(TiffDataType::Float));
        assert!(is_floating_point(TiffDataType::Double));
        assert!(!is_floating_point(TiffDataType::Rational));
        assert!(is_rational(TiffDataType::Rational));
        assert!(is_rational(TiffDataType::SRational));
        assert!(!is_rational(TiffDataType::Float));

        for dt in ALL_DATA_TYPES {
            if dt == TiffDataType::NoType {
                assert!(!can_promote_on_read(dt, TiffDataType::Byte));
            } else {
                assert!(can_promote_on_read(dt, dt));
                assert!(can_promote_on_read(dt, TiffDataType::NoType));
            }
        }
        assert!(can_promote_on_read(TiffDataType::Short, TiffDataType::Long));
        assert!(can_promote_on_read(TiffDataType::Long, TiffDataType::Short));
        assert!(can_promote_on_read(
            TiffDataType::SByte,
            TiffDataType::SLong8
        ));
        assert!(can_promote_on_read(TiffDataType::Long, TiffDataType::Ifd8));
        assert!(can_promote_on_read(
            TiffDataType::Float,
            TiffDataType::Double
        ));
        assert!(can_promote_on_read(
            TiffDataType::Rational,
            TiffDataType::Double
        ));
        assert!(can_promote_on_read(
            TiffDataType::SRational,
            TiffDataType::Float
        ));
        assert!(can_promote_on_read(TiffDataType::Byte, TiffDataType::Ascii));
        assert!(!can_promote_on_read(
            TiffDataType::Ascii,
            TiffDataType::Double
        ));

        assert_eq!(
            container_write_type(TiffDataType::Long8, HeaderKind::Classic),
            TiffDataType::Long
        );
        assert_eq!(
            container_write_type(TiffDataType::SLong8, HeaderKind::Classic),
            TiffDataType::SLong
        );
        assert_eq!(
            container_write_type(TiffDataType::Ifd8, HeaderKind::Classic),
            TiffDataType::Ifd
        );
        assert_eq!(
            container_write_type(TiffDataType::Short, HeaderKind::Classic),
            TiffDataType::Short
        );
        assert_eq!(
            container_write_type(TiffDataType::Long8, HeaderKind::BigTiff),
            TiffDataType::Long8
        );

        assert_eq!(entry_byte_len(TiffDataType::NoType, 1), None);
        assert_eq!(entry_byte_len(TiffDataType::Double, u64::MAX), None);
        assert_eq!(entry_byte_len(TiffDataType::Short, 2), Some(4));
        assert!(fits_inline(TiffDataType::Short, 2, HeaderKind::Classic));
        assert!(!fits_inline(TiffDataType::Short, 3, HeaderKind::Classic));
        assert!(fits_inline(TiffDataType::Short, 4, HeaderKind::BigTiff));
        assert!(!fits_inline(TiffDataType::NoType, 1, HeaderKind::Classic));
    }

    #[test]
    fn test_field_count_setget_and_field_info() {
        assert_eq!(FieldCount::Zero.to_c_i16(), 0);
        assert_eq!(FieldCount::Fixed(16).to_c_i16(), 16);
        assert_eq!(FieldCount::Fixed(40_000).to_c_i16(), i16::MAX);
        assert_eq!(FieldCount::Variable.to_c_i16(), -1);
        assert_eq!(FieldCount::SamplesPerPixel.to_c_i16(), -2);
        assert_eq!(FieldCount::Variable2.to_c_i16(), -3);

        assert_eq!(FieldCount::from_c_i16(0), Some(FieldCount::Zero));
        assert_eq!(FieldCount::from_c_i16(-1), Some(FieldCount::Variable));
        assert_eq!(
            FieldCount::from_c_i16(-2),
            Some(FieldCount::SamplesPerPixel)
        );
        assert_eq!(FieldCount::from_c_i16(-3), Some(FieldCount::Variable2));
        assert_eq!(FieldCount::from_c_i16(5), Some(FieldCount::Fixed(5)));
        assert_eq!(FieldCount::from_c_i16(-4), None);

        for dt in ALL_DATA_TYPES {
            let sg = SetGetType::from_anonymous_data_type(dt);
            let anon = FieldInfo::anonymous(65000, dt, FieldDomain::Main);
            assert!(anon.is_anonymous);
            assert_eq!(anon.name(), "Tag 65000");
            assert_eq!(anon.setget_size(), sg.element_size());
            assert_eq!(anon.setget_count_size(), sg.count_size());
            assert!(!anon.is_pseudo_tag());
            assert!(!anon.to_string().is_empty());
        }

        let all_sg = [
            SetGetType::None,
            SetGetType::Ascii,
            SetGetType::Uint8,
            SetGetType::Sint8,
            SetGetType::Uint16,
            SetGetType::Sint16,
            SetGetType::Uint16Pair,
            SetGetType::Uint32,
            SetGetType::Sint32,
            SetGetType::Uint64,
            SetGetType::Sint64,
            SetGetType::Float,
            SetGetType::Double,
            SetGetType::Ifd8,
            SetGetType::C0Uint8,
            SetGetType::C0Uint16,
            SetGetType::C0Uint32,
            SetGetType::C0Float,
            SetGetType::C0Double,
            SetGetType::C16Ascii,
            SetGetType::C16Uint8,
            SetGetType::C16Uint16,
            SetGetType::C16Uint32,
            SetGetType::C16Float,
            SetGetType::C16Double,
            SetGetType::C16Ifd8,
            SetGetType::C32Ascii,
            SetGetType::C32Uint8,
            SetGetType::C32Sint8,
            SetGetType::C32Uint16,
            SetGetType::C32Sint16,
            SetGetType::C32Uint32,
            SetGetType::C32Sint32,
            SetGetType::C32Uint64,
            SetGetType::C32Sint64,
            SetGetType::C32Float,
            SetGetType::C32Double,
            SetGetType::C32Ifd8,
            SetGetType::Other,
        ];
        for sg in all_sg {
            let _ = sg.element_size();
            let _ = sg.count_size();
        }

        let custom = FieldInfo::custom(
            65123,
            "MyCustomTag",
            TiffDataType::Long,
            FieldCount::Fixed(1),
            FieldCount::Fixed(1),
            false,
            SetGetType::Uint32,
            true,
        );
        assert_eq!(custom.name(), "MyCustomTag");
        assert!(!custom.is_anonymous);
        assert_eq!(custom.bit_pos, field_bits::CUSTOM);

        let pseudo = FieldInfo::new_static(
            65536,
            "FaxMode",
            TiffDataType::NoType,
            FieldCount::Zero,
            FieldCount::Zero,
            false,
            SetGetType::Uint32,
            true,
            field_bits::PSEUDO,
            FieldDomain::Codec,
            CatalogGroup::Codec(3),
        );
        assert!(pseudo.is_pseudo_tag());
    }
}
