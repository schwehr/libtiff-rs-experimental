// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Core IFD container format descriptors, tag value representations,
//! ASCII multi-string helpers, parsed IFD records, and in-memory I/O.

use std::collections::BTreeMap;

use crate::common::{ByteOrder, HeaderKind, Result, TiffDataType, TiffError, TiffIo};

/// Canonical TIFF tag constants used in IFD navigation, raster striles, and baseline tests.
pub mod tag {
    /// Image width in pixels (`ImageWidth`).
    pub const IMAGE_WIDTH: u16 = 256;
    /// Image height in pixels (`ImageLength`).
    pub const IMAGE_LENGTH: u16 = 257;
    /// Bits per sample component (`BitsPerSample`).
    pub const BITS_PER_SAMPLE: u16 = 258;
    /// Compression scheme (`Compression`).
    pub const COMPRESSION: u16 = 259;
    /// Color space interpretation (`PhotometricInterpretation`).
    pub const PHOTOMETRIC_INTERPRETATION: u16 = 262;
    /// Human-readable image description (`ImageDescription`).
    pub const IMAGE_DESCRIPTION: u16 = 270;
    /// Offsets of image strips (`StripOffsets`).
    pub const STRIP_OFFSETS: u16 = 273;
    /// Samples per pixel (`SamplesPerPixel`).
    pub const SAMPLES_PER_PIXEL: u16 = 277;
    /// Rows per strip (`RowsPerStrip`).
    pub const ROWS_PER_STRIP: u16 = 278;
    /// Byte counts of image strips (`StripByteCounts`).
    pub const STRIP_BYTE_COUNTS: u16 = 279;
    /// Planar configuration (`PlanarConfiguration`).
    pub const PLANAR_CONFIG: u16 = 284;
    /// Software string (`Software`).
    pub const SOFTWARE: u16 = 305;
    /// Tile width in pixels (`TileWidth`).
    pub const TILE_WIDTH: u16 = 322;
    /// Tile length in pixels (`TileLength`).
    pub const TILE_LENGTH: u16 = 323;
    /// Offsets of image tiles (`TileOffsets`).
    pub const TILE_OFFSETS: u16 = 324;
    /// Byte counts of image tiles (`TileByteCounts`).
    pub const TILE_BYTE_COUNTS: u16 = 325;
    /// Child `SubIFD` offset array (`SubIFDs`).
    pub const SUB_IFDS: u16 = 330;
    /// Multi-NUL ink names (`InkNames`).
    pub const INK_NAMES: u16 = 333;
    /// Sample data format (`SampleFormat`).
    pub const SAMPLE_FORMAT: u16 = 339;
    /// XMP metadata packet (`XMP`).
    pub const XMP: u16 = 700;
    /// EXIF `SubIFD` pointer (`EXIFIFD`).
    pub const EXIF_IFD: u16 = 34665;
    /// GPS `SubIFD` pointer (`GPSIFD`).
    pub const GPS_IFD: u16 = 34853;
    /// Interoperability `SubIFD` pointer (`INTEROPERABILITYIFD`).
    pub const INTEROPERABILITY_IFD: u16 = 40965;
}

/// Container format descriptor combining [`ByteOrder`] and [`HeaderKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContainerFormat {
    /// Endianness used for headers, IFD tables, and typed tag elements.
    pub byte_order: ByteOrder,
    /// Classic 32-bit TIFF, 64-bit `BigTIFF`, or MDI container variant.
    pub kind: HeaderKind,
}

impl ContainerFormat {
    /// Classic 32-bit little-endian (`II`) TIFF format.
    #[must_use]
    pub const fn classic_le() -> Self {
        Self {
            byte_order: ByteOrder::Little,
            kind: HeaderKind::Classic,
        }
    }

    /// Classic 32-bit big-endian (`MM`) TIFF format.
    #[must_use]
    pub const fn classic_be() -> Self {
        Self {
            byte_order: ByteOrder::Big,
            kind: HeaderKind::Classic,
        }
    }

    /// 64-bit little-endian (`II`) `BigTIFF` format.
    #[must_use]
    pub const fn bigtiff_le() -> Self {
        Self {
            byte_order: ByteOrder::Little,
            kind: HeaderKind::BigTiff,
        }
    }

    /// 64-bit big-endian (`MM`) `BigTIFF` format.
    #[must_use]
    pub const fn bigtiff_be() -> Self {
        Self {
            byte_order: ByteOrder::Big,
            kind: HeaderKind::BigTiff,
        }
    }

    /// Returns `true` when this container uses 64-bit `BigTIFF` IFDs.
    #[must_use]
    pub const fn is_bigtiff(self) -> bool {
        self.kind.is_bigtiff()
    }

    /// Byte size of the file header (`8` for Classic/MDI, `16` for `BigTIFF`).
    #[must_use]
    pub const fn header_size(self) -> u64 {
        if self.is_bigtiff() { 16 } else { 8 }
    }

    /// Byte size of an IFD entry count field (`2` for Classic, `8` for `BigTIFF`).
    #[must_use]
    pub const fn ifd_count_size(self) -> u64 {
        if self.is_bigtiff() { 8 } else { 2 }
    }

    /// Byte size of one serialized IFD directory entry (`12` for Classic, `20` for `BigTIFF`).
    #[must_use]
    pub const fn ifd_entry_size(self) -> u64 {
        if self.is_bigtiff() { 20 } else { 12 }
    }

    /// `usize` byte size of one serialized IFD directory entry (`12` for Classic, `20` for `BigTIFF`).
    #[must_use]
    pub const fn ifd_entry_size_usize(self) -> usize {
        if self.is_bigtiff() { 20 } else { 12 }
    }

    /// Byte size of the trailing `next_ifd` offset (`4` for Classic, `8` for `BigTIFF`).
    #[must_use]
    pub const fn ifd_next_size(self) -> u64 {
        if self.is_bigtiff() { 8 } else { 4 }
    }

    /// `usize` byte size of the trailing `next_ifd` offset (`4` for Classic, `8` for `BigTIFF`).
    #[must_use]
    pub const fn ifd_next_size_usize(self) -> usize {
        if self.is_bigtiff() { 8 } else { 4 }
    }

    /// Maximum payload byte length stored inline in an IFD entry (`4` Classic, `8` `BigTIFF`).
    #[must_use]
    pub const fn inline_limit(self) -> usize {
        if self.is_bigtiff() { 8 } else { 4 }
    }

    /// Byte offset inside the file header storing the first IFD offset (`4` Classic, `8` `BigTIFF`).
    #[must_use]
    pub const fn first_ifd_pointer_offset(self) -> u64 {
        if self.is_bigtiff() { 8 } else { 4 }
    }

    /// Parses the Classic, `BigTIFF`, or MDI header from `io` and returns `(format, first_ifd_offset)`.
    pub fn read_header(io: &dyn TiffIo) -> Result<(Self, u64)> {
        let hdr = crate::header::TiffHeader::read_from(io)?;
        Ok((
            Self {
                byte_order: hdr.byte_order,
                kind: hdr.kind,
            },
            hdr.first_ifd_offset,
        ))
    }

    /// Writes the file header and initial `first_ifd_offset` at offset `0` of `io`.
    pub fn write_header(self, io: &mut dyn TiffIo, first_ifd_offset: u64) -> Result<()> {
        let magic = match (self.kind, self.byte_order) {
            (HeaderKind::Mdi, ByteOrder::Little) => [b'E', b'P'],
            (HeaderKind::Mdi, ByteOrder::Big) => [b'P', b'E'],
            (_, order) => order.magic_bytes(),
        };
        let ver = self.byte_order.write_u16(self.kind.version_number());
        if self.is_bigtiff() {
            let mut hdr = [0u8; 16];
            hdr[0..2].copy_from_slice(&magic);
            hdr[2..4].copy_from_slice(&ver);
            hdr[4..6].copy_from_slice(&self.byte_order.write_u16(8));
            hdr[6..8].copy_from_slice(&self.byte_order.write_u16(0));
            hdr[8..16].copy_from_slice(&self.byte_order.write_u64(first_ifd_offset));
            io.write_at(0, &hdr)
        } else {
            let off32 = u32::try_from(first_ifd_offset)
                .map_err(|_| TiffError::Overflow("Classic TIFF first IFD offset"))?;
            let mut hdr = [0u8; 8];
            hdr[0..2].copy_from_slice(&magic);
            hdr[2..4].copy_from_slice(&ver);
            hdr[4..8].copy_from_slice(&self.byte_order.write_u32(off32));
            io.write_at(0, &hdr)
        }
    }

    /// Patches a `u32` (Classic/MDI) or `u64` (`BigTIFF`) offset pointer at byte position `pos`.
    pub fn write_pointer_at(self, io: &mut dyn TiffIo, pos: u64, target: u64) -> Result<()> {
        if self.is_bigtiff() {
            io.write_at(pos, &self.byte_order.write_u64(target))
        } else {
            let off32 = u32::try_from(target)
                .map_err(|_| TiffError::Overflow("Classic TIFF IFD pointer"))?;
            io.write_at(pos, &self.byte_order.write_u32(off32))
        }
    }

    /// Reads a 4-byte (Classic/MDI) or 8-byte (`BigTIFF`) offset value from `bytes`.
    pub fn read_offset_bytes(self, bytes: &[u8]) -> Result<u64> {
        if self.is_bigtiff() {
            let arr: [u8; 8] = bytes
                .try_into()
                .map_err(|_| TiffError::CorruptIfd("expected 8-byte BigTIFF offset".into()))?;
            Ok(self.byte_order.read_u64(arr))
        } else {
            let arr: [u8; 4] = bytes
                .try_into()
                .map_err(|_| TiffError::CorruptIfd("expected 4-byte Classic offset".into()))?;
            Ok(u64::from(self.byte_order.read_u32(arr)))
        }
    }
}

fn checked_ascii_len_add(total_len: usize, part_len: usize) -> Result<usize> {
    total_len
        .checked_add(part_len)
        .and_then(|n| n.checked_add(1))
        .ok_or(TiffError::Overflow("ASCII tag byte length"))
}

pub(crate) fn try_reserve_exact_bytes<T>(
    vec: &mut Vec<T>,
    count: usize,
    requested: u64,
) -> Result<()> {
    vec.try_reserve_exact(count)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested,
            limit: requested,
        })
}

/// Aligns `offset` up to the next 2-byte word boundary as required by the TIFF specification.
pub fn align_even(offset: u64) -> Result<u64> {
    offset
        .checked_add(offset & 1)
        .ok_or(TiffError::Overflow("word alignment"))
}

#[cfg(target_pointer_width = "64")]
macro_rules! u64_to_usize {
    ($v:expr, $_ctx:expr) => {{
        #[allow(clippy::cast_possible_truncation)]
        {
            $v as usize
        }
    }};
}

#[cfg(not(target_pointer_width = "64"))]
macro_rules! u64_to_usize {
    ($v:expr, $ctx:expr) => {
        usize::try_from($v).map_err(|_| TiffError::Overflow($ctx))?
    };
}

pub(crate) use u64_to_usize;

/// Policy applied when multiple entries in the same IFD share the same tag ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DuplicateTagPolicy {
    /// Reject duplicate tag IDs with [`TiffError::CorruptIfd`] (strict TIFF 6.0 rule).
    #[default]
    Error,
    /// Retain the first occurrence and ignore subsequent duplicates (matches `LibTIFF`).
    KeepFirst,
    /// Overwrite with the last occurrence in directory order.
    KeepLast,
}

/// Options controlling IFD parsing validation and defense thresholds.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct IfdReadOptions {
    /// Handling policy for duplicate tag IDs within one IFD.
    pub duplicate_policy: DuplicateTagPolicy,
    /// Whether out-of-order tag IDs inside a parsed IFD are permitted.
    pub allow_unsorted_tags: bool,
    /// Whether `ASCII` fields without a trailing NUL byte are tolerated on read.
    pub allow_unterminated_ascii: bool,
    /// Whether non-even IFD or value offsets are tolerated on read.
    pub allow_odd_offsets: bool,
    /// Whether empty (0-entry) IFDs are tolerated on read (`false` matches `LibTIFF`).
    pub allow_empty_ifd: bool,
    /// Whether invalid individual entries or broken trailing `next_ifd` links are tolerated (`true` matches `LibTIFF`).
    pub ignore_invalid_entries: bool,
    /// Whether large strile offset/bytecount payloads are skipped during initial IFD parse.
    pub defer_strile_load: bool,
    /// Optional hard cap on the number of directories in a main IFD chain.
    pub max_ifd_chain_len: Option<usize>,
    /// Maximum nesting depth allowed when recursively reading `SubIFD` trees.
    pub max_subifd_depth: usize,
}

impl Default for IfdReadOptions {
    fn default() -> Self {
        Self {
            duplicate_policy: DuplicateTagPolicy::KeepFirst,
            allow_unsorted_tags: true,
            allow_unterminated_ascii: true,
            allow_odd_offsets: true,
            allow_empty_ifd: false,
            ignore_invalid_entries: true,
            defer_strile_load: false,
            max_ifd_chain_len: None,
            max_subifd_depth: 64,
        }
    }
}

impl IfdReadOptions {
    /// Returns strict TIFF 6.0 IFD parsing options (rejects duplicates, bad entries, empty IFDs, etc.).
    #[must_use]
    pub fn strict() -> Self {
        Self {
            duplicate_policy: DuplicateTagPolicy::Error,
            allow_unsorted_tags: true,
            allow_unterminated_ascii: true,
            allow_odd_offsets: true,
            allow_empty_ifd: false,
            ignore_invalid_entries: false,
            defer_strile_load: false,
            max_ifd_chain_len: None,
            max_subifd_depth: 64,
        }
    }
}

/// Typed field value stored in an [`IfdEntry`], covering all 16 serializable TIFF data types.
#[derive(Debug, Clone, PartialEq)]
pub enum TagValue {
    /// `BYTE (1)`: unsigned 8-bit integers.
    Byte(Vec<u8>),
    /// `ASCII (2)`: NUL-terminated 7-bit ASCII string(s), stored as raw bytes.
    Ascii(Vec<u8>),
    /// `SHORT (3)`: unsigned 16-bit integers.
    Short(Vec<u16>),
    /// `LONG (4)`: unsigned 32-bit integers.
    Long(Vec<u32>),
    /// `RATIONAL (5)`: unsigned `(numerator, denominator)` 32-bit pairs.
    Rational(Vec<(u32, u32)>),
    /// `SBYTE (6)`: signed 8-bit integers.
    SByte(Vec<i8>),
    /// `UNDEFINED (7)`: raw untyped bytes.
    Undefined(Vec<u8>),
    /// `SSHORT (8)`: signed 16-bit integers.
    SShort(Vec<i16>),
    /// `SLONG (9)`: signed 32-bit integers.
    SLong(Vec<i32>),
    /// `SRATIONAL (10)`: signed `(numerator, denominator)` 32-bit pairs.
    SRational(Vec<(i32, i32)>),
    /// `FLOAT (11)`: single-precision IEEE-754 floats.
    Float(Vec<f32>),
    /// `DOUBLE (12)`: double-precision IEEE-754 floats.
    Double(Vec<f64>),
    /// `IFD (13)`: 32-bit IFD offset pointers.
    Ifd(Vec<u32>),
    /// `LONG8 (16)`: `BigTIFF` 64-bit unsigned integers.
    Long8(Vec<u64>),
    /// `SLONG8 (17)`: `BigTIFF` 64-bit signed integers.
    SLong8(Vec<i64>),
    /// `IFD8 (18)`: `BigTIFF` 64-bit IFD offset pointers.
    Ifd8(Vec<u64>),
}

impl TagValue {
    /// Encodes a single string as a NUL-terminated `ASCII` tag value.
    pub fn ascii(s: &str) -> Result<Self> {
        Self::ascii_multi(&[s])
    }

    /// Encodes multiple strings as concatenated NUL-terminated `ASCII` strings (e.g., `InkNames`).
    pub fn ascii_multi(parts: &[&str]) -> Result<Self> {
        Self::ascii_multi_by(parts.len(), &|i| parts[i])
    }

    pub(crate) fn ascii_multi_strings(parts: &[String]) -> Result<Self> {
        Self::ascii_multi_by(parts.len(), &|i| parts[i].as_str())
    }

    fn ascii_multi_by<'a>(count: usize, get: &dyn Fn(usize) -> &'a str) -> Result<Self> {
        if count == 0 {
            return Ok(Self::Ascii(vec![0]));
        }
        let mut total_len = 0usize;
        for i in 0..count {
            let part = get(i);
            if part.as_bytes().contains(&0) {
                return Err(TiffError::InvalidParameter(
                    "ASCII string element contains embedded NUL byte".into(),
                ));
            }
            total_len = checked_ascii_len_add(total_len, part.len())?;
        }
        let mut out = Vec::new();
        try_reserve_exact_bytes(&mut out, total_len, total_len as u64)?;
        for i in 0..count {
            let part = get(i);
            out.extend_from_slice(part.as_bytes());
            out.push(0);
        }
        Ok(Self::Ascii(out))
    }

    /// Returns the [`TiffDataType`] corresponding to this value variant.
    #[must_use]
    pub const fn data_type(&self) -> TiffDataType {
        match self {
            Self::Byte(_) => TiffDataType::Byte,
            Self::Ascii(_) => TiffDataType::Ascii,
            Self::Short(_) => TiffDataType::Short,
            Self::Long(_) => TiffDataType::Long,
            Self::Rational(_) => TiffDataType::Rational,
            Self::SByte(_) => TiffDataType::SByte,
            Self::Undefined(_) => TiffDataType::Undefined,
            Self::SShort(_) => TiffDataType::SShort,
            Self::SLong(_) => TiffDataType::SLong,
            Self::SRational(_) => TiffDataType::SRational,
            Self::Float(_) => TiffDataType::Float,
            Self::Double(_) => TiffDataType::Double,
            Self::Ifd(_) => TiffDataType::Ifd,
            Self::Long8(_) => TiffDataType::Long8,
            Self::SLong8(_) => TiffDataType::SLong8,
            Self::Ifd8(_) => TiffDataType::Ifd8,
        }
    }

    /// Returns the TIFF element count of this value.
    #[must_use]
    pub fn count(&self) -> u64 {
        let len = match self {
            Self::Byte(v) | Self::Ascii(v) | Self::Undefined(v) => v.len(),
            Self::Short(v) => v.len(),
            Self::Long(v) | Self::Ifd(v) => v.len(),
            Self::Rational(v) => v.len(),
            Self::SByte(v) => v.len(),
            Self::SShort(v) => v.len(),
            Self::SLong(v) => v.len(),
            Self::SRational(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Long8(v) | Self::Ifd8(v) => v.len(),
            Self::SLong8(v) => v.len(),
        };
        len as u64
    }

    /// Computes the serialized byte length of this value, checking for overflow.
    pub fn encoded_byte_len(&self) -> Result<u64> {
        let count = match self {
            Self::Ascii(v) => {
                if v.last() == Some(&0) {
                    v.len() as u64
                } else {
                    (v.len() as u64)
                        .checked_add(1)
                        .ok_or(TiffError::Overflow("ASCII NUL byte length"))?
                }
            }
            _ => self.count(),
        };
        let width = u64::from(self.data_type().byte_width());
        count
            .checked_mul(width)
            .ok_or(TiffError::Overflow("tag value byte length"))
    }

    /// Splits an `ASCII` value into UTF-8/ASCII string slices at NUL terminators.
    #[must_use]
    pub fn as_ascii_strs(&self) -> Option<Result<Vec<&str>>> {
        let Self::Ascii(bytes) = self else {
            return None;
        };
        if bytes.is_empty() {
            return Some(Ok(Vec::new()));
        }
        let body = bytes.strip_suffix(&[0]).unwrap_or(bytes.as_slice());
        let res = body
            .split(|&b| b == 0)
            .map(|seg| {
                core::str::from_utf8(seg).map_err(|_| {
                    TiffError::CorruptIfd("invalid UTF-8/ASCII byte sequence in ASCII tag".into())
                })
            })
            .collect();
        Some(res)
    }

    /// Returns the single string slice when this `ASCII` tag holds exactly one string.
    #[must_use]
    pub fn as_ascii_str(&self) -> Option<Result<&str>> {
        match self.as_ascii_strs()? {
            Ok(mut parts) if parts.len() == 1 => Some(Ok(parts.remove(0))),
            Ok(_) => Some(Err(TiffError::InvalidParameter(
                "ASCII field does not contain a single string".into(),
            ))),
            Err(e) => Some(Err(e)),
        }
    }

    /// Extracts IFD offset pointers from `Ifd`, `Ifd8`, `Long`, or `Long8` values.
    #[must_use]
    pub fn as_ifd_offsets(&self) -> Option<Vec<u64>> {
        match self {
            Self::Ifd(v) | Self::Long(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            Self::Ifd8(v) | Self::Long8(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// Extracts integer elements as `u64` values (`Short`, `Long`, `Ifd`, `Long8`, `Ifd8`).
    #[must_use]
    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::Short(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            Self::Long(v) | Self::Ifd(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            Self::Long8(v) | Self::Ifd8(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// Serializes all elements into raw bytes using `order`.
    pub fn encode_bytes(&self, order: ByteOrder) -> Result<Vec<u8>> {
        let len_u64 = self.encoded_byte_len()?;
        let cap = u64_to_usize!(len_u64, "tag byte capacity");
        let mut out = Vec::new();
        try_reserve_exact_bytes(&mut out, cap, len_u64)?;
        self.append_encoded_bytes(order, &mut out);
        Ok(out)
    }

    pub(crate) fn append_encoded_bytes(&self, order: ByteOrder, out: &mut Vec<u8>) {
        match self {
            Self::Byte(v) | Self::Undefined(v) => out.extend_from_slice(v),
            Self::Ascii(v) => {
                out.extend_from_slice(v);
                if out.last() != Some(&0) {
                    out.push(0);
                }
            }
            Self::SByte(v) => out.extend(v.iter().map(|&x| x.cast_unsigned())),
            Self::Short(v) => extend_encoded(out, v, |&x| order.write_u16(x)),
            Self::SShort(v) => extend_encoded(out, v, |&x| order.write_u16(x.cast_unsigned())),
            Self::Long(v) | Self::Ifd(v) => extend_encoded(out, v, |&x| order.write_u32(x)),
            Self::SLong(v) => extend_encoded(out, v, |&x| order.write_u32(x.cast_unsigned())),
            Self::Float(v) => extend_encoded(out, v, |&x| order.write_u32(x.to_bits())),
            Self::Rational(v) => {
                for &(num, den) in v {
                    out.extend_from_slice(&order.write_u32(num));
                    out.extend_from_slice(&order.write_u32(den));
                }
            }
            Self::SRational(v) => {
                for &(num, den) in v {
                    out.extend_from_slice(&order.write_u32(num.cast_unsigned()));
                    out.extend_from_slice(&order.write_u32(den.cast_unsigned()));
                }
            }
            Self::Double(v) => extend_encoded(out, v, |&x| order.write_u64(x.to_bits())),
            Self::Long8(v) | Self::Ifd8(v) => extend_encoded(out, v, |&x| order.write_u64(x)),
            Self::SLong8(v) => extend_encoded(out, v, |&x| order.write_u64(x.cast_unsigned())),
        }
    }

    /// Decodes raw element bytes according to `dt` and `order`.
    pub fn decode_bytes(
        dt: TiffDataType,
        count: usize,
        raw: &[u8],
        order: ByteOrder,
        allow_unterminated_ascii: bool,
    ) -> Result<Self> {
        let expected = count
            .checked_mul(usize::from(dt.byte_width()))
            .ok_or(TiffError::Overflow("decode byte size"))?;
        if raw.len() != expected {
            return Err(TiffError::CorruptIfd(format!(
                "expected {expected} bytes for {dt:?} x {count}, got {}",
                raw.len()
            )));
        }
        match dt {
            TiffDataType::NoType => Err(TiffError::InvalidDataType(0)),
            TiffDataType::Byte => Ok(Self::Byte(raw.to_vec())),
            TiffDataType::Undefined => Ok(Self::Undefined(raw.to_vec())),
            TiffDataType::Ascii => {
                if !allow_unterminated_ascii && !raw.is_empty() && raw.last() != Some(&0) {
                    return Err(TiffError::CorruptIfd(
                        "ASCII tag payload missing trailing NUL terminator".into(),
                    ));
                }
                Ok(Self::Ascii(raw.to_vec()))
            }
            TiffDataType::SByte => Ok(Self::SByte(raw.iter().map(|&b| b.cast_signed()).collect())),
            TiffDataType::Short => {
                decode_chunks::<2, _>(raw, count, |b| order.read_u16(b)).map(Self::Short)
            }
            TiffDataType::SShort => {
                decode_chunks::<2, _>(raw, count, |b| order.read_i16(b)).map(Self::SShort)
            }
            TiffDataType::Long => {
                decode_chunks::<4, _>(raw, count, |b| order.read_u32(b)).map(Self::Long)
            }
            TiffDataType::SLong => {
                decode_chunks::<4, _>(raw, count, |b| order.read_i32(b)).map(Self::SLong)
            }
            TiffDataType::Float => {
                decode_chunks::<4, _>(raw, count, |b| order.read_f32(b)).map(Self::Float)
            }
            TiffDataType::Ifd => {
                decode_chunks::<4, _>(raw, count, |b| order.read_u32(b)).map(Self::Ifd)
            }
            TiffDataType::Rational => decode_chunks::<8, _>(raw, count, |b| {
                (
                    order.read_u32([b[0], b[1], b[2], b[3]]),
                    order.read_u32([b[4], b[5], b[6], b[7]]),
                )
            })
            .map(Self::Rational),
            TiffDataType::SRational => decode_chunks::<8, _>(raw, count, |b| {
                (
                    order.read_i32([b[0], b[1], b[2], b[3]]),
                    order.read_i32([b[4], b[5], b[6], b[7]]),
                )
            })
            .map(Self::SRational),
            TiffDataType::Double => {
                decode_chunks::<8, _>(raw, count, |b| order.read_f64(b)).map(Self::Double)
            }
            TiffDataType::Long8 => {
                decode_chunks::<8, _>(raw, count, |b| order.read_u64(b)).map(Self::Long8)
            }
            TiffDataType::SLong8 => {
                decode_chunks::<8, _>(raw, count, |b| order.read_i64(b)).map(Self::SLong8)
            }
            TiffDataType::Ifd8 => {
                decode_chunks::<8, _>(raw, count, |b| order.read_u64(b)).map(Self::Ifd8)
            }
        }
    }
}

fn extend_encoded<T, const N: usize>(
    out: &mut Vec<u8>,
    items: &[T],
    encode: impl Fn(&T) -> [u8; N],
) {
    for item in items {
        out.extend_from_slice(&encode(item));
    }
}

fn decode_chunks<const N: usize, T>(
    raw: &[u8],
    count: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let mut out = Vec::new();
    let req = u64::try_from(count.saturating_mul(core::mem::size_of::<T>())).unwrap_or(u64::MAX);
    try_reserve_exact_bytes(&mut out, count, req)?;
    for chunk in raw.chunks_exact(N) {
        let mut arr = [0u8; N];
        arr.copy_from_slice(chunk);
        out.push(decode(arr));
    }
    Ok(out)
}

/// One typed `(tag, value)` entry inside an [`Ifd`].
#[derive(Debug, Clone, PartialEq)]
pub struct IfdEntry {
    /// Numeric TIFF tag identifier.
    pub tag: u16,
    /// Decoded value stored under `tag`.
    pub value: TagValue,
}

/// In-memory Image File Directory storing entries sorted in ascending tag order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ifd {
    entries: BTreeMap<u16, TagValue>,
}

impl Ifd {
    /// Creates an empty [`Ifd`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces `tag` with `value`, maintaining ascending tag sort order.
    pub fn set(&mut self, tag: u16, value: TagValue) -> Option<TagValue> {
        self.entries.insert(tag, value)
    }

    /// Inserts `tag` using the supplied [`DuplicateTagPolicy`].
    pub fn insert_with_policy(
        &mut self,
        tag: u16,
        value: TagValue,
        policy: DuplicateTagPolicy,
    ) -> Result<()> {
        if self.entries.contains_key(&tag) {
            match policy {
                DuplicateTagPolicy::Error => {
                    return Err(TiffError::CorruptIfd(format!("duplicate IFD tag {tag}")));
                }
                DuplicateTagPolicy::KeepFirst => return Ok(()),
                DuplicateTagPolicy::KeepLast => {}
            }
        }
        self.entries.insert(tag, value);
        Ok(())
    }

    /// Removes and returns the value stored under `tag`, if present.
    pub fn remove(&mut self, tag: u16) -> Option<TagValue> {
        self.entries.remove(&tag)
    }

    /// Returns a reference to the value stored under `tag`, if present.
    #[must_use]
    pub fn get(&self, tag: u16) -> Option<&TagValue> {
        self.entries.get(&tag)
    }

    /// Returns a mutable reference to the value stored under `tag`, if present.
    pub fn get_mut(&mut self, tag: u16) -> Option<&mut TagValue> {
        self.entries.get_mut(&tag)
    }

    /// Returns `true` when `tag` is present in this directory.
    #[must_use]
    pub fn contains(&self, tag: u16) -> bool {
        self.entries.contains_key(&tag)
    }

    /// Returns the number of entries in this directory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this directory contains zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over `(tag, value)` pairs in strict ascending tag order.
    pub fn iter(&self) -> impl Iterator<Item = (u16, &TagValue)> {
        self.entries.iter().map(|(&k, v)| (k, v))
    }

    /// Returns all offsets listed in `SubIFDs (330)`.
    pub fn sub_ifd_offsets(&self) -> Result<Vec<u64>> {
        let Some(val) = self.get(tag::SUB_IFDS) else {
            return Ok(Vec::new());
        };
        val.as_ifd_offsets()
            .ok_or(TiffError::InvalidTag(tag::SUB_IFDS))
    }

    /// Returns the single IFD offset stored in `tag`, if present.
    pub fn single_ifd_pointer(&self, pointer_tag: u16) -> Result<Option<u64>> {
        let Some(val) = self.get(pointer_tag) else {
            return Ok(None);
        };
        let offsets = val
            .as_ifd_offsets()
            .ok_or(TiffError::InvalidTag(pointer_tag))?;
        if offsets.len() != 1 {
            return Err(TiffError::CorruptIfd(format!(
                "expected 1 offset in pointer tag {pointer_tag}, found {}",
                offsets.len()
            )));
        }
        Ok(Some(offsets[0]))
    }

    /// Returns the `EXIFIFD (34665)` offset if present.
    pub fn exif_ifd_offset(&self) -> Result<Option<u64>> {
        self.single_ifd_pointer(tag::EXIF_IFD)
    }

    /// Returns the `GPSIFD (34853)` offset if present.
    pub fn gps_ifd_offset(&self) -> Result<Option<u64>> {
        self.single_ifd_pointer(tag::GPS_IFD)
    }

    /// Returns the `INTEROPERABILITYIFD (40965)` offset if present.
    pub fn interoperability_ifd_offset(&self) -> Result<Option<u64>> {
        self.single_ifd_pointer(tag::INTEROPERABILITY_IFD)
    }
}

/// Low-level on-disk metadata recorded for a single parsed IFD entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawIfdEntry {
    /// Numeric tag identifier.
    pub tag: u16,
    /// Serialized TIFF data type.
    pub data_type: TiffDataType,
    /// Number of elements in the entry.
    pub count: u64,
    /// Byte offset of this entry slot inside the file.
    pub entry_file_offset: u64,
    /// Byte offset of the 4-byte (Classic) or 8-byte (`BigTIFF`) `value_or_offset` field.
    pub value_field_offset: u64,
    /// External value payload offset if stored out-of-line (`None` when inline).
    pub value_offset: Option<u64>,
    /// Total serialized byte length of the value payload.
    pub total_bytes: u64,
}

/// Result of parsing a single IFD from disk, retaining both decoded tags and layout offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedIfd {
    /// Byte offset where this IFD began.
    pub offset: u64,
    /// Offset of the next IFD in the chain (`0` when this is the last IFD).
    pub next_ifd: u64,
    /// Byte offset of the trailing `next_ifd` pointer field on disk.
    pub next_ifd_field_offset: u64,
    /// Total byte length of this IFD directory table (`count + entries + next_ifd`).
    pub table_byte_len: u64,
    /// `true` when the raw entries on disk were already sorted in strictly ascending order.
    pub was_strictly_sorted: bool,
    /// Decoded directory tags (normalized in ascending tag order).
    pub ifd: Ifd,
    /// Per-entry on-disk location records (matching the retained entries).
    pub raw_entries: Vec<RawIfdEntry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_reserve_exact_bytes_oom_guard() {
        let mut buf: Vec<u8> = Vec::new();
        assert!(try_reserve_exact_bytes(&mut buf, usize::MAX, u64::MAX).is_err());
        assert!(checked_ascii_len_add(usize::MAX, 0).is_err());
        assert!(checked_ascii_len_add(usize::MAX - 1, 1).is_err());
        assert_eq!(checked_ascii_len_add(3, 4).unwrap(), 8);
        assert!(TagValue::ascii("a\0b").is_err());
        let exact = TagValue::ascii_multi(&["hello", "world"]).unwrap();
        let TagValue::Ascii(ref bytes) = exact else {
            panic!("expected Ascii");
        };
        assert_eq!(bytes.capacity(), bytes.len());
        assert_eq!(
            TagValue::ascii_multi(&[]).unwrap(),
            TagValue::Ascii(vec![0])
        );
        assert_eq!(
            TagValue::ascii_multi_strings(&[]).unwrap(),
            TagValue::Ascii(vec![0])
        );
        assert_eq!(
            TagValue::ascii_multi_strings(&[String::from("ab"), String::from("cd")]).unwrap(),
            TagValue::Ascii(b"ab\0cd\0".to_vec())
        );
        assert_eq!(
            TagValue::Short(vec![0x1234])
                .encode_bytes(ByteOrder::Little)
                .unwrap(),
            vec![0x34, 0x12]
        );
        assert_eq!(
            TagValue::Long(vec![0x0102_0304])
                .encode_bytes(ByteOrder::Big)
                .unwrap(),
            vec![1, 2, 3, 4]
        );

        // Cover all decode_bytes branches (error paths + all 16 TiffDataType variants).
        assert!(
            TagValue::decode_bytes(TiffDataType::Short, 1, &[0], ByteOrder::Little, false).is_err()
        );
        assert!(
            TagValue::decode_bytes(
                TiffDataType::Double,
                usize::MAX,
                &[],
                ByteOrder::Little,
                false
            )
            .is_err()
        );
        assert!(
            TagValue::decode_bytes(TiffDataType::NoType, 0, &[], ByteOrder::Little, false).is_err()
        );
        assert!(
            TagValue::decode_bytes(TiffDataType::Ascii, 2, b"ab", ByteOrder::Little, false)
                .is_err()
        );
        assert!(
            TagValue::decode_bytes(TiffDataType::Ascii, 2, b"ab", ByteOrder::Little, true).is_ok()
        );

        for order in [ByteOrder::Little, ByteOrder::Big] {
            assert!(TagValue::decode_bytes(TiffDataType::Byte, 2, &[1, 2], order, false).is_ok());
            assert!(
                TagValue::decode_bytes(TiffDataType::Undefined, 2, &[3, 4], order, false).is_ok()
            );
            assert!(TagValue::decode_bytes(TiffDataType::Ascii, 3, b"hi\0", order, false).is_ok());
            assert!(
                TagValue::decode_bytes(TiffDataType::SByte, 2, &[0xFE, 2], order, false).is_ok()
            );
            assert!(TagValue::decode_bytes(TiffDataType::Short, 1, &[1, 2], order, false).is_ok());
            assert!(TagValue::decode_bytes(TiffDataType::SShort, 1, &[1, 2], order, false).is_ok());
            assert!(
                TagValue::decode_bytes(TiffDataType::Long, 1, &[1, 2, 3, 4], order, false).is_ok()
            );
            assert!(
                TagValue::decode_bytes(TiffDataType::SLong, 1, &[1, 2, 3, 4], order, false).is_ok()
            );
            assert!(
                TagValue::decode_bytes(TiffDataType::Float, 1, &[0, 0, 0x80, 0x3F], order, false)
                    .is_ok()
            );
            assert!(
                TagValue::decode_bytes(TiffDataType::Ifd, 1, &[1, 2, 3, 4], order, false).is_ok()
            );
            assert!(
                TagValue::decode_bytes(
                    TiffDataType::Rational,
                    1,
                    &[0, 0, 0, 1, 0, 0, 0, 2],
                    order,
                    false
                )
                .is_ok()
            );
            assert!(
                TagValue::decode_bytes(
                    TiffDataType::SRational,
                    1,
                    &[0, 0, 0, 1, 0, 0, 0, 2],
                    order,
                    false
                )
                .is_ok()
            );
            assert!(TagValue::decode_bytes(TiffDataType::Double, 1, &[0; 8], order, false).is_ok());
            assert!(TagValue::decode_bytes(TiffDataType::Long8, 1, &[0; 8], order, false).is_ok());
            assert!(TagValue::decode_bytes(TiffDataType::SLong8, 1, &[0; 8], order, false).is_ok());
            assert!(TagValue::decode_bytes(TiffDataType::Ifd8, 1, &[0; 8], order, false).is_ok());
        }
    }
}
