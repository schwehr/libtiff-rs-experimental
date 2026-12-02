// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LERC1 (`CntZImage`) and LERC2 (`Lerc2`) header parsing, serialization, checksums, and blob info.

use crate::bitstuffer::rle_decode_bytes;
use crate::error::{
    DEFAULT_MAX_ALLOC_BYTES, LercError, Result, checked_alloc_bytes, reserve_exact_or_limit,
};
use crate::lerc1;

/// Magic header prefix for legacy LERC1 (`CntZImage`) streams.
pub const LERC1_MAGIC: &[u8; 10] = b"CntZImage ";

/// Magic header prefix for LERC2 (`Lerc2`) streams.
pub const LERC2_MAGIC: &[u8; 6] = b"Lerc2 ";

/// Supported LERC1 format version (`11`).
pub const LERC1_VERSION: i32 = 11;

/// Supported LERC1 image type (`CNT_Z = 8`).
pub const LERC1_IMAGE_TYPE_CNT_Z: i32 = 8;

/// LERC1 header size in bytes (`10` magic + `24` file fields + `16` Cnt header = `50` before `cntBytes`).
pub const LERC1_BASE_HEADER_LEN: usize = 34;

/// LERC1 part header length (`numTilesVert`, `numTilesHori`, `numBytes`, `maxVal`).
pub const LERC1_PART_HEADER_LEN: usize = 16;

/// Sample value types supported by LERC matching `LercNS::DataType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DataType {
    /// Signed 8-bit integer (`i8`, `dt_char = 0`).
    Char = 0,
    /// Unsigned 8-bit integer (`u8`, `dt_uchar = 1`).
    Byte = 1,
    /// Signed 16-bit integer (`i16`, `dt_short = 2`).
    Short = 2,
    /// Unsigned 16-bit integer (`u16`, `dt_ushort = 3`).
    UShort = 3,
    /// Signed 32-bit integer (`i32`, `dt_int = 4`).
    Int = 4,
    /// Unsigned 32-bit integer (`u32`, `dt_uint = 5`).
    UInt = 5,
    /// IEEE 754 single-precision float (`f32`, `dt_float = 6`).
    Float = 6,
    /// IEEE 754 double-precision float (`f64`, `dt_double = 7`).
    Double = 7,
}

impl DataType {
    /// Convert a raw numeric `dataType` discriminant (`0..=7`) to [`DataType`].
    pub const fn from_u32(val: u32) -> Result<Self> {
        match val {
            0 => Ok(Self::Char),
            1 => Ok(Self::Byte),
            2 => Ok(Self::Short),
            3 => Ok(Self::UShort),
            4 => Ok(Self::Int),
            5 => Ok(Self::UInt),
            6 => Ok(Self::Float),
            7 => Ok(Self::Double),
            _ => Err(LercError::WrongParam("unsupported LERC data type")),
        }
    }

    /// Size in bytes of one sample of this type.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Char | Self::Byte => 1,
            Self::Short | Self::UShort => 2,
            Self::Int | Self::UInt | Self::Float => 4,
            Self::Double => 8,
        }
    }

    /// Returns `true` if this sample type is an integer type (`Char..=UInt`).
    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Char | Self::Byte | Self::Short | Self::UShort | Self::Int | Self::UInt
        )
    }

    /// Returns `true` if this sample type is floating-point (`Float` or `Double`).
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Float | Self::Double)
    }
}

/// Target LERC codec version for encoding and version tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CodecVersion {
    /// Legacy LERC1 (`CntZImage` v11, reported as `0` in `BlobInfo`).
    Lerc1 = 0,
    /// LERC2 v2.2 (`version = 2`).
    Lerc2V2 = 2,
    /// LERC2 v2.3 (`version = 3`).
    Lerc2V3 = 3,
    /// LERC2 v2.4 (`version = 4`, adds `nDepth` and per-depth min/max + raw Huffman).
    Lerc2V4 = 4,
    /// LERC2 v2.5 (`version = 5`, adds cross-depth delta coding).
    Lerc2V5 = 5,
    /// LERC2 v2.6 / LERC v4.0 (`version = 6`, adds `BitPlane`, `4D noData`, and float-as-int).
    Lerc2V6 = 6,
}

impl CodecVersion {
    /// Parse a C-API `codecVersion` argument (`2..=6`, `-1` for latest `Lerc2V6`, `0` for `Lerc1`).
    pub const fn from_c_version(codec_version: i32) -> Result<Self> {
        match codec_version {
            -1 | 6 => Ok(Self::Lerc2V6),
            0 => Ok(Self::Lerc1),
            2 => Ok(Self::Lerc2V2),
            3 => Ok(Self::Lerc2V3),
            4 => Ok(Self::Lerc2V4),
            5 => Ok(Self::Lerc2V5),
            _ => Err(LercError::WrongParam(
                "codecVersion must be -1, 0 (LERC1), or 2..=6 (LERC2)",
            )),
        }
    }

    /// Parse a LERC2 header version integer (`2..=6`).
    pub const fn from_lerc2_i32(version: i32) -> Result<Self> {
        match version {
            2 => Ok(Self::Lerc2V2),
            3 => Ok(Self::Lerc2V3),
            4 => Ok(Self::Lerc2V4),
            5 => Ok(Self::Lerc2V5),
            6 => Ok(Self::Lerc2V6),
            _ => Err(LercError::UnsupportedVersion(version)),
        }
    }

    /// Numeric version reported in `BlobInfo` (`0` for LERC1, `2..=6` for LERC2).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Summary metadata extracted from a LERC1 or LERC2 blob matching `LercNS::InfoArrOrder` and
/// `LercNS::DataRangeArrOrder`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlobInfo {
    /// Codec version (`0` for LERC1, `2..=6` for LERC2).
    pub version: u32,
    /// Sample data type.
    pub data_type: DataType,
    /// Number of values per pixel (`nDim` / `nDepth`).
    pub n_depth: usize,
    /// Raster width in columns.
    pub n_cols: usize,
    /// Raster height in rows.
    pub n_rows: usize,
    /// Number of stacked bands.
    pub n_bands: usize,
    /// Number of valid pixels in the first band.
    pub n_valid_pixels: usize,
    /// Total byte length of the LERC blob (sum across all concatenated bands).
    pub blob_size: usize,
    /// Mask count (`0` = all valid, `1` = shared mask, `n_bands` = per-band masks).
    pub n_masks: usize,
    /// Number of bands indicating 4D `noData` usage (`0` or `n_bands`).
    pub n_uses_no_data_value: usize,
    /// Minimum valid value across all bands and depths.
    pub z_min: f64,
    /// Maximum valid value across all bands and depths.
    pub z_max: f64,
    /// Effective `maxZError` encoded in the blob.
    pub max_z_error_used: f64,
}

impl BlobInfo {
    /// Format into the 11-element C-API `infoArray` (`LercNS::InfoArrOrder`).
    #[must_use]
    pub fn to_c_info_array(self) -> [u32; 11] {
        let sat = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        [
            self.version,
            self.data_type as u32,
            sat(self.n_depth),
            sat(self.n_cols),
            sat(self.n_rows),
            sat(self.n_bands),
            sat(self.n_valid_pixels),
            sat(self.blob_size),
            sat(self.n_masks),
            sat(self.n_depth),
            sat(self.n_uses_no_data_value),
        ]
    }

    /// Format into the 3-element C-API `dataRangeArray` (`LercNS::DataRangeArrOrder`).
    #[must_use]
    pub const fn to_c_data_range_array(self) -> [f64; 3] {
        [self.z_min, self.z_max, self.max_z_error_used]
    }
}

/// Per-depth and per-band `[min, max]` ranges (`n_depth * n_bands` elements each).
#[derive(Debug, Clone, PartialEq)]
pub struct DataRanges {
    /// Minimum values arranged as `band * n_depth + depth`.
    pub mins: Vec<f64>,
    /// Maximum values arranged as `band * n_depth + depth`.
    pub maxs: Vec<f64>,
}

/// Parsed LERC1 (`CntZImage`) header fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lerc1Header {
    /// Format version (`11`).
    pub version: i32,
    /// Image type (`8 = CNT_Z`).
    pub image_type: i32,
    /// Number of pixel rows.
    pub height: usize,
    /// Number of pixel columns.
    pub width: usize,
    /// Maximum allowed compression error.
    pub max_z_error: f64,
    /// Number of vertical tiles for the `Cnt` section (`0` for RLE mask).
    pub num_tiles_vert_cnt: usize,
    /// Number of horizontal tiles for the `Cnt` section (`0` for RLE mask).
    pub num_tiles_hori_cnt: usize,
    /// Byte length of the `Cnt` payload.
    pub num_bytes_cnt: usize,
    /// Maximum count value stored in header (`1.0` when valid pixels exist, `0.0` when empty).
    pub max_cnt_in_img: f32,
    /// Byte offset of `cnt_bytes` inside the blob.
    pub cnt_data_offset: usize,
    /// Number of vertical tiles for the `Z` section.
    pub num_tiles_vert_z: usize,
    /// Number of horizontal tiles for the `Z` section.
    pub num_tiles_hori_z: usize,
    /// Byte length of the `Z` payload.
    pub num_bytes_z: usize,
    /// Maximum Z value stored in header.
    pub max_z_in_img: f32,
    /// Byte offset of `z_bytes` inside the blob.
    pub z_data_offset: usize,
    /// Total LERC1 blob size (`z_data_offset + num_bytes_z`).
    pub blob_size: usize,
}

/// Parsed LERC2 single-band header fields.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lerc2Header {
    /// Codec version (`2..=6`).
    pub version: CodecVersion,
    /// Fletcher-32 checksum (`0` for v2).
    pub checksum: u32,
    /// Number of pixel rows.
    pub n_rows: usize,
    /// Number of pixel columns.
    pub n_cols: usize,
    /// Values per pixel (`1` for v2/v3, `>= 1` for v4..=v6).
    pub n_depth: usize,
    /// Number of valid pixels in this band.
    pub num_valid_pixel: usize,
    /// Micro-block dimension (`8`, `16`, `32`, ...).
    pub micro_block_size: usize,
    /// Exact byte size of this single-band blob.
    pub blob_size: usize,
    /// Sample data type.
    pub data_type: DataType,
    /// Number of remaining bands following this band (v6+).
    pub n_remaining_bands: usize,
    /// Whether this band uses a 4D `noData` value (v6+).
    pub uses_no_data: bool,
    /// Whether floating-point data in this band was detected as all exact integers (v6+).
    pub is_int: bool,
    /// Effective `maxZError`.
    pub max_z_error: f64,
    /// Minimum valid value in this band.
    pub z_min: f64,
    /// Maximum valid value in this band.
    pub z_max: f64,
    /// Mapped temporary `noData` value (v6+).
    pub no_data_val: f64,
    /// Original caller `noData` value (v6+).
    pub no_data_val_orig: f64,
    /// Byte length of the RLE-compressed mask immediately following the header.
    pub num_bytes_mask: usize,
    /// Byte offset where the RLE mask bytes (or payload if `num_bytes_mask == 0`) begin.
    pub mask_offset: usize,
}

/// Compute Esri LERC2 Fletcher-32 checksum over `data` (big-endian 16-bit words, trailing odd byte
/// padded on the right with zero).
#[must_use]
pub fn fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0xffff;
    let mut sum2: u32 = 0xffff;
    let mut chunks = data.chunks_exact(2);
    let mut count = 0usize;

    for pair in &mut chunks {
        let word = (u32::from(pair[0]) << 8) | u32::from(pair[1]);
        sum1 += word;
        sum2 += sum1;
        count += 1;
        if count == 360 {
            sum1 = (sum1 & 0xffff) + (sum1 >> 16);
            sum2 = (sum2 & 0xffff) + (sum2 >> 16);
            count = 0;
        }
    }

    if let Some(&rem) = chunks.remainder().first() {
        let word = u32::from(rem) << 8;
        sum1 += word;
        sum2 += sum1;
    }

    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);

    ((sum2 & 0xffff) << 16) | (sum1 & 0xffff)
}

#[inline]
#[allow(clippy::float_cmp)]
pub(crate) const fn same_f64(a: f64, b: f64) -> bool {
    a == b
}

#[inline]
#[allow(clippy::float_cmp)]
pub(crate) const fn same_f32(a: f32, b: f32) -> bool {
    a == b
}

#[inline]
fn le_i32(src: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn le_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn le_f32(src: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn le_f64(src: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        src[off],
        src[off + 1],
        src[off + 2],
        src[off + 3],
        src[off + 4],
        src[off + 5],
        src[off + 6],
        src[off + 7],
    ])
}

#[inline]
pub(crate) fn read_i32_le(src: &[u8], off: usize) -> Result<i32> {
    let Some(b) = off.checked_add(4).and_then(|end| src.get(off..end)) else {
        return Err(LercError::Truncated("unexpected EOF reading i32"));
    };
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn read_u32_le(src: &[u8], off: usize) -> Result<u32> {
    let Some(b) = off.checked_add(4).and_then(|end| src.get(off..end)) else {
        return Err(LercError::Truncated("unexpected EOF reading u32"));
    };
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn read_f32_le(src: &[u8], off: usize) -> Result<f32> {
    let Some(b) = off.checked_add(4).and_then(|end| src.get(off..end)) else {
        return Err(LercError::Truncated("unexpected EOF reading f32"));
    };
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn read_f64_le(src: &[u8], off: usize) -> Result<f64> {
    let Some(b) = off.checked_add(8).and_then(|end| src.get(off..end)) else {
        return Err(LercError::Truncated("unexpected EOF reading f64"));
    };
    Ok(f64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn non_neg_usize(v: i32, field: &'static str) -> Result<usize> {
    usize::try_from(v).map_err(|_| LercError::InvalidHeader(field))
}

fn pos_usize(v: i32, field: &'static str) -> Result<usize> {
    if v <= 0 {
        return Err(LercError::InvalidHeader(field));
    }
    Ok(v as usize)
}

#[inline]
fn checked_i32(v: usize, label: &'static str) -> Result<i32> {
    let Ok(x) = i32::try_from(v) else {
        return Err(LercError::Overflow(label));
    };
    Ok(x)
}

impl Lerc1Header {
    /// Parse a LERC1 (`CntZImage`) header from `blob`, validating all offsets against `blob.len()`.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        if blob.len() < LERC1_BASE_HEADER_LEN + LERC1_PART_HEADER_LEN * 2 {
            return Err(LercError::Truncated("LERC1 header shorter than 66 bytes"));
        }
        if &blob[..10] != LERC1_MAGIC {
            return Err(LercError::InvalidHeader("missing CntZImage magic"));
        }
        let version = le_i32(blob, 10);
        if version != LERC1_VERSION {
            return Err(LercError::UnsupportedVersion(version));
        }
        let image_type = le_i32(blob, 14);
        if image_type != LERC1_IMAGE_TYPE_CNT_Z {
            return Err(LercError::InvalidHeader("LERC1 imageType is not CNT_Z (8)"));
        }
        let height = pos_usize(le_i32(blob, 18), "negative/zero LERC1 height")?;
        let width = pos_usize(le_i32(blob, 22), "negative/zero LERC1 width")?;
        let max_z_error = le_f64(blob, 26);
        if !max_z_error.is_finite() || max_z_error < 0.0 || !(2.0 * max_z_error).is_finite() {
            return Err(LercError::InvalidHeader("invalid LERC1 maxZError"));
        }

        let num_tiles_vert_cnt = non_neg_usize(le_i32(blob, 34), "negative ntv_cnt")?;
        let num_tiles_hori_cnt = non_neg_usize(le_i32(blob, 38), "negative nth_cnt")?;
        let num_bytes_cnt = non_neg_usize(le_i32(blob, 42), "negative num_bytes_cnt")?;
        let max_cnt_in_img = le_f32(blob, 46);

        let cnt_data_offset = 50usize;
        let z_hdr_offset = cnt_data_offset
            .checked_add(num_bytes_cnt)
            .ok_or(LercError::Overflow("LERC1 cnt payload offset"))?;
        let z_data_offset = z_hdr_offset
            .checked_add(LERC1_PART_HEADER_LEN)
            .ok_or(LercError::Overflow("LERC1 z header offset"))?;
        if z_data_offset > blob.len() {
            return Err(LercError::Truncated("LERC1 blob truncated before Z header"));
        }

        let num_tiles_vert_z = pos_usize(le_i32(blob, z_hdr_offset), "invalid ntv_z (<= 0)")?;
        let num_tiles_hori_z = pos_usize(le_i32(blob, z_hdr_offset + 4), "invalid nth_z (<= 0)")?;
        let num_bytes_z = non_neg_usize(le_i32(blob, z_hdr_offset + 8), "negative num_bytes_z")?;
        let max_z_in_img = le_f32(blob, z_hdr_offset + 12);

        let blob_size = z_data_offset
            .checked_add(num_bytes_z)
            .ok_or(LercError::Overflow("LERC1 total blob size"))?;
        if blob_size > blob.len() {
            return Err(LercError::Truncated(
                "LERC1 blob truncated inside Z payload",
            ));
        }

        Ok(Self {
            version,
            image_type,
            height,
            width,
            max_z_error,
            num_tiles_vert_cnt,
            num_tiles_hori_cnt,
            num_bytes_cnt,
            max_cnt_in_img,
            cnt_data_offset,
            num_tiles_vert_z,
            num_tiles_hori_z,
            num_bytes_z,
            max_z_in_img,
            z_data_offset,
            blob_size,
        })
    }

    /// Serialize the 34-byte LERC1 file header + 16-byte Cnt header into `out`.
    pub fn write_prefix(&self, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(LERC1_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.image_type.to_le_bytes());
        out.extend_from_slice(
            &i32::try_from(self.height)
                .map_err(|_| LercError::Overflow("LERC1 height i32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &i32::try_from(self.width)
                .map_err(|_| LercError::Overflow("LERC1 width i32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(&self.max_z_error.to_le_bytes());
        Self::write_part_header(
            out,
            self.num_tiles_vert_cnt,
            self.num_tiles_hori_cnt,
            self.num_bytes_cnt,
            self.max_cnt_in_img,
        )
    }

    /// Serialize a 16-byte LERC1 part header (`Cnt` or `Z`).
    pub fn write_part_header(
        out: &mut Vec<u8>,
        ntv: usize,
        nth: usize,
        num_bytes: usize,
        max_val: f32,
    ) -> Result<()> {
        out.extend_from_slice(
            &i32::try_from(ntv)
                .map_err(|_| LercError::Overflow("LERC1 ntv i32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &i32::try_from(nth)
                .map_err(|_| LercError::Overflow("LERC1 nth i32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(
            &i32::try_from(num_bytes)
                .map_err(|_| LercError::Overflow("LERC1 num_bytes i32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(&max_val.to_le_bytes());
        Ok(())
    }
}

impl Lerc2Header {
    /// Minimum header size for a LERC2 version.
    #[must_use]
    pub const fn header_len(version: CodecVersion) -> usize {
        match version {
            CodecVersion::Lerc2V2 => 62,
            CodecVersion::Lerc2V3 => 66,
            CodecVersion::Lerc2V4 | CodecVersion::Lerc2V5 => 70,
            CodecVersion::Lerc2V6 => 94,
            CodecVersion::Lerc1 => 0,
        }
    }

    /// Parse a single-band LERC2 header from `blob`, optionally verifying Fletcher-32 checksum.
    pub fn parse(blob: &[u8], verify_checksum: bool) -> Result<Self> {
        if blob.len() < 10 {
            return Err(LercError::Truncated("LERC2 header shorter than 10 bytes"));
        }
        if &blob[..6] != LERC2_MAGIC {
            return Err(LercError::InvalidHeader("missing Lerc2 magic"));
        }
        let ver_raw = le_i32(blob, 6);
        let version = CodecVersion::from_lerc2_i32(ver_raw)?;
        let min_len = Self::header_len(version);
        if blob.len() < min_len {
            return Err(LercError::Truncated("LERC2 header truncated"));
        }

        let mut pos = 10usize;
        let checksum = if version >= CodecVersion::Lerc2V3 {
            let c = le_u32(blob, pos);
            pos += 4;
            c
        } else {
            0
        };

        let n_rows = pos_usize(le_i32(blob, pos), "invalid LERC2 n_rows")?;
        pos += 4;
        let n_cols = pos_usize(le_i32(blob, pos), "invalid LERC2 n_cols")?;
        pos += 4;
        let n_depth = if version >= CodecVersion::Lerc2V4 {
            let d = pos_usize(le_i32(blob, pos), "invalid LERC2 n_depth")?;
            pos += 4;
            d
        } else {
            1
        };
        let num_valid_pixel = non_neg_usize(le_i32(blob, pos), "negative num_valid_pixel")?;
        pos += 4;
        let n_pixels = n_rows
            .checked_mul(n_cols)
            .ok_or(LercError::Overflow("LERC2 n_rows * n_cols"))?;
        if num_valid_pixel > n_pixels {
            return Err(LercError::InvalidHeader("num_valid_pixel exceeds n_pixels"));
        }
        let micro_block_size = pos_usize(le_i32(blob, pos), "invalid LERC2 micro_block_size")?;
        if micro_block_size > 256 {
            return Err(LercError::InvalidHeader(
                "invalid LERC2 micro_block_size > 256",
            ));
        }
        pos += 4;
        let blob_size = pos_usize(le_i32(blob, pos), "invalid LERC2 blob_size")?;
        pos += 4;
        if blob_size < min_len || blob_size > blob.len() {
            return Err(LercError::Truncated("LERC2 blob_size out of range"));
        }

        let dt_raw = le_i32(blob, pos);
        pos += 4;
        let dt_u32 = u32::try_from(dt_raw)
            .map_err(|_| LercError::InvalidHeader("negative LERC2 dataType"))?;
        let data_type = DataType::from_u32(dt_u32)?;

        let (n_remaining_bands, uses_no_data, is_int) = if version >= CodecVersion::Lerc2V6 {
            // Bytes [42..46] store nRemainingBands, [46] is usesNoData, [47] is isInt, [48..50] reserved.
            let rem = non_neg_usize(le_i32(blob, pos), "negative LERC2 n_remaining_bands")?;
            let uses_nd = blob[pos + 4] != 0;
            let int_flag = blob[pos + 5] != 0;
            pos += 8;
            (rem, uses_nd, int_flag)
        } else {
            (0, false, false)
        };

        let max_z_error = le_f64(blob, pos);
        pos += 8;
        if !max_z_error.is_finite() || max_z_error < 0.0 || !(2.0 * max_z_error).is_finite() {
            return Err(LercError::InvalidHeader("invalid LERC2 maxZError"));
        }
        let z_min = le_f64(blob, pos);
        pos += 8;
        let z_max = le_f64(blob, pos);
        pos += 8;
        if num_valid_pixel > 0 && (z_min.is_nan() || z_max.is_nan() || z_min > z_max) {
            return Err(LercError::InvalidHeader("invalid LERC2 z_min/z_max range"));
        }

        let (no_data_val, no_data_val_orig) = if version >= CodecVersion::Lerc2V6 {
            let nd = le_f64(blob, pos);
            let ndo = le_f64(blob, pos + 8);
            pos += 16;
            (nd, ndo)
        } else {
            (0.0, 0.0)
        };

        let num_bytes_mask = non_neg_usize(le_i32(blob, pos), "negative num_bytes_mask")?;
        pos += 4;
        let mask_end = pos
            .checked_add(num_bytes_mask)
            .ok_or(LercError::Overflow("LERC2 mask_offset + num_bytes_mask"))?;
        if mask_end > blob_size {
            return Err(LercError::Truncated("LERC2 mask truncated"));
        }

        if verify_checksum && version >= CodecVersion::Lerc2V3 {
            let actual = fletcher32(&blob[14..blob_size]);
            if actual != checksum {
                return Err(LercError::ChecksumMismatch {
                    expected: checksum,
                    actual,
                });
            }
        }

        Ok(Self {
            version,
            checksum,
            n_rows,
            n_cols,
            n_depth,
            num_valid_pixel,
            micro_block_size,
            blob_size,
            data_type,
            n_remaining_bands,
            uses_no_data,
            is_int,
            max_z_error,
            z_min,
            z_max,
            no_data_val,
            no_data_val_orig,
            num_bytes_mask,
            mask_offset: pos,
        })
    }

    /// Write this header into `out` (with `blob_size` and `checksum` patched later by [`Self::patch_size_and_checksum`]).
    pub fn write(&self, out: &mut Vec<u8>) -> Result<()> {
        out.extend_from_slice(LERC2_MAGIC);
        out.extend_from_slice(&(self.version as i32).to_le_bytes());
        if self.version >= CodecVersion::Lerc2V3 {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&checked_i32(self.n_rows, "n_rows")?.to_le_bytes());
        out.extend_from_slice(&checked_i32(self.n_cols, "n_cols")?.to_le_bytes());
        if self.version >= CodecVersion::Lerc2V4 {
            out.extend_from_slice(&checked_i32(self.n_depth, "n_depth")?.to_le_bytes());
        }
        out.extend_from_slice(&checked_i32(self.num_valid_pixel, "num_valid_pixel")?.to_le_bytes());
        out.extend_from_slice(
            &checked_i32(self.micro_block_size, "micro_block_size")?.to_le_bytes(),
        );
        out.extend_from_slice(&0i32.to_le_bytes()); // blob_size patched at end
        out.extend_from_slice(&(self.data_type as i32).to_le_bytes());
        if self.version >= CodecVersion::Lerc2V6 {
            let rem_bytes = checked_i32(self.n_remaining_bands, "n_remaining_bands")?.to_le_bytes();
            out.extend_from_slice(&[
                rem_bytes[0],
                rem_bytes[1],
                rem_bytes[2],
                rem_bytes[3],
                u8::from(self.uses_no_data),
                u8::from(self.is_int),
                0,
                0,
            ]);
        }
        out.extend_from_slice(&self.max_z_error.to_le_bytes());
        out.extend_from_slice(&self.z_min.to_le_bytes());
        out.extend_from_slice(&self.z_max.to_le_bytes());
        if self.version >= CodecVersion::Lerc2V6 {
            out.extend_from_slice(&self.no_data_val.to_le_bytes());
            out.extend_from_slice(&self.no_data_val_orig.to_le_bytes());
        }
        out.extend_from_slice(&checked_i32(self.num_bytes_mask, "num_bytes_mask")?.to_le_bytes());
        Ok(())
    }

    /// Patch `blob_size` and (for v3+) Fletcher-32 `checksum` in a completed single-band buffer `buf`.
    pub fn patch_size_and_checksum(version: CodecVersion, buf: &mut [u8]) -> Result<()> {
        if version == CodecVersion::Lerc1 {
            return Err(LercError::WrongParam("not LERC2"));
        }
        if buf.len() < Self::header_len(version) {
            return Err(LercError::Truncated("LERC2 buffer shorter than header"));
        }
        let Ok(len_i32) = i32::try_from(buf.len()) else {
            return Err(LercError::Overflow("blob_size i32"));
        };
        let blob_size_off = match version {
            CodecVersion::Lerc2V2 => 26,
            CodecVersion::Lerc2V3 => 30,
            CodecVersion::Lerc2V4 | CodecVersion::Lerc2V5 | CodecVersion::Lerc2V6 => 34,
            CodecVersion::Lerc1 => return Err(LercError::WrongParam("not LERC2")),
        };
        buf[blob_size_off..blob_size_off + 4].copy_from_slice(&len_i32.to_le_bytes());
        if version >= CodecVersion::Lerc2V3 {
            let csum = fletcher32(&buf[14..]);
            buf[10..14].copy_from_slice(&csum.to_le_bytes());
        }
        Ok(())
    }
}

/// Inspect a LERC1 or (single/multi-band) LERC2 blob without decoding all raster pixels,
/// enforcing `max_alloc_bytes` on any temporary LERC1 inspection allocations.
pub fn parse_blob_info_with_limit(blob: &[u8], max_alloc_bytes: usize) -> Result<BlobInfo> {
    if blob.len() >= LERC1_MAGIC.len() && &blob[..10] == LERC1_MAGIC {
        return lerc1::inspect_blob(blob, max_alloc_bytes);
    }
    if blob.len() < LERC2_MAGIC.len() || &blob[..6] != LERC2_MAGIC {
        return Err(LercError::InvalidHeader(
            "unrecognized LERC magic (expected CntZImage or Lerc2)",
        ));
    }

    let first = Lerc2Header::parse(blob, true)?;
    let n_pixels = first
        .n_rows
        .checked_mul(first.n_cols)
        .ok_or(LercError::Overflow("n_rows * n_cols"))?;
    let mut offset = first.blob_size;
    let mut n_bands = 1usize;
    let mut z_min = first.z_min;
    let mut z_max = first.z_max;
    let mut max_z_err = first.max_z_error;
    let mut any_uses_no_data = first.uses_no_data;
    let mut all_bands_share_band0_mask = true;
    let mut any_invalid = first.num_valid_pixel < n_pixels;

    while offset < blob.len() {
        let rest = &blob[offset..];
        if rest.len() < LERC2_MAGIC.len() || &rest[..6] != LERC2_MAGIC {
            // Mirror `libLerc`: trailing bytes beyond valid band headers are ignored.
            break;
        }
        let hdr = Lerc2Header::parse(rest, true)?;
        if hdr.n_rows != first.n_rows
            || hdr.n_cols != first.n_cols
            || hdr.n_depth != first.n_depth
            || hdr.data_type != first.data_type
        {
            return Err(LercError::InvalidHeader(
                "concatenated LERC2 band dimensions or data type mismatch",
            ));
        }
        if hdr.num_bytes_mask != 0 || hdr.num_valid_pixel != first.num_valid_pixel {
            all_bands_share_band0_mask = false;
        }
        if hdr.num_valid_pixel < n_pixels {
            any_invalid = true;
        }
        z_min = z_min.min(hdr.z_min);
        z_max = z_max.max(hdr.z_max);
        max_z_err = max_z_err.max(hdr.max_z_error);
        if hdr.uses_no_data {
            any_uses_no_data = true;
        }
        offset = offset
            .checked_add(hdr.blob_size)
            .ok_or(LercError::Overflow("total LERC2 blob size"))?;
        n_bands += 1;
    }

    if any_uses_no_data {
        z_min = -1.0;
        z_max = -1.0;
    } else if !z_min.is_finite() || !z_max.is_finite() {
        z_min = 0.0;
        z_max = 0.0;
    }

    let n_masks = if !any_invalid {
        0
    } else if n_bands == 1 || all_bands_share_band0_mask {
        1
    } else {
        n_bands
    };

    Ok(BlobInfo {
        version: first.version.as_u32(),
        data_type: first.data_type,
        n_depth: first.n_depth,
        n_cols: first.n_cols,
        n_rows: first.n_rows,
        n_bands,
        n_valid_pixels: first.num_valid_pixel,
        blob_size: offset,
        n_masks,
        n_uses_no_data_value: if any_uses_no_data { n_bands } else { 0 },
        z_min,
        z_max,
        max_z_error_used: max_z_err,
    })
}

/// Inspect a LERC1 or (single/multi-band) LERC2 blob without decoding all raster pixels.
pub fn parse_blob_info(blob: &[u8]) -> Result<BlobInfo> {
    parse_blob_info_with_limit(blob, DEFAULT_MAX_ALLOC_BYTES)
}

#[inline]
fn sample_bytes_as_f64(b: &[u8], dt: DataType) -> f64 {
    match dt {
        DataType::Char => f64::from(i8::from_le_bytes([b[0]])),
        DataType::Byte => f64::from(b[0]),
        DataType::Short => f64::from(i16::from_le_bytes([b[0], b[1]])),
        DataType::UShort => f64::from(u16::from_le_bytes([b[0], b[1]])),
        DataType::Int => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DataType::UInt => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DataType::Float => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DataType::Double => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

fn validate_data_range_band(
    band_slice: &[u8],
    band_idx: usize,
    n_depth: usize,
    prev_valid: &mut usize,
    ranges_bytes: usize,
    max_alloc_bytes: usize,
) -> Result<usize> {
    let hdr = Lerc2Header::parse(band_slice, false)?;
    let n_px = hdr.n_rows * hdr.n_cols;
    let n_valid = if band_idx > 0
        && hdr.num_bytes_mask == 0
        && hdr.num_valid_pixel > 0
        && hdr.num_valid_pixel < n_px
    {
        if hdr.num_valid_pixel != *prev_valid {
            return Err(LercError::InvalidHeader(
                "shared-mask band num_valid_pixel disagrees with preceding band",
            ));
        }
        *prev_valid
    } else {
        hdr.num_valid_pixel
    };
    *prev_valid = hdr.num_valid_pixel;

    if hdr.num_bytes_mask > 0 {
        let packed_len = n_px.div_ceil(8);
        let mask_limit = max_alloc_bytes - ranges_bytes;
        if packed_len > mask_limit {
            return Err(LercError::AllocationLimit {
                requested: ranges_bytes.saturating_add(packed_len),
                limit: max_alloc_bytes,
            });
        }
        let _packed = rle_decode_bytes(
            &band_slice[hdr.mask_offset..hdr.mask_offset + hdr.num_bytes_mask],
            packed_len,
            mask_limit,
        )?;
    }

    if n_valid > 0 && hdr.version >= CodecVersion::Lerc2V4 && !same_f64(hdr.z_min, hdr.z_max) {
        let dt_sz = hdr.data_type.byte_size();
        let depth_arr_bytes = n_depth.saturating_mul(dt_sz);
        let zmin_off = hdr.mask_offset + hdr.num_bytes_mask;
        let zmax_off = zmin_off.saturating_add(depth_arr_bytes);
        let zmax_end = zmax_off.saturating_add(depth_arr_bytes);
        if zmax_end > hdr.blob_size {
            return Err(LercError::Truncated("per-depth zMin/zMax truncated"));
        }
        for d in 0..n_depth {
            let mn = sample_bytes_as_f64(&band_slice[zmin_off + d * dt_sz..], hdr.data_type);
            let mx = sample_bytes_as_f64(&band_slice[zmax_off + d * dt_sz..], hdr.data_type);
            if mn.is_nan() || mx.is_nan() || mn > mx {
                return Err(LercError::InvalidHeader(
                    "invalid per-depth zMin/zMax range",
                ));
            }
        }
    }

    Ok(hdr.blob_size)
}

/// Extract per-depth, per-band `[min, max]` ranges without decoding full pixel arrays,
/// enforcing `max_alloc_bytes` across `mins`, `maxs`, and any packed RLE mask buffer.
pub fn get_data_ranges_with_limit(
    blob: &[u8],
    n_depth: usize,
    n_bands: usize,
    max_alloc_bytes: usize,
) -> Result<DataRanges> {
    if n_depth == 0 || n_bands == 0 {
        return Err(LercError::WrongParam("n_depth and n_bands must be >= 1"));
    }
    let total = n_depth
        .checked_mul(n_bands)
        .ok_or(LercError::Overflow("n_depth * n_bands"))?;
    let ranges_bytes = checked_alloc_bytes(total, 16, max_alloc_bytes)?;

    let info = parse_blob_info_with_limit(blob, max_alloc_bytes.saturating_sub(ranges_bytes))?;
    if info.n_depth != n_depth || info.n_bands != n_bands {
        return Err(LercError::WrongParam(
            "n_depth or n_bands does not match LERC blob header",
        ));
    }
    if info.n_uses_no_data_value > 0 {
        return Err(LercError::HasNoData);
    }

    if info.version == 0 {
        let mut mins = Vec::new();
        let mut maxs = Vec::new();
        reserve_exact_or_limit(&mut mins, 1, ranges_bytes, max_alloc_bytes)?;
        reserve_exact_or_limit(&mut maxs, 1, ranges_bytes, max_alloc_bytes)?;
        mins.push(info.z_min);
        maxs.push(info.z_max);
        return Ok(DataRanges { mins, maxs });
    }

    let mut val_off = 0usize;
    let mut val_prev_valid = 0usize;
    for band_idx in 0..n_bands {
        val_off += validate_data_range_band(
            &blob[val_off..],
            band_idx,
            n_depth,
            &mut val_prev_valid,
            ranges_bytes,
            max_alloc_bytes,
        )?;
    }

    let mut mins = Vec::new();
    let mut maxs = Vec::new();
    reserve_exact_or_limit(&mut mins, total, ranges_bytes, max_alloc_bytes)?;
    reserve_exact_or_limit(&mut maxs, total, ranges_bytes, max_alloc_bytes)?;
    let mut off = 0usize;
    let mut prev_valid = 0usize;

    for band_idx in 0..n_bands {
        let band_slice = &blob[off..];
        let hdr = Lerc2Header::parse(band_slice, false)?;
        let n_px = hdr.n_rows * hdr.n_cols;
        let n_valid = if band_idx > 0
            && hdr.num_bytes_mask == 0
            && hdr.num_valid_pixel > 0
            && hdr.num_valid_pixel < n_px
        {
            prev_valid
        } else {
            hdr.num_valid_pixel
        };
        prev_valid = hdr.num_valid_pixel;

        if n_valid == 0 {
            mins.resize(mins.len() + n_depth, 0.0);
            maxs.resize(maxs.len() + n_depth, 0.0);
        } else if hdr.version < CodecVersion::Lerc2V4 || same_f64(hdr.z_min, hdr.z_max) {
            mins.resize(mins.len() + n_depth, hdr.z_min);
            maxs.resize(maxs.len() + n_depth, hdr.z_max);
        } else {
            let dt_sz = hdr.data_type.byte_size();
            let zmin_off = hdr.mask_offset + hdr.num_bytes_mask;
            let zmax_off = zmin_off + n_depth * dt_sz;
            for d in 0..n_depth {
                let mn = sample_bytes_as_f64(&band_slice[zmin_off + d * dt_sz..], hdr.data_type);
                let mx = sample_bytes_as_f64(&band_slice[zmax_off + d * dt_sz..], hdr.data_type);
                mins.push(mn);
                maxs.push(mx);
            }
        }
        off += hdr.blob_size;
    }

    Ok(DataRanges { mins, maxs })
}

/// Extract per-depth, per-band `[min, max]` ranges without decoding full pixel arrays.
pub fn get_data_ranges(blob: &[u8], n_depth: usize, n_bands: usize) -> Result<DataRanges> {
    get_data_ranges_with_limit(blob, n_depth, n_bands, DEFAULT_MAX_ALLOC_BYTES)
}
