// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! TIFF `COMPRESSION_LERC` (`34887`) additional compression chaining (`None`, `Deflate`, `Zstd`).

use crate::error::{
    DEFAULT_MAX_ALLOC_BYTES, LercError, Result, checked_alloc_bytes, checked_total_values,
};
use crate::header::CodecVersion;
use crate::lerc2::{
    LercSample, decode, decode_4d, decode_to_f64, decode_to_f64_4d, encode, encode_4d,
};

/// TIFF `Compression` tag value for LERC (`COMPRESSION_LERC = 34887`).
pub const COMPRESSION_LERC: u16 = 34887;

/// TIFF tag ID storing serialized `[lerc_version, add_compression]` parameters (`TIFFTAG_LERC_PARAMETERS`).
pub const TIFFTAG_LERC_PARAMETERS: u16 = 50674;

/// Pseudo-tag ID for TIFF LERC codec version (`TIFFTAG_LERC_VERSION`).
pub const TIFFTAG_LERC_VERSION: u32 = 65565;

/// Pseudo-tag ID for TIFF LERC additional compression (`TIFFTAG_LERC_ADD_COMPRESSION`).
pub const TIFFTAG_LERC_ADD_COMPRESSION: u32 = 65566;

/// Pseudo-tag ID for TIFF LERC `maxZError` (`TIFFTAG_LERC_MAXZERROR`).
pub const TIFFTAG_LERC_MAXZERROR: u32 = 65567;

/// TIFF `LERC_VERSION_2_4` tag parameter value (`4`).
pub const LERC_VERSION_2_4: u32 = 4;

/// Secondary compression wrapper applied after LERC encoding for `COMPRESSION_LERC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AddCompression {
    /// Raw LERC stream without secondary compression (`LERC_ADD_COMPRESSION_NONE = 0`).
    None = 0,
    /// zlib / DEFLATE wrapping via `deflate-rs` (`LERC_ADD_COMPRESSION_DEFLATE = 1`).
    Deflate = 1,
    /// Zstandard wrapping via `zstd-rs` (`LERC_ADD_COMPRESSION_ZSTD = 2`).
    Zstd = 2,
}

impl AddCompression {
    /// Convert a raw `TIFFTAG_LERC_ADD_COMPRESSION` integer value (`0..=2`).
    pub const fn from_u32(val: u32) -> Result<Self> {
        match val {
            0 => Ok(Self::None),
            1 => Ok(Self::Deflate),
            2 => Ok(Self::Zstd),
            _ => Err(LercError::WrongParam(
                "unsupported TIFF LERC add_compression value (expected 0..=2)",
            )),
        }
    }
}

/// Configuration parameters corresponding to `TIFFTAG_LERC_PARAMETERS` and LERC pseudo-tags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LercParameters {
    /// LERC format version (default [`CodecVersion::Lerc2V4`] for libtiff interop).
    pub version: CodecVersion,
    /// Secondary compression stage (`None`, `Deflate`, or `Zstd`).
    pub add_compression: AddCompression,
    /// Optional compression level (`None` uses codec default: `-1` for zlib, `3` for zstd).
    pub compression_level: Option<i32>,
    /// Maximum allowed LERC coding error (`0.0` for lossless).
    pub max_z_error: f64,
}

impl Default for LercParameters {
    fn default() -> Self {
        Self {
            version: CodecVersion::Lerc2V4,
            add_compression: AddCompression::None,
            compression_level: None,
            max_z_error: 0.0,
        }
    }
}

impl LercParameters {
    /// Construct parameters from a two-element `TIFFTAG_LERC_PARAMETERS` `[version, add_compression]`.
    pub fn from_tag_values(params: &[u32]) -> Result<Self> {
        if params.len() < 2 {
            return Err(LercError::WrongParam(
                "TIFFTAG_LERC_PARAMETERS requires at least 2 u32 entries",
            ));
        }
        let ver_i32 = i32::try_from(params[0])
            .map_err(|_| LercError::WrongParam("TIFFTAG_LERC_PARAMETERS version overflow"))?;
        let version = match ver_i32 {
            0 => CodecVersion::Lerc1,
            2 => CodecVersion::Lerc2V2,
            3 => CodecVersion::Lerc2V3,
            4 => CodecVersion::Lerc2V4,
            5 => CodecVersion::Lerc2V5,
            6 => CodecVersion::Lerc2V6,
            other => return Err(LercError::UnsupportedVersion(other)),
        };
        let add_compression = AddCompression::from_u32(params[1])?;
        Ok(Self {
            version,
            add_compression,
            compression_level: None,
            max_z_error: 0.0,
        })
    }

    /// Encode `(version, add_compression)` as the 2-element `TIFFTAG_LERC_PARAMETERS` array.
    #[must_use]
    pub const fn to_tag_values(self) -> [u32; 2] {
        [self.version.as_u32(), self.add_compression as u32]
    }
}

/// Apply optional TIFF secondary compression (`None`, zlib `Deflate`, or `Zstd`) to an encoded LERC blob.
pub fn compress_additional(
    lerc_blob: &[u8],
    add: AddCompression,
    level: Option<i32>,
) -> Result<Vec<u8>> {
    match add {
        AddCompression::None => Ok(lerc_blob.to_vec()),
        AddCompression::Deflate => deflate_rs::zlib_compress(lerc_blob, level.unwrap_or(-1))
            .map_err(|_| LercError::Compression("deflate-rs zlib compression failed")),
        AddCompression::Zstd => zstd_rs::compress(lerc_blob, level.unwrap_or(3))
            .map_err(|_| LercError::Compression("zstd-rs compression failed")),
    }
}

/// Undo TIFF secondary compression (`None`, zlib `Deflate`, or `Zstd`), bounding decompressed size.
pub fn decompress_additional(
    compressed: &[u8],
    add: AddCompression,
    max_output_bytes: usize,
) -> Result<Vec<u8>> {
    match add {
        AddCompression::None => {
            if compressed.len() > max_output_bytes {
                return Err(LercError::AllocationLimit {
                    requested: compressed.len(),
                    limit: max_output_bytes,
                });
            }
            Ok(compressed.to_vec())
        }
        AddCompression::Deflate => {
            deflate_rs::zlib_decompress_with_limit(compressed, max_output_bytes)
                .map_err(|_| LercError::Compression("deflate-rs zlib decompression failed"))
        }
        AddCompression::Zstd => zstd_rs::decompress_with_limit(compressed, max_output_bytes)
            .map_err(|_| LercError::Compression("zstd-rs decompression failed")),
    }
}

/// Compress raster data using LERC followed by optional TIFF secondary compression.
#[allow(clippy::too_many_arguments)]
pub fn compress_tiff_lerc<T: LercSample>(
    data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    params: LercParameters,
) -> Result<Vec<u8>> {
    let lerc_blob = encode(
        data,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes,
        params.max_z_error,
        params.version,
    )?;
    compress_additional(&lerc_blob, params.add_compression, params.compression_level)
}

/// Compress raster data with 4D `noData` followed by optional TIFF secondary compression.
#[allow(clippy::too_many_arguments)]
pub fn compress_tiff_lerc_4d<T: LercSample>(
    data: &[T],
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes: Option<&[u8]>,
    params: LercParameters,
    uses_no_data: &[bool],
    no_data_vals: &[f64],
) -> Result<Vec<u8>> {
    let lerc_blob = encode_4d(
        data,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes,
        params.max_z_error,
        params.version,
        uses_no_data,
        no_data_vals,
    )?;
    compress_additional(&lerc_blob, params.add_compression, params.compression_level)
}

#[allow(clippy::too_many_arguments)]
fn prevalidate_decompress_limit(
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&[u8]>,
    out_len: usize,
    elem_bytes: usize,
    nd_lens: Option<(usize, usize)>,
) -> Result<usize> {
    let total = checked_total_values(n_depth, n_cols, n_rows, n_bands)?;
    let raw_bytes = checked_alloc_bytes(total, elem_bytes, DEFAULT_MAX_ALLOC_BYTES)?;
    if n_masks != 0 && n_masks != 1 && n_masks != n_bands {
        return Err(LercError::WrongParam("n_masks must be 0, 1, or n_bands"));
    }
    if out_len != total {
        return Err(LercError::BufferTooSmall {
            needed: total,
            available: out_len,
        });
    }
    let n_pixels = n_cols * n_rows;
    let valid_bytes_out = if n_masks == 0 {
        None
    } else {
        let m_out = valid_bytes_out.ok_or(LercError::WrongParam(
            "valid_bytes_out must be Some when n_masks > 0",
        ))?;
        if m_out.len() != n_pixels * n_masks {
            return Err(LercError::WrongParam("valid_bytes_out length mismatch"));
        }
        Some(m_out)
    };
    let _ = valid_bytes_out;
    if let Some((u_len, v_len)) = nd_lens
        && (u_len != n_bands || v_len != n_bands)
    {
        return Err(LercError::WrongParam(
            "uses_no_data_out and no_data_vals_out length must equal n_bands",
        ));
    }

    let n_tiles = n_rows.div_ceil(8).saturating_mul(n_cols.div_ceil(8));
    let band_overhead = 512usize
        .saturating_add(n_pixels.saturating_mul(2))
        .saturating_add(n_tiles.saturating_mul(n_depth).saturating_mul(16));
    let max_blob = raw_bytes
        .saturating_mul(2)
        .saturating_add(n_bands.saturating_mul(band_overhead))
        .clamp(4096, DEFAULT_MAX_ALLOC_BYTES);
    Ok(max_blob)
}

/// Decompress a TIFF LERC strip/tile payload (`None`, `Deflate`, or `Zstd`) into `data_out`.
#[allow(clippy::too_many_arguments)]
pub fn decompress_tiff_lerc<T: LercSample>(
    compressed: &[u8],
    add: AddCompression,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
) -> Result<()> {
    let max_blob = prevalidate_decompress_limit(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        T::DATA_TYPE.byte_size(),
        None,
    )?;
    let raw = decompress_additional(compressed, add, max_blob)?;
    decode(
        &raw,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
    )
}

/// Decompress a TIFF LERC strip/tile payload with 4D `noData` into `data_out`.
#[allow(clippy::too_many_arguments)]
pub fn decompress_tiff_lerc_4d<T: LercSample>(
    compressed: &[u8],
    add: AddCompression,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [T],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
) -> Result<()> {
    let max_blob = prevalidate_decompress_limit(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        T::DATA_TYPE.byte_size(),
        Some((uses_no_data_out.len(), no_data_vals_out.len())),
    )?;
    let raw = decompress_additional(compressed, add, max_blob)?;
    decode_4d(
        &raw,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        uses_no_data_out,
        no_data_vals_out,
    )
}

/// Decompress a TIFF LERC strip/tile payload directly into `f64` values.
#[allow(clippy::too_many_arguments)]
pub fn decompress_tiff_lerc_to_f64(
    compressed: &[u8],
    add: AddCompression,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [f64],
) -> Result<()> {
    let max_blob = prevalidate_decompress_limit(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        core::mem::size_of::<f64>(),
        None,
    )?;
    let raw = decompress_additional(compressed, add, max_blob)?;
    decode_to_f64(
        &raw,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
    )
}

/// Decompress a TIFF LERC strip/tile payload with 4D `noData` directly into `f64` values.
#[allow(clippy::too_many_arguments)]
pub fn decompress_tiff_lerc_to_f64_4d(
    compressed: &[u8],
    add: AddCompression,
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
    n_masks: usize,
    valid_bytes_out: Option<&mut [u8]>,
    data_out: &mut [f64],
    uses_no_data_out: &mut [bool],
    no_data_vals_out: &mut [f64],
) -> Result<()> {
    let max_blob = prevalidate_decompress_limit(
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out.as_deref(),
        data_out.len(),
        core::mem::size_of::<f64>(),
        Some((uses_no_data_out.len(), no_data_vals_out.len())),
    )?;
    let raw = decompress_additional(compressed, add, max_blob)?;
    decode_to_f64_4d(
        &raw,
        n_depth,
        n_cols,
        n_rows,
        n_bands,
        n_masks,
        valid_bytes_out,
        data_out,
        uses_no_data_out,
        no_data_vals_out,
    )
}
