// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types, C-compatible status codes, and checked dimension/allocation helpers.

use core::fmt;

/// Default maximum memory allocation allowed for a single decoded raster or buffer (`512 MiB`).
pub const DEFAULT_MAX_ALLOC_BYTES: usize = 512 * 1024 * 1024;

/// Convenient [`Result`](core::result::Result) alias for `lerc-rs`.
pub type Result<T> = core::result::Result<T, LercError>;

/// C-compatible status codes matching `LercNS::ErrCode` in `Lerc_types.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ErrCode {
    /// Operation succeeded.
    Ok = 0,
    /// Generic decoding, encoding, or stream corruption failure.
    Failed = 1,
    /// Invalid caller-supplied dimension, type, version, or mask parameter.
    WrongParam = 2,
    /// Destination output buffer was too small.
    BufferTooSmall = 3,
    /// Unexpected `NaN` value encountered without a valid mask or 4D `noData` mapping.
    NaN = 4,
    /// Blob uses 4D mixed `noData` values and requires a 4D decode API.
    HasNoData = 5,
}

/// Errors returned by LERC encoding, decoding, and inspection operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LercError {
    /// Caller supplied an invalid parameter (dimension, data type, mask count, version, etc.).
    WrongParam(&'static str),
    /// Caller-provided output slice lacked sufficient capacity.
    BufferTooSmall {
        /// Required byte capacity.
        needed: usize,
        /// Available byte capacity.
        available: usize,
    },
    /// Encountered `NaN` in multi-depth mixed configuration without a `noData` value.
    NaN,
    /// Blob requires 4D `noData` handling and cannot be decoded via legacy 3D entrypoints.
    HasNoData,
    /// Input blob ended unexpectedly before completing headers or payload sections.
    Truncated(&'static str),
    /// Input magic signature or header metadata is invalid.
    InvalidHeader(&'static str),
    /// Header Fletcher-32 checksum did not match the blob payload.
    ChecksumMismatch {
        /// Checksum recorded in the LERC2 header.
        expected: u32,
        /// Fletcher-32 checksum computed over the payload.
        actual: u32,
    },
    /// Stream declares an unsupported LERC format version.
    UnsupportedVersion(i32),
    /// Dimension or byte-count calculation overflowed `usize`.
    Overflow(&'static str),
    /// Requested allocation exceeds the configured `DoS` safety limit.
    AllocationLimit {
        /// Requested byte count.
        requested: usize,
        /// Configured upper cap in bytes.
        limit: usize,
    },
    /// Bitstream, Huffman table, RLE stream, or tile payload is structurally malformed.
    CorruptData(&'static str),
    /// Underlying DEFLATE or Zstandard additional compression/decompression failed.
    Compression(&'static str),
}

impl LercError {
    /// Map this error to the corresponding `LercNS::ErrCode`.
    #[must_use]
    pub const fn err_code(&self) -> ErrCode {
        match self {
            Self::WrongParam(_) | Self::Overflow(_) => ErrCode::WrongParam,
            Self::BufferTooSmall { .. } => ErrCode::BufferTooSmall,
            Self::NaN => ErrCode::NaN,
            Self::HasNoData => ErrCode::HasNoData,
            Self::Truncated(_)
            | Self::InvalidHeader(_)
            | Self::ChecksumMismatch { .. }
            | Self::UnsupportedVersion(_)
            | Self::AllocationLimit { .. }
            | Self::CorruptData(_)
            | Self::Compression(_) => ErrCode::Failed,
        }
    }
}

impl fmt::Display for LercError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongParam(msg) => write!(f, "invalid LERC parameter: {msg}"),
            Self::BufferTooSmall { needed, available } => {
                write!(
                    f,
                    "output buffer too small: needed {needed} bytes, got {available}"
                )
            }
            Self::NaN => write!(f, "unexpected NaN in mixed-depth LERC input without noData"),
            Self::HasNoData => write!(f, "LERC blob uses 4D noData values; use *_4d APIs"),
            Self::Truncated(msg) => write!(f, "truncated LERC stream: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid LERC header: {msg}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "LERC checksum mismatch: expected 0x{expected:08x}, computed 0x{actual:08x}"
            ),
            Self::UnsupportedVersion(v) => write!(f, "unsupported LERC codec version: {v}"),
            Self::Overflow(msg) => write!(f, "integer overflow in LERC dimension math: {msg}"),
            Self::AllocationLimit { requested, limit } => write!(
                f,
                "requested allocation ({requested} bytes) exceeds limit ({limit} bytes)"
            ),
            Self::CorruptData(msg) => write!(f, "corrupt LERC payload: {msg}"),
            Self::Compression(msg) => write!(f, "LERC additional compression failure: {msg}"),
        }
    }
}

impl std::error::Error for LercError {}

/// Compute `n_depth * n_cols * n_rows * n_bands` with overflow checking and non-zero validation.
pub fn checked_total_values(
    n_depth: usize,
    n_cols: usize,
    n_rows: usize,
    n_bands: usize,
) -> Result<usize> {
    if n_depth == 0 || n_cols == 0 || n_rows == 0 || n_bands == 0 {
        return Err(LercError::WrongParam(
            "n_depth, n_cols, n_rows, and n_bands must all be >= 1",
        ));
    }
    let pixels = n_cols
        .checked_mul(n_rows)
        .ok_or(LercError::Overflow("n_cols * n_rows"))?;
    let per_band = n_depth
        .checked_mul(pixels)
        .ok_or(LercError::Overflow("n_depth * n_cols * n_rows"))?;
    per_band
        .checked_mul(n_bands)
        .ok_or(LercError::Overflow("n_depth * n_cols * n_rows * n_bands"))
}

/// Validate `elem_count * elem_size` against overflow and `max_alloc_bytes`.
pub fn checked_alloc_bytes(
    elem_count: usize,
    elem_size: usize,
    max_alloc_bytes: usize,
) -> Result<usize> {
    let bytes = elem_count
        .checked_mul(elem_size)
        .ok_or(LercError::Overflow("allocation byte size"))?;
    if bytes > max_alloc_bytes {
        return Err(LercError::AllocationLimit {
            requested: bytes,
            limit: max_alloc_bytes,
        });
    }
    Ok(bytes)
}

/// Reserve capacity for `extra` additional elements on `buf` or return [`LercError::AllocationLimit`].
#[inline]
pub(crate) fn reserve_exact_or_limit<T>(
    buf: &mut Vec<T>,
    extra: usize,
    requested: usize,
    limit: usize,
) -> Result<()> {
    if buf.try_reserve_exact(extra).is_err() {
        return Err(LercError::AllocationLimit { requested, limit });
    }
    Ok(())
}
