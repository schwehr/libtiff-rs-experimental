// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Canonical error and result types for `libtiff-core`.

use core::fmt;

/// Errors produced across `libtiff-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum TiffError {
    /// Underlying stream read/write/seek failure.
    Io(String),
    /// Invalid or truncated file header.
    InvalidHeader(&'static str),
    /// Unrecognized 2-byte byte-order magic.
    InvalidMagic(u16),
    /// Unsupported TIFF version field (not `42` or `43`).
    UnsupportedVersion(u16),
    /// Missing or invalid TIFF tag value/state.
    InvalidTag(u16),
    /// Invalid or unsupported TIFF data type ID.
    InvalidDataType(u16),
    /// Malformed or truncated IFD structure.
    CorruptIfd(String),
    /// Cyclic IFD or `SubIFD` chain detected at the given file offset.
    CycleDetected(u64),
    /// Checked integer arithmetic overflow.
    Overflow(&'static str),
    /// Memory budget limit exceeded (`OpenOptions`).
    AllocationLimitExceeded {
        /// Bytes requested.
        requested: u64,
        /// Configured limit in bytes.
        limit: u64,
    },
    /// Decompressed ratio exceeded `max_compression_ratio`.
    CompressionBomb {
        /// Observed output/input byte ratio.
        actual_ratio: f64,
        /// Configured maximum allowed ratio.
        max_ratio: f64,
    },
    /// Unregistered or decode-only compression scheme invoked incompatibly.
    UnsupportedCodec(u16),
    /// Codec encode/decode failure.
    CodecError(String),
    /// Invalid image, strip, or tile dimensions.
    InvalidDimensions(String),
    /// Strip/tile index or offset out of valid bounds.
    OutOfBounds(String),
    /// Attempted mutation on a read-only handle.
    ReadOnly,
    /// Invalid caller parameter or state transition.
    InvalidParameter(String),
}

impl fmt::Display for TiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid TIFF header: {msg}"),
            Self::InvalidMagic(magic) => write!(f, "invalid byte-order magic 0x{magic:04x}"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported TIFF version {ver}"),
            Self::InvalidTag(tag) => write!(f, "invalid or incompatible tag {tag}"),
            Self::InvalidDataType(dt) => write!(f, "invalid TIFF data type {dt}"),
            Self::CorruptIfd(msg) => write!(f, "corrupt IFD: {msg}"),
            Self::CycleDetected(off) => write!(f, "cyclic IFD pointer at offset {off}"),
            Self::Overflow(ctx) => write!(f, "integer overflow in {ctx}"),
            Self::AllocationLimitExceeded { requested, limit } => {
                write!(
                    f,
                    "allocation limit exceeded: requested {requested} > limit {limit}"
                )
            }
            Self::CompressionBomb {
                actual_ratio,
                max_ratio,
            } => write!(
                f,
                "compression ratio {actual_ratio:.2}x exceeds max_compression_ratio {max_ratio:.2}x"
            ),
            Self::UnsupportedCodec(id) => write!(f, "unsupported codec scheme {id}"),
            Self::CodecError(msg) => write!(f, "codec error: {msg}"),
            Self::InvalidDimensions(msg) => write!(f, "invalid dimensions: {msg}"),
            Self::OutOfBounds(msg) => write!(f, "out of bounds: {msg}"),
            Self::ReadOnly => f.write_str("TIFF handle is read-only"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
        }
    }
}

impl std::error::Error for TiffError {}

/// Canonical result type for `libtiff-core`.
pub type Result<T> = core::result::Result<T, TiffError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_covers_all_tiff_error_variants() {
        let errs = [
            TiffError::Io("disk".into()),
            TiffError::InvalidHeader("bad"),
            TiffError::InvalidMagic(1),
            TiffError::UnsupportedVersion(44),
            TiffError::InvalidTag(256),
            TiffError::InvalidDataType(99),
            TiffError::CorruptIfd("bad".into()),
            TiffError::CycleDetected(8),
            TiffError::Overflow("mul"),
            TiffError::AllocationLimitExceeded {
                requested: 10,
                limit: 5,
            },
            TiffError::CompressionBomb {
                actual_ratio: 500.0,
                max_ratio: 100.0,
            },
            TiffError::UnsupportedCodec(999),
            TiffError::CodecError("corrupt".into()),
            TiffError::InvalidDimensions("0x0".into()),
            TiffError::OutOfBounds("tile".into()),
            TiffError::ReadOnly,
            TiffError::InvalidParameter("null".into()),
        ];
        for e in errs {
            assert!(!e.to_string().is_empty());
        }
    }
}
