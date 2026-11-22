// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types for Zstandard compression and decompression.

use core::fmt;
use std::io;

/// Errors returned by Zstandard compression, decompression, and framing routines.
#[derive(Debug)]
pub enum Error {
    /// Input does not begin with a valid Zstandard or skippable frame magic number.
    BadMagic(u32),
    /// Frame header uses an unsupported legacy or reserved version.
    UnsupportedVersion,
    /// Reserved bit in frame or block header is non-zero.
    ReservedBitSet,
    /// Input ended unexpectedly before completing a frame, header, block, or bitstream.
    UnexpectedEof,
    /// Stream or bitstream violates RFC 8878 structural or entropy invariants.
    Corruption(&'static str),
    /// Frame header requests a window larger than the configured `max_window_size`.
    WindowTooLarge {
        /// Window size declared or implied by the frame header.
        window_size: u64,
        /// Configured upper bound on allowed window size.
        max_window_size: u64,
    },
    /// Decompressed content exceeds the configured `max_output_size` limit.
    OutputLimitExceeded {
        /// Observed or declared output size in bytes.
        size: u64,
        /// Configured limit in bytes.
        limit: usize,
    },
    /// Caller-supplied destination buffer is too small.
    DstTooSmall {
        /// Minimum capacity required.
        needed: usize,
        /// Available capacity provided.
        available: usize,
    },
    /// Frame XXH64 content checksum does not match decompressed bytes.
    ChecksumMismatch {
        /// Expected 32-bit checksum stored in frame trailer.
        expected: u32,
        /// Computed low 32 bits of XXH64 over decompressed output.
        actual: u32,
    },
    /// Frame requires a dictionary ID that was not provided.
    DictionaryRequired(u32),
    /// Provided dictionary ID does not match the frame header dictionary ID.
    DictionaryMismatch {
        /// Dictionary ID declared in the frame header.
        expected: u32,
        /// Dictionary ID of the supplied dictionary (0 if raw-content).
        actual: u32,
    },
    /// Formatted dictionary header or entropy tables are malformed.
    DictionaryCorrupted(&'static str),
    /// Input size exceeds the maximum representable Zstandard input size.
    InputTooLarge,
    /// Underlying I/O error from a streaming reader or writer.
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic(magic) => write!(f, "invalid zstd frame magic: 0x{magic:08x}"),
            Self::UnsupportedVersion => write!(f, "unsupported zstd frame version"),
            Self::ReservedBitSet => write!(f, "reserved bit set in zstd header"),
            Self::UnexpectedEof => write!(f, "unexpected end of zstd input"),
            Self::Corruption(msg) => write!(f, "corrupt zstd stream: {msg}"),
            Self::WindowTooLarge {
                window_size,
                max_window_size,
            } => write!(
                f,
                "zstd window size {window_size} exceeds limit {max_window_size}"
            ),
            Self::OutputLimitExceeded { size, limit } => {
                write!(f, "zstd output size {size} exceeds limit {limit}")
            }
            Self::DstTooSmall { needed, available } => {
                write!(
                    f,
                    "destination buffer too small: need {needed} bytes, have {available}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "zstd checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::DictionaryRequired(id) => {
                write!(f, "zstd frame requires dictionary ID 0x{id:08x}")
            }
            Self::DictionaryMismatch { expected, actual } => write!(
                f,
                "zstd dictionary ID mismatch: frame expects 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::DictionaryCorrupted(msg) => write!(f, "corrupt zstd dictionary: {msg}"),
            Self::InputTooLarge => write!(f, "input size exceeds zstd maximum"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<Error> for io::Error {
    fn from(err: Error) -> Self {
        match err {
            Error::Io(io_err) => io_err,
            Error::UnexpectedEof => Self::new(io::ErrorKind::UnexpectedEof, err),
            other => Self::new(io::ErrorKind::InvalidData, other),
        }
    }
}
