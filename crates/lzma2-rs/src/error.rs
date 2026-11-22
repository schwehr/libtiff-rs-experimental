// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types and streaming control enums for `lzma2-rs`.

use core::fmt;

/// Result type returned by `lzma2-rs` operations.
pub type Result<T> = core::result::Result<T, LzmaError>;

/// Errors produced when encoding or decoding XZ, LZMA2, or LZMA1 streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LzmaError {
    /// Input does not begin with the XZ stream header magic bytes (`\xFD7zXZ\x00`).
    InvalidMagic,
    /// Invalid or reserved bits in XZ Stream Header, Stream Footer, or Block Header.
    InvalidStreamFlags,
    /// Integrity check ID is not supported by this decoder/encoder.
    UnsupportedCheck(u8),
    /// Filter ID or filter property configuration is unsupported.
    UnsupportedFilter(u64),
    /// Header, index, footer, or block data integrity checksum failed.
    ChecksumMismatch,
    /// Stream syntax, VLI encoding, padding, size record, or LZMA bitstream is corrupt.
    CorruptData(&'static str),
    /// Input ended before the stream or chunk was complete.
    UnexpectedEof,
    /// Caller supplied invalid encoder or decoder options.
    InvalidOptions(&'static str),
    /// Dictionary size in stream exceeds the configured `max_dict_size` safety cap.
    DictLimitExceeded {
        /// Dictionary size requested by the stream.
        requested: u32,
        /// Configured maximum allowed dictionary size.
        max: u32,
    },
    /// Decompressed output exceeds the configured `max_output_size` safety cap.
    OutputLimitExceeded {
        /// Configured maximum allowed decompressed output size in bytes.
        max: usize,
    },
}

impl fmt::Display for LzmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid XZ stream magic bytes"),
            Self::InvalidStreamFlags => f.write_str("invalid or reserved XZ stream/block flags"),
            Self::UnsupportedCheck(id) => write!(f, "unsupported XZ check ID: {id:#04x}"),
            Self::UnsupportedFilter(id) => write!(f, "unsupported XZ filter ID: {id:#x}"),
            Self::ChecksumMismatch => f.write_str("XZ checksum verification failed"),
            Self::CorruptData(msg) => write!(f, "corrupt XZ/LZMA2 data: {msg}"),
            Self::UnexpectedEof => f.write_str("unexpected end of compressed stream"),
            Self::InvalidOptions(msg) => write!(f, "invalid LZMA/XZ options: {msg}"),
            Self::DictLimitExceeded { requested, max } => write!(
                f,
                "dictionary size {requested} bytes exceeds limit of {max} bytes"
            ),
            Self::OutputLimitExceeded { max } => {
                write!(f, "decompressed output exceeds limit of {max} bytes")
            }
        }
    }
}

impl std::error::Error for LzmaError {}

/// Streaming flush/finish action passed to incremental encoders and decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamAction {
    /// Continue processing input and emitting output as available.
    Run,
    /// Flush pending uncompressed bytes into valid LZMA2 chunks without closing the block/stream.
    SyncFlush,
    /// Finish the current XZ block (encoding only) so subsequent data starts a new block.
    FullFlush,
    /// Finish the stream, writing end-of-stream markers, index, and footer (or assert EOF on decode).
    Finish,
}

/// Completion state returned by an incremental encode or decode call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStatus {
    /// More input or output buffer space is needed to finish the requested action/stream.
    Continue,
    /// The requested flush completed or the stream reached its end cleanly.
    StreamEnd,
}

/// Progress returned by an incremental encode or decode call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepResult {
    /// Number of bytes consumed from the input slice.
    pub consumed: usize,
    /// Number of bytes written to the output slice.
    pub produced: usize,
    /// Whether the stream/flush has completed or requires further calls.
    pub status: StreamStatus,
}
