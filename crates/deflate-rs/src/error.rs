// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types, compression levels, strategies, and streaming status codes.

use core::fmt;

/// Default compression level (`-1`, equivalent to level `6` in `zlib`).
pub const Z_DEFAULT_COMPRESSION: i32 = -1;
/// No compression (`0`, stored blocks only).
pub const Z_NO_COMPRESSION: i32 = 0;
/// Fastest compression (`1`).
pub const Z_BEST_SPEED: i32 = 1;
/// Best compression in streaming `zlib` mode (`9`).
pub const Z_BEST_COMPRESSION: i32 = 9;

/// Default maximum decoded output cap (`256 MiB`) for `Vec`-allocating one-shot helpers.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024 * 1024;

/// Convenient [`Result`](core::result::Result) alias for `deflate-rs`.
pub type Result<T> = core::result::Result<T, DeflateError>;

/// Errors returned by DEFLATE, zlib, gzip, and libdeflate compression or decompression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeflateError {
    /// Compression level outside the valid range for the selected codec.
    InvalidLevel(i32),
    /// Window size exponent (`windowBits`) outside the valid range.
    InvalidWindowBits(i32),
    /// Caller supplied an invalid configuration parameter.
    InvalidParameter(&'static str),
    /// Stream operation invoked in an incompatible state.
    InvalidStreamState(&'static str),
    /// Destination buffer lacked capacity to hold the compressed or decompressed output.
    OutputBufferTooSmall,
    /// Decompressed byte count exceeded the configured `DoS` output limit.
    OutputLimitExceeded {
        /// Number of bytes decoded before hitting the cap.
        produced: usize,
        /// Configured upper limit in bytes.
        limit: usize,
    },
    /// Exact-size decompression produced fewer bytes than the destination slice length.
    ShortOutput {
        /// Expected exact output length.
        expected: usize,
        /// Actual decoded byte count.
        actual: usize,
    },
    /// Compressed stream was truncated, malformed, or failed checksum validation.
    CorruptStream(&'static str),
    /// Zlib stream specifies a preset dictionary identified by `adler32`.
    NeedDictionary {
        /// Expected Adler-32 checksum of the preset dictionary.
        adler32: u32,
    },
    /// Supplied preset dictionary Adler-32 did not match the stream header `DICTID`.
    DictionaryMismatch {
        /// Adler-32 expected by the zlib stream.
        expected: u32,
        /// Adler-32 computed from the caller-provided dictionary.
        actual: u32,
    },
}

impl fmt::Display for DeflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLevel(level) => write!(f, "invalid compression level: {level}"),
            Self::InvalidWindowBits(bits) => write!(f, "invalid windowBits: {bits}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidStreamState(msg) => write!(f, "invalid stream state: {msg}"),
            Self::OutputBufferTooSmall => write!(f, "output buffer too small"),
            Self::OutputLimitExceeded { produced, limit } => {
                write!(
                    f,
                    "decompressed output ({produced} bytes) exceeds limit ({limit} bytes)"
                )
            }
            Self::ShortOutput { expected, actual } => {
                write!(
                    f,
                    "short decompressed output: expected {expected} bytes, got {actual}"
                )
            }
            Self::CorruptStream(msg) => write!(f, "corrupt deflate/zlib/gzip stream: {msg}"),
            Self::NeedDictionary { adler32 } => {
                write!(f, "preset dictionary required (adler32=0x{adler32:08x})")
            }
            Self::DictionaryMismatch { expected, actual } => {
                write!(
                    f,
                    "preset dictionary checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
        }
    }
}

impl std::error::Error for DeflateError {}

/// Flush behavior for streaming compression and decompression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Flush {
    /// Normal streaming step; accumulate input for optimal block framing.
    #[default]
    None = 0,
    /// Emit pending block followed by an empty fixed block so prior bytes are decodable.
    Partial = 1,
    /// Flush pending output to a byte boundary via an empty stored block (`00 00 ff ff`).
    Sync = 2,
    /// Like [`Flush::Sync`], plus reset compression history for independent recovery.
    Full = 3,
    /// Finish the stream, emit `BFINAL=1` and any container trailer.
    Finish = 4,
    /// Complete the current DEFLATE block without padding to a byte boundary.
    Block = 5,
}

/// Compression tuning strategy matching `zlib`'s `Z_*_STRATEGY` constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strategy {
    /// Standard LZ77 matching + dynamic/fixed Huffman coding.
    #[default]
    Default = 0,
    /// Bias toward Huffman coding over short matches (rejects matches of length `<= 5`).
    Filtered = 1,
    /// Emit literal symbols only (no LZ77 string matching).
    HuffmanOnly = 2,
    /// Restrict matches to distance `1` (run-length encoding).
    Rle = 3,
    /// Allow LZ77 matching, disallow dynamic Huffman blocks (fixed/stored only).
    Fixed = 4,
}

/// Wrapper format used by streaming encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WrapperFormat {
    /// Raw RFC 1951 DEFLATE stream (no header or trailer).
    Raw,
    /// RFC 1950 zlib wrapper (2-byte header + Adler-32 trailer).
    #[default]
    Zlib,
    /// RFC 1952 gzip wrapper (10+ byte header + CRC-32 + ISIZE trailer).
    Gzip,
}

/// Wrapper format accepted by streaming decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecoderFormat {
    /// Raw RFC 1951 DEFLATE stream.
    Raw,
    /// RFC 1950 zlib stream.
    #[default]
    Zlib,
    /// RFC 1952 gzip stream.
    Gzip,
    /// Auto-detect zlib vs gzip from the first two header bytes.
    Auto,
}

/// Outcome status of a streaming compression or decompression step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStatus {
    /// Progress was made; continue feeding input or draining output.
    Ok,
    /// Complete stream (including trailer, if any) has been processed and emitted.
    StreamEnd,
    /// No forward progress could be made with the provided input/output slices.
    BufError,
    /// Zlib stream requires a preset dictionary matching this Adler-32 ID.
    NeedDict(u32),
}

/// Byte counts and status returned by a streaming compress/decompress call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamProgress {
    /// Number of bytes consumed from the caller's input slice.
    pub consumed: usize,
    /// Number of bytes written to the caller's output slice.
    pub produced: usize,
    /// Stream state outcome after this call.
    pub status: StreamStatus,
}
