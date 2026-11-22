// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types for the pure-Rust JPEG codec.

use core::fmt;

/// Result type alias using [`JpegError`].
pub type Result<T> = core::result::Result<T, JpegError>;

/// Errors returned by JPEG encoding, decoding, and marker parsing operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpegError {
    /// Input stream ended unexpectedly while reading markers or entropy-coded data.
    UnexpectedEof,
    /// Invalid or unexpected marker byte at the given stream offset.
    InvalidMarker {
        /// Byte offset in the input stream where the marker was encountered.
        offset: usize,
        /// Marker byte following `0xFF`.
        marker: u8,
    },
    /// JPEG feature or marker is unsupported by this codec.
    UnsupportedFeature(&'static str),
    /// Invalid `SOF` frame header (dimensions, precision, or sampling factors).
    InvalidSof(&'static str),
    /// Invalid `DHT` Huffman table definition.
    InvalidDht(&'static str),
    /// Invalid `DQT` quantization table definition.
    InvalidDqt(&'static str),
    /// Invalid `SOS` scan header or scan ordering.
    InvalidSos(&'static str),
    /// Malformed Huffman symbol or bit pattern in entropy stream.
    InvalidHuffmanCode,
    /// Unexpected or missing restart marker `RST0..=RST7`.
    InvalidRestartMarker {
        /// Expected restart marker modulo-8 index (`0..=7`).
        expected: u8,
        /// Actual marker byte encountered (`0xFF <found>`).
        found: u8,
    },
    /// Invalid caller-supplied encoding or decoding parameter.
    InvalidParameter(&'static str),
    /// Caller buffer length does not match expected pixel or plane size.
    BufferSizeMismatch {
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements provided.
        actual: usize,
    },
    /// Resource or dimension limit exceeded (`DoS` protection).
    LimitExceeded(&'static str),
    /// Required quantization or Huffman tables were not provided before scan decoding/encoding.
    MissingTables(&'static str),
    /// Corrupt entropy-coded bitstream data.
    CorruptData(&'static str),
}

impl fmt::Display for JpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected end of JPEG stream"),
            Self::InvalidMarker { offset, marker } => {
                write!(f, "invalid JPEG marker 0xFF{marker:02X} at offset {offset}")
            }
            Self::UnsupportedFeature(msg) => write!(f, "unsupported JPEG feature: {msg}"),
            Self::InvalidSof(msg) => write!(f, "invalid JPEG SOF frame header: {msg}"),
            Self::InvalidDht(msg) => write!(f, "invalid JPEG DHT Huffman table: {msg}"),
            Self::InvalidDqt(msg) => write!(f, "invalid JPEG DQT quantization table: {msg}"),
            Self::InvalidSos(msg) => write!(f, "invalid JPEG SOS scan header: {msg}"),
            Self::InvalidHuffmanCode => f.write_str("invalid Huffman code in JPEG bitstream"),
            Self::InvalidRestartMarker { expected, found } => write!(
                f,
                "invalid JPEG restart marker: expected RST{expected}, found 0x{found:02X}"
            ),
            Self::InvalidParameter(msg) => write!(f, "invalid JPEG parameter: {msg}"),
            Self::BufferSizeMismatch { expected, actual } => write!(
                f,
                "JPEG buffer size mismatch: expected {expected} elements, got {actual}"
            ),
            Self::LimitExceeded(msg) => write!(f, "JPEG safety limit exceeded: {msg}"),
            Self::MissingTables(msg) => write!(f, "missing JPEG tables: {msg}"),
            Self::CorruptData(msg) => write!(f, "corrupt JPEG bitstream: {msg}"),
        }
    }
}

impl std::error::Error for JpegError {}

/// Allocate a `Vec` with `try_reserve_exact` before initializing so adversarial inputs never OOM panic.
pub(crate) fn try_vec<T: Clone>(len: usize, val: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| JpegError::LimitExceeded("buffer allocation failed"))?;
    v.resize(len, val);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_vec_oom_returns_limit_exceeded() {
        assert!(try_vec::<u8>(usize::MAX, 0).is_err());
    }
}
