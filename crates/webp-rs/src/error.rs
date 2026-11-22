// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error and result types for pure-Rust WebP encoding and decoding.

use core::fmt;

/// Result alias returned by all fallible operations in `webp-rs`.
pub type Result<T> = core::result::Result<T, WebpError>;

/// Errors produced during RIFF container parsing/muxing or VP8/VP8L/ALPH/SharpYUV processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebpError {
    /// Caller supplied invalid dimensions, strides, buffer lengths, or configuration parameters.
    InvalidInput(&'static str),
    /// RIFF `WEBP` container framing, chunk sizes, `VP8X`, or `ALPH` metadata is malformed.
    InvalidContainer(&'static str),
    /// Compressed `VP8` or `VP8L` bitstream is truncated, corrupted, or violates specification constraints.
    InvalidBitstream(&'static str),
    /// Bitstream uses an unsupported feature (for example VP8 inter-frames or animated `ANIM`/`ANMF` WebP).
    UnsupportedFeature(&'static str),
    /// Decoded pixel or chunk dimensions exceed the configured safety allocation limit.
    AllocationLimitExceeded(&'static str),
}

impl fmt::Display for WebpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid WebP input: {msg}"),
            Self::InvalidContainer(msg) => write!(f, "invalid RIFF/WebP container: {msg}"),
            Self::InvalidBitstream(msg) => write!(f, "invalid WebP bitstream: {msg}"),
            Self::UnsupportedFeature(msg) => write!(f, "unsupported WebP feature: {msg}"),
            Self::AllocationLimitExceeded(msg) => {
                write!(f, "WebP allocation limit exceeded: {msg}")
            }
        }
    }
}

impl std::error::Error for WebpError {}
