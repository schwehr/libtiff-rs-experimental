// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust XZ v1.0.4 container and LZMA2 compressor/decompressor.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod crc64;
pub mod error;
pub mod lzma;
pub mod lzma2;
pub mod match_finder;
pub mod range_coder;
pub mod xz;

pub use crc64::{crc32_ieee, crc64_ecma182};
pub use error::{LzmaError, Result, StepResult, StreamAction, StreamStatus};
pub use lzma::{
    CompressionMode, DICT_SIZE_MAX_ENC, DICT_SIZE_MIN, LzmaOptions, LzmaProperties, PRESET_DEFAULT,
    PRESET_EXTREME, PRESET_LEVEL_MASK,
};
pub use lzma2::{
    DEFAULT_MAX_DICT_SIZE, DEFAULT_MAX_OUTPUT_SIZE, Lzma2DecodeOptions, Lzma2Decoder, Lzma2Encoder,
};
pub use match_finder::MatchFinderKind;
pub use xz::{CheckType, XzDecodeOptions, XzDecoder, XzEncodeOptions, XzEncoder};

/// Compress `data` into an XZ v1.0.4 stream using `preset` (`0..=9` + optional [`PRESET_EXTREME`])
/// and default [`CheckType::Crc64`].
pub fn compress(data: &[u8], preset: u32) -> Result<Vec<u8>> {
    compress_with_check(data, preset, CheckType::Crc64)
}

/// Compress `data` into an XZ v1.0.4 stream using `preset` and explicit integrity `check`.
pub fn compress_with_check(data: &[u8], preset: u32, check: CheckType) -> Result<Vec<u8>> {
    let opts = XzEncodeOptions::from_preset(preset, check)?;
    xz::compress_with_options(data, &opts)
}

/// Compress `data` into an XZ v1.0.4 stream using explicit [`XzEncodeOptions`].
pub fn compress_with_options(data: &[u8], options: &XzEncodeOptions) -> Result<Vec<u8>> {
    xz::compress_with_options(data, options)
}

/// Decompress an XZ v1.0.4 stream (including concatenated streams) using default safety caps.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    xz::decompress_with_options(data, &XzDecodeOptions::default())
}

/// Decompress an XZ v1.0.4 stream enforcing explicit [`XzDecodeOptions`].
pub fn decompress_with_options(data: &[u8], options: &XzDecodeOptions) -> Result<Vec<u8>> {
    xz::decompress_with_options(data, options)
}
