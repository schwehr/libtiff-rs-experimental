// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust RFC 8878 Zstandard compressor and decompressor.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

macro_rules! dispatch_v3 {
    ($level:expr, $ctx:expr, |$c:pat_param| $body:expr) => {
        tiff_simd::dispatch_fast_ctx_with_level($level, $ctx, |$c| $body, |$c| $body)
    };
}
pub(crate) use dispatch_v3;

pub mod compress;
pub mod decompress;
pub mod dict;
pub mod error;
pub mod frame;
pub mod fse;
pub mod huffman;
pub mod sequences;
pub mod xxhash64;

pub use compress::{
    CompressOptions, Encoder, ZstdCCtx, compress, compress_into, compress_with_dict,
    compress_with_options,
};
pub use decompress::{
    DEFAULT_MAX_OUTPUT_SIZE, Decoder, DecompressOptions, decompress, decompress_into,
    decompress_with_dict, decompress_with_dict_and_limit, decompress_with_limit,
    decompress_with_options,
};
pub use dict::{Dictionary, dict_id_from_bytes};
pub use error::Error;
pub use frame::{
    BLOCK_SIZE_MAX, BlockHeader, BlockType, DEFAULT_COMPRESSION_LEVEL, DEFAULT_MAX_WINDOW_SIZE,
    DICT_MAGIC, FRAME_HEADER_SIZE_MAX, FrameHeader, FrameKind, MAX_COMPRESSION_LEVEL,
    MIN_COMPRESSION_LEVEL, SKIPPABLE_MAGIC_MASK, SKIPPABLE_MAGIC_START, WINDOW_SIZE_MIN,
    ZSTD_MAGIC, compress_bound, dict_id_from_frame, find_frame_compressed_size, frame_content_size,
    parse_frame_header, write_skippable_frame,
};
pub use xxhash64::{XxHash64, xxhash64};
