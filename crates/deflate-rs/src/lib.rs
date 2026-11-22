// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust RFC 1950 (zlib), RFC 1951 (DEFLATE), and RFC 1952 (gzip) codec
//! replacing C `zlib` and `libdeflate`.

#![forbid(unsafe_code)]
#![allow(clippy::cast_possible_truncation)]

pub mod deflate;
pub mod error;
pub mod gzip;
pub mod huffman;
pub mod inflate;
pub mod libdeflate;
pub mod zlib;

pub use error::{
    DEFAULT_MAX_OUTPUT_BYTES, DecoderFormat, DeflateError, Flush, Result, Strategy, StreamProgress,
    StreamStatus, WrapperFormat, Z_BEST_COMPRESSION, Z_BEST_SPEED, Z_DEFAULT_COMPRESSION,
    Z_NO_COMPRESSION,
};
pub use gzip::{
    GzipHeader, gzip_compress, gzip_compress_with_header, gzip_decompress,
    gzip_decompress_with_limit,
};
pub use libdeflate::{DecompressResult, LibdeflateCompressor, LibdeflateDecompressor};
pub use zlib::{
    ZlibDecoder, ZlibEncoder, adler32, compress_bound, crc32, deflate_compress, deflate_decompress,
    deflate_decompress_with_limit, raw_compress_bound, zlib_compress, zlib_decompress,
    zlib_decompress_with_limit,
};
