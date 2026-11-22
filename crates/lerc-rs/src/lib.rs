// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Esri LERC v1 (`CntZ`) and v2.0-v4.0 (`Lerc2`) codec, with TIFF `COMPRESSION_LERC`
//! secondary compression chaining (`None`, `Deflate`, `Zstd`).

#![forbid(unsafe_code)]
// Codec wire encoding/decoding across 8 sample types (`i8..f64`) intentionally performs
// range-checked / wrapping fixed-width numeric conversions and bitwise packing.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]

pub mod bitstuffer;
pub mod compression;
pub mod error;
pub mod header;
pub mod huffman;
pub mod lerc1;
pub mod lerc2;

pub use compression::{
    AddCompression, COMPRESSION_LERC, LERC_VERSION_2_4, LercParameters,
    TIFFTAG_LERC_ADD_COMPRESSION, TIFFTAG_LERC_MAXZERROR, TIFFTAG_LERC_PARAMETERS,
    TIFFTAG_LERC_VERSION, compress_additional, compress_tiff_lerc, compress_tiff_lerc_4d,
    decompress_additional, decompress_tiff_lerc, decompress_tiff_lerc_4d,
    decompress_tiff_lerc_to_f64, decompress_tiff_lerc_to_f64_4d,
};
pub use error::{DEFAULT_MAX_ALLOC_BYTES, ErrCode, LercError, Result};
pub use header::{
    BlobInfo, CodecVersion, DataRanges, DataType, Lerc1Header, Lerc2Header, fletcher32,
    get_data_ranges, parse_blob_info,
};
pub use lerc2::{
    LercSample, decode, decode_4d, decode_to_f64, decode_to_f64_4d, encode, encode_4d,
};
