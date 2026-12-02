// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust ITU-T T.81 / ISO 10918-1 JPEG codec (`Baseline`, `Extended Sequential`,
//! `Progressive`, `Lossless SOF3`, 8-bit & 12-bit, raw YCbCr MCU I/O, and abbreviated
//! `TIFFTAG_JPEGTABLES` streams).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod color;
pub mod dct;
pub mod decode;
pub mod encode;
pub mod error;
pub mod huffman;
pub mod lossless;
pub mod markers;

pub use color::{
    ColorSpace, Subsampling, pack_planes_to_raw_mcu, raw_mcu_buffer_len, unpack_raw_mcu_to_planes,
};
pub use decode::{
    DecodeOptions, DecodeWorkspace, DecodedImage, DecodedImageView, DecodedRawMcu,
    DecodedRawPlanar, ImageHeader, SampleBuffer, decode, decode_header, decode_raw_mcu,
    decode_raw_planar, decode_with_options, decode_with_tables, decode_with_tables_bytes,
    decode_with_workspace_view,
};
pub use encode::{
    EncodeConfig, EncodeWorkspace, EncodingMode, encode_raw_mcu_u8, encode_raw_mcu_u16,
    encode_raw_planar_u8, encode_raw_planar_u16, encode_tables_only, encode_u8, encode_u16,
    encode_with_tables_u8, encode_with_tables_u16, encode_with_tables_workspace_u8_into,
};
pub use error::{JpegError, Result};
pub use huffman::optimize_huffman_table;
pub use markers::{
    AdobeInfo, ComponentSpec, FrameHeader, HuffTableSpec, JfifInfo, QuantTable, ScanComponentSpec,
    ScanHeader, SofKind, Tables, TablesMode, parse_tables_stream, write_tables_stream,
};
