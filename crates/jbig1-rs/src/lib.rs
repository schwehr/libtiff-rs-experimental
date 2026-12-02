// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Clean-room pure-Rust ITU-T T.82 (03/1993) / ISO/IEC 11544 JBIG1 codec.

#![forbid(unsafe_code)]

pub mod bih;
pub mod decode;
pub mod encode;
pub mod error;
pub mod qm;
pub mod template;

pub use bih::{
    BIH_SIZE, Bih, DP_TABLE_SIZE, DecodeLimits, LoopAxis, MAX_MX, MAX_MY, marker, options, order,
};
pub use decode::{DecodedImage, decode_bie, decode_bie_with_options, decode_t85_strip};
pub use encode::{
    AtMoveEvent, EncodeConfig, encode_bie, encode_t85_strip, encode_t85_strip_with_limit,
};
pub use error::{JbigError, Result};
pub use qm::{ByteSource, Context, QmDecoder, QmEncoder, QmState, SliceByteSource, TABLE24};
pub use template::{AtOffset, BitPlane, DpTable, reduce_resolution};
