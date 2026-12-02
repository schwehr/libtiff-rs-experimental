// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Safe C ABI shim exporting the complete `libtiff` C API (`LIBTIFF_4.0`..`4.7.2`).

#![allow(unsafe_code)]
#![allow(non_snake_case)]

pub mod abi_types;

mod alloc_math;
mod codecs_cabi;
mod color_cabi;
mod core_bridge;
mod directory;
mod errors;
mod ffi_externs;
mod fields;
mod handle;
mod io_adapter;
mod logluv;
mod open_close;
mod options;
mod raster;
mod rgba_cabi;
mod swab_bitrev;

pub use alloc_math::*;
pub use codecs_cabi::*;
pub use color_cabi::*;
pub use directory::*;
pub use errors::*;
pub use fields::*;
pub use logluv::*;
pub use open_close::*;
pub use options::*;
pub use raster::*;
pub use rgba_cabi::*;
pub use swab_bitrev::*;
