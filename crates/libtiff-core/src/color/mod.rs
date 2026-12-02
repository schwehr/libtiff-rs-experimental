// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust color space conversions (`CIELab`/`ICCLab`/`ITULab`, `YCbCr`),
//! palette lookup and expansion.

pub mod cielab;
pub mod palette;
pub mod ycbcr;

pub use cielab::{
    CIELAB_TABLE_RANGE, CieLabToRgb, D50_WHITE, D65_WHITE, ItuLabDecode, LabEncoding, TiffDisplay,
    white_point_xy_to_xyz,
};
pub use palette::{ColorMap, PaletteKind, PaletteTable, PaletteWarning};
pub use ycbcr::{YCbCrConfig, YCbCrPositioning, YCbCrSubsampling, YCbCrToRgb, YCbCrUpsampleMode};
