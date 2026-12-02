// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Localized bridge re-exporting all safe core TIFF and color modules from `libtiff-core`.

pub(crate) mod raster {
    pub(crate) use libtiff_core::*;
}

pub(crate) mod color {
    pub(crate) use libtiff_core::*;
}

/// Runs `f` inside `std::panic::catch_unwind`, returning `default` if a panic occurs
/// so unwinding never crosses an `extern "C"` ABI boundary.
pub(crate) fn catch_c<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}
