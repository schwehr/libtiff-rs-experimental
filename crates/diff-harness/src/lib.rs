// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Differential test oracle loading system C `libtiff` and `libgeotiff` shared libraries
//! and enforcing `BUGS.md` registration for any intentional safe divergence.

// Boundary crate: `unsafe` is strictly scoped to POSIX/Win32 `dlopen`/`dlsym` FFI oracle bindings.
#![allow(unsafe_code)]

pub mod bugs;
pub mod dynlib;
pub mod oracle;

pub use bugs::{BugRegistry, KnownDivergence};
pub use dynlib::{DynError, DynLibrary, Symbol};
pub use oracle::{LibGeoTiffOracle, LibTiffOracle};
