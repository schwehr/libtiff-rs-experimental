// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Thin CLI entry point for `ppm2tiff`.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    libtiff_cli::run_binary(libtiff_cli::ppm2tiff::run)
}
