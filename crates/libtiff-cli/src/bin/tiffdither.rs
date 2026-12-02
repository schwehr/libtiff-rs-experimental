// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Thin CLI entry point for `tiffdither`.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    libtiff_cli::run_binary(libtiff_cli::tiffdither::run)
}
