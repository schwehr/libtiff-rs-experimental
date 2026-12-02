// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Thin CLI entry point for `geotifcp`.

#![forbid(unsafe_code)]

use std::io;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    libgeotiff_cli::run_cli_with_io(
        args,
        &mut stdout,
        &mut stderr,
        libgeotiff_cli::geotifcp::run,
    )
}
