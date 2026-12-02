// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust `LibTIFF` 4.7.2 CLI utilities (`20` binaries, `21` codecs) backed by `libtiff-core`.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::process::ExitCode;

pub mod common;
/// Internal raw fax decoder helpers (hidden from public docs; exposed for integration tests).
#[doc(hidden)]
pub mod fax_raw;
/// Internal PDF stream encoding helpers (hidden from public docs; exposed for integration tests).
#[doc(hidden)]
pub mod pdf_streams;

pub mod fax2ps;
pub mod fax2tiff;
pub mod pal2rgb;
pub mod ppm2tiff;
pub mod raw2tiff;
pub mod rgb2ycbcr;
pub mod thumbnail;
pub mod tiff2bw;
pub mod tiff2pdf;
pub mod tiff2ps;
pub mod tiff2rgba;
pub mod tiffcmp;
pub mod tiffcp;
pub mod tiffcrop;
pub mod tiffdither;
pub mod tiffdump;
pub mod tiffinfo;
pub mod tiffmedian;
pub mod tiffset;
pub mod tiffsplit;

/// Executes a tool CLI entry point with process arguments, stdout, and stderr.
#[must_use]
pub fn run_binary(
    entry: fn(&[String], &mut io::StdoutLock<'static>, &mut io::StderrLock<'static>) -> i32,
) -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let code = entry(&args, &mut stdout, &mut stderr);
    let _ = stdout.flush();
    let _ = stderr.flush();
    common::exit_code_from_i32(code)
}
