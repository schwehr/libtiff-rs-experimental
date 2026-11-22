// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Stable-Rust C variadic ABI trampolines (`#[unsafe(naked)]` + `naked_asm!`),
//! platform `va_list` decoders, and C99 `printf` formatting for `libtiff-rs-experimental`.

// Boundary crate: `unsafe` is strictly scoped to ABI register-spill trampolines and `va_list` cursors.
#![allow(unsafe_code)]
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

pub mod printf;
pub mod trampoline;
pub mod va_list;

pub use printf::{
    ByteSink, CStrReader, FormatError, PrintfConfig, SliceByteSink, VecByteSink,
    vformat_c_printf_with, vformat_to_bytes, vformat_to_sink,
};
pub use va_list::{Aapcs64VaList, FlatStackVaList, SliceVaList, SysVVaList, VaArgSource, VaValue};
