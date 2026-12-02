// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `tiff_simd`-backed ECMA-182 CRC-64 and IEEE CRC-32.

/// ECMA-182 reflected CRC-64 polynomial (`0xC96C5795D7870F42`).
pub const CRC64_ECMA182_POLY: u64 = 0xC96C_5795_D787_0F42;

/// Compute standard IEEE CRC-32 starting from `init` (`0` for fresh stream) via `tiff_simd`.
#[must_use]
#[inline]
pub fn crc32_ieee(init: u32, data: &[u8]) -> u32 {
    tiff_simd::checksum::crc32_ieee(init, data)
}

/// Compute ECMA-182 CRC-64 starting from `init` (`0` for fresh stream) via `tiff_simd`.
#[must_use]
#[inline]
pub fn crc64_ecma182(init: u64, data: &[u8]) -> u64 {
    tiff_simd::checksum::crc64_ecma182(init, data)
}

/// Incremental IEEE CRC-32 accumulator backed by `tiff_simd::checksum::crc32_ieee`.
#[derive(Debug, Clone, Default)]
pub struct Crc32Hasher {
    state: u32,
}

impl Crc32Hasher {
    /// Create a new CRC-32 hasher initialized to `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: 0 }
    }

    /// Feed a slice of bytes into the CRC-32 state.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc32_ieee(self.state, data);
    }

    /// Return the accumulated CRC-32 value.
    #[must_use]
    pub const fn finalize(&self) -> u32 {
        self.state
    }
}

/// Incremental ECMA-182 CRC-64 accumulator.
#[derive(Debug, Clone, Default)]
pub struct Crc64Hasher {
    state: u64,
}

impl Crc64Hasher {
    /// Create a new CRC-64 hasher initialized to `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { state: 0 }
    }

    /// Feed a slice of bytes into the CRC-64 state.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state = crc64_ecma182(self.state, data);
    }

    /// Return the accumulated CRC-64 value.
    #[must_use]
    pub const fn finalize(&self) -> u64 {
        self.state
    }
}
