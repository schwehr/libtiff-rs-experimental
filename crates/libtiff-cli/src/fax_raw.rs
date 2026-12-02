// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust raw ITU-T T.4 (G3 1D/2D) and T.6 (G4) facsimile stream decoder for `fax2tiff`.

#![allow(clippy::unusual_byte_groupings)]

#[doc(hidden)]
pub use libtiff_core::codecs::ccitt::tables::{UNCOMP_ESCAPE_1D_12, decode_uncompressed_12};

use crate::common::{DEFAULT_CLI_MAX_MEM_BYTES, alloc_budgeted_bytes_capped, checked_mul_msg};

/// Encoding format of a raw facsimile byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawFaxEncoding {
    /// CCITT Group 3 1D Modified Huffman (`-3 -1`).
    Group3_1D,
    /// CCITT Group 3 2D Modified READ (`-3 -2`).
    Group3_2D,
    /// CCITT Group 4 2D Modified Modified READ (`-4`).
    Group4,
}

/// Parameters controlling raw fax decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct RawFaxParams {
    /// Stream encoding mode.
    pub encoding: RawFaxEncoding,
    /// Expected pixel width (`-X`, default `1728`).
    pub width: u32,
    /// True if input bit fill order is MSB-to-LSB (`-M`); false for LSB-to-MSB (`-L`).
    pub msb_first: bool,
    /// True if Group 3 EOLs are byte-aligned (`-A`); false otherwise (`-P`).
    pub eol_aligned: bool,
    /// True if ITU-T T.4/T.6 uncompressed-mode escape codes (`-U`) are enabled.
    pub allow_uncompressed: bool,
    /// True if input uses `0` for black (`-B`); kept for option parity.
    pub invert_black_is_zero: bool,
    /// Maximum decoded byte budget (`0` defaults to `DEFAULT_CLI_MAX_MEM_BYTES`).
    pub max_mem_bytes: u64,
}

/// Decoded raw fax image normalized to TIFF `MinIsWhite` MSB-first packed 1-bit rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawFaxResult {
    /// Decoded scanlines (`rows * ceil(width / 8)` bytes).
    pub data: Vec<u8>,
    /// Number of decoded rows.
    pub rows: u32,
    /// Number of bad/corrupt fax lines encountered.
    pub bad_rows: u32,
    /// Maximum run of consecutive bad fax lines.
    pub max_consecutive_bad: u32,
}

#[derive(Clone, Copy)]
struct HuffCode {
    bits: u16,
    len: u8,
    run: u16,
    is_makeup: bool,
}

const WHITE_CODES: &[HuffCode] = &[
    // Terminating 0..=63
    HuffCode {
        bits: 0b0011_0101,
        len: 8,
        run: 0,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_11,
        len: 6,
        run: 1,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0111,
        len: 4,
        run: 2,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1000,
        len: 4,
        run: 3,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1011,
        len: 4,
        run: 4,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1100,
        len: 4,
        run: 5,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1110,
        len: 4,
        run: 6,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1111,
        len: 4,
        run: 7,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1_0011,
        len: 5,
        run: 8,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b1_0100,
        len: 5,
        run: 9,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0_0111,
        len: 5,
        run: 10,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0_1000,
        len: 5,
        run: 11,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_1000,
        len: 6,
        run: 12,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0011,
        len: 6,
        run: 13,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b11_0100,
        len: 6,
        run: 14,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b11_0101,
        len: 6,
        run: 15,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b10_1010,
        len: 6,
        run: 16,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b10_1011,
        len: 6,
        run: 17,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b010_0111,
        len: 7,
        run: 18,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_1100,
        len: 7,
        run: 19,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_1000,
        len: 7,
        run: 20,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b001_0111,
        len: 7,
        run: 21,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0011,
        len: 7,
        run: 22,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0100,
        len: 7,
        run: 23,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b010_1000,
        len: 7,
        run: 24,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b010_1011,
        len: 7,
        run: 25,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b001_0011,
        len: 7,
        run: 26,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b010_0100,
        len: 7,
        run: 27,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b001_1000,
        len: 7,
        run: 28,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010,
        len: 8,
        run: 29,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0011,
        len: 8,
        run: 30,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_1010,
        len: 8,
        run: 31,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_1011,
        len: 8,
        run: 32,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0010,
        len: 8,
        run: 33,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0011,
        len: 8,
        run: 34,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0100,
        len: 8,
        run: 35,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0101,
        len: 8,
        run: 36,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0110,
        len: 8,
        run: 37,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0001_0111,
        len: 8,
        run: 38,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1000,
        len: 8,
        run: 39,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1001,
        len: 8,
        run: 40,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1010,
        len: 8,
        run: 41,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1011,
        len: 8,
        run: 42,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1100,
        len: 8,
        run: 43,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_1101,
        len: 8,
        run: 44,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0100,
        len: 8,
        run: 45,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101,
        len: 8,
        run: 46,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1010,
        len: 8,
        run: 47,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1011,
        len: 8,
        run: 48,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_0010,
        len: 8,
        run: 49,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_0011,
        len: 8,
        run: 50,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_0100,
        len: 8,
        run: 51,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_0101,
        len: 8,
        run: 52,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_0100,
        len: 8,
        run: 53,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010_0101,
        len: 8,
        run: 54,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_1000,
        len: 8,
        run: 55,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_1001,
        len: 8,
        run: 56,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_1010,
        len: 8,
        run: 57,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0101_1011,
        len: 8,
        run: 58,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0100_1010,
        len: 8,
        run: 59,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0100_1011,
        len: 8,
        run: 60,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0011_0010,
        len: 8,
        run: 61,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0011_0011,
        len: 8,
        run: 62,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0011_0100,
        len: 8,
        run: 63,
        is_makeup: false,
    },
    // White makeup 64..=1728
    HuffCode {
        bits: 0b1_1011,
        len: 5,
        run: 64,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b1_0010,
        len: 5,
        run: 128,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b01_0111,
        len: 6,
        run: 192,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b011_0111,
        len: 7,
        run: 256,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0011_0110,
        len: 8,
        run: 320,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0011_0111,
        len: 8,
        run: 384,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0110_0100,
        len: 8,
        run: 448,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0110_0101,
        len: 8,
        run: 512,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0110_1000,
        len: 8,
        run: 576,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0110_0111,
        len: 8,
        run: 640,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1100_1100,
        len: 9,
        run: 704,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1100_1101,
        len: 9,
        run: 768,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0010,
        len: 9,
        run: 832,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0011,
        len: 9,
        run: 896,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0100,
        len: 9,
        run: 960,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0101,
        len: 9,
        run: 1024,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0110,
        len: 9,
        run: 1088,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_0111,
        len: 9,
        run: 1152,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_1000,
        len: 9,
        run: 1216,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_1001,
        len: 9,
        run: 1280,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_1010,
        len: 9,
        run: 1344,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1101_1011,
        len: 9,
        run: 1408,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1001_1000,
        len: 9,
        run: 1472,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1001_1001,
        len: 9,
        run: 1536,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1001_1010,
        len: 9,
        run: 1600,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b01_1000,
        len: 6,
        run: 1664,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_1001_1011,
        len: 9,
        run: 1728,
        is_makeup: true,
    },
    // Extended makeup 1792..=2560
    HuffCode {
        bits: 0b000_0000_1000,
        len: 11,
        run: 1792,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b000_0000_1100,
        len: 11,
        run: 1856,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b000_0000_1101,
        len: 11,
        run: 1920,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0010,
        len: 12,
        run: 1984,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0011,
        len: 12,
        run: 2048,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0100,
        len: 12,
        run: 2112,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0101,
        len: 12,
        run: 2176,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0110,
        len: 12,
        run: 2240,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0111,
        len: 12,
        run: 2304,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1100,
        len: 12,
        run: 2368,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1101,
        len: 12,
        run: 2432,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1110,
        len: 12,
        run: 2496,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1111,
        len: 12,
        run: 2560,
        is_makeup: true,
    },
];

const BLACK_CODES: &[HuffCode] = &[
    // Terminating 0..=63
    HuffCode {
        bits: 0b00_0011_0111,
        len: 10,
        run: 0,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b010,
        len: 3,
        run: 1,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b11,
        len: 2,
        run: 2,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b10,
        len: 2,
        run: 3,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b011,
        len: 3,
        run: 4,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0011,
        len: 4,
        run: 5,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0010,
        len: 4,
        run: 6,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0_0011,
        len: 5,
        run: 7,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0101,
        len: 6,
        run: 8,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0100,
        len: 6,
        run: 9,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0100,
        len: 7,
        run: 10,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0101,
        len: 7,
        run: 11,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0111,
        len: 7,
        run: 12,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0100,
        len: 8,
        run: 13,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0111,
        len: 8,
        run: 14,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0_0001_1000,
        len: 9,
        run: 15,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0001_0111,
        len: 10,
        run: 16,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0001_1000,
        len: 10,
        run: 17,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b00_0000_1000,
        len: 10,
        run: 18,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0110_0111,
        len: 11,
        run: 19,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0110_1000,
        len: 11,
        run: 20,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0110_1100,
        len: 11,
        run: 21,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0011_0111,
        len: 11,
        run: 22,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0010_1000,
        len: 11,
        run: 23,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0001_0111,
        len: 11,
        run: 24,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b000_0001_1000,
        len: 11,
        run: 25,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1100_1010,
        len: 12,
        run: 26,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1100_1011,
        len: 12,
        run: 27,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1100_1100,
        len: 12,
        run: 28,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1100_1101,
        len: 12,
        run: 29,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1000,
        len: 12,
        run: 30,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1001,
        len: 12,
        run: 31,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1010,
        len: 12,
        run: 32,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1011,
        len: 12,
        run: 33,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0010,
        len: 12,
        run: 34,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0011,
        len: 12,
        run: 35,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0100,
        len: 12,
        run: 36,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0101,
        len: 12,
        run: 37,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0110,
        len: 12,
        run: 38,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_0111,
        len: 12,
        run: 39,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1100,
        len: 12,
        run: 40,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_1101,
        len: 12,
        run: 41,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_1010,
        len: 12,
        run: 42,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_1101_1011,
        len: 12,
        run: 43,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0100,
        len: 12,
        run: 44,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0101,
        len: 12,
        run: 45,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0110,
        len: 12,
        run: 46,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0111,
        len: 12,
        run: 47,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_0100,
        len: 12,
        run: 48,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_0101,
        len: 12,
        run: 49,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0010,
        len: 12,
        run: 50,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_0011,
        len: 12,
        run: 51,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010_0100,
        len: 12,
        run: 52,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0011_0111,
        len: 12,
        run: 53,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0011_1000,
        len: 12,
        run: 54,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010_0111,
        len: 12,
        run: 55,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010_1000,
        len: 12,
        run: 56,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_1000,
        len: 12,
        run: 57,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_1001,
        len: 12,
        run: 58,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010_1011,
        len: 12,
        run: 59,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0010_1100,
        len: 12,
        run: 60,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0101_1010,
        len: 12,
        run: 61,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_0110,
        len: 12,
        run: 62,
        is_makeup: false,
    },
    HuffCode {
        bits: 0b0000_0110_0111,
        len: 12,
        run: 63,
        is_makeup: false,
    },
    // Black makeup 64..=1728
    HuffCode {
        bits: 0b00_0000_1111,
        len: 10,
        run: 64,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_1100_1000,
        len: 12,
        run: 128,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_1100_1001,
        len: 12,
        run: 192,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0101_1011,
        len: 12,
        run: 256,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0011_0011,
        len: 12,
        run: 320,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0011_0100,
        len: 12,
        run: 384,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0011_0101,
        len: 12,
        run: 448,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0110_1100,
        len: 13,
        run: 512,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0110_1101,
        len: 13,
        run: 576,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0100_1010,
        len: 13,
        run: 640,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0100_1011,
        len: 13,
        run: 704,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0100_1100,
        len: 13,
        run: 768,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0100_1101,
        len: 13,
        run: 832,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0010,
        len: 13,
        run: 896,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0011,
        len: 13,
        run: 960,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0100,
        len: 13,
        run: 1024,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0101,
        len: 13,
        run: 1088,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0110,
        len: 13,
        run: 1152,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0111_0111,
        len: 13,
        run: 1216,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_0010,
        len: 13,
        run: 1280,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_0011,
        len: 13,
        run: 1344,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_0100,
        len: 13,
        run: 1408,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_0101,
        len: 13,
        run: 1472,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_1010,
        len: 13,
        run: 1536,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0101_1011,
        len: 13,
        run: 1600,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0110_0100,
        len: 13,
        run: 1664,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0_0000_0110_0101,
        len: 13,
        run: 1728,
        is_makeup: true,
    },
    // Extended makeup 1792..=2560
    HuffCode {
        bits: 0b000_0000_1000,
        len: 11,
        run: 1792,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b000_0000_1100,
        len: 11,
        run: 1856,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b000_0000_1101,
        len: 11,
        run: 1920,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0010,
        len: 12,
        run: 1984,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0011,
        len: 12,
        run: 2048,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0100,
        len: 12,
        run: 2112,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0101,
        len: 12,
        run: 2176,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0110,
        len: 12,
        run: 2240,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_0111,
        len: 12,
        run: 2304,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1100,
        len: 12,
        run: 2368,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1101,
        len: 12,
        run: 2432,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1110,
        len: 12,
        run: 2496,
        is_makeup: true,
    },
    HuffCode {
        bits: 0b0000_0001_1111,
        len: 12,
        run: 2560,
        is_makeup: true,
    },
];

/// Internal raw fax bit reader (exposed for integration tests).
#[doc(hidden)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Current bit offset.
    pub bit_pos: usize,
    /// Total bit length of `data`.
    pub total_bits: usize,
    msb_first: bool,
}

impl<'a> BitReader<'a> {
    /// Creates a new bit reader.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(data: &'a [u8], msb_first: bool) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len() * 8,
            msb_first,
        }
    }

    const fn remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> Option<u16> {
        if self.bit_pos >= self.total_bits {
            return None;
        }
        let b = self.data[self.bit_pos >> 3];
        let eff = if self.msb_first { b } else { b.reverse_bits() };
        let bit = u16::from((eff >> (7 - (self.bit_pos & 7))) & 1);
        self.bit_pos += 1;
        Some(bit)
    }

    fn consume_eol(&mut self) -> bool {
        let saved = self.bit_pos;
        let mut zeros = 0u32;
        while let Some(b) = self.read_bit() {
            if b == 0 {
                zeros += 1;
            } else if zeros >= 11 {
                return true;
            } else {
                self.bit_pos = saved;
                return false;
            }
        }
        self.bit_pos = saved;
        false
    }

    fn sync_to_eol(&mut self) -> bool {
        let mut zeros = 0u32;
        while let Some(b) = self.read_bit() {
            if b == 0 {
                zeros += 1;
            } else if zeros >= 11 {
                return true;
            } else {
                zeros = 0;
            }
        }
        false
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos = (self.bit_pos + 8 - rem).min(self.total_bits);
        }
    }

    fn peek_bits(&self, n: usize) -> Option<u16> {
        if self.remaining() < n {
            return None;
        }
        let mut acc = 0u16;
        for i in 0..n {
            let p = self.bit_pos + i;
            let b = self.data[p >> 3];
            let eff = if self.msb_first { b } else { b.reverse_bits() };
            let bit = u16::from((eff >> (7 - (p & 7))) & 1);
            acc = (acc << 1) | bit;
        }
        Some(acc)
    }

    /// Peeks the next up to 12 bits padded to the right.
    #[doc(hidden)]
    #[must_use]
    pub fn peek_u12_padded(&self) -> (u16, usize) {
        let avail = self.remaining().min(12);
        let mut acc = 0u16;
        for i in 0..avail {
            let p = self.bit_pos + i;
            let b = self.data[p >> 3];
            let eff = if self.msb_first { b } else { b.reverse_bits() };
            let bit = u16::from((eff >> (7 - (p & 7))) & 1);
            acc = (acc << 1) | bit;
        }
        if avail < 12 {
            acc <<= 12 - avail;
        }
        (acc, avail)
    }

    /// Checks if all remaining bits in the stream are zero.
    #[doc(hidden)]
    #[must_use]
    pub fn remaining_is_all_zero(&self) -> bool {
        let mut p = self.bit_pos;
        while p < self.total_bits && (p & 7) != 0 {
            let b = self.data[p >> 3];
            let eff = if self.msb_first { b } else { b.reverse_bits() };
            if ((eff >> (7 - (p & 7))) & 1) != 0 {
                return false;
            }
            p += 1;
        }
        self.data[p >> 3..].iter().all(|&b| b == 0)
    }
}

/// Line decode termination status (exposed for integration tests).
#[doc(hidden)]
#[derive(Debug, PartialEq, Eq)]
pub enum DecodeStatus {
    /// Completed scanline cleanly.
    Ok,
    /// Reached end of input bits.
    Eof,
    /// Encountered invalid Huffman/uncompressed code or overflow.
    Bad,
}

fn match_huff_run(
    reader: &mut BitReader<'_>,
    table: &[HuffCode],
    max_len: u8,
) -> core::result::Result<(u32, bool), DecodeStatus> {
    let mut acc = 0u16;
    for len in 1..=max_len {
        let Some(bit) = reader.read_bit() else {
            return Err(DecodeStatus::Eof);
        };
        acc = (acc << 1) | bit;
        for entry in table {
            if entry.len == len && entry.bits == acc {
                return Ok((u32::from(entry.run), entry.is_makeup));
            }
        }
    }
    Err(DecodeStatus::Bad)
}

fn decode_1d_run(
    reader: &mut BitReader<'_>,
    black: bool,
    rem: u32,
) -> core::result::Result<u32, DecodeStatus> {
    let (table, max_len) = if black {
        (BLACK_CODES, 13)
    } else {
        (WHITE_CODES, 12)
    };
    let mut total = 0u32;
    loop {
        let (part, is_makeup) = match_huff_run(reader, table, max_len)?;
        total = total.saturating_add(part);
        if total > rem {
            return Err(DecodeStatus::Bad);
        }
        if !is_makeup {
            return Ok(total);
        }
    }
}

fn push_colored_run(runs: &mut Vec<u32>, is_black: bool, len: u32) {
    if len == 0 {
        return;
    }
    if runs.is_empty() {
        if is_black {
            runs.push(0);
        }
        runs.push(len);
    } else if is_black == runs.len().is_multiple_of(2) {
        let idx = runs.len() - 1;
        runs[idx] = runs[idx].saturating_add(len);
    } else {
        runs.push(len);
    }
}

/// Decodes an uncompressed fax segment (exposed for integration tests).
#[doc(hidden)]
pub fn decode_uncompressed_segment(
    reader: &mut BitReader<'_>,
    mut cur_x: u32,
    width: u32,
    runs: &mut Vec<u32>,
) -> core::result::Result<(u32, bool), DecodeStatus> {
    loop {
        if reader.remaining() == 0 {
            return Err(DecodeStatus::Eof);
        }
        let (peek12, avail) = reader.peek_u12_padded();
        let entry = decode_uncompressed_12(peek12);
        if entry.bits == 0 {
            return Err(DecodeStatus::Bad);
        }
        if usize::from(entry.bits) > avail {
            return Err(DecodeStatus::Eof);
        }
        reader.bit_pos += usize::from(entry.bits);
        let wp = u32::from(entry.white_pixels);
        if wp > 0 {
            if cur_x + wp > width {
                return Err(DecodeStatus::Bad);
            }
            push_colored_run(runs, false, wp);
            cur_x += wp;
        }
        if entry.trailing_black {
            if cur_x + 1 > width {
                return Err(DecodeStatus::Bad);
            }
            push_colored_run(runs, true, 1);
            cur_x += 1;
        }
        if entry.exit {
            return Ok((cur_x, entry.exit_next_black));
        }
    }
}

fn decode_1d_line(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncompressed: bool,
    runs: &mut Vec<u32>,
) -> DecodeStatus {
    runs.clear();
    let mut x = 0u32;
    let mut black = false;
    while x < width {
        if allow_uncompressed && reader.peek_bits(12) == Some(UNCOMP_ESCAPE_1D_12) {
            reader.bit_pos += 12;
            match decode_uncompressed_segment(reader, x, width, runs) {
                Ok((nx, next_black)) => {
                    x = nx;
                    black = next_black;
                    continue;
                }
                Err(status) => return status,
            }
        }
        match decode_1d_run(reader, black, width - x) {
            Ok(len) => {
                push_colored_run(runs, black, len);
                x += len;
                black = !black;
            }
            Err(status) => return status,
        }
    }
    DecodeStatus::Ok
}

fn build_changes(runs: &[u32], width: u32) -> Vec<u32> {
    let mut changes = Vec::with_capacity(runs.len() + 3);
    let mut pos = 0u32;
    let mut prev_black = false;
    for (idx, &len) in runs.iter().enumerate() {
        let is_black = (idx & 1) != 0;
        if len > 0 && is_black != prev_black {
            changes.push(pos);
            prev_black = is_black;
        }
        pos = pos.saturating_add(len).min(width);
    }
    changes.push(width);
    changes.push(width);
    changes.push(width);
    changes
}

fn next_b1_b2(
    changes: &[u32],
    cursor: &mut usize,
    a0: u32,
    a0_neg1: bool,
    color: bool,
) -> (u32, u32) {
    if a0_neg1 {
        *cursor = 0;
    } else {
        while *cursor > 0 && changes[*cursor - 1] > a0 {
            *cursor -= 1;
        }
    }
    while *cursor < changes.len() - 2 {
        let pos = changes[*cursor];
        if (a0_neg1 || pos > a0) && ((*cursor & 1) == usize::from(color)) {
            break;
        }
        *cursor += 1;
    }
    (changes[*cursor], changes[*cursor + 1])
}

#[derive(Clone, Copy)]
enum Mode2D {
    V0,
    Vr(i32),
    Vl(i32),
    Pass,
    Horizontal,
    Uncompressed,
    EolPrefix,
    Bad,
}

fn read_2d_mode(
    reader: &mut BitReader<'_>,
    allow_uncompressed: bool,
) -> core::result::Result<Mode2D, DecodeStatus> {
    let Some(b0) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b0 == 1 {
        return Ok(Mode2D::V0);
    }
    let Some(b1) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b1 == 1 {
        let Some(b2) = reader.read_bit() else {
            return Err(DecodeStatus::Eof);
        };
        return Ok(if b2 == 1 {
            Mode2D::Vr(1)
        } else {
            Mode2D::Vl(1)
        });
    }
    let Some(b2) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b2 == 1 {
        return Ok(Mode2D::Horizontal);
    }
    let Some(b3) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b3 == 1 {
        return Ok(Mode2D::Pass);
    }
    let Some(b4) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b4 == 1 {
        let Some(b5) = reader.read_bit() else {
            return Err(DecodeStatus::Eof);
        };
        return Ok(if b5 == 1 {
            Mode2D::Vr(2)
        } else {
            Mode2D::Vl(2)
        });
    }
    let Some(b5) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b5 == 1 {
        let Some(b6) = reader.read_bit() else {
            return Err(DecodeStatus::Eof);
        };
        return Ok(if b6 == 1 {
            Mode2D::Vr(3)
        } else {
            Mode2D::Vl(3)
        });
    }
    let Some(b6) = reader.read_bit() else {
        return Err(DecodeStatus::Eof);
    };
    if b6 == 0 {
        return Ok(Mode2D::EolPrefix);
    }
    if allow_uncompressed && reader.peek_bits(3) == Some(0b111) {
        reader.bit_pos += 3;
        return Ok(Mode2D::Uncompressed);
    }
    Ok(Mode2D::Bad)
}

fn decode_2d_line(
    reader: &mut BitReader<'_>,
    width: u32,
    allow_uncompressed: bool,
    ref_changes: &[u32],
    runs: &mut Vec<u32>,
) -> DecodeStatus {
    runs.clear();
    let mut a0 = 0u32;
    let mut a0_neg1 = true;
    let mut cur_black = false;
    let mut ref_cursor = 0usize;
    let mut accum = 0u32;

    loop {
        let cur_x = if a0_neg1 { 0 } else { a0 };
        if cur_x >= width {
            push_colored_run(runs, cur_black, accum);
            return DecodeStatus::Ok;
        }
        let mode = match read_2d_mode(reader, allow_uncompressed) {
            Ok(m) => m,
            Err(s) => return s,
        };
        match mode {
            Mode2D::V0 | Mode2D::Vr(_) | Mode2D::Vl(_) => {
                let offset = match mode {
                    Mode2D::Vr(k) => k,
                    Mode2D::Vl(k) => -k,
                    _ => 0,
                };
                let (b1, _) = next_b1_b2(ref_changes, &mut ref_cursor, a0, a0_neg1, cur_black);
                let a1_i64 = i64::from(b1) + i64::from(offset);
                if a1_i64 < i64::from(cur_x) || a1_i64 > i64::from(width) {
                    return DecodeStatus::Bad;
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let a1 = a1_i64 as u32;
                push_colored_run(runs, cur_black, accum + (a1 - cur_x));
                accum = 0;
                a0 = a1;
                a0_neg1 = false;
                cur_black = !cur_black;
            }
            Mode2D::Pass => {
                let (_, b2) = next_b1_b2(ref_changes, &mut ref_cursor, a0, a0_neg1, cur_black);
                accum += b2 - cur_x;
                a0 = b2;
                a0_neg1 = false;
            }
            Mode2D::Horizontal => {
                let r1 = match decode_1d_run(reader, cur_black, width - cur_x) {
                    Ok(v) => v,
                    Err(s) => return s,
                };
                let after_r1 = cur_x + r1;
                let r2 = match decode_1d_run(reader, !cur_black, width - after_r1) {
                    Ok(v) => v,
                    Err(s) => return s,
                };
                push_colored_run(runs, cur_black, accum + r1);
                push_colored_run(runs, !cur_black, r2);
                accum = 0;
                a0 = after_r1 + r2;
                a0_neg1 = false;
            }
            Mode2D::Uncompressed => {
                push_colored_run(runs, cur_black, accum);
                accum = 0;
                match decode_uncompressed_segment(reader, cur_x, width, runs) {
                    Ok((nx, next_black)) => {
                        a0 = nx;
                        a0_neg1 = false;
                        cur_black = next_black;
                    }
                    Err(s) => return s,
                }
            }
            Mode2D::EolPrefix => return DecodeStatus::Eof,
            Mode2D::Bad => return DecodeStatus::Bad,
        }
    }
}

fn fill_runs_msb(dst: &mut [u8], runs: &[u32], width: u32, invert: bool) {
    dst.fill(if invert { 0xFF } else { 0x00 });
    let mut x = 0usize;
    let max_x = width as usize;
    let mut black = false;
    for &len in runs {
        let end = x.saturating_add(len as usize).min(max_x);
        if black {
            for px in x..end {
                let byte = &mut dst[px >> 3];
                let mask = 0x80u8 >> (px & 7);
                if invert {
                    *byte &= !mask;
                } else {
                    *byte |= mask;
                }
            }
        }
        x = end;
        if x >= max_x {
            break;
        }
        black = !black;
    }
}

/// Appends a decoded row to `out` while checking memory limits (exposed for integration tests).
#[doc(hidden)]
pub fn push_bounded_row(out: &mut Vec<u8>, row: &[u8], max_bytes: u64) -> Result<(), String> {
    let next_len = out
        .len()
        .checked_add(row.len())
        .ok_or("decoded fax byte count overflows usize")?;
    let next_u64 = u64::try_from(next_len).unwrap_or(u64::MAX);
    if max_bytes > 0 && next_u64 > max_bytes {
        return Err(format!(
            "decoded fax output ({next_u64} bytes) exceeds {max_bytes}-byte CLI memory limit"
        ));
    }
    if next_len > out.capacity() {
        let extra = (out.len().max(row.len() * 16)).max(row.len());
        let target_add = if max_bytes > 0 {
            usize::try_from(max_bytes)
                .unwrap_or(usize::MAX)
                .saturating_sub(out.len())
                .min(extra)
                .max(row.len())
        } else {
            extra
        };
        if out.try_reserve(target_add).is_err() && out.try_reserve_exact(row.len()).is_err() {
            return Err(format!("allocation of {next_len} bytes failed"));
        }
    }
    out.extend_from_slice(row);
    Ok(())
}

/// Increments row count with overflow check (exposed for integration tests).
#[doc(hidden)]
pub fn inc_fax_row(rows: &mut u32) -> Result<(), String> {
    *rows = rows.checked_add(1).ok_or("fax row count overflows u32")?;
    Ok(())
}

/// Consumes trailing RTC tag after EOL if followed by another EOL or zero padding.
#[doc(hidden)]
pub fn consume_trailing_rtc_tag(reader: &mut BitReader<'_>) {
    let after_eol = reader.bit_pos;
    if reader.read_bit() == Some(1) {
        let check = reader.bit_pos;
        let next_is_eol = reader.consume_eol();
        let tail_pad = next_is_eol || reader.remaining_is_all_zero();
        reader.bit_pos = check;
        if !tail_pad {
            reader.bit_pos = after_eol;
        }
    } else {
        reader.bit_pos = after_eol;
    }
}

/// Decodes raw CCITT Group 3/4 fax bytes into normalized MSB-first `MinIsWhite` 1-bit scanlines.
pub fn decode_raw_fax(data: &[u8], params: RawFaxParams) -> Result<RawFaxResult, String> {
    if params.width == 0 {
        return Err("raw fax width must be > 0".to_owned());
    }
    let row_bytes = (params.width as usize).div_ceil(8);
    let max_bytes = if params.max_mem_bytes == 0 {
        DEFAULT_CLI_MAX_MEM_BYTES
    } else {
        params.max_mem_bytes
    };
    let scratch_total = checked_mul_msg(row_bytes, 2, "fax row buffer size overflows usize")?;
    let mut scratch = alloc_budgeted_bytes_capped(max_bytes, scratch_total)?;
    let (prev_good, row_buf) = scratch.split_at_mut(row_bytes);

    let mut reader = BitReader::new(data, params.msb_first);
    let mut out = Vec::new();
    let mut rows = 0u32;
    let mut bad_rows = 0u32;
    let mut cur_bad = 0u32;
    let mut max_consecutive_bad = 0u32;
    let mut runs = Vec::new();
    let mut prev_runs = vec![params.width];

    match params.encoding {
        RawFaxEncoding::Group4 => {
            while reader.remaining() >= 4 {
                let saved = reader.bit_pos;
                if reader.consume_eol() {
                    // EOFB or trailing EOLs
                    break;
                }
                reader.bit_pos = saved;
                let ref_changes = build_changes(&prev_runs, params.width);
                match decode_2d_line(
                    &mut reader,
                    params.width,
                    params.allow_uncompressed,
                    &ref_changes,
                    &mut runs,
                ) {
                    DecodeStatus::Ok => {
                        fill_runs_msb(row_buf, &runs, params.width, params.invert_black_is_zero);
                        push_bounded_row(&mut out, row_buf, max_bytes)?;
                        prev_runs.clone_from(&runs);
                        inc_fax_row(&mut rows)?;
                    }
                    DecodeStatus::Eof | DecodeStatus::Bad => break,
                }
            }
        }
        RawFaxEncoding::Group3_1D | RawFaxEncoding::Group3_2D => {
            let is_2d = params.encoding == RawFaxEncoding::Group3_2D;
            let mut consecutive_empty_eols = 0u32;
            // Sync to initial EOL if present.
            if !reader.consume_eol() && !reader.sync_to_eol() {
                reader.bit_pos = 0;
            }
            while reader.remaining() > 0 {
                let saved = reader.bit_pos;
                if reader.consume_eol() {
                    if is_2d {
                        consume_trailing_rtc_tag(&mut reader);
                    }
                    consecutive_empty_eols += 1;
                    if consecutive_empty_eols >= 5 || reader.remaining_is_all_zero() {
                        break;
                    }
                    continue;
                }
                if is_2d {
                    let before_tag = reader.bit_pos;
                    if reader.read_bit() == Some(1) {
                        if reader.consume_eol() {
                            consume_trailing_rtc_tag(&mut reader);
                            consecutive_empty_eols += 1;
                            if consecutive_empty_eols >= 5 || reader.remaining_is_all_zero() {
                                break;
                            }
                            continue;
                        }
                        reader.bit_pos = before_tag;
                    } else {
                        reader.bit_pos = before_tag;
                    }
                }
                consecutive_empty_eols = 0;
                reader.bit_pos = saved;

                // `while reader.remaining() > 0` and restored `bit_pos` guarantee one bit remains.
                let is_1d = !is_2d || reader.read_bit() == Some(1);

                let status = if is_1d {
                    decode_1d_line(
                        &mut reader,
                        params.width,
                        params.allow_uncompressed,
                        &mut runs,
                    )
                } else {
                    let ref_changes = build_changes(&prev_runs, params.width);
                    decode_2d_line(
                        &mut reader,
                        params.width,
                        params.allow_uncompressed,
                        &ref_changes,
                        &mut runs,
                    )
                };

                match status {
                    DecodeStatus::Ok => {
                        fill_runs_msb(row_buf, &runs, params.width, params.invert_black_is_zero);
                        push_bounded_row(&mut out, row_buf, max_bytes)?;
                        prev_good.copy_from_slice(row_buf);
                        prev_runs.clone_from(&runs);
                        inc_fax_row(&mut rows)?;
                        cur_bad = 0;
                        let _ = reader.consume_eol();
                        if params.eol_aligned {
                            reader.align_byte();
                        }
                    }
                    DecodeStatus::Eof => break,
                    DecodeStatus::Bad => {
                        bad_rows += 1;
                        cur_bad += 1;
                        max_consecutive_bad = max_consecutive_bad.max(cur_bad);
                        push_bounded_row(&mut out, prev_good, max_bytes)?;
                        inc_fax_row(&mut rows)?;
                        if !reader.sync_to_eol() {
                            break;
                        }
                    }
                }
            }
        }
    }

    Ok(RawFaxResult {
        data: out,
        rows,
        bad_rows,
        max_consecutive_bad,
    })
}
