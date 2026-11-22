// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.81 marker definitions, quantization/Huffman tables, and abbreviated table streams.

use crate::error::{JpegError, Result};

/// Start Of Frame 0: Baseline DCT (8-bit).
pub const MARKER_SOF0: u8 = 0xC0;
/// Start Of Frame 1: Extended sequential DCT (8-bit or 12-bit).
pub const MARKER_SOF1: u8 = 0xC1;
/// Start Of Frame 2: Progressive DCT (8-bit or 12-bit).
pub const MARKER_SOF2: u8 = 0xC2;
/// Start Of Frame 3: Lossless sequential (2..=16-bit).
pub const MARKER_SOF3: u8 = 0xC3;
/// Define Huffman Table.
pub const MARKER_DHT: u8 = 0xC4;
/// Start Of Frame 5: Differential sequential DCT (unsupported).
pub const MARKER_SOF5: u8 = 0xC5;
/// Start Of Frame 6: Differential progressive DCT (unsupported).
pub const MARKER_SOF6: u8 = 0xC6;
/// Start Of Frame 7: Differential lossless (unsupported).
pub const MARKER_SOF7: u8 = 0xC7;
/// Reserved JPEG extension marker.
pub const MARKER_JPG: u8 = 0xC8;
/// Start Of Frame 9: Extended sequential arithmetic DCT (unsupported).
pub const MARKER_SOF9: u8 = 0xC9;
/// Start Of Frame 10: Progressive arithmetic DCT (unsupported).
pub const MARKER_SOF10: u8 = 0xCA;
/// Start Of Frame 11: Lossless arithmetic (unsupported).
pub const MARKER_SOF11: u8 = 0xCB;
/// Define Arithmetic Conditioning Table (unsupported).
pub const MARKER_DAC: u8 = 0xCC;
/// Start Of Frame 13: Differential sequential arithmetic (unsupported).
pub const MARKER_SOF13: u8 = 0xCD;
/// Start Of Frame 14: Differential progressive arithmetic (unsupported).
pub const MARKER_SOF14: u8 = 0xCE;
/// Start Of Frame 15: Differential lossless arithmetic (unsupported).
pub const MARKER_SOF15: u8 = 0xCF;
/// Restart marker 0 (`RST0`).
pub const MARKER_RST0: u8 = 0xD0;
/// Restart marker 7 (`RST7`).
pub const MARKER_RST7: u8 = 0xD7;
/// Start Of Image (`SOI`).
pub const MARKER_SOI: u8 = 0xD8;
/// End Of Image (`EOI`).
pub const MARKER_EOI: u8 = 0xD9;
/// Start Of Scan (`SOS`).
pub const MARKER_SOS: u8 = 0xDA;
/// Define Quantization Table (`DQT`).
pub const MARKER_DQT: u8 = 0xDB;
/// Define Number of Lines (`DNL`).
pub const MARKER_DNL: u8 = 0xDC;
/// Define Restart Interval (`DRI`).
pub const MARKER_DRI: u8 = 0xDD;
/// Define Hierarchical Progression (`DHP`).
pub const MARKER_DHP: u8 = 0xDE;
/// Expand Reference Components (`EXP`).
pub const MARKER_EXP: u8 = 0xDF;
/// Application data 0 (`APP0`, JFIF).
pub const MARKER_APP0: u8 = 0xE0;
/// Application data 14 (`APP14`, Adobe).
pub const MARKER_APP14: u8 = 0xEE;
/// Application data 15 (`APP15`).
pub const MARKER_APP15: u8 = 0xEF;
/// Comment (`COM`).
pub const MARKER_COM: u8 = 0xFE;
/// Temporary private use in arithmetic coding (`TEM`).
pub const MARKER_TEM: u8 = 0x01;

/// Mapping from zigzag index (`0..64`) to natural row-major 8x8 index (`0..64`).
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Mapping from natural row-major 8x8 index (`0..64`) to zigzag index (`0..64`).
pub const NATURAL_TO_ZIGZAG: [usize; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// Standard ITU-T T.81 Table K.1 luminance quantization table (natural order).
pub const STD_LUMA_QUANT: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Standard ITU-T T.81 Table K.2 chrominance quantization table (natural order).
pub const STD_CHROMA_QUANT: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Standard ITU-T T.81 Table K.3 DC luminance Huffman bit lengths.
pub const STD_DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
/// Standard ITU-T T.81 Table K.3 DC luminance Huffman values.
pub const STD_DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// Standard ITU-T T.81 Table K.4 DC chrominance Huffman bit lengths.
pub const STD_DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
/// Standard ITU-T T.81 Table K.4 DC chrominance Huffman values.
pub const STD_DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// Extended 12-bit DCT DC Huffman bit lengths covering categories `0..=15` (`T.81` Table F.1).
pub const EXT_DC_BITS_12BIT: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0];
/// Extended 12-bit DCT DC Huffman values covering categories `0..=15` (`T.81` Table F.1).
pub const EXT_DC_VALS_12BIT: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Lossless `SOF3` DC Huffman bit lengths covering categories `0..=16`.
pub const LOSSLESS_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
/// Lossless `SOF3` DC Huffman values covering categories `0..=16`.
pub const LOSSLESS_DC_VALS: [u8; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

/// Extended 16-bit lossless DC Huffman bit lengths covering categories `0..=16`.
pub const EXT_DC_BITS: [u8; 16] = LOSSLESS_DC_BITS;
/// Extended 16-bit lossless DC Huffman values covering categories `0..=16`.
pub const EXT_DC_VALS: [u8; 17] = LOSSLESS_DC_VALS;

/// Standard ITU-T T.81 Table K.5 AC luminance Huffman bit lengths.
pub const STD_AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
/// Standard ITU-T T.81 Table K.5 AC luminance Huffman values.
pub const STD_AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Standard ITU-T T.81 Table K.6 AC chrominance Huffman bit lengths.
pub const STD_AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
/// Standard ITU-T T.81 Table K.6 AC chrominance Huffman values.
pub const STD_AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Frame coding process identified by `SOF0..=SOF3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SofKind {
    /// `SOF0`: Baseline sequential DCT (8-bit).
    Baseline,
    /// `SOF1`: Extended sequential DCT (8-bit or 12-bit).
    ExtendedSequential,
    /// `SOF2`: Progressive DCT (8-bit or 12-bit).
    Progressive,
    /// `SOF3`: Lossless sequential (2..=16-bit).
    Lossless,
}

impl SofKind {
    /// Parse [`SofKind`] from a marker byte, or return `None` for non-supported SOF markers.
    #[must_use]
    pub const fn from_marker(marker: u8) -> Option<Self> {
        match marker {
            MARKER_SOF0 => Some(Self::Baseline),
            MARKER_SOF1 => Some(Self::ExtendedSequential),
            MARKER_SOF2 => Some(Self::Progressive),
            MARKER_SOF3 => Some(Self::Lossless),
            _ => None,
        }
    }

    /// Return the ITU-T T.81 marker byte for this frame kind.
    #[must_use]
    pub const fn to_marker(self) -> u8 {
        match self {
            Self::Baseline => MARKER_SOF0,
            Self::ExtendedSequential => MARKER_SOF1,
            Self::Progressive => MARKER_SOF2,
            Self::Lossless => MARKER_SOF3,
        }
    }

    /// Return `true` if this is lossless `SOF3` mode.
    #[must_use]
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::Lossless)
    }

    /// Return `true` if this is progressive `SOF2` mode.
    #[must_use]
    pub const fn is_progressive(self) -> bool {
        matches!(self, Self::Progressive)
    }
}

/// Component specification from a `SOF` marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentSpec {
    /// Component identifier (`0..=255`).
    pub id: u8,
    /// Horizontal sampling factor (`1..=4`).
    pub h_samp: u8,
    /// Vertical sampling factor (`1..=4`).
    pub v_samp: u8,
    /// Quantization table selector (`0..=3`, unused in lossless mode).
    pub quant_tbl_no: u8,
}

/// Parsed `SOF` frame header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeader {
    /// Coding mode (`SOF0`, `SOF1`, `SOF2`, or `SOF3`).
    pub kind: SofKind,
    /// Sample precision in bits (`8` or `12` for DCT; `2..=16` for Lossless).
    pub precision: u8,
    /// Image height in pixels (`0` if deferred to `DNL`).
    pub height: u16,
    /// Image width in pixels.
    pub width: u16,
    /// Component specifications.
    pub components: Vec<ComponentSpec>,
}

/// Single component entry in a `SOS` scan header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanComponentSpec {
    /// Index into `FrameHeader::components`.
    pub comp_idx: usize,
    /// DC (or lossless) Huffman table selector (`0..=3`).
    pub dc_tbl_no: u8,
    /// AC Huffman table selector (`0..=3`).
    pub ac_tbl_no: u8,
}

/// Parsed `SOS` scan header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanHeader {
    /// Components present in this scan (`1..=4`).
    pub components: Vec<ScanComponentSpec>,
    /// Start of spectral selection (DCT) or predictor selection value `1..=7` (Lossless).
    pub ss: u8,
    /// End of spectral selection (DCT) or `0` (Lossless).
    pub se: u8,
    /// Successive approximation high bit (`0` if first scan or non-progressive).
    pub ah: u8,
    /// Successive approximation low bit (`Al`) or lossless point transform (`Pt`).
    pub al: u8,
}

/// JFIF `APP0` header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JfifInfo {
    /// JFIF major version (usually `1`).
    pub version_major: u8,
    /// JFIF minor version (usually `1` or `2`).
    pub version_minor: u8,
    /// Pixel density unit (`0` = aspect ratio, `1` = DPI, `2` = DPCM).
    pub density_unit: u8,
    /// Horizontal pixel density.
    pub x_density: u16,
    /// Vertical pixel density.
    pub y_density: u16,
}

/// Adobe `APP14` header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdobeInfo {
    /// Adobe marker version (usually `100`).
    pub version: u16,
    /// Adobe `flags0`.
    pub flags0: u16,
    /// Adobe `flags1`.
    pub flags1: u16,
    /// Color transform code (`0` = unknown/RGB/CMYK, `1` = YCbCr, `2` = YCCK).
    pub color_transform: u8,
}

/// Quantization table stored in natural row-major 8x8 order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantTable {
    /// Quantization values in natural row-major 8x8 order.
    pub values: [u16; 64],
}

impl QuantTable {
    /// Construct a scaled quantization table matching IJG `jpeg_quality_scaling` semantics.
    #[must_use]
    pub fn scaled(base: &[u16; 64], quality: u8, force_baseline: bool) -> Self {
        let q = i32::from(quality.clamp(1, 100));
        let scale_factor = if q < 50 { 5000 / q } else { 200 - q * 2 };
        let max_val = if force_baseline { 255 } else { 32767 };
        let mut values = [0u16; 64];
        for (dst, &src) in values.iter_mut().zip(base.iter()) {
            let scaled = (i32::from(src) * scale_factor + 50) / 100;
            let clamped = scaled.clamp(1, max_val);
            *dst = u16::try_from(clamped).unwrap_or(32767);
        }
        Self { values }
    }

    /// Return `true` if any entry exceeds 255, requiring 16-bit `DQT` (`Pq = 1`).
    #[must_use]
    pub fn needs_16bit(&self) -> bool {
        self.values.iter().any(|&v| v > 255)
    }
}

/// Specification of one JPEG Huffman table (`BITS` and `HUFFVAL`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuffTableSpec {
    /// Number of codes of length `1..=16` (`bits[k - 1]` = count for length `k`).
    pub bits: [u8; 16],
    /// Symbol values ordered by increasing code length.
    pub values: Vec<u8>,
}

impl HuffTableSpec {
    /// Validate that the bit-length counts and symbol list form a valid JPEG Huffman table.
    pub fn validate(&self) -> Result<()> {
        let total: usize = self.bits.iter().map(|&b| usize::from(b)).sum();
        if total > 256 {
            return Err(JpegError::InvalidDht("symbol count exceeds 256"));
        }
        if total != self.values.len() {
            return Err(JpegError::InvalidDht(
                "BITS sum does not match HUFFVAL length",
            ));
        }
        // Check Kraft-McMillan condition: no code prefix tree oversubscription, and at least one
        // unused code space slot remains for the all-1s codeword forbidden by T.81 §C.2.
        let mut space: u32 = 1 << 16;
        for (idx, &count) in self.bits.iter().enumerate() {
            let weight = 1u32 << (15 - idx);
            let used = u32::from(count) * weight;
            if used > space {
                return Err(JpegError::InvalidDht("oversubscribed Huffman tree"));
            }
            space -= used;
        }
        if total > 0 && space == 0 {
            return Err(JpegError::InvalidDht(
                "Huffman tree exhausts all-1s prefix reserved by T.81 §C.2",
            ));
        }
        Ok(())
    }
}

/// Bitmask selecting which tables are emitted in abbreviated `JPEGTables` or strip streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TablesMode {
    /// Include quantization (`DQT`) tables.
    pub quant: bool,
    /// Include Huffman (`DHT`) tables.
    pub huff: bool,
}

impl TablesMode {
    /// Neither `DQT` nor `DHT` tables.
    pub const NONE: Self = Self {
        quant: false,
        huff: false,
    };
    /// Only `DQT` quantization tables (`JPEGTABLESMODE_QUANT`).
    pub const QUANT: Self = Self {
        quant: true,
        huff: false,
    };
    /// Only `DHT` Huffman tables (`JPEGTABLESMODE_HUFF`).
    pub const HUFF: Self = Self {
        quant: false,
        huff: true,
    };
    /// Both `DQT` and `DHT` tables (`JPEGTABLESMODE_QUANT | JPEGTABLESMODE_HUFF`).
    pub const BOTH: Self = Self {
        quant: true,
        huff: true,
    };
}

/// Collection of active JPEG quantization, Huffman, and restart parameters.
///
/// Used both internally during decoding/encoding and externally for abbreviated
/// `TIFFTAG_JPEGTABLES` workflows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tables {
    /// Quantization tables indexed `0..=3`.
    pub quant: [Option<QuantTable>; 4],
    /// DC (or lossless) Huffman tables indexed `0..=3`.
    pub dc_huff: [Option<HuffTableSpec>; 4],
    /// AC Huffman tables indexed `0..=3`.
    pub ac_huff: [Option<HuffTableSpec>; 4],
    /// Restart interval in MCUs (`None` or `Some(0)` if unset/disabled).
    pub restart_interval: Option<u16>,
}

impl Tables {
    /// Populate standard 8-bit ITU-T T.81 Annex K quantization (at `quality`) and Huffman tables
    /// (`force_baseline = true`).
    #[must_use]
    pub fn standard_8bit(quality: u8) -> Self {
        Self::standard_8bit_with_baseline(quality, true)
    }

    /// Populate standard 8-bit ITU-T T.81 Annex K quantization (at `quality`) and Huffman tables
    /// with configurable `force_baseline` clamping (`255` when `true`, `32767` when `false`).
    #[must_use]
    pub fn standard_8bit_with_baseline(quality: u8, force_baseline: bool) -> Self {
        Self {
            quant: [
                Some(QuantTable::scaled(&STD_LUMA_QUANT, quality, force_baseline)),
                Some(QuantTable::scaled(
                    &STD_CHROMA_QUANT,
                    quality,
                    force_baseline,
                )),
                None,
                None,
            ],
            dc_huff: [
                Some(HuffTableSpec {
                    bits: STD_DC_LUMA_BITS,
                    values: STD_DC_LUMA_VALS.to_vec(),
                }),
                Some(HuffTableSpec {
                    bits: STD_DC_CHROMA_BITS,
                    values: STD_DC_CHROMA_VALS.to_vec(),
                }),
                None,
                None,
            ],
            ac_huff: [
                Some(HuffTableSpec {
                    bits: STD_AC_LUMA_BITS,
                    values: STD_AC_LUMA_VALS.to_vec(),
                }),
                Some(HuffTableSpec {
                    bits: STD_AC_CHROMA_BITS,
                    values: STD_AC_CHROMA_VALS.to_vec(),
                }),
                None,
                None,
            ],
            restart_interval: None,
        }
    }

    /// Populate extended 12-bit DCT quantization and Huffman tables covering DC categories `0..=15`
    /// and 14-bit AC magnitudes.
    #[must_use]
    pub fn standard_12bit(quality: u8) -> Self {
        static AC_12_CACHE: std::sync::OnceLock<HuffTableSpec> = std::sync::OnceLock::new();
        let ac_12 = AC_12_CACHE
            .get_or_init(|| {
                let mut ac_freqs = [0u64; 257];
                ac_freqs[0x00] = 512;
                ac_freqs[0xF0] = 32;
                for run in 0u8..=15 {
                    for size in 1u8..=14 {
                        let sym = usize::from((run << 4) | size);
                        let weight = 64u64
                            .saturating_sub(u64::from(run) * 3)
                            .saturating_sub(u64::from(size) * 3)
                            .max(1);
                        ac_freqs[sym] = weight;
                    }
                }
                crate::huffman::optimize_huffman_table(&ac_freqs)
            })
            .clone();
        let dc_12 = HuffTableSpec {
            bits: EXT_DC_BITS_12BIT,
            values: EXT_DC_VALS_12BIT.to_vec(),
        };
        Self {
            quant: [
                Some(QuantTable::scaled(&STD_LUMA_QUANT, quality, false)),
                Some(QuantTable::scaled(&STD_CHROMA_QUANT, quality, false)),
                None,
                None,
            ],
            dc_huff: [Some(dc_12.clone()), Some(dc_12), None, None],
            ac_huff: [Some(ac_12.clone()), Some(ac_12), None, None],
            restart_interval: None,
        }
    }

    /// Populate lossless `SOF3` Huffman tables covering DC/differential categories `0..=16`.
    #[must_use]
    pub fn standard_lossless() -> Self {
        let dc_ll = HuffTableSpec {
            bits: LOSSLESS_DC_BITS,
            values: LOSSLESS_DC_VALS.to_vec(),
        };
        Self {
            quant: [None, None, None, None],
            dc_huff: [Some(dc_ll.clone()), Some(dc_ll), None, None],
            ac_huff: [None, None, None, None],
            restart_interval: None,
        }
    }

    /// Merge another `Tables` set into `self`, overwriting any slots present in `other`.
    pub fn merge_from(&mut self, other: &Self) {
        for (dst, src) in self.quant.iter_mut().zip(other.quant.iter()) {
            if src.is_some() {
                *dst = *src;
            }
        }
        for (dst, src) in self.dc_huff.iter_mut().zip(other.dc_huff.iter()) {
            if let Some(tbl) = src {
                *dst = Some(tbl.clone());
            }
        }
        for (dst, src) in self.ac_huff.iter_mut().zip(other.ac_huff.iter()) {
            if let Some(tbl) = src {
                *dst = Some(tbl.clone());
            }
        }
        if let Some(ri) = other.restart_interval {
            self.restart_interval = Some(ri);
        }
    }
}

/// Cursor helper for parsing big-endian JPEG markers and payloads.
pub(crate) struct MarkerReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MarkerReader<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) const fn position(&self) -> usize {
        self.pos
    }

    pub(crate) const fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).ok_or(JpegError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    pub(crate) fn read_u16_be(&mut self) -> Result<u16> {
        let hi = self.read_u8()?;
        let lo = self.read_u8()?;
        Ok(u16::from_be_bytes([hi, lo]))
    }

    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(JpegError::UnexpectedEof)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(JpegError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_marker(&mut self) -> Result<u8> {
        let mut b = self.read_u8()?;
        if b != 0xFF {
            return Err(JpegError::InvalidMarker {
                offset: self.pos - 1,
                marker: b,
            });
        }
        // Per T.81 §B.1.1.2, any number of 0xFF fill bytes may precede the marker code.
        loop {
            b = self.read_u8()?;
            if b != 0xFF {
                break;
            }
        }
        if b == 0x00 {
            return Err(JpegError::InvalidMarker {
                offset: self.pos - 1,
                marker: b,
            });
        }
        Ok(b)
    }

    pub(crate) fn read_segment_payload(&mut self) -> Result<&'a [u8]> {
        let marker_len = usize::from(self.read_u16_be()?);
        if marker_len < 2 {
            return Err(JpegError::InvalidMarker {
                offset: self.pos - 2,
                marker: 0,
            });
        }
        self.read_bytes(marker_len - 2)
    }
}

/// Parse a `DQT` payload (which may contain multiple tables) into `tables.quant`.
pub(crate) fn parse_dqt(payload: &[u8], tables: &mut Tables) -> Result<()> {
    let _ = parse_dqt_with_strict(payload, tables, true)?;
    Ok(())
}

/// Parse a `DQT` payload with configurable zero-entry handling (`strict` rejects `q == 0`;
/// non-strict warns cleanly matching `libjpeg` `jdmarker.c`).
pub(crate) fn parse_dqt_with_strict(
    payload: &[u8],
    tables: &mut Tables,
    strict: bool,
) -> Result<usize> {
    let mut off = 0usize;
    let mut zero_warnings = 0usize;
    if payload.is_empty() {
        return Err(JpegError::InvalidDqt("empty DQT segment"));
    }
    while off < payload.len() {
        let pq_tq = payload[off];
        off += 1;
        let pq = pq_tq >> 4;
        let tq = usize::from(pq_tq & 0x0F);
        if pq > 1 {
            return Err(JpegError::InvalidDqt("invalid quantization precision Pq"));
        }
        if tq > 3 {
            return Err(JpegError::InvalidDqt("quantization table index Tq > 3"));
        }
        let elem_size = if pq == 0 { 1 } else { 2 };
        let needed = 64 * elem_size;
        let end = off
            .checked_add(needed)
            .ok_or(JpegError::InvalidDqt("DQT overflow"))?;
        let raw = payload
            .get(off..end)
            .ok_or(JpegError::InvalidDqt("truncated DQT table"))?;
        off = end;

        let mut values = [0u16; 64];
        for (zz_idx, &nat_idx) in ZIGZAG_TO_NATURAL.iter().enumerate() {
            let q = if pq == 0 {
                u16::from(raw[zz_idx])
            } else {
                u16::from_be_bytes([raw[zz_idx * 2], raw[zz_idx * 2 + 1]])
            };
            if q == 0 {
                if strict {
                    return Err(JpegError::InvalidDqt("quantization step cannot be zero"));
                }
                zero_warnings += 1;
            }
            values[nat_idx] = q;
        }
        tables.quant[tq] = Some(QuantTable { values });
    }
    Ok(zero_warnings)
}

/// Parse a `DHT` payload (which may contain multiple Huffman tables) into `tables`.
pub(crate) fn parse_dht(payload: &[u8], tables: &mut Tables) -> Result<()> {
    let mut off = 0usize;
    if payload.is_empty() {
        return Err(JpegError::InvalidDht("empty DHT segment"));
    }
    while off < payload.len() {
        let tc_th = payload[off];
        off += 1;
        let tc = tc_th >> 4;
        let th = usize::from(tc_th & 0x0F);
        if tc > 1 {
            return Err(JpegError::InvalidDht("invalid Huffman table class Tc"));
        }
        if th > 3 {
            return Err(JpegError::InvalidDht("Huffman table index Th > 3"));
        }
        let bits_end = off + 16;
        let bits_slice = payload
            .get(off..bits_end)
            .ok_or(JpegError::InvalidDht("truncated DHT BITS array"))?;
        off = bits_end;

        let mut bits = [0u8; 16];
        bits.copy_from_slice(bits_slice);
        let count: usize = bits.iter().map(|&b| usize::from(b)).sum();
        if count > 256 {
            return Err(JpegError::InvalidDht("DHT symbol count exceeds 256"));
        }
        let vals_end = off + count;
        let vals_slice = payload
            .get(off..vals_end)
            .ok_or(JpegError::InvalidDht("truncated DHT HUFFVAL array"))?;
        off = vals_end;

        let spec = HuffTableSpec {
            bits,
            values: vals_slice.to_vec(),
        };
        spec.validate()?;
        if tc == 0 {
            tables.dc_huff[th] = Some(spec);
        } else {
            tables.ac_huff[th] = Some(spec);
        }
    }
    Ok(())
}

/// Parse a `DRI` payload returning the restart interval in MCUs.
pub(crate) fn parse_dri(payload: &[u8]) -> Result<u16> {
    if payload.len() != 2 {
        return Err(JpegError::InvalidMarker {
            offset: 0,
            marker: MARKER_DRI,
        });
    }
    Ok(u16::from_be_bytes([payload[0], payload[1]]))
}

/// Parse a `SOFn` payload into a [`FrameHeader`].
pub(crate) fn parse_sof(
    kind: SofKind,
    payload: &[u8],
    max_components: usize,
) -> Result<FrameHeader> {
    if payload.len() < 6 {
        return Err(JpegError::InvalidSof("truncated SOF header"));
    }
    let precision = payload[0];
    match kind {
        SofKind::Baseline => {
            if precision != 8 {
                return Err(JpegError::InvalidSof("SOF0 baseline precision must be 8"));
            }
        }
        SofKind::ExtendedSequential | SofKind::Progressive => {
            if precision != 8 && precision != 12 {
                return Err(JpegError::InvalidSof("DCT precision must be 8 or 12 bits"));
            }
        }
        SofKind::Lossless => {
            if !(2..=16).contains(&precision) {
                return Err(JpegError::InvalidSof(
                    "SOF3 lossless precision must be 2..=16 bits",
                ));
            }
        }
    }

    let height = u16::from_be_bytes([payload[1], payload[2]]);
    let width = u16::from_be_bytes([payload[3], payload[4]]);
    let num_comp = usize::from(payload[5]);
    if num_comp == 0 || num_comp > max_components {
        return Err(JpegError::InvalidSof("invalid component count in SOF"));
    }
    if payload.len() != 6 + num_comp * 3 {
        return Err(JpegError::InvalidSof("SOF payload length mismatch"));
    }

    let mut components = Vec::with_capacity(num_comp);
    for i in 0..num_comp {
        let base = 6 + i * 3;
        let id = payload[base];
        let samp = payload[base + 1];
        let h_samp = samp >> 4;
        let v_samp = samp & 0x0F;
        let quant_tbl_no = payload[base + 2];
        if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) {
            return Err(JpegError::InvalidSof(
                "sampling factor outside valid 1..=4 range",
            ));
        }
        if !kind.is_lossless() && quant_tbl_no > 3 {
            return Err(JpegError::InvalidSof(
                "quantization table selector must be 0..=3",
            ));
        }
        if components.iter().any(|c: &ComponentSpec| c.id == id) {
            return Err(JpegError::InvalidSof("duplicate component ID in SOF"));
        }
        components.push(ComponentSpec {
            id,
            h_samp,
            v_samp,
            quant_tbl_no,
        });
    }

    Ok(FrameHeader {
        kind,
        precision,
        height,
        width,
        components,
    })
}

/// Parse an `SOS` payload against a previously parsed [`FrameHeader`].
pub(crate) fn parse_sos(payload: &[u8], frame: &FrameHeader) -> Result<ScanHeader> {
    if payload.len() < 4 {
        return Err(JpegError::InvalidSos("truncated SOS header"));
    }
    let ns = usize::from(payload[0]);
    if ns == 0 || ns > 4 || ns > frame.components.len() {
        return Err(JpegError::InvalidSos("invalid scan component count Ns"));
    }
    if payload.len() != 1 + ns * 2 + 3 {
        return Err(JpegError::InvalidSos("SOS payload length mismatch"));
    }

    let mut components = Vec::with_capacity(ns);
    for i in 0..ns {
        let cs = payload[1 + i * 2];
        let td_ta = payload[2 + i * 2];
        let dc_tbl_no = td_ta >> 4;
        let ac_tbl_no = td_ta & 0x0F;
        if dc_tbl_no > 3 || ac_tbl_no > 3 {
            return Err(JpegError::InvalidSos("Huffman table selector exceeds 3"));
        }
        if matches!(frame.kind, SofKind::Baseline) && (dc_tbl_no > 1 || ac_tbl_no > 1) {
            return Err(JpegError::InvalidSos(
                "baseline SOF0 only permits Huffman table selectors 0..=1",
            ));
        }
        let comp_idx = frame
            .components
            .iter()
            .position(|c| c.id == cs)
            .ok_or(JpegError::InvalidSos("SOS references unknown component ID"))?;
        if components
            .iter()
            .any(|sc: &ScanComponentSpec| sc.comp_idx == comp_idx)
        {
            return Err(JpegError::InvalidSos("duplicate component in SOS"));
        }
        components.push(ScanComponentSpec {
            comp_idx,
            dc_tbl_no,
            ac_tbl_no,
        });
    }

    let tail = &payload[1 + ns * 2..];
    let ss = tail[0];
    let se = tail[1];
    let ah = tail[2] >> 4;
    let al = tail[2] & 0x0F;

    match frame.kind {
        SofKind::Baseline | SofKind::ExtendedSequential => {
            if ss != 0 || se != 63 || ah != 0 || al != 0 {
                return Err(JpegError::InvalidSos(
                    "sequential scan must have Ss=0, Se=63, Ah=0, Al=0",
                ));
            }
        }
        SofKind::Progressive => {
            if ss > 63 || se > 63 || ss > se {
                return Err(JpegError::InvalidSos(
                    "progressive spectral selection Ss/Se out of range",
                ));
            }
            if ss == 0 && se != 0 {
                return Err(JpegError::InvalidSos(
                    "progressive DC scan must have Ss=0 and Se=0",
                ));
            }
            if ss > 0 && ns != 1 {
                return Err(JpegError::InvalidSos(
                    "progressive AC scan must contain exactly 1 component",
                ));
            }
            if ah > 13 || al > 13 {
                return Err(JpegError::InvalidSos(
                    "progressive Ah/Al bit position exceeds 13",
                ));
            }
            if ah != 0 && ah != al + 1 {
                return Err(JpegError::InvalidSos(
                    "progressive refinement scan must have Ah == Al + 1",
                ));
            }
        }
        SofKind::Lossless => {
            if !(1..=7).contains(&ss) || se != 0 || ah != 0 || al >= frame.precision {
                return Err(JpegError::InvalidSos(
                    "lossless scan parameters (predictor Ss / Pt) out of range",
                ));
            }
        }
    }

    // ITU-T T.81 §B.2.3: total blocks in an interleaved MCU must be <= 10.
    if ns > 1 && !frame.kind.is_lossless() {
        let mut mcu_blocks = 0usize;
        for sc in &components {
            let c = &frame.components[sc.comp_idx];
            mcu_blocks += usize::from(c.h_samp) * usize::from(c.v_samp);
        }
        if mcu_blocks > 10 {
            return Err(JpegError::InvalidSos(
                "interleaved scan exceeds 10 blocks per MCU",
            ));
        }
    }

    Ok(ScanHeader {
        components,
        ss,
        se,
        ah,
        al,
    })
}

/// Parse optional JFIF `APP0` payload.
#[must_use]
pub(crate) fn parse_app0_jfif(payload: &[u8]) -> Option<JfifInfo> {
    if payload.len() >= 14 && &payload[0..5] == b"JFIF\0" {
        Some(JfifInfo {
            version_major: payload[5],
            version_minor: payload[6],
            density_unit: payload[7],
            x_density: u16::from_be_bytes([payload[8], payload[9]]),
            y_density: u16::from_be_bytes([payload[10], payload[11]]),
        })
    } else {
        None
    }
}

/// Parse optional Adobe `APP14` payload.
#[must_use]
pub(crate) fn parse_app14_adobe(payload: &[u8]) -> Option<AdobeInfo> {
    if payload.len() >= 12 && &payload[0..5] == b"Adobe" {
        Some(AdobeInfo {
            version: u16::from_be_bytes([payload[5], payload[6]]),
            flags0: u16::from_be_bytes([payload[7], payload[8]]),
            flags1: u16::from_be_bytes([payload[9], payload[10]]),
            color_transform: payload[11],
        })
    } else {
        None
    }
}

/// Parse an abbreviated JPEG tables-only datastream (such as `TIFFTAG_JPEGTABLES`).
///
/// Accepts `SOI` + `DQT` / `DHT` / `DRI` / `APPn` / `COM` + `EOI` (or end of slice).
pub fn parse_tables_stream(data: &[u8]) -> Result<Tables> {
    let mut reader = MarkerReader::new(data);
    let mut tables = Tables::default();
    if reader.is_eof() {
        return Err(JpegError::UnexpectedEof);
    }
    let first = reader.read_marker()?;
    if first != MARKER_SOI {
        return Err(JpegError::InvalidMarker {
            offset: 0,
            marker: first,
        });
    }
    while !reader.is_eof() {
        let marker = reader.read_marker()?;
        match marker {
            MARKER_EOI => return Ok(tables),
            MARKER_DQT => {
                let payload = reader.read_segment_payload()?;
                parse_dqt(payload, &mut tables)?;
            }
            MARKER_DHT => {
                let payload = reader.read_segment_payload()?;
                parse_dht(payload, &mut tables)?;
            }
            MARKER_DRI => {
                let payload = reader.read_segment_payload()?;
                tables.restart_interval = Some(parse_dri(payload)?);
            }
            MARKER_APP0..=MARKER_APP15 | MARKER_COM => {
                let _ = reader.read_segment_payload()?;
            }
            MARKER_TEM => {}
            _ => {
                return Err(JpegError::InvalidMarker {
                    offset: reader.position() - 1,
                    marker,
                });
            }
        }
    }
    Ok(tables)
}

/// Write a `DQT` marker segment for all defined quantization tables in `tables`.
pub(crate) fn write_dqt_markers(out: &mut Vec<u8>, tables: &Tables) {
    for (idx, q_opt) in tables.quant.iter().enumerate() {
        let Some(q) = q_opt else {
            continue;
        };
        let is_16 = q.needs_16bit();
        let len = if is_16 { 2 + 1 + 128 } else { 2 + 1 + 64 };
        out.push(0xFF);
        out.push(MARKER_DQT);
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.push(((u8::from(is_16)) << 4) | (idx as u8));
        for &nat_idx in &ZIGZAG_TO_NATURAL {
            let val = q.values[nat_idx];
            if is_16 {
                out.extend_from_slice(&val.to_be_bytes());
            } else {
                out.push(val as u8);
            }
        }
    }
}

/// Write a `DHT` marker segment for one Huffman table (`tc`: `0` = DC, `1` = AC).
pub(crate) fn write_dht_marker(out: &mut Vec<u8>, tc: u8, th: u8, spec: &HuffTableSpec) {
    let seg_len = 2 + 1 + 16 + spec.values.len();
    out.push(0xFF);
    out.push(MARKER_DHT);
    out.extend_from_slice(&(seg_len as u16).to_be_bytes());
    out.push((tc << 4) | (th & 0x0F));
    out.extend_from_slice(&spec.bits);
    out.extend_from_slice(&spec.values);
}

/// Write all defined `DHT` marker segments from `tables`.
pub(crate) fn write_dht_markers(out: &mut Vec<u8>, tables: &Tables) {
    for (idx, spec_opt) in tables.dc_huff.iter().enumerate() {
        if let Some(spec) = spec_opt {
            write_dht_marker(out, 0, idx as u8, spec);
        }
    }
    for (idx, spec_opt) in tables.ac_huff.iter().enumerate() {
        if let Some(spec) = spec_opt {
            write_dht_marker(out, 1, idx as u8, spec);
        }
    }
}

/// Emit an abbreviated tables-only JPEG stream (`SOI` + optional `DQT` + optional `DHT` + `EOI`).
pub fn write_tables_stream(tables: &Tables, mode: TablesMode) -> Result<Vec<u8>> {
    for q in tables.quant.iter().flatten() {
        if q.values.contains(&0) {
            return Err(JpegError::InvalidDqt("quantization step cannot be zero"));
        }
    }
    for spec in tables.dc_huff.iter().chain(tables.ac_huff.iter()).flatten() {
        spec.validate()?;
    }
    let mut out = Vec::with_capacity(640);
    out.push(0xFF);
    out.push(MARKER_SOI);
    if mode.quant {
        write_dqt_markers(&mut out, tables);
    }
    if mode.huff {
        write_dht_markers(&mut out, tables);
    }
    if let Some(ri) = tables.restart_interval.filter(|&v| v > 0) {
        out.push(0xFF);
        out.push(MARKER_DRI);
        out.extend_from_slice(&4u16.to_be_bytes());
        out.extend_from_slice(&ri.to_be_bytes());
    }
    out.push(0xFF);
    out.push(MARKER_EOI);
    Ok(out)
}
