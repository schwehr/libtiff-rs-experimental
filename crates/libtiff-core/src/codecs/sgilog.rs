// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! SGI Log-Luminance (`SGILog = 34676`, `SGILog24 = 34677`) HDR codecs and
//! CIE `(u', v', L)` colorimetry conversion helpers (`LogL16*`, `LogL10*`,
//! `uv_*`, `LogLuv24*`, `LogLuv32*`, `XYZtoRGB24`).

use crate::common::{ByteOrder, Photometric, Result, TiffError, compression};

/// `TIFFTAG_SGILOGDATAFMT` (`65560`) user raster data format.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SgiLogDataFmt {
    /// IEEE `f32` (`Y` for `LogL`, `[X, Y, Z]` for `LogLuv`, `SGILOGDATAFMT_FLOAT = 0`).
    #[default]
    Float = 0,
    /// 16-bit unsigned integer (`L16` for `LogL`, `[L16, u15, v15]` for `LogLuv`, `SGILOGDATAFMT_16BIT = 1`).
    SixteenBit = 1,
    /// Raw packed 32-bit (`LogLuv32`/`LogLuv24` in low 24 bits, `SGILOGDATAFMT_RAW = 2`).
    Raw = 2,
    /// 8-bit unsigned integer (`Y->8bit` for `LogL`, `[R, G, B]` for `LogLuv`, `SGILOGDATAFMT_8BIT = 3`).
    EightBit = 3,
}

impl SgiLogDataFmt {
    /// Parses a numeric `TIFFTAG_SGILOGDATAFMT` code.
    pub fn from_i32(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(Self::Float),
            1 => Ok(Self::SixteenBit),
            2 => Ok(Self::Raw),
            3 => Ok(Self::EightBit),
            _ => Err(TiffError::InvalidParameter(format!(
                "invalid SgiLogDataFmt value {raw}"
            ))),
        }
    }

    /// Returns the numeric `TIFFTAG_SGILOGDATAFMT` constant.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// `TIFFTAG_SGILOGENCODE` (`65561`) encoding dithering mode.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SgiLogEncode {
    /// Direct rounding without dithering (`SGILOGENCODE_NODITHER = 0`).
    #[default]
    NoDither = 0,
    /// Randomized dithering to suppress banding (`SGILOGENCODE_RANDITHER = 1`).
    RanDither = 1,
}

impl SgiLogEncode {
    /// Parses a numeric `TIFFTAG_SGILOGENCODE` code.
    pub fn from_i32(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(Self::NoDither),
            1 => Ok(Self::RanDither),
            _ => Err(TiffError::InvalidParameter(format!(
                "invalid SgiLogEncode value {raw}"
            ))),
        }
    }

    /// Returns the numeric `TIFFTAG_SGILOGENCODE` constant.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Supported SGI Log schemes (`SGILog = 34676`, `SGILog24 = 34677`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SgiLogScheme {
    /// `COMPRESSION_SGILOG = 34676` (RLE byte-plane encoded `LogL16` or `LogLuv32`).
    SgiLog,
    /// `COMPRESSION_SGILOG24 = 34677` (raw 3-byte big-endian packed `LogLuv24`).
    SgiLog24,
}

impl SgiLogScheme {
    /// Parses a TIFF `Compression` tag value into [`SgiLogScheme`].
    pub const fn from_compression(scheme: u16) -> Result<Self> {
        match scheme {
            compression::SGILOG => Ok(Self::SgiLog),
            compression::SGILOG24 => Ok(Self::SgiLog24),
            _ => Err(TiffError::UnsupportedCodec(scheme)),
        }
    }
}

const UV_SQS: f64 = 0.0035_f32 as f64;
const INV_UV_SQS: f64 = 1.0 / UV_SQS;
const UV_VSTART: f64 = 0.01694_f32 as f64;
const UV_NROWS: usize = 163;
const UV_NYY: i32 = 16289;
const UV_NDIVS: f64 = 410.0;
const UV_NEUTRAL_U: f64 = 4.0 / 19.0;
const UV_NEUTRAL_V: f64 = 9.0 / 19.0;

#[allow(clippy::cast_precision_loss)]
const LOG2_LUT: [(f64, f64); 256] = {
    let mut table = [(0.0f64, 0.0f64); 256];
    let mut i = 0usize;
    while i < 256 {
        let c = 1.0 + ((i as f64) + 0.5) / 256.0;
        let inv_c = 1.0 / c;
        let s = (c - 1.0) / (c + 1.0);
        let s2 = s * s;
        let mut term = s;
        let mut ln_c = 0.0f64;
        let mut k = 0usize;
        while k < 18 {
            ln_c += term / ((2 * k + 1) as f64);
            term *= s2;
            k += 1;
        }
        table[i] = (2.0 * ln_c * core::f64::consts::LOG2_E, inv_c);
        i += 1;
    }
    table
};

#[inline]
#[allow(clippy::cast_precision_loss)]
fn fast_log2(x: f64) -> f64 {
    let bits = x.to_bits();
    if bits < (1u64 << 52) {
        return x.log2();
    }
    #[allow(clippy::cast_possible_truncation)]
    let exp = ((bits >> 52) as i32 - 1023) as f64;
    let idx = ((bits >> 44) & 0xFF) as usize;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    let (log2_c, inv_c) = LOG2_LUT[idx];
    let u = m * inv_c - 1.0;
    let ln1p = u * (1.0 - u * (0.5 - u * ((1.0 / 3.0) - u * 0.25)));
    exp + log2_c + core::f64::consts::LOG2_E * ln1p
}

#[inline]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn fast_log2_f32_pos_4(y_abs_bits: [u32; 4]) -> [f64; 4] {
    let exp = [
        ((y_abs_bits[0] >> 23).cast_signed() - 127) as f64,
        ((y_abs_bits[1] >> 23).cast_signed() - 127) as f64,
        ((y_abs_bits[2] >> 23).cast_signed() - 127) as f64,
        ((y_abs_bits[3] >> 23).cast_signed() - 127) as f64,
    ];
    let (c0, i0) = LOG2_LUT[((y_abs_bits[0] >> 15) & 0xFF) as usize];
    let (c1, i1) = LOG2_LUT[((y_abs_bits[1] >> 15) & 0xFF) as usize];
    let (c2, i2) = LOG2_LUT[((y_abs_bits[2] >> 15) & 0xFF) as usize];
    let (c3, i3) = LOG2_LUT[((y_abs_bits[3] >> 15) & 0xFF) as usize];
    let m = [
        f64::from(f32::from_bits(
            (y_abs_bits[0] & 0x007F_FFFF) | (127u32 << 23),
        )),
        f64::from(f32::from_bits(
            (y_abs_bits[1] & 0x007F_FFFF) | (127u32 << 23),
        )),
        f64::from(f32::from_bits(
            (y_abs_bits[2] & 0x007F_FFFF) | (127u32 << 23),
        )),
        f64::from(f32::from_bits(
            (y_abs_bits[3] & 0x007F_FFFF) | (127u32 << 23),
        )),
    ];
    let inv = [i0, i1, i2, i3];
    let log2_c = [c0, c1, c2, c3];
    let mut out = [0.0f64; 4];
    for k in 0..4 {
        let u = m[k] * inv[k] - 1.0;
        let ln1p = u * (1.0 - u * (0.5 - u * ((1.0 / 3.0) - u * 0.25)));
        out[k] = exp[k] + log2_c[k] + core::f64::consts::LOG2_E * ln1p;
    }
    out
}

#[rustfmt::skip]
const OOG_TABLE_100: [u16; 100] = [
    11873, 11375, 10727, 10250, 9784, 9176, 8734, 8300, 7736, 7322,
    6786, 6270, 5893, 5407, 4824, 4379, 3849, 3354, 2796, 2370,
    1825, 1411, 934, 549, 260, 77, 13, 76, 259, 548,
    829, 1159, 1609, 1897, 2287, 2795, 3163, 3548, 4058, 4598,
    5168, 5644, 6269, 6785, 7459, 8157, 9025, 9783, 10726, 11872,
    13064, 14290, 14761, 15040, 15292, 15407, 15516, 15619, 15716, 15716,
    15805, 15805, 15887, 15887, 15887, 15963, 15963, 15963, 16032, 16032,
    16032, 16032, 16094, 16094, 16094, 16094, 16149, 16149, 16149, 16196,
    16196, 16196, 16236, 16236, 16236, 16267, 16267, 16288, 16285, 16280,
    16274, 16268, 16150, 15888, 15517, 15041, 14455, 13767, 13065, 12549,
];

#[derive(Clone, Copy)]
struct UvRow {
    umin: f64,
    nus: i32,
}

const UV_ROWS: [UvRow; UV_NROWS] = [
    UvRow {
        umin: 0.247_663,
        nus: 4,
    },
    UvRow {
        umin: 0.243_779,
        nus: 6,
    },
    UvRow {
        umin: 0.241_684,
        nus: 7,
    },
    UvRow {
        umin: 0.237_874,
        nus: 9,
    },
    UvRow {
        umin: 0.235_906,
        nus: 10,
    },
    UvRow {
        umin: 0.232_153,
        nus: 12,
    },
    UvRow {
        umin: 0.228_352,
        nus: 14,
    },
    UvRow {
        umin: 0.226_259,
        nus: 15,
    },
    UvRow {
        umin: 0.222_371,
        nus: 17,
    },
    UvRow {
        umin: 0.220_410,
        nus: 18,
    },
    UvRow {
        umin: 0.214_710,
        nus: 21,
    },
    UvRow {
        umin: 0.212_714,
        nus: 22,
    },
    UvRow {
        umin: 0.210_721,
        nus: 23,
    },
    UvRow {
        umin: 0.204_976,
        nus: 26,
    },
    UvRow {
        umin: 0.202_986,
        nus: 27,
    },
    UvRow {
        umin: 0.199_245,
        nus: 29,
    },
    UvRow {
        umin: 0.195_525,
        nus: 31,
    },
    UvRow {
        umin: 0.193_560,
        nus: 32,
    },
    UvRow {
        umin: 0.189_878,
        nus: 34,
    },
    UvRow {
        umin: 0.186_216,
        nus: 36,
    },
    UvRow {
        umin: 0.186_216,
        nus: 36,
    },
    UvRow {
        umin: 0.182_592,
        nus: 38,
    },
    UvRow {
        umin: 0.179_003,
        nus: 40,
    },
    UvRow {
        umin: 0.175_466,
        nus: 42,
    },
    UvRow {
        umin: 0.172_001,
        nus: 44,
    },
    UvRow {
        umin: 0.172_001,
        nus: 44,
    },
    UvRow {
        umin: 0.168_612,
        nus: 46,
    },
    UvRow {
        umin: 0.168_612,
        nus: 46,
    },
    UvRow {
        umin: 0.163_575,
        nus: 49,
    },
    UvRow {
        umin: 0.158_642,
        nus: 52,
    },
    UvRow {
        umin: 0.158_642,
        nus: 52,
    },
    UvRow {
        umin: 0.158_642,
        nus: 52,
    },
    UvRow {
        umin: 0.153_815,
        nus: 55,
    },
    UvRow {
        umin: 0.153_815,
        nus: 55,
    },
    UvRow {
        umin: 0.149_097,
        nus: 58,
    },
    UvRow {
        umin: 0.149_097,
        nus: 58,
    },
    UvRow {
        umin: 0.142_746,
        nus: 62,
    },
    UvRow {
        umin: 0.142_746,
        nus: 62,
    },
    UvRow {
        umin: 0.142_746,
        nus: 62,
    },
    UvRow {
        umin: 0.138_270,
        nus: 65,
    },
    UvRow {
        umin: 0.138_270,
        nus: 65,
    },
    UvRow {
        umin: 0.138_270,
        nus: 65,
    },
    UvRow {
        umin: 0.132_166,
        nus: 69,
    },
    UvRow {
        umin: 0.132_166,
        nus: 69,
    },
    UvRow {
        umin: 0.126_204,
        nus: 73,
    },
    UvRow {
        umin: 0.126_204,
        nus: 73,
    },
    UvRow {
        umin: 0.126_204,
        nus: 73,
    },
    UvRow {
        umin: 0.120_381,
        nus: 77,
    },
    UvRow {
        umin: 0.120_381,
        nus: 77,
    },
    UvRow {
        umin: 0.120_381,
        nus: 77,
    },
    UvRow {
        umin: 0.120_381,
        nus: 77,
    },
    UvRow {
        umin: 0.112_962,
        nus: 82,
    },
    UvRow {
        umin: 0.112_962,
        nus: 82,
    },
    UvRow {
        umin: 0.112_962,
        nus: 82,
    },
    UvRow {
        umin: 0.107_450,
        nus: 86,
    },
    UvRow {
        umin: 0.107_450,
        nus: 86,
    },
    UvRow {
        umin: 0.107_450,
        nus: 86,
    },
    UvRow {
        umin: 0.107_450,
        nus: 86,
    },
    UvRow {
        umin: 0.100_343,
        nus: 91,
    },
    UvRow {
        umin: 0.100_343,
        nus: 91,
    },
    UvRow {
        umin: 0.100_343,
        nus: 91,
    },
    UvRow {
        umin: 0.095_126,
        nus: 95,
    },
    UvRow {
        umin: 0.095_126,
        nus: 95,
    },
    UvRow {
        umin: 0.095_126,
        nus: 95,
    },
    UvRow {
        umin: 0.095_126,
        nus: 95,
    },
    UvRow {
        umin: 0.088_276,
        nus: 100,
    },
    UvRow {
        umin: 0.088_276,
        nus: 100,
    },
    UvRow {
        umin: 0.088_276,
        nus: 100,
    },
    UvRow {
        umin: 0.088_276,
        nus: 100,
    },
    UvRow {
        umin: 0.081_523,
        nus: 105,
    },
    UvRow {
        umin: 0.081_523,
        nus: 105,
    },
    UvRow {
        umin: 0.081_523,
        nus: 105,
    },
    UvRow {
        umin: 0.081_523,
        nus: 105,
    },
    UvRow {
        umin: 0.074_861,
        nus: 110,
    },
    UvRow {
        umin: 0.074_861,
        nus: 110,
    },
    UvRow {
        umin: 0.074_861,
        nus: 110,
    },
    UvRow {
        umin: 0.074_861,
        nus: 110,
    },
    UvRow {
        umin: 0.068_290,
        nus: 115,
    },
    UvRow {
        umin: 0.068_290,
        nus: 115,
    },
    UvRow {
        umin: 0.068_290,
        nus: 115,
    },
    UvRow {
        umin: 0.068_290,
        nus: 115,
    },
    UvRow {
        umin: 0.063_573,
        nus: 119,
    },
    UvRow {
        umin: 0.063_573,
        nus: 119,
    },
    UvRow {
        umin: 0.063_573,
        nus: 119,
    },
    UvRow {
        umin: 0.063_573,
        nus: 119,
    },
    UvRow {
        umin: 0.057_219,
        nus: 124,
    },
    UvRow {
        umin: 0.057_219,
        nus: 124,
    },
    UvRow {
        umin: 0.057_219,
        nus: 124,
    },
    UvRow {
        umin: 0.057_219,
        nus: 124,
    },
    UvRow {
        umin: 0.050_985,
        nus: 129,
    },
    UvRow {
        umin: 0.050_985,
        nus: 129,
    },
    UvRow {
        umin: 0.050_985,
        nus: 129,
    },
    UvRow {
        umin: 0.050_985,
        nus: 129,
    },
    UvRow {
        umin: 0.050_985,
        nus: 129,
    },
    UvRow {
        umin: 0.044_859,
        nus: 134,
    },
    UvRow {
        umin: 0.044_859,
        nus: 134,
    },
    UvRow {
        umin: 0.044_859,
        nus: 134,
    },
    UvRow {
        umin: 0.044_859,
        nus: 134,
    },
    UvRow {
        umin: 0.040_571,
        nus: 138,
    },
    UvRow {
        umin: 0.040_571,
        nus: 138,
    },
    UvRow {
        umin: 0.040_571,
        nus: 138,
    },
    UvRow {
        umin: 0.040_571,
        nus: 138,
    },
    UvRow {
        umin: 0.036_339,
        nus: 142,
    },
    UvRow {
        umin: 0.036_339,
        nus: 142,
    },
    UvRow {
        umin: 0.036_339,
        nus: 142,
    },
    UvRow {
        umin: 0.036_339,
        nus: 142,
    },
    UvRow {
        umin: 0.032_139,
        nus: 146,
    },
    UvRow {
        umin: 0.032_139,
        nus: 146,
    },
    UvRow {
        umin: 0.032_139,
        nus: 146,
    },
    UvRow {
        umin: 0.032_139,
        nus: 146,
    },
    UvRow {
        umin: 0.027_947,
        nus: 150,
    },
    UvRow {
        umin: 0.027_947,
        nus: 150,
    },
    UvRow {
        umin: 0.027_947,
        nus: 150,
    },
    UvRow {
        umin: 0.023_739,
        nus: 154,
    },
    UvRow {
        umin: 0.023_739,
        nus: 154,
    },
    UvRow {
        umin: 0.023_739,
        nus: 154,
    },
    UvRow {
        umin: 0.023_739,
        nus: 154,
    },
    UvRow {
        umin: 0.019_504,
        nus: 158,
    },
    UvRow {
        umin: 0.019_504,
        nus: 158,
    },
    UvRow {
        umin: 0.019_504,
        nus: 158,
    },
    UvRow {
        umin: 0.016_976,
        nus: 161,
    },
    UvRow {
        umin: 0.016_976,
        nus: 161,
    },
    UvRow {
        umin: 0.016_976,
        nus: 161,
    },
    UvRow {
        umin: 0.016_976,
        nus: 161,
    },
    UvRow {
        umin: 0.012_639,
        nus: 165,
    },
    UvRow {
        umin: 0.012_639,
        nus: 165,
    },
    UvRow {
        umin: 0.012_639,
        nus: 165,
    },
    UvRow {
        umin: 0.009_991,
        nus: 168,
    },
    UvRow {
        umin: 0.009_991,
        nus: 168,
    },
    UvRow {
        umin: 0.009_991,
        nus: 168,
    },
    UvRow {
        umin: 0.009_016,
        nus: 170,
    },
    UvRow {
        umin: 0.009_016,
        nus: 170,
    },
    UvRow {
        umin: 0.009_016,
        nus: 170,
    },
    UvRow {
        umin: 0.006_217,
        nus: 173,
    },
    UvRow {
        umin: 0.006_217,
        nus: 173,
    },
    UvRow {
        umin: 0.005_097,
        nus: 175,
    },
    UvRow {
        umin: 0.005_097,
        nus: 175,
    },
    UvRow {
        umin: 0.005_097,
        nus: 175,
    },
    UvRow {
        umin: 0.003_909,
        nus: 177,
    },
    UvRow {
        umin: 0.003_909,
        nus: 177,
    },
    UvRow {
        umin: 0.002_340,
        nus: 177,
    },
    UvRow {
        umin: 0.002_389,
        nus: 170,
    },
    UvRow {
        umin: 0.001_068,
        nus: 164,
    },
    UvRow {
        umin: 0.001_653,
        nus: 157,
    },
    UvRow {
        umin: 0.000_717,
        nus: 150,
    },
    UvRow {
        umin: 0.001_614,
        nus: 143,
    },
    UvRow {
        umin: 0.000_270,
        nus: 136,
    },
    UvRow {
        umin: 0.000_484,
        nus: 129,
    },
    UvRow {
        umin: 0.001_103,
        nus: 123,
    },
    UvRow {
        umin: 0.001_242,
        nus: 115,
    },
    UvRow {
        umin: 0.001_188,
        nus: 109,
    },
    UvRow {
        umin: 0.001_011,
        nus: 103,
    },
    UvRow {
        umin: 0.000_709,
        nus: 97,
    },
    UvRow {
        umin: 0.000_301,
        nus: 89,
    },
    UvRow {
        umin: 0.002_416,
        nus: 82,
    },
    UvRow {
        umin: 0.003_251,
        nus: 76,
    },
    UvRow {
        umin: 0.003_246,
        nus: 69,
    },
    UvRow {
        umin: 0.004_141,
        nus: 62,
    },
    UvRow {
        umin: 0.005_963,
        nus: 55,
    },
    UvRow {
        umin: 0.008_839,
        nus: 47,
    },
    UvRow {
        umin: 0.010_490,
        nus: 40,
    },
    UvRow {
        umin: 0.016_994,
        nus: 31,
    },
    UvRow {
        umin: 0.023_659,
        nus: 21,
    },
];

const UV_ROW_STARTS: [i32; UV_NROWS + 1] = {
    let mut starts = [0i32; UV_NROWS + 1];
    let mut i = 0;
    while i < UV_NROWS {
        starts[i + 1] = starts[i] + UV_ROWS[i].nus;
        i += 1;
    }
    assert!(starts[UV_NROWS] == UV_NYY);
    starts
};

#[derive(Clone, Copy)]
struct UvLookup {
    umin: f64,
    nus: f64,
    row_start: i32,
}

#[allow(clippy::cast_lossless)]
const UV_LOOKUP: [UvLookup; UV_NROWS] = {
    let mut tbl = [UvLookup {
        umin: 0.0,
        nus: 0.0,
        row_start: 0,
    }; UV_NROWS];
    let mut i = 0;
    while i < UV_NROWS {
        #[allow(clippy::cast_possible_truncation)]
        let umin_f32 = UV_ROWS[i].umin as f32;
        tbl[i] = UvLookup {
            umin: umin_f32 as f64,
            nus: UV_ROWS[i].nus as f64,
            row_start: UV_ROW_STARTS[i],
        };
        i += 1;
    }
    tbl
};

#[inline]
fn next_xorshift64(prng: &mut u64) -> u64 {
    let mut x = *prng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *prng = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn dither_from_u64(r: u64) -> (f64, f64, f64) {
    const EXP_ONE: u64 = 0x3FF0_0000_0000_0000;
    let d0 = f64::from_bits(EXP_ONE | ((r & 0x0000_0000_0FFF_FC00) << 24)) - 1.5;
    let d1 = f64::from_bits(EXP_ONE | ((r & 0x0000_3FFF_F000_0000) << 6)) - 1.5;
    let d2 = f64::from_bits(EXP_ONE | ((r & 0xFFFF_C000_0000_0000) >> 12)) - 1.5;
    (d0, d1, d2)
}

#[inline]
fn next_dither_triple(prng: &mut u64) -> (f64, f64, f64) {
    dither_from_u64(next_xorshift64(prng))
}

#[inline]
fn init_4_rng_lanes(rng: &mut u64) -> [u64; 4] {
    let mut s = (*rng).max(1);
    let r0 = next_xorshift64(&mut s).max(1);
    let r1 = next_xorshift64(&mut s).max(1);
    let r2 = next_xorshift64(&mut s).max(1);
    let r3 = next_xorshift64(&mut s).max(1);
    *rng = s;
    [r0, r1, r2, r3]
}

#[inline]
fn step_4_dithers(lanes: &mut [u64; 4]) -> [(f64, f64, f64); 4] {
    [
        dither_from_u64(next_xorshift64(&mut lanes[0])),
        dither_from_u64(next_xorshift64(&mut lanes[1])),
        dither_from_u64(next_xorshift64(&mut lanes[2])),
        dither_from_u64(next_xorshift64(&mut lanes[3])),
    ]
}

#[inline]
fn dither_offset(em: SgiLogEncode, prng: &mut u64) -> f64 {
    if em == SgiLogEncode::RanDither {
        let r = next_xorshift64(prng);
        f64::from_bits(0x3FF0_0000_0000_0000 | (r >> 12)) - 1.5
    } else {
        0.0
    }
}

/// Converts a 16-bit signed `LogL16` code to linear luminance `Y` (`LogL16toY` equivalent).
#[must_use]
pub fn log_l16_to_y(p16: i32) -> f64 {
    let masked = p16 & 0x7FFF;
    if masked == 0 {
        return 0.0;
    }
    let y = (((masked as f64) + 0.5) / 256.0 - 64.0).exp2();
    if (p16 & 0x8000) != 0 { -y } else { y }
}

/// Converts linear luminance `Y` to a 16-bit signed `LogL16` code (`LogL16fromY` equivalent).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn log_l16_from_y(y: f64, em: SgiLogEncode) -> i32 {
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
    log_l16_from_y_rng(y, em, &mut rng)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn log_l16_from_y_dither(y: f64, d: f64) -> i32 {
    if y.is_nan() {
        return 0;
    }
    let sign = if y < 0.0 { 0x8000 } else { 0 };
    let ay = y.abs();
    if ay <= 5.413_676_9e-20 {
        return 0;
    }
    if ay >= 1.837_197_6e19 {
        return sign | 0x7FFF;
    }
    let raw = (fast_log2(ay) + 64.0) * 256.0 + d;
    if raw <= 0.0 {
        return 0;
    }
    if raw >= 32767.0 {
        return sign | 0x7FFF;
    }
    sign | (raw as i32)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn log_l16_from_y_rng(y: f64, em: SgiLogEncode, rng: &mut u64) -> i32 {
    let d = dither_offset(em, rng);
    log_l16_from_y_dither(y, d)
}

/// Converts a 10-bit `LogL10` code (`0..=1023`) to linear luminance `Y` (`LogL10toY` equivalent).
#[must_use]
pub fn log_l10_to_y(p10: i32) -> f64 {
    let masked = p10 & 0x3FF;
    if masked == 0 {
        return 0.0;
    }
    (((masked as f64) + 0.5) / 64.0 - 12.0).exp2()
}

/// Converts linear luminance `Y` to a 10-bit `LogL10` code (`LogL10fromY` equivalent).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn log_l10_from_y(y: f64, em: SgiLogEncode) -> i32 {
    let mut rng = 0xD1B5_4A32_D192_ED03_u64;
    log_l10_from_y_rng(y, em, &mut rng)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn log_l10_from_y_dither(y: f64, d: f64) -> i32 {
    if y.is_nan() || y <= 0.0 {
        return 0;
    }
    if y >= 15.742 {
        return 1023;
    }
    let raw = (fast_log2(y) + 12.0) * 64.0 + d;
    if raw <= 0.0 {
        return 0;
    }
    if raw >= 1023.0 {
        return 1023;
    }
    raw as i32
}

#[inline]
fn log_l10_from_y_rng(y: f64, em: SgiLogEncode, rng: &mut u64) -> i32 {
    let d = dither_offset(em, rng);
    log_l10_from_y_dither(y, d)
}

/// Decodes a 14-bit chromaticity index `c` (`0..16289`) into CIE 1976 `(u', v')` (`uv_decode` equivalent).
///
/// Returns `0` on success or `-1` if `c` is out of range.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn uv_decode(u: &mut f64, v: &mut f64, c: i32) -> i32 {
    if !(0..UV_NYY).contains(&c) {
        return -1;
    }
    let row = UV_ROW_STARTS.partition_point(|&start| start <= c) - 1;
    let offset = c - UV_ROW_STARTS[row];
    let umin = f64::from(UV_ROWS[row].umin as f32);
    *u = umin + ((offset as f64) + 0.5) * UV_SQS;
    *v = UV_VSTART + ((row as f64) + 0.5) * UV_SQS;
    0
}

/// Encodes CIE 1976 `(u', v')` chromaticity into a 14-bit index (`uv_encode` equivalent).
///
/// Returns `-1` when `(u, v)` falls outside the representable CIE spectral locus table.
#[must_use]
pub fn uv_encode(u: f64, v: f64, em: SgiLogEncode) -> i32 {
    let mut rng = 0x94D0_49BB_1331_11EB_u64;
    uv_encode_rng(u, v, em, &mut rng)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn uv_encode_dither(u: f64, v: f64, dv: f64, du: f64) -> i32 {
    if !u.is_finite() || !v.is_finite() {
        return -1;
    }
    let vi_f = (v - UV_VSTART) * INV_UV_SQS + dv;
    if !(0.0..(UV_NROWS as f64)).contains(&vi_f) {
        return -1;
    }
    let entry = UV_LOOKUP[vi_f as usize];
    let ui_f = (u - entry.umin) * INV_UV_SQS + du;
    if !(0.0..entry.nus).contains(&ui_f) {
        return -1;
    }
    entry.row_start + (ui_f as i32)
}

#[inline]
fn uv_encode_rng(u: f64, v: f64, em: SgiLogEncode, rng: &mut u64) -> i32 {
    let dv = dither_offset(em, rng);
    let du = dither_offset(em, rng);
    uv_encode_dither(u, v, dv, du)
}

#[cold]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn oog_encode(u: f64, v: f64) -> u32 {
    if !u.is_finite() || !v.is_finite() {
        return 12266;
    }
    let angle = (v - UV_NEUTRAL_V).atan2(u - UV_NEUTRAL_U);
    let idx_f = ((angle + core::f64::consts::PI) * (100.0 / (2.0 * core::f64::consts::PI))).floor();
    let idx = (idx_f.max(0.0) as usize).min(99);
    u32::from(OOG_TABLE_100[idx])
}

#[allow(clippy::cast_possible_truncation)]
fn uv_to_xyz(u_chroma: f64, v_chroma: f64, y_lum: f64) -> [f32; 3] {
    let x_val = (9.0 * u_chroma / (4.0 * v_chroma)) * y_lum;
    let z_val = ((12.0 - 3.0 * u_chroma - 20.0 * v_chroma) / (4.0 * v_chroma)) * y_lum;
    [x_val as f32, y_lum as f32, z_val as f32]
}

#[inline]
fn xyz_uv_when_le(xyz: [f32; 3], le_nonzero: bool) -> (f64, f64) {
    if !le_nonzero {
        return (UV_NEUTRAL_U, UV_NEUTRAL_V);
    }
    let x = f64::from(xyz[0]);
    let y = f64::from(xyz[1]);
    let z = f64::from(xyz[2]);
    let denom = x + 15.0 * y + 3.0 * z;
    if denom > 0.0 && denom.is_finite() {
        let inv = 1.0 / denom;
        (4.0 * x * inv, 9.0 * y * inv)
    } else {
        (UV_NEUTRAL_U, UV_NEUTRAL_V)
    }
}

/// Decodes a 24-bit packed `LogLuv24` pixel into CIE `[X, Y, Z]` (`LogLuv24toXYZ` equivalent).
#[must_use]
pub fn log_luv24_to_xyz(p24: u32) -> [f32; 3] {
    let l10 = ((p24 >> 14) & 0x3FF).cast_signed();
    let y = log_l10_to_y(l10);
    if y <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let c = (p24 & 0x3FFF).cast_signed();
    let (mut u, mut v) = (4.0 / 19.0, 9.0 / 19.0);
    let _ = uv_decode(&mut u, &mut v, c);
    uv_to_xyz(u, v, y)
}

/// Encodes CIE `[X, Y, Z]` into a 24-bit packed `LogLuv24` pixel (`LogLuv24fromXYZ` equivalent).
#[must_use]
pub fn log_luv24_from_xyz(xyz: [f32; 3], em: SgiLogEncode) -> u32 {
    let mut rng = 0xA076_1D64_78BD_642F_u64;
    log_luv24_from_xyz_rng(xyz, em, &mut rng)
}

#[inline]
fn encode_luv24_pixel<D: DitherPolicy>(xyz: [f32; 3], rng: &mut u64) -> u32 {
    let (dy, du, dv) = D::single_dither(rng);
    let y = f64::from(xyz[1]);
    let l10 = log_l10_from_y_dither(y, dy).cast_unsigned();
    let (u, v) = xyz_uv_when_le(xyz, l10 != 0);
    let c = uv_encode_dither(u, v, dv, du);
    let uv14 = if c < 0 {
        oog_encode(u, v)
    } else {
        c.cast_unsigned()
    };
    (l10 << 14) | (uv14 & 0x3FFF)
}

#[inline]
fn log_luv24_from_xyz_rng(xyz: [f32; 3], em: SgiLogEncode, rng: &mut u64) -> u32 {
    if em == SgiLogEncode::NoDither {
        encode_luv24_pixel::<NoDitherPolicy>(xyz, rng)
    } else {
        encode_luv24_pixel::<RanDitherPolicy>(xyz, rng)
    }
}

/// Decodes a 32-bit `LogLuv32` pixel into CIE `[X, Y, Z]` (`LogLuv32toXYZ` equivalent).
#[must_use]
pub fn log_luv32_to_xyz(p32: u32) -> [f32; 3] {
    let l16 = ((p32 >> 16) & 0xFFFF).cast_signed();
    let y = log_l16_to_y(l16);
    if y <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let u = (f64::from((p32 >> 8) & 0xFF) + 0.5) / UV_NDIVS;
    let v = (f64::from(p32 & 0xFF) + 0.5) / UV_NDIVS;
    uv_to_xyz(u, v, y)
}

/// Encodes CIE `[X, Y, Z]` into a 32-bit `LogLuv32` pixel (`LogLuv32fromXYZ` equivalent).
#[must_use]
pub fn log_luv32_from_xyz(xyz: [f32; 3], em: SgiLogEncode) -> u32 {
    let mut rng = 0xE703_7ED1_A0B4_28DB_u64;
    log_luv32_from_xyz_rng(xyz, em, &mut rng)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quant_uv_u8(val: f64) -> u8 {
    if val <= 0.0 {
        0
    } else if val >= 255.0 {
        255
    } else {
        val as u8
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn encode_luv32_pixel_bytes<D: DitherPolicy>(xyz: [f32; 3], rng: &mut u64) -> [u8; 4] {
    let (dy, du, dv) = D::single_dither(rng);
    let y = f64::from(xyz[1]);
    let l16 = log_l16_from_y_dither(y, dy).cast_unsigned() & 0xFFFF;
    let (u, v) = xyz_uv_when_le(xyz, (l16 & 0x7FFF) != 0);
    let u8_val = quant_uv_u8(u * UV_NDIVS + du);
    let v8_val = quant_uv_u8(v * UV_NDIVS + dv);
    [(l16 >> 8) as u8, l16 as u8, u8_val, v8_val]
}

#[inline]
fn log_luv32_from_xyz_rng(xyz: [f32; 3], em: SgiLogEncode, rng: &mut u64) -> u32 {
    let b = if em == SgiLogEncode::NoDither {
        encode_luv32_pixel_bytes::<NoDitherPolicy>(xyz, rng)
    } else {
        encode_luv32_pixel_bytes::<RanDitherPolicy>(xyz, rng)
    };
    u32::from_be_bytes(b)
}

/// Converts CIE `[X, Y, Z]` to 24-bit `[R, G, B]` using SGI/Radiance `sqrt` gamma (`XYZtoRGB24` equivalent).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn xyz_to_rgb24(xyz: [f32; 3]) -> [u8; 3] {
    let x = f64::from(xyz[0]);
    let y = f64::from(xyz[1]);
    let z = f64::from(xyz[2]);
    let r_lin = 2.690 * x - 1.276 * y - 0.414 * z;
    let g_lin = -1.022 * x + 1.978 * y + 0.044 * z;
    let b_lin = 0.061 * x - 0.224 * y + 1.163 * z;

    let to_u8 = |v: f64| -> u8 {
        if !v.is_finite() || v <= 0.0 {
            0
        } else if v >= 1.0 {
            255
        } else {
            (256.0 * v.sqrt()).clamp(0.0, 255.0) as u8
        }
    };
    [to_u8(r_lin), to_u8(g_lin), to_u8(b_lin)]
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn y_to_u8(y: f64) -> u8 {
    if !y.is_finite() || y <= 0.0 {
        0
    } else if y >= 1.0 {
        255
    } else {
        (256.0 * y.sqrt()).clamp(0.0, 255.0) as u8
    }
}

/// Configuration for [`SgiLogCodec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SgiLogOptions {
    /// Compression scheme (`SGILog = 34676` or `SGILog24 = 34677`).
    pub scheme: SgiLogScheme,
    /// Photometric interpretation (`LogL = 32844` or `LogLuv = 32845`).
    pub photometric: Photometric,
    /// Image/tile width in pixels.
    pub width: u32,
    /// Number of scanlines in the strip or tile.
    pub rows: u32,
    /// User raster format (`TIFFTAG_SGILOGDATAFMT`).
    pub data_fmt: SgiLogDataFmt,
    /// Encoding dither mode (`TIFFTAG_SGILOGENCODE`).
    pub encode_mode: SgiLogEncode,
    /// Caller buffer byte order (`Little` or `Big`), normally [`ByteOrder::native`].
    pub user_byte_order: ByteOrder,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValidatedMode {
    LogL,
    LogLuv32,
    LogLuv24,
}

#[derive(Clone, Copy)]
enum EncodePixelFmt {
    Float,
    SixteenBit,
    Raw,
}

impl SgiLogOptions {
    /// Creates default `SgiLogOptions` (`SGILOGDATAFMT_FLOAT`, `SGILOGENCODE_NODITHER`, native byte order).
    #[must_use]
    pub const fn new(
        scheme: SgiLogScheme,
        photometric: Photometric,
        width: u32,
        rows: u32,
    ) -> Self {
        Self {
            scheme,
            photometric,
            width,
            rows,
            data_fmt: SgiLogDataFmt::Float,
            encode_mode: SgiLogEncode::NoDither,
            user_byte_order: ByteOrder::native(),
        }
    }

    fn validate(&self) -> Result<(ValidatedMode, usize, usize, usize)> {
        if self.width == 0 || self.rows == 0 {
            return Err(TiffError::InvalidDimensions(format!(
                "SGILog requires non-zero dimensions, got {}x{}",
                self.width, self.rows
            )));
        }
        let mode = match (self.scheme, self.photometric) {
            (SgiLogScheme::SgiLog, Photometric::LogL) => ValidatedMode::LogL,
            (SgiLogScheme::SgiLog, Photometric::LogLuv) => ValidatedMode::LogLuv32,
            (SgiLogScheme::SgiLog24, Photometric::LogLuv) => ValidatedMode::LogLuv24,
            _ => {
                return Err(TiffError::InvalidParameter(
                    "incompatible SGILog scheme and PhotometricInterpretation".to_owned(),
                ));
            }
        };
        if mode == ValidatedMode::LogL && self.data_fmt == SgiLogDataFmt::Raw {
            return Err(TiffError::InvalidParameter(
                "SGILog LogL does not support SGILOGDATAFMT_RAW".to_owned(),
            ));
        }
        #[cfg(target_pointer_width = "64")]
        let (width, rows, total_pixels) = {
            let width = self.width as usize;
            let rows = self.rows as usize;
            (width, rows, width * rows)
        };
        #[cfg(not(target_pointer_width = "64"))]
        let (width, rows, total_pixels) = {
            let width = usize::try_from(self.width).map_err(|_| TiffError::Overflow("width"))?;
            let rows = usize::try_from(self.rows).map_err(|_| TiffError::Overflow("rows"))?;
            let total_pixels = width
                .checked_mul(rows)
                .ok_or(TiffError::Overflow("SGILog pixel count"))?;
            (width, rows, total_pixels)
        };
        Ok((mode, width, rows, total_pixels))
    }
}

fn rle_encode_plane_tracked(
    plane: &[u8],
    out: &mut Vec<u8>,
    guard: &mut Option<crate::codec_bridge::OutputBudgetGuard>,
) -> Result<()> {
    let worst_plane = plane.len().saturating_add(plane.len().div_ceil(127)).max(2);
    if let Some(g) = guard.as_mut() {
        g.ensure_capacity(out, worst_plane)?;
    } else if out.capacity() - out.len() < worst_plane {
        out.reserve(worst_plane);
    }
    rle_encode_plane(plane, out);
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn rle_encode_plane(plane: &[u8], out: &mut Vec<u8>) {
    let n = plane.len();
    let mut i = 0usize;
    while i < n {
        let b = plane[i];
        if i + 2 < n && plane[i + 1] == b && plane[i + 2] == b {
            let max_end = (i + 129).min(n);
            let mut j = i + 3;
            let pat = u64::from_ne_bytes([b; 8]);
            while j + 8 <= max_end {
                let word = u64::from_ne_bytes(plane[j..j + 8].try_into().unwrap());
                let diff = word ^ pat;
                if diff != 0 {
                    #[cfg(target_endian = "little")]
                    let offset = (diff.trailing_zeros() >> 3) as usize;
                    #[cfg(target_endian = "big")]
                    let offset = (diff.leading_zeros() >> 3) as usize;
                    j += offset;
                    break;
                }
                j += 8;
            }
            while j < max_end && plane[j] == b {
                j += 1;
            }
            out.push(0x80 | ((j - i - 2) as u8));
            out.push(b);
            i = j;
        } else if i + 2 == n && plane[i + 1] == b {
            out.push(0x80);
            out.push(b);
            break;
        } else {
            let lit_start = i;
            let limit = (i + 127).min(n);
            i += 1;
            while i + 6 <= limit {
                let b0 = plane[i];
                let b1 = plane[i + 1];
                let b2 = plane[i + 2];
                let b3 = plane[i + 3];
                let b4 = plane[i + 4];
                let b5 = plane[i + 5];
                if (b1 == b2 && (b0 == b1 || b2 == b3))
                    || (b2 == b3 && b3 == b4)
                    || (b3 == b4 && b4 == b5)
                {
                    break;
                }
                i += 4;
            }
            while i < limit {
                if i + 2 < n && plane[i] == plane[i + 1] && plane[i] == plane[i + 2] {
                    break;
                }
                i += 1;
            }
            out.push((i - lit_start) as u8);
            out.extend_from_slice(&plane[lit_start..i]);
        }
    }
}

fn rle_decode_plane(input: &[u8], in_pos: &mut usize, plane: &mut [u8]) -> Result<()> {
    let n = plane.len();
    let mut out_pos = 0usize;
    while out_pos < n {
        let Some(&hdr) = input.get(*in_pos) else {
            return Err(TiffError::CodecError(
                "SGILog RLE truncated reading packet header".to_owned(),
            ));
        };
        *in_pos += 1;
        if hdr == 0 {
            continue;
        }
        if (hdr & 0x80) != 0 {
            let run = usize::from(hdr & 0x7F) + 2;
            let Some(&val) = input.get(*in_pos) else {
                return Err(TiffError::CodecError(
                    "SGILog RLE truncated reading run byte".to_owned(),
                ));
            };
            *in_pos += 1;
            let fill_len = run.min(n - out_pos);
            plane[out_pos..out_pos + fill_len].fill(val);
            out_pos += fill_len;
        } else {
            let lit = usize::from(hdr);
            let copy_len = lit.min(n - out_pos);
            let copy_end = *in_pos + copy_len;
            let Some(src) = input.get(*in_pos..copy_end) else {
                return Err(TiffError::CodecError(
                    "SGILog RLE truncated reading literal bytes".to_owned(),
                ));
            };
            plane[out_pos..out_pos + copy_len].copy_from_slice(src);
            *in_pos += copy_len;
            out_pos += copy_len;
        }
    }
    Ok(())
}

/// Reusable plane scratch buffers for [`SgiLogCodec`] across strips/tiles.
#[derive(Debug, Default)]
pub struct SgiLogState {
    p0: Vec<u8>,
    p1: Vec<u8>,
    p2: Vec<u8>,
    p3: Vec<u8>,
    vals: Vec<u32>,
    p0_res: crate::codec_bridge::TrackedSlot,
    p1_res: crate::codec_bridge::TrackedSlot,
    p2_res: crate::codec_bridge::TrackedSlot,
    p3_res: crate::codec_bridge::TrackedSlot,
    vals_res: crate::codec_bridge::TrackedSlot,
}

impl Clone for SgiLogState {
    fn clone(&self) -> Self {
        Self {
            p0: self.p0.clone(),
            p1: self.p1.clone(),
            p2: self.p2.clone(),
            p3: self.p3.clone(),
            vals: self.vals.clone(),
            p0_res: crate::codec_bridge::TrackedSlot::new(),
            p1_res: crate::codec_bridge::TrackedSlot::new(),
            p2_res: crate::codec_bridge::TrackedSlot::new(),
            p3_res: crate::codec_bridge::TrackedSlot::new(),
            vals_res: crate::codec_bridge::TrackedSlot::new(),
        }
    }
}

impl SgiLogState {
    /// Creates empty reusable scratch buffers.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            p0: Vec::new(),
            p1: Vec::new(),
            p2: Vec::new(),
            p3: Vec::new(),
            vals: Vec::new(),
            p0_res: crate::codec_bridge::TrackedSlot::new(),
            p1_res: crate::codec_bridge::TrackedSlot::new(),
            p2_res: crate::codec_bridge::TrackedSlot::new(),
            p3_res: crate::codec_bridge::TrackedSlot::new(),
            vals_res: crate::codec_bridge::TrackedSlot::new(),
        }
    }

    /// Releases allocated scratch buffers.
    pub fn clear(&mut self) {
        self.p0.clear();
        self.p0.shrink_to_fit();
        self.p1.clear();
        self.p1.shrink_to_fit();
        self.p2.clear();
        self.p2.shrink_to_fit();
        self.p3.clear();
        self.p3.shrink_to_fit();
        self.vals.clear();
        self.vals.shrink_to_fit();
        self.p0_res.release();
        self.p1_res.release();
        self.p2_res.release();
        self.p3_res.release();
        self.vals_res.release();
    }
}

fn reserve_plane_tracked(
    plane: &mut Vec<u8>,
    slot: &mut crate::codec_bridge::TrackedSlot,
    width: usize,
    tracker: Option<&std::sync::Arc<crate::common::AllocTracker>>,
) -> Result<()> {
    if let Some(tracker) = tracker {
        slot.reserve_vec_for_len(tracker, plane, width)?;
    } else if plane.capacity() < width {
        let additional = width - plane.len();
        crate::codecs::try_reserve_codec(plane, additional, true, "SGILog plane allocation")?;
    }
    plane.resize(width, 0);
    Ok(())
}

fn reserve_planes(
    state: &mut SgiLogState,
    width: usize,
    four_planes: bool,
    tracker: Option<&std::sync::Arc<crate::common::AllocTracker>>,
) -> Result<()> {
    let planes: [(&mut Vec<u8>, &mut crate::codec_bridge::TrackedSlot); 4] = [
        (&mut state.p0, &mut state.p0_res),
        (&mut state.p1, &mut state.p1_res),
        (&mut state.p2, &mut state.p2_res),
        (&mut state.p3, &mut state.p3_res),
    ];
    let count = if four_planes { 4 } else { 2 };
    for (plane, slot) in planes.into_iter().take(count) {
        reserve_plane_tracked(plane, slot, width, tracker)?;
    }
    Ok(())
}

fn reserve_sgilog_output(
    out: &mut Vec<u8>,
    output_guard: &mut Option<crate::codec_bridge::OutputBudgetGuard>,
    additional: usize,
    exact: bool,
) -> Result<()> {
    if let Some(guard) = output_guard.as_mut() {
        if exact {
            guard.reserve_exact(out, additional)
        } else {
            guard.ensure_capacity(out, additional)
        }
    } else {
        crate::codecs::try_reserve_codec(out, additional, exact, "SGILog output allocation")
    }
}

trait F32Order {
    fn read_f32(bytes: &[u8], off: usize) -> f32;
}

struct LeF32;

impl F32Order for LeF32 {
    #[inline]
    fn read_f32(bytes: &[u8], off: usize) -> f32 {
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    }
}

struct BeF32;

impl F32Order for BeF32 {
    #[inline]
    fn read_f32(bytes: &[u8], off: usize) -> f32 {
        f32::from_be_bytes(bytes[off..off + 4].try_into().unwrap())
    }
}

trait DitherPolicy {
    fn single_dither(rng: &mut u64) -> (f64, f64, f64);
    fn init_lanes(rng: &mut u64) -> [u64; 4];
    fn step_lanes(lanes: &mut [u64; 4]) -> [(f64, f64, f64); 4];
    fn local_seed(lanes: &[u64; 4]) -> u64;
    fn save_local_seed(lanes: &mut [u64; 4], seed: u64);
    fn flush_lanes(lanes: &[u64; 4], rng: &mut u64);
}

struct RanDitherPolicy;

impl DitherPolicy for RanDitherPolicy {
    #[inline]
    fn single_dither(rng: &mut u64) -> (f64, f64, f64) {
        next_dither_triple(rng)
    }

    #[inline]
    fn init_lanes(rng: &mut u64) -> [u64; 4] {
        init_4_rng_lanes(rng)
    }

    #[inline]
    fn step_lanes(lanes: &mut [u64; 4]) -> [(f64, f64, f64); 4] {
        step_4_dithers(lanes)
    }

    #[inline]
    fn local_seed(lanes: &[u64; 4]) -> u64 {
        (lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]).max(1)
    }

    #[inline]
    fn save_local_seed(lanes: &mut [u64; 4], seed: u64) {
        lanes[0] = seed;
    }

    #[inline]
    fn flush_lanes(lanes: &[u64; 4], rng: &mut u64) {
        *rng = (lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]).max(1);
    }
}

struct NoDitherPolicy;

impl DitherPolicy for NoDitherPolicy {
    #[inline]
    fn single_dither(_rng: &mut u64) -> (f64, f64, f64) {
        (0.0, 0.0, 0.0)
    }

    #[inline]
    fn init_lanes(_rng: &mut u64) -> [u64; 4] {
        [0; 4]
    }

    #[inline]
    fn step_lanes(_lanes: &mut [u64; 4]) -> [(f64, f64, f64); 4] {
        [(0.0, 0.0, 0.0); 4]
    }

    #[inline]
    fn local_seed(_lanes: &[u64; 4]) -> u64 {
        0
    }

    #[inline]
    fn save_local_seed(_lanes: &mut [u64; 4], _seed: u64) {}

    #[inline]
    fn flush_lanes(_lanes: &[u64; 4], _rng: &mut u64) {}
}

#[inline]
fn read_4_xyz_f32<O: F32Order>(chunk: &[u8]) -> ([f32; 4], [f32; 4], [f32; 4]) {
    (
        [
            O::read_f32(chunk, 0),
            O::read_f32(chunk, 12),
            O::read_f32(chunk, 24),
            O::read_f32(chunk, 36),
        ],
        [
            O::read_f32(chunk, 4),
            O::read_f32(chunk, 16),
            O::read_f32(chunk, 28),
            O::read_f32(chunk, 40),
        ],
        [
            O::read_f32(chunk, 8),
            O::read_f32(chunk, 20),
            O::read_f32(chunk, 32),
            O::read_f32(chunk, 44),
        ],
    )
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn encode_luv32_row_inner<D: DitherPolicy, O: F32Order>(
    row_bytes: &[u8],
    p3: &mut [u8],
    p2: &mut [u8],
    p1: &mut [u8],
    p0: &mut [u8],
    rng: &mut u64,
) {
    let n = p3
        .len()
        .min(p2.len())
        .min(p1.len())
        .min(p0.len())
        .min(row_bytes.len() / 12);
    let quads = n & !3;
    let mut lanes = D::init_lanes(rng);

    for ((chunk, p3c), (p2c, (p1c, p0c))) in row_bytes[..quads * 12]
        .chunks_exact(48)
        .zip(p3[..quads].chunks_exact_mut(4))
        .zip(
            p2[..quads].chunks_exact_mut(4).zip(
                p1[..quads]
                    .chunks_exact_mut(4)
                    .zip(p0[..quads].chunks_exact_mut(4)),
            ),
        )
    {
        let (xs, ys, zs) = read_4_xyz_f32::<O>(chunk);
        let yb = [
            ys[0].to_bits(),
            ys[1].to_bits(),
            ys[2].to_bits(),
            ys[3].to_bits(),
        ];
        let ayb = [
            yb[0] & 0x7FFF_FFFF,
            yb[1] & 0x7FFF_FFFF,
            yb[2] & 0x7FFF_FFFF,
            yb[3] & 0x7FFF_FFFF,
        ];
        let denoms = [
            f64::from(xs[0]) + 15.0 * f64::from(ys[0]) + 3.0 * f64::from(zs[0]),
            f64::from(xs[1]) + 15.0 * f64::from(ys[1]) + 3.0 * f64::from(zs[1]),
            f64::from(xs[2]) + 15.0 * f64::from(ys[2]) + 3.0 * f64::from(zs[2]),
            f64::from(xs[3]) + 15.0 * f64::from(ys[3]) + 3.0 * f64::from(zs[3]),
        ];
        let mut all_ok = true;
        for k in 0..4 {
            let xb = xs[k].to_bits() & 0x7FFF_FFFF;
            let zb = zs[k].to_bits() & 0x7FFF_FFFF;
            let y_ok = ayb[k] >= 0x1F80_8600 && ayb[k] < 0x5F7E_F65F;
            all_ok &= y_ok && xb < 0x7F80_0000 && zb < 0x7F80_0000 && denoms[k] > 0.0;
        }
        if all_ok {
            let d = D::step_lanes(&mut lanes);
            let l2 = fast_log2_f32_pos_4(ayb);
            let inv = [
                1.0 / denoms[0],
                1.0 / denoms[1],
                1.0 / denoms[2],
                1.0 / denoms[3],
            ];
            for k in 0..4 {
                let l16 = ((yb[k] >> 16) & 0x8000)
                    | (((l2[k] + 64.0) * 256.0 + d[k].0) as i32).cast_unsigned();
                let u = 4.0 * f64::from(xs[k]) * inv[k];
                let v = 9.0 * f64::from(ys[k]) * inv[k];
                let u8_v = (u * UV_NDIVS + d[k].1).clamp(0.0, 255.0) as u8;
                let v8_v = (v * UV_NDIVS + d[k].2).clamp(0.0, 255.0) as u8;
                p3c[k] = (l16 >> 8) as u8;
                p2c[k] = l16 as u8;
                p1c[k] = u8_v;
                p0c[k] = v8_v;
            }
        } else {
            let mut local_rng = D::local_seed(&lanes);
            for k in 0..4 {
                let [b3, b2, b1, b0] =
                    encode_luv32_pixel_bytes::<D>([xs[k], ys[k], zs[k]], &mut local_rng);
                p3c[k] = b3;
                p2c[k] = b2;
                p1c[k] = b1;
                p0c[k] = b0;
            }
            D::save_local_seed(&mut lanes, local_rng);
        }
    }

    D::flush_lanes(&lanes, rng);
    for (x, px_bytes) in (quads..n).zip(row_bytes[quads * 12..n * 12].chunks_exact(12)) {
        let xyz = [
            O::read_f32(px_bytes, 0),
            O::read_f32(px_bytes, 4),
            O::read_f32(px_bytes, 8),
        ];
        let [b3, b2, b1, b0] = encode_luv32_pixel_bytes::<D>(xyz, rng);
        p3[x] = b3;
        p2[x] = b2;
        p1[x] = b1;
        p0[x] = b0;
    }
}

#[inline]
fn encode_luv32_row<const DITHER: bool>(
    row_bytes: &[u8],
    ubo: ByteOrder,
    p3: &mut [u8],
    p2: &mut [u8],
    p1: &mut [u8],
    p0: &mut [u8],
    rng: &mut u64,
) {
    match (DITHER, ubo) {
        (false, ByteOrder::Little) => {
            encode_luv32_row_inner::<NoDitherPolicy, LeF32>(row_bytes, p3, p2, p1, p0, rng);
        }
        (false, ByteOrder::Big) => {
            encode_luv32_row_inner::<NoDitherPolicy, BeF32>(row_bytes, p3, p2, p1, p0, rng);
        }
        (true, ByteOrder::Little) => {
            encode_luv32_row_inner::<RanDitherPolicy, LeF32>(row_bytes, p3, p2, p1, p0, rng);
        }
        (true, ByteOrder::Big) => {
            encode_luv32_row_inner::<RanDitherPolicy, BeF32>(row_bytes, p3, p2, p1, p0, rng);
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn encode_luv24_float_to_vec_inner<D: DitherPolicy, O: F32Order>(
    input: &[u8],
    out: &mut Vec<u8>,
    rng: &mut u64,
) {
    let n = input.len() / 12;
    let quads = n & !3;
    let mut lanes = D::init_lanes(rng);
    let mut batch_buf = [0u8; 192];
    let mut buf_len = 0usize;

    for chunk in input[..quads * 12].chunks_exact(48) {
        let (xs, ys, zs) = read_4_xyz_f32::<O>(chunk);
        let yb = [
            ys[0].to_bits(),
            ys[1].to_bits(),
            ys[2].to_bits(),
            ys[3].to_bits(),
        ];
        let denoms = [
            f64::from(xs[0]) + 15.0 * f64::from(ys[0]) + 3.0 * f64::from(zs[0]),
            f64::from(xs[1]) + 15.0 * f64::from(ys[1]) + 3.0 * f64::from(zs[1]),
            f64::from(xs[2]) + 15.0 * f64::from(ys[2]) + 3.0 * f64::from(zs[2]),
            f64::from(xs[3]) + 15.0 * f64::from(ys[3]) + 3.0 * f64::from(zs[3]),
        ];
        let mut all_ok = true;
        for k in 0..4 {
            let xb = xs[k].to_bits() & 0x7FFF_FFFF;
            let zb = zs[k].to_bits() & 0x7FFF_FFFF;
            let y_ok = yb[k] >= 0x3988_0000 && yb[k] < 0x7F80_0000;
            all_ok &= y_ok && xb < 0x7F80_0000 && zb < 0x7F80_0000 && denoms[k] > 0.0;
        }
        let mut p = [0u32; 4];
        if all_ok {
            let d = D::step_lanes(&mut lanes);
            let l2 = fast_log2_f32_pos_4(yb);
            let inv = [
                1.0 / denoms[0],
                1.0 / denoms[1],
                1.0 / denoms[2],
                1.0 / denoms[3],
            ];
            let mut l10s = [0u32; 4];
            let mut us = [0.0f64; 4];
            let mut vs = [0.0f64; 4];
            let mut vi_fs = [0.0f64; 4];
            for k in 0..4 {
                l10s[k] = if f64::from(ys[k]) >= 15.742 {
                    1023
                } else {
                    (((l2[k] + 12.0) * 64.0 + d[k].0) as i32)
                        .clamp(1, 1023)
                        .cast_unsigned()
                };
                us[k] = 4.0 * f64::from(xs[k]) * inv[k];
                vs[k] = 9.0 * f64::from(ys[k]) * inv[k];
                vi_fs[k] = (vs[k] - UV_VSTART) * INV_UV_SQS + d[k].2;
            }
            for k in 0..4 {
                let vi = vi_fs[k] as usize;
                let uv14 = if vi_fs[k] >= 0.0 && vi < UV_NROWS {
                    let entry = UV_LOOKUP[vi];
                    let ui_f = (us[k] - entry.umin) * INV_UV_SQS + d[k].1;
                    if ui_f >= 0.0 && ui_f < entry.nus {
                        (entry.row_start + (ui_f as i32)).cast_unsigned()
                    } else {
                        oog_encode(us[k], vs[k])
                    }
                } else {
                    oog_encode(us[k], vs[k])
                };
                p[k] = (l10s[k] << 14) | (uv14 & 0x3FFF);
            }
        } else {
            let mut local_rng = D::local_seed(&lanes);
            for k in 0..4 {
                p[k] = encode_luv24_pixel::<D>([xs[k], ys[k], zs[k]], &mut local_rng);
            }
            D::save_local_seed(&mut lanes, local_rng);
        }
        let w0 = (u64::from(p[0]) << 40) | (u64::from(p[1]) << 16) | (u64::from(p[2]) >> 8);
        let w1 = (p[2] << 24) | p[3];
        batch_buf[buf_len..buf_len + 8].copy_from_slice(&w0.to_be_bytes());
        batch_buf[buf_len + 8..buf_len + 12].copy_from_slice(&w1.to_be_bytes());
        buf_len += 12;
        if buf_len == batch_buf.len() {
            out.extend_from_slice(&batch_buf);
            buf_len = 0;
        }
    }
    if buf_len > 0 {
        out.extend_from_slice(&batch_buf[..buf_len]);
    }

    D::flush_lanes(&lanes, rng);
    for px_bytes in input[quads * 12..n * 12].chunks_exact(12) {
        let xyz = [
            O::read_f32(px_bytes, 0),
            O::read_f32(px_bytes, 4),
            O::read_f32(px_bytes, 8),
        ];
        let p24 = encode_luv24_pixel::<D>(xyz, rng);
        out.push(((p24 >> 16) & 0xFF) as u8);
        out.push(((p24 >> 8) & 0xFF) as u8);
        out.push((p24 & 0xFF) as u8);
    }
}

#[inline]
fn encode_luv24_float_to_vec(
    input: &[u8],
    out: &mut Vec<u8>,
    ubo: ByteOrder,
    em: SgiLogEncode,
    rng: &mut u64,
) {
    match (em == SgiLogEncode::RanDither, ubo) {
        (false, ByteOrder::Little) => {
            encode_luv24_float_to_vec_inner::<NoDitherPolicy, LeF32>(input, out, rng);
        }
        (false, ByteOrder::Big) => {
            encode_luv24_float_to_vec_inner::<NoDitherPolicy, BeF32>(input, out, rng);
        }
        (true, ByteOrder::Little) => {
            encode_luv24_float_to_vec_inner::<RanDitherPolicy, LeF32>(input, out, rng);
        }
        (true, ByteOrder::Big) => {
            encode_luv24_float_to_vec_inner::<RanDitherPolicy, BeF32>(input, out, rng);
        }
    }
}

/// SGI Log (`SGILog = 34676`, `SGILog24 = 34677`) encoder and decoder.
#[derive(Debug, Clone, Copy)]
pub struct SgiLogCodec {
    options: SgiLogOptions,
}

impl SgiLogCodec {
    /// Creates an [`SgiLogCodec`] configured with `options`.
    #[must_use]
    pub const fn new(options: SgiLogOptions) -> Self {
        Self { options }
    }

    /// Returns the expected user buffer byte size for the configured format and dimensions.
    pub fn expected_user_bytes(&self) -> Result<usize> {
        let (mode, _, _, total_pixels) = self.options.validate()?;
        let per_px = match (mode, self.options.data_fmt) {
            (ValidatedMode::LogL, SgiLogDataFmt::Float)
            | (ValidatedMode::LogLuv32 | ValidatedMode::LogLuv24, SgiLogDataFmt::Raw) => 4,
            (ValidatedMode::LogL, SgiLogDataFmt::SixteenBit) => 2,
            (ValidatedMode::LogL, SgiLogDataFmt::EightBit | SgiLogDataFmt::Raw) => 1,
            (ValidatedMode::LogLuv32 | ValidatedMode::LogLuv24, SgiLogDataFmt::Float) => 12,
            (ValidatedMode::LogLuv32 | ValidatedMode::LogLuv24, SgiLogDataFmt::SixteenBit) => 6,
            (ValidatedMode::LogLuv32 | ValidatedMode::LogLuv24, SgiLogDataFmt::EightBit) => 3,
        };
        total_pixels
            .checked_mul(per_px)
            .ok_or(TiffError::Overflow("SGILog user buffer bytes"))
    }

    /// Encodes user raster bytes into an `SGILog` or `SGILog24` strip/tile, reusing `state`.
    pub fn encode_with_state(&self, input: &[u8], state: &mut SgiLogState) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into_with_state(input, &mut out, state)?;
        Ok(out)
    }

    /// Encodes user raster bytes into `output`, reusing `state`.
    pub fn encode_into_with_state(
        &self,
        input: &[u8],
        out: &mut Vec<u8>,
        state: &mut SgiLogState,
    ) -> Result<()> {
        self.encode_into_with_state_tracked(input, out, state, None)
    }

    /// Encodes user raster bytes into `output`, enforcing `budget` limits across state and output.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(crate) fn encode_into_with_state_tracked(
        &self,
        input: &[u8],
        out: &mut Vec<u8>,
        state: &mut SgiLogState,
        budget: Option<(&std::sync::Arc<crate::common::AllocTracker>, bool)>,
    ) -> Result<()> {
        let (mode, width, rows, total_pixels) = self.options.validate()?;
        let enc_fmt = match self.options.data_fmt {
            SgiLogDataFmt::Float => EncodePixelFmt::Float,
            SgiLogDataFmt::SixteenBit => EncodePixelFmt::SixteenBit,
            SgiLogDataFmt::Raw => EncodePixelFmt::Raw,
            SgiLogDataFmt::EightBit => {
                return Err(TiffError::InvalidParameter(
                    "SGILog encode does not support SGILOGDATAFMT_8BIT".to_owned(),
                ));
            }
        };
        let expected_in = self.expected_user_bytes()?;
        if input.len() < expected_in {
            return Err(TiffError::InvalidParameter(format!(
                "SGILog input buffer too small: need {expected_in} bytes, got {}",
                input.len()
            )));
        }
        let ubo = self.options.user_byte_order;
        let em = self.options.encode_mode;
        let mut rng = 0x517C_C1B7_2722_0A95_u64;
        let tracker = budget.map(|(t, _)| t);
        let mut output_guard = match budget {
            Some((t, has_external)) => Some(crate::codec_bridge::OutputBudgetGuard::new(
                std::sync::Arc::clone(t),
                has_external,
                out,
            )?),
            None => None,
        };

        match mode {
            ValidatedMode::LogL => {
                reserve_planes(state, width, false, tracker)?;
                let est = total_pixels * 2 + rows * 4;
                reserve_sgilog_output(out, &mut output_guard, est, false)?;
                let plane_hi = &mut state.p0[..width];
                let plane_lo = &mut state.p1[..width];
                for r in 0..rows {
                    let row_px = r * width;
                    if matches!(enc_fmt, EncodePixelFmt::Float) {
                        for x in 0..width {
                            let off = (row_px + x) * 4;
                            let y = f64::from(ubo.read_f32([
                                input[off],
                                input[off + 1],
                                input[off + 2],
                                input[off + 3],
                            ]));
                            let v = log_l16_from_y_rng(y, em, &mut rng).cast_unsigned() as u16;
                            plane_hi[x] = (v >> 8) as u8;
                            plane_lo[x] = (v & 0xFF) as u8;
                        }
                    } else {
                        for x in 0..width {
                            let off = (row_px + x) * 2;
                            let v = ubo.read_u16([input[off], input[off + 1]]);
                            plane_hi[x] = (v >> 8) as u8;
                            plane_lo[x] = (v & 0xFF) as u8;
                        }
                    }
                    for plane in [&*plane_hi, &*plane_lo] {
                        rle_encode_plane_tracked(plane, out, &mut output_guard)?;
                    }
                }
            }
            ValidatedMode::LogLuv32 => {
                reserve_planes(state, width, true, tracker)?;
                let est = total_pixels * 4 + rows * 8;
                reserve_sgilog_output(out, &mut output_guard, est, false)?;
                let p3 = &mut state.p3[..width];
                let p2 = &mut state.p2[..width];
                let p1 = &mut state.p1[..width];
                let p0 = &mut state.p0[..width];
                for r in 0..rows {
                    let row_px = r * width;
                    match enc_fmt {
                        EncodePixelFmt::Float => {
                            let row_bytes = &input[row_px * 12..(row_px + width) * 12];
                            if em == SgiLogEncode::NoDither {
                                encode_luv32_row::<false>(row_bytes, ubo, p3, p2, p1, p0, &mut rng);
                            } else {
                                encode_luv32_row::<true>(row_bytes, ubo, p3, p2, p1, p0, &mut rng);
                            }
                        }
                        EncodePixelFmt::SixteenBit => {
                            for x in 0..width {
                                let base = (row_px + x) * 6;
                                let l16 = u32::from(ubo.read_u16([input[base], input[base + 1]]));
                                let u15 =
                                    u32::from(ubo.read_u16([input[base + 2], input[base + 3]]));
                                let v15 =
                                    u32::from(ubo.read_u16([input[base + 4], input[base + 5]]));
                                let u8_val = ((u15 * 410) >> 15).min(255);
                                let v8_val = ((v15 * 410) >> 15).min(255);
                                p3[x] = (l16 >> 8) as u8;
                                p2[x] = (l16 & 0xFF) as u8;
                                p1[x] = u8_val as u8;
                                p0[x] = v8_val as u8;
                            }
                        }
                        EncodePixelFmt::Raw => {
                            for x in 0..width {
                                let base = (row_px + x) * 4;
                                let v = ubo.read_u32(input[base..base + 4].try_into().unwrap());
                                p3[x] = (v >> 24) as u8;
                                p2[x] = (v >> 16) as u8;
                                p1[x] = (v >> 8) as u8;
                                p0[x] = v as u8;
                            }
                        }
                    }
                    for plane in [&*p3, &*p2, &*p1, &*p0] {
                        rle_encode_plane_tracked(plane, out, &mut output_guard)?;
                    }
                }
            }
            ValidatedMode::LogLuv24 => {
                let need = total_pixels * 3;
                reserve_sgilog_output(out, &mut output_guard, need, true)?;
                if matches!(enc_fmt, EncodePixelFmt::Float) {
                    encode_luv24_float_to_vec(&input[..total_pixels * 12], out, ubo, em, &mut rng);
                } else {
                    let start = out.len();
                    out.resize(start + need, 0);
                    let dst = &mut out[start..start + need];
                    if matches!(enc_fmt, EncodePixelFmt::Raw) {
                        for (px_bytes, dst3) in input[..total_pixels * 4]
                            .chunks_exact(4)
                            .zip(dst.chunks_exact_mut(3))
                        {
                            let p24 =
                                ubo.read_u32([px_bytes[0], px_bytes[1], px_bytes[2], px_bytes[3]]);
                            dst3[0] = ((p24 >> 16) & 0xFF) as u8;
                            dst3[1] = ((p24 >> 8) & 0xFF) as u8;
                            dst3[2] = (p24 & 0xFF) as u8;
                        }
                    } else {
                        for (px_bytes, dst3) in input[..total_pixels * 6]
                            .chunks_exact(6)
                            .zip(dst.chunks_exact_mut(3))
                        {
                            let l16 = i32::from(ubo.read_i16([px_bytes[0], px_bytes[1]]));
                            let u15 = f64::from(ubo.read_u16([px_bytes[2], px_bytes[3]]));
                            let v15 = f64::from(ubo.read_u16([px_bytes[4], px_bytes[5]]));
                            let l10 = if (l16 & 0x8000) != 0 || l16 == 0 {
                                0u32
                            } else {
                                log_l10_from_y_rng(log_l16_to_y(l16), em, &mut rng).cast_unsigned()
                            };
                            let u = u15 * (1.0 / 32768.0);
                            let v = v15 * (1.0 / 32768.0);
                            let c = uv_encode_rng(u, v, em, &mut rng);
                            let uv14 = if c < 0 {
                                oog_encode(u, v)
                            } else {
                                c.cast_unsigned()
                            };
                            let p24 = (l10 << 14) | (uv14 & 0x3FFF);
                            dst3[0] = ((p24 >> 16) & 0xFF) as u8;
                            dst3[1] = ((p24 >> 8) & 0xFF) as u8;
                            dst3[2] = (p24 & 0xFF) as u8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Encodes user raster bytes into an `SGILog` or `SGILog24` strip/tile.
    pub fn encode(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut state = SgiLogState::new();
        self.encode_with_state(input, &mut state)
    }

    /// Decodes an `SGILog` or `SGILog24` strip/tile into `output`, reusing `state`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn decode_with_state(
        &self,
        input: &[u8],
        output: &mut [u8],
        state: &mut SgiLogState,
    ) -> Result<usize> {
        self.decode_with_state_tracked(input, output, state, None)
    }

    /// Decodes an `SGILog` or `SGILog24` strip/tile into `output`, enforcing `tracker` limits.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn decode_with_state_tracked(
        &self,
        input: &[u8],
        output: &mut [u8],
        state: &mut SgiLogState,
        tracker: Option<&std::sync::Arc<crate::common::AllocTracker>>,
    ) -> Result<usize> {
        let (mode, width, rows, total_pixels) = self.options.validate()?;
        let expected_out = self.expected_user_bytes()?;
        if output.len() < expected_out {
            return Err(TiffError::InvalidParameter(format!(
                "SGILog output buffer too small: need {expected_out} bytes, got {}",
                output.len()
            )));
        }
        let ubo = self.options.user_byte_order;

        match mode {
            ValidatedMode::LogL => {
                let mut in_pos = 0usize;
                reserve_planes(state, width, false, tracker)?;
                let plane_hi = &mut state.p0[..width];
                let plane_lo = &mut state.p1[..width];
                for r in 0..rows {
                    rle_decode_plane(input, &mut in_pos, plane_hi)?;
                    rle_decode_plane(input, &mut in_pos, plane_lo)?;
                    let row_px = r * width;
                    for x in 0..width {
                        let px = row_px + x;
                        let l16 = (u16::from(plane_hi[x]) << 8) | u16::from(plane_lo[x]);
                        match self.options.data_fmt {
                            SgiLogDataFmt::Float => {
                                let y = log_l16_to_y(i32::from(l16)) as f32;
                                output[px * 4..px * 4 + 4]
                                    .copy_from_slice(&ubo.write_u32(y.to_bits()));
                            }
                            SgiLogDataFmt::SixteenBit => {
                                output[px * 2..px * 2 + 2].copy_from_slice(&ubo.write_u16(l16));
                            }
                            SgiLogDataFmt::EightBit | SgiLogDataFmt::Raw => {
                                let y = log_l16_to_y(i32::from(l16));
                                output[px] = y_to_u8(y);
                            }
                        }
                    }
                }
            }
            ValidatedMode::LogLuv32 => {
                let mut in_pos = 0usize;
                reserve_planes(state, width, true, tracker)?;
                let p3 = &mut state.p3[..width];
                let p2 = &mut state.p2[..width];
                let p1 = &mut state.p1[..width];
                let p0 = &mut state.p0[..width];
                for r in 0..rows {
                    rle_decode_plane(input, &mut in_pos, p3)?;
                    rle_decode_plane(input, &mut in_pos, p2)?;
                    rle_decode_plane(input, &mut in_pos, p1)?;
                    rle_decode_plane(input, &mut in_pos, p0)?;
                    let row_px = r * width;
                    for x in 0..width {
                        let px = row_px + x;
                        let p32 = (u32::from(p3[x]) << 24)
                            | (u32::from(p2[x]) << 16)
                            | (u32::from(p1[x]) << 8)
                            | u32::from(p0[x]);
                        write_luv32_pixel(p32, px, self.options.data_fmt, ubo, output);
                    }
                }
            }
            ValidatedMode::LogLuv24 => {
                let need = total_pixels * 3;
                if input.len() < need {
                    return Err(TiffError::CodecError(format!(
                        "SGILog24 input truncated: need {need} bytes, got {}",
                        input.len()
                    )));
                }
                for px in 0..total_pixels {
                    let b = &input[px * 3..px * 3 + 3];
                    let p24 = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
                    write_luv24_pixel(p24, px, self.options.data_fmt, ubo, output);
                }
            }
        }

        Ok(expected_out)
    }

    /// Decodes an `SGILog` or `SGILog24` strip/tile into `output`.
    pub fn decode(&self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let mut state = SgiLogState::new();
        self.decode_with_state(input, output, &mut state)
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn write_luv32_pixel(p32: u32, px: usize, fmt: SgiLogDataFmt, ubo: ByteOrder, output: &mut [u8]) {
    match fmt {
        SgiLogDataFmt::Float => {
            let xyz = log_luv32_to_xyz(p32);
            let base = px * 12;
            output[base..base + 4].copy_from_slice(&ubo.write_u32(xyz[0].to_bits()));
            output[base + 4..base + 8].copy_from_slice(&ubo.write_u32(xyz[1].to_bits()));
            output[base + 8..base + 12].copy_from_slice(&ubo.write_u32(xyz[2].to_bits()));
        }
        SgiLogDataFmt::SixteenBit => {
            let l16 = ((p32 >> 16) & 0xFFFF) as u16;
            let u15 = ((f64::from((p32 >> 8) & 0xFF) + 0.5) * 32768.0 / UV_NDIVS) as u16;
            let v15 = ((f64::from(p32 & 0xFF) + 0.5) * 32768.0 / UV_NDIVS) as u16;
            let base = px * 6;
            output[base..base + 2].copy_from_slice(&ubo.write_u16(l16));
            output[base + 2..base + 4].copy_from_slice(&ubo.write_u16(u15));
            output[base + 4..base + 6].copy_from_slice(&ubo.write_u16(v15));
        }
        SgiLogDataFmt::Raw => {
            let base = px * 4;
            output[base..base + 4].copy_from_slice(&ubo.write_u32(p32));
        }
        SgiLogDataFmt::EightBit => {
            let xyz = log_luv32_to_xyz(p32);
            let rgb = xyz_to_rgb24(xyz);
            output[px * 3..px * 3 + 3].copy_from_slice(&rgb);
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn write_luv24_pixel(p24: u32, px: usize, fmt: SgiLogDataFmt, ubo: ByteOrder, output: &mut [u8]) {
    match fmt {
        SgiLogDataFmt::Float => {
            let xyz = log_luv24_to_xyz(p24);
            let base = px * 12;
            output[base..base + 4].copy_from_slice(&ubo.write_u32(xyz[0].to_bits()));
            output[base + 4..base + 8].copy_from_slice(&ubo.write_u32(xyz[1].to_bits()));
            output[base + 8..base + 12].copy_from_slice(&ubo.write_u32(xyz[2].to_bits()));
        }
        SgiLogDataFmt::SixteenBit => {
            let l16 = (((p24 >> 12) & 0x0FFD) + 13314) as u16;
            let (mut u, mut v) = (4.0 / 19.0, 9.0 / 19.0);
            let _ = uv_decode(&mut u, &mut v, (p24 & 0x3FFF).cast_signed());
            let u15 = (u * 32768.0).clamp(0.0, 32768.0) as u16;
            let v15 = (v * 32768.0).clamp(0.0, 32768.0) as u16;
            let base = px * 6;
            output[base..base + 2].copy_from_slice(&ubo.write_u16(l16));
            output[base + 2..base + 4].copy_from_slice(&ubo.write_u16(u15));
            output[base + 4..base + 6].copy_from_slice(&ubo.write_u16(v15));
        }
        SgiLogDataFmt::Raw => {
            let base = px * 4;
            output[base..base + 4].copy_from_slice(&ubo.write_u32(p24));
        }
        SgiLogDataFmt::EightBit => {
            let xyz = log_luv24_to_xyz(p24);
            let rgb = xyz_to_rgb24(xyz);
            output[px * 3..px * 3 + 3].copy_from_slice(&rgb);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_log2_matches_libm_and_rle_clamps_literal_overrun() {
        for exp in -64..=64 {
            for step in [1.0, 1.0001, 1.375, 1.75, 1.9999] {
                let x = step * (exp as f64).exp2();
                let approx = fast_log2(x);
                let exact = x.log2();
                assert!(
                    (approx - exact).abs() < 1e-12,
                    "x={x}: approx={approx}, exact={exact}"
                );
            }
        }
        // Subnormal check matches fallback branch.
        assert!((fast_log2(1e-310) - 1e-310_f64.log2()).abs() < 1e-12);

        // Literal overrun past row length `n` only reads `n - out_pos` bytes.
        let mut plane = [0u8; 3];
        let mut in_pos = 0usize;
        rle_decode_plane(&[5u8, 0x11, 0x22, 0x33], &mut in_pos, &mut plane).unwrap();
        assert_eq!(plane, [0x11, 0x22, 0x33]);
        assert_eq!(in_pos, 4);

        // Spec thresholds & neutral chromaticity when Le == 0 or denom <= 0.
        assert_eq!(log_l10_from_y(15.742, SgiLogEncode::NoDither), 1023);
        assert_eq!(log_l10_from_y(15.742, SgiLogEncode::RanDither), 1023);
        assert_eq!(
            log_l16_from_y(1.837_197_6e19, SgiLogEncode::NoDither),
            0x7FFF
        );
        assert_eq!(
            log_l16_from_y(-1.837_197_6e19, SgiLogEncode::NoDither),
            0xFFFF
        );
        assert_eq!(log_l16_from_y(5.413_676_9e-20, SgiLogEncode::NoDither), 0);
        assert_eq!(log_l16_from_y(-5.413_676_9e-20, SgiLogEncode::NoDither), 0);
        let neutral_uv14 =
            uv_encode(UV_NEUTRAL_U, UV_NEUTRAL_V, SgiLogEncode::NoDither).cast_unsigned();
        assert_eq!(
            log_luv24_from_xyz([1.0, 0.0, 0.0], SgiLogEncode::NoDither),
            neutral_uv14
        );
        assert_eq!(
            log_luv24_from_xyz([-1.0, 0.0, 0.0], SgiLogEncode::NoDither),
            neutral_uv14
        );
        let neutral_u8 = u32::from(quant_uv_u8(UV_NEUTRAL_U * UV_NDIVS));
        let neutral_v8 = u32::from(quant_uv_u8(UV_NEUTRAL_V * UV_NDIVS));
        assert_eq!(
            log_luv32_from_xyz([1.0, 0.0, 0.0], SgiLogEncode::NoDither),
            (neutral_u8 << 8) | neutral_v8
        );
        assert_eq!(
            log_luv32_from_xyz([-1.0, 0.0, 0.0], SgiLogEncode::NoDither),
            (neutral_u8 << 8) | neutral_v8
        );

        // LogLuv32 NoDither & RanDither and LogLuv24 roundtrip exercise optimized float paths.
        let xyz = [0.25f32, 0.35, 0.15, 0.0, 0.0, 0.0];
        let input: Vec<u8> = xyz.iter().flat_map(|v| v.to_ne_bytes()).collect();
        for (scheme, em) in [
            (SgiLogScheme::SgiLog, SgiLogEncode::NoDither),
            (SgiLogScheme::SgiLog, SgiLogEncode::RanDither),
            (SgiLogScheme::SgiLog24, SgiLogEncode::NoDither),
            (SgiLogScheme::SgiLog24, SgiLogEncode::RanDither),
        ] {
            let mut opts = SgiLogOptions::new(scheme, Photometric::LogLuv, 2, 1);
            opts.encode_mode = em;
            let codec = SgiLogCodec::new(opts);
            let enc = codec.encode(&input).unwrap();
            let mut dec = vec![0u8; input.len()];
            assert_eq!(codec.decode(&enc, &mut dec).unwrap(), input.len());
        }
    }

    #[test]
    fn sgilog_edge_thresholds_dither_state_clone_and_budget() {
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        // Dither/clamping edge branches (lines 924, 927, 971, 1039, 1120, 1148, 1150, 1177).
        assert_eq!(log_l16_from_y_dither(5.42e-20, -0.5), 0);
        assert_eq!(log_l16_from_y_dither(1.837_19e19, 0.6), 0x7FFF);
        assert_eq!(log_l16_from_y_dither(-1.837_19e19, 0.6), 0xFFFF);
        assert_eq!(log_l10_from_y_dither(15.741, 0.75), 1023);
        assert_eq!(oog_encode(f64::NAN, 0.2), 12266);
        assert_eq!(oog_encode(0.2, f64::INFINITY), 12266);
        assert_eq!(quant_uv_u8(-0.25), 0);
        assert_eq!(quant_uv_u8(255.25), 255);

        let _luv24_dither = log_luv24_from_xyz([0.25, 0.35, 0.15], SgiLogEncode::RanDither);
        let _luv32_dither = log_luv32_from_xyz([0.25, 0.35, 0.15], SgiLogEncode::RanDither);
        // Negative/excess u'v' exercise quant_uv_u8 clamping via RanDither/NoDither.
        let low_u = log_luv32_from_xyz([0.0, 1.0, 0.0], SgiLogEncode::RanDither);
        assert_eq!((low_u >> 8) & 0xFF, 0);
        let high_u = log_luv32_from_xyz([100.0, 1.0, 0.0], SgiLogEncode::NoDither);
        assert_eq!((high_u >> 8) & 0xFF, 255);

        // SgiLogState::clone + untracked reserve_plane_tracked + LogL tracked output budget.
        let logl_opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 4, 2);
        let logl_codec = SgiLogCodec::new(logl_opts);
        let logl_in: Vec<u8> = [0.2f32; 8].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut state = SgiLogState::new();
        let mut enc_untracked = Vec::new();
        logl_codec
            .encode_into_with_state(&logl_in, &mut enc_untracked, &mut state)
            .unwrap();
        let mut cloned_state = state.clone();
        assert_eq!(cloned_state.p0.len(), 4);
        let mut dec_logl = vec![0u8; logl_in.len()];
        assert_eq!(
            logl_codec
                .decode_with_state(&enc_untracked, &mut dec_logl, &mut cloned_state)
                .unwrap(),
            logl_in.len()
        );

        // LogL EightBit decode exercises y_to_u8 fractional luminance path (line 1208),
        // and RLE literal-to-repeat transition hits rle_encode_plane break (line 1339).
        let mut logl_8_opts = logl_opts;
        logl_8_opts.data_fmt = SgiLogDataFmt::EightBit;
        let mut dec_logl_8 = vec![0u8; 8];
        assert_eq!(
            SgiLogCodec::new(logl_8_opts)
                .decode(&enc_untracked, &mut dec_logl_8)
                .unwrap(),
            8
        );
        assert!(dec_logl_8.iter().all(|&b| b > 0 && b < 255));
        let mut rle_mix = Vec::new();
        rle_encode_plane(&[1, 2, 3, 9, 9, 9, 4], &mut rle_mix);
        let mut rle_pos = 0usize;
        let mut rle_dec = [0u8; 7];
        rle_decode_plane(&rle_mix, &mut rle_pos, &mut rle_dec).unwrap();
        assert_eq!(rle_dec, [1, 2, 3, 9, 9, 9, 4]);

        let tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        }));
        let mut enc_tracked = Vec::new();
        logl_codec
            .encode_into_with_state_tracked(
                &logl_in,
                &mut enc_tracked,
                &mut state,
                Some((&tracker, false)),
            )
            .unwrap();
        assert_eq!(enc_tracked, enc_untracked);

        let tight_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        let mut oversized_out = Vec::with_capacity(64);
        crate::codecs::test_asserts::assert_alloc_limit(logl_codec.encode_into_with_state_tracked(
            &logl_in,
            &mut oversized_out,
            &mut state,
            Some((&tight_tracker, false)),
        ));
    }

    #[test]
    fn sgilog_tracked_plane_and_rle_budget_failures() {
        use crate::codecs::test_asserts::assert_alloc_limit;
        use crate::common::{AllocTracker, OpenOptions};
        use std::sync::Arc;

        // 1. reserve_planes failure on encode & decode for LogL (`width=16, cap=8`).
        let mut logl_opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 16, 1);
        logl_opts.data_fmt = SgiLogDataFmt::SixteenBit;
        let logl = SgiLogCodec::new(logl_opts);
        let raw_16 = vec![0u8; 32];
        let enc_valid = logl.encode(&raw_16).unwrap();

        let cap8 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        let mut st = SgiLogState::new();
        let mut out = Vec::new();
        assert_alloc_limit(logl.encode_into_with_state_tracked(
            &raw_16,
            &mut out,
            &mut st,
            Some((&cap8, false)),
        ));
        let mut dec_buf = vec![0u8; 32];
        assert_alloc_limit(logl.decode_with_state_tracked(
            &enc_valid,
            &mut dec_buf,
            &mut SgiLogState::new(),
            Some(&cap8),
        ));

        // 2. reserve_sgilog_output failure on LogL (`p0, p1 <= 20`, `est = 36 > 20`).
        let cap20 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(20),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(logl.encode_into_with_state_tracked(
            &raw_16,
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap20, false)),
        ));

        // 3. LogL rle_encode_plane_tracked exceeding initial `est`:
        //    width=256, rows=2 => est = 1032; incompressible RLE needs 4 * 259 = 1036 > 1032.
        let mut logl_big_opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 256, 2);
        logl_big_opts.data_fmt = SgiLogDataFmt::SixteenBit;
        let logl_big = SgiLogCodec::new(logl_big_opts);
        let mut noisy16 = Vec::with_capacity(256 * 2 * 2);
        for i in 0usize..(256 * 2) {
            let hi = u8::try_from((i * 37 + 1) & 0xFF).unwrap();
            let lo = u8::try_from((i * 53 + 7) & 0xFF).unwrap();
            noisy16.push(lo);
            noisy16.push(hi);
        }
        let cap_est_logl = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1032),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(logl_big.encode_into_with_state_tracked(
            &noisy16,
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap_est_logl, false)),
        ));

        // 4. LogLuv32 reserve_planes fail on decode + encode, output reserve fail, and RLE growth fail.
        let mut luv32_opts = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 256, 2);
        luv32_opts.data_fmt = SgiLogDataFmt::Raw;
        let luv32 = SgiLogCodec::new(luv32_opts);
        let mut noisy32 = Vec::with_capacity(256 * 2 * 4);
        for i in 0usize..(256 * 2) {
            for b in 0usize..4 {
                noisy32.push(u8::try_from((i * 37 + b * 19 + 3) & 0xFF).unwrap());
            }
        }
        let enc_luv32 = luv32.encode(&noisy32).unwrap();
        assert_alloc_limit(luv32.encode_into_with_state_tracked(
            &noisy32,
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap20, false)),
        ));
        assert_alloc_limit(luv32.decode_with_state_tracked(
            &enc_luv32,
            &mut vec![0u8; 256 * 2 * 4],
            &mut SgiLogState::new(),
            Some(&cap20),
        ));
        let mut luv32_small_opts =
            SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 8, 1);
        luv32_small_opts.data_fmt = SgiLogDataFmt::Raw;
        let luv32_small = SgiLogCodec::new(luv32_small_opts);
        // width=8 <= 20 so reserve_planes succeeds, then est = 8*4 + 8 = 40 > 20 fails.
        assert_alloc_limit(luv32_small.encode_into_with_state_tracked(
            &[0u8; 32],
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap20, false)),
        ));
        // LogLuv32 RLE growth exceed: width=256, rows=2 => est = 2064; 8 planes * 259 = 2072 > 2064.
        let cap_est_luv32 = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(2064),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(luv32.encode_into_with_state_tracked(
            &noisy32,
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap_est_luv32, false)),
        ));

        // 5. LogLuv24 reserve_sgilog_output exact failure (`need = 24 > 20`).
        let mut luv24_opts = SgiLogOptions::new(SgiLogScheme::SgiLog24, Photometric::LogLuv, 8, 1);
        luv24_opts.data_fmt = SgiLogDataFmt::Raw;
        let luv24 = SgiLogCodec::new(luv24_opts);
        assert_alloc_limit(luv24.encode_into_with_state_tracked(
            &[0u8; 32],
            &mut Vec::new(),
            &mut SgiLogState::new(),
            Some((&cap20, false)),
        ));
        let st_def = SgiLogState::default();
        assert!(!format!("{st_def:?}").is_empty());
    }

    #[test]
    fn sgilog_batch_quad_tail_oog_highlight_endianness_and_fast_rle() {
        fn pack_xyz(pixels: &[[f32; 3]], bo: ByteOrder) -> Vec<u8> {
            let mut out = Vec::with_capacity(pixels.len() * 12);
            for &[x, y, z] in pixels {
                for v in [x, y, z] {
                    match bo {
                        ByteOrder::Little => out.extend_from_slice(&v.to_le_bytes()),
                        ByteOrder::Big => out.extend_from_slice(&v.to_be_bytes()),
                    }
                }
            }
            out
        }

        // Mix normal in-gamut, highlight >= 15.742, OOG u-out & v-out, fallback (0/neg/NaN), and >64 px batch.
        let mut pixels = Vec::with_capacity(69);
        for i in 0..60i16 {
            let t = f32::from(i) * 0.02 + 0.1;
            pixels.push([t * 0.9, t, t * 0.8]);
        }
        // Quad with y >= 15.742 and out-of-gamut (both v_out and u_out), still normal positive denom>0:
        pixels.push([0.5, 20.0, 0.5]);
        pixels.push([10.0, 0.01, 0.0]); // extreme low v (vi < 0 -> oog_encode)
        pixels.push([0.001, 0.5, 10.0]); // extreme low u (ui < 0 -> oog_encode)
        pixels.push([0.2, 0.25, 0.2]);
        // Fallback quad (zero Y, negative Y / denom <= 0, NaN) + 1 tail pixel (69 = 17*4 + 1):
        pixels.push([0.0, 0.0, 0.0]);
        pixels.push([-1.0, -2.0, -1.0]);
        pixels.push([0.2, f32::NAN, 0.2]);
        pixels.push([0.1, 0.1, 0.1]);
        pixels.push([0.3, 0.35, 0.3]);

        for bo in [ByteOrder::Little, ByteOrder::Big] {
            let raw = pack_xyz(&pixels, bo);
            for mode in [SgiLogEncode::NoDither, SgiLogEncode::RanDither] {
                for scheme in [SgiLogScheme::SgiLog, SgiLogScheme::SgiLog24] {
                    let mut opts = SgiLogOptions::new(scheme, Photometric::LogLuv, 69, 1);
                    opts.user_byte_order = bo;
                    opts.encode_mode = mode;
                    let codec = SgiLogCodec::new(opts);
                    let enc = codec.encode(&raw).unwrap();
                    let mut dec = vec![0u8; raw.len()];
                    assert_eq!(codec.decode(&enc, &mut dec).unwrap(), raw.len());
                    // In NoDither mode, verify batch encode matches scalar pixel-by-pixel decode roundtrip.
                    if mode == SgiLogEncode::NoDither {
                        for (k, &src_px) in pixels[..60].iter().enumerate() {
                            let y_dec =
                                bo.read_f32(dec[k * 12 + 4..k * 12 + 8].try_into().unwrap());
                            let y_src = src_px[1];
                            assert!((y_dec - y_src).abs() <= y_src * 0.03);
                        }
                    }
                }
            }
        }

        // Fast RLE plane encode: long constant run (>16 bytes matching full u64 chunks + diff break),
        // long literal run (>12 bytes hitting 4-byte unrolled loop), triple break, and trailing pair.
        let mut plane = vec![0xAAu8; 19]; // 16+ bytes hits full u64 loop AND diff != 0 break
        plane.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
        plane.extend_from_slice(&[0xBB, 0xBB, 0xBB]);
        plane.extend_from_slice(&[21, 22, 23, 24, 25, 0xCC, 0xCC, 0xCC]);
        plane.extend_from_slice(&[31, 32, 0xDD, 0xDD]); // trailing pair
        let mut rle = Vec::new();
        rle_encode_plane(&plane, &mut rle);
        let mut pos = 0usize;
        let mut dec_plane = vec![0u8; plane.len()];
        rle_decode_plane(&rle, &mut pos, &mut dec_plane).unwrap();
        assert_eq!(dec_plane, plane);

        // `tracker = None` on empty `SgiLogState` triggers `reserve_plane_tracked` untracked reserve path,
        // plus exercise `SgiLogDataFmt`/`SgiLogEncode`/`SgiLogScheme` parsers and validation error branches.
        let luv32_c = SgiLogCodec::new(SgiLogOptions::new(
            SgiLogScheme::SgiLog,
            Photometric::LogLuv,
            8,
            1,
        ));
        let mut raw_le = Vec::with_capacity(8 * 12);
        for _ in 0..8 {
            raw_le.extend_from_slice(&0.5f32.to_le_bytes());
            raw_le.extend_from_slice(&0.5f32.to_le_bytes());
            raw_le.extend_from_slice(&0.5f32.to_le_bytes());
        }
        let mut st_enc = SgiLogState::new();
        let enc32 = luv32_c.encode_with_state(&raw_le, &mut st_enc).unwrap();
        let mut dec32 = vec![0u8; raw_le.len()];
        assert_eq!(
            luv32_c
                .decode_with_state(&enc32, &mut dec32, &mut SgiLogState::new())
                .unwrap(),
            raw_le.len()
        );
        assert!(SgiLogDataFmt::from_i32(0).is_ok());
        assert!(SgiLogDataFmt::from_i32(3).is_ok());
        assert!(SgiLogDataFmt::from_i32(99).is_err());
        assert_eq!(SgiLogEncode::NoDither.as_i32(), 0);
        assert!(SgiLogEncode::from_i32(0).is_ok());
        assert!(SgiLogEncode::from_i32(1).is_ok());
        assert!(SgiLogEncode::from_i32(99).is_err());
        assert!(SgiLogScheme::from_compression(compression::SGILOG).is_ok());
        assert!(SgiLogScheme::from_compression(compression::SGILOG24).is_ok());
        assert!(SgiLogScheme::from_compression(compression::NONE).is_err());
        assert!(
            SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogLuv, 0, 1)
                .validate()
                .is_err()
        );
        assert!(
            SgiLogOptions::new(SgiLogScheme::SgiLog24, Photometric::LogL, 4, 1)
                .validate()
                .is_err()
        );
        let mut bad_raw = SgiLogOptions::new(SgiLogScheme::SgiLog, Photometric::LogL, 4, 1);
        bad_raw.data_fmt = SgiLogDataFmt::Raw;
        assert!(bad_raw.validate().is_err());
        assert!(luv32_c.encode(&[0u8; 4]).is_err());
        assert!(luv32_c.decode(&enc32, &mut [0u8; 4]).is_err());
    }
}
