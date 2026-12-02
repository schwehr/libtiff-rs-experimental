// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! SGI `LogL*`, `uv_*`, `LogLuv*`, and `XYZtoRGB24` scalar color conversion exports.
//!
//! These symbols are retained in `rlib`/`staticlib` and internal unit suites; dynamic
//! shared library visibility follows `libtiff.map`.

use std::ffi::c_int;

use crate::core_bridge::catch_c;

const UV_SQS: f64 = 0.0035;
const UV_VSTART: f64 = 0.01694;
const UV_NROWS: usize = 163;
const UV_NYY: i32 = 16289;
const UV_NDIVS: f64 = 410.0;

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

#[allow(clippy::cast_precision_loss)]
fn dither_offset(em: c_int, prng: &mut u64) -> f64 {
    if em != 0 {
        *prng ^= *prng >> 12;
        *prng ^= *prng << 25;
        *prng ^= *prng >> 27;
        let r = prng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let unit = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        unit - 0.5
    } else {
        0.0
    }
}

fn log_l16_from_y_rng(y: f64, em: c_int, rng: &mut u64) -> i32 {
    const LOGL16_MIN_Y: f64 = 5.413_676_9e-20;
    const LOGL16_MAX_Y: f64 = 1.837_197_6e19;
    if y.is_nan() || y.abs() <= LOGL16_MIN_Y {
        return 0;
    }
    let d = dither_offset(em, rng);
    if y > 0.0 {
        if y >= LOGL16_MAX_Y {
            return 0x7FFF;
        }
        let raw = (y.log2() + 64.0) * 256.0 + d;
        #[allow(clippy::cast_possible_truncation)]
        return if raw <= 0.0 {
            0
        } else {
            (raw as i32).min(0x7FFF)
        };
    }
    if y <= -LOGL16_MAX_Y {
        return 0xFFFF;
    }
    let raw = ((-y).log2() + 64.0) * 256.0 + d;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mag = if raw <= 0.0 {
        0
    } else {
        (raw as i32).clamp(0, 0x7FFF)
    };
    #[allow(clippy::cast_possible_truncation)]
    let lo = (mag.cast_unsigned() as u16) & 0x7FFF;
    i32::from((0x8000_u16 | lo).cast_signed())
}

const UV_NEU_CELL: i32 = 12266;
const UV_OOG_SZ: usize = 100;

static OOG_TABLE: std::sync::OnceLock<[i32; UV_OOG_SZ]> = std::sync::OnceLock::new();

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]
fn oog_table() -> &'static [i32; UV_OOG_SZ] {
    OOG_TABLE.get_or_init(|| {
        let mut oog = [UV_NEU_CELL; UV_OOG_SZ];
        let mut err_tab = [1.0e6_f64; UV_OOG_SZ];
        let scale = (UV_OOG_SZ as f64) / (2.0 * std::f64::consts::PI);
        let offset = 0.5 * (UV_OOG_SZ as f64);
        for r in (0..UV_NROWS).rev() {
            let nus = UV_ROWS[r].nus;
            let step = if r == 0 || r == UV_NROWS - 1 {
                1
            } else {
                (nus - 1).max(1)
            };
            let vc = UV_VSTART + (r as f64 + 0.5) * UV_SQS;
            let mut c = nus - 1;
            while c >= 0 {
                let uc = UV_ROWS[r].umin + (c as f64 + 0.5) * UV_SQS;
                let a = (vc - crate::abi_types::V_NEU).atan2(uc - crate::abi_types::U_NEU) * scale
                    + offset;
                let idx = (a as isize).clamp(0, UV_OOG_SZ.cast_signed() - 1) as usize;
                let err = (a - (idx as f64 + 0.5)).abs();
                if err < err_tab[idx] {
                    err_tab[idx] = err;
                    oog[idx] = UV_ROW_STARTS[r] + c;
                }
                c -= step;
            }
        }
        // Fill any untouched angular bins from nearest populated neighbor.
        let mut unfilled: Vec<usize> = (0..UV_OOG_SZ).filter(|&i| err_tab[i] > 1.0).collect();
        for i in unfilled.drain(..) {
            for d in 1..=(UV_OOG_SZ / 2) {
                let hi = (i + d) % UV_OOG_SZ;
                if err_tab[hi] <= 1.0 {
                    oog[i] = oog[hi];
                    break;
                }
                let lo = (i + UV_OOG_SZ - d) % UV_OOG_SZ;
                if err_tab[lo] <= 1.0 {
                    oog[i] = oog[lo];
                    break;
                }
            }
        }
        oog
    })
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn oog_encode(u: f64, v: f64) -> i32 {
    let scale = (UV_OOG_SZ as f64) / (2.0 * std::f64::consts::PI);
    let offset = 0.5 * (UV_OOG_SZ as f64);
    let a = (v - crate::abi_types::V_NEU).atan2(u - crate::abi_types::U_NEU) * scale + offset;
    let idx = (a as isize).clamp(0, UV_OOG_SZ.cast_signed() - 1) as usize;
    oog_table()[idx]
}

fn log_l10_from_y_rng(y: f64, em: c_int, rng: &mut u64) -> i32 {
    if y.is_nan() || y <= 0.0 {
        return 0;
    }
    if y.is_infinite() {
        return 1023;
    }
    let d = dither_offset(em, rng);
    let raw = (y.log2() + 12.0) * 64.0 + d;
    if raw <= 0.0 {
        return 0;
    }
    if raw >= 1023.0 {
        return 1023;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        raw.floor() as i32
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn uv_encode_rng(u: f64, v: f64, em: c_int, rng: &mut u64) -> i32 {
    if u.is_nan() || v.is_nan() {
        return UV_NEU_CELL;
    }
    let dv = dither_offset(em, rng);
    let vi_f = ((v - UV_VSTART) / UV_SQS + dv).floor();
    if vi_f < 0.0 || vi_f >= (UV_NROWS as f64) {
        return oog_encode(u, v);
    }
    let vi = vi_f as usize;
    let du = dither_offset(em, rng);
    let ui_f = ((u - UV_ROWS[vi].umin) / UV_SQS + du).floor();
    if ui_f < 0.0 || ui_f >= f64::from(UV_ROWS[vi].nus) {
        return oog_encode(u, v);
    }
    UV_ROW_STARTS[vi] + (ui_f as i32)
}

#[allow(clippy::cast_possible_truncation)]
fn uv_to_xyz(u_chroma: f64, v_chroma: f64, y_lum: f64) -> [f32; 3] {
    let x_val = (9.0 * u_chroma / (4.0 * v_chroma)) * y_lum;
    let z_val = ((12.0 - 3.0 * u_chroma - 20.0 * v_chroma) / (4.0 * v_chroma)) * y_lum;
    [x_val as f32, y_lum as f32, z_val as f32]
}

fn xyz_to_uv(xyz: [f32; 3]) -> (f64, f64, f64) {
    let x = f64::from(xyz[0]);
    let y = f64::from(xyz[1]);
    let z = f64::from(xyz[2]);
    let denom = x + 15.0 * y + 3.0 * z;
    if denom > 0.0 && denom.is_finite() {
        (4.0 * x / denom, 9.0 * y / denom, y)
    } else {
        (4.0 / 19.0, 9.0 / 19.0, y)
    }
}

/// Converts a 16-bit signed `LogL16` code to linear luminance `Y`.
#[unsafe(no_mangle)]
pub extern "C" fn LogL16toY(p16: c_int) -> f64 {
    catch_c(0.0, || {
        let masked = p16 & 0x7FFF;
        if masked == 0 {
            return 0.0;
        }
        let y = ((f64::from(masked) + 0.5) / 256.0 - 64.0).exp2();
        if (p16 & 0x8000) != 0 { -y } else { y }
    })
}

/// Converts linear luminance `Y` to a 16-bit signed `LogL16` code.
#[unsafe(no_mangle)]
pub extern "C" fn LogL16fromY(y: f64, em: c_int) -> c_int {
    catch_c(0, || {
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        log_l16_from_y_rng(y, em, &mut rng)
    })
}

/// Converts a 10-bit `LogL10` code (`0..=1023`) to linear luminance `Y`.
#[unsafe(no_mangle)]
pub extern "C" fn LogL10toY(p10: c_int) -> f64 {
    catch_c(0.0, || {
        let masked = p10 & 0x3FF;
        if masked == 0 {
            return 0.0;
        }
        ((f64::from(masked) + 0.5) / 64.0 - 12.0).exp2()
    })
}

/// Converts linear luminance `Y` to a 10-bit `LogL10` code.
#[unsafe(no_mangle)]
pub extern "C" fn LogL10fromY(y: f64, em: c_int) -> c_int {
    catch_c(0, || {
        let mut rng = 0xD1B5_4A32_D192_ED03_u64;
        log_l10_from_y_rng(y, em, &mut rng)
    })
}

/// Decodes a 14-bit chromaticity index `c` (`0..16289`) into CIE 1976 `(u', v')`.
///
/// # Safety
///
/// `up` and `vp` must be null or valid writable `f64` pointers.
#[unsafe(no_mangle)]
#[allow(clippy::cast_precision_loss)]
pub unsafe extern "C" fn uv_decode(up: *mut f64, vp: *mut f64, c: c_int) -> c_int {
    catch_c(-1, || {
        if up.is_null() || vp.is_null() || !(0..UV_NYY).contains(&c) {
            return -1;
        }
        let row = UV_ROW_STARTS.partition_point(|&start| start <= c) - 1;
        let offset = c - UV_ROW_STARTS[row];
        let u = UV_ROWS[row].umin + (f64::from(offset) + 0.5) * UV_SQS;
        let v = UV_VSTART + ((row as f64) + 0.5) * UV_SQS;
        // SAFETY: Caller guarantees `up` and `vp` are valid writable pointers.
        unsafe {
            *up = u;
            *vp = v;
        }
        0
    })
}

/// Encodes CIE 1976 `(u', v')` chromaticity into a 14-bit table index (`-1` if out of gamut).
#[unsafe(no_mangle)]
pub extern "C" fn uv_encode(u: f64, v: f64, em: c_int) -> c_int {
    catch_c(-1, || {
        let mut rng = 0x94D0_49BB_1331_11EB_u64;
        uv_encode_rng(u, v, em, &mut rng)
    })
}

/// Decodes a 24-bit packed `LogLuv24` pixel into CIE `[X, Y, Z]`.
///
/// # Safety
///
/// `xyz` must be null or valid for writes of 3 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LogLuv24toXYZ(p24: u32, xyz: *mut f32) {
    catch_c((), || {
        if xyz.is_null() {
            return;
        }
        let l10 = ((p24 >> 14) & 0x3FF).cast_signed();
        let y = LogL10toY(l10);
        let out = if y <= 0.0 {
            [0.0_f32; 3]
        } else {
            let c = (p24 & 0x3FFF).cast_signed();
            let (mut u, mut v) = (4.0 / 19.0, 9.0 / 19.0);
            // SAFETY: `&mut u` and `&mut v` are valid local mutable pointers.
            let _ = unsafe { uv_decode(&raw mut u, &raw mut v, c) };
            uv_to_xyz(u, v, y)
        };
        // SAFETY: Caller guarantees `xyz` points to 3 writable `f32` elements.
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), xyz, 3) };
    });
}

/// Encodes CIE `[X, Y, Z]` into a 24-bit packed `LogLuv24` pixel.
///
/// # Safety
///
/// `xyz` must be null or valid for reads of 3 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LogLuv24fromXYZ(xyz: *const f32, em: c_int) -> u32 {
    catch_c(0, || {
        if xyz.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees `xyz` points to 3 readable `f32` elements.
        let vals = unsafe { [xyz.read(), xyz.add(1).read(), xyz.add(2).read()] };
        let mut rng = 0xA076_1D64_78BD_642F_u64;
        let (u, v, y) = xyz_to_uv(vals);
        let l10 = log_l10_from_y_rng(y, em, &mut rng).cast_unsigned();
        let c = uv_encode_rng(u, v, em, &mut rng);
        let uv14 = c.max(0).cast_unsigned();
        (l10 << 14) | (uv14 & 0x3FFF)
    })
}

/// Decodes a 32-bit `LogLuv32` pixel into CIE `[X, Y, Z]`.
///
/// # Safety
///
/// `xyz` must be null or valid for writes of 3 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LogLuv32toXYZ(p32: u32, xyz: *mut f32) {
    catch_c((), || {
        if xyz.is_null() {
            return;
        }
        let l16 = ((p32 >> 16) & 0xFFFF).cast_signed();
        let y = LogL16toY(l16);
        let out = if y <= 0.0 {
            [0.0_f32; 3]
        } else {
            let u = (f64::from((p32 >> 8) & 0xFF) + 0.5) / UV_NDIVS;
            let v = (f64::from(p32 & 0xFF) + 0.5) / UV_NDIVS;
            uv_to_xyz(u, v, y)
        };
        // SAFETY: Caller guarantees `xyz` points to 3 writable `f32` elements.
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), xyz, 3) };
    });
}

/// Encodes CIE `[X, Y, Z]` into a 32-bit `LogLuv32` pixel.
///
/// # Safety
///
/// `xyz` must be null or valid for reads of 3 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LogLuv32fromXYZ(xyz: *const f32, em: c_int) -> u32 {
    catch_c(0, || {
        if xyz.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees `xyz` points to 3 readable `f32` elements.
        let vals = unsafe { [xyz.read(), xyz.add(1).read(), xyz.add(2).read()] };
        let mut rng = 0xE703_7ED1_A0B4_28DB_u64;
        let (u, v, y) = xyz_to_uv(vals);
        let l16 = log_l16_from_y_rng(y, em, &mut rng).cast_unsigned() & 0xFFFF;
        let du = dither_offset(em, &mut rng);
        let dv = dither_offset(em, &mut rng);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let u8_val = (u * UV_NDIVS + du).floor().clamp(0.0, 255.0) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let v8_val = (v * UV_NDIVS + dv).floor().clamp(0.0, 255.0) as u32;
        (l16 << 16) | (u8_val << 8) | v8_val
    })
}

/// Converts CIE `[X, Y, Z]` to 24-bit `[R, G, B]` using SGI/Radiance `sqrt` gamma.
///
/// # Safety
///
/// `xyz` must be valid for reads of 3 `f32` values and `rgb` valid for writes of 3 `u8` values.
#[unsafe(no_mangle)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub unsafe extern "C" fn XYZtoRGB24(xyz: *const f32, rgb: *mut u8) {
    catch_c((), || {
        if xyz.is_null() || rgb.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `xyz` points to 3 readable `f32` elements.
        let vals = unsafe { [xyz.read(), xyz.add(1).read(), xyz.add(2).read()] };
        let x = f64::from(vals[0]);
        let y = f64::from(vals[1]);
        let z = f64::from(vals[2]);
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
        let out = [to_u8(r_lin), to_u8(g_lin), to_u8(b_lin)];
        // SAFETY: Caller guarantees `rgb` points to 3 writable `u8` bytes.
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), rgb, 3) };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_l16_dither_clamp_boundaries() {
        let near_max = 2.0_f64.powf(32766.3 / 256.0 - 64.0);
        for seed in 0..8u64 {
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
            let pos = log_l16_from_y_rng(near_max, 1, &mut rng);
            let neg = log_l16_from_y_rng(-near_max, 1, &mut rng);
            assert!((0..=0x7FFF).contains(&pos));
            assert!((-32768..0).contains(&neg));
        }
        let mut rng0 = 1u64;
        assert_eq!(log_l16_from_y_rng(1e20, 1, &mut rng0), 0x7FFF);
        assert_eq!(log_l16_from_y_rng(-1e20, 1, &mut rng0), 0xFFFF);
    }
}
