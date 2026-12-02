// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Runtime-dispatched 8x8 FDCT and IDCT wrappers backed by `tiff_simd::jpeg_simd`.

use tiff_simd::SimdLevel;
pub(crate) use tiff_simd::jpeg_simd::FastQuantTable;
use tiff_simd::jpeg_simd::{
    fdct8x8_quant_u8_strided_with_level, fdct8x8_quant_u12_with_level, idct8x8_u8_with_level,
    idct8x8_u12_with_level,
};

use crate::markers::{QuantTable, ZIGZAG_TO_NATURAL};

#[rustfmt::skip]
const AAN_SCALES: [f64; 8] = [
    1.0,
    1.387_039_845_322_147_5,
    1.306_562_964_876_376_6,
    1.175_875_602_419_358_8,
    1.0,
    0.785_694_958_387_102_2,
    0.541_196_100_146_197,
    0.275_899_379_282_943,
];

#[rustfmt::skip]
const ZIGZAG_NAT_U8: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = ZIGZAG_TO_NATURAL[i] as u8;
        i += 1;
    }
    out
};

/// Precomputed reciprocal quantization table for 8-block batched 16-bit integer AAN FDCT.
pub(crate) struct AanQuantTable {
    recip_zz: [u16; 64],
    corr_zz: [u16; 64],
    extra_shift: u8,
}

impl AanQuantTable {
    /// Build an AAN quantizer for `quant`, selecting the highest precision `16 + extra_shift`
    /// (`extra_shift in 0..=3`) where every reciprocal and rounding bias fits safely in `u16`.
    pub(crate) fn new(quant: &[u16; 64]) -> Option<Self> {
        for extra_shift in (0u8..=3).rev() {
            let mut recip_zz = [0u16; 64];
            let mut corr_zz = [0u16; 64];
            let shift = f64::from(1u32 << (16 + u32::from(extra_shift)));
            let mut ok = true;
            for z in 0..64 {
                let ni = usize::from(ZIGZAG_NAT_U8[z]);
                let qval = quant[ni];
                if qval == 0 || qval > 1024 {
                    return None;
                }
                let row = ni / 8;
                let col = ni % 8;
                let eff_q = 16.0 * AAN_SCALES[row] * AAN_SCALES[col] * f64::from(qval);
                let recip = (shift / eff_q).round();
                let corr = (eff_q * 0.5).round();
                if recip > 65535.0 || corr > 39000.0 {
                    ok = false;
                    break;
                }
                recip_zz[z] = recip as u16;
                corr_zz[z] = corr as u16;
            }
            if ok {
                return Some(Self {
                    recip_zz,
                    corr_zz,
                    extra_shift,
                });
            }
        }
        None
    }
}

/// Zigzag-ordered division-free quantization parameters for 8-block batched ISLOW integer FDCT.
#[derive(Clone, Copy)]
pub(crate) struct FastQuantZz {
    recip_zz: [u32; 64],
    corr_zz: [u16; 64],
    shift_zz: [u8; 64],
    fits_u32: bool,
}

impl FastQuantZz {
    /// Build zigzag-ordered fast quantizer matching `tiff_simd::jpeg_simd::FastQuantTable`.
    pub(crate) fn from_fast(fqt: &FastQuantTable) -> Self {
        let mut recip_zz = [0u32; 64];
        let mut corr_zz = [0u16; 64];
        let mut shift_zz = [0u8; 64];
        let rec = fqt.reciprocals();
        let cor = fqt.corrections();
        let sh = fqt.shifts();
        let qvals = fqt.quant_values();
        let mut fits_u32 = true;
        for z in 0..64 {
            let ni = usize::from(ZIGZAG_NAT_U8[z]);
            recip_zz[z] = rec[ni];
            corr_zz[z] = cor[ni];
            shift_zz[z] = sh[ni];
            if qvals[ni] > 16384 {
                fits_u32 = false;
            }
        }
        Self {
            recip_zz,
            corr_zz,
            shift_zz,
            fits_u32,
        }
    }
}

/// Forward 8-block ISLOW integer LLM DCT passes (`CONST_BITS = 13`, `PASS1_BITS = 2`),
/// matching `libjpeg-turbo` `jfdctint.c` / `tiff-simd` `fdct8x8_quant_u8_strided` bit-for-bit.
#[inline]
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
fn fdct_islow_8x8_pass12(samples: &[u8], stride: usize) -> [[i32; 8]; 64] {
    let samples = &samples[..7 * stride + 64];
    let mut g = [[0i32; 8]; 64];

    for r in 0..8 {
        let s = &samples[r * stride..r * stride + 64];
        let mut rows_u64 = [0u64; 8];
        for b in 0..8 {
            rows_u64[b] = u64::from_le_bytes(s[b * 8..b * 8 + 8].try_into().unwrap());
        }
        let base = r * 8;
        for c in 0..8 {
            let shift = c * 8;
            g[base + c] = [
                (((rows_u64[0] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[1] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[2] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[3] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[4] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[5] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[6] >> shift) & 0xFF) as i32) - 128,
                (((rows_u64[7] >> shift) & 0xFF) as i32) - 128,
            ];
        }
    }

    // Pass 1: horizontal rows (`PASS1_BITS = 2`, `CONST_BITS - PASS1_BITS = 11`).
    for r in 0..8 {
        let base = r * 8;
        for b in 0..8 {
            let x0 = g[base][b];
            let x1 = g[base + 1][b];
            let x2 = g[base + 2][b];
            let x3 = g[base + 3][b];
            let x4 = g[base + 4][b];
            let x5 = g[base + 5][b];
            let x6 = g[base + 6][b];
            let x7 = g[base + 7][b];

            let t0 = x0 + x7;
            let t7 = x0 - x7;
            let t1 = x1 + x6;
            let t6 = x1 - x6;
            let t2 = x2 + x5;
            let t5 = x2 - x5;
            let t3 = x3 + x4;
            let t4 = x3 - x4;

            let t10 = t0 + t3;
            let t13 = t0 - t3;
            let t11 = t1 + t2;
            let t12 = t1 - t2;

            g[base][b] = (t10 + t11) << 2;
            g[base + 4][b] = (t10 - t11) << 2;
            let z1 = (t12 + t13) * FIX_0_541_196_100;
            g[base + 2][b] = (z1 + t13 * FIX_0_765_366_865 + (1 << 10)) >> 11;
            g[base + 6][b] = (z1 - t12 * FIX_1_847_759_065 + (1 << 10)) >> 11;

            let z1o = t4 + t7;
            let z2o = t5 + t6;
            let z3o = t4 + t6;
            let z4o = t5 + t7;
            let z5o = (z3o + z4o) * FIX_1_175_875_602;
            let o7 = t4 * FIX_0_298_631_336;
            let o5 = t5 * FIX_2_053_119_869;
            let o3 = t6 * FIX_3_072_711_026;
            let o1 = t7 * FIX_1_501_321_110;
            let z1o = z1o * (-FIX_0_899_976_223);
            let z2o = z2o * (-FIX_2_562_915_447);
            let z3o = z3o * (-FIX_1_961_570_560) + z5o;
            let z4o = z4o * (-FIX_0_390_180_644) + z5o;

            g[base + 7][b] = (o7 + z1o + z3o + (1 << 10)) >> 11;
            g[base + 5][b] = (o5 + z2o + z4o + (1 << 10)) >> 11;
            g[base + 3][b] = (o3 + z2o + z3o + (1 << 10)) >> 11;
            g[base + 1][b] = (o1 + z1o + z4o + (1 << 10)) >> 11;
        }
    }

    // Pass 2: vertical columns (DC shift `PASS1_BITS + 3 = 5`, AC shift `18`).
    for c in 0..8 {
        for b in 0..8 {
            let x0 = g[c][b];
            let x1 = g[8 + c][b];
            let x2 = g[16 + c][b];
            let x3 = g[24 + c][b];
            let x4 = g[32 + c][b];
            let x5 = g[40 + c][b];
            let x6 = g[48 + c][b];
            let x7 = g[56 + c][b];

            let t0 = x0 + x7;
            let t7 = x0 - x7;
            let t1 = x1 + x6;
            let t6 = x1 - x6;
            let t2 = x2 + x5;
            let t5 = x2 - x5;
            let t3 = x3 + x4;
            let t4 = x3 - x4;

            let t10 = t0 + t3;
            let t13 = t0 - t3;
            let t11 = t1 + t2;
            let t12 = t1 - t2;

            g[c][b] = (t10 + t11 + 16) >> 5;
            g[32 + c][b] = (t10 - t11 + 16) >> 5;
            let z1 = (t12 + t13) * FIX_0_541_196_100;
            g[16 + c][b] = (z1 + t13 * FIX_0_765_366_865 + (1 << 17)) >> 18;
            g[48 + c][b] = (z1 - t12 * FIX_1_847_759_065 + (1 << 17)) >> 18;

            let z1o = t4 + t7;
            let z2o = t5 + t6;
            let z3o = t4 + t6;
            let z4o = t5 + t7;
            let z5o = (z3o + z4o) * FIX_1_175_875_602;
            let o7 = t4 * FIX_0_298_631_336;
            let o5 = t5 * FIX_2_053_119_869;
            let o3 = t6 * FIX_3_072_711_026;
            let o1 = t7 * FIX_1_501_321_110;
            let z1o = z1o * (-FIX_0_899_976_223);
            let z2o = z2o * (-FIX_2_562_915_447);
            let z3o = z3o * (-FIX_1_961_570_560) + z5o;
            let z4o = z4o * (-FIX_0_390_180_644) + z5o;

            g[56 + c][b] = (o7 + z1o + z3o + (1 << 17)) >> 18;
            g[40 + c][b] = (o5 + z2o + z4o + (1 << 17)) >> 18;
            g[24 + c][b] = (o3 + z2o + z3o + (1 << 17)) >> 18;
            g[8 + c][b] = (o1 + z1o + z4o + (1 << 17)) >> 18;
        }
    }

    g
}

#[inline]
fn quant_8_islow(v_arr: [i32; 8], r: u32, cr: u16, sh: u8, fits_u32: bool) -> [i16; 8] {
    let mut row_res = [0i16; 8];
    if fits_u32 {
        let cr32 = u32::from(cr);
        let sh32 = u32::from(sh);
        for b in 0..8 {
            let v = v_arr[b];
            let sign = v >> 31;
            let abs_v = ((v ^ sign) - sign) as u32;
            let q = (((abs_v + cr32) * r) >> sh32) as i32;
            row_res[b] = ((q ^ sign) - sign) as i16;
        }
    } else if sh < 64 {
        let cr64 = u64::from(cr);
        let r64 = u64::from(r);
        let sh32 = u32::from(sh);
        for b in 0..8 {
            let v = v_arr[b];
            let sign = v >> 31;
            let abs_v = ((v ^ sign) - sign) as u64;
            let q = (((abs_v + cr64) * r64) >> sh32).min(i32::MAX as u64) as i32;
            row_res[b] = ((q ^ sign) - sign).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
    row_res
}

/// Forward 8x8 ISLOW integer DCT + quantization for 8 horizontally contiguous blocks (`64` px wide).
///
/// Caller must ensure `samples.len() >= 7 * stride + 64`.
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
pub(crate) fn fdct_quantize_islow_8bit_batch8(
    samples: &[u8],
    stride: usize,
    fqt: &FastQuantZz,
    out_zz: &mut [[i16; 64]],
) {
    let out_zz = &mut out_zz[..8];
    let g = fdct_islow_8x8_pass12(samples, stride);

    for cz in 0..8 {
        let mut q8 = [[0i16; 8]; 8];
        for k in 0..8 {
            let z = cz * 8 + k;
            let ni = usize::from(ZIGZAG_NAT_U8[z]);
            q8[k] = quant_8_islow(
                g[ni],
                fqt.recip_zz[z],
                fqt.corr_zz[z],
                fqt.shift_zz[z],
                fqt.fits_u32,
            );
        }
        for b in 0..8 {
            for k in 0..8 {
                out_zz[b][cz * 8 + k] = q8[k][b];
            }
        }
    }
}

/// Forward 8x8 ISLOW integer DCT + quantization into row-major `[zigzag][block]` layout plus
/// transposed per-block 64-bit nonzero masks. Uses AVX2 `fdct8x8_quant_u8_strided_with_level`
/// when available and falls back to scalar batched ISLOW otherwise.
#[allow(clippy::needless_range_loop)]
pub(crate) fn fdct_quantize_islow_8bit_batch8_row(
    samples: &[u8],
    stride: usize,
    fqt_simd: &FastQuantTable,
    fqt: &FastQuantZz,
    out_row: &mut [[i16; 8]; 64],
    nz_masks: &mut [u64; 8],
    level: SimdLevel,
) {
    if level == SimdLevel::Avx2 {
        let mut zz8 = [[0i16; 64]; 8];
        for b in 0..8 {
            fdct8x8_quant_u8_strided_with_level(
                &samples[b * 8..],
                stride,
                fqt_simd,
                &mut zz8[b],
                &ZIGZAG_TO_NATURAL,
                level,
            );
        }
        for z in 0..64 {
            out_row[z] = [
                zz8[0][z], zz8[1][z], zz8[2][z], zz8[3][z], zz8[4][z], zz8[5][z], zz8[6][z],
                zz8[7][z],
            ];
        }
    } else {
        let g = fdct_islow_8x8_pass12(samples, stride);
        for z in 0..64 {
            let ni = usize::from(ZIGZAG_NAT_U8[z]);
            out_row[z] = quant_8_islow(
                g[ni],
                fqt.recip_zz[z],
                fqt.corr_zz[z],
                fqt.shift_zz[z],
                fqt.fits_u32,
            );
        }
    }

    let mut bnz = [[0u8; 8]; 64];
    for z in 0..64 {
        let r = out_row[z];
        bnz[z] = [
            u8::from(r[0] != 0),
            u8::from(r[1] != 0),
            u8::from(r[2] != 0),
            u8::from(r[3] != 0),
            u8::from(r[4] != 0),
            u8::from(r[5] != 0),
            u8::from(r[6] != 0),
            u8::from(r[7] != 0),
        ];
    }
    let mut nz = [0u64; 8];
    for cz in 0..8 {
        let base = cz * 8;
        let acc = u64::from_le_bytes(bnz[base])
            | (u64::from_le_bytes(bnz[base + 1]) << 1)
            | (u64::from_le_bytes(bnz[base + 2]) << 2)
            | (u64::from_le_bytes(bnz[base + 3]) << 3)
            | (u64::from_le_bytes(bnz[base + 4]) << 4)
            | (u64::from_le_bytes(bnz[base + 5]) << 5)
            | (u64::from_le_bytes(bnz[base + 6]) << 6)
            | (u64::from_le_bytes(bnz[base + 7]) << 7);
        let bytes = acc.to_le_bytes();
        let shift = cz * 8;
        for b in 0..8 {
            nz[b] |= u64::from(bytes[b]) << shift;
        }
    }
    *nz_masks = nz;
}

#[inline]
const fn mul16_aan<const ROUND: bool>(x: i16, c: i16) -> i16 {
    if ROUND {
        ((x as i32 * c as i32 + 32768) >> 16) as i16
    } else {
        ((x as i32 * c as i32) >> 16) as i16
    }
}

/// Run the shared 8-block 8x8 AAN integer FDCT passes (signed `-128` load `<< 4`, rounded `>> 2`
/// row pass, rounded `>> 1` col pass -> `2x` AAN fractional scale within `[-25781, 25781]`).
#[inline]
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
fn fdct_8x8_pass12<const ROUND: bool>(samples: &[u8], stride: usize) -> [[i16; 8]; 64] {
    const M1_SUB: i16 = 19195;
    const M2_ADD: i16 = 2700;
    const M4_ADD: i16 = 20091;
    const M5: i16 = 25080;

    let samples = &samples[..7 * stride + 64];
    let mut g = [[0i16; 8]; 64];

    for r in 0..8 {
        let s = &samples[r * stride..r * stride + 64];
        let mut rows_u64 = [0u64; 8];
        for b in 0..8 {
            rows_u64[b] = u64::from_le_bytes(s[b * 8..b * 8 + 8].try_into().unwrap());
        }
        let base = r * 8;
        for c in 0..8 {
            let shift = c * 8;
            g[base + c] = [
                (((rows_u64[0] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[1] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[2] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[3] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[4] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[5] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[6] >> shift) & 0xFF) as i16 - 128) << 4,
                (((rows_u64[7] >> shift) & 0xFF) as i16 - 128) << 4,
            ];
        }
    }

    for r in 0..8 {
        let base = r * 8;
        for b in 0..8 {
            let x0 = g[base][b];
            let x1 = g[base + 1][b];
            let x2 = g[base + 2][b];
            let x3 = g[base + 3][b];
            let x4 = g[base + 4][b];
            let x5 = g[base + 5][b];
            let x6 = g[base + 6][b];
            let x7 = g[base + 7][b];

            let t0 = x0.wrapping_add(x7);
            let t7 = x0.wrapping_sub(x7);
            let t1 = x1.wrapping_add(x6);
            let t6 = x1.wrapping_sub(x6);
            let t2 = x2.wrapping_add(x5);
            let t5 = x2.wrapping_sub(x5);
            let t3 = x3.wrapping_add(x4);
            let t4 = x3.wrapping_sub(x4);

            let t10 = t0.wrapping_add(t3).wrapping_add(2) >> 2;
            let t13 = t0.wrapping_sub(t3).wrapping_add(2) >> 2;
            let t11 = t1.wrapping_add(t2).wrapping_add(2) >> 2;
            let t12 = t1.wrapping_sub(t2).wrapping_add(2) >> 2;

            g[base][b] = t10.wrapping_add(t11);
            g[base + 4][b] = t10.wrapping_sub(t11);
            let s1 = t12.wrapping_add(t13);
            let z1 = s1.wrapping_sub(mul16_aan::<ROUND>(s1, M1_SUB));
            g[base + 2][b] = t13.wrapping_add(z1);
            g[base + 6][b] = t13.wrapping_sub(z1);

            let t10o = t4.wrapping_add(t5).wrapping_add(2) >> 2;
            let t11o = t5.wrapping_add(t6).wrapping_add(2) >> 2;
            let t12o = t6.wrapping_add(t7).wrapping_add(2) >> 2;
            let z5 = mul16_aan::<ROUND>(t10o.wrapping_sub(t12o), M5);
            let half_t10o = if ROUND {
                t10o.wrapping_add(1) >> 1
            } else {
                t10o >> 1
            };
            let z2 = half_t10o
                .wrapping_add(mul16_aan::<ROUND>(t10o, M2_ADD))
                .wrapping_add(z5);
            let z4 = t12o
                .wrapping_add(mul16_aan::<ROUND>(t12o, M4_ADD))
                .wrapping_add(z5);
            let z3 = t11o.wrapping_sub(mul16_aan::<ROUND>(t11o, M1_SUB));
            let t7s = t7.wrapping_add(2) >> 2;
            let z11 = t7s.wrapping_add(z3);
            let z13 = t7s.wrapping_sub(z3);
            g[base + 5][b] = z13.wrapping_add(z2);
            g[base + 3][b] = z13.wrapping_sub(z2);
            g[base + 1][b] = z11.wrapping_add(z4);
            g[base + 7][b] = z11.wrapping_sub(z4);
        }
    }

    for c in 0..8 {
        for b in 0..8 {
            let x0 = g[c][b];
            let x1 = g[8 + c][b];
            let x2 = g[16 + c][b];
            let x3 = g[24 + c][b];
            let x4 = g[32 + c][b];
            let x5 = g[40 + c][b];
            let x6 = g[48 + c][b];
            let x7 = g[56 + c][b];

            let t0 = x0.wrapping_add(x7);
            let t7 = x0.wrapping_sub(x7);
            let t1 = x1.wrapping_add(x6);
            let t6 = x1.wrapping_sub(x6);
            let t2 = x2.wrapping_add(x5);
            let t5 = x2.wrapping_sub(x5);
            let t3 = x3.wrapping_add(x4);
            let t4 = x3.wrapping_sub(x4);

            let t10 = t0.wrapping_add(t3).wrapping_add(1) >> 1;
            let t13 = t0.wrapping_sub(t3).wrapping_add(1) >> 1;
            let t11 = t1.wrapping_add(t2).wrapping_add(1) >> 1;
            let t12 = t1.wrapping_sub(t2).wrapping_add(1) >> 1;

            g[c][b] = t10.wrapping_add(t11);
            g[32 + c][b] = t10.wrapping_sub(t11);
            let s1 = t12.wrapping_add(t13);
            let z1 = s1.wrapping_sub(mul16_aan::<ROUND>(s1, M1_SUB));
            g[16 + c][b] = t13.wrapping_add(z1);
            g[48 + c][b] = t13.wrapping_sub(z1);

            let t10o = t4.wrapping_add(t5).wrapping_add(1) >> 1;
            let t11o = t5.wrapping_add(t6).wrapping_add(1) >> 1;
            let t12o = t6.wrapping_add(t7).wrapping_add(1) >> 1;
            let z5 = mul16_aan::<ROUND>(t10o.wrapping_sub(t12o), M5);
            let half_t10o = if ROUND {
                t10o.wrapping_add(1) >> 1
            } else {
                t10o >> 1
            };
            let z2 = half_t10o
                .wrapping_add(mul16_aan::<ROUND>(t10o, M2_ADD))
                .wrapping_add(z5);
            let z4 = t12o
                .wrapping_add(mul16_aan::<ROUND>(t12o, M4_ADD))
                .wrapping_add(z5);
            let z3 = t11o.wrapping_sub(mul16_aan::<ROUND>(t11o, M1_SUB));
            let t7s = t7.wrapping_add(1) >> 1;
            let z11 = t7s.wrapping_add(z3);
            let z13 = t7s.wrapping_sub(z3);
            g[40 + c][b] = z13.wrapping_add(z2);
            g[24 + c][b] = z13.wrapping_sub(z2);
            g[8 + c][b] = z11.wrapping_add(z4);
            g[56 + c][b] = z11.wrapping_sub(z4);
        }
    }

    g
}

/// Forward 8x8 AAN integer DCT + quantization for 8 horizontally contiguous blocks (`64` px wide).
///
/// Caller must ensure `samples.len() >= 7 * stride + 64`.
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
pub(crate) fn fdct_quantize_8bit_batch8(
    samples: &[u8],
    stride: usize,
    aan: &AanQuantTable,
    out_zz: &mut [[i16; 64]],
) {
    let out_zz = &mut out_zz[..8];
    let g = if aan.extra_shift <= 1 {
        fdct_8x8_pass12::<true>(samples, stride)
    } else {
        fdct_8x8_pass12::<false>(samples, stride)
    };
    let extra = u16::from(aan.extra_shift);

    for cz in 0..8 {
        let mut q8 = [[0i16; 8]; 8];
        for k in 0..8 {
            let z = cz * 8 + k;
            let ni = usize::from(ZIGZAG_NAT_U8[z]);
            let r = aan.recip_zz[z];
            let cr = aan.corr_zz[z];
            for b in 0..8 {
                let v = g[ni][b];
                let sign = v >> 15;
                let abs_v = ((v ^ sign).wrapping_sub(sign)) as u16;
                let prod_hi = ((u32::from(abs_v.wrapping_add(cr)) * u32::from(r)) >> 16) as u16;
                let q = (prod_hi >> extra) as i16;
                q8[k][b] = (q ^ sign).wrapping_sub(sign);
            }
        }
        for b in 0..8 {
            for k in 0..8 {
                out_zz[b][cz * 8 + k] = q8[k][b];
            }
        }
    }
}

/// Forward 8x8 AAN integer DCT + quantization into row-major `[zigzag][block]` layout plus
/// transposed per-block 64-bit nonzero masks, eliminating both `8x8` output transpose and Huffman rescan.
#[allow(clippy::needless_range_loop)]
pub(crate) fn fdct_quantize_8bit_batch8_row(
    samples: &[u8],
    stride: usize,
    aan: &AanQuantTable,
    out_row: &mut [[i16; 8]; 64],
    nz_masks: &mut [u64; 8],
) {
    let g = if aan.extra_shift <= 1 {
        fdct_8x8_pass12::<true>(samples, stride)
    } else {
        fdct_8x8_pass12::<false>(samples, stride)
    };
    let extra = u16::from(aan.extra_shift);

    for z in 0..64 {
        let ni = usize::from(ZIGZAG_NAT_U8[z]);
        let r = aan.recip_zz[z];
        let cr = aan.corr_zz[z];
        let v_arr = g[ni];
        let mut row_res = [0i16; 8];
        for b in 0..8 {
            let v = v_arr[b];
            let sign = v >> 15;
            let abs_v = ((v ^ sign).wrapping_sub(sign)) as u16;
            let prod_hi = ((u32::from(abs_v.wrapping_add(cr)) * u32::from(r)) >> 16) as u16;
            let q = (prod_hi >> extra) as i16;
            row_res[b] = (q ^ sign).wrapping_sub(sign);
        }
        out_row[z] = row_res;
    }

    let mut bnz = [[0u8; 8]; 64];
    for z in 0..64 {
        let r = out_row[z];
        bnz[z] = [
            u8::from(r[0] != 0),
            u8::from(r[1] != 0),
            u8::from(r[2] != 0),
            u8::from(r[3] != 0),
            u8::from(r[4] != 0),
            u8::from(r[5] != 0),
            u8::from(r[6] != 0),
            u8::from(r[7] != 0),
        ];
    }
    let mut nz = [0u64; 8];
    for cz in 0..8 {
        let base = cz * 8;
        let acc = u64::from_le_bytes(bnz[base])
            | (u64::from_le_bytes(bnz[base + 1]) << 1)
            | (u64::from_le_bytes(bnz[base + 2]) << 2)
            | (u64::from_le_bytes(bnz[base + 3]) << 3)
            | (u64::from_le_bytes(bnz[base + 4]) << 4)
            | (u64::from_le_bytes(bnz[base + 5]) << 5)
            | (u64::from_le_bytes(bnz[base + 6]) << 6)
            | (u64::from_le_bytes(bnz[base + 7]) << 7);
        let bytes = acc.to_le_bytes();
        let shift = cz * 8;
        for b in 0..8 {
            nz[b] |= u64::from(bytes[b]) << shift;
        }
    }
    *nz_masks = nz;
}

/// Perform forward 8x8 integer DCT directly from a strided 8-bit slice using a precomputed
/// [`FastQuantTable`] and detected [`SimdLevel`].
#[inline]
pub(crate) fn fdct_quantize_8bit_strided_with_level(
    samples: &[u8],
    stride: usize,
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    level: SimdLevel,
) {
    fdct8x8_quant_u8_strided_with_level(samples, stride, quant, out_zz, &ZIGZAG_TO_NATURAL, level);
}

/// Perform forward 8x8 integer DCT on 12-bit samples using a precomputed [`FastQuantTable`]
/// and [`SimdLevel`].
#[inline]
pub(crate) fn fdct_quantize_12bit_with_level(
    block_u16: &[u16; 64],
    quant: &FastQuantTable,
    out_zz: &mut [i16; 64],
    level: SimdLevel,
) {
    fdct8x8_quant_u12_with_level(block_u16, quant, out_zz, &ZIGZAG_TO_NATURAL, level);
}

const IDCT_CONST_BITS: u32 = 13;
const IDCT_PASS1_BITS_8: u32 = 2;
const FIX_0_298_631_336: i32 = 2446;
const FIX_0_390_180_644: i32 = 3196;
const FIX_0_541_196_100: i32 = 4433;
const FIX_0_765_366_865: i32 = 6270;
const FIX_0_899_976_223: i32 = 7373;
const FIX_1_175_875_602: i32 = 9633;
const FIX_1_501_321_110: i32 = 12299;
const FIX_1_847_759_065: i32 = 15137;
const FIX_1_961_570_560: i32 = 16069;
const FIX_2_053_119_869: i32 = 16819;
const FIX_2_562_915_447: i32 = 20995;
const FIX_3_072_711_026: i32 = 25172;

#[inline]
fn idct_1d_8tap(c: [i32; 8], shift: u32) -> [i32; 8] {
    let z2 = c[2];
    let z3 = c[6];
    let z1 = (z2 + z3) * FIX_0_541_196_100;
    let tmp2 = z1 + z3 * (-FIX_1_847_759_065);
    let tmp3 = z1 + z2 * FIX_0_765_366_865;
    let tmp0 = (c[0] + c[4]) << IDCT_CONST_BITS;
    let tmp1 = (c[0] - c[4]) << IDCT_CONST_BITS;
    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let o1 = c[7];
    let o2 = c[5];
    let o3 = c[3];
    let o4 = c[1];
    let p1 = o1 + o4;
    let p2 = o2 + o3;
    let p3 = o1 + o3;
    let p4 = o2 + o4;
    let p5 = (p3 + p4) * FIX_1_175_875_602;
    let t1 = o1 * FIX_0_298_631_336;
    let t2 = o2 * FIX_2_053_119_869;
    let t3 = o3 * FIX_3_072_711_026;
    let t4 = o4 * FIX_1_501_321_110;
    let p1 = p1 * (-FIX_0_899_976_223);
    let p2 = p2 * (-FIX_2_562_915_447);
    let p3 = p3 * (-FIX_1_961_570_560) + p5;
    let p4 = p4 * (-FIX_0_390_180_644) + p5;
    let b7 = t1 + p1 + p3;
    let b5 = t2 + p2 + p4;
    let b3 = t3 + p2 + p3;
    let b1 = t4 + p1 + p4;
    let bias = 1 << (shift - 1);
    [
        (tmp10 + b1 + bias) >> shift,
        (tmp11 + b3 + bias) >> shift,
        (tmp12 + b5 + bias) >> shift,
        (tmp13 + b7 + bias) >> shift,
        (tmp13 - b7 + bias) >> shift,
        (tmp12 - b5 + bias) >> shift,
        (tmp11 - b3 + bias) >> shift,
        (tmp10 - b1 + bias) >> shift,
    ]
}

#[inline]
fn idct_1d_2tap(x0: i32, x1: i32, shift: u32) -> [i32; 8] {
    let w0 = x0 << IDCT_CONST_BITS;
    let oz5 = x1 * FIX_1_175_875_602;
    let z1 = x1 * (-FIX_0_899_976_223);
    let z4 = x1 * (-FIX_0_390_180_644) + oz5;
    let p0 = z1 + oz5;
    let p1 = z4;
    let p2 = oz5;
    let p3 = x1 * FIX_1_501_321_110 + z1 + z4;
    let bias = 1 << (shift - 1);
    [
        (w0 + p3 + bias) >> shift,
        (w0 + p2 + bias) >> shift,
        (w0 + p1 + bias) >> shift,
        (w0 + p0 + bias) >> shift,
        (w0 - p0 + bias) >> shift,
        (w0 - p1 + bias) >> shift,
        (w0 - p2 + bias) >> shift,
        (w0 - p3 + bias) >> shift,
    ]
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn dequant_elem_exact(c: i32, q: u16) -> i32 {
    (c.clamp(-16384, 16384) * i32::from(q)).clamp(-16384, 16383)
}

/// Bit-exact 8-bit 1-AC (`(0,0)` + `(0,1)`) IDCT matching `tiff_simd::jpeg_simd::idct8x8_u8`.
#[inline]
fn idct_8bit_1ac_strided(
    dc_coef: i32,
    ac_coef: i32,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    let c0 = dequant_elem_exact(dc_coef, quant.values[0]);
    let c1 = dequant_elem_exact(ac_coef, quant.values[1]);
    let w0 = (c0 << IDCT_PASS1_BITS_8).clamp(-16384, 16383);
    let w1 = (c1 << IDCT_PASS1_BITS_8).clamp(-16384, 16383);
    let res = idct_1d_2tap(w0, w1, IDCT_CONST_BITS + IDCT_PASS1_BITS_8 + 3);
    let row = [
        (res[0] + 128).clamp(0, 255) as u8,
        (res[1] + 128).clamp(0, 255) as u8,
        (res[2] + 128).clamp(0, 255) as u8,
        (res[3] + 128).clamp(0, 255) as u8,
        (res[4] + 128).clamp(0, 255) as u8,
        (res[5] + 128).clamp(0, 255) as u8,
        (res[6] + 128).clamp(0, 255) as u8,
        (res[7] + 128).clamp(0, 255) as u8,
    ];
    for r in 0..8 {
        out[r * stride..r * stride + 8].copy_from_slice(&row);
    }
}

/// Bit-exact 8-bit 1-vertical-AC (`(0,0)` + `(1,0)`) IDCT matching `tiff_simd::jpeg_simd::idct8x8_u8`.
#[inline]
fn idct_8bit_1col_strided(
    dc_coef: i32,
    ac10_coef: i32,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    let c0 = dequant_elem_exact(dc_coef, quant.values[0]);
    let c1 = dequant_elem_exact(ac10_coef, quant.values[8]);
    let col = idct_1d_2tap(c0, c1, IDCT_CONST_BITS - IDCT_PASS1_BITS_8);
    for (r, &w) in col.iter().enumerate() {
        let wc = w.clamp(-16384, 16383);
        let val = (((wc + 16) >> 5) + 128).clamp(0, 255) as u8;
        out[r * stride..r * stride + 8].fill(val);
    }
}

/// Bit-exact 8-bit `2x2` upper-left IDCT (`{0,1,8,9}`) matching `tiff_simd::jpeg_simd::idct8x8_u8`.
#[inline]
fn idct_8bit_2x2_strided(
    coeffs_nat: &[i32; 64],
    dc_coef: i32,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    let c00 = dequant_elem_exact(dc_coef, quant.values[0]);
    let c01 = dequant_elem_exact(coeffs_nat[1], quant.values[1]);
    let c10 = dequant_elem_exact(coeffs_nat[8], quant.values[8]);
    let c11 = dequant_elem_exact(coeffs_nat[9], quant.values[9]);
    let col0 = idct_1d_2tap(c00, c10, IDCT_CONST_BITS - IDCT_PASS1_BITS_8);
    let col1 = if c11 == 0 {
        [(c01 << IDCT_PASS1_BITS_8).clamp(-16384, 16383); 8]
    } else {
        idct_1d_2tap(c01, c11, IDCT_CONST_BITS - IDCT_PASS1_BITS_8)
    };
    let shift2 = IDCT_CONST_BITS + IDCT_PASS1_BITS_8 + 3;
    for r in 0..8 {
        let w0 = col0[r].clamp(-16384, 16383);
        let w1 = col1[r].clamp(-16384, 16383);
        let res = idct_1d_2tap(w0, w1, shift2);
        let dst = &mut out[r * stride..r * stride + 8];
        for c in 0..8 {
            dst[c] = (res[c] + 128).clamp(0, 255) as u8;
        }
    }
}

/// Bit-exact 8-bit row-0 IDCT (`coeffs[1..64]` nonzero only in `0..8`) matching `idct8x8_u8`.
#[inline]
fn idct_8bit_row0_strided(
    coeffs_nat: &[i32; 64],
    dc_coef: i32,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    let mut w = [0i32; 8];
    w[0] = (dequant_elem_exact(dc_coef, quant.values[0]) << IDCT_PASS1_BITS_8).clamp(-16384, 16383);
    for k in 1..8 {
        let d = dequant_elem_exact(coeffs_nat[k], quant.values[k]);
        w[k] = (d << IDCT_PASS1_BITS_8).clamp(-16384, 16383);
    }
    let res = idct_1d_8tap(w, IDCT_CONST_BITS + IDCT_PASS1_BITS_8 + 3);
    let row = [
        (res[0] + 128).clamp(0, 255) as u8,
        (res[1] + 128).clamp(0, 255) as u8,
        (res[2] + 128).clamp(0, 255) as u8,
        (res[3] + 128).clamp(0, 255) as u8,
        (res[4] + 128).clamp(0, 255) as u8,
        (res[5] + 128).clamp(0, 255) as u8,
        (res[6] + 128).clamp(0, 255) as u8,
        (res[7] + 128).clamp(0, 255) as u8,
    ];
    for r in 0..8 {
        out[r * stride..r * stride + 8].copy_from_slice(&row);
    }
}

/// Bit-exact 8-bit col-0 IDCT (nonzero only in `0,8,16,...,56`) matching `idct8x8_u8`.
#[inline]
fn idct_8bit_col0_strided(
    coeffs_nat: &[i32; 64],
    dc_coef: i32,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    let mut c = [0i32; 8];
    c[0] = dequant_elem_exact(dc_coef, quant.values[0]);
    for (r, slot) in c.iter_mut().enumerate().skip(1) {
        let idx = r * 8;
        *slot = dequant_elem_exact(coeffs_nat[idx], quant.values[idx]);
    }
    let col = idct_1d_8tap(c, IDCT_CONST_BITS - IDCT_PASS1_BITS_8);
    for (r, &w) in col.iter().enumerate() {
        let wc = w.clamp(-16384, 16383);
        let val = (((wc + 16) >> 5) + 128).clamp(0, 255) as u8;
        out[r * stride..r * stride + 8].copy_from_slice(&[val; 8]);
    }
}

/// Perform 8-bit integer IDCT directly from natural-order coefficients using fast bit-exact
/// sparse paths driven by `nat_or`, falling back to `tiff_simd::jpeg_simd::idct8x8_u8_with_level`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn idct_8bit_natural_sparse_strided_inlined(
    coeffs_nat: &mut [i32; 64],
    dc_coef: i32,
    nat_or: u8,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
    level: SimdLevel,
) {
    if nat_or >= 8 && (nat_or & 7) != 0 && nat_or != 9 {
        coeffs_nat[0] = dc_coef;
        idct8x8_u8_with_level(coeffs_nat, &quant.values, out, stride, level);
        return;
    }
    idct_8bit_sparse_fallback(coeffs_nat, dc_coef, nat_or, quant, out, stride);
}

/// Perform 8-bit integer IDCT directly from natural-order coefficients using fast bit-exact
/// sparse paths driven by the bitwise OR `nat_or` of nonzero natural AC indices, falling back to
/// AVX2 `idct8x8_u8`.
#[inline]
pub(crate) fn idct_8bit_natural_sparse_strided(
    coeffs_nat: &mut [i32; 64],
    dc_coef: i32,
    nat_or: u8,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
    level: SimdLevel,
) {
    if nat_or >= 8 && (nat_or & 7) != 0 && nat_or != 9 {
        coeffs_nat[0] = dc_coef;
        idct8x8_u8_with_level(coeffs_nat, &quant.values, out, stride, level);
        return;
    }
    idct_8bit_sparse_fallback(coeffs_nat, dc_coef, nat_or, quant, out, stride);
}

#[inline(never)]
fn idct_8bit_sparse_fallback(
    coeffs_nat: &[i32; 64],
    dc_coef: i32,
    nat_or: u8,
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
) {
    if nat_or == 1 {
        idct_8bit_1ac_strided(dc_coef, coeffs_nat[1], quant, out, stride);
        return;
    }
    if nat_or == 8 {
        idct_8bit_1col_strided(dc_coef, coeffs_nat[8], quant, out, stride);
        return;
    }
    if (nat_or & !9) == 0 {
        idct_8bit_2x2_strided(coeffs_nat, dc_coef, quant, out, stride);
        return;
    }
    if nat_or < 8 {
        idct_8bit_row0_strided(coeffs_nat, dc_coef, quant, out, stride);
        return;
    }
    idct_8bit_col0_strided(coeffs_nat, dc_coef, quant, out, stride);
}

/// Fast DC-only 8-bit block fill bit-exact with `tiff_simd::jpeg_simd::idct8x8_u8` (`PASS1_BITS=2`).
#[inline]
pub(crate) fn idct_8bit_dc_only_strided(
    dc_coeff: i32,
    dc_quant: u16,
    out: &mut [u8],
    stride: usize,
) {
    let nat0 = dequant_elem_exact(dc_coeff, dc_quant);
    let ws0 = (nat0 << 2).clamp(-16384, 16383);
    let val = (((ws0 + 16) >> 5) + 128).clamp(0, 255) as u8;
    let row_bytes = [val; 8];
    for row in 0..8 {
        out[row * stride..row * stride + 8].copy_from_slice(&row_bytes);
    }
}

/// Dequantize zigzag-ordered `i16` coefficients and compute 8-bit IDCT directly into a strided plane,
/// intended for inline execution inside `dispatch_fast_ctx_with_level`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn dequantize_idct_8bit_zigzag_strided_inlined(
    coeffs_zz: &[i16; 64],
    quant: &QuantTable,
    out: &mut [u8],
    stride: usize,
    level: SimdLevel,
) {
    let ac_or = coeffs_zz[1..].iter().fold(0i16, |acc, &c| acc | c);
    if ac_or == 0 {
        idct_8bit_dc_only_strided(i32::from(coeffs_zz[0]), quant.values[0], out, stride);
        return;
    }
    let mut nat = [0i32; 64];
    for (zz_idx, &nat_idx) in ZIGZAG_NAT_U8.iter().enumerate() {
        nat[usize::from(nat_idx)] = i32::from(coeffs_zz[zz_idx]);
    }
    idct8x8_u8_with_level(&nat, &quant.values, out, stride, level);
}

/// Fast DC-only 12-bit block fill bit-exact with `tiff_simd::jpeg_simd::idct8x8_u12` (`PASS1_BITS=1`).
#[inline]
pub(crate) fn idct_12bit_dc_only_strided(
    dc_coef: i32,
    dc_quant: u16,
    out: &mut [u16],
    stride: usize,
    level: SimdLevel,
) {
    let prod = i64::from(dc_coef) * i64::from(dc_quant);
    if (-32768..=32767).contains(&prod) {
        let val = (((prod + 4) >> 3) + 2048).clamp(0, 4095) as u16;
        for row in 0..8 {
            out[row * stride..row * stride + 8].fill(val);
        }
        return;
    }
    let mut nat = [0i32; 64];
    nat[0] = dc_coef;
    let mut q = [1u16; 64];
    q[0] = dc_quant;
    idct8x8_u12_with_level(&nat, &q, out, stride, level);
}

/// Perform 12-bit integer IDCT directly from natural-order coefficients using fast DC-only path
/// when `nat_or == 0`, falling back to `tiff_simd::jpeg_simd::idct8x8_u12_with_level`.
#[inline]
pub(crate) fn idct_12bit_natural_sparse_strided(
    coeffs_nat: &mut [i32; 64],
    dc_coef: i32,
    nat_or: u8,
    quant: &QuantTable,
    out: &mut [u16],
    stride: usize,
    level: SimdLevel,
) {
    if nat_or == 0 {
        idct_12bit_dc_only_strided(dc_coef, quant.values[0], out, stride, level);
        return;
    }
    coeffs_nat[0] = dc_coef;
    idct8x8_u12_with_level(coeffs_nat, &quant.values, out, stride, level);
}

/// Dequantize zigzag-ordered `i16` coefficients and compute 12-bit IDCT into `[0..=4095]`.
pub(crate) fn dequantize_idct_12bit_zigzag(
    coeffs_zz: &[i16; 64],
    quant: &QuantTable,
    out_u16: &mut [u16; 64],
    level: SimdLevel,
) {
    let mut nat = [0i32; 64];
    for (zz_idx, &nat_idx) in ZIGZAG_NAT_U8.iter().enumerate() {
        nat[usize::from(nat_idx)] = i32::from(coeffs_zz[zz_idx]);
    }
    idct8x8_u12_with_level(&nat, &quant.values, out_u16, 8, level);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_idct_8bit_matches_full_simd_bit_exact() {
        let level = SimdLevel::detect();
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for case in 0..2000usize {
            let mut quant = QuantTable { values: [1; 64] };
            for qv in &mut quant.values {
                *qv = (1 + (next_u64() % if case % 5 == 0 { 512 } else { 255 })) as u16;
            }
            let dc_coef = ((next_u64() % 4095) as i32) - 2048;
            let mut coeffs = [0i32; 64];
            let nat_or: u8 = match case % 10 {
                0 => {
                    // dc-only
                    let mut got = [0u8; 64];
                    let mut exp = [0u8; 64];
                    coeffs[0] = dc_coef;
                    idct_8bit_dc_only_strided(dc_coef, quant.values[0], &mut got, 8);
                    idct8x8_u8_with_level(&coeffs, &quant.values, &mut exp, 8, level);
                    assert_eq!(got, exp, "dc_only mismatch at case {case}");
                    continue;
                }
                1 => {
                    coeffs[1] = ((next_u64() % 4095) as i32) - 2048;
                    1
                }
                2 => {
                    coeffs[8] = ((next_u64() % 4095) as i32) - 2048;
                    8
                }
                3 => {
                    for idx in [1usize, 8, 9] {
                        coeffs[idx] = ((next_u64() % 4095) as i32) - 2048;
                    }
                    9
                }
                4 => {
                    let mut m = 0u8;
                    for (k, slot) in coeffs.iter_mut().enumerate().take(8).skip(1) {
                        if next_u64().is_multiple_of(2) {
                            *slot = ((next_u64() % 4095) as i32) - 2048;
                            m |= k as u8;
                        }
                    }
                    if m == 0 {
                        coeffs[2] = 77;
                        2
                    } else {
                        m
                    }
                }
                5 => {
                    let mut m = 0u8;
                    for r in 1..8usize {
                        if next_u64().is_multiple_of(2) {
                            coeffs[r * 8] = ((next_u64() % 4095) as i32) - 2048;
                            m |= (r * 8) as u8;
                        }
                    }
                    if m == 0 {
                        coeffs[16] = -55;
                        16
                    } else {
                        m
                    }
                }
                6 => {
                    // 4x4 upper-left
                    let mut m = 0u8;
                    for r in 0..4usize {
                        for c in 0..4usize {
                            if (r != 0 || c != 0) && next_u64().is_multiple_of(2) {
                                coeffs[r * 8 + c] = ((next_u64() % 4095) as i32) - 2048;
                                m |= (r * 8 + c) as u8;
                            }
                        }
                    }
                    coeffs[27] = -31;
                    m | 0x1b
                }
                7 => {
                    // cols 0..4 only
                    let mut m = 0u8;
                    for r in 0..8usize {
                        for c in 0..4usize {
                            if (r != 0 || c != 0) && next_u64().is_multiple_of(2) {
                                coeffs[r * 8 + c] = ((next_u64() % 4095) as i32) - 2048;
                                m |= (r * 8 + c) as u8;
                            }
                        }
                    }
                    coeffs[59] = 43;
                    m | 0x3b
                }
                8 => {
                    // rows 0..4 (or rows 0..2) only
                    let max_r = if case % 20 == 8 { 2 } else { 4 };
                    let mut m = 0u8;
                    for r in 0..max_r {
                        for c in 0..8usize {
                            if (r != 0 || c != 0) && next_u64().is_multiple_of(2) {
                                coeffs[r * 8 + c] = ((next_u64() % 4095) as i32) - 2048;
                                m |= (r * 8 + c) as u8;
                            }
                        }
                    }
                    coeffs[(max_r - 1) * 8 + 7] = -67;
                    m | ((max_r - 1) * 8 + 7) as u8
                }
                _ => {
                    // Full 8x8 dense block with extreme range
                    let mut m = 0u8;
                    for (idx, slot) in coeffs.iter_mut().enumerate().skip(1) {
                        if next_u64().is_multiple_of(2) {
                            *slot = ((next_u64() % 65535) as i32) - 32768;
                            m |= idx as u8;
                        }
                    }
                    coeffs[63] = 32767;
                    m | 63
                }
            };
            let mut got = [0u8; 64];
            let mut exp = [0u8; 64];
            let mut full = coeffs;
            full[0] = dc_coef;
            tiff_simd::dispatch_fast_ctx_with_level(
                level,
                (&mut coeffs, &mut got),
                |(c_nat, dst)| {
                    idct_8bit_natural_sparse_strided_inlined(
                        c_nat, dc_coef, nat_or, &quant, dst, 8, level,
                    );
                },
                |(c_nat, dst)| {
                    idct_8bit_natural_sparse_strided(c_nat, dc_coef, nat_or, &quant, dst, 8, level);
                },
            );
            idct8x8_u8_with_level(&full, &quant.values, &mut exp, 8, level);
            assert_eq!(
                got, exp,
                "sparse nat_or={nat_or:#x} mismatch at case {case}"
            );
            // Also verify zigzag sparse IDCT bit-exactness.
            let mut zz = [0i16; 64];
            for (zi, &ni) in ZIGZAG_NAT_U8.iter().enumerate() {
                zz[zi] = full[usize::from(ni)].clamp(-32768, 32767) as i16;
            }
            full[0] = i32::from(zz[0]);
            for zi in 1..64usize {
                full[usize::from(ZIGZAG_NAT_U8[zi])] = i32::from(zz[zi]);
            }
            idct8x8_u8_with_level(&full, &quant.values, &mut exp, 8, level);
            tiff_simd::dispatch_fast_ctx_with_level(
                level,
                &mut got,
                |dst| {
                    dequantize_idct_8bit_zigzag_strided_inlined(&zz, &quant, dst, 8, level);
                },
                |dst| {
                    dequantize_idct_8bit_zigzag_strided_inlined(&zz, &quant, dst, 8, level);
                },
            );
            assert_eq!(got, exp, "zigzag mismatch at case {case}");
        }

        // Verify 8-block ISLOW batched FDCT + FastQuantZz matches tiff-simd ISLOW bit-for-bit
        // across random blocks and qualities including Q=100 (q=1) and q > 16384 (`fits_u32=false`).
        let mut blk8 = [0u8; 8 * 8 * 8];
        for b in &mut blk8 {
            *b = (next_u64() & 0xFF) as u8;
        }
        let test_qs = [1u16, 2, 15, 75, 255, 16384, 32768];
        for (qi, &qbase) in test_qs.iter().enumerate() {
            let mut q = [0u16; 64];
            for slot in &mut q {
                *slot = if qi == 0 {
                    1
                } else {
                    (qbase + ((next_u64() % qbase as u64) as u16)).max(1)
                };
            }
            let fqt = FastQuantTable::new(&q);
            let fqt_zz = FastQuantZz::from_fast(&fqt);
            let mut batch_zz = [[0i16; 64]; 8];
            fdct_quantize_islow_8bit_batch8(&blk8, 64, &fqt_zz, &mut batch_zz);
            let mut batch_row = [[0i16; 8]; 64];
            let mut nz_masks = [0u64; 8];
            fdct_quantize_islow_8bit_batch8_row(
                &blk8,
                64,
                &fqt,
                &fqt_zz,
                &mut batch_row,
                &mut nz_masks,
                level,
            );
            fdct_quantize_islow_8bit_batch8_row(
                &blk8,
                64,
                &fqt,
                &fqt_zz,
                &mut batch_row,
                &mut nz_masks,
                SimdLevel::Scalar,
            );
            for b in 0..8 {
                let mut ref_zz = [0i16; 64];
                fdct_quantize_8bit_strided_with_level(&blk8[b * 8..], 64, &fqt, &mut ref_zz, level);
                assert_eq!(
                    batch_zz[b], ref_zz,
                    "islow batch8 mismatch q={qbase} blk={b}"
                );
                let mut mask = 0u64;
                for z in 0..64 {
                    assert_eq!(batch_row[z][b], ref_zz[z]);
                    if ref_zz[z] != 0 {
                        mask |= 1u64 << z;
                    }
                }
                assert_eq!(nz_masks[b], mask, "nz_mask mismatch blk={b}");
            }
        }

        // Verify 8-block AAN batched FDCT covers qval=1..=1024 uniformly (returning None outside).
        assert!(AanQuantTable::new(&[0; 64]).is_none());
        assert!(AanQuantTable::new(&[2000; 64]).is_none());
        for (tag, val) in [("q100_min", 1u16), ("q75_luma", 8u16), ("q_max", 1024u16)] {
            let aan = AanQuantTable::new(&[val; 64]).expect(tag);
            let mut zz_out = [[0i16; 64]; 8];
            fdct_quantize_8bit_batch8(&blk8, 64, &aan, &mut zz_out);
            let mut row_out = [[0i16; 8]; 64];
            let mut row_masks = [0u64; 8];
            fdct_quantize_8bit_batch8_row(&blk8, 64, &aan, &mut row_out, &mut row_masks);
            for b in 0..8 {
                let mut mask = 0u64;
                for z in 0..64 {
                    assert_eq!(row_out[z][b], zz_out[b][z], "aan {tag} blk={b} z={z}");
                    if zz_out[b][z] != 0 {
                        mask |= 1u64 << z;
                    }
                }
                assert_eq!(row_masks[b], mask, "aan mask {tag} blk={b}");
            }
        }

        // Verify 12-bit DC-only & sparse IDCT matches tiff-simd `idct8x8_u12_with_level`.
        for case in 0..500usize {
            let mut quant = QuantTable { values: [1; 64] };
            for qv in &mut quant.values {
                *qv = (1 + (next_u64() % if case % 5 == 0 { 2048 } else { 255 })) as u16;
            }
            let dc_coef = ((next_u64() % 32768) as i32) - 16384;
            let mut coeffs = [0i32; 64];
            coeffs[0] = dc_coef;
            let mut got = [0u16; 64];
            let mut exp = [0u16; 64];
            idct_12bit_dc_only_strided(dc_coef, quant.values[0], &mut got, 8, level);
            idct8x8_u12_with_level(&coeffs, &quant.values, &mut exp, 8, level);
            assert_eq!(got, exp, "12-bit dc_only mismatch at case {case}");
        }
    }
}
