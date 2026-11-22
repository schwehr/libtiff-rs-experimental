// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LibTIFF-exact Q16 YCbCr <-> RGB / RGBA batch color conversion kernels.

#![allow(clippy::cast_precision_loss)]

use std::sync::OnceLock;

use crate::SimdLevel;

const SHIFT: i32 = 16;
const ONE_HALF: i32 = 1 << (SHIFT - 1);
const CHROMA_CLAMP: f32 = 128.0 * 32.0;

#[inline]
const fn fix(x: f32) -> i32 {
    (x * ((1u32 << SHIFT) as f32) + 0.5_f32) as i32
}

#[inline]
fn code_to_v_clamped(c_minus_rb: i64, rb: f32, rw: f32, cr: f32) -> f32 {
    let denom = rw - rb;
    let span = if denom == 0.0 { 1.0 } else { denom };
    ((c_minus_rb as f32 * cr) / span).clamp(-CHROMA_CLAMP, CHROMA_CLAMP)
}

#[inline]
fn clamp_coeff(val: f32, num_pos: bool) -> f32 {
    if val.is_finite() {
        val.clamp(0.0, 2.0)
    } else if num_pos {
        2.0
    } else {
        0.0
    }
}

/// Precomputed 16.16 fixed-point YCbCr -> RGB lookup tables matching `LibTIFF` `TIFFYCbCrToRGBInit`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)]
pub struct YCbCrTable {
    cr_r_tab: [i32; 256],
    cb_b_tab: [i32; 256],
    cr_g_tab: [i32; 256],
    cb_g_tab: [i32; 256],
    y_tab: [i32; 256],
}

static BT601_DEFAULT_TABLE: OnceLock<YCbCrTable> = OnceLock::new();

impl YCbCrTable {
    /// Construct conversion tables from TIFF `YCbCrCoefficients` (`[lr, lg, lb]`)
    /// and `ReferenceBlackWhite` (`[y_black, y_white, cb_black, cb_white, cr_black, cr_white]`).
    #[must_use]
    pub fn from_luma_and_ref(luma: [f32; 3], ref_bw: [f32; 6]) -> Self {
        let [lr, lg, lb] = luma;
        let d1 = clamp_coeff(2.0_f32 - 2.0_f32 * lr, false);
        let d2 = clamp_coeff(
            if lg == 0.0 {
                f32::INFINITY
            } else {
                d1 * lr / lg
            },
            d1 * lr > 0.0,
        );
        let d3 = clamp_coeff(2.0_f32 - 2.0_f32 * lb, false);
        let d4 = clamp_coeff(
            if lg == 0.0 {
                f32::INFINITY
            } else {
                d3 * lb / lg
            },
            d3 * lb > 0.0,
        );

        let f_d1 = i64::from(fix(d1));
        let f_d2 = i64::from(fix(d2));
        let f_d3 = i64::from(fix(d3));
        let f_d4 = i64::from(fix(d4));

        // Match `tif_color.c`: shift chroma by 128 before truncating `(RB - 128.0f)` to `i32`.
        let cb_zero = i64::from((ref_bw[2] - 128.0_f32) as i32);
        let cr_zero = i64::from((ref_bw[4] - 128.0_f32) as i32);
        let y_zero = i64::from(ref_bw[0] as i32);

        let mut cr_r_tab = [0i32; 256];
        let mut cb_b_tab = [0i32; 256];
        let mut cr_g_tab = [0i32; 256];
        let mut cb_g_tab = [0i32; 256];
        let mut y_tab = [0i32; 256];

        let mut i = 0usize;
        while i < 256 {
            let x_signed = i as i64 - 128;
            let x_cr = code_to_v_clamped(x_signed - cr_zero, ref_bw[4], ref_bw[5], 127.0) as i64;
            let x_cb = code_to_v_clamped(x_signed - cb_zero, ref_bw[2], ref_bw[3], 127.0) as i64;

            cr_r_tab[i] = ((f_d1 * x_cr + i64::from(ONE_HALF)) >> SHIFT)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            cb_b_tab[i] = ((f_d3 * x_cb + i64::from(ONE_HALF)) >> SHIFT)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            cr_g_tab[i] = (-(f_d2 * x_cr)).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            cb_g_tab[i] = (-(f_d4 * x_cb) + i64::from(ONE_HALF))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;

            let yv = code_to_v_clamped(i as i64 - y_zero, ref_bw[0], ref_bw[1], 255.0);
            y_tab[i] = yv as i32;
            i += 1;
        }
        Self {
            cr_r_tab,
            cb_b_tab,
            cr_g_tab,
            cb_g_tab,
            y_tab,
        }
    }

    /// Return cached ITU-R BT.601 full-range default YCbCr table
    /// (`[0.299, 0.587, 0.114]`, `[0, 255, 128, 255, 128, 255]`).
    #[must_use]
    pub fn bt601_default() -> &'static Self {
        BT601_DEFAULT_TABLE.get_or_init(|| {
            Self::from_luma_and_ref(
                [0.299, 0.587, 0.114],
                [0.0, 255.0, 128.0, 255.0, 128.0, 255.0],
            )
        })
    }

    /// Expose precomputed `Cr_r_tab` entries (for differential verification).
    #[must_use]
    pub const fn cr_r_tab(&self) -> &[i32; 256] {
        &self.cr_r_tab
    }

    /// Expose precomputed `Cb_b_tab` entries.
    #[must_use]
    pub const fn cb_b_tab(&self) -> &[i32; 256] {
        &self.cb_b_tab
    }

    /// Expose precomputed `Cr_g_tab` entries.
    #[must_use]
    pub const fn cr_g_tab(&self) -> &[i32; 256] {
        &self.cr_g_tab
    }

    /// Expose precomputed `Cb_g_tab` entries.
    #[must_use]
    pub const fn cb_g_tab(&self) -> &[i32; 256] {
        &self.cb_g_tab
    }

    /// Expose precomputed `Y_tab` entries.
    #[must_use]
    pub const fn y_tab(&self) -> &[i32; 256] {
        &self.y_tab
    }
}

/// Convert packed 8-bit `YCbCr` triples (`Y, Cb, Cr, ...`) into `RGBA` bytes (`R, G, B, 255`)
/// using LibTIFF-exact BT.601 Q16 tables.
#[inline]
pub fn ycbcr_to_rgba_row(ycbcr: &[u8], rgba: &mut [u8]) -> Result<(), &'static str> {
    ycbcr_to_rgba_row_with_table(
        ycbcr,
        rgba,
        YCbCrTable::bt601_default(),
        SimdLevel::detect(),
    )
}

/// Convert packed `YCbCr` into `RGBA` using custom [`YCbCrTable`] and [`SimdLevel`].
pub fn ycbcr_to_rgba_row_with_table(
    ycbcr: &[u8],
    rgba: &mut [u8],
    table: &YCbCrTable,
    level: SimdLevel,
) -> Result<(), &'static str> {
    if !ycbcr.len().is_multiple_of(3) {
        return Err("YCbCr buffer length must be multiple of 3");
    }
    let pixels = ycbcr.len() / 3;
    if rgba.len() != pixels * 4 {
        return Err("RGBA output buffer length mismatch");
    }

    let _ = level;
    for (src, dst) in ycbcr.chunks_exact(12).zip(rgba.chunks_exact_mut(16)) {
        for p in 0..4 {
            let y_val = table.y_tab[src[p * 3] as usize];
            let cb = src[p * 3 + 1] as usize;
            let cr = src[p * 3 + 2] as usize;
            let r = y_val.saturating_add(table.cr_r_tab[cr]).clamp(0, 255) as u8;
            let g = y_val
                .saturating_add(table.cr_g_tab[cr].saturating_add(table.cb_g_tab[cb]) >> SHIFT)
                .clamp(0, 255) as u8;
            let b = y_val.saturating_add(table.cb_b_tab[cb]).clamp(0, 255) as u8;
            dst[p * 4] = r;
            dst[p * 4 + 1] = g;
            dst[p * 4 + 2] = b;
            dst[p * 4 + 3] = 255;
        }
    }
    let rem_px = pixels % 4;
    let src_tail = &ycbcr[(pixels - rem_px) * 3..];
    let dst_tail = &mut rgba[(pixels - rem_px) * 4..];
    for (src, dst) in src_tail.chunks_exact(3).zip(dst_tail.chunks_exact_mut(4)) {
        let y_val = table.y_tab[src[0] as usize];
        let cb = src[1] as usize;
        let cr = src[2] as usize;
        dst[0] = y_val.saturating_add(table.cr_r_tab[cr]).clamp(0, 255) as u8;
        dst[1] = y_val
            .saturating_add(table.cr_g_tab[cr].saturating_add(table.cb_g_tab[cb]) >> SHIFT)
            .clamp(0, 255) as u8;
        dst[2] = y_val.saturating_add(table.cb_b_tab[cb]).clamp(0, 255) as u8;
        dst[3] = 255;
    }
    Ok(())
}

/// Convert packed 8-bit `RGB` triples into BT.601 full-range `YCbCr` triples (TIFF 6.0 §21 / JFIF `0.5` chroma scale).
#[inline]
pub fn rgb_to_ycbcr_row(rgb: &[u8], ycbcr: &mut [u8]) -> Result<(), &'static str> {
    rgb_to_ycbcr_row_with_level(rgb, ycbcr, SimdLevel::detect())
}

/// Convert packed `RGB` into BT.601 `YCbCr` using an explicit [`SimdLevel`].
pub fn rgb_to_ycbcr_row_with_level(
    rgb: &[u8],
    ycbcr: &mut [u8],
    level: SimdLevel,
) -> Result<(), &'static str> {
    if !rgb.len().is_multiple_of(3) {
        return Err("RGB buffer length must be multiple of 3");
    }
    if ycbcr.len() != rgb.len() {
        return Err("YCbCr output buffer length mismatch");
    }
    let _ = level;
    for (src, dst) in rgb.chunks_exact(3).zip(ycbcr.chunks_exact_mut(3)) {
        let [y, cb, cr] = rgb_pixel_to_ycbcr(src[0], src[1], src[2]);
        dst[0] = y;
        dst[1] = cb;
        dst[2] = cr;
    }
    Ok(())
}

/// Convert packed 8-bit `RGBA` quads into BT.601 full-range `YCbCr` triples (dropping alpha).
pub fn rgba_to_ycbcr_row(rgba: &[u8], ycbcr: &mut [u8]) -> Result<(), &'static str> {
    if !rgba.len().is_multiple_of(4) {
        return Err("RGBA buffer length must be multiple of 4");
    }
    let pixels = rgba.len() / 4;
    if ycbcr.len() != pixels * 3 {
        return Err("YCbCr output buffer length mismatch");
    }
    for (src, dst) in rgba.chunks_exact(4).zip(ycbcr.chunks_exact_mut(3)) {
        let [y, cb, cr] = rgb_pixel_to_ycbcr(src[0], src[1], src[2]);
        dst[0] = y;
        dst[1] = cb;
        dst[2] = cr;
    }
    Ok(())
}

#[inline]
const fn rgb_pixel_to_ycbcr(r: u8, g: u8, b: u8) -> [u8; 3] {
    let r32 = r as i32;
    let g32 = g as i32;
    let b32 = b as i32;
    // TIFF 6.0 §21 / BT.601 / JFIF exact Q16 matrix (0.5 chroma peak):
    // Y  =  0.299000*R + 0.587000*G + 0.114000*B
    // Cb = 128 - 0.168736*R - 0.331264*G + 0.500000*B
    // Cr = 128 + 0.500000*R - 0.418688*G - 0.081312*B
    let y = (19595 * r32 + 38470 * g32 + 7471 * b32 + ONE_HALF) >> SHIFT;
    let cb = 128 + ((-11058 * r32 - 21710 * g32 + 32768 * b32 + ONE_HALF) >> SHIFT);
    let cr = 128 + ((32768 * r32 - 27439 * g32 - 5329 * b32 + ONE_HALF) >> SHIFT);
    [clamp_u8(y), clamp_u8(cb), clamp_u8(cr)]
}

#[inline]
const fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}
