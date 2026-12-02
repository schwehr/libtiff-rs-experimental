// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! JPEG color space definitions, BT.601 color transforms, downsampling, upsampling,
//! and raw planar/interleaved MCU layout conversions.

use std::borrow::Cow;

use crate::error::{JpegError, Result, try_vec};
use tiff_simd::SimdLevel;
use tiff_simd::jpeg_simd::{
    jpeg_rgb_to_ycbcr_planar_with_level, jpeg_ycbcr_to_rgb_planar_with_level,
    upsample_h1v2_fancy_row_with_level, upsample_h2v1_fancy_row_with_level,
    upsample_h2v2_fancy_row_with_level,
};

/// Color space of JPEG image data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSpace {
    /// 1-component monochrome grayscale.
    Grayscale,
    /// 3-component non-transformed RGB.
    Rgb,
    /// 3-component ITU-R BT.601 full-range YCbCr.
    YCbCr,
    /// 4-component non-transformed CMYK.
    Cmyk,
    /// 4-component YCbCr + Key (`APP14` Adobe color transform `2`).
    Ycck,
    /// Arbitrary `n`-component image without color transformation.
    Unknown(u8),
}

impl ColorSpace {
    /// Number of color components expected for this color space.
    #[must_use]
    pub const fn num_components(self) -> usize {
        match self {
            Self::Grayscale => 1,
            Self::Rgb | Self::YCbCr => 3,
            Self::Cmyk | Self::Ycck => 4,
            Self::Unknown(n) => n as usize,
        }
    }
}

/// Chroma subsampling layout for JPEG encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subsampling {
    /// 4:4:4 (`1x1`, `1x1`, `1x1` — no downsampling).
    S444,
    /// 4:2:2 (`2x1`, `1x1`, `1x1` — horizontal 2:1 chroma subsampling).
    S422,
    /// 4:2:0 (`2x2`, `1x1`, `1x1` — 2x2 chroma subsampling).
    S420,
    /// 4:4:0 (`1x2`, `1x1`, `1x1` — vertical 2:1 chroma subsampling).
    S440,
    /// 4:1:1 (`4x1`, `1x1`, `1x1` — horizontal 4:1 chroma subsampling).
    S411,
    /// Explicit `(h_samp, v_samp)` factors for up to 4 components.
    Custom([(u8, u8); 4]),
}

impl Subsampling {
    /// Resolve `(h_samp, v_samp)` per component for the given color space and component count.
    pub fn resolve_factors(
        self,
        color_space: ColorSpace,
        num_components: usize,
        is_lossless: bool,
    ) -> Result<Vec<(u8, u8)>> {
        if num_components == 0 || num_components > 4 {
            return Err(JpegError::InvalidParameter(
                "component count must be 1..=4 for encoding",
            ));
        }
        let factors: Vec<(u8, u8)> = match self {
            Self::S444 => vec![(1, 1); num_components],
            Self::S422 => match color_space {
                ColorSpace::YCbCr => vec![(2, 1), (1, 1), (1, 1)],
                ColorSpace::Ycck => vec![(2, 1), (1, 1), (1, 1), (2, 1)],
                _ => {
                    return Err(JpegError::InvalidParameter(
                        "4:2:2 subsampling is only valid for YCbCr or YCCK",
                    ));
                }
            },
            Self::S420 => match color_space {
                ColorSpace::YCbCr => vec![(2, 2), (1, 1), (1, 1)],
                ColorSpace::Ycck => vec![(2, 2), (1, 1), (1, 1), (2, 2)],
                _ => {
                    return Err(JpegError::InvalidParameter(
                        "4:2:0 subsampling is only valid for YCbCr or YCCK",
                    ));
                }
            },
            Self::S440 => match color_space {
                ColorSpace::YCbCr => vec![(1, 2), (1, 1), (1, 1)],
                ColorSpace::Ycck => vec![(1, 2), (1, 1), (1, 1), (1, 2)],
                _ => {
                    return Err(JpegError::InvalidParameter(
                        "4:4:0 subsampling is only valid for YCbCr or YCCK",
                    ));
                }
            },
            Self::S411 => match color_space {
                ColorSpace::YCbCr => vec![(4, 1), (1, 1), (1, 1)],
                ColorSpace::Ycck => vec![(4, 1), (1, 1), (1, 1), (4, 1)],
                _ => {
                    return Err(JpegError::InvalidParameter(
                        "4:1:1 subsampling is only valid for YCbCr or YCCK",
                    ));
                }
            },
            Self::Custom(arr) => arr[..num_components].to_vec(),
        };

        let mut total_blocks = 0usize;
        for &(h, v) in &factors {
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
                return Err(JpegError::InvalidParameter(
                    "sampling factor must be in 1..=4",
                ));
            }
            total_blocks += usize::from(h) * usize::from(v);
        }
        if !is_lossless && num_components > 1 && total_blocks > 10 {
            return Err(JpegError::InvalidParameter(
                "total sampling blocks per MCU exceeds JPEG limit of 10",
            ));
        }
        Ok(factors)
    }
}

#[inline]
fn validate_plane_packed(
    pixels: usize,
    other_planes_match: bool,
    packed_len: usize,
    channels: usize,
    overflow_msg: &'static str,
) -> Result<()> {
    let expected = pixels
        .checked_mul(channels)
        .ok_or(JpegError::LimitExceeded(overflow_msg))?;
    if !other_planes_match || packed_len != expected {
        return Err(JpegError::BufferSizeMismatch {
            expected,
            actual: packed_len,
        });
    }
    Ok(())
}

/// Convert packed 8-bit `RGB` (`3 * pixels`) into planar `Y`, `Cb`, `Cr` planes (`pixels` each)
/// matching IJG `jccolor.c`.
pub fn rgb_to_ycbcr_planes_8(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels,
        rgb.len(),
        3,
        "RGB buffer length overflow",
    )?;
    jpeg_rgb_to_ycbcr_planar_with_level(rgb, y, cb, cr, SimdLevel::detect());
    Ok(())
}

/// Convert planar 8-bit `Y`, `Cb`, `Cr` planes (`pixels` each) into packed `RGB` (`3 * pixels`)
/// matching IJG `jdcolor.c`.
pub fn ycbcr_planes_to_rgb_8(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8]) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels,
        rgb.len(),
        3,
        "RGB buffer length overflow",
    )?;
    jpeg_ycbcr_to_rgb_planar_with_level(y, cb, cr, rgb, SimdLevel::detect());
    Ok(())
}

pub(crate) fn cmyk_to_ycck_planes_8_unchecked(
    cmyk: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    k: &mut [u8],
) {
    const CHUNK_PX: usize = 1024;
    let pixels = y.len();
    let level = SimdLevel::detect();
    let mut rgb_chunk = [0u8; CHUNK_PX * 3];
    let mut off = 0usize;
    while off < pixels {
        let count = (pixels - off).min(CHUNK_PX);
        for (i, px) in cmyk[off * 4..(off + count) * 4].chunks_exact(4).enumerate() {
            rgb_chunk[i * 3] = 255 - px[0];
            rgb_chunk[i * 3 + 1] = 255 - px[1];
            rgb_chunk[i * 3 + 2] = 255 - px[2];
            k[off + i] = px[3];
        }
        jpeg_rgb_to_ycbcr_planar_with_level(
            &rgb_chunk[..count * 3],
            &mut y[off..off + count],
            &mut cb[off..off + count],
            &mut cr[off..off + count],
            level,
        );
        off += count;
    }
}

/// Convert packed 8-bit `CMYK` (`4 * pixels`) into planar `Y`, `Cb`, `Cr`, `K` planes (`pixels` each)
/// following Adobe `APP14` transform `2` (`RGB = 255 - CMY`).
pub fn cmyk_to_ycck_planes_8(
    cmyk: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    k: &mut [u8],
) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels && k.len() == pixels,
        cmyk.len(),
        4,
        "CMYK buffer length overflow",
    )?;
    cmyk_to_ycck_planes_8_unchecked(cmyk, y, cb, cr, k);
    Ok(())
}

pub(crate) fn ycck_planes_to_cmyk_8_unchecked(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    k: &[u8],
    cmyk: &mut [u8],
) {
    const CHUNK_PX: usize = 1024;
    let pixels = y.len();
    let level = SimdLevel::detect();
    let mut rgb_chunk = [0u8; CHUNK_PX * 3];
    let mut off = 0usize;
    while off < pixels {
        let count = (pixels - off).min(CHUNK_PX);
        jpeg_ycbcr_to_rgb_planar_with_level(
            &y[off..off + count],
            &cb[off..off + count],
            &cr[off..off + count],
            &mut rgb_chunk[..count * 3],
            level,
        );
        for (i, dst) in cmyk[off * 4..(off + count) * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            dst[0] = 255 - rgb_chunk[i * 3];
            dst[1] = 255 - rgb_chunk[i * 3 + 1];
            dst[2] = 255 - rgb_chunk[i * 3 + 2];
            dst[3] = k[off + i];
        }
        off += count;
    }
}

/// Convert planar 8-bit `Y`, `Cb`, `Cr`, `K` planes into packed `CMYK` (`4 * pixels`).
pub fn ycck_planes_to_cmyk_8(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    k: &[u8],
    cmyk: &mut [u8],
) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels && k.len() == pixels,
        cmyk.len(),
        4,
        "CMYK buffer length overflow",
    )?;
    ycck_planes_to_cmyk_8_unchecked(y, cb, cr, k, cmyk);
    Ok(())
}

pub(crate) fn rgb_to_ycbcr_planes_12_unchecked(
    rgb: &[u16],
    y: &mut [u16],
    cb: &mut [u16],
    cr: &mut [u16],
) {
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        let r = i32::from(px[0].min(4095));
        let g = i32::from(px[1].min(4095));
        let b = i32::from(px[2].min(4095));
        let yv = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
        let cbv = 2048 + ((-11058 * r - 21710 * g + 32768 * b + 32768) >> 16);
        let crv = 2048 + ((32768 * r - 27439 * g - 5329 * b + 32768) >> 16);
        y[i] = yv.clamp(0, 4095) as u16;
        cb[i] = cbv.clamp(0, 4095) as u16;
        cr[i] = crv.clamp(0, 4095) as u16;
    }
}

/// Convert 12-bit (`0..=4095`) packed `RGB` into planar `Y`, `Cb`, `Cr`.
pub fn rgb_to_ycbcr_planes_12(
    rgb: &[u16],
    y: &mut [u16],
    cb: &mut [u16],
    cr: &mut [u16],
) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels,
        rgb.len(),
        3,
        "RGB buffer length overflow",
    )?;
    rgb_to_ycbcr_planes_12_unchecked(rgb, y, cb, cr);
    Ok(())
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn ycbcr_planes_to_rgb_12_unchecked(y: &[u16], cb: &[u16], cr: &[u16], rgb: &mut [u16]) {
    let n = y.len().min(cb.len()).min(cr.len()).min(rgb.len() / 3);
    for (((&y0, &cb0), &cr0), px) in y[..n]
        .iter()
        .zip(&cb[..n])
        .zip(&cr[..n])
        .zip(rgb[..n * 3].chunks_exact_mut(3))
    {
        let yv = i32::from(y0.min(4095));
        let cbv = i32::from(cb0.min(4095)) - 2048;
        let crv = i32::from(cr0.min(4095)) - 2048;
        let r = yv + ((91881 * crv + 32768) >> 16);
        let g = yv + ((-22554 * cbv - 46802 * crv + 32768) >> 16);
        let b = yv + ((116_130 * cbv + 32768) >> 16);
        px[0] = r.clamp(0, 4095) as u16;
        px[1] = g.clamp(0, 4095) as u16;
        px[2] = b.clamp(0, 4095) as u16;
    }
}

/// Convert 12-bit (`0..=4095`) planar `Y`, `Cb`, `Cr` into packed `RGB`.
pub fn ycbcr_planes_to_rgb_12(y: &[u16], cb: &[u16], cr: &[u16], rgb: &mut [u16]) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels,
        rgb.len(),
        3,
        "RGB buffer length overflow",
    )?;
    ycbcr_planes_to_rgb_12_unchecked(y, cb, cr, rgb);
    Ok(())
}

pub(crate) fn cmyk_to_ycck_planes_12_unchecked(
    cmyk: &[u16],
    y: &mut [u16],
    cb: &mut [u16],
    cr: &mut [u16],
    k: &mut [u16],
) {
    const CHUNK_PX: usize = 512;
    let pixels = y.len();
    let mut rgb_chunk = [0u16; CHUNK_PX * 3];
    let mut off = 0usize;
    while off < pixels {
        let count = (pixels - off).min(CHUNK_PX);
        for (i, px) in cmyk[off * 4..(off + count) * 4].chunks_exact(4).enumerate() {
            rgb_chunk[i * 3] = 4095u16.saturating_sub(px[0]);
            rgb_chunk[i * 3 + 1] = 4095u16.saturating_sub(px[1]);
            rgb_chunk[i * 3 + 2] = 4095u16.saturating_sub(px[2]);
            k[off + i] = px[3].min(4095);
        }
        rgb_to_ycbcr_planes_12_unchecked(
            &rgb_chunk[..count * 3],
            &mut y[off..off + count],
            &mut cb[off..off + count],
            &mut cr[off..off + count],
        );
        off += count;
    }
}

/// Convert 12-bit (`0..=4095`) packed `CMYK` into planar `Y`, `Cb`, `Cr`, `K`.
pub fn cmyk_to_ycck_planes_12(
    cmyk: &[u16],
    y: &mut [u16],
    cb: &mut [u16],
    cr: &mut [u16],
    k: &mut [u16],
) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels && k.len() == pixels,
        cmyk.len(),
        4,
        "CMYK buffer length overflow",
    )?;
    cmyk_to_ycck_planes_12_unchecked(cmyk, y, cb, cr, k);
    Ok(())
}

pub(crate) fn ycck_planes_to_cmyk_12_unchecked(
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    k: &[u16],
    cmyk: &mut [u16],
) {
    const CHUNK_PX: usize = 512;
    let pixels = y.len();
    let mut rgb_chunk = [0u16; CHUNK_PX * 3];
    let mut off = 0usize;
    while off < pixels {
        let count = (pixels - off).min(CHUNK_PX);
        ycbcr_planes_to_rgb_12_unchecked(
            &y[off..off + count],
            &cb[off..off + count],
            &cr[off..off + count],
            &mut rgb_chunk[..count * 3],
        );
        for (i, dst) in cmyk[off * 4..(off + count) * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            dst[0] = 4095u16.saturating_sub(rgb_chunk[i * 3]);
            dst[1] = 4095u16.saturating_sub(rgb_chunk[i * 3 + 1]);
            dst[2] = 4095u16.saturating_sub(rgb_chunk[i * 3 + 2]);
            dst[3] = k[off + i].min(4095);
        }
        off += count;
    }
}

/// Convert 12-bit (`0..=4095`) planar `Y`, `Cb`, `Cr`, `K` into packed `CMYK`.
pub fn ycck_planes_to_cmyk_12(
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    k: &[u16],
    cmyk: &mut [u16],
) -> Result<()> {
    let pixels = y.len();
    validate_plane_packed(
        pixels,
        cb.len() == pixels && cr.len() == pixels && k.len() == pixels,
        cmyk.len(),
        4,
        "CMYK buffer length overflow",
    )?;
    ycck_planes_to_cmyk_12_unchecked(y, cb, cr, k, cmyk);
    Ok(())
}

/// Downsample a 12-bit component plane (`full_w x full_h`) to `(comp_w x comp_h)`.
pub(crate) fn downsample_plane_u16(
    src: &[u16],
    full_w: usize,
    full_h: usize,
    h_samp: u8,
    v_samp: u8,
    max_h: u8,
    max_v: u8,
) -> Result<(Cow<'_, [u16]>, usize, usize)> {
    let comp_w = (full_w * usize::from(h_samp)).div_ceil(usize::from(max_h));
    let comp_h = (full_h * usize::from(v_samp)).div_ceil(usize::from(max_v));
    if h_samp == max_h && v_samp == max_v {
        return Ok((Cow::Borrowed(src), comp_w, comp_h));
    }

    let mut dst = try_vec(comp_w * comp_h, 0u16)?;
    if usize::from(max_h).is_multiple_of(usize::from(h_samp))
        && usize::from(max_v).is_multiple_of(usize::from(v_samp))
    {
        let hr = usize::from(max_h / h_samp);
        let vr = usize::from(max_v / v_samp);
        let area = (hr * vr) as u32;
        let bias = area / 2;
        for cy in 0..comp_h {
            for cx in 0..comp_w {
                let mut sum = 0u32;
                for dy in 0..vr {
                    let sy = (cy * vr + dy).min(full_h - 1);
                    for dx in 0..hr {
                        let sx = (cx * hr + dx).min(full_w - 1);
                        sum += u32::from(src[sy * full_w + sx]);
                    }
                }
                dst[cy * comp_w + cx] = ((sum + bias) / area) as u16;
            }
        }
    } else {
        for cy in 0..comp_h {
            let sy = ((cy * usize::from(max_v)) / usize::from(v_samp)).min(full_h - 1);
            for cx in 0..comp_w {
                let sx = ((cx * usize::from(max_h)) / usize::from(h_samp)).min(full_w - 1);
                dst[cy * comp_w + cx] = src[sy * full_w + sx];
            }
        }
    }
    Ok((Cow::Owned(dst), comp_w, comp_h))
}

/// Upsample an 8-bit component plane `(comp_w x comp_h)` to `(full_w x full_h)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_plane_u8(
    src: &[u8],
    comp_w: usize,
    comp_h: usize,
    full_w: usize,
    full_h: usize,
    h_samp: u8,
    v_samp: u8,
    max_h: u8,
    max_v: u8,
    fancy: bool,
) -> Result<Cow<'_, [u8]>> {
    if comp_w == full_w && comp_h == full_h && h_samp == max_h && v_samp == max_v {
        return Ok(Cow::Borrowed(src));
    }
    let mut dst = try_vec(full_w * full_h, 0u8)?;
    let level = SimdLevel::detect();
    if fancy
        && usize::from(max_h) == usize::from(h_samp) * 2
        && usize::from(max_v) == usize::from(v_samp)
    {
        for y in 0..full_h {
            let sy = y.min(comp_h - 1);
            upsample_h2v1_fancy_row_with_level(
                &src[sy * comp_w..(sy + 1) * comp_w],
                &mut dst[y * full_w..(y + 1) * full_w],
                level,
            );
        }
        return Ok(Cow::Owned(dst));
    }

    if fancy
        && usize::from(max_h) == usize::from(h_samp)
        && usize::from(max_v) == usize::from(v_samp) * 2
    {
        for y in 0..full_h {
            let cy = (y >> 1).min(comp_h - 1);
            let ny = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(comp_h - 1)
            };
            upsample_h1v2_fancy_row_with_level(
                &src[cy * comp_w..(cy + 1) * comp_w],
                &src[ny * comp_w..(ny + 1) * comp_w],
                &mut dst[y * full_w..(y + 1) * full_w],
                (y & 1) != 0,
                level,
            );
        }
        return Ok(Cow::Owned(dst));
    }

    if fancy
        && usize::from(max_h) == usize::from(h_samp) * 2
        && usize::from(max_v) == usize::from(v_samp) * 2
    {
        for y in 0..full_h {
            let cy = (y >> 1).min(comp_h - 1);
            let ny = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(comp_h - 1)
            };
            upsample_h2v2_fancy_row_with_level(
                &src[cy * comp_w..(cy + 1) * comp_w],
                &src[ny * comp_w..(ny + 1) * comp_w],
                &mut dst[y * full_w..(y + 1) * full_w],
                level,
            );
        }
        return Ok(Cow::Owned(dst));
    }

    for y in 0..full_h {
        let cy = ((y * usize::from(v_samp)) / usize::from(max_v)).min(comp_h - 1);
        for x in 0..full_w {
            let cx = ((x * usize::from(h_samp)) / usize::from(max_h)).min(comp_w - 1);
            dst[y * full_w + x] = src[cy * comp_w + cx];
        }
    }
    Ok(Cow::Owned(dst))
}

/// Fancy 2x2 horizontal+vertical row upsample for 12-bit samples (`cur.len() > 2`).
pub(crate) fn upsample_h2v2_fancy_row_u16(cur: &[u16], near: &[u16], out: &mut [u16]) {
    let cw = cur.len().min(near.len());
    let w = out.len().min(cw.saturating_mul(2));
    if cw == 0 || w == 0 {
        return;
    }
    if cw == 1 {
        let val = ((3 * u32::from(cur[0]) + u32::from(near[0]) + 2) >> 2) as u16;
        out[..w].fill(val);
        return;
    }
    let cur = &cur[..cw];
    let near = &near[..cw];
    let out = &mut out[..w];

    let mut this_cs = 3 * u32::from(cur[0]) + u32::from(near[0]);
    let mut next_cs = 3 * u32::from(cur[1]) + u32::from(near[1]);
    out[0] = ((4 * this_cs + 8) >> 4) as u16;
    if w > 1 {
        out[1] = ((3 * this_cs + next_cs + 7) >> 4) as u16;
    }

    let full_pairs = (w / 2).min(cw - 1);
    let mut prev_cs = this_cs;
    this_cs = next_cs;
    for k in 1..full_pairs {
        next_cs = 3 * u32::from(cur[k + 1]) + u32::from(near[k + 1]);
        out[k * 2] = ((3 * this_cs + prev_cs + 8) >> 4) as u16;
        out[k * 2 + 1] = ((3 * this_cs + next_cs + 7) >> 4) as u16;
        prev_cs = this_cs;
        this_cs = next_cs;
    }
    let rem_start = full_pairs * 2;
    for (x, dst) in out[rem_start..].iter_mut().enumerate() {
        let abs_x = rem_start + x;
        let cx = abs_x >> 1;
        let nx = if (abs_x & 1) == 0 {
            cx.saturating_sub(1)
        } else {
            (cx + 1).min(cw - 1)
        };
        let cs = 3 * u32::from(cur[cx]) + u32::from(near[cx]);
        let ns = 3 * u32::from(cur[nx]) + u32::from(near[nx]);
        let bias = if (abs_x & 1) == 0 { 8 } else { 7 };
        *dst = ((3 * cs + ns + bias) >> 4) as u16;
    }
}

/// Fancy 2x1 horizontal row upsample for 12-bit samples (`cur.len() > 2`).
pub(crate) fn upsample_h2v1_fancy_row_u16(cur: &[u16], out: &mut [u16]) {
    let cw = cur.len();
    let w = out.len().min(cw.saturating_mul(2));
    if cw == 0 || w == 0 {
        return;
    }
    if cw == 1 {
        out[..w].fill(cur[0]);
        return;
    }
    let cur = &cur[..cw];
    let out = &mut out[..w];
    out[0] = cur[0];
    if w > 1 {
        out[1] = ((3 * u32::from(cur[0]) + u32::from(cur[1]) + 2) >> 2) as u16;
    }
    let full_pairs = (w / 2).min(cw - 1);
    for k in 1..full_pairs {
        let c = 3 * u32::from(cur[k]);
        out[k * 2] = ((c + u32::from(cur[k - 1]) + 1) >> 2) as u16;
        out[k * 2 + 1] = ((c + u32::from(cur[k + 1]) + 2) >> 2) as u16;
    }
    let rem_start = full_pairs * 2;
    for (x, dst) in out[rem_start..].iter_mut().enumerate() {
        let abs_x = rem_start + x;
        let cx = abs_x >> 1;
        let nx = if (abs_x & 1) == 0 {
            cx.saturating_sub(1)
        } else {
            (cx + 1).min(cw - 1)
        };
        let bias = (abs_x & 1) as u32 + 1;
        *dst = ((3 * u32::from(cur[cx]) + u32::from(cur[nx]) + bias) >> 2) as u16;
    }
}

/// Fancy 1x2 vertical row upsample for 12-bit samples.
pub(crate) fn upsample_h1v2_fancy_row_u16(
    cur: &[u16],
    near: &[u16],
    out: &mut [u16],
    is_odd: bool,
) {
    let n = cur.len().min(near.len()).min(out.len());
    let bias = if is_odd { 2u32 } else { 1u32 };
    for ((&c, &nr), dst) in cur[..n].iter().zip(&near[..n]).zip(&mut out[..n]) {
        *dst = ((3 * u32::from(c) + u32::from(nr) + bias) >> 2) as u16;
    }
}

/// Upsample a 12-bit component plane `(comp_w x comp_h)` to `(full_w x full_h)` matching IJG `jdsample.c`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_plane_u16(
    src: &[u16],
    comp_w: usize,
    comp_h: usize,
    full_w: usize,
    full_h: usize,
    h_samp: u8,
    v_samp: u8,
    max_h: u8,
    max_v: u8,
    fancy: bool,
) -> Result<Cow<'_, [u16]>> {
    if comp_w == full_w && comp_h == full_h && h_samp == max_h && v_samp == max_v {
        return Ok(Cow::Borrowed(src));
    }
    let mut dst = try_vec(full_w * full_h, 0u16)?;
    if fancy
        && comp_w > 2
        && usize::from(max_h) == usize::from(h_samp) * 2
        && usize::from(max_v) == usize::from(v_samp) * 2
    {
        for y in 0..full_h {
            let cy = (y >> 1).min(comp_h - 1);
            let ny = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(comp_h - 1)
            };
            for x in 0..full_w {
                let cx = (x >> 1).min(comp_w - 1);
                let nx = if (x & 1) == 0 {
                    cx.saturating_sub(1)
                } else {
                    (cx + 1).min(comp_w - 1)
                };
                let c = u32::from(src[cy * comp_w + cx]);
                let h = u32::from(src[cy * comp_w + nx]);
                let v = u32::from(src[ny * comp_w + cx]);
                let d = u32::from(src[ny * comp_w + nx]);
                let bias = if (x & 1) == 0 { 8 } else { 7 };
                dst[y * full_w + x] = ((9 * c + 3 * h + 3 * v + d + bias) >> 4) as u16;
            }
        }
        return Ok(Cow::Owned(dst));
    }

    if fancy
        && comp_w > 2
        && usize::from(max_h) == usize::from(h_samp) * 2
        && usize::from(max_v) == usize::from(v_samp)
    {
        for y in 0..full_h {
            let sy = y.min(comp_h - 1);
            for x in 0..full_w {
                let cx = (x >> 1).min(comp_w - 1);
                let nx = if (x & 1) == 0 {
                    cx.saturating_sub(1)
                } else {
                    (cx + 1).min(comp_w - 1)
                };
                let c = u32::from(src[sy * comp_w + cx]);
                let n = u32::from(src[sy * comp_w + nx]);
                let bias = (x & 1) as u32 + 1;
                dst[y * full_w + x] = ((3 * c + n + bias) >> 2) as u16;
            }
        }
        return Ok(Cow::Owned(dst));
    }

    if fancy
        && usize::from(max_h) == usize::from(h_samp)
        && usize::from(max_v) == usize::from(v_samp) * 2
    {
        for y in 0..full_h {
            let cy = (y >> 1).min(comp_h - 1);
            let ny = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(comp_h - 1)
            };
            let bias = (y & 1) as u32 + 1;
            for x in 0..full_w {
                let sx = x.min(comp_w - 1);
                let c = u32::from(src[cy * comp_w + sx]);
                let n = u32::from(src[ny * comp_w + sx]);
                dst[y * full_w + x] = ((3 * c + n + bias) >> 2) as u16;
            }
        }
        return Ok(Cow::Owned(dst));
    }

    for y in 0..full_h {
        let cy = ((y * usize::from(v_samp)) / usize::from(max_v)).min(comp_h - 1);
        for x in 0..full_w {
            let cx = ((x * usize::from(h_samp)) / usize::from(max_h)).min(comp_w - 1);
            dst[y * full_w + x] = src[cy * comp_w + cx];
        }
    }
    Ok(Cow::Owned(dst))
}

/// Compute expected TIFF 6.0 §21 interleaved YCbCr MCU buffer length in samples.
///
/// Each `[H x V]` subsampling unit holds `H * V` luma samples followed by 1 `Cb` and 1 `Cr` sample.
#[must_use]
pub fn raw_mcu_buffer_len(width: usize, height: usize, h_samp: u8, v_samp: u8) -> Option<usize> {
    let h = usize::from(h_samp);
    let v = usize::from(v_samp);
    if h == 0 || v == 0 {
        return None;
    }
    let units_x = width.div_ceil(h);
    let units_y = height.div_ceil(v);
    let unit_samples = h.checked_mul(v)?.checked_add(2)?;
    units_x.checked_mul(units_y)?.checked_mul(unit_samples)
}

/// Unpack TIFF 6.0 §21 interleaved YCbCr MCU samples (`[H*V Y, Cb, Cr]`) into 3 component planes
/// (`Y`, `Cb`, `Cr`) with edge-clamped dimensions `width x height` and chroma `(ceil(w/H), ceil(h/V))`.
pub fn unpack_raw_mcu_to_planes<T: Copy + Default>(
    mcu_data: &[T],
    width: usize,
    height: usize,
    h_samp: u8,
    v_samp: u8,
) -> Result<[Vec<T>; 3]> {
    let expected = raw_mcu_buffer_len(width, height, h_samp, v_samp)
        .ok_or(JpegError::InvalidParameter("invalid subsampling factor"))?;
    if mcu_data.len() != expected {
        return Err(JpegError::BufferSizeMismatch {
            expected,
            actual: mcu_data.len(),
        });
    }
    if width == 0 || height == 0 {
        return Ok([Vec::new(), Vec::new(), Vec::new()]);
    }
    let h = usize::from(h_samp);
    let v = usize::from(v_samp);
    let units_x = width.div_ceil(h);
    let units_y = height.div_ceil(v);
    let mut y_plane = try_vec(width * height, T::default())?;
    let mut cb_plane = try_vec(units_x * units_y, T::default())?;
    let mut cr_plane = try_vec(units_x * units_y, T::default())?;

    let unit_len = h * v + 2;
    let mut pos = 0usize;
    for uy in 0..units_y {
        for ux in 0..units_x {
            let unit = &mcu_data[pos..pos + unit_len];
            pos += unit_len;
            for dy in 0..v {
                let py = uy * v + dy;
                if py >= height {
                    continue;
                }
                for dx in 0..h {
                    let px = ux * h + dx;
                    if px >= width {
                        continue;
                    }
                    y_plane[py * width + px] = unit[dy * h + dx];
                }
            }
            let c_idx = uy * units_x + ux;
            cb_plane[c_idx] = unit[h * v];
            cr_plane[c_idx] = unit[h * v + 1];
        }
    }
    Ok([y_plane, cb_plane, cr_plane])
}

/// Pack 3 component planes (`Y` at `width x height`, `Cb`/`Cr` at `ceil(w/H) x ceil(h/V)`)
/// into TIFF 6.0 §21 interleaved YCbCr MCU samples (`[H*V Y, Cb, Cr]`).
pub fn pack_planes_to_raw_mcu<T: Copy + Default>(
    y_plane: &[T],
    cb_plane: &[T],
    cr_plane: &[T],
    width: usize,
    height: usize,
    h_samp: u8,
    v_samp: u8,
) -> Result<Vec<T>> {
    let total = raw_mcu_buffer_len(width, height, h_samp, v_samp)
        .ok_or(JpegError::LimitExceeded("MCU buffer size overflow"))?;
    let h = usize::from(h_samp);
    let v = usize::from(v_samp);
    let units_x = width.div_ceil(h);
    let units_y = height.div_ceil(v);
    let expected_y = width
        .checked_mul(height)
        .ok_or(JpegError::LimitExceeded("plane dimensions overflow"))?;
    let expected_c = units_x
        .checked_mul(units_y)
        .ok_or(JpegError::LimitExceeded("chroma plane dimensions overflow"))?;
    if y_plane.len() != expected_y || cb_plane.len() != expected_c || cr_plane.len() != expected_c {
        return Err(JpegError::BufferSizeMismatch {
            expected: expected_y,
            actual: y_plane.len(),
        });
    }
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| JpegError::LimitExceeded("MCU buffer allocation failed"))?;
    for uy in 0..units_y {
        for ux in 0..units_x {
            for dy in 0..v {
                let py = (uy * v + dy).min(height - 1);
                for dx in 0..h {
                    let px = (ux * h + dx).min(width - 1);
                    out.push(y_plane[py * width + px]);
                }
            }
            let c_idx = uy * units_x + ux;
            out.push(cb_plane[c_idx]);
            out.push(cr_plane[c_idx]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_edge_widths_and_identity_paths() {
        let mut dst = vec![99u16; 4];
        upsample_h2v2_fancy_row_u16(&[], &[], &mut dst);
        upsample_h2v1_fancy_row_u16(&[], &mut dst);
        upsample_h2v2_fancy_row_u16(&[100], &[100], &mut dst[..1]);
        assert_eq!(dst[0], 100);
        upsample_h2v2_fancy_row_u16(&[100, 120], &[100, 120], &mut dst[..1]);
        assert_eq!(dst[0], 100);
        upsample_h2v2_fancy_row_u16(&[100], &[100], &mut dst[..2]);
        assert_eq!(&dst[..2], &[100, 100]);
        upsample_h2v1_fancy_row_u16(&[123], &mut dst[..1]);
        assert_eq!(dst[0], 123);
        upsample_h2v1_fancy_row_u16(&[123, 145], &mut dst[..1]);
        assert_eq!(dst[0], 123);
        upsample_h2v1_fancy_row_u16(&[123], &mut dst[..2]);
        assert_eq!(&dst[..2], &[123, 123]);

        // Odd and even full-width right-tail triggers `cx.min(cw - 1)` when cw=3, w=5 and w=6 (`(cx+1).min(cw-1)`).
        let mut odd_dst = vec![0u16; 5];
        upsample_h2v1_fancy_row_u16(&[10, 20, 30], &mut odd_dst);
        assert_eq!(odd_dst[0], 10);
        let mut even_dst = vec![0u16; 6];
        upsample_h2v1_fancy_row_u16(&[10, 20, 30], &mut even_dst);
        assert_eq!(even_dst[5], 30);
        assert!(raw_mcu_buffer_len(usize::MAX, 1, 2, 2).is_none());
        assert!(raw_mcu_buffer_len(usize::MAX, usize::MAX, 1, 1).is_none());
        assert!(raw_mcu_buffer_len(2, usize::MAX, 2, 2).is_none());
        assert!(raw_mcu_buffer_len(4, 4, 0, 2).is_none());
        assert!(raw_mcu_buffer_len(4, 4, 2, 0).is_none());
        assert!(raw_mcu_buffer_len(4, 4, 255, 255).is_some());
        assert!(validate_plane_packed(usize::MAX, true, 0, 3, "overflow").is_err());
        assert!(validate_plane_packed(4, false, 12, 3, "mismatch").is_err());
        assert!(validate_plane_packed(4, true, 10, 3, "mismatch").is_err());
        assert!(validate_plane_packed(4, true, 12, 3, "ok").is_ok());

        let p8 = [10u8, 20, 30, 40];
        let u8_id = upsample_plane_u8(&p8, 2, 2, 2, 2, 1, 1, 1, 1, true).unwrap();
        assert_eq!(u8_id.as_ptr(), p8.as_ptr());
        assert_eq!(
            upsample_plane_u8(&[10u8], 1, 1, 1, 1, 1, 1, 2, 2, false)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            upsample_plane_u8(&[10u8], 1, 1, 1, 1, 2, 1, 2, 2, false)
                .unwrap()
                .len(),
            1
        );
        let p16 = [100u16, 200, 300, 400];
        let u16_id = upsample_plane_u16(&p16, 2, 2, 2, 2, 1, 1, 1, 1, true).unwrap();
        assert_eq!(u16_id.as_ptr(), p16.as_ptr());
        assert_eq!(
            upsample_plane_u16(&[10u16], 1, 1, 1, 1, 1, 1, 2, 2, false)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            upsample_plane_u16(&[10u16], 1, 1, 1, 1, 2, 1, 2, 2, false)
                .unwrap()
                .len(),
            1
        );

        assert!(unpack_raw_mcu_to_planes::<u8>(&[], 4, 4, 0, 1).is_err());
        assert!(unpack_raw_mcu_to_planes::<u8>(&[0u8; 3], 4, 4, 2, 2).is_err());
        assert_eq!(
            unpack_raw_mcu_to_planes::<u8>(&[], 0, 4, 2, 2)
                .unwrap()
                .map(|v| v.len()),
            [0, 0, 0]
        );
        assert!(pack_planes_to_raw_mcu::<u8>(&[], &[], &[], usize::MAX, 2, 2, 2).is_err());
        assert!(pack_planes_to_raw_mcu::<u8>(&[0u8; 2], &[0u8; 1], &[0u8; 1], 2, 2, 2, 2).is_err());
        assert!(pack_planes_to_raw_mcu::<u8>(&[0u8; 4], &[0u8; 2], &[0u8; 1], 2, 2, 2, 2).is_err());
        assert!(pack_planes_to_raw_mcu::<u8>(&[0u8; 4], &[0u8; 1], &[0u8; 2], 2, 2, 2, 2).is_err());
        assert!(
            pack_planes_to_raw_mcu::<u8>(&[], &[], &[], 0, 4, 2, 2)
                .unwrap()
                .is_empty()
        );

        assert!(unpack_raw_mcu_to_planes::<u16>(&[], 4, 4, 0, 1).is_err());
        assert!(unpack_raw_mcu_to_planes::<u16>(&[0u16; 3], 4, 4, 2, 2).is_err());
        assert_eq!(
            unpack_raw_mcu_to_planes::<u16>(&[], 0, 4, 2, 2)
                .unwrap()
                .map(|v| v.len()),
            [0, 0, 0]
        );
        assert!(pack_planes_to_raw_mcu::<u16>(&[], &[], &[], usize::MAX, 2, 2, 2).is_err());
        assert!(
            pack_planes_to_raw_mcu::<u16>(&[0u16; 2], &[0u16; 1], &[0u16; 1], 2, 2, 2, 2).is_err()
        );
        assert!(
            pack_planes_to_raw_mcu::<u16>(&[0u16; 4], &[0u16; 2], &[0u16; 1], 2, 2, 2, 2).is_err()
        );
        assert!(
            pack_planes_to_raw_mcu::<u16>(&[0u16; 4], &[0u16; 1], &[0u16; 2], 2, 2, 2, 2).is_err()
        );
        assert!(
            pack_planes_to_raw_mcu::<u16>(&[], &[], &[], 0, 4, 2, 2)
                .unwrap()
                .is_empty()
        );
        let packed_u16 =
            pack_planes_to_raw_mcu::<u16>(&[1, 2, 3, 4], &[5], &[6], 2, 2, 2, 2).unwrap();
        assert_eq!(
            unpack_raw_mcu_to_planes::<u16>(&packed_u16, 2, 2, 2, 2).unwrap(),
            [vec![1, 2, 3, 4], vec![5], vec![6]]
        );
    }
}
