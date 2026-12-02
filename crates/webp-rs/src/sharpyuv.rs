// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Iterative perceptual `SharpYUV` RGB -> YCbCr 4:2:0 converter and YUV420 -> RGB/RGBA upsampler.
//!
//! Minimizes bilinear chroma-upsampling artifacts and linear-light luminance shifts along sharp
//! chromatic edges when encoding lossy WebP (`VP8`).

use crate::error::{Result, WebpError};
use std::sync::OnceLock;
use tiff_simd::webp_simd::{vp8_yuv_to_rgb_planar_with_level, vp8_yuv_to_rgba_planar_with_level};
use tiff_simd::{SimdLevel, dispatch_fast_ctx_with_level};

const YUV_FIX: i32 = 16;
const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

/// Fixed-point Q16 RGB -> YCbCr conversion matrix (`SharpYuvConversionMatrix` compatible).
///
/// Output samples are computed as:
/// - `Y = (rgb_to_y[0]*R + rgb_to_y[1]*G + rgb_to_y[2]*B + rgb_to_y[3] + 32768) >> 16`
/// - `U = (rgb_to_u[0]*R + rgb_to_u[1]*G + rgb_to_u[2]*B + rgb_to_u[3] + 32768) >> 16`
/// - `V = (rgb_to_v[0]*R + rgb_to_v[1]*G + rgb_to_v[2]*B + rgb_to_v[3] + 32768) >> 16`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YuvMatrix {
    /// Coefficients `[r, g, b, offset]` for luma `Y`.
    pub rgb_to_y: [i32; 4],
    /// Coefficients `[r, g, b, offset]` for chroma `U` (`Cb`).
    pub rgb_to_u: [i32; 4],
    /// Coefficients `[r, g, b, offset]` for chroma `V` (`Cr`).
    pub rgb_to_v: [i32; 4],
    /// Minimum valid `Y` code value (e.g. `16` for limited range, `0` for full range).
    pub y_min: i32,
    /// Maximum valid `Y` code value (e.g. `235` for limited range, `255` for full range).
    pub y_max: i32,
    /// Minimum valid `U`/`V` code value (e.g. `16` for limited range, `0` for full range).
    pub uv_min: i32,
    /// Maximum valid `U`/`V` code value (e.g. `240` for limited range, `255` for full range).
    pub uv_max: i32,
}

impl YuvMatrix {
    /// Standard WebP (`VP8` RFC 6386 / `kSharpYuvMatrixWebp`) BT.601 conversion matrix.
    pub const WEBP: Self = Self {
        rgb_to_y: [16839, 33059, 6420, 16 << 16],
        rgb_to_u: [-9719, -19081, 28800, 128 << 16],
        rgb_to_v: [28800, -24116, -4684, 128 << 16],
        y_min: 16,
        y_max: 235,
        uv_min: 16,
        uv_max: 240,
    };

    /// ITU-R BT.601 limited-range YCbCr matrix (`[16..235]`, `[16..240]`).
    pub const BT601_LIMITED: Self = Self {
        rgb_to_y: [16829, 33039, 6416, 16 << 16],
        rgb_to_u: [-9714, -19071, 28784, 128 << 16],
        rgb_to_v: [28784, -24103, -4681, 128 << 16],
        y_min: 16,
        y_max: 235,
        uv_min: 16,
        uv_max: 240,
    };

    /// ITU-R BT.601 full-range YCbCr matrix (`[0..255]`).
    pub const BT601_FULL: Self = Self {
        rgb_to_y: [19595, 38470, 7471, 0],
        rgb_to_u: [-11058, -21710, 32768, 128 << 16],
        rgb_to_v: [32768, -27439, -5329, 128 << 16],
        y_min: 0,
        y_max: 255,
        uv_min: 0,
        uv_max: 255,
    };

    /// ITU-R BT.709 limited-range YCbCr matrix (`[16..235]`, `[16..240]`).
    pub const BT709_LIMITED: Self = Self {
        rgb_to_y: [11966, 40254, 4064, 16 << 16],
        rgb_to_u: [-6596, -22189, 28784, 128 << 16],
        rgb_to_v: [28784, -26145, -2639, 128 << 16],
        y_min: 16,
        y_max: 235,
        uv_min: 16,
        uv_max: 240,
    };

    /// ITU-R BT.709 full-range YCbCr matrix (`[0..255]`).
    pub const BT709_FULL: Self = Self {
        rgb_to_y: [13933, 46871, 4732, 0],
        rgb_to_u: [-7509, -25259, 32768, 128 << 16],
        rgb_to_v: [32768, -29763, -3005, 128 << 16],
        y_min: 0,
        y_max: 255,
        uv_min: 0,
        uv_max: 255,
    };

    #[inline]
    fn validate(&self) -> Result<()> {
        if self.y_min > self.y_max || self.uv_min > self.uv_max {
            return Err(WebpError::InvalidInput("invalid YuvMatrix range bounds"));
        }
        Ok(())
    }

    #[inline]
    fn fits_i32(&self) -> bool {
        let sum_abs = |c: &[i32; 4], scale: i64| -> i64 {
            (i64::from(c[0].unsigned_abs())
                + i64::from(c[1].unsigned_abs())
                + i64::from(c[2].unsigned_abs()))
                * scale
                + i64::from(c[3].unsigned_abs()) * (scale / 255)
        };
        sum_abs(&self.rgb_to_y, 255) < 1_000_000_000
            && sum_abs(&self.rgb_to_u, 1020) < 1_000_000_000
            && sum_abs(&self.rgb_to_v, 1020) < 1_000_000_000
    }
}

/// Configuration parameters for iterative `SharpYUV` RGB -> YUV420 conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharpYuvConfig {
    /// Number of iterative refinement passes (`0` disables refinement; `4` is default).
    pub iterations: u8,
    /// Whether to adjust luma in approximate linear-light space to preserve edge brightness.
    pub perceptual_luma: bool,
    /// Color conversion matrix (defaults to [`YuvMatrix::WEBP`]).
    pub matrix: YuvMatrix,
}

impl Default for SharpYuvConfig {
    fn default() -> Self {
        Self {
            iterations: 4,
            perceptual_luma: true,
            matrix: YuvMatrix::WEBP,
        }
    }
}

/// Planar 8-bit YUV 4:2:0 image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Yuv420Frame {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Luma `Y` plane (`height * y_stride` bytes).
    pub y: Vec<u8>,
    /// Row stride of `y` in bytes (`>= width`).
    pub y_stride: usize,
    /// Subsampled `U` (`Cb`) plane (`((height + 1) / 2) * uv_stride` bytes).
    pub u: Vec<u8>,
    /// Subsampled `V` (`Cr`) plane (`((height + 1) / 2) * uv_stride` bytes).
    pub v: Vec<u8>,
    /// Row stride of `u` and `v` in bytes (`>= (width + 1) / 2`).
    pub uv_stride: usize,
}

impl Yuv420Frame {
    /// Allocate a zeroed planar 4:2:0 frame for `width` x `height`.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
            return Err(WebpError::InvalidInput("invalid YUV420 dimensions"));
        }
        let w = width as usize;
        let h = height as usize;
        let uv_w = w.div_ceil(2);
        let uv_h = h.div_ceil(2);
        Ok(Self {
            width,
            height,
            y: vec![0u8; w * h],
            y_stride: w,
            u: vec![128u8; uv_w * uv_h],
            v: vec![128u8; uv_w * uv_h],
            uv_stride: uv_w,
        })
    }
}

fn validate_rgb_input(
    data: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: usize,
) -> Result<()> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(WebpError::InvalidInput("invalid WebP image dimensions"));
    }
    let min_stride = (width as usize)
        .checked_mul(bpp)
        .ok_or(WebpError::InvalidInput("stride overflow"))?;
    if stride < min_stride {
        return Err(WebpError::InvalidInput(
            "row stride smaller than width * bpp",
        ));
    }
    let required = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(min_stride))
        .ok_or(WebpError::InvalidInput("image buffer size overflow"))?;
    if data.len() < required {
        return Err(WebpError::InvalidInput(
            "pixel buffer shorter than declared dimensions",
        ));
    }
    Ok(())
}

/// Convert packed 8-bit `RGB` to YUV 4:2:0 using fast 2x2 box chroma averaging.
pub fn rgb_to_yuv420_fast(
    rgb: &[u8],
    width: u32,
    height: u32,
    stride: usize,
) -> Result<Yuv420Frame> {
    convert_to_yuv420_fast(rgb, width, height, stride, 3, &YuvMatrix::WEBP)
}

/// Convert packed 8-bit `RGBA` (ignoring alpha) to YUV 4:2:0 using fast 2x2 box chroma averaging.
pub(crate) fn rgba_to_yuv420_fast(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride: usize,
) -> Result<Yuv420Frame> {
    convert_to_yuv420_fast(rgba, width, height, stride, 4, &YuvMatrix::WEBP)
}

/// Convert packed 8-bit `RGB` to YUV 4:2:0 using iterative perceptual `SharpYUV`.
pub fn rgb_to_yuv420_sharp(
    rgb: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    config: &SharpYuvConfig,
) -> Result<Yuv420Frame> {
    convert_to_yuv420_sharp(rgb, width, height, stride, 3, config)
}

/// Convert packed 8-bit `RGBA` (ignoring alpha) to YUV 4:2:0 using iterative perceptual `SharpYUV`.
pub fn rgba_to_yuv420_sharp(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    config: &SharpYuvConfig,
) -> Result<Yuv420Frame> {
    convert_to_yuv420_sharp(rgba, width, height, stride, 4, config)
}

#[allow(clippy::many_single_char_names)]
#[allow(clippy::inline_always)]
#[inline(always)]
fn convert_to_yuv420_fast_i32_inner(
    src: &[u8],
    frame: &mut Yuv420Frame,
    w: usize,
    h: usize,
    stride: usize,
    bpp: usize,
    m: YuvMatrix,
) {
    let uv_w = frame.uv_stride;
    let uv_h = h.div_ceil(2);
    let my0 = m.rgb_to_y[0];
    let my1 = m.rgb_to_y[1];
    let my2 = m.rgb_to_y[2];
    let my3 = m.rgb_to_y[3] + YUV_HALF;
    let mu0 = m.rgb_to_u[0];
    let mu1 = m.rgb_to_u[1];
    let mu2 = m.rgb_to_u[2];
    let mu3 = (m.rgb_to_u[3] << 2) + (1 << (YUV_FIX + 1));
    let mv0 = m.rgb_to_v[0];
    let mv1 = m.rgb_to_v[1];
    let mv2 = m.rgb_to_v[2];
    let mv3 = (m.rgb_to_v[3] << 2) + (1 << (YUV_FIX + 1));
    let y_min = m.y_min.clamp(0, 255);
    let y_max = m.y_max.clamp(0, 255);
    let uv_min = m.uv_min.clamp(0, 255);
    let uv_max = m.uv_max.clamp(0, 255);
    let min_stride = w * bpp;

    for y in 0..h {
        let row = &src[y * stride..y * stride + min_stride];
        let y_row = &mut frame.y[y * w..(y + 1) * w];
        if bpp == 3 {
            let (chunks, _) = row.as_chunks::<3>();
            let (c8, tail) = chunks.as_chunks::<8>();
            let (d8, d_tail) = y_row.as_chunks_mut::<8>();
            for (dst, src8) in d8.iter_mut().zip(c8) {
                for k in 0..8 {
                    let px = src8[k];
                    dst[k] = ((my0 * i32::from(px[0])
                        + my1 * i32::from(px[1])
                        + my2 * i32::from(px[2])
                        + my3)
                        >> YUV_FIX)
                        .clamp(y_min, y_max) as u8;
                }
            }
            for (dst, px) in d_tail.iter_mut().zip(tail) {
                *dst = ((my0 * i32::from(px[0])
                    + my1 * i32::from(px[1])
                    + my2 * i32::from(px[2])
                    + my3)
                    >> YUV_FIX)
                    .clamp(y_min, y_max) as u8;
            }
        } else {
            let (chunks, _) = row.as_chunks::<4>();
            let (c8, tail) = chunks.as_chunks::<8>();
            let (d8, d_tail) = y_row.as_chunks_mut::<8>();
            for (dst, src8) in d8.iter_mut().zip(c8) {
                for k in 0..8 {
                    let px = src8[k];
                    dst[k] = ((my0 * i32::from(px[0])
                        + my1 * i32::from(px[1])
                        + my2 * i32::from(px[2])
                        + my3)
                        >> YUV_FIX)
                        .clamp(y_min, y_max) as u8;
                }
            }
            for (dst, px) in d_tail.iter_mut().zip(tail) {
                *dst = ((my0 * i32::from(px[0])
                    + my1 * i32::from(px[1])
                    + my2 * i32::from(px[2])
                    + my3)
                    >> YUV_FIX)
                    .clamp(y_min, y_max) as u8;
            }
        }
    }

    let even_uv_w = w / 2;
    let odd_tail = w & 1;
    let uv_shift = YUV_FIX + 2;
    for cy in 0..uv_h {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = &src[y0 * stride..y0 * stride + min_stride];
        let r1 = &src[y1 * stride..y1 * stride + min_stride];
        let u_row = &mut frame.u[cy * uv_w..cy * uv_w + uv_w];
        let v_row = &mut frame.v[cy * uv_w..cy * uv_w + uv_w];
        if bpp == 3 {
            let (c0, _) = r0[..even_uv_w * 6].as_chunks::<6>();
            let (c1, _) = r1[..even_uv_w * 6].as_chunks::<6>();
            for ((u_dst, v_dst), (p0, p1)) in u_row[..even_uv_w]
                .iter_mut()
                .zip(v_row[..even_uv_w].iter_mut())
                .zip(c0.iter().zip(c1))
            {
                let r_sum =
                    i32::from(p0[0]) + i32::from(p0[3]) + i32::from(p1[0]) + i32::from(p1[3]);
                let g_sum =
                    i32::from(p0[1]) + i32::from(p0[4]) + i32::from(p1[1]) + i32::from(p1[4]);
                let b_sum =
                    i32::from(p0[2]) + i32::from(p0[5]) + i32::from(p1[2]) + i32::from(p1[5]);
                *u_dst = ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + mu3) >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
                *v_dst = ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + mv3) >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
            }
        } else {
            let (c0, _) = r0[..even_uv_w * 8].as_chunks::<8>();
            let (c1, _) = r1[..even_uv_w * 8].as_chunks::<8>();
            for ((u_dst, v_dst), (p0, p1)) in u_row[..even_uv_w]
                .iter_mut()
                .zip(v_row[..even_uv_w].iter_mut())
                .zip(c0.iter().zip(c1))
            {
                let r_sum =
                    i32::from(p0[0]) + i32::from(p0[4]) + i32::from(p1[0]) + i32::from(p1[4]);
                let g_sum =
                    i32::from(p0[1]) + i32::from(p0[5]) + i32::from(p1[1]) + i32::from(p1[5]);
                let b_sum =
                    i32::from(p0[2]) + i32::from(p0[6]) + i32::from(p1[2]) + i32::from(p1[6]);
                *u_dst = ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + mu3) >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
                *v_dst = ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + mv3) >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
            }
        }
        if odd_tail != 0 {
            let off = (w - 1) * bpp;
            let r_sum = i32::from(r0[off]) + i32::from(r1[off]);
            let g_sum = i32::from(r0[off + 1]) + i32::from(r1[off + 1]);
            let b_sum = i32::from(r0[off + 2]) + i32::from(r1[off + 2]);
            u_row[even_uv_w] =
                ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + (m.rgb_to_u[3] << 1) + (1 << YUV_FIX))
                    >> (YUV_FIX + 1))
                    .clamp(uv_min, uv_max) as u8;
            v_row[even_uv_w] =
                ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + (m.rgb_to_v[3] << 1) + (1 << YUV_FIX))
                    >> (YUV_FIX + 1))
                    .clamp(uv_min, uv_max) as u8;
        }
    }
}

fn convert_to_yuv420_fast(
    src: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: usize,
    m: &YuvMatrix,
) -> Result<Yuv420Frame> {
    convert_to_yuv420_fast_with_level(src, width, height, stride, bpp, m, SimdLevel::detect())
}

fn convert_to_yuv420_fast_with_level(
    src: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: usize,
    m: &YuvMatrix,
    level: SimdLevel,
) -> Result<Yuv420Frame> {
    m.validate()?;
    validate_rgb_input(src, width, height, stride, bpp)?;
    let w = width as usize;
    let h = height as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let mut frame = Yuv420Frame::new(width, height)?;
    if m.fits_i32() {
        let matrix = *m;
        dispatch_fast_ctx_with_level(
            level,
            (src, &mut frame),
            |(s, f)| convert_to_yuv420_fast_i32_inner(s, f, w, h, stride, bpp, matrix),
            |(s, f)| convert_to_yuv420_fast_i32_inner(s, f, w, h, stride, bpp, matrix),
        );
        return Ok(frame);
    }

    let (my0, my1, my2, my3) = (
        i64::from(m.rgb_to_y[0]),
        i64::from(m.rgb_to_y[1]),
        i64::from(m.rgb_to_y[2]),
        i64::from(m.rgb_to_y[3]),
    );
    let (mu0, mu1, mu2, mu3) = (
        i64::from(m.rgb_to_u[0]),
        i64::from(m.rgb_to_u[1]),
        i64::from(m.rgb_to_u[2]),
        i64::from(m.rgb_to_u[3]),
    );
    let (mv0, mv1, mv2, mv3) = (
        i64::from(m.rgb_to_v[0]),
        i64::from(m.rgb_to_v[1]),
        i64::from(m.rgb_to_v[2]),
        i64::from(m.rgb_to_v[3]),
    );
    let y_min = i64::from(m.y_min.clamp(0, 255));
    let y_max = i64::from(m.y_max.clamp(0, 255));
    let uv_min = i64::from(m.uv_min.clamp(0, 255));
    let uv_max = i64::from(m.uv_max.clamp(0, 255));
    let yuv_half = i64::from(YUV_HALF);
    let min_stride = w * bpp;

    for y in 0..h {
        let row = &src[y * stride..y * stride + min_stride];
        let y_row = &mut frame.y[y * w..(y + 1) * w];
        if bpp == 3 {
            for (dst, px) in y_row.iter_mut().zip(row.chunks_exact(3)) {
                let y_val = (my0 * i64::from(px[0])
                    + my1 * i64::from(px[1])
                    + my2 * i64::from(px[2])
                    + my3
                    + yuv_half)
                    >> YUV_FIX;
                *dst = y_val.clamp(y_min, y_max) as u8;
            }
        } else {
            for (dst, px) in y_row.iter_mut().zip(row.chunks_exact(4)) {
                let y_val = (my0 * i64::from(px[0])
                    + my1 * i64::from(px[1])
                    + my2 * i64::from(px[2])
                    + my3
                    + yuv_half)
                    >> YUV_FIX;
                *dst = y_val.clamp(y_min, y_max) as u8;
            }
        }
    }

    let even_uv_w = w / 2;
    let odd_tail = w & 1;
    for cy in 0..uv_h {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = &src[y0 * stride..y0 * stride + min_stride];
        let r1 = &src[y1 * stride..y1 * stride + min_stride];
        let u_row = &mut frame.u[cy * uv_w..cy * uv_w + uv_w];
        let v_row = &mut frame.v[cy * uv_w..cy * uv_w + uv_w];

        let uv_half = 1i64 << (YUV_FIX + 1);
        let uv_shift = YUV_FIX + 2;
        if bpp == 3 {
            for ((u_dst, v_dst), (c0, c1)) in u_row[..even_uv_w]
                .iter_mut()
                .zip(v_row[..even_uv_w].iter_mut())
                .zip(r0.chunks_exact(6).zip(r1.chunks_exact(6)))
            {
                let r_sum =
                    i64::from(c0[0]) + i64::from(c0[3]) + i64::from(c1[0]) + i64::from(c1[3]);
                let g_sum =
                    i64::from(c0[1]) + i64::from(c0[4]) + i64::from(c1[1]) + i64::from(c1[4]);
                let b_sum =
                    i64::from(c0[2]) + i64::from(c0[5]) + i64::from(c1[2]) + i64::from(c1[5]);
                *u_dst = ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + (mu3 << 2) + uv_half)
                    >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
                *v_dst = ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + (mv3 << 2) + uv_half)
                    >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
            }
        } else {
            for ((u_dst, v_dst), (c0, c1)) in u_row[..even_uv_w]
                .iter_mut()
                .zip(v_row[..even_uv_w].iter_mut())
                .zip(r0.chunks_exact(8).zip(r1.chunks_exact(8)))
            {
                let r_sum =
                    i64::from(c0[0]) + i64::from(c0[4]) + i64::from(c1[0]) + i64::from(c1[4]);
                let g_sum =
                    i64::from(c0[1]) + i64::from(c0[5]) + i64::from(c1[1]) + i64::from(c1[5]);
                let b_sum =
                    i64::from(c0[2]) + i64::from(c0[6]) + i64::from(c1[2]) + i64::from(c1[6]);
                *u_dst = ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + (mu3 << 2) + uv_half)
                    >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
                *v_dst = ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + (mv3 << 2) + uv_half)
                    >> uv_shift)
                    .clamp(uv_min, uv_max) as u8;
            }
        }
        if odd_tail != 0 {
            let off = (w - 1) * bpp;
            let r_sum = i64::from(r0[off]) + i64::from(r1[off]);
            let g_sum = i64::from(r0[off + 1]) + i64::from(r1[off + 1]);
            let b_sum = i64::from(r0[off + 2]) + i64::from(r1[off + 2]);
            u_row[even_uv_w] =
                ((mu0 * r_sum + mu1 * g_sum + mu2 * b_sum + (mu3 << 1) + (1i64 << YUV_FIX))
                    >> (YUV_FIX + 1))
                    .clamp(uv_min, uv_max) as u8;
            v_row[even_uv_w] =
                ((mv0 * r_sum + mv1 * g_sum + mv2 * b_sum + (mv3 << 1) + (1i64 << YUV_FIX))
                    >> (YUV_FIX + 1))
                    .clamp(uv_min, uv_max) as u8;
        }
    }
    Ok(frame)
}

const GAMMA_TO_LINEAR_TAB_BITS: usize = 10;
const GAMMA_TO_LINEAR_TAB_SIZE: usize = 1 << GAMMA_TO_LINEAR_TAB_BITS;
const LINEAR_TO_GAMMA_TAB_BITS: usize = 9;
const LINEAR_TO_GAMMA_TAB_SIZE: usize = 1 << LINEAR_TO_GAMMA_TAB_BITS;
const GAMMA_TO_LINEAR_BITS: i32 = 16;

struct SharpYuvGammaTables {
    gamma_to_linear_bt709: [u32; GAMMA_TO_LINEAR_TAB_SIZE + 2],
    linear_to_gamma_bt709: [u32; LINEAR_TO_GAMMA_TAB_SIZE + 2],
}

#[allow(clippy::cast_precision_loss)]
fn sharp_yuv_gamma_tables() -> &'static SharpYuvGammaTables {
    static TABLES: OnceLock<SharpYuvGammaTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let a = 0.099_296_826_809_44_f64;
        let thresh = 0.018_053_968_510_807_f64;
        let gamma_f = 1.0_f64 / 0.45_f64;
        let final_scale = f64::from(1u32 << GAMMA_TO_LINEAR_BITS);

        let mut g2l = [0u32; GAMMA_TO_LINEAR_TAB_SIZE + 2];
        let g2l_norm = 1.0_f64 / (GAMMA_TO_LINEAR_TAB_SIZE as f64);
        let a_rec = 1.0_f64 / (1.0_f64 + a);
        for (v, slot) in g2l[..=GAMMA_TO_LINEAR_TAB_SIZE].iter_mut().enumerate() {
            let g = g2l_norm * (v as f64);
            let value = if g <= thresh * 4.5_f64 {
                g / 4.5_f64
            } else {
                (a_rec * (g + a)).powf(gamma_f)
            };
            *slot = (value * final_scale + 0.5_f64) as u32;
        }
        g2l[GAMMA_TO_LINEAR_TAB_SIZE + 1] = g2l[GAMMA_TO_LINEAR_TAB_SIZE];

        let mut l2g = [0u32; LINEAR_TO_GAMMA_TAB_SIZE + 2];
        let l2g_scale = 1.0_f64 / (LINEAR_TO_GAMMA_TAB_SIZE as f64);
        for (v, slot) in l2g[..=LINEAR_TO_GAMMA_TAB_SIZE].iter_mut().enumerate() {
            let g = l2g_scale * (v as f64);
            let value = if g <= thresh {
                4.5_f64 * g
            } else {
                (1.0_f64 + a) * g.powf(1.0_f64 / gamma_f) - a
            };
            *slot = (final_scale * value + 0.5_f64) as u32;
        }
        l2g[LINEAR_TO_GAMMA_TAB_SIZE + 1] = l2g[LINEAR_TO_GAMMA_TAB_SIZE];

        SharpYuvGammaTables {
            gamma_to_linear_bt709: g2l,
            linear_to_gamma_bt709: l2g,
        }
    })
}

#[inline]
fn sharp_yuv_to_linear_10(v: u16, tab: &[u32; GAMMA_TO_LINEAR_TAB_SIZE + 2]) -> u32 {
    tab[(v & 1023) as usize]
}

#[inline]
fn sharp_yuv_from_linear_10(value: u32, tab: &[u32; LINEAR_TO_GAMMA_TAB_SIZE + 2]) -> u16 {
    const SHIFT_POS: i32 = GAMMA_TO_LINEAR_BITS - LINEAR_TO_GAMMA_TAB_BITS as i32; // 7
    const SHIFT_VAL: i32 = GAMMA_TO_LINEAR_BITS - 10; // 6
    let tab_pos = ((value >> SHIFT_POS) as usize).min(LINEAR_TO_GAMMA_TAB_SIZE);
    let x = value - ((tab_pos as u32) << SHIFT_POS);
    let v0 = tab[tab_pos] >> SHIFT_VAL;
    let v1 = tab[tab_pos + 1] >> SHIFT_VAL;
    let v2 = v1.saturating_sub(v0) * x;
    let res = v0 + ((v2 + (1 << (SHIFT_POS - 1))) >> SHIFT_POS);
    res.min(1023) as u16
}

#[inline]
fn sharp_yuv_rgb_to_gray(r: i64, g: i64, b: i64) -> i32 {
    ((13933 * r + 46871 * g + 4732 * b + (1 << 15)) >> 16) as i32
}

#[inline]
fn sharp_yuv_clip_10(v: i32) -> u16 {
    if (v & !1023) == 0 {
        v as u16
    } else if v < 0 {
        0
    } else {
        1023
    }
}

#[inline]
fn sharp_yuv_update_w(
    src: &[u16],
    dst: &mut [u16],
    w: usize,
    perceptual_luma: bool,
    tabs: &SharpYuvGammaTables,
) {
    let r_row = &src[0..w];
    let g_row = &src[w..2 * w];
    let b_row = &src[2 * w..3 * w];
    if perceptual_luma {
        for i in 0..w {
            let lr = i64::from(sharp_yuv_to_linear_10(
                r_row[i],
                &tabs.gamma_to_linear_bt709,
            ));
            let lg = i64::from(sharp_yuv_to_linear_10(
                g_row[i],
                &tabs.gamma_to_linear_bt709,
            ));
            let lb = i64::from(sharp_yuv_to_linear_10(
                b_row[i],
                &tabs.gamma_to_linear_bt709,
            ));
            let y_lin = sharp_yuv_rgb_to_gray(lr, lg, lb).max(0) as u32;
            dst[i] = sharp_yuv_from_linear_10(y_lin, &tabs.linear_to_gamma_bt709);
        }
    } else {
        for i in 0..w {
            dst[i] = sharp_yuv_rgb_to_gray(
                i64::from(r_row[i]),
                i64::from(g_row[i]),
                i64::from(b_row[i]),
            )
            .clamp(0, 1023) as u16;
        }
    }
}

#[inline]
#[allow(clippy::many_single_char_names)]
fn sharp_yuv_update_chroma(
    src1: &[u16],
    src2: &[u16],
    dst: &mut [i16],
    uv_w: usize,
    perceptual_luma: bool,
    tabs: &SharpYuvGammaTables,
) {
    let w = uv_w * 2;
    let scale_down = |a: u16, b: u16, c: u16, d: u16| -> i32 {
        if perceptual_luma {
            let la = sharp_yuv_to_linear_10(a, &tabs.gamma_to_linear_bt709);
            let lb = sharp_yuv_to_linear_10(b, &tabs.gamma_to_linear_bt709);
            let lc = sharp_yuv_to_linear_10(c, &tabs.gamma_to_linear_bt709);
            let ld = sharp_yuv_to_linear_10(d, &tabs.gamma_to_linear_bt709);
            let avg = (la + lb + lc + ld + 2) >> 2;
            i32::from(sharp_yuv_from_linear_10(avg, &tabs.linear_to_gamma_bt709))
        } else {
            (i32::from(a) + i32::from(b) + i32::from(c) + i32::from(d) + 2) >> 2
        }
    };
    for i in 0..uv_w {
        let p = i * 2;
        let r = scale_down(src1[p], src1[p + 1], src2[p], src2[p + 1]);
        let g = scale_down(src1[w + p], src1[w + p + 1], src2[w + p], src2[w + p + 1]);
        let b = scale_down(
            src1[2 * w + p],
            src1[2 * w + p + 1],
            src2[2 * w + p],
            src2[2 * w + p + 1],
        );
        let gray = sharp_yuv_rgb_to_gray(i64::from(r), i64::from(g), i64::from(b));
        dst[i] = (r - gray) as i16;
        dst[uv_w + i] = (g - gray) as i16;
        dst[2 * uv_w + i] = (b - gray) as i16;
    }
}

#[inline]
fn sharp_yuv_interpolate_two_rows(
    best_y: &[u16],
    prev_uv: &[i16],
    cur_uv: &[i16],
    next_uv: &[i16],
    w: usize,
    out1: &mut [u16],
    out2: &mut [u16],
) {
    let uv_w = w >> 1;
    let len = (w - 1) >> 1;
    let filter2 = |a: i16, b: i16, w0: u16| -> u16 {
        let v0 = (i32::from(a) * 3 + i32::from(b) + 2) >> 2;
        sharp_yuv_clip_10(v0 + i32::from(w0))
    };
    for k in 0..3 {
        let y_off = best_y;
        let out_a = &mut out1[k * w..(k + 1) * w];
        let out_b = &mut out2[k * w..(k + 1) * w];
        let pa = &cur_uv[k * uv_w..(k + 1) * uv_w];
        let pb_prev = &prev_uv[k * uv_w..(k + 1) * uv_w];
        let pb_next = &next_uv[k * uv_w..(k + 1) * uv_w];

        out_a[0] = filter2(pa[0], pb_prev[0], y_off[0]);
        out_b[0] = filter2(pa[0], pb_next[0], y_off[w]);

        for i in 0..len {
            let a0 = i32::from(pa[i]);
            let a1 = i32::from(pa[i + 1]);
            let p0 = i32::from(pb_prev[i]);
            let p1 = i32::from(pb_prev[i + 1]);
            let va0 = (a0 * 9 + a1 * 3 + p0 * 3 + p1 + 8) >> 4;
            let va1 = (a1 * 9 + a0 * 3 + p1 * 3 + p0 + 8) >> 4;
            out_a[1 + 2 * i] = sharp_yuv_clip_10(i32::from(y_off[1 + 2 * i]) + va0);
            out_a[1 + 2 * i + 1] = sharp_yuv_clip_10(i32::from(y_off[1 + 2 * i + 1]) + va1);

            let n0 = i32::from(pb_next[i]);
            let n1 = i32::from(pb_next[i + 1]);
            let vb0 = (a0 * 9 + a1 * 3 + n0 * 3 + n1 + 8) >> 4;
            let vb1 = (a1 * 9 + a0 * 3 + n1 * 3 + n0 + 8) >> 4;
            out_b[1 + 2 * i] = sharp_yuv_clip_10(i32::from(y_off[w + 1 + 2 * i]) + vb0);
            out_b[1 + 2 * i + 1] = sharp_yuv_clip_10(i32::from(y_off[w + 1 + 2 * i + 1]) + vb1);
        }

        if (w & 1) == 0 {
            out_a[w - 1] = filter2(pa[uv_w - 1], pb_prev[uv_w - 1], y_off[w - 1]);
            out_b[w - 1] = filter2(pa[uv_w - 1], pb_next[uv_w - 1], y_off[w + w - 1]);
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
fn convert_to_yuv420_sharp(
    src: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: usize,
    config: &SharpYuvConfig,
) -> Result<Yuv420Frame> {
    let m = &config.matrix;
    m.validate()?;
    if config.iterations == 0 {
        return convert_to_yuv420_fast(src, width, height, stride, bpp, m);
    }
    validate_rgb_input(src, width, height, stride, bpp)?;

    let orig_w = width as usize;
    let orig_h = height as usize;
    let w = (orig_w + 1) & !1;
    let h = (orig_h + 1) & !1;
    let uv_w = w >> 1;
    let uv_h = h >> 1;
    let sfix = 2; // precision shift for 8-bit RGB

    let tabs = sharp_yuv_gamma_tables();
    let mut best_y = vec![0u16; w * h];
    let mut target_y = vec![0u16; w * h];
    let mut best_uv = vec![0i16; 3 * uv_w * uv_h];
    let mut target_uv = vec![0i16; 3 * uv_w * uv_h];
    let mut src1 = vec![0u16; 3 * w];
    let mut src2 = vec![0u16; 3 * w];
    let mut best_rgb_y = vec![0u16; 2 * w];
    let mut best_rgb_uv = vec![0i16; 3 * uv_w];

    let import_row = |row_idx: usize, dst: &mut [u16]| {
        let row = &src[row_idx * stride..row_idx * stride + orig_w * bpp];
        for (i, px) in row.chunks_exact(bpp).enumerate() {
            dst[i] = u16::from(px[0]) << sfix;
            dst[w + i] = u16::from(px[1]) << sfix;
            dst[2 * w + i] = u16::from(px[2]) << sfix;
        }
        if (orig_w & 1) != 0 {
            dst[orig_w] = dst[orig_w - 1];
            dst[w + orig_w] = dst[w + orig_w - 1];
            dst[2 * w + orig_w] = dst[2 * w + orig_w - 1];
        }
    };

    for cy in 0..uv_h {
        let j = cy * 2;
        import_row(j, &mut src1);
        if j + 1 < orig_h {
            import_row(j + 1, &mut src2);
        } else {
            src2.copy_from_slice(&src1);
        }

        let by_off = j * w;
        for i in 0..w {
            best_y[by_off + i] = sharp_yuv_rgb_to_gray(
                i64::from(src1[i]),
                i64::from(src1[w + i]),
                i64::from(src1[2 * w + i]),
            ) as u16;
            best_y[by_off + w + i] = sharp_yuv_rgb_to_gray(
                i64::from(src2[i]),
                i64::from(src2[w + i]),
                i64::from(src2[2 * w + i]),
            ) as u16;
        }

        sharp_yuv_update_w(
            &src1,
            &mut target_y[by_off..by_off + w],
            w,
            config.perceptual_luma,
            tabs,
        );
        sharp_yuv_update_w(
            &src2,
            &mut target_y[by_off + w..by_off + 2 * w],
            w,
            config.perceptual_luma,
            tabs,
        );
        let buv_off = cy * 3 * uv_w;
        sharp_yuv_update_chroma(
            &src1,
            &src2,
            &mut target_uv[buv_off..buv_off + 3 * uv_w],
            uv_w,
            config.perceptual_luma,
            tabs,
        );
        best_uv[buv_off..buv_off + 3 * uv_w]
            .copy_from_slice(&target_uv[buv_off..buv_off + 3 * uv_w]);
    }

    let diff_y_threshold = 3u64 * (w as u64) * (h as u64);
    let mut prev_diff_y_sum = u64::MAX;

    for iter in 0..config.iterations {
        let mut diff_y_sum = 0u64;
        for cy in 0..uv_h {
            let j = cy * 2;
            let prev_cy = cy.saturating_sub(1);
            let next_cy = if j + 2 < h { cy + 1 } else { cy };
            let cur_uv = &best_uv[cy * 3 * uv_w..(cy + 1) * 3 * uv_w];
            let prev_uv = if cy == 0 {
                cur_uv
            } else {
                &best_uv[prev_cy * 3 * uv_w..(prev_cy + 1) * 3 * uv_w]
            };
            let next_uv = if next_cy == cy {
                cur_uv
            } else {
                &best_uv[next_cy * 3 * uv_w..(next_cy + 1) * 3 * uv_w]
            };

            let by_off = j * w;
            sharp_yuv_interpolate_two_rows(
                &best_y[by_off..by_off + 2 * w],
                prev_uv,
                cur_uv,
                next_uv,
                w,
                &mut src1,
                &mut src2,
            );

            sharp_yuv_update_w(
                &src1,
                &mut best_rgb_y[0..w],
                w,
                config.perceptual_luma,
                tabs,
            );
            sharp_yuv_update_w(
                &src2,
                &mut best_rgb_y[w..2 * w],
                w,
                config.perceptual_luma,
                tabs,
            );
            sharp_yuv_update_chroma(
                &src1,
                &src2,
                &mut best_rgb_uv,
                uv_w,
                config.perceptual_luma,
                tabs,
            );

            for i in 0..2 * w {
                let diff = i32::from(target_y[by_off + i]) - i32::from(best_rgb_y[i]);
                best_y[by_off + i] = sharp_yuv_clip_10(i32::from(best_y[by_off + i]) + diff);
                diff_y_sum += u64::from(diff.unsigned_abs());
            }

            let buv_off = cy * 3 * uv_w;
            for i in 0..3 * uv_w {
                let diff = i32::from(target_uv[buv_off + i]) - i32::from(best_rgb_uv[i]);
                best_uv[buv_off + i] = (i32::from(best_uv[buv_off + i]) + diff) as i16;
            }
        }
        if iter > 0 && diff_y_sum < diff_y_threshold {
            break;
        }
        if iter > 0 && diff_y_sum > prev_diff_y_sum {
            break;
        }
        prev_diff_y_sum = diff_y_sum;
    }

    let mut frame = Yuv420Frame::new(width, height)?;
    let s_shift = YUV_FIX + sfix;
    let s_round = 1i64 << (s_shift - 1);
    let y_add = i64::from(m.rgb_to_y[3]) << sfix;
    let u_add = i64::from(m.rgb_to_u[3]) << sfix;
    let v_add = i64::from(m.rgb_to_v[3]) << sfix;
    let (cy0, cy1, cy2) = (
        i64::from(m.rgb_to_y[0]),
        i64::from(m.rgb_to_y[1]),
        i64::from(m.rgb_to_y[2]),
    );
    let (cu0, cu1, cu2) = (
        i64::from(m.rgb_to_u[0]),
        i64::from(m.rgb_to_u[1]),
        i64::from(m.rgb_to_u[2]),
    );
    let (cv0, cv1, cv2) = (
        i64::from(m.rgb_to_v[0]),
        i64::from(m.rgb_to_v[1]),
        i64::from(m.rgb_to_v[2]),
    );
    let clip_custom_y = *m != YuvMatrix::WEBP;
    let y_lo = if clip_custom_y {
        m.y_min.clamp(0, 255)
    } else {
        0
    };
    let y_hi = if clip_custom_y {
        m.y_max.clamp(0, 255)
    } else {
        255
    };
    let uv_lo = if clip_custom_y {
        m.uv_min.clamp(0, 255)
    } else {
        0
    };
    let uv_hi = if clip_custom_y {
        m.uv_max.clamp(0, 255)
    } else {
        255
    };

    for j in 0..orig_h {
        let by = &best_y[j * w..j * w + orig_w];
        let buv = &best_uv[(j >> 1) * 3 * uv_w..((j >> 1) + 1) * 3 * uv_w];
        let y_dst = &mut frame.y[j * orig_w..(j + 1) * orig_w];
        for (i, dst) in y_dst.iter_mut().enumerate() {
            let off = i >> 1;
            let gray = i64::from(by[i]);
            let r = i64::from(buv[off]) + gray;
            let g = i64::from(buv[uv_w + off]) + gray;
            let b = i64::from(buv[2 * uv_w + off]) + gray;
            let val = ((cy0 * r + cy1 * g + cy2 * b + y_add + s_round) >> s_shift) as i32;
            *dst = val.clamp(y_lo, y_hi) as u8;
        }
    }

    let out_uv_w = orig_w.div_ceil(2);
    let out_uv_h = orig_h.div_ceil(2);
    for cy in 0..out_uv_h {
        let buv = &best_uv[cy * 3 * uv_w..(cy + 1) * 3 * uv_w];
        let u_dst = &mut frame.u[cy * out_uv_w..(cy + 1) * out_uv_w];
        let v_dst = &mut frame.v[cy * out_uv_w..(cy + 1) * out_uv_w];
        for i in 0..out_uv_w {
            let r = i64::from(buv[i]);
            let g = i64::from(buv[uv_w + i]);
            let b = i64::from(buv[2 * uv_w + i]);
            let u = ((cu0 * r + cu1 * g + cu2 * b + u_add + s_round) >> s_shift) as i32;
            let v = ((cv0 * r + cv1 * g + cv2 * b + v_add + s_round) >> s_shift) as i32;
            u_dst[i] = u.clamp(uv_lo, uv_hi) as u8;
            v_dst[i] = v.clamp(uv_lo, uv_hi) as u8;
        }
    }

    Ok(frame)
}

pub(crate) fn validate_yuv_frame(yuv: &Yuv420Frame) -> Result<()> {
    if yuv.width == 0 || yuv.height == 0 || yuv.width > 16_384 || yuv.height > 16_384 {
        return Err(WebpError::InvalidInput("invalid YUV420 dimensions"));
    }
    let w = yuv.width as usize;
    let h = yuv.height as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    if yuv.y_stride < w || yuv.uv_stride < uv_w {
        return Err(WebpError::InvalidInput("YUV420 plane stride too small"));
    }
    let req_y = (h - 1)
        .checked_mul(yuv.y_stride)
        .and_then(|s| s.checked_add(w))
        .ok_or(WebpError::InvalidInput("YUV420 Y plane size overflow"))?;
    let req_uv = (uv_h - 1)
        .checked_mul(yuv.uv_stride)
        .and_then(|s| s.checked_add(uv_w))
        .ok_or(WebpError::InvalidInput("YUV420 UV plane size overflow"))?;
    if yuv.y.len() < req_y || yuv.u.len() < req_uv || yuv.v.len() < req_uv {
        return Err(WebpError::InvalidInput("YUV420 plane buffer truncated"));
    }
    Ok(())
}

/// Convert planar YUV 4:2:0 to packed 8-bit `RGB`.
pub fn yuv420_to_rgb(yuv: &Yuv420Frame, fancy_upsampling: bool) -> Result<Vec<u8>> {
    yuv420_to_packed(yuv, None, 3, fancy_upsampling)
}

/// Convert planar YUV 4:2:0 (plus optional alpha plane) to packed 8-bit `RGBA`.
pub fn yuv420_to_rgba(
    yuv: &Yuv420Frame,
    alpha: Option<&[u8]>,
    fancy_upsampling: bool,
) -> Result<Vec<u8>> {
    yuv420_to_packed(yuv, alpha, 4, fancy_upsampling)
}

#[inline]
fn upsample_420_chroma_row(cur: &[u8], near: &[u8], out: &mut [u8], w: usize) {
    let uv_w = w.div_ceil(2);
    if uv_w == 1 {
        let m0 = 3 * u16::from(cur[0]) + u16::from(near[0]);
        let v = ((4 * m0 + 8) >> 4) as u8;
        out[0] = v;
        if w > 1 {
            out[1] = v;
        }
        return;
    }

    let m0 = 3 * u16::from(cur[0]) + u16::from(near[0]);
    let m1 = 3 * u16::from(cur[1]) + u16::from(near[1]);
    out[0] = ((4 * m0 + 8) >> 4) as u8;
    out[1] = ((3 * m0 + m1 + 8) >> 4) as u8;

    let mut m_buf = [0u16; 66];
    let mut cx = 1usize;
    let interior_end = uv_w - 1;
    while cx < interior_end {
        let chunk = (interior_end - cx).min(64);
        for ((&c, &n), dst) in cur[(cx - 1)..=(cx + chunk)]
            .iter()
            .zip(&near[(cx - 1)..=(cx + chunk)])
            .zip(&mut m_buf[..chunk + 2])
        {
            *dst = 3 * u16::from(c) + u16::from(n);
        }
        for (k, pair) in out[cx * 2..(cx + chunk) * 2]
            .chunks_exact_mut(2)
            .enumerate()
        {
            let mc = m_buf[k + 1];
            pair[0] = ((3 * mc + m_buf[k] + 8) >> 4) as u8;
            pair[1] = ((3 * mc + m_buf[k + 2] + 8) >> 4) as u8;
        }
        cx += chunk;
    }

    let last = uv_w - 1;
    let ml = 3 * u16::from(cur[last - 1]) + u16::from(near[last - 1]);
    let mc = 3 * u16::from(cur[last]) + u16::from(near[last]);
    out[last * 2] = ((3 * mc + ml + 8) >> 4) as u8;
    if last * 2 + 1 < w {
        out[last * 2 + 1] = ((4 * mc + 8) >> 4) as u8;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_and_yuv_to_packed_row(
    y_row: &[u8],
    u_cur: &[u8],
    u_near: &[u8],
    v_cur: &[u8],
    v_near: &[u8],
    alpha_row: Option<&[u8]>,
    u_up: &mut [u8],
    v_up: &mut [u8],
    out_row: &mut [u8],
    bpp: usize,
    fancy_upsampling: bool,
    simd_level: SimdLevel,
) {
    let w = y_row.len();
    if fancy_upsampling {
        upsample_420_chroma_row(u_cur, u_near, u_up, w);
        upsample_420_chroma_row(v_cur, v_near, v_up, w);
    } else {
        let even_pairs = w / 2;
        for (dst, &u) in u_up[..even_pairs * 2]
            .chunks_exact_mut(2)
            .zip(&u_cur[..even_pairs])
        {
            dst[0] = u;
            dst[1] = u;
        }
        for (dst, &v) in v_up[..even_pairs * 2]
            .chunks_exact_mut(2)
            .zip(&v_cur[..even_pairs])
        {
            dst[0] = v;
            dst[1] = v;
        }
        if (w & 1) != 0 {
            u_up[w - 1] = u_cur[even_pairs];
            v_up[w - 1] = v_cur[even_pairs];
        }
    }
    if bpp == 3 {
        vp8_yuv_to_rgb_planar_with_level(y_row, &u_up[..w], &v_up[..w], out_row, simd_level);
    } else {
        vp8_yuv_to_rgba_planar_with_level(
            y_row,
            &u_up[..w],
            &v_up[..w],
            alpha_row,
            out_row,
            simd_level,
        );
    }
}

#[allow(clippy::many_single_char_names)]
fn yuv420_to_packed(
    yuv: &Yuv420Frame,
    alpha: Option<&[u8]>,
    bpp: usize,
    fancy_upsampling: bool,
) -> Result<Vec<u8>> {
    validate_yuv_frame(yuv)?;
    let w = yuv.width as usize;
    let h = yuv.height as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);

    let pixel_count = w
        .checked_mul(h)
        .ok_or(WebpError::InvalidInput("image pixel count overflow"))?;
    if let Some(a) = alpha
        && a.len() < pixel_count
    {
        return Err(WebpError::InvalidInput(
            "alpha plane smaller than width * height",
        ));
    }

    let out_len = pixel_count
        .checked_mul(bpp)
        .ok_or(WebpError::InvalidInput("output buffer size overflow"))?;
    let mut out = vec![0u8; out_len];
    let mut u_up = vec![0u8; w];
    let mut v_up = vec![0u8; w];
    let simd_level = SimdLevel::detect();

    for y in 0..h {
        let y_row = &yuv.y[y * yuv.y_stride..y * yuv.y_stride + w];
        let cy = y >> 1;
        let cy_adj = if (y & 1) == 0 {
            cy.saturating_sub(1)
        } else {
            (cy + 1).min(uv_h - 1)
        };
        let u_cur = &yuv.u[cy * yuv.uv_stride..cy * yuv.uv_stride + uv_w];
        let u_near = &yuv.u[cy_adj * yuv.uv_stride..cy_adj * yuv.uv_stride + uv_w];
        let v_cur = &yuv.v[cy * yuv.uv_stride..cy * yuv.uv_stride + uv_w];
        let v_near = &yuv.v[cy_adj * yuv.uv_stride..cy_adj * yuv.uv_stride + uv_w];
        let a_row = alpha.map(|a| &a[y * w..(y + 1) * w]);
        upsample_and_yuv_to_packed_row(
            y_row,
            u_cur,
            u_near,
            v_cur,
            v_near,
            a_row,
            &mut u_up,
            &mut v_up,
            &mut out[y * w * bpp..(y + 1) * w * bpp],
            bpp,
            fancy_upsampling,
            simd_level,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_yuv420_scalar_and_i64_fallback_match() {
        let rgb: Vec<u8> = (0..17 * 15 * 3).map(|i| ((i * 37) & 0xFF) as u8).collect();
        let rgba: Vec<u8> = rgb
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 200])
            .collect();
        let y_avx = convert_to_yuv420_fast_with_level(
            &rgb,
            17,
            15,
            17 * 3,
            3,
            &YuvMatrix::WEBP,
            SimdLevel::Avx2,
        )
        .unwrap();
        let y_sc = convert_to_yuv420_fast_with_level(
            &rgb,
            17,
            15,
            17 * 3,
            3,
            &YuvMatrix::WEBP,
            SimdLevel::Scalar,
        )
        .unwrap();
        assert_eq!(y_avx, y_sc);
        let y_rgba = convert_to_yuv420_fast_with_level(
            &rgba,
            17,
            15,
            17 * 4,
            4,
            &YuvMatrix::WEBP,
            SimdLevel::Scalar,
        )
        .unwrap();
        let y_rgba_avx = convert_to_yuv420_fast_with_level(
            &rgba,
            17,
            15,
            17 * 4,
            4,
            &YuvMatrix::WEBP,
            SimdLevel::Avx2,
        )
        .unwrap();
        assert_eq!(y_avx, y_rgba_avx);
        assert_eq!(y_avx, y_rgba);
        let big = YuvMatrix {
            rgb_to_y: [2_000_000, 2_000_000, 2_000_000, 0],
            rgb_to_u: [16_839, -33_059, 6_420, 128 << 16],
            rgb_to_v: [28_800, -24_116, -4_684, 128 << 16],
            y_min: 0,
            y_max: 255,
            uv_min: 0,
            uv_max: 255,
        };
        let y_big3 = convert_to_yuv420_fast(&rgb, 17, 15, 17 * 3, 3, &big).unwrap();
        let y_big4 = convert_to_yuv420_fast(&rgba, 17, 15, 17 * 4, 4, &big).unwrap();
        assert_eq!(y_big3, y_big4);
    }
}
