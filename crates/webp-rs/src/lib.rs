// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust RIFF WebP codec (`VP8` lossy + `SharpYUV`, `VP8L` lossless, `ALPH`, `VP8X`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

pub mod bool_coder;
pub mod error;
pub mod riff;
pub mod sharpyuv;
pub mod vp8;
pub mod vp8l;

pub use error::{Result, WebpError};

use riff::{DemuxedWebp, ImagePayload, MuxOptions, demux_webp, mux_vp8, mux_vp8l};
use sharpyuv::{SharpYuvConfig, rgba_to_yuv420_sharp};
use vp8::{
    AlphaFilter, Vp8EncodeConfig, encode_alph, encode_vp8_rgb, encode_vp8_yuv, parse_vp8_header,
};
use vp8l::{Vp8lEncodeConfig, encode_vp8l_rgb, encode_vp8l_rgba, parse_vp8l_header};

/// Pixel byte layout for decoding and encoding WebP images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 3 bytes per pixel (`R, G, B`).
    Rgb,
    /// 4 bytes per pixel (`R, G, B, A`).
    Rgba,
}

/// Underlying WebP bitstream compression format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebpFormat {
    /// Lossy `VP8` (RFC 6386) with optional `ALPH` chunk.
    Lossy,
    /// Lossless `VP8L`.
    Lossless,
}

/// Metadata probed from a RIFF `WEBP` header without decoding pixel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebpInfo {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Whether the image carries an alpha channel (`ALPH` chunk or `VP8L` `alpha_is_used`).
    pub has_alpha: bool,
    /// Compression format (`Lossy` or `Lossless`).
    pub format: WebpFormat,
}

/// Decoded WebP image pixels and metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Decoded image width in pixels.
    pub width: u32,
    /// Decoded image height in pixels.
    pub height: u32,
    /// Source bitstream format (`Lossy` or `Lossless`).
    pub format: WebpFormat,
    /// Whether the source container/bitstream carried alpha transparency.
    pub has_alpha: bool,
    /// Output pixel format (`Rgb` or `Rgba`).
    pub pixel_format: PixelFormat,
    /// Packed pixel samples (`width * height * bytes_per_pixel`).
    pub pixels: Vec<u8>,
}

/// Options controlling WebP decoding behavior and safety limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Skip RFC 6386 loop filtering on lossy `VP8` streams (default `false`).
    pub bypass_loop_filter: bool,
    /// Use bilinear chroma upsampling instead of nearest-neighbor on lossy `VP8` (default `true`).
    pub fancy_upsampling: bool,
    /// Maximum allowed total pixels `width * height` before rejecting allocation (default `16_384 * 16_384`).
    pub max_pixels: u64,
    /// Maximum cumulative dynamic VP8L decode workspace budget in bytes (`None` uses pixel-scaled default).
    pub max_memory_bytes: Option<usize>,
    /// Maximum single dynamic allocation allowed during VP8L decode (`None` disables single-alloc limit).
    pub max_single_alloc_bytes: Option<usize>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            bypass_loop_filter: false,
            fancy_upsampling: true,
            max_pixels: 16_384 * 16_384,
            max_memory_bytes: None,
            max_single_alloc_bytes: None,
        }
    }
}

/// Options controlling WebP encoding behavior.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct EncodeOptions {
    /// Encode losslessly with `VP8L` (`true`) or lossily with `VP8` (`false`).
    pub lossless: bool,
    /// Lossy quality factor `0.0..=100.0` (default `75.0`).
    pub quality: f32,
    /// Lossless effort level `0..=9` (default `6`).
    pub level: u8,
    /// Preserve exact RGB values where `alpha == 0` in lossless `RGBA` (`TIFFTAG_WEBP_LOSSLESS_EXACT`).
    pub exact: bool,
    /// Use iterative perceptual `SharpYUV` RGB -> YUV420 conversion in lossy mode (default `false`).
    pub use_sharp_yuv: bool,
    /// Compress `ALPH` plane using `VP8L` in lossy RGBA mode (default `true`).
    pub alpha_compression: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            lossless: false,
            quality: 75.0,
            level: 6,
            exact: false,
            use_sharp_yuv: false,
            alpha_compression: true,
        }
    }
}

fn probe_demuxed(demuxed: &DemuxedWebp<'_>) -> Result<WebpInfo> {
    let vp8x_alpha = demuxed
        .vp8x
        .is_some_and(|vp8x| (vp8x.flags & riff::VP8X_FLAG_ALPHA) != 0);
    let (width, height, has_alpha, format) = match demuxed.payload {
        ImagePayload::Lossy { vp8, alph } => {
            let hdr = parse_vp8_header(vp8)?;
            if !hdr.show_frame {
                return Err(WebpError::InvalidBitstream(
                    "VP8 invisible frame (show_frame=0) not allowed in WebP",
                ));
            }
            (
                hdr.width,
                hdr.height,
                alph.is_some() || vp8x_alpha,
                WebpFormat::Lossy,
            )
        }
        ImagePayload::Lossless { vp8l } => {
            let hdr = parse_vp8l_header(vp8l)?;
            (
                hdr.width,
                hdr.height,
                hdr.has_alpha || vp8x_alpha,
                WebpFormat::Lossless,
            )
        }
    };
    if let Some(vp8x) = demuxed.vp8x
        && (vp8x.canvas_width != width || vp8x.canvas_height != height)
    {
        return Err(WebpError::InvalidContainer(
            "VP8X canvas dimensions do not match bitstream dimensions",
        ));
    }
    Ok(WebpInfo {
        width,
        height,
        has_alpha,
        format,
    })
}

/// Probe image dimensions, format, and alpha presence from a RIFF `WEBP` byte slice.
pub fn probe_info(data: &[u8]) -> Result<WebpInfo> {
    let demuxed = demux_webp(data)?;
    probe_demuxed(&demuxed)
}

/// Decode a RIFF `WEBP` byte stream using caller-provided [`DecodeOptions`].
pub fn decode_with_options(
    data: &[u8],
    target: PixelFormat,
    options: &DecodeOptions,
) -> Result<DecodedImage> {
    let demuxed = demux_webp(data)?;
    let info = probe_demuxed(&demuxed)?;
    let pixel_count = u64::from(info.width) * u64::from(info.height);
    if pixel_count > options.max_pixels {
        return Err(WebpError::AllocationLimitExceeded(
            "WebP image pixel count exceeds DecodeOptions::max_pixels",
        ));
    }
    match demuxed.payload {
        ImagePayload::Lossy { vp8, alph } => {
            let hdr = parse_vp8_header(vp8)?;
            let alpha_plane = match alph {
                Some(a) => {
                    let decoded = vp8::decode_alph_with_budget(
                        a,
                        hdr.width,
                        hdr.height,
                        options.max_memory_bytes,
                        options.max_single_alloc_bytes,
                    )?;
                    if target == PixelFormat::Rgba {
                        Some(decoded)
                    } else {
                        None
                    }
                }
                None => None,
            };
            let bpp = if target == PixelFormat::Rgba { 4 } else { 3 };
            let (width, height, pixels) = vp8::decode_vp8_to_packed(
                vp8,
                alpha_plane.as_deref(),
                bpp,
                options.bypass_loop_filter,
                options.fancy_upsampling,
            )?;
            Ok(DecodedImage {
                width,
                height,
                format: WebpFormat::Lossy,
                has_alpha: info.has_alpha,
                pixel_format: target,
                pixels,
            })
        }
        ImagePayload::Lossless { vp8l } => match target {
            PixelFormat::Rgb => {
                let (width, height, pixels) = vp8l::decode_vp8l_rgb_with_options(
                    vp8l,
                    options.max_pixels,
                    options.max_memory_bytes,
                    options.max_single_alloc_bytes,
                )?;
                Ok(DecodedImage {
                    width,
                    height,
                    format: WebpFormat::Lossless,
                    has_alpha: info.has_alpha,
                    pixel_format: PixelFormat::Rgb,
                    pixels,
                })
            }
            PixelFormat::Rgba => {
                let (width, height, has_alpha, pixels) = vp8l::decode_vp8l_rgba_with_options(
                    vp8l,
                    options.max_pixels,
                    options.max_memory_bytes,
                    options.max_single_alloc_bytes,
                )?;
                Ok(DecodedImage {
                    width,
                    height,
                    format: WebpFormat::Lossless,
                    has_alpha: has_alpha || info.has_alpha,
                    pixel_format: PixelFormat::Rgba,
                    pixels,
                })
            }
        },
    }
}

/// Decode a RIFF `WEBP` byte stream to packed `RGBA` (`(width, height, rgba_bytes)`).
pub fn decode_rgba(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let img = decode_with_options(data, PixelFormat::Rgba, &DecodeOptions::default())?;
    Ok((img.width, img.height, img.pixels))
}

/// Decode a RIFF `WEBP` byte stream to packed `RGB` (`(width, height, rgb_bytes)`).
pub fn decode_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let img = decode_with_options(data, PixelFormat::Rgb, &DecodeOptions::default())?;
    Ok((img.width, img.height, img.pixels))
}

fn clean_transparent_rgba(pixels: &[u8], w: usize, h: usize, stride: usize) -> (Vec<u8>, usize) {
    let dst_stride = w * 4;
    let mut out = Vec::with_capacity(h * dst_stride);
    for y in 0..h {
        let row = &pixels[y * stride..y * stride + dst_stride];
        out.extend_from_slice(row);
    }

    // Pass 1: inside mixed 2x2 chroma cells, fill alpha==0 RGB with average of visible neighbors.
    for by in (0..h).step_by(2) {
        let y_end = (by + 2).min(h);
        for bx in (0..w).step_by(2) {
            let x_end = (bx + 2).min(w);
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut vis = 0u32;
            let mut tot = 0u32;
            for y in by..y_end {
                for x in bx..x_end {
                    let i = (y * w + x) * 4;
                    tot += 1;
                    if out[i + 3] != 0 {
                        sr += u32::from(out[i]);
                        sg += u32::from(out[i + 1]);
                        sb += u32::from(out[i + 2]);
                        vis += 1;
                    }
                }
            }
            if vis > 0 && vis < tot {
                let ar = (sr / vis) as u8;
                let ag = (sg / vis) as u8;
                let ab = (sb / vis) as u8;
                for y in by..y_end {
                    for x in bx..x_end {
                        let i = (y * w + x) * 4;
                        if out[i + 3] == 0 {
                            out[i] = ar;
                            out[i + 1] = ag;
                            out[i + 2] = ab;
                        }
                    }
                }
            }
        }
    }

    // Pass 2: flatten remaining transparent areas per 16x16 macroblock so VP8 emits cheap skip/DC MBs.
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let mut prev_row = vec![[128u8; 3]; mb_w];
    for mb_y in 0..mb_h {
        let y0 = mb_y * 16;
        let y1 = (y0 + 16).min(h);
        let mut prev_left = if mb_y > 0 { prev_row[0] } else { [128u8; 3] };
        for (mb_x, prev_slot) in prev_row.iter_mut().enumerate() {
            let x0 = mb_x * 16;
            let x1 = (x0 + 16).min(w);
            let mut sr = 0u64;
            let mut sg = 0u64;
            let mut sb = 0u64;
            let mut vis = 0u64;
            let mut any_zero = false;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = (y * w + x) * 4;
                    if out[i + 3] != 0 {
                        sr += u64::from(out[i]);
                        sg += u64::from(out[i + 1]);
                        sb += u64::from(out[i + 2]);
                        vis += 1;
                    } else {
                        any_zero = true;
                    }
                }
            }
            let fill = if let Some(r_avg) = sr.checked_div(vis) {
                [r_avg as u8, (sg / vis) as u8, (sb / vis) as u8]
            } else if mb_x > 0 {
                prev_left
            } else {
                *prev_slot
            };
            prev_left = fill;
            *prev_slot = fill;
            if vis == 0 {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = (y * w + x) * 4;
                        out[i] = fill[0];
                        out[i + 1] = fill[1];
                        out[i + 2] = fill[2];
                    }
                }
            } else if any_zero {
                for by in (y0..y1).step_by(2) {
                    let y_end = (by + 2).min(y1);
                    for bx in (x0..x1).step_by(2) {
                        let x_end = (bx + 2).min(x1);
                        let mut cell_vis = false;
                        for y in by..y_end {
                            for x in bx..x_end {
                                if out[(y * w + x) * 4 + 3] != 0 {
                                    cell_vis = true;
                                }
                            }
                        }
                        if !cell_vis {
                            for y in by..y_end {
                                for x in bx..x_end {
                                    let i = (y * w + x) * 4;
                                    out[i] = fill[0];
                                    out[i + 1] = fill[1];
                                    out[i + 2] = fill[2];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (out, dst_stride)
}

/// Encode `RGB` or `RGBA` pixels into a RIFF `WEBP` container using [`EncodeOptions`].
pub fn encode_with_options(
    pixels: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    if !options.quality.is_finite() || !(0.0..=100.0).contains(&options.quality) {
        return Err(WebpError::InvalidInput("quality must be in 0.0..=100.0"));
    }
    if options.lossless {
        let cfg = Vp8lEncodeConfig {
            level: options.level.min(9),
            exact: options.exact,
        };
        let (vp8l, has_alpha) = match pixel_format {
            PixelFormat::Rgb => (encode_vp8l_rgb(pixels, width, height, stride, &cfg)?, false),
            PixelFormat::Rgba => {
                let bytes = encode_vp8l_rgba(pixels, width, height, stride, &cfg)?;
                let hdr = parse_vp8l_header(&bytes)?;
                (bytes, hdr.has_alpha)
            }
        };
        return mux_vp8l(&vp8l, width, height, has_alpha, &MuxOptions::default());
    }

    let vp8_cfg = Vp8EncodeConfig {
        quality: options.quality,
        use_sharp_yuv: options.use_sharp_yuv,
        use_loop_filter: true,
    };
    match pixel_format {
        PixelFormat::Rgb => {
            let vp8 = encode_vp8_rgb(pixels, width, height, stride, &vp8_cfg)?;
            mux_vp8(&vp8, None, width, height, &MuxOptions::default())
        }
        PixelFormat::Rgba => {
            let w = width as usize;
            let h = height as usize;
            if width == 0 || height == 0 || width > 16_383 || height > 16_383 {
                return Err(WebpError::InvalidInput(
                    "WebP dimensions must be in 1..=16383",
                ));
            }
            let min_stride = w
                .checked_mul(4)
                .ok_or(WebpError::InvalidInput("RGBA stride overflow"))?;
            let required_len = (h - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(min_stride))
                .ok_or(WebpError::InvalidInput("RGBA buffer length overflow"))?;
            if stride < min_stride || pixels.len() < required_len {
                return Err(WebpError::InvalidInput(
                    "invalid RGBA stride or buffer length",
                ));
            }
            let mut alpha = Vec::with_capacity(w * h);
            let mut all_opaque = 0xFFu8;
            let mut any_zero_alpha = false;
            for y in 0..h {
                let row = &pixels[y * stride..y * stride + min_stride];
                for px in row.chunks_exact(4) {
                    let a = px[3];
                    all_opaque &= a;
                    if a == 0 {
                        any_zero_alpha = true;
                    }
                    alpha.push(a);
                }
            }
            let has_alpha = all_opaque != 0xFF;
            let cleaned_storage;
            let (yuv_pixels, yuv_stride) = if any_zero_alpha {
                let (buf, st) = clean_transparent_rgba(pixels, w, h, stride);
                cleaned_storage = buf;
                (cleaned_storage.as_slice(), st)
            } else {
                (pixels, stride)
            };
            let yuv = if options.use_sharp_yuv {
                rgba_to_yuv420_sharp(
                    yuv_pixels,
                    width,
                    height,
                    yuv_stride,
                    &SharpYuvConfig::default(),
                )?
            } else {
                sharpyuv::rgba_to_yuv420_fast(yuv_pixels, width, height, yuv_stride)?
            };
            let vp8 = encode_vp8_yuv(&yuv, &vp8_cfg)?;
            let alph = if has_alpha {
                let alph_filter = if options.alpha_compression {
                    AlphaFilter::None
                } else {
                    AlphaFilter::Gradient
                };
                Some(encode_alph(
                    &alpha,
                    width,
                    height,
                    alph_filter,
                    options.alpha_compression,
                )?)
            } else {
                None
            };
            mux_vp8(&vp8, alph.as_deref(), width, height, &MuxOptions::default())
        }
    }
}

/// Encode tightly packed `RGB` pixels (`width * height * 3`) into lossy RIFF `WEBP`.
pub fn encode_lossy_rgb(rgb: &[u8], width: u32, height: u32, quality: f32) -> Result<Vec<u8>> {
    let stride = (width as usize)
        .checked_mul(3)
        .ok_or(WebpError::InvalidInput("stride overflow"))?;
    encode_with_options(
        rgb,
        width,
        height,
        stride,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: false,
            quality,
            ..EncodeOptions::default()
        },
    )
}

/// Encode tightly packed `RGBA` pixels (`width * height * 4`) into lossy RIFF `WEBP` (with `ALPH` if needed).
pub fn encode_lossy_rgba(rgba: &[u8], width: u32, height: u32, quality: f32) -> Result<Vec<u8>> {
    let stride = (width as usize)
        .checked_mul(4)
        .ok_or(WebpError::InvalidInput("stride overflow"))?;
    encode_with_options(
        rgba,
        width,
        height,
        stride,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: false,
            quality,
            ..EncodeOptions::default()
        },
    )
}

/// Encode tightly packed `RGB` pixels (`width * height * 3`) into lossless `VP8L` RIFF `WEBP`.
pub fn encode_lossless_rgb(rgb: &[u8], width: u32, height: u32, level: u8) -> Result<Vec<u8>> {
    let stride = (width as usize)
        .checked_mul(3)
        .ok_or(WebpError::InvalidInput("stride overflow"))?;
    encode_with_options(
        rgb,
        width,
        height,
        stride,
        PixelFormat::Rgb,
        &EncodeOptions {
            lossless: true,
            level,
            ..EncodeOptions::default()
        },
    )
}

/// Encode tightly packed `RGBA` pixels (`width * height * 4`) into lossless `VP8L` RIFF `WEBP`.
///
/// When `exact` is `true`, RGB values on pixels with `alpha == 0` are preserved verbatim
/// (matching `TIFFTAG_WEBP_LOSSLESS_EXACT = 1`).
pub fn encode_lossless_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    level: u8,
    exact: bool,
) -> Result<Vec<u8>> {
    let stride = (width as usize)
        .checked_mul(4)
        .ok_or(WebpError::InvalidInput("stride overflow"))?;
    encode_with_options(
        rgba,
        width,
        height,
        stride,
        PixelFormat::Rgba,
        &EncodeOptions {
            lossless: true,
            level,
            exact,
            ..EncodeOptions::default()
        },
    )
}
