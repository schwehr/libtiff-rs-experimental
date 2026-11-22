// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Lossy `VP8` (RFC 6386) keyframe encoder & decoder and `ALPH` alpha plane codec.

use crate::bool_coder::{VP8_PROB_COST, Vp8BitReader, Vp8BitWriter, bit_cost};
use crate::error::{Result, WebpError};
use crate::sharpyuv::{
    SharpYuvConfig, Yuv420Frame, rgb_to_yuv420_fast, rgb_to_yuv420_sharp,
    upsample_and_yuv_to_packed_row, validate_yuv_frame,
};
use crate::vp8l::{Vp8lEncodeConfig, decode_vp8l_alpha, encode_vp8l_raw};
use tiff_simd::SimdLevel;
use tiff_simd::webp_simd::{
    vp8_fdct4x4, vp8_idct4x4_add_with_level, vp8_lpf_mbh_with_level, vp8_lpf_mbv_with_level,
    vp8_lpf_simple_h_with_level, vp8_lpf_simple_v_with_level, vp8_lpf_subh_with_level,
    vp8_lpf_subv_with_level, vp8_sse4x4, vp8_sse16x16,
};

// ---------------------------------------------------------------------------
// ALPH chunk (WebP Container Spec §4)
// ---------------------------------------------------------------------------

/// Predictive filter applied to the `ALPH` alpha plane before raw or `VP8L` storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AlphaFilter {
    /// No predictive filtering (`0`).
    None = 0,
    /// Left-neighbor horizontal differencing (`1`).
    Horizontal = 1,
    /// Top-neighbor vertical differencing (`2`).
    Vertical = 2,
    /// Clamped Paeth-like gradient predictor `clamp(left + top - top_left)` (`3`).
    Gradient = 3,
}

fn unfilter_alpha(filtered: &mut [u8], width: usize, height: usize, filter: AlphaFilter) {
    debug_assert!(width > 0 && height > 0);
    match filter {
        AlphaFilter::None => {}
        AlphaFilter::Horizontal => {
            let mut acc = filtered[0];
            for px in &mut filtered[1..width] {
                acc = acc.wrapping_add(*px);
                *px = acc;
            }
            for y in 1..height {
                let row = y * width;
                let (top, bot) = filtered.split_at_mut(row);
                let prev = &top[row - width..];
                let cur = &mut bot[..width];
                let mut acc = cur[0].wrapping_add(prev[0]);
                cur[0] = acc;
                for px in &mut cur[1..] {
                    acc = acc.wrapping_add(*px);
                    *px = acc;
                }
            }
        }
        AlphaFilter::Vertical => {
            let mut acc = filtered[0];
            for px in &mut filtered[1..width] {
                acc = acc.wrapping_add(*px);
                *px = acc;
            }
            for y in 1..height {
                let row = y * width;
                let (top, bot) = filtered.split_at_mut(row);
                let prev = &top[row - width..];
                for (b, &t) in bot[..width].iter_mut().zip(prev) {
                    *b = b.wrapping_add(t);
                }
            }
        }
        AlphaFilter::Gradient => {
            let mut acc = filtered[0];
            for px in &mut filtered[1..width] {
                acc = acc.wrapping_add(*px);
                *px = acc;
            }
            for y in 1..height {
                let row = y * width;
                let (top, bot) = filtered.split_at_mut(row);
                let prev = &top[row - width..];
                let cur = &mut bot[..width];
                let mut left = cur[0].wrapping_add(prev[0]);
                cur[0] = left;
                let mut tl = prev[0];
                for x in 1..width {
                    let t = prev[x];
                    let pred = (i32::from(left) + i32::from(t) - i32::from(tl)).clamp(0, 255) as u8;
                    left = cur[x].wrapping_add(pred);
                    cur[x] = left;
                    tl = t;
                }
            }
        }
    }
}

fn filter_alpha(alpha: &[u8], width: usize, height: usize, filter: AlphaFilter) -> Vec<u8> {
    debug_assert!(width > 0 && height > 0);
    let mut out = alpha.to_vec();
    match filter {
        AlphaFilter::None => {}
        AlphaFilter::Horizontal => {
            for y in 0..height {
                let row = y * width;
                if y > 0 {
                    out[row] = alpha[row].wrapping_sub(alpha[row - width]);
                }
                for x in 1..width {
                    out[row + x] = alpha[row + x].wrapping_sub(alpha[row + x - 1]);
                }
            }
        }
        AlphaFilter::Vertical => {
            for x in 1..width {
                out[x] = alpha[x].wrapping_sub(alpha[x - 1]);
            }
            for y in 1..height {
                let row = y * width;
                for x in 0..width {
                    out[row + x] = alpha[row + x].wrapping_sub(alpha[row - width + x]);
                }
            }
        }
        AlphaFilter::Gradient => {
            for x in 1..width {
                out[x] = alpha[x].wrapping_sub(alpha[x - 1]);
            }
            for y in 1..height {
                let row = y * width;
                let prev = row - width;
                out[row] = alpha[row].wrapping_sub(alpha[prev]);
                for x in 1..width {
                    let a = i32::from(alpha[row + x - 1]);
                    let b = i32::from(alpha[prev + x]);
                    let c = i32::from(alpha[prev + x - 1]);
                    let pred = (a + b - c).clamp(0, 255) as u8;
                    out[row + x] = alpha[row + x].wrapping_sub(pred);
                }
            }
        }
    }
    out
}

/// Decode an `ALPH` chunk payload into `width * height` 8-bit alpha samples.
pub fn decode_alph(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Err(WebpError::InvalidContainer("empty ALPH chunk"));
    }
    if width == 0 || height == 0 {
        return Err(WebpError::InvalidInput("invalid ALPH dimensions"));
    }
    let header = data[0];
    let reserved = (header >> 6) & 0x03;
    let preprocessing = (header >> 4) & 0x03;
    let filter_code = (header >> 2) & 0x03;
    let compression = header & 0x03;

    if reserved != 0 {
        return Err(WebpError::InvalidContainer("ALPH reserved bits must be 0"));
    }
    if preprocessing > 1 {
        return Err(WebpError::InvalidContainer(
            "ALPH unsupported preprocessing value",
        ));
    }
    let filter = match filter_code {
        0 => AlphaFilter::None,
        1 => AlphaFilter::Horizontal,
        2 => AlphaFilter::Vertical,
        3 => AlphaFilter::Gradient,
        _ => unreachable!(),
    };

    let w = width as usize;
    let h = height as usize;
    let expected_len = w.checked_mul(h).ok_or(WebpError::AllocationLimitExceeded(
        "ALPH plane size overflow",
    ))?;

    let mut alpha = match compression {
        0 => {
            let raw = &data[1..];
            if raw.len() != expected_len {
                return Err(WebpError::InvalidContainer(
                    "uncompressed ALPH length mismatch",
                ));
            }
            raw.to_vec()
        }
        1 => decode_vp8l_alpha(&data[1..], width, height)?,
        _ => {
            return Err(WebpError::InvalidContainer(
                "unsupported ALPH compression method",
            ));
        }
    };

    unfilter_alpha(&mut alpha, w, h, filter);
    Ok(alpha)
}

/// Encode an `width * height` 8-bit alpha plane into an `ALPH` chunk payload.
pub fn encode_alph(
    alpha: &[u8],
    width: u32,
    height: u32,
    filter: AlphaFilter,
    use_vp8l: bool,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 16_383 || height > 16_383 {
        return Err(WebpError::InvalidInput("invalid ALPH dimensions"));
    }
    let w = width as usize;
    let h = height as usize;
    if alpha.len() != w * h {
        return Err(WebpError::InvalidInput("ALPH buffer length mismatch"));
    }
    let filtered = filter_alpha(alpha, w, h, filter);

    if use_vp8l {
        let argb: Vec<u32> = filtered
            .iter()
            .map(|&a| 0xFF00_0000 | (u32::from(a) << 8))
            .collect();
        let vp8l = encode_vp8l_raw(
            &argb,
            width,
            height,
            Vp8lEncodeConfig {
                level: 5,
                exact: true,
            },
        );
        if vp8l.len() < filtered.len() {
            let mut out = Vec::with_capacity(1 + vp8l.len());
            out.push(((filter as u8) << 2) | 1);
            out.extend_from_slice(&vp8l);
            return Ok(out);
        }
    }

    let mut out = Vec::with_capacity(1 + filtered.len());
    out.push((filter as u8) << 2);
    out.extend_from_slice(&filtered);
    Ok(out)
}

// ---------------------------------------------------------------------------
// RFC 6386 Normative Tables & Trees
// ---------------------------------------------------------------------------

const DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

const KF_YMODE_PROBS: [u8; 4] = [145, 156, 163, 128];
const KF_UV_MODE_PROBS: [u8; 3] = [142, 114, 183];

// Tree indices: leaf 0 at root `0`; other leaves are `-sym`.
const SEGMENT_TREE: [i8; 6] = [2, 4, 0, -1, -2, -3];
const KF_YMODE_TREE: [i8; 8] = [-4, 2, 4, 6, 0, -1, -2, -3];
const UV_MODE_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];
const BMODE_TREE: [i8; 18] = [
    0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -4, -5, -6, 14, -7, 16, -8, -9,
];

const CAT1_PROBS: [u8; 1] = [159];
const CAT2_PROBS: [u8; 2] = [165, 145];
const CAT3_PROBS: [u8; 3] = [173, 148, 140];
const CAT4_PROBS: [u8; 4] = [176, 155, 140, 135];
const CAT5_PROBS: [u8; 5] = [180, 157, 141, 134, 130];
const CAT6_PROBS: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

#[rustfmt::skip]
const COEFF_UPDATE_PROBS: [u8; 1056] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255, 223, 241, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 249, 253, 253, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255, 234, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255, 239, 253,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251,
    255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 254, 253, 255, 254, 255, 255, 255, 255, 255,
    255, 250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 217, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255, 234, 250,
    241, 250, 253, 255, 253, 254, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 238,
    253, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 248, 254, 255, 255, 255,
    255, 255, 255, 255, 255, 249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 247, 254, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 253, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255, 234, 251, 244, 254, 255,
    255, 255, 255, 255, 255, 255, 251, 251, 243, 253, 254, 255, 254, 255, 255, 255,
    255, 255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 236, 253, 254, 255,
    255, 255, 255, 255, 255, 255, 255, 251, 253, 253, 254, 254, 255, 255, 255, 255,
    255, 255, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 248, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255, 248, 254,
    249, 253, 255, 255, 255, 255, 255, 255, 255, 255, 253, 253, 255, 255, 255, 255,
    255, 255, 255, 255, 246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255, 252,
    254, 251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 254, 252, 255, 255, 255,
    255, 255, 255, 255, 255, 248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 251, 254, 255, 255,
    255, 255, 255, 255, 255, 255, 245, 251, 254, 255, 255, 255, 255, 255, 255, 255,
    255, 253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 251, 253, 255,
    255, 255, 255, 255, 255, 255, 255, 252, 253, 254, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 252, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 249, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    253, 255, 255, 255, 255, 255, 255, 255, 255, 250, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

#[rustfmt::skip]
const KF_BMODE_PROBS: [u8; 900] = [
    231, 120, 48, 89, 115, 113, 120, 152, 112, 152, 179, 64, 126, 170, 118, 46,
    70, 95, 175, 69, 143, 80, 85, 82, 72, 155, 103, 56, 58, 10, 171, 218,
    189, 17, 13, 152, 114, 26, 17, 163, 44, 195, 21, 10, 173, 121, 24, 80,
    195, 26, 62, 44, 64, 85, 144, 71, 10, 38, 171, 213, 144, 34, 26, 170,
    46, 55, 19, 136, 160, 33, 206, 71, 63, 20, 8, 114, 114, 208, 12, 9,
    226, 81, 40, 11, 96, 182, 84, 29, 16, 36, 134, 183, 89, 137, 98, 101,
    106, 165, 148, 72, 187, 100, 130, 157, 111, 32, 75, 80, 66, 102, 167, 99,
    74, 62, 40, 234, 128, 41, 53, 9, 178, 241, 141, 26, 8, 107, 74, 43,
    26, 146, 73, 166, 49, 23, 157, 65, 38, 105, 160, 51, 52, 31, 115, 128,
    104, 79, 12, 27, 217, 255, 87, 17, 7, 87, 68, 71, 44, 114, 51, 15,
    186, 23, 47, 41, 14, 110, 182, 183, 21, 17, 194, 66, 45, 25, 102, 197,
    189, 23, 18, 22, 88, 88, 147, 150, 42, 46, 45, 196, 205, 43, 97, 183,
    117, 85, 38, 35, 179, 61, 39, 53, 200, 87, 26, 21, 43, 232, 171, 56,
    34, 51, 104, 114, 102, 29, 93, 77, 39, 28, 85, 171, 58, 165, 90, 98,
    64, 34, 22, 116, 206, 23, 34, 43, 166, 73, 107, 54, 32, 26, 51, 1,
    81, 43, 31, 68, 25, 106, 22, 64, 171, 36, 225, 114, 34, 19, 21, 102,
    132, 188, 16, 76, 124, 62, 18, 78, 95, 85, 57, 50, 48, 51, 193, 101,
    35, 159, 215, 111, 89, 46, 111, 60, 148, 31, 172, 219, 228, 21, 18, 111,
    112, 113, 77, 85, 179, 255, 38, 120, 114, 40, 42, 1, 196, 245, 209, 10,
    25, 109, 88, 43, 29, 140, 166, 213, 37, 43, 154, 61, 63, 30, 155, 67,
    45, 68, 1, 209, 100, 80, 8, 43, 154, 1, 51, 26, 71, 142, 78, 78,
    16, 255, 128, 34, 197, 171, 41, 40, 5, 102, 211, 183, 4, 1, 221, 51,
    50, 17, 168, 209, 192, 23, 25, 82, 138, 31, 36, 171, 27, 166, 38, 44,
    229, 67, 87, 58, 169, 82, 115, 26, 59, 179, 63, 59, 90, 180, 59, 166,
    93, 73, 154, 40, 40, 21, 116, 143, 209, 34, 39, 175, 47, 15, 16, 183,
    34, 223, 49, 45, 183, 46, 17, 33, 183, 6, 98, 15, 32, 183, 57, 46,
    22, 24, 128, 1, 54, 17, 37, 65, 32, 73, 115, 28, 128, 23, 128, 205,
    40, 3, 9, 115, 51, 192, 18, 6, 223, 87, 37, 9, 115, 59, 77, 64,
    21, 47, 104, 55, 44, 218, 9, 54, 53, 130, 226, 64, 90, 70, 205, 40,
    41, 23, 26, 57, 54, 57, 112, 184, 5, 41, 38, 166, 213, 30, 34, 26,
    133, 152, 116, 10, 32, 134, 39, 19, 53, 221, 26, 114, 32, 73, 255, 31,
    9, 65, 234, 2, 15, 1, 118, 73, 75, 32, 12, 51, 192, 255, 160, 43,
    51, 88, 31, 35, 67, 102, 85, 55, 186, 85, 56, 21, 23, 111, 59, 205,
    45, 37, 192, 55, 38, 70, 124, 73, 102, 1, 34, 98, 125, 98, 42, 88,
    104, 85, 117, 175, 82, 95, 84, 53, 89, 128, 100, 113, 101, 45, 75, 79,
    123, 47, 51, 128, 81, 171, 1, 57, 17, 5, 71, 102, 57, 53, 41, 49,
    38, 33, 13, 121, 57, 73, 26, 1, 85, 41, 10, 67, 138, 77, 110, 90,
    47, 114, 115, 21, 2, 10, 102, 255, 166, 23, 6, 101, 29, 16, 10, 85,
    128, 101, 196, 26, 57, 18, 10, 102, 102, 213, 34, 20, 43, 117, 20, 15,
    36, 163, 128, 68, 1, 26, 102, 61, 71, 37, 34, 53, 31, 243, 192, 69,
    60, 71, 38, 73, 119, 28, 222, 37, 68, 45, 128, 34, 1, 47, 11, 245,
    171, 62, 17, 19, 70, 146, 85, 55, 62, 70, 37, 43, 37, 154, 100, 163,
    85, 160, 1, 63, 9, 92, 136, 28, 64, 32, 201, 85, 75, 15, 9, 9,
    64, 255, 184, 119, 16, 86, 6, 28, 5, 64, 255, 25, 248, 1, 56, 8,
    17, 132, 137, 255, 55, 116, 128, 58, 15, 20, 82, 135, 57, 26, 121, 40,
    164, 50, 31, 137, 154, 133, 25, 35, 218, 51, 103, 44, 131, 131, 123, 31,
    6, 158, 86, 40, 64, 135, 148, 224, 45, 183, 128, 22, 26, 17, 131, 240,
    154, 14, 1, 209, 45, 16, 21, 91, 64, 222, 7, 1, 197, 56, 21, 39,
    155, 60, 138, 23, 102, 213, 83, 12, 13, 54, 192, 255, 68, 47, 28, 85,
    26, 85, 85, 128, 128, 32, 146, 171, 18, 11, 7, 63, 144, 171, 4, 4,
    246, 35, 27, 10, 146, 174, 171, 12, 26, 128, 190, 80, 35, 99, 180, 80,
    126, 54, 45, 85, 126, 47, 87, 176, 51, 41, 20, 32, 101, 75, 128, 139,
    118, 146, 116, 128, 85, 56, 41, 15, 176, 236, 85, 37, 9, 62, 71, 30,
    17, 119, 118, 255, 17, 18, 138, 101, 38, 60, 138, 55, 70, 43, 26, 142,
    146, 36, 19, 30, 171, 255, 97, 27, 20, 138, 45, 61, 62, 219, 1, 81,
    188, 64, 32, 41, 20, 117, 151, 142, 20, 21, 163, 112, 19, 12, 61, 195,
    128, 48, 4, 24,
];

#[rustfmt::skip]
const DEFAULT_COEFF_PROBS: [u8; 1056] = [
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128, 189, 129, 242, 255,
    227, 213, 255, 219, 128, 128, 128, 106, 126, 227, 252, 214, 209, 255, 255, 128,
    128, 128, 1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128, 181, 133, 238,
    254, 221, 234, 255, 154, 128, 128, 128, 78, 134, 202, 247, 198, 180, 255, 219,
    128, 128, 128, 1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128, 184, 150,
    247, 255, 236, 224, 128, 128, 128, 128, 128, 77, 110, 216, 255, 236, 230, 128,
    128, 128, 128, 128, 1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128, 170,
    139, 241, 252, 236, 209, 255, 255, 128, 128, 128, 37, 116, 196, 243, 228, 255,
    255, 255, 128, 128, 128, 1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128,
    207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128, 102, 103, 231, 255, 211,
    171, 128, 128, 128, 128, 128, 1, 152, 252, 255, 240, 255, 128, 128, 128, 128,
    128, 177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128, 80, 129, 211, 255,
    194, 224, 128, 128, 128, 128, 128, 1, 1, 255, 128, 128, 128, 128, 128, 128,
    128, 128, 246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 255, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 198, 35, 237, 223, 193, 187, 162, 160,
    145, 155, 62, 131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1, 68, 47,
    146, 208, 149, 167, 221, 162, 255, 223, 128, 1, 149, 241, 255, 221, 224, 255,
    255, 128, 128, 128, 184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128, 81,
    99, 181, 242, 176, 190, 249, 202, 255, 255, 128, 1, 129, 232, 253, 214, 197,
    242, 196, 255, 255, 128, 99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128,
    23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128, 1, 200, 246, 255, 234,
    255, 128, 128, 128, 128, 128, 109, 178, 241, 255, 231, 245, 255, 255, 128, 128,
    128, 44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128, 1, 132, 239, 251,
    219, 209, 255, 165, 128, 128, 128, 94, 136, 225, 251, 218, 190, 255, 255, 128,
    128, 128, 22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128, 1, 182, 249,
    255, 232, 235, 128, 128, 128, 128, 128, 124, 143, 241, 255, 227, 234, 128, 128,
    128, 128, 128, 35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128, 1, 157,
    247, 255, 236, 231, 255, 255, 128, 128, 128, 121, 141, 235, 255, 225, 227, 255,
    255, 128, 128, 128, 45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128, 1,
    1, 251, 255, 213, 255, 128, 128, 128, 128, 128, 203, 1, 248, 255, 255, 128,
    128, 128, 128, 128, 128, 137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128,
    253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128, 175, 13, 224, 243, 193,
    185, 249, 198, 255, 255, 128, 73, 17, 171, 221, 161, 179, 236, 167, 255, 234,
    128, 1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128, 239, 90, 244, 250,
    211, 209, 255, 255, 128, 128, 128, 155, 77, 195, 248, 188, 195, 255, 255, 128,
    128, 128, 1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128, 201, 51, 219,
    255, 196, 186, 128, 128, 128, 128, 128, 69, 46, 190, 239, 201, 218, 255, 228,
    128, 128, 128, 1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128, 223, 165,
    249, 255, 213, 255, 128, 128, 128, 128, 128, 141, 124, 248, 255, 255, 128, 128,
    128, 128, 128, 128, 1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128, 190,
    36, 230, 255, 236, 255, 128, 128, 128, 128, 128, 149, 1, 255, 128, 128, 128,
    128, 128, 128, 128, 128, 1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128,
    247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128, 240, 128, 255, 128, 128,
    128, 128, 128, 128, 128, 128, 1, 134, 252, 255, 255, 128, 128, 128, 128, 128,
    128, 213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128, 55, 93, 255, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    128, 128, 128, 128, 128, 128, 128, 128, 202, 24, 213, 235, 186, 191, 220, 160,
    240, 175, 255, 126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128, 61, 46,
    138, 219, 151, 178, 240, 170, 255, 216, 128, 1, 112, 230, 250, 199, 191, 247,
    159, 255, 255, 128, 166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128, 39,
    77, 162, 232, 172, 180, 245, 178, 255, 255, 128, 1, 52, 220, 246, 198, 199,
    249, 220, 255, 255, 128, 124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128,
    24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128, 1, 182, 225, 249, 219,
    240, 255, 224, 128, 128, 128, 149, 150, 226, 252, 216, 205, 255, 171, 128, 128,
    128, 28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128, 1, 81, 230, 252,
    204, 203, 255, 192, 128, 128, 128, 123, 102, 209, 247, 188, 196, 255, 233, 128,
    128, 128, 20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128, 1, 222, 248,
    255, 216, 213, 128, 128, 128, 128, 128, 168, 175, 246, 252, 235, 205, 255, 255,
    128, 128, 128, 47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128, 1, 121,
    236, 253, 212, 214, 255, 255, 128, 128, 128, 141, 84, 213, 252, 201, 202, 255,
    219, 128, 128, 128, 42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128, 1,
    1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 244, 1, 255, 128, 128, 128,
    128, 128, 128, 128, 128, 238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128,
];

const KF_BMODE_COSTS: [[u16; 10]; 100] = {
    let mut all = [[0u16; 10]; 100];
    let mut ctx = 0usize;
    while ctx < 100 {
        let off = ctx * 9;
        let mut nodes = [0usize; 10];
        let mut accs = [0u16; 10];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = nodes[sp];
            let acc = accs[sp];
            let p = KF_BMODE_PROBS[off + (node >> 1)] as usize;
            let c0 = acc + VP8_PROB_COST[p];
            let n0 = BMODE_TREE[node];
            if n0 <= 0 {
                all[ctx][(-n0) as usize] = c0;
            } else {
                nodes[sp] = n0 as usize;
                accs[sp] = c0;
                sp += 1;
            }
            let c1 = acc + VP8_PROB_COST[255 - p];
            let n1 = BMODE_TREE[node + 1];
            if n1 <= 0 {
                all[ctx][(-n1) as usize] = c1;
            } else {
                nodes[sp] = n1 as usize;
                accs[sp] = c1;
                sp += 1;
            }
        }
        ctx += 1;
    }
    all
};

#[inline]
const fn coeff_prob_idx(plane: usize, band: usize, ctx: usize, p: usize) -> usize {
    ((plane * 8 + band) * 3 + ctx) * 11 + p
}

#[inline]
const fn bmode_prob_idx(above: usize, left: usize, p: usize) -> usize {
    (above * 10 + left) * 9 + p
}

/// Basic metadata parsed from a lossy `VP8` bitstream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8HeaderInfo {
    /// Image width in pixels (`1..=16_383`).
    pub width: u32,
    /// Image height in pixels (`1..=16_383`).
    pub height: u32,
    /// Bitstream reconstruction/filter profile (`0..=3`).
    pub version: u8,
    /// Whether `show_frame` flag is set (`true` for standard still images).
    pub show_frame: bool,
}

/// Configuration for `VP8` lossy encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vp8EncodeConfig {
    /// Lossy quality factor `0.0..=100.0` (higher = higher fidelity, larger file; default `75.0`).
    pub quality: f32,
    /// Use iterative perceptual `SharpYUV` RGB -> YUV420 conversion (default `false`).
    pub use_sharp_yuv: bool,
    /// Enable RFC 6386 in-loop deblocking filter metadata (default `true`).
    pub use_loop_filter: bool,
}

impl Default for Vp8EncodeConfig {
    fn default() -> Self {
        Self {
            quality: 75.0,
            use_sharp_yuv: false,
            use_loop_filter: true,
        }
    }
}

/// Parse the 10-byte uncompressed `VP8` keyframe header.
pub fn parse_vp8_header(data: &[u8]) -> Result<Vp8HeaderInfo> {
    if data.len() < 10 {
        return Err(WebpError::InvalidBitstream(
            "VP8 frame header shorter than 10 bytes",
        ));
    }
    let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
    let is_inter = (tag & 1) != 0;
    if is_inter {
        return Err(WebpError::UnsupportedFeature(
            "VP8 interframes are not supported",
        ));
    }
    let version = ((tag >> 1) & 7) as u8;
    if version > 3 {
        return Err(WebpError::InvalidBitstream("invalid VP8 frame version"));
    }
    let show_frame = ((tag >> 4) & 1) != 0;
    let first_part_len = (tag >> 5) as usize;

    if data[3] != 0x9D || data[4] != 0x01 || data[5] != 0x2A {
        return Err(WebpError::InvalidBitstream(
            "invalid VP8 keyframe start code",
        ));
    }
    let raw_w = u16::from_le_bytes([data[6], data[7]]);
    let raw_h = u16::from_le_bytes([data[8], data[9]]);
    let width = u32::from(raw_w & 0x3FFF);
    let height = u32::from(raw_h & 0x3FFF);
    if width == 0 || height == 0 {
        return Err(WebpError::InvalidBitstream("zero VP8 frame dimensions"));
    }
    if 10 + first_part_len > data.len() {
        return Err(WebpError::InvalidBitstream(
            "VP8 first partition extends past chunk end",
        ));
    }
    Ok(Vp8HeaderInfo {
        width,
        height,
        version,
        show_frame,
    })
}

// ---------------------------------------------------------------------------
// Transforms & Intra Prediction
// ---------------------------------------------------------------------------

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

fn iwht4x4(input: &[i16; 16], out: &mut [i16; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let i0 = i32::from(input[i]);
        let i1 = i32::from(input[4 + i]);
        let i2 = i32::from(input[8 + i]);
        let i3 = i32::from(input[12 + i]);
        let a1 = i0 + i3;
        let b1 = i1 + i2;
        let c1 = i1 - i2;
        let d1 = i0 - i3;
        tmp[i] = a1 + b1;
        tmp[4 + i] = c1 + d1;
        tmp[8 + i] = a1 - b1;
        tmp[12 + i] = d1 - c1;
    }
    for i in 0..4 {
        let row = &tmp[i * 4..i * 4 + 4];
        let a1 = row[0] + row[3];
        let b1 = row[1] + row[2];
        let c1 = row[1] - row[2];
        let d1 = row[0] - row[3];
        out[i * 4] = ((a1 + b1 + 3) >> 3) as i16;
        out[i * 4 + 1] = ((c1 + d1 + 3) >> 3) as i16;
        out[i * 4 + 2] = ((a1 - b1 + 3) >> 3) as i16;
        out[i * 4 + 3] = ((d1 - c1 + 3) >> 3) as i16;
    }
}

fn fwht4x4(input: &[i32; 16], out: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let r = &input[i * 4..i * 4 + 4];
        let a1 = r[0] + r[3];
        let b1 = r[1] + r[2];
        let c1 = r[1] - r[2];
        let d1 = r[0] - r[3];
        tmp[i * 4] = a1 + b1;
        tmp[i * 4 + 1] = c1 + d1;
        tmp[i * 4 + 2] = a1 - b1;
        tmp[i * 4 + 3] = d1 - c1;
    }
    for i in 0..4 {
        let a1 = tmp[i] + tmp[12 + i];
        let b1 = tmp[4 + i] + tmp[8 + i];
        let c1 = tmp[4 + i] - tmp[8 + i];
        let d1 = tmp[i] - tmp[12 + i];
        out[i] = (a1 + b1 + i32::from(a1 + b1 >= 0)) >> 1;
        out[4 + i] = (c1 + d1 + i32::from(c1 + d1 >= 0)) >> 1;
        out[8 + i] = (a1 - b1 + i32::from(a1 - b1 >= 0)) >> 1;
        out[12 + i] = (d1 - c1 + i32::from(d1 - c1 >= 0)) >> 1;
    }
}

#[inline]
fn add_dc4x4(dc_q: i16, dst: &mut [u8], stride: usize) {
    let dc = (i32::from(dc_q) + 4) >> 3;
    let mut off = 0usize;
    for _ in 0..4 {
        let r = &mut dst[off..off + 4];
        r[0] = clamp_u8(i32::from(r[0]) + dc);
        r[1] = clamp_u8(i32::from(r[1]) + dc);
        r[2] = clamp_u8(i32::from(r[2]) + dc);
        r[3] = clamp_u8(i32::from(r[3]) + dc);
        off += stride;
    }
}

#[cold]
#[inline(never)]
fn idct4x4_add_wrap16(coeffs: &[i16; 16], dst: &mut [u8], stride: usize) {
    const COSPI8SQRT2MINUS1: i64 = 20091;
    const SINPI8SQRT2: i64 = 35468;
    // Match `libwebp` SSE2 `Transform_SSE2` 16-bit two-pass wrap semantics for
    // out-of-range AC/DC residuals so Pass 1 intermediates wrap identically.
    let mut tmp = [0i16; 16];
    for i in 0..4 {
        let c0 = i64::from(coeffs[i]);
        let c1 = i64::from(coeffs[4 + i]);
        let c2 = i64::from(coeffs[8 + i]);
        let c3 = i64::from(coeffs[12 + i]);
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let t1 = (c1 * SINPI8SQRT2) >> 16;
        let t2 = c3 + ((c3 * COSPI8SQRT2MINUS1) >> 16);
        let d_c1 = t1 - t2;
        let t1b = c1 + ((c1 * COSPI8SQRT2MINUS1) >> 16);
        let t2b = (c3 * SINPI8SQRT2) >> 16;
        let d_d1 = t1b + t2b;
        tmp[i * 4] = (a1 + d_d1) as i16;
        tmp[i * 4 + 1] = (b1 + d_c1) as i16;
        tmp[i * 4 + 2] = (b1 - d_c1) as i16;
        tmp[i * 4 + 3] = (a1 - d_d1) as i16;
    }
    for r in 0..4 {
        let c0 = i64::from(tmp[r]);
        let c1 = i64::from(tmp[4 + r]);
        let c2 = i64::from(tmp[8 + r]);
        let c3 = i64::from(tmp[12 + r]);
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let t1 = (c1 * SINPI8SQRT2) >> 16;
        let t2 = c3 + ((c3 * COSPI8SQRT2MINUS1) >> 16);
        let d_c1 = t1 - t2;
        let t1b = c1 + ((c1 * COSPI8SQRT2MINUS1) >> 16);
        let t2b = (c3 * SINPI8SQRT2) >> 16;
        let d_d1 = t1b + t2b;
        let row = &mut dst[r * stride..r * stride + 4];
        for (c, sum) in [a1 + d_d1, b1 + d_c1, b1 - d_c1, a1 - d_d1]
            .into_iter()
            .enumerate()
        {
            let delta = i32::from((sum.wrapping_add(4) as i16) >> 3);
            row[c] = clamp_u8(i32::from(row[c]) + delta);
        }
    }
}

#[inline]
fn idct4x4_add_non_dc(coeffs: &[i16; 16], dst: &mut [u8], stride: usize, level: SimdLevel) {
    if coeffs.iter().any(|&v| v.wrapping_add(800) as u16 > 1600) {
        idct4x4_add_wrap16(coeffs, dst, stride);
    } else {
        vp8_idct4x4_add_with_level(coeffs, dst, stride, level);
    }
}

#[inline]
fn idct4x4_add_fast(
    coeffs: &[i16; 16],
    eob: usize,
    dst: &mut [u8],
    stride: usize,
    level: SimdLevel,
) {
    if eob <= 1 {
        add_dc4x4(coeffs[0], dst, stride);
        return;
    }
    idct4x4_add_non_dc(coeffs, dst, stride, level);
}

#[inline]
const fn avg2(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

#[inline]
const fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((a as u16 + 2 * (b as u16) + c as u16 + 2) >> 2) as u8
}

// Intra prediction into a full row-bearing plane with optional pre-filter top row.
fn predict_nxn_row<const N: usize>(
    mode: u8,
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y_local: usize,
    top_row: Option<&[u8]>,
) {
    match mode {
        1 => {
            let mut top = [127u8; N];
            if let Some(top_src) = top_row {
                top.copy_from_slice(&top_src[x0..x0 + N]);
            }
            for r in 0..N {
                let row_off = (y_local + r) * stride + x0;
                plane[row_off..row_off + N].copy_from_slice(&top);
            }
        }
        2 => {
            if x0 > 0 {
                for r in 0..N {
                    let row_base = (y_local + r) * stride + x0;
                    let lv = plane[row_base - 1];
                    plane[row_base..row_base + N].fill(lv);
                }
            } else {
                for r in 0..N {
                    let row_base = (y_local + r) * stride + x0;
                    plane[row_base..row_base + N].fill(129);
                }
            }
        }
        0 => {
            let val = if x0 > 0
                && let Some(top_src) = top_row
            {
                let mut sum = 0u32;
                for &v in &top_src[x0..x0 + N] {
                    sum += u32::from(v);
                }
                for r in 0..N {
                    sum += u32::from(plane[(y_local + r) * stride + x0 - 1]);
                }
                ((sum + N as u32) / (2 * N as u32)) as u8
            } else if let Some(top_src) = top_row {
                let mut sum = 0u32;
                for &v in &top_src[x0..x0 + N] {
                    sum += u32::from(v);
                }
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else if x0 > 0 {
                let mut sum = 0u32;
                for r in 0..N {
                    sum += u32::from(plane[(y_local + r) * stride + x0 - 1]);
                }
                ((sum + (N as u32 / 2)) / N as u32) as u8
            } else {
                128
            };
            for r in 0..N {
                let row_off = (y_local + r) * stride + x0;
                plane[row_off..row_off + N].fill(val);
            }
        }
        _ => {
            let mut top = [127i32; N];
            if let Some(top_src) = top_row {
                for (dst, &src) in top.iter_mut().zip(&top_src[x0..x0 + N]) {
                    *dst = i32::from(src);
                }
            }
            let top_left = match top_row {
                None => 127i32,
                Some(_) if x0 == 0 => 129i32,
                Some(top_src) => i32::from(top_src[x0 - 1]),
            };
            for r in 0..N {
                let row_off = (y_local + r) * stride + x0;
                let lv = if x0 > 0 {
                    i32::from(plane[row_off - 1])
                } else {
                    129i32
                };
                let row = &mut plane[row_off..row_off + N];
                for (dst, &t) in row.iter_mut().zip(&top) {
                    *dst = clamp_u8(lv + t - top_left);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn predict_nxn_buf(
    mode: u8,
    n: usize,
    has_top: bool,
    has_left: bool,
    top: &[u8],
    left: &[u8],
    top_left: i32,
    out: &mut [u8],
) {
    match mode {
        0 => {
            let val = if has_left && has_top {
                let sum: u32 = top[..n]
                    .iter()
                    .chain(&left[..n])
                    .map(|&v| u32::from(v))
                    .sum();
                ((sum + n as u32) / (2 * n as u32)) as u8
            } else if has_top {
                let sum: u32 = top[..n].iter().map(|&v| u32::from(v)).sum();
                ((sum + (n as u32 / 2)) / n as u32) as u8
            } else if has_left {
                let sum: u32 = left[..n].iter().map(|&v| u32::from(v)).sum();
                ((sum + (n as u32 / 2)) / n as u32) as u8
            } else {
                128
            };
            out[..n * n].fill(val);
        }
        1 => {
            for r in 0..n {
                out[r * n..(r + 1) * n].copy_from_slice(&top[..n]);
            }
        }
        2 => {
            for r in 0..n {
                out[r * n..(r + 1) * n].fill(left[r]);
            }
        }
        _ => {
            for r in 0..n {
                let l = i32::from(left[r]);
                let row = &mut out[r * n..(r + 1) * n];
                for c in 0..n {
                    row[c] = clamp_u8(l + i32::from(top[c]) - top_left);
                }
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::many_single_char_names)]
fn predict_4x4_diag_blk(b_mode: u8, a: [u8; 8], l: [u8; 4], p: u8) -> [[u8; 4]; 4] {
    let mut blk = [[0u8; 4]; 4];
    match b_mode {
        4 => {
            let e = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
            blk[3][0] = avg3(e[0], e[1], e[2]);
            blk[2][0] = avg3(e[1], e[2], e[3]);
            blk[3][1] = blk[2][0];
            blk[1][0] = avg3(e[2], e[3], e[4]);
            blk[2][1] = blk[1][0];
            blk[3][2] = blk[1][0];
            blk[0][0] = avg3(e[3], e[4], e[5]);
            blk[1][1] = blk[0][0];
            blk[2][2] = blk[0][0];
            blk[3][3] = blk[0][0];
            blk[0][1] = avg3(e[4], e[5], e[6]);
            blk[1][2] = blk[0][1];
            blk[2][3] = blk[0][1];
            blk[0][2] = avg3(e[5], e[6], e[7]);
            blk[1][3] = blk[0][2];
            blk[0][3] = avg3(e[6], e[7], e[8]);
        }
        5 => {
            blk[0] = [
                avg2(p, a[0]),
                avg2(a[0], a[1]),
                avg2(a[1], a[2]),
                avg2(a[2], a[3]),
            ];
            blk[1] = [
                avg3(l[0], p, a[0]),
                avg3(p, a[0], a[1]),
                avg3(a[0], a[1], a[2]),
                avg3(a[1], a[2], a[3]),
            ];
            blk[2] = [avg3(l[1], l[0], p), blk[0][0], blk[0][1], blk[0][2]];
            blk[3] = [avg3(l[2], l[1], l[0]), blk[1][0], blk[1][1], blk[1][2]];
        }
        6 => {
            blk[0][0] = avg3(a[0], a[1], a[2]);
            blk[0][1] = avg3(a[1], a[2], a[3]);
            blk[1][0] = blk[0][1];
            blk[0][2] = avg3(a[2], a[3], a[4]);
            blk[1][1] = blk[0][2];
            blk[2][0] = blk[0][2];
            blk[0][3] = avg3(a[3], a[4], a[5]);
            blk[1][2] = blk[0][3];
            blk[2][1] = blk[0][3];
            blk[3][0] = blk[0][3];
            blk[1][3] = avg3(a[4], a[5], a[6]);
            blk[2][2] = blk[1][3];
            blk[3][1] = blk[1][3];
            blk[2][3] = avg3(a[5], a[6], a[7]);
            blk[3][2] = blk[2][3];
            blk[3][3] = avg3(a[6], a[7], a[7]);
        }
        7 => {
            blk[0] = [
                avg2(a[0], a[1]),
                avg2(a[1], a[2]),
                avg2(a[2], a[3]),
                avg2(a[3], a[4]),
            ];
            blk[1] = [
                avg3(a[0], a[1], a[2]),
                avg3(a[1], a[2], a[3]),
                avg3(a[2], a[3], a[4]),
                avg3(a[3], a[4], a[5]),
            ];
            blk[2] = [
                avg2(a[1], a[2]),
                avg2(a[2], a[3]),
                avg2(a[3], a[4]),
                avg3(a[4], a[5], a[6]),
            ];
            blk[3] = [
                avg3(a[1], a[2], a[3]),
                avg3(a[2], a[3], a[4]),
                avg3(a[3], a[4], a[5]),
                avg3(a[5], a[6], a[7]),
            ];
        }
        8 => {
            blk[0] = [
                avg2(l[0], p),
                avg3(l[0], p, a[0]),
                avg3(p, a[0], a[1]),
                avg3(a[0], a[1], a[2]),
            ];
            blk[1] = [avg2(l[1], l[0]), avg3(l[1], l[0], p), blk[0][0], blk[0][1]];
            blk[2] = [
                avg2(l[2], l[1]),
                avg3(l[2], l[1], l[0]),
                blk[1][0],
                blk[1][1],
            ];
            blk[3] = [
                avg2(l[3], l[2]),
                avg3(l[3], l[2], l[1]),
                blk[2][0],
                blk[2][1],
            ];
        }
        _ => {
            blk[0] = [
                avg2(l[0], l[1]),
                avg3(l[0], l[1], l[2]),
                avg2(l[1], l[2]),
                avg3(l[1], l[2], l[3]),
            ];
            blk[1] = [
                avg2(l[1], l[2]),
                avg3(l[1], l[2], l[3]),
                avg2(l[2], l[3]),
                avg3(l[2], l[3], l[3]),
            ];
            blk[2] = [avg2(l[2], l[3]), avg3(l[2], l[3], l[3]), l[3], l[3]];
            blk[3] = [l[3]; 4];
        }
    }
    blk
}

#[inline]
#[allow(clippy::many_single_char_names)]
fn predict_4x4_blk(b_mode: u8, a: [u8; 8], l: [u8; 4], p: u8) -> [[u8; 4]; 4] {
    match b_mode {
        0 => {
            let sum = u32::from(a[0])
                + u32::from(a[1])
                + u32::from(a[2])
                + u32::from(a[3])
                + u32::from(l[0])
                + u32::from(l[1])
                + u32::from(l[2])
                + u32::from(l[3]);
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        1 => {
            let p_i = i32::from(p);
            let mut blk = [[0u8; 4]; 4];
            for r in 0..4 {
                let lv = i32::from(l[r]) - p_i;
                blk[r][0] = clamp_u8(lv + i32::from(a[0]));
                blk[r][1] = clamp_u8(lv + i32::from(a[1]));
                blk[r][2] = clamp_u8(lv + i32::from(a[2]));
                blk[r][3] = clamp_u8(lv + i32::from(a[3]));
            }
            blk
        }
        2 => {
            let row = [
                avg3(p, a[0], a[1]),
                avg3(a[0], a[1], a[2]),
                avg3(a[1], a[2], a[3]),
                avg3(a[2], a[3], a[4]),
            ];
            [row; 4]
        }
        3 => [
            [avg3(p, l[0], l[1]); 4],
            [avg3(l[0], l[1], l[2]); 4],
            [avg3(l[1], l[2], l[3]); 4],
            [avg3(l[2], l[3], l[3]); 4],
        ],
        _ => predict_4x4_diag_blk(b_mode, a, l, p),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn predict_4x4_row(
    b_mode: u8,
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y_local: usize,
    sub_x: usize,
    sub_y: usize,
    mb_width: usize,
    top_row: Option<&[u8]>,
) {
    let mut a = [127u8; 8];
    let mut l = [129u8; 4];
    let need_right = matches!(b_mode, 2 | 6 | 7);
    let above_src: Option<&[u8]> = if sub_y == 0 {
        top_row
    } else {
        Some(&plane[(y_local - 1) * stride..y_local * stride])
    };

    let p = match above_src {
        None => 127u8,
        Some(_) if x == 0 => 129u8,
        Some(s) => s[x - 1],
    };

    if b_mode != 3
        && b_mode != 9
        && let Some(s) = above_src
    {
        a[..4].copy_from_slice(&s[x..x + 4]);
        if need_right {
            if sub_y > 0 && sub_x < 3 {
                a[4..8].copy_from_slice(&s[x + 4..x + 8]);
            } else if let Some(top_src) = top_row {
                if sub_x < 3 || (x >> 4) + 1 < mb_width {
                    a[4..8].copy_from_slice(&top_src[x + 4..x + 8]);
                } else {
                    a[4..8].fill(top_src[x + 3]);
                }
            }
        }
    }
    let base = y_local * stride + x;
    if x > 0 && !need_right {
        let lp = &plane[base - 1..base + 3 * stride];
        l = [lp[0], lp[stride], lp[2 * stride], lp[3 * stride]];
    }

    let blk = predict_4x4_blk(b_mode, a, l, p);
    let dst = &mut plane[base..base + 3 * stride + 4];
    dst[..4].copy_from_slice(&blk[0]);
    dst[stride..stride + 4].copy_from_slice(&blk[1]);
    dst[2 * stride..2 * stride + 4].copy_from_slice(&blk[2]);
    dst[3 * stride..3 * stride + 4].copy_from_slice(&blk[3]);
}

// ---------------------------------------------------------------------------
// RFC 6386 Section 15 Loop Filter (SIMD row-by-row)
// ---------------------------------------------------------------------------

struct MbLoopInfo {
    level: u8,
    filter_inner: bool,
}

#[inline]
fn lpf_level_params(level_u8: u8, sharpness: u8) -> (i32, i32, i32, i32) {
    let level = i32::from(level_u8);
    let mut ilimit = if sharpness > 0 {
        let shifted = level >> if sharpness > 4 { 2 } else { 1 };
        shifted.min(9 - i32::from(sharpness))
    } else {
        level
    };
    ilimit = ilimit.max(1);
    let hev_thresh = if level >= 40 {
        2
    } else {
        i32::from(level >= 15)
    };
    let mb_limit = (level + 2) * 2 + ilimit;
    let sub_limit = level * 2 + ilimit;
    (mb_limit, sub_limit, ilimit, hev_thresh)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn filter_mb_row_simple(
    y_plane: &mut [u8],
    y_stride: usize,
    y0: usize,
    mb_y: usize,
    mb_w: usize,
    sharpness: u8,
    row_mb_info: &[MbLoopInfo],
    simd_level: SimdLevel,
) {
    let mut cached_lvl = 0u8;
    let mut mb_limit = 0i32;
    let mut sub_limit = 0i32;
    for (mb_x, info) in row_mb_info.iter().enumerate().take(mb_w) {
        if info.level == 0 {
            continue;
        }
        if info.level != cached_lvl {
            cached_lvl = info.level;
            (mb_limit, sub_limit, _, _) = lpf_level_params(info.level, sharpness);
        }
        let x0 = mb_x * 16;
        if mb_x > 0 {
            vp8_lpf_simple_v_with_level(
                y_plane,
                y_stride,
                y0 * y_stride + x0,
                16,
                mb_limit,
                simd_level,
            );
        }
        if info.filter_inner {
            let y_row0 = y0 * y_stride + x0;
            for edge in [4usize, 8, 12] {
                vp8_lpf_simple_v_with_level(
                    y_plane,
                    y_stride,
                    y_row0 + edge,
                    16,
                    sub_limit,
                    simd_level,
                );
            }
        }
        if mb_y > 0 {
            vp8_lpf_simple_h_with_level(
                y_plane,
                y_stride,
                y0 * y_stride + x0,
                16,
                mb_limit,
                simd_level,
            );
        }
        if info.filter_inner {
            for edge in [4usize, 8, 12] {
                vp8_lpf_simple_h_with_level(
                    y_plane,
                    y_stride,
                    (y0 + edge) * y_stride + x0,
                    16,
                    sub_limit,
                    simd_level,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn filter_mb_row(
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    y_stride: usize,
    uv_stride: usize,
    y0: usize,
    uvy0: usize,
    mb_y: usize,
    mb_w: usize,
    simple_filter: bool,
    sharpness: u8,
    row_mb_info: &[MbLoopInfo],
    simd_level: SimdLevel,
) {
    if simple_filter {
        filter_mb_row_simple(
            y_plane,
            y_stride,
            y0,
            mb_y,
            mb_w,
            sharpness,
            row_mb_info,
            simd_level,
        );
        return;
    }
    let uv_simd = if simd_level == SimdLevel::Avx2 {
        SimdLevel::Sse41
    } else {
        simd_level
    };
    let mut cached_lvl = 0u8;
    let mut mb_limit = 0i32;
    let mut sub_limit = 0i32;
    let mut ilimit = 0i32;
    let mut hev_thresh = 0i32;
    for (mb_x, info) in row_mb_info.iter().enumerate().take(mb_w) {
        if info.level == 0 {
            continue;
        }
        if info.level != cached_lvl {
            cached_lvl = info.level;
            (mb_limit, sub_limit, ilimit, hev_thresh) = lpf_level_params(info.level, sharpness);
        }
        let x0 = mb_x * 16;
        let uvx0 = mb_x * 8;
        let y_row0 = y0 * y_stride + x0;
        let uv_row0 = uvy0 * uv_stride + uvx0;

        if mb_x > 0 {
            vp8_lpf_mbv_with_level(
                y_plane, y_stride, y_row0, 16, mb_limit, ilimit, hev_thresh, simd_level,
            );
            vp8_lpf_mbv_with_level(
                u_plane, uv_stride, uv_row0, 8, mb_limit, ilimit, hev_thresh, uv_simd,
            );
            vp8_lpf_mbv_with_level(
                v_plane, uv_stride, uv_row0, 8, mb_limit, ilimit, hev_thresh, uv_simd,
            );
        }

        if info.filter_inner {
            for edge in [4usize, 8, 12] {
                vp8_lpf_subv_with_level(
                    y_plane,
                    y_stride,
                    y_row0 + edge,
                    16,
                    sub_limit,
                    ilimit,
                    hev_thresh,
                    simd_level,
                );
            }
            let uv_off = uv_row0 + 4;
            vp8_lpf_subv_with_level(
                u_plane, uv_stride, uv_off, 8, sub_limit, ilimit, hev_thresh, uv_simd,
            );
            vp8_lpf_subv_with_level(
                v_plane, uv_stride, uv_off, 8, sub_limit, ilimit, hev_thresh, uv_simd,
            );
        }

        if mb_y > 0 {
            vp8_lpf_mbh_with_level(
                y_plane, y_stride, y_row0, 16, mb_limit, ilimit, hev_thresh, simd_level,
            );
            vp8_lpf_mbh_with_level(
                u_plane, uv_stride, uv_row0, 8, mb_limit, ilimit, hev_thresh, uv_simd,
            );
            vp8_lpf_mbh_with_level(
                v_plane, uv_stride, uv_row0, 8, mb_limit, ilimit, hev_thresh, uv_simd,
            );
        }

        if info.filter_inner {
            for edge in [4usize, 8, 12] {
                let y_off = (y0 + edge) * y_stride + x0;
                vp8_lpf_subh_with_level(
                    y_plane, y_stride, y_off, 16, sub_limit, ilimit, hev_thresh, simd_level,
                );
            }
            let uv_off = (uvy0 + 4) * uv_stride + uvx0;
            vp8_lpf_subh_with_level(
                u_plane, uv_stride, uv_off, 8, sub_limit, ilimit, hev_thresh, uv_simd,
            );
            vp8_lpf_subh_with_level(
                v_plane, uv_stride, uv_off, 8, sub_limit, ilimit, hev_thresh, uv_simd,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SegmentQuant {
    y1_dc: i32,
    y1_ac: i32,
    y2_dc: i32,
    y2_ac: i32,
    uv_dc: i32,
    uv_ac: i32,
}

fn build_segment_quant(
    base_q: i32,
    y_dc_d: i32,
    y2_dc_d: i32,
    y2_ac_d: i32,
    uv_dc_d: i32,
    uv_ac_d: i32,
) -> SegmentQuant {
    let clamp_q = |delta: i32| (base_q + delta).clamp(0, 127) as usize;
    SegmentQuant {
        y1_dc: DC_QLOOKUP[clamp_q(y_dc_d)],
        y1_ac: AC_QLOOKUP[clamp_q(0)],
        y2_dc: DC_QLOOKUP[clamp_q(y2_dc_d)] * 2,
        y2_ac: ((AC_QLOOKUP[clamp_q(y2_ac_d)] * 155) / 100).max(8),
        uv_dc: DC_QLOOKUP[clamp_q(uv_dc_d)].min(132),
        uv_ac: AC_QLOOKUP[clamp_q(uv_ac_d)],
    }
}

#[inline(never)]
fn decode_cat(reader: &mut Vp8BitReader<'_>, probs: &[u8], base: i32) -> i32 {
    let mut br = *reader;
    let mut val = 0i32;
    for &p in probs {
        val = (val << 1) | i32::from(br.read_bit(p));
    }
    *reader = br;
    base + val
}

#[inline]
fn decode_bmode(br: &mut Vp8BitReader<'_>, above: u8, left: u8) -> u8 {
    let base = (usize::from(above.min(9)) * 10 + usize::from(left.min(9))) * 9;
    let p: &[u8; 9] = (&KF_BMODE_PROBS[base..base + 9]).try_into().unwrap();
    if br.read_bit(p[0]) == 0 {
        return 0;
    }
    if br.read_bit(p[1]) == 0 {
        return 1;
    }
    if br.read_bit(p[2]) == 0 {
        return 2;
    }
    if br.read_bit(p[3]) == 0 {
        if br.read_bit(p[4]) == 0 {
            return 3;
        }
        return if br.read_bit(p[5]) == 0 { 4 } else { 5 };
    }
    if br.read_bit(p[6]) == 0 {
        return 6;
    }
    if br.read_bit(p[7]) == 0 {
        return 7;
    }
    if br.read_bit(p[8]) == 0 { 8 } else { 9 }
}

#[cold]
#[inline(never)]
fn decode_large_coeff_val(
    br: &mut Vp8BitReader<'_>,
    p6: u8,
    p7: u8,
    p8: u8,
    p9: u8,
    p10: u8,
) -> i32 {
    let mut b = *br;
    let (probs, base): (&[u8], i32) = if b.read_bit(p6) == 0 {
        if b.read_bit(p7) == 0 {
            (&CAT1_PROBS, 5)
        } else {
            (&CAT2_PROBS, 7)
        }
    } else if b.read_bit(p8) == 0 {
        if b.read_bit(p9) == 0 {
            (&CAT3_PROBS, 11)
        } else {
            (&CAT4_PROBS, 19)
        }
    } else if b.read_bit(p10) == 0 {
        (&CAT5_PROBS, 35)
    } else {
        (&CAT6_PROBS, 67)
    };
    *br = b;
    decode_cat(br, probs, base)
}

const COEFF_BAND_OFFSETS: [usize; 16] = [
    0, 33, 66, 99, 198, 132, 165, 198, 198, 198, 198, 198, 198, 198, 198, 231,
];

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_coeff_mag<'a>(
    br: &mut Vp8BitReader<'a>,
    reader: &mut Vp8BitReader<'a>,
    plane_probs: &[u8; 264],
    base: usize,
) -> (i32, usize) {
    if br.read_bit(plane_probs[base + 2]) == 0 {
        (1, 11)
    } else if br.read_bit(plane_probs[base + 3]) == 0 {
        if br.read_bit(plane_probs[base + 4]) == 0 {
            (2, 22)
        } else {
            (3 + i32::from(br.read_bit(plane_probs[base + 5])), 22)
        }
    } else {
        *reader = *br;
        let m = decode_large_coeff_val(
            reader,
            plane_probs[base + 6],
            plane_probs[base + 7],
            plane_probs[base + 8],
            plane_probs[base + 9],
            plane_probs[base + 10],
        );
        *br = *reader;
        (m, 22)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_coeffs_body<const FIRST: usize>(
    reader: &mut Vp8BitReader<'_>,
    plane_probs: &[u8; 264],
    init_ctx: usize,
    dc_q: i32,
    ac_q: i32,
    out: &mut [i16; 16],
) -> usize {
    let mut br = *reader;
    let mut n = 1usize;
    let mut eob;
    let mut base_idx;

    if FIRST == 0 {
        let base0 = (init_ctx * 11).min(22);
        if br.read_bit(plane_probs[base0 + 1]) != 0 {
            let (mag, next_ctx) = decode_coeff_mag(&mut br, reader, plane_probs, base0);
            let abs_q = mag * dc_q;
            let dc_val = (if br.read_flag() { -abs_q } else { abs_q }) as i16;
            base_idx = 33 + next_ctx;
            if br.read_bit(plane_probs[base_idx]) == 0 {
                out[0] = dc_val;
                *reader = br;
                return 1;
            }
            *out = [0i16; 16];
            out[0] = dc_val;
            eob = 1;
        } else {
            *out = [0i16; 16];
            base_idx = 33;
            eob = 0;
        }
    } else {
        *out = [0i16; 16];
        base_idx = 33 + (init_ctx * 11).min(22);
        eob = 1;
    }

    'outer: while n < 16 {
        loop {
            let base = base_idx.min(253);
            if br.read_bit(plane_probs[base + 1]) != 0 {
                let (mag, ctx_off) = decode_coeff_mag(&mut br, reader, plane_probs, base);
                let abs_q = mag * ac_q;
                let val = if br.read_flag() { -abs_q } else { abs_q };
                out[ZIGZAG[n & 15] & 15] = val as i16;
                n += 1;
                eob = n;
                if n >= 16 {
                    break 'outer;
                }
                base_idx = (COEFF_BAND_OFFSETS[n & 15] + ctx_off).min(253);
                if br.read_bit(plane_probs[base_idx]) == 0 {
                    break 'outer;
                }
                continue 'outer;
            }
            n += 1;
            if n >= 16 {
                eob = 16;
                break 'outer;
            }
            base_idx = COEFF_BAND_OFFSETS[n & 15];
        }
    }
    *reader = br;
    eob
}

enum DecodeTarget<'a> {
    Yuv {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    Packed {
        y_ring: Vec<u8>,
        u_ring: Vec<u8>,
        v_ring: Vec<u8>,
        out: Vec<u8>,
        alpha: Option<&'a [u8]>,
        bpp: usize,
        fancy_upsampling: bool,
        u_exp: Vec<u8>,
        v_exp: Vec<u8>,
    },
}

#[allow(clippy::struct_excessive_bools)]
struct Vp8RowParams<'a> {
    mb_w: usize,
    mb_h: usize,
    y_stride: usize,
    uv_stride: usize,
    seg_enabled: bool,
    update_seg_map: bool,
    seg_probs: [u8; 3],
    seg_abs: bool,
    seg_lf_deltas: [i32; 4],
    mb_no_skip_coeff: bool,
    prob_skip_false: u8,
    quants: [SegmentQuant; 4],
    p_y1_no_dc: &'a [u8; 264],
    p_y2: &'a [u8; 264],
    p_uv: &'a [u8; 264],
    p_y1_dc: &'a [u8; 264],
    lf_level: i32,
    lf_delta_enabled: bool,
    ref_lf_deltas: [i32; 4],
    mode_lf_deltas: [i32; 4],
    simd_level: SimdLevel,
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_i16_y_mb(
    tok_loc: &mut Vp8BitReader<'_>,
    y_plane: &mut [u8],
    y_stride: usize,
    mb_x: usize,
    y_base: usize,
    top_y_opt: Option<&[u8]>,
    y_mode: u8,
    skip: bool,
    q: SegmentQuant,
    params: &Vp8RowParams<'_>,
    t_nz: &mut [u8; 9],
    left_nz: &mut [u8; 9],
    y2_q: &mut [i16; 16],
    dc_vals: &mut [i16; 16],
    coeffs: &mut [i16; 16],
) -> bool {
    let mut has_coeffs = false;
    predict_nxn_row::<16>(y_mode, y_plane, y_stride, mb_x * 16, y_base, top_y_opt);
    if skip {
        t_nz[0..4].fill(0);
        left_nz[0..4].fill(0);
        t_nz[8] = 0;
        left_nz[8] = 0;
        return false;
    }
    let mut tok = *tok_loc;
    let ctx_y2 = usize::from(t_nz[8] + left_nz[8]).min(2);
    let y2_eob = if tok.read_bit(params.p_y2[ctx_y2 * 11]) == 0 {
        0
    } else {
        decode_coeffs_body::<0>(&mut tok, params.p_y2, ctx_y2, q.y2_dc, q.y2_ac, y2_q)
    };
    let nz_y2 = u8::from(y2_eob > 0);
    t_nz[8] = nz_y2;
    left_nz[8] = nz_y2;
    let has_y2 = y2_eob > 0;
    if y2_eob == 1 {
        has_coeffs = true;
        dc_vals.fill(((i32::from(y2_q[0]) + 3) >> 3) as i16);
    } else if has_y2 {
        has_coeffs = true;
        iwht4x4(y2_q, dc_vals);
    }
    for (sy, ln) in left_nz.iter_mut().enumerate().take(4) {
        let by = y_base + sy * 4;
        for (sx, tn) in t_nz.iter_mut().enumerate().take(4) {
            let ctx = usize::from(*tn + *ln).min(2);
            let eob = if tok.read_bit(params.p_y1_no_dc[(3 + ctx) * 11]) == 0 {
                1
            } else {
                decode_coeffs_body::<1>(&mut tok, params.p_y1_no_dc, ctx, q.y1_dc, q.y1_ac, coeffs)
            };
            let nz = u8::from(eob > 1);
            *tn = nz;
            *ln = nz;
            let dc = if has_y2 { dc_vals[sy * 4 + sx] } else { 0 };
            if eob > 1 {
                has_coeffs = true;
                coeffs[0] = dc;
                let bx = mb_x * 16 + sx * 4;
                idct4x4_add_non_dc(
                    coeffs,
                    &mut y_plane[by * y_stride + bx..],
                    y_stride,
                    params.simd_level,
                );
            } else if dc != 0 {
                let bx = mb_x * 16 + sx * 4;
                add_dc4x4(dc, &mut y_plane[by * y_stride + bx..], y_stride);
            }
        }
    }
    *tok_loc = tok;
    has_coeffs
}

#[inline(never)]
fn decode_i4x4_sub_modes(
    p0_loc: &mut Vp8BitReader<'_>,
    top_bm_slice: &mut [u8],
    left_bmodes: &mut [u8; 4],
) -> [u8; 16] {
    let mut p0 = *p0_loc;
    let mut sub_modes = [0u8; 16];
    let mut above_bm: [u8; 4] = top_bm_slice[..4].try_into().unwrap();
    for (sy, lb_slot) in left_bmodes.iter_mut().enumerate() {
        let mut l_bm = *lb_slot;
        let base = sy * 4;
        for (sx, ab_slot) in above_bm.iter_mut().enumerate() {
            let bm = decode_bmode(&mut p0, *ab_slot, l_bm);
            *ab_slot = bm;
            l_bm = bm;
            sub_modes[base + sx] = bm;
        }
        *lb_slot = l_bm;
    }
    *p0_loc = p0;
    top_bm_slice[..4].copy_from_slice(&above_bm);
    sub_modes
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_i4x4_y_mb_border(
    tok_loc: &mut Vp8BitReader<'_>,
    y_plane: &mut [u8],
    y_stride: usize,
    mb_x: usize,
    y_base: usize,
    mb_w: usize,
    top_y_opt: Option<&[u8]>,
    skip: bool,
    q: SegmentQuant,
    p_y1_dc: &[u8; 264],
    sub_modes: &[u8; 16],
    t_nz: &mut [u8; 9],
    left_nz: &mut [u8; 9],
    coeffs: &mut [i16; 16],
    simd_level: SimdLevel,
) -> bool {
    if skip {
        for (idx, &bm) in sub_modes.iter().enumerate() {
            let sx = idx & 3;
            let sy = idx >> 2;
            predict_4x4_row(
                bm,
                y_plane,
                y_stride,
                mb_x * 16 + sx * 4,
                y_base + sy * 4,
                sx,
                sy,
                mb_w,
                top_y_opt,
            );
        }
        t_nz[0..4].fill(0);
        left_nz[0..4].fill(0);
        return false;
    }
    let mut tok = *tok_loc;
    let mut has_coeffs = false;
    for (sy, ln) in left_nz.iter_mut().enumerate().take(4) {
        let by = y_base + sy * 4;
        let mode_row = &sub_modes[sy * 4..sy * 4 + 4];
        for (sx, tn) in t_nz.iter_mut().enumerate().take(4) {
            let bx = mb_x * 16 + sx * 4;
            predict_4x4_row(
                mode_row[sx],
                y_plane,
                y_stride,
                bx,
                by,
                sx,
                sy,
                mb_w,
                top_y_opt,
            );
            let ctx = usize::from(*tn + *ln).min(2);
            let eob = if tok.read_bit(p_y1_dc[ctx * 11]) == 0 {
                0
            } else {
                decode_coeffs_body::<0>(&mut tok, p_y1_dc, ctx, q.y1_dc, q.y1_ac, coeffs)
            };
            let nz = u8::from(eob > 0);
            *tn = nz;
            *ln = nz;
            if eob == 1 {
                has_coeffs = true;
                add_dc4x4(coeffs[0], &mut y_plane[by * y_stride + bx..], y_stride);
            } else if eob > 1 {
                has_coeffs = true;
                idct4x4_add_non_dc(
                    coeffs,
                    &mut y_plane[by * y_stride + bx..],
                    y_stride,
                    simd_level,
                );
            }
        }
    }
    *tok_loc = tok;
    has_coeffs
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_i4x4_y_mb(
    tok_loc: &mut Vp8BitReader<'_>,
    y_plane: &mut [u8],
    y_stride: usize,
    mb_x: usize,
    y_base: usize,
    mb_w: usize,
    top_y_opt: Option<&[u8]>,
    skip: bool,
    q: SegmentQuant,
    p_y1_dc: &[u8; 264],
    sub_modes: &[u8; 16],
    t_nz: &mut [u8; 9],
    left_nz: &mut [u8; 9],
    coeffs: &mut [i16; 16],
    simd_level: SimdLevel,
) -> bool {
    let Some(top_src) = top_y_opt else {
        return decode_i4x4_y_mb_border(
            tok_loc, y_plane, y_stride, mb_x, y_base, mb_w, top_y_opt, skip, q, p_y1_dc, sub_modes,
            t_nz, left_nz, coeffs, simd_level,
        );
    };
    if skip
        || mb_x == 0
        || y_base == 0
        || mb_x >= mb_w
        || y_stride < mb_w * 16
        || top_src.len() < mb_w * 16
        || y_plane.len() < (y_base + 16) * y_stride
    {
        return decode_i4x4_y_mb_border(
            tok_loc, y_plane, y_stride, mb_x, y_base, mb_w, top_y_opt, skip, q, p_y1_dc, sub_modes,
            t_nz, left_nz, coeffs, simd_level,
        );
    }

    let mb_x0 = mb_x * 16;
    let has_next_mb = mb_x + 1 < mb_w;

    let mut top24 = [0u8; 24];
    if has_next_mb {
        top24[..21].copy_from_slice(&top_src[mb_x0 - 1..mb_x0 + 20]);
    } else {
        top24[..17].copy_from_slice(&top_src[mb_x0 - 1..mb_x0 + 16]);
        let edge = top24[16];
        top24[17..21].fill(edge);
    }
    let y_mb = &mut y_plane[y_base * y_stride..(y_base + 16) * y_stride];
    let mut tok = *tok_loc;
    let mut has_coeffs = false;

    for (sy, ln) in left_nz.iter_mut().enumerate().take(4) {
        let mut above21 = [0u8; 21];
        if sy == 0 {
            above21.copy_from_slice(&top24[..21]);
        } else {
            let prev_off = (sy * 4 - 1) * y_stride + mb_x0;
            above21[..17].copy_from_slice(&y_mb[prev_off - 1..prev_off + 16]);
            above21[17..21].copy_from_slice(&top24[17..21]);
        }
        let band_off = sy * 4 * y_stride + mb_x0;
        let band = &mut y_mb[band_off - 1..band_off + 3 * y_stride + 16];
        let mode_row = &sub_modes[sy * 4..sy * 4 + 4];
        for (sx, tn) in t_nz.iter_mut().enumerate().take(4) {
            let bm = mode_row[sx];
            let need_right = matches!(bm, 2 | 6 | 7);
            let mut a = [127u8; 8];
            let mut l = [129u8; 4];

            let ax = sx * 4;
            let p = above21[ax];
            if bm != 3 && bm != 9 {
                a.copy_from_slice(&above21[ax + 1..ax + 9]);
            }
            if !need_right {
                l = [
                    band[ax],
                    band[y_stride + ax],
                    band[2 * y_stride + ax],
                    band[3 * y_stride + ax],
                ];
            }
            let blk = predict_4x4_blk(bm, a, l, p);
            let d0 = ax + 1;
            let dst = &mut band[d0..3 * y_stride + d0 + 4];
            dst[..4].copy_from_slice(&blk[0]);
            dst[y_stride..y_stride + 4].copy_from_slice(&blk[1]);
            dst[2 * y_stride..2 * y_stride + 4].copy_from_slice(&blk[2]);
            dst[3 * y_stride..3 * y_stride + 4].copy_from_slice(&blk[3]);

            let ctx = usize::from(*tn + *ln).min(2);
            let eob = if tok.read_bit(p_y1_dc[ctx * 11]) == 0 {
                0
            } else {
                decode_coeffs_body::<0>(&mut tok, p_y1_dc, ctx, q.y1_dc, q.y1_ac, coeffs)
            };
            let nz = u8::from(eob > 0);
            *tn = nz;
            *ln = nz;
            if eob == 1 {
                has_coeffs = true;
                add_dc4x4(coeffs[0], dst, y_stride);
            } else if eob > 1 {
                has_coeffs = true;
                idct4x4_add_non_dc(coeffs, dst, y_stride, simd_level);
            }
        }
    }
    *tok_loc = tok;
    has_coeffs
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(never)]
fn decode_vp8_mb_row(
    p0: &mut Vp8BitReader<'_>,
    tok: &mut Vp8BitReader<'_>,
    mb_y: usize,
    y_base: usize,
    uv_base: usize,
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    top_bmodes: &mut [u8],
    top_nz: &mut [[u8; 9]],
    top_y: &mut [u8],
    top_u: &mut [u8],
    top_v: &mut [u8],
    row_mb_info: &mut Vec<MbLoopInfo>,
    params: &Vp8RowParams<'_>,
) -> Result<()> {
    let mb_w = params.mb_w;
    let y_stride = params.y_stride;
    let uv_stride = params.uv_stride;
    let simd_level = params.simd_level;
    let mut left_bmodes = [0u8; 4];
    let mut left_nz = [0u8; 9];
    let mut p0_loc = *p0;
    let mut tok_loc = *tok;
    row_mb_info.clear();

    let top_y_opt = if mb_y > 0 { Some(&top_y[..]) } else { None };
    let top_u_opt = if mb_y > 0 { Some(&top_u[..]) } else { None };
    let top_v_opt = if mb_y > 0 { Some(&top_v[..]) } else { None };
    let mut coeffs = [0i16; 16];
    let mut y2_q = [0i16; 16];
    let mut dc_vals = [0i16; 16];

    for mb_x in 0..mb_w {
        let seg_id = if params.seg_enabled && params.update_seg_map {
            usize::from(p0_loc.read_tree(&SEGMENT_TREE, &params.seg_probs))
        } else {
            0
        };
        let skip = if params.mb_no_skip_coeff {
            p0_loc.read_bit(params.prob_skip_false) != 0
        } else {
            false
        };
        let y_mode = p0_loc.read_tree(&KF_YMODE_TREE, &KF_YMODE_PROBS);

        let sub_modes = if y_mode == 4 {
            decode_i4x4_sub_modes(
                &mut p0_loc,
                &mut top_bmodes[mb_x * 4..mb_x * 4 + 4],
                &mut left_bmodes,
            )
        } else {
            let mapped = match y_mode {
                0 => 0,
                1 => 2,
                2 => 3,
                _ => 1,
            };
            top_bmodes[mb_x * 4..mb_x * 4 + 4].fill(mapped);
            left_bmodes.fill(mapped);
            [0u8; 16]
        };
        let uv_mode = p0_loc.read_tree(&UV_MODE_TREE, &KF_UV_MODE_PROBS);

        let q = params.quants[seg_id];
        let mut t_nz = top_nz[mb_x];
        let mut has_coeffs = if y_mode == 4 {
            decode_i4x4_y_mb(
                &mut tok_loc,
                y_plane,
                y_stride,
                mb_x,
                y_base,
                mb_w,
                top_y_opt,
                skip,
                q,
                params.p_y1_dc,
                &sub_modes,
                &mut t_nz,
                &mut left_nz,
                &mut coeffs,
                simd_level,
            )
        } else {
            decode_i16_y_mb(
                &mut tok_loc,
                y_plane,
                y_stride,
                mb_x,
                y_base,
                top_y_opt,
                y_mode,
                skip,
                q,
                params,
                &mut t_nz,
                &mut left_nz,
                &mut y2_q,
                &mut dc_vals,
                &mut coeffs,
            )
        };

        predict_nxn_row::<8>(uv_mode, u_plane, uv_stride, mb_x * 8, uv_base, top_u_opt);
        predict_nxn_row::<8>(uv_mode, v_plane, uv_stride, mb_x * 8, uv_base, top_v_opt);
        if skip {
            t_nz[4..8].fill(0);
            left_nz[4..8].fill(0);
        } else {
            for (plane, nz_off) in [(&mut *u_plane, 4usize), (&mut *v_plane, 6usize)] {
                for sy in 0..2 {
                    for sx in 0..2 {
                        let ctx = usize::from(t_nz[nz_off + sx] + left_nz[nz_off + sy]).min(2);
                        let eob = if tok_loc.read_bit(params.p_uv[ctx * 11]) == 0 {
                            0
                        } else {
                            decode_coeffs_body::<0>(
                                &mut tok_loc,
                                params.p_uv,
                                ctx,
                                q.uv_dc,
                                q.uv_ac,
                                &mut coeffs,
                            )
                        };
                        let nz = u8::from(eob > 0);
                        t_nz[nz_off + sx] = nz;
                        left_nz[nz_off + sy] = nz;
                        if eob == 1 {
                            has_coeffs = true;
                            let bx = mb_x * 8 + sx * 4;
                            let by = uv_base + sy * 4;
                            add_dc4x4(coeffs[0], &mut plane[by * uv_stride + bx..], uv_stride);
                        } else if eob > 1 {
                            has_coeffs = true;
                            let bx = mb_x * 8 + sx * 4;
                            let by = uv_base + sy * 4;
                            idct4x4_add_non_dc(
                                &coeffs,
                                &mut plane[by * uv_stride + bx..],
                                uv_stride,
                                simd_level,
                            );
                        }
                    }
                }
            }
        }
        top_nz[mb_x] = t_nz;

        let base_lf = if params.seg_enabled {
            if params.seg_abs {
                params.seg_lf_deltas[seg_id]
            } else {
                params.lf_level + params.seg_lf_deltas[seg_id]
            }
        } else {
            params.lf_level
        };
        let mb_lf = if params.lf_delta_enabled {
            base_lf
                + params.ref_lf_deltas[0]
                + if y_mode == 4 {
                    params.mode_lf_deltas[0]
                } else {
                    0
                }
        } else {
            base_lf
        };
        let eff_lf = if mb_lf <= 0 {
            0
        } else {
            mb_lf.clamp(0, 63) as u8
        };
        row_mb_info.push(MbLoopInfo {
            level: eff_lf,
            filter_inner: has_coeffs || y_mode == 4,
        });
    }

    p0_loc.check_eof()?;
    tok_loc.check_eof()?;
    *p0 = p0_loc;
    *tok = tok_loc;

    if mb_y + 1 < params.mb_h {
        top_y.copy_from_slice(&y_plane[(y_base + 15) * y_stride..(y_base + 16) * y_stride]);
        top_u.copy_from_slice(&u_plane[(uv_base + 7) * uv_stride..(uv_base + 8) * uv_stride]);
        top_v.copy_from_slice(&v_plane[(uv_base + 7) * uv_stride..(uv_base + 8) * uv_stride]);
    }
    Ok(())
}

fn decode_vp8_core<'a>(
    data: &'a [u8],
    bypass_loop_filter: bool,
    packed: Option<(Option<&'a [u8]>, usize, bool)>,
) -> Result<(u32, u32, DecodeTarget<'a>)> {
    let hdr = parse_vp8_header(data)?;
    let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
    let first_part_len = (tag >> 5) as usize;
    let part0_end = 10usize
        .checked_add(first_part_len)
        .ok_or(WebpError::InvalidBitstream("VP8 first partition overflow"))?;
    let mut p0 = Vp8BitReader::new(&data[10..part0_end])?;

    let _color_space = p0.read_bit(128);
    let _clamping_type = p0.read_bit(128);

    let mut seg_enabled = false;
    let mut update_seg_map = false;
    let mut seg_abs = false;
    let mut seg_quant_deltas = [0i32; 4];
    let mut seg_lf_deltas = [0i32; 4];
    let mut seg_probs = [255u8; 3];
    if p0.read_flag() {
        seg_enabled = true;
        update_seg_map = p0.read_flag();
        let update_data = p0.read_flag();
        if update_data {
            seg_abs = p0.read_flag();
            for q in &mut seg_quant_deltas {
                if p0.read_flag() {
                    *q = p0.read_signed(7);
                }
            }
            for lf in &mut seg_lf_deltas {
                if p0.read_flag() {
                    *lf = p0.read_signed(6);
                }
            }
        }
        if update_seg_map {
            for p in &mut seg_probs {
                *p = if p0.read_flag() {
                    p0.read_literal(8) as u8
                } else {
                    255
                };
            }
        }
    }

    let filter_type = p0.read_bit(128);
    let lf_level = p0.read_literal(6) as i32;
    let sharpness = p0.read_literal(3) as u8;

    let mut lf_delta_enabled = false;
    let mut ref_lf_deltas = [0i32; 4];
    let mut mode_lf_deltas = [0i32; 4];
    if p0.read_flag() {
        lf_delta_enabled = true;
        if p0.read_flag() {
            for d in &mut ref_lf_deltas {
                if p0.read_flag() {
                    *d = p0.read_signed(6);
                }
            }
            for d in &mut mode_lf_deltas {
                if p0.read_flag() {
                    *d = p0.read_signed(6);
                }
            }
        }
    }

    let log2_parts = p0.read_literal(2) as usize;
    let num_parts = 1usize << log2_parts;
    let mut token_offset = part0_end;
    let part_header_bytes = 3 * (num_parts - 1);
    let mut part_pos = token_offset
        .checked_add(part_header_bytes)
        .ok_or(WebpError::InvalidBitstream("VP8 partition offset overflow"))?;
    if part_pos >= data.len() {
        return Err(WebpError::InvalidBitstream(
            "truncated VP8 DCT partition table",
        ));
    }
    let mut token_readers = Vec::with_capacity(num_parts);
    for _ in 0..(num_parts - 1) {
        let sz = usize::from(data[token_offset])
            | (usize::from(data[token_offset + 1]) << 8)
            | (usize::from(data[token_offset + 2]) << 16);
        token_offset += 3;
        let next_pos = part_pos
            .checked_add(sz)
            .ok_or(WebpError::InvalidBitstream("VP8 DCT partition overflow"))?;
        if next_pos > data.len() {
            return Err(WebpError::InvalidBitstream(
                "VP8 DCT partition extends past end",
            ));
        }
        token_readers.push(Vp8BitReader::new(&data[part_pos..next_pos])?);
        part_pos = next_pos;
    }
    token_readers.push(Vp8BitReader::new(&data[part_pos..])?);

    let y_ac_qi = p0.read_literal(7) as i32;
    let y_dc_delta = if p0.read_flag() { p0.read_signed(4) } else { 0 };
    let y2_dc_delta = if p0.read_flag() { p0.read_signed(4) } else { 0 };
    let y2_ac_delta = if p0.read_flag() { p0.read_signed(4) } else { 0 };
    let uv_dc_delta = if p0.read_flag() { p0.read_signed(4) } else { 0 };
    let uv_ac_delta = if p0.read_flag() { p0.read_signed(4) } else { 0 };
    let _refresh_entropy_probs = p0.read_flag();

    let mut quants = [build_segment_quant(
        y_ac_qi,
        y_dc_delta,
        y2_dc_delta,
        y2_ac_delta,
        uv_dc_delta,
        uv_ac_delta,
    ); 4];
    if seg_enabled {
        for s in 0..4 {
            let base_q = if seg_abs {
                seg_quant_deltas[s]
            } else {
                y_ac_qi + seg_quant_deltas[s]
            };
            quants[s] = build_segment_quant(
                base_q,
                y_dc_delta,
                y2_dc_delta,
                y2_ac_delta,
                uv_dc_delta,
                uv_ac_delta,
            );
        }
    }

    let mut coeff_probs = DEFAULT_COEFF_PROBS;
    for (idx, &upd_p) in COEFF_UPDATE_PROBS.iter().enumerate() {
        if p0.read_bit(upd_p) != 0 {
            coeff_probs[idx] = p0.read_literal(8) as u8;
        }
    }

    let mb_no_skip_coeff = p0.read_flag();
    let prob_skip_false = if mb_no_skip_coeff {
        p0.read_literal(8) as u8
    } else {
        0
    };
    p0.check_eof()?;

    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;
    let simd_level = SimdLevel::detect();

    let mut target = match packed {
        None => DecodeTarget::Yuv {
            y: vec![0u8; y_stride * mb_h * 16],
            u: vec![128u8; uv_stride * mb_h * 8],
            v: vec![128u8; uv_stride * mb_h * 8],
        },
        Some((alpha, bpp, fancy_upsampling)) => {
            let pixel_count = w
                .checked_mul(h)
                .ok_or(WebpError::AllocationLimitExceeded("pixel count overflow"))?;
            let out_len = pixel_count
                .checked_mul(bpp)
                .ok_or(WebpError::AllocationLimitExceeded("output buffer overflow"))?;
            DecodeTarget::Packed {
                y_ring: vec![0u8; y_stride * 24],
                u_ring: vec![128u8; uv_stride * 14],
                v_ring: vec![128u8; uv_stride * 14],
                out: vec![0u8; out_len],
                alpha,
                bpp,
                fancy_upsampling,
                u_exp: vec![0u8; w],
                v_exp: vec![0u8; w],
            }
        }
    };

    let mut top_bmodes = vec![0u8; mb_w * 4];
    let mut top_nz = vec![[0u8; 9]; mb_w];
    let mut top_y = vec![0u8; y_stride];
    let mut top_u = vec![128u8; uv_stride];
    let mut top_v = vec![128u8; uv_stride];
    let mut row_mb_info = Vec::with_capacity(mb_w);

    let row_params = Vp8RowParams {
        mb_w,
        mb_h,
        y_stride,
        uv_stride,
        seg_enabled,
        update_seg_map,
        seg_probs,
        seg_abs,
        seg_lf_deltas,
        mb_no_skip_coeff,
        prob_skip_false,
        quants,
        p_y1_no_dc: (&coeff_probs[0..264]).try_into().unwrap(),
        p_y2: (&coeff_probs[264..528]).try_into().unwrap(),
        p_uv: (&coeff_probs[528..792]).try_into().unwrap(),
        p_y1_dc: (&coeff_probs[792..1056]).try_into().unwrap(),
        lf_level,
        lf_delta_enabled,
        ref_lf_deltas,
        mode_lf_deltas,
        simd_level,
    };

    for mb_y in 0..mb_h {
        let (y_plane, u_plane, v_plane, y_base, uv_base) = match &mut target {
            DecodeTarget::Yuv { y, u, v } => (
                y.as_mut_slice(),
                u.as_mut_slice(),
                v.as_mut_slice(),
                mb_y * 16,
                mb_y * 8,
            ),
            DecodeTarget::Packed {
                y_ring,
                u_ring,
                v_ring,
                ..
            } => {
                if mb_y > 0 {
                    y_ring.copy_within(16 * y_stride..24 * y_stride, 0);
                    u_ring.copy_within(8 * uv_stride..14 * uv_stride, 0);
                    v_ring.copy_within(8 * uv_stride..14 * uv_stride, 0);
                }
                (
                    y_ring.as_mut_slice(),
                    u_ring.as_mut_slice(),
                    v_ring.as_mut_slice(),
                    8,
                    6,
                )
            }
        };

        decode_vp8_mb_row(
            &mut p0,
            &mut token_readers[mb_y % num_parts],
            mb_y,
            y_base,
            uv_base,
            y_plane,
            u_plane,
            v_plane,
            &mut top_bmodes,
            &mut top_nz,
            &mut top_y,
            &mut top_u,
            &mut top_v,
            &mut row_mb_info,
            &row_params,
        )?;

        if !bypass_loop_filter && lf_level > 0 {
            filter_mb_row(
                y_plane,
                u_plane,
                v_plane,
                y_stride,
                uv_stride,
                y_base,
                uv_base,
                mb_y,
                mb_w,
                filter_type != 0,
                sharpness,
                &row_mb_info,
                simd_level,
            );
        }

        if let DecodeTarget::Packed {
            y_ring,
            u_ring,
            v_ring,
            out,
            alpha,
            bpp,
            fancy_upsampling,
            u_exp,
            v_exp,
        } = &mut target
        {
            emit_vp8_packed_rows(
                mb_y,
                mb_h,
                h,
                w,
                uv_w,
                uv_h,
                y_stride,
                uv_stride,
                y_ring,
                u_ring,
                v_ring,
                *alpha,
                *bpp,
                *fancy_upsampling,
                u_exp,
                v_exp,
                out,
                simd_level,
            );
        }
    }

    p0.check_eof()?;
    for tok in &token_readers {
        tok.check_eof()?;
    }
    Ok((hdr.width, hdr.height, target))
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn emit_vp8_packed_rows(
    mb_y: usize,
    mb_h: usize,
    h: usize,
    w: usize,
    uv_w: usize,
    uv_h: usize,
    y_stride: usize,
    uv_stride: usize,
    y_ring: &[u8],
    u_ring: &[u8],
    v_ring: &[u8],
    alpha: Option<&[u8]>,
    bpp: usize,
    fancy_upsampling: bool,
    u_exp: &mut [u8],
    v_exp: &mut [u8],
    out: &mut [u8],
    simd_level: SimdLevel,
) {
    let emit_start = if mb_y == 0 { 0 } else { mb_y * 16 - 8 };
    let emit_end = if mb_y + 1 < mb_h {
        (mb_y * 16 + 8).min(h)
    } else {
        h
    };
    let y_origin = if mb_y == 0 { 0usize } else { mb_y * 16 - 8 };
    let y_ring_off = if mb_y == 0 { 8usize } else { 0usize };
    let cy_origin = if mb_y == 0 { 0usize } else { mb_y * 8 - 6 };
    let cy_ring_off = if mb_y == 0 { 6usize } else { 0usize };

    for r in emit_start..emit_end {
        let ry = y_ring_off + (r - y_origin);
        let y_row = &y_ring[ry * y_stride..ry * y_stride + w];
        let global_cy = r >> 1;
        let cy_idx = cy_ring_off + (global_cy - cy_origin);
        let u_cur = &u_ring[cy_idx * uv_stride..cy_idx * uv_stride + uv_w];
        let v_cur = &v_ring[cy_idx * uv_stride..cy_idx * uv_stride + uv_w];
        let global_near = if (r & 1) == 0 {
            global_cy.saturating_sub(1)
        } else {
            (global_cy + 1).min(uv_h - 1)
        };
        let near_idx = cy_ring_off + (global_near - cy_origin);
        let u_near = &u_ring[near_idx * uv_stride..near_idx * uv_stride + uv_w];
        let v_near = &v_ring[near_idx * uv_stride..near_idx * uv_stride + uv_w];
        let a_row = alpha.map(|a| &a[r * w..(r + 1) * w]);
        upsample_and_yuv_to_packed_row(
            y_row,
            u_cur,
            u_near,
            v_cur,
            v_near,
            a_row,
            u_exp,
            v_exp,
            &mut out[r * w * bpp..(r + 1) * w * bpp],
            bpp,
            fancy_upsampling,
            simd_level,
        );
    }
}

/// Decode a lossy `VP8` bitstream into a planar [`Yuv420Frame`].
pub fn decode_vp8_yuv(data: &[u8], bypass_loop_filter: bool) -> Result<Yuv420Frame> {
    let (width, height, target) = decode_vp8_core(data, bypass_loop_filter, None)?;
    let mb_w = (width as usize).div_ceil(16);
    match target {
        DecodeTarget::Yuv { y, u, v } => Ok(Yuv420Frame {
            width,
            height,
            y,
            y_stride: mb_w * 16,
            u,
            v,
            uv_stride: mb_w * 8,
        }),
        DecodeTarget::Packed { .. } => unreachable!(),
    }
}

pub(crate) fn decode_vp8_to_packed(
    data: &[u8],
    alpha: Option<&[u8]>,
    bpp: usize,
    bypass_loop_filter: bool,
    fancy_upsampling: bool,
) -> Result<(u32, u32, Vec<u8>)> {
    let (width, height, target) = decode_vp8_core(
        data,
        bypass_loop_filter,
        Some((alpha, bpp, fancy_upsampling)),
    )?;
    match target {
        DecodeTarget::Packed { out, .. } => Ok((width, height, out)),
        DecodeTarget::Yuv { .. } => unreachable!(),
    }
}

/// Decode a lossy `VP8` bitstream directly to packed `RGB` bytes.
pub fn decode_vp8_rgb(
    data: &[u8],
    bypass_loop_filter: bool,
    fancy_upsampling: bool,
) -> Result<(u32, u32, Vec<u8>)> {
    decode_vp8_to_packed(data, None, 3, bypass_loop_filter, fancy_upsampling)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

fn quality_to_qindex(quality: f32) -> Result<i32> {
    if !quality.is_finite() || !(0.0..=100.0).contains(&quality) {
        return Err(WebpError::InvalidInput(
            "VP8 quality must be in 0.0..=100.0",
        ));
    }
    let c = f64::from(quality) / 100.0;
    let linear_c = if quality < 75.0 {
        c * (2.0 / 3.0)
    } else {
        2.0 * c - 1.0
    };
    let q = (127.0 * (1.0 - linear_c.powf(0.47))).round() as i32;
    Ok(q.clamp(0, 127))
}

#[derive(Clone, Copy)]
struct RecipQuant {
    q: i32,
    bias: i32,
    recip: u64,
}

impl RecipQuant {
    #[inline]
    fn new_dc(q: i32) -> Self {
        let qu = q.max(1) as u64;
        Self {
            q,
            bias: q / 2,
            recip: ((1u64 << 28) / qu) + u64::from(qu != 1),
        }
    }

    #[inline]
    fn new_ac(q: i32) -> Self {
        let qu = q.max(1) as u64;
        Self {
            q,
            bias: (q * 7) / 16,
            recip: ((1u64 << 28) / qu) + u64::from(qu != 1),
        }
    }

    #[inline]
    fn new_uv_ac(q: i32) -> Self {
        let qu = q.max(1) as u64;
        Self {
            q,
            bias: (q * 3) / 8,
            recip: ((1u64 << 28) / qu) + u64::from(qu != 1),
        }
    }

    #[inline]
    fn quant(&self, abs_c: i32) -> i32 {
        if abs_c <= self.bias {
            0
        } else {
            (((abs_c + self.bias) as u64 * self.recip) >> 28) as i32
        }
    }
}

fn quantize_block(
    dct: &[i32; 16],
    dc_q: RecipQuant,
    ac_q: RecipQuant,
    first_coeff: usize,
    q_out: &mut [i16; 16],
    deq_out: &mut [i16; 16],
) -> (usize, u64) {
    *q_out = [0i16; 16];
    *deq_out = [0i16; 16];
    let mut eob = first_coeff;
    let mut nz = 0u64;
    for (n, &idx) in ZIGZAG.iter().enumerate().skip(first_coeff) {
        let rq = if n == 0 { dc_q } else { ac_q };
        let c = dct[idx];
        let qv = rq.quant(c.abs());
        if qv != 0 {
            let signed = if c < 0 { -qv } else { qv };
            let clamped = signed.clamp(-2047, 2047);
            q_out[idx] = clamped as i16;
            deq_out[idx] = (clamped * rq.q) as i16;
            eob = n + 1;
            nz += 1;
        }
    }
    (eob, nz)
}

fn quantize_ac_rd(
    dct: &[i32; 16],
    dc_q: RecipQuant,
    ac_q: RecipQuant,
    first_coeff: usize,
    q_out: &mut [i16; 16],
    deq_out: &mut [i16; 16],
) -> (usize, u64) {
    quantize_block(dct, dc_q, ac_q, first_coeff, q_out, deq_out)
}

#[inline]
fn sse_8x8(a: &[u8; 64], b: &[u8; 64]) -> u64 {
    u64::from(vp8_sse4x4(&a[0..], 8, &b[0..], 8))
        + u64::from(vp8_sse4x4(&a[4..], 8, &b[4..], 8))
        + u64::from(vp8_sse4x4(&a[32..], 8, &b[32..], 8))
        + u64::from(vp8_sse4x4(&a[36..], 8, &b[36..], 8))
}

fn write_cat(writer: &mut Vp8BitWriter, probs: &[u8], val: i32) {
    let n = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        let shift = n - 1 - i;
        writer.write_bit(((val >> shift) & 1) as u8, p);
    }
}

fn encode_coeffs(
    writer: &mut Vp8BitWriter,
    coeff_probs: &[u8; 1056],
    plane_type: usize,
    first_coeff: usize,
    init_ctx: usize,
    q_vals: &[i16; 16],
    eob: usize,
) {
    let mut n = first_coeff;
    let mut ctx = init_ctx;
    let mut skip_eob = false;

    while n < eob {
        let band = COEFF_BANDS[n];
        let base_idx = coeff_prob_idx(plane_type, band, ctx, 0);
        let probs = &coeff_probs[base_idx..base_idx + 11];
        let v = i32::from(q_vals[ZIGZAG[n]]);

        if v == 0 {
            if !skip_eob {
                writer.write_bit(1, probs[0]); // not EOB
            }
            writer.write_bit(0, probs[1]); // DCT_0
            skip_eob = true;
            ctx = 0;
            n += 1;
            continue;
        }

        if !skip_eob {
            writer.write_bit(1, probs[0]); // not EOB
        }
        writer.write_bit(1, probs[1]); // non-zero
        skip_eob = false;

        let mag = v.abs();
        if mag == 1 {
            writer.write_bit(0, probs[2]);
            ctx = 1;
        } else {
            writer.write_bit(1, probs[2]);
            if mag <= 4 {
                writer.write_bit(0, probs[3]);
                if mag == 2 {
                    writer.write_bit(0, probs[4]);
                } else {
                    writer.write_bit(1, probs[4]);
                    writer.write_bit(u8::from(mag == 4), probs[5]);
                }
            } else {
                writer.write_bit(1, probs[3]);
                if mag < 11 {
                    writer.write_bit(0, probs[6]);
                    if mag < 7 {
                        writer.write_bit(0, probs[7]);
                        write_cat(writer, &CAT1_PROBS, mag - 5);
                    } else {
                        writer.write_bit(1, probs[7]);
                        write_cat(writer, &CAT2_PROBS, mag - 7);
                    }
                } else {
                    writer.write_bit(1, probs[6]);
                    if mag < 35 {
                        writer.write_bit(0, probs[8]);
                        if mag < 19 {
                            writer.write_bit(0, probs[9]);
                            write_cat(writer, &CAT3_PROBS, mag - 11);
                        } else {
                            writer.write_bit(1, probs[9]);
                            write_cat(writer, &CAT4_PROBS, mag - 19);
                        }
                    } else {
                        writer.write_bit(1, probs[8]);
                        if mag < 67 {
                            writer.write_bit(0, probs[10]);
                            write_cat(writer, &CAT5_PROBS, mag - 35);
                        } else {
                            writer.write_bit(1, probs[10]);
                            write_cat(writer, &CAT6_PROBS, mag - 67);
                        }
                    }
                }
            }
            ctx = 2;
        }
        writer.write_bit(u8::from(v < 0), 128);
        n += 1;
    }
    if n < 16 {
        let band = COEFF_BANDS[n];
        let p0 = coeff_probs[coeff_prob_idx(plane_type, band, ctx, 0)];
        writer.write_bit(0, p0); // EOB
    }
}

fn count_coeffs(
    counts: &mut [[u32; 2]; 1056],
    plane_type: usize,
    first_coeff: usize,
    init_ctx: usize,
    q_vals: &[i16; 16],
    eob: usize,
) {
    let mut n = first_coeff;
    let mut ctx = init_ctx;
    let mut skip_eob = false;
    while n < eob {
        let band = COEFF_BANDS[n];
        let base = coeff_prob_idx(plane_type, band, ctx, 0);
        let v = i32::from(q_vals[ZIGZAG[n]]);
        if !skip_eob {
            counts[base][1] += 1;
        }
        if v == 0 {
            counts[base + 1][0] += 1;
            skip_eob = true;
            ctx = 0;
            n += 1;
            continue;
        }
        counts[base + 1][1] += 1;
        skip_eob = false;
        let mag = v.abs();
        if mag == 1 {
            counts[base + 2][0] += 1;
            ctx = 1;
        } else {
            counts[base + 2][1] += 1;
            if mag <= 4 {
                counts[base + 3][0] += 1;
                if mag == 2 {
                    counts[base + 4][0] += 1;
                } else {
                    counts[base + 4][1] += 1;
                    counts[base + 5][usize::from(mag == 4)] += 1;
                }
            } else {
                counts[base + 3][1] += 1;
                if mag < 11 {
                    counts[base + 6][0] += 1;
                    counts[base + 7][usize::from(mag >= 7)] += 1;
                } else {
                    counts[base + 6][1] += 1;
                    if mag < 35 {
                        counts[base + 8][0] += 1;
                        counts[base + 9][usize::from(mag >= 19)] += 1;
                    } else {
                        counts[base + 8][1] += 1;
                        counts[base + 10][usize::from(mag >= 67)] += 1;
                    }
                }
            }
            ctx = 2;
        }
        n += 1;
    }
    if n < 16 {
        let band = COEFF_BANDS[n];
        let base = coeff_prob_idx(plane_type, band, ctx, 0);
        counts[base][0] += 1;
    }
}

struct EncodedMb {
    seg_id: u8,
    y_mode: u8,
    sub_modes: [u8; 16],
    uv_mode: u8,
    skip: bool,
    y2_q: [i16; 16],
    y2_eob: usize,
    y_q: [[i16; 16]; 16],
    y_eob: [usize; 16],
    uv_q: [[i16; 16]; 8],
    uv_eob: [usize; 8],
}

/// Encode a planar [`Yuv420Frame`] into a raw `VP8` keyframe bitstream.
#[allow(clippy::many_single_char_names)]
pub fn encode_vp8_yuv(yuv: &Yuv420Frame, config: &Vp8EncodeConfig) -> Result<Vec<u8>> {
    validate_yuv_frame(yuv)?;
    if yuv.width == 0 || yuv.height == 0 || yuv.width > 16_383 || yuv.height > 16_383 {
        return Err(WebpError::InvalidInput(
            "VP8 dimensions must be in 1..=16383",
        ));
    }
    let q_idx = quality_to_qindex(config.quality)?;
    let w = yuv.width as usize;
    let h = yuv.height as usize;
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let y_stride = mb_w * 16;
    let uv_stride = mb_w * 8;
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let simd_level = SimdLevel::detect();

    // Pad source planes by replicating border pixels to macroblock multiples.
    let mut src_y = vec![0u8; y_stride * mb_h * 16];
    for r in 0..(mb_h * 16) {
        let sy = r.min(h - 1);
        let row_src = &yuv.y[sy * yuv.y_stride..sy * yuv.y_stride + w];
        src_y[r * y_stride..r * y_stride + w].copy_from_slice(row_src);
        src_y[r * y_stride + w..r * y_stride + y_stride].fill(row_src[w - 1]);
    }
    let mut src_u = vec![128u8; uv_stride * mb_h * 8];
    let mut src_v = vec![128u8; uv_stride * mb_h * 8];
    for r in 0..(mb_h * 8) {
        let sy = r.min(uv_h - 1);
        let u_row = &yuv.u[sy * yuv.uv_stride..sy * yuv.uv_stride + uv_w];
        let v_row = &yuv.v[sy * yuv.uv_stride..sy * yuv.uv_stride + uv_w];
        src_u[r * uv_stride..r * uv_stride + uv_w].copy_from_slice(u_row);
        src_u[r * uv_stride + uv_w..r * uv_stride + uv_stride].fill(u_row[uv_w - 1]);
        src_v[r * uv_stride..r * uv_stride + uv_w].copy_from_slice(v_row);
        src_v[r * uv_stride + uv_w..r * uv_stride + uv_stride].fill(v_row[uv_w - 1]);
    }

    let uv_dc_delta = if q_idx >= 16 {
        -10i32
    } else if q_idx >= 8 {
        -5i32
    } else {
        0
    };
    let uv_ac_delta = if q_idx >= 12 { -4i32 } else { 0 };
    let num_mbs = mb_w * mb_h;
    let seg_enabled = num_mbs >= 16 && (8..=120).contains(&q_idx);
    let seg_q = [
        q_idx.clamp(0, 127),
        (q_idx - q_idx / 11).clamp(0, 127),
        (q_idx - q_idx / 4).clamp(0, 127),
        ((q_idx * 2) / 3).clamp(0, 127),
    ];
    let seg_lf = if config.use_loop_filter && q_idx >= 8 {
        [
            ((q_idx * 41) / 127).clamp(1, 63),
            ((q_idx * 34) / 127).clamp(1, 63),
            ((q_idx * 78) / 127).clamp(1, 63),
            ((q_idx * 68) / 127).clamp(1, 63),
        ]
    } else {
        [0; 4]
    };
    let lf_level = if config.use_loop_filter && q_idx >= 8 {
        ((q_idx * 75) / 127).clamp(1, 63) as u8
    } else {
        0
    };

    let mut mb_acts = Vec::with_capacity(num_mbs);
    if seg_enabled {
        for mb_y in 0..mb_h {
            let y0 = mb_y * 16;
            for mb_x in 0..mb_w {
                let x0 = mb_x * 16;
                let mut act = 0u32;
                for r in (1..15usize).step_by(2) {
                    let row = (y0 + r) * y_stride + x0;
                    let top = row - y_stride;
                    let bot = row + y_stride;
                    for c in (1..15usize).step_by(2) {
                        let p = i32::from(src_y[row + c]);
                        let dx =
                            2 * p - i32::from(src_y[row + c - 1]) - i32::from(src_y[row + c + 1]);
                        let dy = 2 * p - i32::from(src_y[top + c]) - i32::from(src_y[bot + c]);
                        act += dx.unsigned_abs() + dy.unsigned_abs();
                    }
                }
                mb_acts.push(act);
            }
        }
    }
    let mut seg_ids = vec![0u8; num_mbs];
    let mut seg_counts = [0usize; 4];
    if seg_enabled {
        let mut sorted = mb_acts.clone();
        sorted.sort_unstable();
        let p35 = sorted[(num_mbs * 35) / 100];
        let p68 = sorted[(num_mbs * 68) / 100];
        let p88 = sorted[(num_mbs * 88) / 100];
        let t3 = p35.clamp(140, 650);
        let t2 = p68.max(t3 + 90).clamp(260, 1250);
        let t1 = p88.max(t2 + 140).clamp(500, 2200);
        for (i, &act) in mb_acts.iter().enumerate() {
            let s = if act <= t3 {
                3u8
            } else if act <= t2 {
                2u8
            } else {
                u8::from(act <= t1)
            };
            seg_ids[i] = s;
            seg_counts[usize::from(s)] += 1;
        }
    } else {
        seg_counts[0] = num_mbs;
    }

    let seg_quants: [_; 4] = std::array::from_fn(|s| {
        let qi = if seg_enabled { seg_q[s] } else { q_idx };
        let q = build_segment_quant(qi, 0, 0, 0, uv_dc_delta, uv_ac_delta);
        (
            q,
            RecipQuant::new_dc(q.y1_dc),
            RecipQuant::new_ac(q.y1_ac),
            RecipQuant::new_dc(q.y2_dc),
            RecipQuant::new_dc(q.y2_ac),
            RecipQuant::new_dc(q.uv_dc),
            RecipQuant::new_uv_ac(q.uv_ac),
            ((q.y1_ac * q.y1_ac) / 10).max(4) as u64,
            ((q.uv_ac * q.uv_ac) / 10).max(4) as u64,
        )
    });

    let mut rec_y = vec![0u8; y_stride * mb_h * 16];
    let mut rec_u = vec![128u8; uv_stride * mb_h * 8];
    let mut rec_v = vec![128u8; uv_stride * mb_h * 8];

    let mut mbs = Vec::with_capacity(mb_w * mb_h);
    let mut skip_true_count = 0usize;
    let mut top_bmodes = vec![0u8; mb_w * 4];

    // Pass 1: Mode decision + transform + quantize + exact reconstruction.
    for mb_y in 0..mb_h {
        let mut left_bmodes = [0u8; 4];
        for mb_x in 0..mb_w {
            let seg_id = seg_ids[mb_y * mb_w + mb_x];
            let (_, rq_y1_dc, rq_y1_ac, rq_y2_dc, rq_y2_ac, rq_uv_dc, rq_uv_ac, lambda, uv_lambda) =
                seg_quants[usize::from(seg_id)];
            let x0 = mb_x * 16;
            let y0 = mb_y * 16;

            let mut src16 = [0u8; 256];
            for r in 0..16 {
                src16[r * 16..r * 16 + 16].copy_from_slice(
                    &src_y[(y0 + r) * y_stride + x0..(y0 + r) * y_stride + x0 + 16],
                );
            }

            let mut top16 = [127u8; 16];
            let mut left16 = [129u8; 16];
            if y0 > 0 {
                top16.copy_from_slice(
                    &rec_y[(y0 - 1) * y_stride + x0..(y0 - 1) * y_stride + x0 + 16],
                );
            }
            if x0 > 0 {
                for r in 0..16 {
                    left16[r] = rec_y[(y0 + r) * y_stride + x0 - 1];
                }
            }
            let top_left16 = if y0 == 0 {
                127i32
            } else if x0 == 0 {
                129i32
            } else {
                i32::from(rec_y[(y0 - 1) * y_stride + x0 - 1])
            };

            let y16_mode_costs = [3u64, 4, 4, 2];
            let mut preds16 = [[0u8; 256]; 4];
            let mut mode_order = [(0u64, 0usize); 4];
            for mode in 0..4usize {
                predict_nxn_buf(
                    mode as u8,
                    16,
                    y0 > 0,
                    x0 > 0,
                    &top16,
                    &left16,
                    top_left16,
                    &mut preds16[mode],
                );
                let pred_sse = u64::from(vp8_sse16x16(&src16, 16, &preds16[mode], 16));
                mode_order[mode] = (pred_sse + lambda * y16_mode_costs[mode], mode);
            }
            mode_order.sort_unstable_by_key(|&(s, _)| s);
            let y16_evals = if mode_order[0].0.saturating_mul(5) < mode_order[1].0.saturating_mul(4)
            {
                1
            } else {
                2
            };

            let mut best_16_mode = 0u8;
            let mut best_16_score = u64::MAX;
            let mut best_16_dist = u64::MAX;
            let mut best_16_y2_q = [0i16; 16];
            let mut best_16_y2_eob = 0usize;
            let mut best_16_y_q = [[0i16; 16]; 16];
            let mut best_16_y_eob = [1usize; 16];
            let mut best_16_recon = [0u8; 256];

            for &(_, m_idx) in &mode_order[..y16_evals] {
                let mode = m_idx as u8;
                let pred = &preds16[m_idx];
                let mut dc_block = [0i32; 16];
                let mut ac_q = [[0i16; 16]; 16];
                let mut ac_deq = [[0i16; 16]; 16];
                let mut ac_eob = [1usize; 16];
                let mut nz_count = 0u64;

                for sy in 0..4 {
                    for sx in 0..4 {
                        let b_idx = sy * 4 + sx;
                        let off0 = (sy * 4) * 16 + sx * 4;
                        let mut res = [0i32; 16];
                        for r in 0..4 {
                            let ro = off0 + r * 16;
                            for c in 0..4 {
                                res[r * 4 + c] = i32::from(src16[ro + c]) - i32::from(pred[ro + c]);
                            }
                        }
                        let mut dct = [0i32; 16];
                        vp8_fdct4x4(&res, &mut dct);
                        dc_block[b_idx] = dct[0];
                        let (eb, bnz) = quantize_ac_rd(
                            &dct,
                            rq_y1_dc,
                            rq_y1_ac,
                            1,
                            &mut ac_q[b_idx],
                            &mut ac_deq[b_idx],
                        );
                        ac_eob[b_idx] = eb;
                        nz_count += bnz;
                    }
                }
                let mut y2_wht = [0i32; 16];
                fwht4x4(&dc_block, &mut y2_wht);
                let mut y2_q = [0i16; 16];
                let mut y2_deq = [0i16; 16];
                let (y2_eob, y2_nz) =
                    quantize_block(&y2_wht, rq_y2_dc, rq_y2_ac, 0, &mut y2_q, &mut y2_deq);
                nz_count += y2_nz;

                let mut dc_deq = [0i16; 16];
                if y2_eob > 0 {
                    iwht4x4(&y2_deq, &mut dc_deq);
                }

                let mut scratch = *pred;
                for b_idx in 0..16 {
                    ac_deq[b_idx][0] = dc_deq[b_idx];
                    let sx = b_idx & 3;
                    let sy = b_idx >> 2;
                    if ac_eob[b_idx] > 1 || ac_deq[b_idx][0] != 0 {
                        idct4x4_add_fast(
                            &ac_deq[b_idx],
                            ac_eob[b_idx],
                            &mut scratch[sy * 4 * 16 + sx * 4..],
                            16,
                            simd_level,
                        );
                    }
                }
                let dist = u64::from(vp8_sse16x16(&src16, 16, &scratch, 16));
                let score = dist + lambda * (y16_mode_costs[m_idx] + nz_count * 4);
                if score < best_16_score {
                    best_16_score = score;
                    best_16_dist = dist;
                    best_16_mode = mode;
                    best_16_y2_q = y2_q;
                    best_16_y2_eob = y2_eob;
                    best_16_y_q = ac_q;
                    best_16_y_eob = ac_eob;
                    best_16_recon = scratch;
                }
            }

            // Evaluate 4x4 B_PRED mode when non-flat and q_idx < 105.
            let mut use_bpred = false;
            let mut best_b_modes = [0u8; 16];
            let mut best_b_q = [[0i16; 16]; 16];
            let mut best_b_eob = [0usize; 16];
            let mut tile_y = [0u8; 21 * 17];
            if q_idx < 105 && best_16_dist > 0 && best_16_score >= lambda * 10 {
                if y0 == 0 {
                    tile_y[0..21].fill(127);
                } else {
                    tile_y[0] = if x0 == 0 {
                        129
                    } else {
                        rec_y[(y0 - 1) * y_stride + x0 - 1]
                    };
                    tile_y[1..17].copy_from_slice(
                        &rec_y[(y0 - 1) * y_stride + x0..(y0 - 1) * y_stride + x0 + 16],
                    );
                    if mb_x + 1 < mb_w {
                        tile_y[17..21].copy_from_slice(
                            &rec_y[(y0 - 1) * y_stride + x0 + 16..(y0 - 1) * y_stride + x0 + 20],
                        );
                    } else {
                        let edge_top = tile_y[16];
                        tile_y[17..21].fill(edge_top);
                    }
                }
                for r in 0..16 {
                    tile_y[(1 + r) * 21] = if x0 == 0 {
                        129
                    } else {
                        rec_y[(y0 + r) * y_stride + x0 - 1]
                    };
                }

                let mut b_score = lambda * 4;
                for sy in 0..4 {
                    if b_score >= best_16_score {
                        break;
                    }
                    for sx in 0..4 {
                        let b_idx = sy * 4 + sx;
                        let tx = 1 + sx * 4;
                        let ty = 1 + sy * 4;
                        let above_bm = if sy == 0 {
                            top_bmodes[mb_x * 4 + sx]
                        } else {
                            best_b_modes[(sy - 1) * 4 + sx]
                        };
                        let left_bm = if sx == 0 {
                            left_bmodes[sy]
                        } else {
                            best_b_modes[sy * 4 + sx - 1]
                        };
                        let bm_costs =
                            &KF_BMODE_COSTS[usize::from(above_bm) * 10 + usize::from(left_bm)];

                        let mut a = [0u8; 8];
                        a[..4].copy_from_slice(&tile_y[(ty - 1) * 21 + tx..(ty - 1) * 21 + tx + 4]);
                        if sx < 3 {
                            a[4..8].copy_from_slice(
                                &tile_y[(ty - 1) * 21 + tx + 4..(ty - 1) * 21 + tx + 8],
                            );
                        } else {
                            a[4..8].copy_from_slice(&tile_y[17..21]);
                        }
                        let l = [
                            tile_y[ty * 21 + tx - 1],
                            tile_y[(ty + 1) * 21 + tx - 1],
                            tile_y[(ty + 2) * 21 + tx - 1],
                            tile_y[(ty + 3) * 21 + tx - 1],
                        ];
                        let p = tile_y[(ty - 1) * 21 + tx - 1];

                        let mut src4 = [0u8; 16];
                        let off0 = (sy * 4) * 16 + sx * 4;
                        for r in 0..4 {
                            src4[r * 4..r * 4 + 4]
                                .copy_from_slice(&src16[off0 + r * 16..off0 + r * 16 + 4]);
                        }

                        let mut cand_preds = [[0u8; 16]; 10];
                        let mut bm_best1 = (u64::MAX, 0usize);
                        let mut bm_best2 = (u64::MAX, 0usize);
                        for (bm, pred4) in cand_preds.iter_mut().enumerate() {
                            let blk = predict_4x4_blk(bm as u8, a, l, p);
                            *pred4 = [
                                blk[0][0], blk[0][1], blk[0][2], blk[0][3], blk[1][0], blk[1][1],
                                blk[1][2], blk[1][3], blk[2][0], blk[2][1], blk[2][2], blk[2][3],
                                blk[3][0], blk[3][1], blk[3][2], blk[3][3],
                            ];
                            let psse = u64::from(vp8_sse4x4(&src4, 4, pred4, 4))
                                + ((lambda * u64::from(bm_costs[bm])) >> 8);
                            if psse < bm_best1.0 {
                                bm_best2 = bm_best1;
                                bm_best1 = (psse, bm);
                            } else if psse < bm_best2.0 {
                                bm_best2 = (psse, bm);
                            }
                        }

                        let mut best_bm = 0u8;
                        let mut best_bs = u64::MAX;
                        let mut best_bq = [0i16; 16];
                        let mut best_beob = 0usize;
                        let mut best_brec = [0u8; 16];

                        let eval_count = if bm_best2.0
                            < bm_best1.0.saturating_mul(2).saturating_add(lambda * 8)
                        {
                            2
                        } else {
                            1
                        };
                        let cands = [bm_best1.1, bm_best2.1];
                        for &bm_idx in &cands[..eval_count] {
                            let pred4 = &cand_preds[bm_idx];
                            let mut res = [0i32; 16];
                            for k in 0..16 {
                                res[k] = i32::from(src4[k]) - i32::from(pred4[k]);
                            }
                            let mut dct = [0i32; 16];
                            vp8_fdct4x4(&res, &mut dct);
                            let mut qv = [0i16; 16];
                            let mut deqv = [0i16; 16];
                            let (eob, nz) =
                                quantize_ac_rd(&dct, rq_y1_dc, rq_y1_ac, 0, &mut qv, &mut deqv);
                            let mut rec4 = *pred4;
                            if eob > 0 {
                                idct4x4_add_fast(&deqv, eob, &mut rec4, 4, simd_level);
                            }
                            let d = u64::from(vp8_sse4x4(&src4, 4, &rec4, 4));
                            let mode_bits_256 = u64::from(bm_costs[bm_idx]);
                            let s = d + ((lambda * mode_bits_256) >> 8) + lambda * nz * 4;
                            if s < best_bs {
                                best_bs = s;
                                best_bm = bm_idx as u8;
                                best_bq = qv;
                                best_beob = eob;
                                best_brec = rec4;
                            }
                        }

                        for r in 0..4 {
                            tile_y[(ty + r) * 21 + tx..(ty + r) * 21 + tx + 4]
                                .copy_from_slice(&best_brec[r * 4..r * 4 + 4]);
                        }
                        b_score += best_bs;
                        best_b_modes[b_idx] = best_bm;
                        best_b_q[b_idx] = best_bq;
                        best_b_eob[b_idx] = best_beob;
                        if b_score >= best_16_score {
                            break;
                        }
                    }
                }
                if b_score < best_16_score {
                    use_bpred = true;
                }
            }

            let y_mode = if use_bpred { 4 } else { best_16_mode };
            if use_bpred {
                for r in 0..16 {
                    rec_y[(y0 + r) * y_stride + x0..(y0 + r) * y_stride + x0 + 16]
                        .copy_from_slice(&tile_y[(1 + r) * 21 + 1..(1 + r) * 21 + 17]);
                }
                top_bmodes[mb_x * 4..mb_x * 4 + 4].copy_from_slice(&best_b_modes[12..16]);
                for sy in 0..4 {
                    left_bmodes[sy] = best_b_modes[sy * 4 + 3];
                }
            } else {
                for r in 0..16 {
                    rec_y[(y0 + r) * y_stride + x0..(y0 + r) * y_stride + x0 + 16]
                        .copy_from_slice(&best_16_recon[r * 16..r * 16 + 16]);
                }
                let mapped = match best_16_mode {
                    0 => 0,
                    1 => 2,
                    2 => 3,
                    _ => 1,
                };
                top_bmodes[mb_x * 4..mb_x * 4 + 4].fill(mapped);
                left_bmodes.fill(mapped);
            }

            // Chroma 8x8 mode selection.
            let uvx0 = mb_x * 8;
            let uvy0 = mb_y * 8;
            let mut src_u8 = [0u8; 64];
            let mut src_v8 = [0u8; 64];
            for r in 0..8 {
                let s = (uvy0 + r) * uv_stride + uvx0;
                src_u8[r * 8..r * 8 + 8].copy_from_slice(&src_u[s..s + 8]);
                src_v8[r * 8..r * 8 + 8].copy_from_slice(&src_v[s..s + 8]);
            }
            let mut top_u8 = [127u8; 8];
            let mut top_v8 = [127u8; 8];
            let mut left_u8 = [129u8; 8];
            let mut left_v8 = [129u8; 8];
            if uvy0 > 0 {
                let s = (uvy0 - 1) * uv_stride + uvx0;
                top_u8.copy_from_slice(&rec_u[s..s + 8]);
                top_v8.copy_from_slice(&rec_v[s..s + 8]);
            }
            if uvx0 > 0 {
                for r in 0..8 {
                    let s = (uvy0 + r) * uv_stride + uvx0 - 1;
                    left_u8[r] = rec_u[s];
                    left_v8[r] = rec_v[s];
                }
            }
            let tl_u = if uvy0 == 0 {
                127i32
            } else if uvx0 == 0 {
                129i32
            } else {
                i32::from(rec_u[(uvy0 - 1) * uv_stride + uvx0 - 1])
            };
            let tl_v = if uvy0 == 0 {
                127i32
            } else if uvx0 == 0 {
                129i32
            } else {
                i32::from(rec_v[(uvy0 - 1) * uv_stride + uvx0 - 1])
            };

            let mut u_preds = [[0u8; 64]; 4];
            let mut v_preds = [[0u8; 64]; 4];
            let mut uv_order = [(0u64, 0usize); 4];
            for uv_m in 0..4usize {
                predict_nxn_buf(
                    uv_m as u8,
                    8,
                    uvy0 > 0,
                    uvx0 > 0,
                    &top_u8,
                    &left_u8,
                    tl_u,
                    &mut u_preds[uv_m],
                );
                predict_nxn_buf(
                    uv_m as u8,
                    8,
                    uvy0 > 0,
                    uvx0 > 0,
                    &top_v8,
                    &left_v8,
                    tl_v,
                    &mut v_preds[uv_m],
                );
                let d = sse_8x8(&src_u8, &u_preds[uv_m]) + sse_8x8(&src_v8, &v_preds[uv_m]);
                uv_order[uv_m] = (d, uv_m);
            }
            uv_order.sort_unstable_by_key(|&(d, _)| d);
            let uv_evals = if uv_order[0].0.saturating_mul(4) < uv_order[1].0.saturating_mul(3) {
                1
            } else {
                2
            };

            let mut best_uv_mode = 0u8;
            let mut best_uv_score = u64::MAX;
            let mut best_uv_q = [[0i16; 16]; 8];
            let mut best_uv_eob = [0usize; 8];
            let mut best_u_recon = [0u8; 64];
            let mut best_v_recon = [0u8; 64];

            for &(_, uv_m) in &uv_order[..uv_evals] {
                let mut uv_q = [[0i16; 16]; 8];
                let mut uv_eob = [0usize; 8];
                let mut nz_total = 0u64;
                let mut u_rec = u_preds[uv_m];
                let mut v_rec = v_preds[uv_m];

                for sy in 0..2 {
                    for sx in 0..2 {
                        let idx = sy * 2 + sx;
                        let off0 = (sy * 4) * 8 + sx * 4;
                        for (off, src_p, rec_out) in
                            [(0usize, &src_u8, &mut u_rec), (4usize, &src_v8, &mut v_rec)]
                        {
                            let mut res = [0i32; 16];
                            for r in 0..4 {
                                let ro = off0 + r * 8;
                                for c in 0..4 {
                                    res[r * 4 + c] =
                                        i32::from(src_p[ro + c]) - i32::from(rec_out[ro + c]);
                                }
                            }
                            let mut dct = [0i32; 16];
                            vp8_fdct4x4(&res, &mut dct);
                            let mut qv = [0i16; 16];
                            let mut deqv = [0i16; 16];
                            let (eob, bnz) =
                                quantize_block(&dct, rq_uv_dc, rq_uv_ac, 0, &mut qv, &mut deqv);
                            nz_total += bnz;
                            if eob > 0 {
                                idct4x4_add_fast(&deqv, eob, &mut rec_out[off0..], 8, simd_level);
                            }
                            uv_q[off + idx] = qv;
                            uv_eob[off + idx] = eob;
                        }
                    }
                }

                let du = sse_8x8(&src_u8, &u_rec);
                let dv = sse_8x8(&src_v8, &v_rec);
                let s = du + dv + uv_lambda * (2 + nz_total * 4);
                if s < best_uv_score {
                    best_uv_score = s;
                    best_uv_mode = uv_m as u8;
                    best_uv_q = uv_q;
                    best_uv_eob = uv_eob;
                    best_u_recon = u_rec;
                    best_v_recon = v_rec;
                }
            }
            for r in 0..8 {
                rec_u[(uvy0 + r) * uv_stride + uvx0..(uvy0 + r) * uv_stride + uvx0 + 8]
                    .copy_from_slice(&best_u_recon[r * 8..r * 8 + 8]);
                rec_v[(uvy0 + r) * uv_stride + uvx0..(uvy0 + r) * uv_stride + uvx0 + 8]
                    .copy_from_slice(&best_v_recon[r * 8..r * 8 + 8]);
            }

            let y_q = if use_bpred { best_b_q } else { best_16_y_q };
            let y_eob = if use_bpred { best_b_eob } else { best_16_y_eob };
            let any_y = if use_bpred {
                y_eob.iter().any(|&e| e > 0)
            } else {
                best_16_y2_eob > 0 || y_eob.iter().any(|&e| e > 1)
            };
            let any_uv = best_uv_eob.iter().any(|&e| e > 0);
            let skip = !any_y && !any_uv;
            if skip {
                skip_true_count += 1;
            }

            mbs.push(EncodedMb {
                seg_id,
                y_mode,
                sub_modes: best_b_modes,
                uv_mode: best_uv_mode,
                skip,
                y2_q: best_16_y2_q,
                y2_eob: best_16_y2_eob,
                y_q,
                y_eob,
                uv_q: best_uv_q,
                uv_eob: best_uv_eob,
            });
        }
    }

    // Pass 1.5: Gather token counts (both with and without skip) and choose skip mode + coeff probs.
    let mut counts = [[0u32; 2]; 1056];
    let mut skip_eob_counts = [0u32; 1056];
    let mut top_nz = vec![[0u8; 9]; mb_w];
    for mb_y in 0..mb_h {
        let mut left_nz = [0u8; 9];
        for mb_x in 0..mb_w {
            let mb = &mbs[mb_y * mb_w + mb_x];
            let was_skip = mb.skip;
            if mb.y_mode == 4 {
                for (sy, lnz) in left_nz.iter_mut().enumerate().take(4) {
                    for (sx, tnz) in top_nz[mb_x].iter_mut().enumerate().take(4) {
                        let i = sy * 4 + sx;
                        let ctx = usize::from(*tnz + *lnz);
                        count_coeffs(&mut counts, 3, 0, ctx, &mb.y_q[i], mb.y_eob[i]);
                        if was_skip {
                            skip_eob_counts[coeff_prob_idx(3, 0, ctx, 0)] += 1;
                        }
                        let nz = u8::from(mb.y_eob[i] > 0);
                        *tnz = nz;
                        *lnz = nz;
                    }
                }
            } else {
                let ctx_y2 = usize::from(top_nz[mb_x][8] + left_nz[8]);
                count_coeffs(&mut counts, 1, 0, ctx_y2, &mb.y2_q, mb.y2_eob);
                if was_skip {
                    skip_eob_counts[coeff_prob_idx(1, 0, ctx_y2, 0)] += 1;
                }
                let nz_y2 = u8::from(mb.y2_eob > 0);
                top_nz[mb_x][8] = nz_y2;
                left_nz[8] = nz_y2;
                for (sy, lnz) in left_nz.iter_mut().enumerate().take(4) {
                    for (sx, tnz) in top_nz[mb_x].iter_mut().enumerate().take(4) {
                        let i = sy * 4 + sx;
                        let ctx = usize::from(*tnz + *lnz);
                        count_coeffs(&mut counts, 0, 1, ctx, &mb.y_q[i], mb.y_eob[i]);
                        if was_skip {
                            skip_eob_counts[coeff_prob_idx(0, 1, ctx, 0)] += 1;
                        }
                        let nz = u8::from(mb.y_eob[i] > 1);
                        *tnz = nz;
                        *lnz = nz;
                    }
                }
            }
            for (off, nz_off) in [(0usize, 4usize), (4usize, 6usize)] {
                for sy in 0..2 {
                    for sx in 0..2 {
                        let i = off + sy * 2 + sx;
                        let ctx = usize::from(top_nz[mb_x][nz_off + sx] + left_nz[nz_off + sy]);
                        count_coeffs(&mut counts, 2, 0, ctx, &mb.uv_q[i], mb.uv_eob[i]);
                        if was_skip {
                            skip_eob_counts[coeff_prob_idx(2, 0, ctx, 0)] += 1;
                        }
                        let nz = u8::from(mb.uv_eob[i] > 0);
                        top_nz[mb_x][nz_off + sx] = nz;
                        left_nz[nz_off + sy] = nz;
                    }
                }
            }
        }
    }

    let eval_coeff_node = |c0: u64, c1: u64, i: usize| -> (u8, bool, u64) {
        let total = c0 + c1;
        if total == 0 {
            return (DEFAULT_COEFF_PROBS[i], false, 0);
        }
        let new_p = ((c0 * 256 + total / 2) / total).clamp(1, 255) as u8;
        let old_p = DEFAULT_COEFF_PROBS[i];
        let old_cost = c0 * u64::from(bit_cost(0, old_p)) + c1 * u64::from(bit_cost(1, old_p));
        let new_cost = c0 * u64::from(bit_cost(0, new_p)) + c1 * u64::from(bit_cost(1, new_p));
        let header_overhead = 8 * 256 + u64::from(bit_cost(1, COEFF_UPDATE_PROBS[i]))
            - u64::from(bit_cost(0, COEFF_UPDATE_PROBS[i]));
        if new_cost + header_overhead < old_cost {
            (new_p, true, new_cost + header_overhead)
        } else {
            (old_p, false, old_cost)
        }
    };

    let mut use_skip = false;
    if skip_true_count > 0 {
        let mut tok_savings = 0i64;
        for (i, &rem) in skip_eob_counts.iter().enumerate() {
            if rem == 0 {
                continue;
            }
            let c0_no = u64::from(counts[i][0]);
            let c0_sk = c0_no - u64::from(rem);
            let c1 = u64::from(counts[i][1]);
            let cost_no = eval_coeff_node(c0_no, c1, i).2;
            let cost_sk = eval_coeff_node(c0_sk, c1, i).2;
            tok_savings += (cost_no as i64) - (cost_sk as i64);
        }
        let non_skip = num_mbs - skip_true_count;
        let prob_skip_false = ((non_skip * 255) / num_mbs).clamp(1, 255) as u8;
        let p0_skip_cost = 8 * 256
            + (non_skip as i64) * i64::from(bit_cost(0, prob_skip_false))
            + (skip_true_count as i64) * i64::from(bit_cost(1, prob_skip_false));
        // Prefer keeping `filter_inner` enabled unless skip saves at least 32 bytes net.
        use_skip = tok_savings > p0_skip_cost + 256 * 256;
    }
    if use_skip {
        for (i, &rem) in skip_eob_counts.iter().enumerate() {
            counts[i][0] -= rem;
        }
    } else {
        for mb in &mut mbs {
            mb.skip = false;
        }
    }

    let mut coeff_probs = DEFAULT_COEFF_PROBS;
    let mut coeff_updated = [false; 1056];
    for i in 0..1056 {
        let (p, upd, _) = eval_coeff_node(u64::from(counts[i][0]), u64::from(counts[i][1]), i);
        coeff_probs[i] = p;
        coeff_updated[i] = upd;
    }

    let seg_probs = [
        (((seg_counts[0] + seg_counts[1]) * 255) / num_mbs.max(1)).clamp(1, 255) as u8,
        ((seg_counts[0] * 255) / (seg_counts[0] + seg_counts[1]).max(1)).clamp(1, 255) as u8,
        ((seg_counts[2] * 255) / (seg_counts[2] + seg_counts[3]).max(1)).clamp(1, 255) as u8,
    ];

    // Pass 2: Encode Partition 0 and Partition 1 (1 DCT partition).
    let mut p0 = Vp8BitWriter::with_capacity(mb_w * mb_h * 4 + 256);
    p0.write_bit(0, 128); // color_space = 0
    p0.write_bit(0, 128); // clamping_type = 0
    p0.write_flag(seg_enabled);
    if seg_enabled {
        p0.write_flag(true); // update_mb_segmentation_map
        p0.write_flag(true); // update_segment_feature_data
        p0.write_flag(true); // segment_feature_mode = absolute
        for &sq in &seg_q {
            p0.write_flag(true);
            p0.write_signed(sq, 7);
        }
        for &slf in &seg_lf {
            p0.write_flag(true);
            p0.write_signed(slf, 6);
        }
        for &sp in &seg_probs {
            if sp == 255 {
                p0.write_flag(false);
            } else {
                p0.write_flag(true);
                p0.write_literal(u32::from(sp), 8);
            }
        }
    }
    p0.write_bit(0, 128); // filter_type = normal (0)
    p0.write_literal(u32::from(lf_level), 6);
    p0.write_literal(0, 3); // sharpness = 0
    p0.write_bit(0, 128); // mode_ref_lf_delta_enabled = 0
    p0.write_literal(0, 2); // log2_nbr_of_dct_partitions = 0 (1 partition)
    p0.write_literal(q_idx as u32, 7);
    p0.write_bit(0, 128); // y_dc_delta = 0
    p0.write_bit(0, 128); // y2_dc_delta = 0
    p0.write_bit(0, 128); // y2_ac_delta = 0
    if uv_dc_delta != 0 {
        p0.write_flag(true);
        p0.write_signed(uv_dc_delta, 4);
    } else {
        p0.write_flag(false);
    }
    if uv_ac_delta != 0 {
        p0.write_flag(true);
        p0.write_signed(uv_ac_delta, 4);
    } else {
        p0.write_flag(false);
    }
    p0.write_bit(0, 128); // refresh_entropy_probs = 0

    for (i, &upd_p) in COEFF_UPDATE_PROBS.iter().enumerate() {
        if coeff_updated[i] {
            p0.write_bit(1, upd_p);
            p0.write_literal(u32::from(coeff_probs[i]), 8);
        } else {
            p0.write_bit(0, upd_p);
        }
    }

    let prob_skip_false = if use_skip {
        let total = mbs.len();
        let non_skip = total - skip_true_count;
        ((non_skip * 255) / total).clamp(1, 255) as u8
    } else {
        0
    };
    p0.write_flag(use_skip);
    if use_skip {
        p0.write_literal(u32::from(prob_skip_false), 8);
    }

    top_bmodes.fill(0);
    for mb_y in 0..mb_h {
        let mut left_bmodes = [0u8; 4];
        for mb_x in 0..mb_w {
            let mb = &mbs[mb_y * mb_w + mb_x];
            if seg_enabled {
                p0.write_tree(&SEGMENT_TREE, &seg_probs, mb.seg_id);
            }
            if use_skip {
                p0.write_bit(u8::from(mb.skip), prob_skip_false);
            }
            p0.write_tree(&KF_YMODE_TREE, &KF_YMODE_PROBS, mb.y_mode);
            if mb.y_mode == 4 {
                for (sy, &lbm) in left_bmodes.iter().enumerate() {
                    for sx in 0..4 {
                        let above = if sy == 0 {
                            top_bmodes[mb_x * 4 + sx]
                        } else {
                            mb.sub_modes[(sy - 1) * 4 + sx]
                        };
                        let left = if sx == 0 {
                            lbm
                        } else {
                            mb.sub_modes[sy * 4 + sx - 1]
                        };
                        let p_idx = bmode_prob_idx(usize::from(above), usize::from(left), 0);
                        p0.write_tree(
                            &BMODE_TREE,
                            &KF_BMODE_PROBS[p_idx..p_idx + 9],
                            mb.sub_modes[sy * 4 + sx],
                        );
                    }
                }
                top_bmodes[mb_x * 4..mb_x * 4 + 4].copy_from_slice(&mb.sub_modes[12..16]);
                for (sy, lbm) in left_bmodes.iter_mut().enumerate() {
                    *lbm = mb.sub_modes[sy * 4 + 3];
                }
            } else {
                let mapped = match mb.y_mode {
                    0 => 0,
                    1 => 2,
                    2 => 3,
                    _ => 1,
                };
                top_bmodes[mb_x * 4..mb_x * 4 + 4].fill(mapped);
                left_bmodes.fill(mapped);
            }
            p0.write_tree(&UV_MODE_TREE, &KF_UV_MODE_PROBS, mb.uv_mode);
        }
    }

    let mut tok = Vp8BitWriter::with_capacity(mb_w * mb_h * 16 + 256);
    top_nz.fill([0u8; 9]);
    for mb_y in 0..mb_h {
        let mut left_nz = [0u8; 9];
        for mb_x in 0..mb_w {
            let mb = &mbs[mb_y * mb_w + mb_x];
            if mb.skip {
                top_nz[mb_x][0..8].fill(0);
                left_nz[0..8].fill(0);
                if mb.y_mode != 4 {
                    top_nz[mb_x][8] = 0;
                    left_nz[8] = 0;
                }
                continue;
            }
            if mb.y_mode == 4 {
                for (sy, lnz) in left_nz.iter_mut().enumerate().take(4) {
                    for (sx, tnz) in top_nz[mb_x].iter_mut().enumerate().take(4) {
                        let i = sy * 4 + sx;
                        let ctx = usize::from(*tnz + *lnz);
                        encode_coeffs(&mut tok, &coeff_probs, 3, 0, ctx, &mb.y_q[i], mb.y_eob[i]);
                        let nz = u8::from(mb.y_eob[i] > 0);
                        *tnz = nz;
                        *lnz = nz;
                    }
                }
            } else {
                let ctx_y2 = usize::from(top_nz[mb_x][8] + left_nz[8]);
                encode_coeffs(&mut tok, &coeff_probs, 1, 0, ctx_y2, &mb.y2_q, mb.y2_eob);
                let nz_y2 = u8::from(mb.y2_eob > 0);
                top_nz[mb_x][8] = nz_y2;
                left_nz[8] = nz_y2;
                for (sy, lnz) in left_nz.iter_mut().enumerate().take(4) {
                    for (sx, tnz) in top_nz[mb_x].iter_mut().enumerate().take(4) {
                        let i = sy * 4 + sx;
                        let ctx = usize::from(*tnz + *lnz);
                        encode_coeffs(&mut tok, &coeff_probs, 0, 1, ctx, &mb.y_q[i], mb.y_eob[i]);
                        let nz = u8::from(mb.y_eob[i] > 1);
                        *tnz = nz;
                        *lnz = nz;
                    }
                }
            }
            for (off, nz_off) in [(0usize, 4usize), (4usize, 6usize)] {
                for sy in 0..2 {
                    for sx in 0..2 {
                        let i = off + sy * 2 + sx;
                        let ctx = usize::from(top_nz[mb_x][nz_off + sx] + left_nz[nz_off + sy]);
                        encode_coeffs(&mut tok, &coeff_probs, 2, 0, ctx, &mb.uv_q[i], mb.uv_eob[i]);
                        let nz = u8::from(mb.uv_eob[i] > 0);
                        top_nz[mb_x][nz_off + sx] = nz;
                        left_nz[nz_off + sy] = nz;
                    }
                }
            }
        }
    }

    let p0_bytes = p0.finish();
    let tok_bytes = tok.finish();
    let first_part_len = u32::try_from(p0_bytes.len())
        .map_err(|_| WebpError::InvalidInput("VP8 partition 0 exceeds 19-bit limit"))?;
    if first_part_len >= (1 << 19) {
        return Err(WebpError::InvalidInput("VP8 partition 0 exceeds 512 KiB"));
    }

    let tag = (1u32 << 4) | (first_part_len << 5); // keyframe=0, version=0, show_frame=1
    let mut out = Vec::with_capacity(10 + p0_bytes.len() + tok_bytes.len());
    out.push((tag & 0xFF) as u8);
    out.push(((tag >> 8) & 0xFF) as u8);
    out.push(((tag >> 16) & 0xFF) as u8);
    out.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    out.extend_from_slice(&(yuv.width as u16).to_le_bytes());
    out.extend_from_slice(&(yuv.height as u16).to_le_bytes());
    out.extend_from_slice(&p0_bytes);
    out.extend_from_slice(&tok_bytes);
    Ok(out)
}

/// Encode packed `RGB` pixels into a raw `VP8` keyframe bitstream.
pub fn encode_vp8_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    config: &Vp8EncodeConfig,
) -> Result<Vec<u8>> {
    let yuv = if config.use_sharp_yuv {
        rgb_to_yuv420_sharp(rgb, width, height, stride, &SharpYuvConfig::default())?
    } else {
        rgb_to_yuv420_fast(rgb, width, height, stride)?
    };
    encode_vp8_yuv(&yuv, config)
}
