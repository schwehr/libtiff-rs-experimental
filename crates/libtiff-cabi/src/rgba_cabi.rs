// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `TIFFRGBAImage*` and `TIFFReadRGBA*` C ABI entrypoints backed by `tiff-color`.

use std::ffi::{c_char, c_int, c_void};

use crate::abi_types::{Tiff, TiffRgbaImage, TiffRgbaPut};
use crate::core_bridge::raster::{
    AllocReservation, AllocTracker, FillOrder, Photometric, PlanarConfig, Result, SampleFormat,
    TagValue, TiffError, TiffFile, tag_ids,
};
use crate::core_bridge::{catch_c, color};
use crate::errors::{emit_tif_error, emit_tif_warning};
use crate::ffi_externs::{c_free, c_malloc};
use crate::fields::FaxFillTlsGuard;
use crate::handle::{DirectStripCache, borrow_tif, borrow_tif_mut};
use crate::io_adapter::CabiIo;

const fn build_gray1_abgr_lut(invert: bool) -> [[u32; 8]; 256] {
    let mut table = [[0u32; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let eff = if invert { b ^ 0xFF } else { b };
        let mut bit = 0usize;
        while bit < 8 {
            table[b][bit] = if ((eff >> (7 - bit)) & 1) != 0 {
                0xFFFF_FFFF
            } else {
                0xFF00_0000
            };
            bit += 1;
        }
        b += 1;
    }
    table
}

const GRAY1_ABGR_NORMAL: [[u32; 8]; 256] = build_gray1_abgr_lut(false);
const GRAY1_ABGR_INVERT: [[u32; 8]; 256] = build_gray1_abgr_lut(true);

fn try_direct_gray1_rgba(
    ds: &DirectStripCache,
    mapped: &[u8],
    dst: &mut [u32],
    w: usize,
    h: usize,
    req_orient: color::Orientation,
) -> bool {
    let expected_rb = w.div_ceil(8);
    if !ds.none_ok
        || ds.bps != 1
        || ds.spp != 1
        || ds.image_width as usize != w
        || ds.image_length as usize != h
        || ds.row_bytes != expected_rb
        || !matches!(ds.photometric, 0 | 1)
        || !matches!(ds.orientation, 1 | 4)
        || !matches!(
            req_orient,
            color::Orientation::TopLeft | color::Orientation::BotLeft
        )
    {
        return false;
    }
    let rps = ds.rows_per_strip as usize;
    let strips_per_plane = ds.strips_per_plane as usize;
    if strips_per_plane != ds.offsets.len() || strips_per_plane != ds.bytecounts.len() {
        return false;
    }
    // Pre-verify all strip bounds before writing so partial/corrupt files fall back cleanly.
    let mapped_len = mapped.len();
    for (s, (&off_u64, &bc_u64)) in ds.offsets.iter().zip(&ds.bytecounts).enumerate() {
        let y0 = s * rps;
        let rows = rps.min(h - y0);
        let need = rows * expected_rb;
        if bc_u64 < need as u64 || need > mapped_len || off_u64 > (mapped_len - need) as u64 {
            return false;
        }
    }

    let lut = if ds.photometric == 0 {
        &GRAY1_ABGR_INVERT
    } else {
        &GRAY1_ABGR_NORMAL
    };
    let flip_y = (ds.orientation == 1) != (req_orient == color::Orientation::TopLeft);
    let full_bytes = w / 8;
    let rem = w % 8;
    let dst_base = dst.as_mut_ptr();

    for (s, &off_u64) in ds.offsets.iter().enumerate() {
        let y0 = s * rps;
        let rows = rps.min(h - y0);
        #[allow(clippy::cast_possible_truncation)]
        let strip_off = off_u64 as usize;
        for ry in 0..rows {
            let y = y0 + ry;
            let dy = if flip_y { h - 1 - y } else { y };
            let row_src = &mapped[strip_off + ry * expected_rb..strip_off + (ry + 1) * expected_rb];
            // SAFETY: `dy < h`, so `dy * w + w <= h * w <= dst.len()`.
            let row_dst = unsafe { dst_base.add(dy * w) };
            for (bi, &byte) in row_src[..full_bytes].iter().enumerate() {
                // SAFETY: `bi * 8 + 8 <= w`, and `lut[byte]` is 8 `u32` elements.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        lut[usize::from(byte)].as_ptr(),
                        row_dst.add(bi * 8),
                        8,
                    );
                }
            }
            if rem > 0 {
                let tail_src = &lut[usize::from(row_src[full_bytes])][..rem];
                // SAFETY: `full_bytes * 8 + rem == w`, within `row_dst..row_dst + w`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tail_src.as_ptr(),
                        row_dst.add(full_bytes * 8),
                        rem,
                    );
                }
            }
        }
    }
    true
}

#[inline]
const fn div255_u32(x: u32) -> u32 {
    let t = x + 1;
    (t + (t >> 8)) >> 8
}

#[inline]
fn cmyk8_row_scalar(src: &[u8], dst: &mut [u32], start_px: usize) {
    for (i, px) in src[start_px * 4..].chunks_exact(4).enumerate() {
        let ik = u32::from(255 - px[3]);
        let r = div255_u32(u32::from(255 - px[0]) * ik);
        let g = div255_u32(u32::from(255 - px[1]) * ik);
        let b = div255_u32(u32::from(255 - px[2]) * ik);
        dst[start_px + i] = 0xFF00_0000 | (b << 16) | (g << 8) | r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmyk8_row_avx2(src: &[u8], dst: &mut [u32]) {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;
    let len = dst.len();
    let mut i = 0usize;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let neg1 = _mm256_set1_epi8(-1);
    let alpha_mask = _mm256_set1_epi32(0xFF00_0000_u32.cast_signed());
    let k_shuf = _mm256_setr_epi8(
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11,
        11, 15, 15, 15, 15,
    );
    let ones16 = _mm256_set1_epi16(1);
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees 32 readable bytes in `src` (`src.len() >= len * 4`)
        // and 8 writable `u32` elements in `dst`.
        unsafe {
            let raw = _mm256_loadu_si256(src_ptr.add(i * 4).cast());
            let inv = _mm256_xor_si256(raw, neg1);
            let ik_bcast = _mm256_shuffle_epi8(inv, k_shuf);

            let inv_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(inv));
            let ik_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ik_bcast));
            let prod_lo = _mm256_mullo_epi16(inv_lo, ik_lo);
            let t_lo = _mm256_add_epi16(prod_lo, ones16);
            let q_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);

            let inv_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(inv));
            let ik_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(ik_bcast));
            let prod_hi = _mm256_mullo_epi16(inv_hi, ik_hi);
            let t_hi = _mm256_add_epi16(prod_hi, ones16);
            let q_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);

            let packed = _mm256_packus_epi16(q_lo, q_hi);
            let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
            let abgr = _mm256_or_si256(ordered, alpha_mask);
            _mm256_storeu_si256(dst_ptr.add(i).cast(), abgr);
        }
        i += 8;
    }
    if i < len {
        cmyk8_row_scalar(src, dst, i);
    }
}

fn try_direct_cmyk8_rgba(
    ds: &DirectStripCache,
    mapped: &[u8],
    dst: &mut [u32],
    w: usize,
    h: usize,
    req_orient: color::Orientation,
) -> bool {
    let Some(expected_rb) = w.checked_mul(4) else {
        return false;
    };
    if !ds.all_none_ok
        || ds.photometric != 5
        || ds.bps != 8
        || ds.spp != 4
        || ds.ink_set != 1
        || !ds.extra_samples_empty
        || ds.planes != 1
        || ds.image_width as usize != w
        || ds.image_length as usize != h
        || ds.row_bytes != expected_rb
        || !matches!(ds.orientation, 1 | 4)
        || !matches!(
            req_orient,
            color::Orientation::TopLeft | color::Orientation::BotLeft
        )
    {
        return false;
    }
    let rps = ds.rows_per_strip as usize;
    let strips_per_plane = ds.strips_per_plane as usize;
    if strips_per_plane != ds.none_spans.len() {
        return false;
    }
    let flip_y = (ds.orientation == 1) != (req_orient == color::Orientation::TopLeft);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    for (s, &(strip_off, _)) in ds.none_spans.iter().enumerate() {
        let y0 = s * rps;
        let rows = rps.min(h - y0);
        for ry in 0..rows {
            let y = y0 + ry;
            let dy = if flip_y { h - 1 - y } else { y };
            let row_src = &mapped[strip_off + ry * expected_rb..strip_off + (ry + 1) * expected_rb];
            let row_dst = &mut dst[dy * w..(dy + 1) * w];
            #[cfg(target_arch = "x86_64")]
            if w >= 8 && use_avx2 {
                // SAFETY: `is_x86_feature_detected!("avx2")` verified CPU support;
                // `row_src.len() == w * 4` and `row_dst.len() == w`.
                unsafe { cmyk8_row_avx2(row_src, row_dst) };
                continue;
            }
            cmyk8_row_scalar(row_src, row_dst, 0);
        }
    }
    true
}

fn write_emsg(emsg: *mut c_char, msg: &str) {
    if emsg.is_null() {
        return;
    }
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(1023);
    // SAFETY: `<tiffio.h>` contracts `emsg` as `char emsg[1024]`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), emsg.cast::<u8>(), copy_len);
        *emsg.add(copy_len).cast::<u8>() = 0;
    }
}

fn tag_u32(file: &TiffFile<CabiIo>, tag: u32) -> Option<u32> {
    file.get_field_defaulted(tag)
        .and_then(|v| v.first_u64())
        .and_then(|n| u32::try_from(n).ok())
}

fn tag_u16(file: &TiffFile<CabiIo>, tag: u32) -> Option<u16> {
    file.get_field_defaulted(tag)
        .and_then(|v| v.first_u64())
        .and_then(|n| u16::try_from(n).ok())
}

#[allow(clippy::cast_possible_truncation)]
fn tag_to_f32s(v: &TagValue) -> Vec<f32> {
    let mut out = Vec::new();
    match v {
        TagValue::Floats(fs) => return fs.clone(),
        TagValue::Doubles(ds) => {
            for &d in ds {
                out.push(d as f32);
            }
        }
        TagValue::Rationals(rs) => {
            for r in rs {
                out.push(r.to_f32_or_zero());
            }
        }
        TagValue::SRationals(rs) => {
            for r in rs {
                out.push(r.to_f32_or_zero());
            }
        }
        _ => {}
    }
    out
}

fn build_rgba_header(file: &TiffFile<CabiIo>) -> Result<color::RgbaImageHeader> {
    let width = tag_u32(file, tag_ids::IMAGEWIDTH).ok_or(TiffError::InvalidTag(256))?;
    let height = tag_u32(file, tag_ids::IMAGELENGTH).ok_or(TiffError::InvalidTag(257))?;
    let bps = tag_u16(file, tag_ids::BITSPERSAMPLE).unwrap_or(1);
    let spp = tag_u16(file, tag_ids::SAMPLESPERPIXEL).unwrap_or(1);
    let photo_raw = tag_u16(file, tag_ids::PHOTOMETRIC).ok_or(TiffError::InvalidTag(262))?;
    let photometric = Photometric::from_u16(photo_raw)?;
    let planar_raw = tag_u16(file, tag_ids::PLANARCONFIG).unwrap_or(1);
    let planar_config = PlanarConfig::from_u16(planar_raw)?;
    let sf_raw = tag_u16(file, tag_ids::SAMPLEFORMAT).unwrap_or(1);
    let sample_format = SampleFormat::from_u16(sf_raw)?;
    let fo_raw = tag_u16(file, tag_ids::FILLORDER).unwrap_or(1);
    let fill_order = FillOrder::from_u16(fo_raw)?;
    let orient_raw = tag_u16(file, tag_ids::ORIENTATION).unwrap_or(1);
    let orientation =
        color::Orientation::from_u16(orient_raw).unwrap_or(color::Orientation::TopLeft);

    let mut extra_samples = Vec::new();
    if let Some(v) = file.get_field(tag_ids::EXTRASAMPLES)
        && let TagValue::Shorts(xs) = v.as_ref()
    {
        extra_samples = xs
            .iter()
            .map(|&raw| color::ExtraSample::from_u16(raw))
            .collect::<Result<Vec<_>>>()?;
    }

    let is_tiled = file.is_tiled();
    let rows_per_strip = tag_u32(file, tag_ids::ROWSPERSTRIP).unwrap_or(height.max(1));
    let tile_width = tag_u32(file, tag_ids::TILEWIDTH).unwrap_or(0);
    let tile_length = tag_u32(file, tag_ids::TILELENGTH).unwrap_or(0);

    let color_map = if let Some(v) = file.get_field(tag_ids::COLORMAP)
        && let TagValue::Shorts(data) = v.as_ref()
    {
        Some(color::ColorMap::from_tag_slice(data, bps)?)
    } else {
        None
    };

    let mut ycbcr = color::YCbCrConfig::bt601_default();
    apply_f32_tag(file, tag_ids::YCBCRCOEFFICIENTS, &mut ycbcr.luma);
    apply_f32_tag(file, tag_ids::REFERENCEBLACKWHITE, &mut ycbcr.ref_bw);
    if let Some(v) = file.get_field(tag_ids::YCBCRSUBSAMPLING)
        && let TagValue::Shorts(subs) = v.as_ref()
        && subs.len() >= 2
    {
        ycbcr.subsampling = color::YCbCrSubsampling::from_factors(subs[0], subs[1])?;
    }
    if let Some(pos_raw) = file
        .get_field(tag_ids::YCBCRPOSITIONING)
        .and_then(|v| v.first_u64())
        .and_then(|n| u16::try_from(n).ok())
    {
        ycbcr.positioning = color::YCbCrPositioning::from_u16(pos_raw)?;
    }

    let white_point = file.get_field(tag_ids::WHITEPOINT).and_then(|v| {
        let fs = tag_to_f32s(v.as_ref());
        (fs.len() >= 2).then(|| [fs[0], fs[1]])
    });

    Ok(color::RgbaImageHeader {
        width,
        height,
        bits_per_sample: bps,
        samples_per_pixel: spp,
        photometric,
        planar_config,
        sample_format,
        fill_order,
        byte_order: file.format().byte_order,
        orientation,
        extra_samples,
        alpha_policy: color::AlphaPolicy::DefaultLibTiff,
        is_tiled,
        rows_per_strip,
        tile_width,
        tile_length,
        tile_depth: file.rgba_header().tile_depth,
        image_depth: file.rgba_header().image_depth,
        color_map,
        ycbcr,
        white_point,
        display: None,
        itu_decode: None,
        simd_level: crate::core_bridge::raster::SimdLevel::detect(),
    })
}

fn apply_f32_tag(file: &TiffFile<CabiIo>, tag: u32, dst: &mut [f32]) {
    if let Some(v) = file.get_field(tag) {
        let fs = tag_to_f32s(v.as_ref());
        if let Some(src) = fs.get(..dst.len()) {
            dst.copy_from_slice(src);
        }
    }
}

fn cabi_rgba_image_ok(hdr: &color::RgbaImageHeader) -> Result<()> {
    if hdr.sample_format == SampleFormat::IeeeFp
        && matches!(
            hdr.photometric,
            Photometric::MinIsWhite | Photometric::MinIsBlack
        )
    {
        return Err(TiffError::Io(format!(
            "Sorry, can not handle images with {}-bit float grayscale samples",
            hdr.bits_per_sample
        )));
    }
    color::rgba_image_ok(hdr)
}

unsafe extern "C" fn cabi_default_put_contig(
    img: *mut TiffRgbaImage,
    raster: *mut u32,
    _x: u32,
    _y: u32,
    width: u32,
    height: u32,
    fromskew: i32,
    toskew: i32,
    cp: *mut u8,
) {
    catch_c((), || {
        if img.is_null() || raster.is_null() || cp.is_null() || width == 0 || height == 0 {
            return;
        }
        // SAFETY: Caller guarantees valid `img`, `raster`, and `cp` spans matching `tileContigRoutine`.
        unsafe {
            let st = &*img;
            let spp = usize::from(st.samplesperpixel).max(1);
            let sample_bytes = if st.bitspersample == 16 {
                2usize
            } else {
                1usize
            };
            let px_bytes = spp * sample_bytes;
            let photo = st.photometric;
            let alpha_mode = st.alpha;
            let has_cmap = !st.redcmap.is_null()
                && !st.greencmap.is_null()
                && !st.bluecmap.is_null()
                && st.bitspersample <= 16;
            let mut src = cp;
            let mut dst = raster;
            let width_i = isize::try_from(width).unwrap_or(isize::MAX);
            let px_i = isize::try_from(px_bytes).unwrap_or(isize::MAX);
            let row_src_step = width_i
                .saturating_add(fromskew as isize)
                .saturating_mul(px_i);
            let row_dst_step = width_i.saturating_add(toskew as isize);
            let read_ch = |px: *const u8, ch: usize| -> u8 {
                if sample_bytes == 2 {
                    let lo = *px.add(ch * 2);
                    let hi = *px.add(ch * 2 + 1);
                    color::bitdepth_16_to_8(u16::from_ne_bytes([lo, hi]))
                } else {
                    *px.add(ch)
                }
            };
            for row in 0..height {
                for col in 0..(width as usize) {
                    let px = src.add(col * px_bytes);
                    let (mut red, mut green, mut blue, alpha) = if photo == 3 && has_cmap {
                        let idx = usize::from(read_ch(px, 0));
                        let max_idx = (1usize << usize::from(st.bitspersample.min(8))) - 1;
                        let clamped = idx.min(max_idx);
                        #[allow(clippy::cast_possible_truncation)]
                        (
                            *st.redcmap.add(clamped) as u8,
                            *st.greencmap.add(clamped) as u8,
                            *st.bluecmap.add(clamped) as u8,
                            0xFF,
                        )
                    } else if photo == 5 && spp >= 4 {
                        let cyan = read_ch(px, 0);
                        let magenta = read_ch(px, 1);
                        let yellow = read_ch(px, 2);
                        let black = read_ch(px, 3);
                        let [red_v, green_v, blue_v] =
                            color::cmyk_to_rgb(cyan, magenta, yellow, black);
                        let alpha_v = if spp >= 5 && alpha_mode != 0 {
                            read_ch(px, 4)
                        } else {
                            0xFF
                        };
                        (red_v, green_v, blue_v, alpha_v)
                    } else {
                        match spp {
                            1 | 2 => {
                                let raw = read_ch(px, 0);
                                let val = if photo == 0 { 255 - raw } else { raw };
                                let a = if spp == 2 { read_ch(px, 1) } else { 0xFF };
                                (val, val, val, a)
                            }
                            3 => (read_ch(px, 0), read_ch(px, 1), read_ch(px, 2), 0xFF),
                            _ => (
                                read_ch(px, 0),
                                read_ch(px, 1),
                                read_ch(px, 2),
                                read_ch(px, 3),
                            ),
                        }
                    };
                    if alpha_mode == 2 && alpha != 0xFF {
                        red = color::ua_to_aa(red, alpha);
                        green = color::ua_to_aa(green, alpha);
                        blue = color::ua_to_aa(blue, alpha);
                    }
                    *dst.add(col) = u32::from(red)
                        | (u32::from(green) << 8)
                        | (u32::from(blue) << 16)
                        | (u32::from(alpha) << 24);
                }
                if row + 1 < height {
                    src = src.offset(row_src_step);
                    dst = dst.offset(row_dst_step);
                }
            }
        }
    });
}

unsafe extern "C" fn cabi_default_put_separate(
    img: *mut TiffRgbaImage,
    raster: *mut u32,
    _x: u32,
    _y: u32,
    width: u32,
    height: u32,
    fromskew: i32,
    toskew: i32,
    mut red: *mut u8,
    mut green: *mut u8,
    mut blue: *mut u8,
    mut alpha: *mut u8,
) {
    catch_c((), || {
        if img.is_null()
            || raster.is_null()
            || red.is_null()
            || green.is_null()
            || blue.is_null()
            || width == 0
            || height == 0
        {
            return;
        }
        // SAFETY: Caller guarantees valid `red`, `green`, `blue`, optional `alpha`, and `raster` spans.
        unsafe {
            let premul = (*img).alpha == 2;
            let mut dst = raster;
            let width_i = isize::try_from(width).unwrap_or(isize::MAX);
            let row_src_step = width_i.saturating_add(fromskew as isize);
            let row_dst_step = width_i.saturating_add(toskew as isize);
            for row in 0..height {
                for col in 0..(width as usize) {
                    let mut r = *red.add(col);
                    let mut g = *green.add(col);
                    let mut b = *blue.add(col);
                    let alpha_val = if alpha.is_null() {
                        0xFF
                    } else {
                        *alpha.add(col)
                    };
                    if premul && alpha_val != 0xFF {
                        r = color::ua_to_aa(r, alpha_val);
                        g = color::ua_to_aa(g, alpha_val);
                        b = color::ua_to_aa(b, alpha_val);
                    }
                    *dst.add(col) = u32::from(r)
                        | (u32::from(g) << 8)
                        | (u32::from(b) << 16)
                        | (u32::from(alpha_val) << 24);
                }
                if row + 1 < height {
                    red = red.offset(row_src_step);
                    green = green.offset(row_src_step);
                    blue = blue.offset(row_src_step);
                    if !alpha.is_null() {
                        alpha = alpha.offset(row_src_step);
                    }
                    dst = dst.offset(row_dst_step);
                }
            }
        }
    });
}

fn free_cmap_planes(r: *mut u16, g: *mut u16, b: *mut u16) {
    for ptr in [r, g, b] {
        if !ptr.is_null() {
            // SAFETY: Allocated with `c_malloc` in `alloc_palette_cmaps`.
            unsafe { c_free(ptr.cast::<c_void>()) };
        }
    }
}

fn alloc_palette_cmaps(file: &TiffFile<CabiIo>, bps: u16) -> Result<[*mut u16; 3]> {
    let n = 1usize << u32::from(bps.min(16));
    let Some(TagValue::Shorts(data)) = file.get_field(tag_ids::COLORMAP).as_deref().cloned() else {
        return Ok([std::ptr::null_mut(); 3]);
    };
    if data.len() < 3 * n {
        return Ok([std::ptr::null_mut(); 3]);
    }
    let max_v = data[..3 * n].iter().copied().max().unwrap_or(0);
    let shift = if max_v >= 256 { 8 } else { 0 };
    let alloc_bytes = n * std::mem::size_of::<u16>();
    let mut ptrs = [std::ptr::null_mut::<u16>(); 3];
    for (idx, chunk) in data[..3 * n].chunks_exact(n).enumerate() {
        let alloc_res = file.tracker().try_alloc(alloc_bytes as u64);
        if let Err(e) = alloc_res {
            free_cmap_planes(ptrs[0], ptrs[1], ptrs[2]);
            return Err(e);
        }
        let raw_ptr = c_malloc(alloc_bytes).cast::<u16>();
        if raw_ptr.is_null() {
            free_cmap_planes(ptrs[0], ptrs[1], ptrs[2]);
            return Err(TiffError::Io(String::from(
                "out of memory allocating RGBA cmap",
            )));
        }
        // SAFETY: `raw_ptr` points to `n` newly allocated writable `u16` slots.
        let dst = unsafe { std::slice::from_raw_parts_mut(raw_ptr, n) };
        for (dst_slot, &v) in dst.iter_mut().zip(chunk) {
            *dst_slot = v >> shift;
        }
        ptrs[idx] = raw_ptr;
    }
    Ok(ptrs)
}

/// Checks whether the current directory can be converted to RGBA via [`TIFFRGBAImageBegin`].
///
/// # Safety
///
/// `tif` must be null or a live `*mut TIFF` handle; `emsg` must be null or point to a
/// `char[1024]` error message buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRGBAImageOK(tif: *mut Tiff, emsg: *mut c_char) -> c_int {
    catch_c(0, || {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            write_emsg(emsg, "Invalid TIFF handle");
            return 0;
        };
        let hdr = match build_rgba_header(handle.file_ref()) {
            Ok(h) => h,
            Err(e) => {
                write_emsg(emsg, &e.to_string());
                return 0;
            }
        };
        match cabi_rgba_image_ok(&hdr) {
            Ok(()) => 1,
            Err(e) => {
                write_emsg(emsg, &e.to_string());
                0
            }
        }
    })
}

/// Initializes a `TIFFRGBAImage` state from the active directory of `tif`.
///
/// # Safety
///
/// `img` must be null or point to writable `TIFFRGBAImage`; `tif` must be null or live;
/// `emsg` must be null or a writable `char[1024]` buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRGBAImageBegin(
    img: *mut TiffRgbaImage,
    tif: *mut Tiff,
    stop: c_int,
    emsg: *mut c_char,
) -> c_int {
    catch_c(0, || {
        if img.is_null() {
            write_emsg(emsg, "TIFFRGBAImage pointer is NULL");
            return 0;
        }
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            write_emsg(emsg, "Invalid TIFF handle");
            return 0;
        };
        let file = handle.file_ref();
        let hdr = match build_rgba_header(file) {
            Ok(h) => h,
            Err(e) => {
                write_emsg(emsg, &e.to_string());
                return 0;
            }
        };
        if let Err(e) = cabi_rgba_image_ok(&hdr) {
            write_emsg(emsg, &e.to_string());
            return 0;
        }

        let alpha = match hdr.extra_samples.first().copied() {
            Some(color::ExtraSample::AssociatedAlpha) => 1,
            Some(color::ExtraSample::UnassociatedAlpha) => 2,
            Some(color::ExtraSample::Unspecified) | None
                if hdr.photometric == Photometric::Rgb && hdr.samples_per_pixel == 4 =>
            {
                1
            }
            _ => 0,
        };
        let [redcmap, greencmap, bluecmap] = if hdr.photometric == Photometric::Palette {
            match alloc_palette_cmaps(file, hdr.bits_per_sample) {
                Ok(cmaps) => cmaps,
                Err(e) => {
                    write_emsg(emsg, &e.to_string());
                    return 0;
                }
            }
        } else {
            [std::ptr::null_mut(); 3]
        };
        let is_contig = hdr.planar_config == PlanarConfig::Contig;
        let put = if is_contig {
            TiffRgbaPut::from_contig(Some(cabi_default_put_contig))
        } else {
            TiffRgbaPut::from_separate(Some(cabi_default_put_separate))
        };

        let init = TiffRgbaImage {
            tif,
            stoponerr: stop,
            is_contig: c_int::from(is_contig),
            alpha,
            width: hdr.width,
            height: hdr.height,
            bitspersample: hdr.bits_per_sample,
            samplesperpixel: hdr.samples_per_pixel,
            orientation: hdr.orientation as u16,
            req_orientation: color::Orientation::BotLeft as u16,
            photometric: hdr.photometric as u16,
            redcmap,
            greencmap,
            bluecmap,
            get: Some(cabi_default_rgba_get),
            put,
            map: std::ptr::null_mut(),
            bw_map: std::ptr::null_mut(),
            pal_map: std::ptr::null_mut(),
            ycbcr: std::ptr::null_mut(),
            cielab: std::ptr::null_mut(),
            ua_to_aa: std::ptr::null_mut(),
            bitdepth16_to_8: std::ptr::null_mut(),
            row_offset: 0,
            col_offset: 0,
        };
        // SAFETY: Caller guarantees `img` points to writable `TiffRgbaImage`.
        unsafe { img.write(init) };
        1
    })
}

/// Computes destination element count if `w * h * 4` fits within Rust slice limits (`<= isize::MAX`).
fn rgba_dst_len(w: u32, h: u32) -> Option<usize> {
    let byte_len = (u64::from(w) * u64::from(h)).checked_mul(4)?;
    #[cfg(target_pointer_width = "64")]
    #[allow(clippy::cast_possible_truncation)]
    let byte_usize = byte_len as usize;
    #[cfg(not(target_pointer_width = "64"))]
    let byte_usize = usize::try_from(byte_len).ok()?;
    let _ = isize::try_from(byte_usize).ok()?;
    Some(byte_usize / std::mem::size_of::<u32>())
}

/// Validates pixel-slice bounds and constructs a mutable `w * h` RGBA destination slice.
///
/// # Safety
///
/// `raster` must be non-null and writable for `w * h` `u32` pixels.
unsafe fn rgba_dst_slice<'a>(raster: *mut u32, w: u32, h: u32) -> Option<&'a mut [u32]> {
    if raster.is_null() {
        return None;
    }
    let dst_len = rgba_dst_len(w, h)?;
    // SAFETY: Caller guarantees `raster` has capacity for `dst_len` `u32` pixels and
    // `dst_len * 4 <= isize::MAX` satisfies `slice::from_raw_parts_mut` preconditions.
    let dst = unsafe { std::slice::from_raw_parts_mut(raster, dst_len) };
    Some(dst)
}

fn decode_rgba_for_get(
    tif: *mut Tiff,
    req_orient: color::Orientation,
    stop_on_err: bool,
) -> std::result::Result<color::RgbaImage, String> {
    // SAFETY: Caller guarantees `tif` inside `img` is exclusively available.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return Err(String::from("invalid TIFF handle"));
    };
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let file = handle.file_mut();
    build_rgba_header(file)
        .and_then(|hdr| cabi_rgba_image_ok(&hdr))
        .map_err(|e| e.to_string())?;
    file.read_rgba_image_oriented(req_orient, stop_on_err)
        .map_err(|e| e.to_string())
}

#[derive(Clone, Copy)]
enum CustomPut {
    Contig(
        unsafe extern "C" fn(*mut TiffRgbaImage, *mut u32, u32, u32, u32, u32, i32, i32, *mut u8),
    ),
    Separate(
        unsafe extern "C" fn(
            *mut TiffRgbaImage,
            *mut u32,
            u32,
            u32,
            u32,
            u32,
            i32,
            i32,
            *mut u8,
            *mut u8,
            *mut u8,
            *mut u8,
        ),
    ),
}

struct ClipWindow {
    dy_start: usize,
    dx_start: usize,
    sy_start: usize,
    sx_start: usize,
    draw_w: usize,
    draw_h: usize,
}

const fn oriented_flips(
    src_orient: color::Orientation,
    req_orient: color::Orientation,
) -> (bool, bool) {
    let (sx, sy) = src_orient.libtiff_flip_flags();
    let (dx, dy) = req_orient.libtiff_flip_flags();
    (sx != dx, sy != dy)
}

#[allow(clippy::too_many_arguments)]
fn compute_clip_window(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    row_off: i32,
    col_off: i32,
    flip_x: bool,
    flip_y: bool,
) -> Option<ClipWindow> {
    let ro = usize::try_from(row_off).ok()?;
    let co = usize::try_from(col_off).ok()?;
    if ro >= src_h || co >= src_w {
        return None;
    }
    let draw_h = (src_h - ro).min(dst_h);
    let draw_w = (src_w - co).min(dst_w);
    if draw_h == 0 || draw_w == 0 {
        return None;
    }
    let (sy_start, dy_start) = if flip_y {
        (src_h - (ro + draw_h), dst_h - draw_h)
    } else {
        (ro, 0)
    };
    let (sx_start, dx_start) = if flip_x {
        (src_w - (co + draw_w), dst_w - draw_w)
    } else {
        (co, 0)
    };
    Some(ClipWindow {
        dy_start,
        dx_start,
        sy_start,
        sx_start,
        draw_w,
        draw_h,
    })
}

fn alloc_sep_planes(
    tracker: &AllocTracker,
    n_px: usize,
    want_alpha: bool,
) -> std::result::Result<(Vec<Vec<u8>>, AllocReservation<'_>), String> {
    let plane_count = if want_alpha { 4usize } else { 3usize };
    let Some(total_plane_bytes) = n_px.checked_mul(plane_count) else {
        return Err(String::from("RGBA plane size overflow"));
    };
    let Ok(res) = tracker.try_alloc(total_plane_bytes as u64) else {
        return Err(String::from("allocation limit exceeded"));
    };
    let mut planes = Vec::with_capacity(plane_count);
    for _ in 0..plane_count {
        let mut p = Vec::new();
        if p.try_reserve_exact(n_px).is_err() {
            return Err(String::from("out of memory allocating RGBA planes"));
        }
        planes.push(p);
    }
    Ok((planes, res))
}

fn alloc_tracked_zeroed(
    tracker: &AllocTracker,
    len: usize,
) -> std::result::Result<(Vec<u8>, AllocReservation<'_>), String> {
    const _: () = assert!(usize::BITS <= 64);
    let bytes = len as u64;
    let res = tracker.try_alloc(bytes).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    if buf.try_reserve_exact(len).is_err() {
        return Err(String::from("out of memory allocating RGBA scratch buffer"));
    }
    buf.resize(len, 0);
    Ok((buf, res))
}

fn copy_oriented_row(dst_row: &mut [u8], src_row: &[u8], px_bytes: usize, flip_x: bool) {
    if !flip_x {
        dst_row.copy_from_slice(src_row);
        return;
    }
    for (dpx, spx) in dst_row
        .chunks_exact_mut(px_bytes)
        .zip(src_row.chunks_exact(px_bytes).rev())
    {
        dpx.copy_from_slice(spx);
    }
}

struct RawContigForPut {
    width: usize,
    height: usize,
    px_bytes: usize,
    pixels: Vec<u8>,
    read_errors: Vec<String>,
}

fn check_unit_span(copy_rows: usize, row_stride: usize, buf_len: usize) -> bool {
    copy_rows
        .checked_mul(row_stride)
        .is_some_and(|need| need <= buf_len)
}

fn checked_raw_dims(w: usize, h: usize, bytes_per_px: usize) -> Option<(usize, usize)> {
    let rb = w.checked_mul(bytes_per_px)?;
    let tot = h.checked_mul(rb)?;
    Some((rb, tot))
}

fn alloc_unit_scratch<'a>(
    file: &TiffFile<CabiIo>,
    tracker: &'a AllocTracker,
    unit_w: usize,
    unit_h: usize,
    elem_bytes: usize,
    is_tiled: bool,
) -> std::result::Result<(usize, Vec<u8>, AllocReservation<'a>), String> {
    let Some(unit_rb) = unit_w.checked_mul(elem_bytes) else {
        return Err(String::from("unit row size overflow"));
    };
    let unit_sz = if is_tiled {
        match file.tile_size() {
            Ok(sz) => sz,
            Err(_) => return Err(String::from("tile size overflow")),
        }
    } else {
        match file.strip_size() {
            Ok(sz) => sz,
            Err(_) => return Err(String::from("strip size overflow")),
        }
    };
    if !check_unit_span(unit_h, unit_rb, unit_sz) {
        return Err(String::from("unit buffer span mismatch"));
    }
    let (buf, res) = alloc_tracked_zeroed(tracker, unit_sz)?;
    Ok((unit_rb, buf, res))
}

#[allow(clippy::needless_pass_by_value)]
fn tiff_err_string(e: TiffError) -> String {
    e.to_string()
}

fn read_raw_contig_for_put(
    tif: *mut Tiff,
    st_spp: u16,
    st_bps: u16,
    req_orient: color::Orientation,
    stop_on_err: bool,
) -> std::result::Result<Option<RawContigForPut>, String> {
    use color::Orientation::{BotLeft, BotRight, TopLeft, TopRight};
    // SAFETY: Caller guarantees `tif` inside `img` is exclusively available.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return Ok(None);
    };
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let tracker = handle.file.tracker_arc();
    let file = handle.file_mut();
    let hdr = build_rgba_header(file).map_err(tiff_err_string)?;
    cabi_rgba_image_ok(&hdr).map_err(tiff_err_string)?;
    if hdr.planar_config != PlanarConfig::Contig
        || !matches!(hdr.bits_per_sample, 8 | 16)
        || !matches!(
            hdr.photometric,
            Photometric::MinIsWhite
                | Photometric::MinIsBlack
                | Photometric::Rgb
                | Photometric::Palette
                | Photometric::Separated
        )
        || hdr.sample_format != SampleFormat::Uint
        || st_spp != hdr.samples_per_pixel
        || st_bps != hdr.bits_per_sample
        || !matches!(hdr.orientation, TopLeft | TopRight | BotRight | BotLeft)
        || !matches!(req_orient, TopLeft | TopRight | BotRight | BotLeft)
    {
        return Ok(None);
    }
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let bps_bytes = usize::from(hdr.bits_per_sample / 8);
    let px_bytes = usize::from(hdr.samples_per_pixel) * bps_bytes;
    let Some((row_bytes, total_bytes)) = checked_raw_dims(w, h, px_bytes) else {
        return Err(String::from("raw contig image size overflow"));
    };
    let (mut pixels, _img_res) = alloc_tracked_zeroed(&tracker, total_bytes)?;
    let (flip_x, flip_y) = oriented_flips(hdr.orientation, req_orient);
    let mut read_errors = Vec::new();

    if hdr.is_tiled {
        let tw = hdr.tile_width as usize;
        let tl = hdr.tile_length as usize;
        let (tile_rb, mut tile_buf, _unit_res) =
            alloc_unit_scratch(file, &tracker, tw, tl.min(h), px_bytes, true)?;
        let tx_count = w.div_ceil(tw);
        let ty_count = h.div_ceil(tl);
        let mut tile_idx = 0u32;
        for ty in 0..ty_count {
            let y0 = ty * tl;
            let copy_rows = tl.min(h - y0);
            for tx in 0..tx_count {
                let x0 = tx * tw;
                let copy_cols = tw.min(w - x0);
                if let Err(err) = file.read_encoded_tile(tile_idx, &mut tile_buf) {
                    if stop_on_err {
                        return Err(err.to_string());
                    }
                    read_errors.push(err.to_string());
                    tile_idx += 1;
                    continue;
                }
                let span = copy_cols * px_bytes;
                for ry in 0..copy_rows {
                    let y = y0 + ry;
                    let dy = if flip_y { h - 1 - y } else { y };
                    let dst_x0 = if flip_x { w - x0 - copy_cols } else { x0 };
                    let dst_off = dy * row_bytes + dst_x0 * px_bytes;
                    let src_off = ry * tile_rb;
                    copy_oriented_row(
                        &mut pixels[dst_off..dst_off + span],
                        &tile_buf[src_off..src_off + span],
                        px_bytes,
                        flip_x,
                    );
                }
                tile_idx += 1;
            }
        }
    } else {
        let rps = hdr.rows_per_strip.max(1) as usize;
        let (_strip_rb, mut strip_buf, _unit_res) =
            alloc_unit_scratch(file, &tracker, w, rps.min(h), px_bytes, false)?;
        let n_strips = h.div_ceil(rps);
        for s in 0..n_strips {
            let y0 = s * rps;
            let copy_rows = rps.min(h - y0);
            #[allow(clippy::cast_possible_truncation)]
            let s_u32 = s as u32;
            if let Err(err) = file.read_encoded_strip(s_u32, &mut strip_buf) {
                if stop_on_err {
                    return Err(err.to_string());
                }
                read_errors.push(err.to_string());
                continue;
            }
            for ry in 0..copy_rows {
                let y = y0 + ry;
                let dy = if flip_y { h - 1 - y } else { y };
                let dst_off = dy * row_bytes;
                let src_off = ry * row_bytes;
                copy_oriented_row(
                    &mut pixels[dst_off..dst_off + row_bytes],
                    &strip_buf[src_off..src_off + row_bytes],
                    px_bytes,
                    flip_x,
                );
            }
        }
    }

    Ok(Some(RawContigForPut {
        width: w,
        height: h,
        px_bytes,
        pixels,
        read_errors,
    }))
}

struct RawSeparateForPut {
    width: usize,
    height: usize,
    planes: [Vec<u8>; 4],
    want_alpha: bool,
    read_errors: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn copy_sep_plane_row(
    dst_plane: &mut [u8],
    src_row: &[u8],
    dy: usize,
    x0: usize,
    w: usize,
    copy_cols: usize,
    bps_bytes: usize,
    flip_x: bool,
    invert: bool,
) {
    let row_start = dy * w;
    if bps_bytes == 1 && !invert {
        if flip_x {
            let dst_x0 = w - x0 - copy_cols;
            for (dst_slot, &src_val) in dst_plane
                [row_start + dst_x0..row_start + dst_x0 + copy_cols]
                .iter_mut()
                .zip(src_row[..copy_cols].iter().rev())
            {
                *dst_slot = src_val;
            }
        } else {
            dst_plane[row_start + x0..row_start + x0 + copy_cols]
                .copy_from_slice(&src_row[..copy_cols]);
        }
        return;
    }
    for rx in 0..copy_cols {
        let raw = if bps_bytes == 2 {
            let v16 = u16::from_ne_bytes([src_row[rx * 2], src_row[rx * 2 + 1]]);
            color::bitdepth_16_to_8(v16)
        } else {
            src_row[rx]
        };
        let val = if invert { 255 - raw } else { raw };
        let dx = if flip_x { w - 1 - (x0 + rx) } else { x0 + rx };
        dst_plane[row_start + dx] = val;
    }
}

#[allow(clippy::too_many_lines)]
fn read_raw_separate_for_put(
    tif: *mut Tiff,
    st_spp: u16,
    st_bps: u16,
    st_alpha: c_int,
    req_orient: color::Orientation,
    stop_on_err: bool,
) -> std::result::Result<Option<RawSeparateForPut>, String> {
    use color::Orientation::{BotLeft, BotRight, TopLeft, TopRight};
    // SAFETY: Caller guarantees `tif` inside `img` is exclusively available.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return Ok(None);
    };
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let tracker = handle.file.tracker_arc();
    let file = handle.file_mut();
    let hdr = build_rgba_header(file).map_err(tiff_err_string)?;
    cabi_rgba_image_ok(&hdr).map_err(tiff_err_string)?;
    let photo_ok = match hdr.photometric {
        Photometric::Rgb => hdr.samples_per_pixel >= 3,
        Photometric::MinIsWhite | Photometric::MinIsBlack => hdr.samples_per_pixel >= 1,
        _ => false,
    };
    if hdr.planar_config != PlanarConfig::Separate
        || !matches!(hdr.bits_per_sample, 8 | 16)
        || hdr.sample_format != SampleFormat::Uint
        || !photo_ok
        || st_spp != hdr.samples_per_pixel
        || st_bps != hdr.bits_per_sample
        || !matches!(hdr.orientation, TopLeft | TopRight | BotRight | BotLeft)
        || !matches!(req_orient, TopLeft | TopRight | BotRight | BotLeft)
    {
        return Ok(None);
    }

    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let bps_bytes = usize::from(hdr.bits_per_sample / 8);
    let Some((_, n_px)) = checked_raw_dims(w, h, 1) else {
        return Err(String::from("raw separate image size overflow"));
    };
    let want_alpha = st_alpha != 0;
    let n_planes = if want_alpha { 4usize } else { 3usize };
    let (mut sep_vecs, _plane_res) = alloc_sep_planes(&tracker, n_px, want_alpha)?;
    for p in &mut sep_vecs {
        p.resize(n_px, 0);
    }
    let mut out_planes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, v) in sep_vecs.into_iter().take(n_planes).enumerate() {
        out_planes[idx] = v;
    }

    let is_rgb = hdr.photometric == Photometric::Rgb;
    let has_alpha_plane = want_alpha
        && ((is_rgb && hdr.samples_per_pixel >= 4) || (!is_rgb && hdr.samples_per_pixel >= 2));
    let mut plane_jobs: [(u16, usize, bool); 4] = [(0, 0, false); 4];
    let mut n_jobs = 0usize;
    if is_rgb {
        for c in 0..3usize {
            #[allow(clippy::cast_possible_truncation)]
            {
                plane_jobs[n_jobs] = (c as u16, c, false);
            }
            n_jobs += 1;
        }
        if has_alpha_plane {
            plane_jobs[n_jobs] = (3, 3, false);
            n_jobs += 1;
        }
    } else {
        plane_jobs[n_jobs] = (0, 0, hdr.photometric == Photometric::MinIsWhite);
        n_jobs += 1;
        if has_alpha_plane {
            plane_jobs[n_jobs] = (1, 3, false);
            n_jobs += 1;
        }
    }

    let (flip_x, flip_y) = oriented_flips(hdr.orientation, req_orient);
    let mut read_errors = Vec::new();

    if hdr.is_tiled {
        let tw = hdr.tile_width as usize;
        let tl = hdr.tile_length as usize;
        let (tile_rb, mut tile_buf, _unit_res) =
            alloc_unit_scratch(file, &tracker, tw, tl.min(h), bps_bytes, true)?;
        let tx_count = w.div_ceil(tw);
        let ty_count = h.div_ceil(tl);
        let dz = tag_u32(file, tag_ids::IMAGEDEPTH).unwrap_or(1).max(1) as usize;
        let td = tag_u32(file, tag_ids::TILEDEPTH).unwrap_or(1).max(1) as usize;
        let tiles_per_plane = tx_count * ty_count * dz.div_ceil(td);
        for &(src_plane, dst_plane, invert) in &plane_jobs[..n_jobs] {
            let plane_base = usize::from(src_plane) * tiles_per_plane;
            for ty in 0..ty_count {
                let y0 = ty * tl;
                let copy_rows = tl.min(h - y0);
                for tx in 0..tx_count {
                    let x0 = tx * tw;
                    let copy_cols = tw.min(w - x0);
                    #[allow(clippy::cast_possible_truncation)]
                    let tile_idx = (plane_base + ty * tx_count + tx) as u32;
                    if let Err(err) = file.read_encoded_tile(tile_idx, &mut tile_buf) {
                        if stop_on_err {
                            return Err(err.to_string());
                        }
                        read_errors.push(err.to_string());
                        continue;
                    }
                    let span = copy_cols * bps_bytes;
                    for ry in 0..copy_rows {
                        let y = y0 + ry;
                        let dy = if flip_y { h - 1 - y } else { y };
                        let src_off = ry * tile_rb;
                        copy_sep_plane_row(
                            &mut out_planes[dst_plane],
                            &tile_buf[src_off..src_off + span],
                            dy,
                            x0,
                            w,
                            copy_cols,
                            bps_bytes,
                            flip_x,
                            invert,
                        );
                    }
                }
            }
        }
    } else {
        let rps = hdr.rows_per_strip.max(1) as usize;
        let (row_bytes, mut strip_buf, _unit_res) =
            alloc_unit_scratch(file, &tracker, w, rps.min(h), bps_bytes, false)?;
        let n_strips = h.div_ceil(rps);
        for &(src_plane, dst_plane, invert) in &plane_jobs[..n_jobs] {
            let plane_base = usize::from(src_plane) * n_strips;
            for s in 0..n_strips {
                let y0 = s * rps;
                let copy_rows = rps.min(h - y0);
                #[allow(clippy::cast_possible_truncation)]
                let strip_idx = (plane_base + s) as u32;
                if let Err(err) = file.read_encoded_strip(strip_idx, &mut strip_buf) {
                    if stop_on_err {
                        return Err(err.to_string());
                    }
                    read_errors.push(err.to_string());
                    continue;
                }
                for ry in 0..copy_rows {
                    let y = y0 + ry;
                    let dy = if flip_y { h - 1 - y } else { y };
                    let src_off = ry * row_bytes;
                    copy_sep_plane_row(
                        &mut out_planes[dst_plane],
                        &strip_buf[src_off..src_off + row_bytes],
                        dy,
                        0,
                        w,
                        w,
                        bps_bytes,
                        flip_x,
                        invert,
                    );
                }
            }
        }
    }

    if !is_rgb {
        let (left, right) = out_planes.split_at_mut(1);
        right[0].copy_from_slice(&left[0]);
        right[1].copy_from_slice(&left[0]);
    }
    if want_alpha && !has_alpha_plane {
        out_planes[3].fill(0xFF);
    }

    Ok(Some(RawSeparateForPut {
        width: w,
        height: h,
        planes: out_planes,
        want_alpha,
        read_errors,
    }))
}

fn dispatch_custom_put(
    img: *mut TiffRgbaImage,
    dst: &mut [u32],
    w: u32,
    h: u32,
    put_kind: CustomPut,
) -> c_int {
    const _: () = assert!(usize::BITS >= 64);
    // SAFETY: Caller guarantees `img` is valid for the duration of `TIFFRGBAImageGet`.
    let (tif, st_spp, st_bps, st_alpha, row_off, col_off, src_orient, req_orient, stop_on_err) = unsafe {
        let st = &*img;
        (
            st.tif,
            st.samplesperpixel,
            st.bitspersample,
            st.alpha,
            st.row_offset,
            st.col_offset,
            color::Orientation::from_u16(st.orientation).unwrap_or(color::Orientation::TopLeft),
            color::Orientation::from_u16(st.req_orientation).unwrap_or(color::Orientation::BotLeft),
            st.stoponerr != 0,
        )
    };
    if row_off < 0 || col_off < 0 {
        emit_tif_error(
            tif,
            "TIFFRGBAImageGet",
            &format!("negative row/col offset ({row_off}, {col_off})"),
            &[],
        );
        return 0;
    }
    let (flip_x, flip_y) = oriented_flips(src_orient, req_orient);
    let tracker = {
        // SAFETY: Caller guarantees `tif` is null or a live `CabiTiff`.
        let Some(handle) = (unsafe { borrow_tif(tif) }) else {
            return 0;
        };
        handle.file.tracker_arc()
    };

    match put_kind {
        CustomPut::Contig(put_contig) => {
            match read_raw_contig_for_put(tif, st_spp, st_bps, req_orient, stop_on_err) {
                Ok(Some(mut raw)) => {
                    for err_msg in &raw.read_errors {
                        emit_tif_error(tif, "TIFFRGBAImageGet", err_msg, &[]);
                    }
                    if let Some(cw) = compute_clip_window(
                        raw.width, raw.height, w as usize, h as usize, row_off, col_off, flip_x,
                        flip_y,
                    ) && let (Ok(draw_w), Ok(draw_h), Ok(fromskew), Ok(toskew)) = (
                        u32::try_from(cw.draw_w),
                        u32::try_from(cw.draw_h),
                        i32::try_from(raw.width - cw.draw_w),
                        i32::try_from(w as usize - cw.draw_w),
                    ) {
                        let src_start = (cw.sy_start * raw.width + cw.sx_start) * raw.px_bytes;
                        let dst_start = cw.dy_start * (w as usize) + cw.dx_start;
                        // SAFETY: `dst_start < dst.len()`, `src_start < raw.pixels.len()`,
                        // and `fromskew`/`toskew` match exact `(raw.width, w)` strides.
                        unsafe {
                            put_contig(
                                img,
                                dst.as_mut_ptr().add(dst_start),
                                0,
                                0,
                                draw_w,
                                draw_h,
                                fromskew,
                                toskew,
                                raw.pixels.as_mut_ptr().add(src_start),
                            );
                        }
                    }
                    return c_int::from(!stop_on_err || raw.read_errors.is_empty());
                }
                Ok(None) => {}
                Err(msg) => {
                    emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                    return 0;
                }
            }
        }
        CustomPut::Separate(put_sep) => {
            match read_raw_separate_for_put(tif, st_spp, st_bps, st_alpha, req_orient, stop_on_err)
            {
                Ok(Some(mut raw)) => {
                    for err_msg in &raw.read_errors {
                        emit_tif_error(tif, "TIFFRGBAImageGet", err_msg, &[]);
                    }
                    if let Some(cw) = compute_clip_window(
                        raw.width, raw.height, w as usize, h as usize, row_off, col_off, flip_x,
                        flip_y,
                    ) && let (Ok(draw_w), Ok(draw_h), Ok(fromskew), Ok(toskew)) = (
                        u32::try_from(cw.draw_w),
                        u32::try_from(cw.draw_h),
                        i32::try_from(raw.width - cw.draw_w),
                        i32::try_from(w as usize - cw.draw_w),
                    ) {
                        let src_start = cw.sy_start * raw.width + cw.sx_start;
                        let dst_start = cw.dy_start * (w as usize) + cw.dx_start;
                        let [r_plane, g_plane, b_plane, a_plane] = &mut raw.planes;
                        let a_ptr = if raw.want_alpha {
                            // SAFETY: `src_start < a_plane.len()`.
                            unsafe { a_plane.as_mut_ptr().add(src_start) }
                        } else {
                            std::ptr::null_mut()
                        };
                        // SAFETY: `dst_start < dst.len()`, `src_start < plane.len()`,
                        // and `fromskew`/`toskew` match exact `(raw.width, w)` strides.
                        unsafe {
                            put_sep(
                                img,
                                dst.as_mut_ptr().add(dst_start),
                                0,
                                0,
                                draw_w,
                                draw_h,
                                fromskew,
                                toskew,
                                r_plane.as_mut_ptr().add(src_start),
                                g_plane.as_mut_ptr().add(src_start),
                                b_plane.as_mut_ptr().add(src_start),
                                a_ptr,
                            );
                        }
                    }
                    return c_int::from(!stop_on_err || raw.read_errors.is_empty());
                }
                Ok(None) => {}
                Err(msg) => {
                    emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                    return 0;
                }
            }
        }
    }

    let rgba = match decode_rgba_for_get(tif, req_orient, stop_on_err) {
        Ok(data) => data,
        Err(msg) => {
            emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
            return 0;
        }
    };
    for err_msg in &rgba.read_errors {
        emit_tif_error(tif, "TIFFRGBAImageGet", err_msg, &[]);
    }
    let Some(cw) = compute_clip_window(
        rgba.width as usize,
        rgba.height as usize,
        w as usize,
        h as usize,
        row_off,
        col_off,
        flip_x,
        flip_y,
    ) else {
        return c_int::from(!stop_on_err || rgba.read_errors.is_empty());
    };
    #[allow(clippy::cast_possible_truncation)]
    let (draw_w, draw_h) = (cw.draw_w as u32, cw.draw_h as u32);
    let Ok(toskew) = i32::try_from(w as usize - cw.draw_w) else {
        return 0;
    };
    let n_px = cw.draw_w * cw.draw_h;
    let src_w = rgba.width as usize;
    let dst_start = cw.dy_start * (w as usize) + cw.dx_start;
    match put_kind {
        CustomPut::Contig(put_contig) => {
            let cb_spp = usize::from(st_spp).max(1);
            let sample_bytes = if st_bps == 16 { 2usize } else { 1usize };
            let px_bytes = cb_spp * sample_bytes;
            let Some(packed_len) = n_px.checked_mul(px_bytes) else {
                return 0;
            };
            let (mut packed, _res) = match alloc_tracked_zeroed(&tracker, packed_len) {
                Ok(pair) => pair,
                Err(msg) => {
                    emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                    return 0;
                }
            };
            let mut out_off = 0usize;
            for ry in 0..cw.draw_h {
                let src_row = (cw.sy_start + ry) * src_w + cw.sx_start;
                for rx in 0..cw.draw_w {
                    let [rv, gv, bv, av] = rgba.pixels[src_row + rx].to_le_bytes();
                    let chs = [rv, gv, bv, av];
                    let fill_chs = if cb_spp <= 2 { 1 } else { cb_spp.min(4) };
                    for c_idx in 0..fill_chs {
                        let v = chs[c_idx];
                        if sample_bytes == 2 {
                            let bytes = u16::from_be_bytes([v, v]).to_ne_bytes();
                            packed[out_off + c_idx * 2] = bytes[0];
                            packed[out_off + c_idx * 2 + 1] = bytes[1];
                        } else {
                            packed[out_off + c_idx] = v;
                        }
                    }
                    if cb_spp == 2 {
                        if sample_bytes == 2 {
                            let bytes = u16::from_be_bytes([av, av]).to_ne_bytes();
                            packed[out_off + 2] = bytes[0];
                            packed[out_off + 3] = bytes[1];
                        } else {
                            packed[out_off + 1] = av;
                        }
                    }
                    out_off += px_bytes;
                }
            }
            // SAFETY: `packed` holds `draw_w * draw_h * cb_spp * sample_bytes` bytes (`fromskew == 0`),
            // matching `(*img).samplesperpixel` and `(*img).bitspersample`.
            unsafe {
                put_contig(
                    img,
                    dst.as_mut_ptr().add(dst_start),
                    0,
                    0,
                    draw_w,
                    draw_h,
                    0,
                    toskew,
                    packed.as_mut_ptr(),
                );
            }
        }
        CustomPut::Separate(put_sep) => {
            let want_alpha = st_alpha != 0;
            let (mut planes, _plane_res) = match alloc_sep_planes(&tracker, n_px, want_alpha) {
                Ok(pair) => pair,
                Err(msg) => {
                    emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                    return 0;
                }
            };
            let (mut as_, mut bs, mut gs, mut rs) = (
                if want_alpha {
                    planes.pop().unwrap_or_default()
                } else {
                    Vec::new()
                },
                planes.pop().unwrap_or_default(),
                planes.pop().unwrap_or_default(),
                planes.pop().unwrap_or_default(),
            );
            for ry in 0..cw.draw_h {
                let src_row = (cw.sy_start + ry) * src_w + cw.sx_start;
                for rx in 0..cw.draw_w {
                    let [rv, gv, bv, av] = rgba.pixels[src_row + rx].to_le_bytes();
                    rs.push(rv);
                    gs.push(gv);
                    bs.push(bv);
                    if want_alpha {
                        as_.push(av);
                    }
                }
            }
            let a_ptr = if want_alpha {
                as_.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            // SAFETY: Valid `img`, clipped `dst`, and separate R/G/B/(optional A) planes (`fromskew == 0`).
            unsafe {
                put_sep(
                    img,
                    dst.as_mut_ptr().add(dst_start),
                    0,
                    0,
                    draw_w,
                    draw_h,
                    0,
                    toskew,
                    rs.as_mut_ptr(),
                    gs.as_mut_ptr(),
                    bs.as_mut_ptr(),
                    a_ptr,
                );
            }
        }
    }
    c_int::from(!stop_on_err || rgba.read_errors.is_empty())
}

unsafe extern "C" fn cabi_default_rgba_get(
    img: *mut TiffRgbaImage,
    raster: *mut u32,
    w: u32,
    h: u32,
) -> c_int {
    catch_c(0, || {
        if img.is_null() || raster.is_null() || w == 0 || h == 0 {
            return 0;
        }
        // SAFETY: Caller checked `img` and `raster` non-null; `w > 0 && h > 0`.
        let st = unsafe { &*img };
        let tif = st.tif;
        let stop_on_err = st.stoponerr != 0;
        let src_orient =
            color::Orientation::from_u16(st.orientation).unwrap_or(color::Orientation::TopLeft);
        let req_orient =
            color::Orientation::from_u16(st.req_orientation).unwrap_or(color::Orientation::BotLeft);
        let row_off = st.row_offset;
        let col_off = st.col_offset;
        let img_w = st.width;
        let img_h = st.height;
        let is_contig = st.is_contig != 0;
        // SAFETY: Inspects active `put` union member matching `is_contig`.
        let custom_contig = if is_contig {
            unsafe { st.put.contig }
                .filter(|&f| f as usize != (cabi_default_put_contig as *const () as usize))
        } else {
            None
        };
        // SAFETY: Inspects active `put` union member matching `!is_contig`.
        let custom_separate = if is_contig {
            None
        } else {
            unsafe { st.put.separate }
                .filter(|&f| f as usize != (cabi_default_put_separate as *const () as usize))
        };

        // SAFETY: `raster` is non-null and caller guarantees `w * h` writable `u32` capacity.
        let Some(dst) = (unsafe { rgba_dst_slice(raster, w, h) }) else {
            return 0;
        };

        let custom_put = custom_contig
            .map(CustomPut::Contig)
            .or_else(|| custom_separate.map(CustomPut::Separate));
        if let Some(put_kind) = custom_put {
            return dispatch_custom_put(img, dst, w, h, put_kind);
        }

        if row_off < 0 || col_off < 0 {
            emit_tif_error(
                tif,
                "TIFFRGBAImageGet",
                &format!("negative row/col offset ({row_off}, {col_off})"),
                &[],
            );
            return 0;
        }

        if row_off == 0 && col_off == 0 && w == img_w && h == img_h {
            let direct_res = {
                // SAFETY: Caller guarantees `tif` inside `img` is exclusively available.
                let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
                    return 0;
                };
                handle.ensure_direct_strips();
                let dst_bytes = (dst.len() as u64).saturating_mul(4);
                if handle.direct_strips.none_ok
                    && handle.file.tracker().check_single(dst_bytes).is_ok()
                    && let Some(mapped) = handle.file.io().mapped_bytes()
                    && (try_direct_gray1_rgba(
                        &handle.direct_strips,
                        mapped,
                        dst,
                        w as usize,
                        h as usize,
                        req_orient,
                    ) || try_direct_cmyk8_rgba(
                        &handle.direct_strips,
                        mapped,
                        dst,
                        w as usize,
                        h as usize,
                        req_orient,
                    ))
                {
                    return 1;
                }
                let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
                let file = handle.file_mut();
                if let Err(e) = build_rgba_header(file).and_then(|hdr| cabi_rgba_image_ok(&hdr)) {
                    Err(e.to_string())
                } else {
                    file.read_rgba_image_oriented_into(dst, req_orient, stop_on_err)
                        .map_err(|e| e.to_string())
                }
            };
            return match direct_res {
                Ok((_pal_warn, read_errors)) => {
                    for err_msg in &read_errors {
                        emit_tif_error(tif, "TIFFRGBAImageGet", err_msg, &[]);
                    }
                    c_int::from(!stop_on_err || read_errors.is_empty())
                }
                Err(msg) => {
                    emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                    0
                }
            };
        }

        let rgba = match decode_rgba_for_get(tif, req_orient, stop_on_err) {
            Ok(img_data) => img_data,
            Err(msg) => {
                emit_tif_error(tif, "TIFFRGBAImageGet", &msg, &[]);
                return 0;
            }
        };
        for err_msg in &rgba.read_errors {
            emit_tif_error(tif, "TIFFRGBAImageGet", err_msg, &[]);
        }
        let src_w = rgba.width as usize;
        let src_h = rgba.height as usize;
        let dst_w = w as usize;
        let dst_h = h as usize;
        let (flip_x, flip_y) = oriented_flips(src_orient, req_orient);
        if let Some(cw) =
            compute_clip_window(src_w, src_h, dst_w, dst_h, row_off, col_off, flip_x, flip_y)
        {
            for ry in 0..cw.draw_h {
                let src_row = (cw.sy_start + ry) * src_w + cw.sx_start;
                let dst_row = (cw.dy_start + ry) * dst_w + cw.dx_start;
                dst[dst_row..dst_row + cw.draw_w]
                    .copy_from_slice(&rgba.pixels[src_row..src_row + cw.draw_w]);
            }
        }
        c_int::from(!stop_on_err || rgba.read_errors.is_empty())
    })
}

/// Decodes and converts image pixels into caller-provided `w x h` `ABGR` `raster`.
///
/// # Safety
///
/// `img` must be initialized by [`TIFFRGBAImageBegin`]; `raster` must be valid for writes
/// of `w * h` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRGBAImageGet(
    img: *mut TiffRgbaImage,
    raster: *mut u32,
    w: u32,
    h: u32,
) -> c_int {
    catch_c(0, || {
        if img.is_null() || raster.is_null() || w == 0 || h == 0 {
            return 0;
        }
        // SAFETY: Caller guarantees `img` is a live initialized `TiffRgbaImage`.
        let st = unsafe { &*img };
        let Some(get_fn) = st.get else {
            return 0;
        };
        if get_fn as usize != (cabi_default_rgba_get as *const () as usize) {
            // SAFETY: Caller installed a custom `img.get` callback matching `<tiffio.h>`.
            return unsafe { get_fn(img, raster, w, h) };
        }
        // SAFETY: Standard fast path forwards to `cabi_default_rgba_get`.
        unsafe { cabi_default_rgba_get(img, raster, w, h) }
    })
}

/// Releases resources associated with `img` (`TIFFRGBAImageEnd`).
///
/// # Safety
///
/// `img` must be null or point to a `TIFFRGBAImage` initialized by [`TIFFRGBAImageBegin`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFRGBAImageEnd(img: *mut TiffRgbaImage) {
    catch_c((), || {
        if img.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `img` points to a valid `TiffRgbaImage`.
        let st = unsafe { &mut *img };
        free_cmap_planes(st.redcmap, st.greencmap, st.bluecmap);
        st.tif = std::ptr::null_mut();
        st.redcmap = std::ptr::null_mut();
        st.greencmap = std::ptr::null_mut();
        st.bluecmap = std::ptr::null_mut();
        st.get = None;
        st.put.any = None;
    });
}

/// Decodes the full image into `width x height` packed `ABGR` pixels with requested orientation.
///
/// # Safety
///
/// `tif` must be null or live; `raster` must be valid for `width * height` `u32` writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBAImageOriented(
    tif: *mut Tiff,
    width: u32,
    height: u32,
    raster: *mut u32,
    orientation: c_int,
    stop: c_int,
) -> c_int {
    catch_c(0, || {
        let orient_u16 = u16::try_from(orientation)
            .ok()
            .and_then(|raw| color::Orientation::from_u16(raw).ok())
            .map_or(color::Orientation::TopLeft as u16, |o| o as u16);
        if u16::try_from(orientation)
            .ok()
            .and_then(|raw| color::Orientation::from_u16(raw).ok())
            .is_none()
            && !tif.is_null()
        {
            emit_tif_warning(
                tif,
                "TIFFReadRGBAImageOriented",
                &format!("using ORIENTATION_TOPLEFT for out-of-range orientation {orientation}"),
                &[],
            );
        }
        let mut img = std::mem::MaybeUninit::<TiffRgbaImage>::zeroed();
        let mut emsg = [0 as c_char; 1024];
        // SAFETY: Local `img` and `emsg` are valid writable stack buffers.
        let ok = unsafe { TIFFRGBAImageBegin(img.as_mut_ptr(), tif, stop, emsg.as_mut_ptr()) };
        if ok == 0 {
            // SAFETY: `TIFFRGBAImageBegin` NUL-terminated `emsg` on failure.
            let msg = unsafe { std::ffi::CStr::from_ptr(emsg.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            emit_tif_error(tif, "TIFFReadRGBAImageOriented", &msg, &[]);
            return 0;
        }
        // SAFETY: `TIFFRGBAImageBegin` succeeded and initialized `img`.
        let img_ref = unsafe { img.assume_init_mut() };
        img_ref.req_orientation = orient_u16;
        // SAFETY: Caller guarantees `raster` holds `width * height` `u32` pixels.
        let got = unsafe { TIFFRGBAImageGet(img_ref, raster, width, height) };
        // SAFETY: Release initialized `img`.
        unsafe { TIFFRGBAImageEnd(img_ref) };
        got
    })
}

/// Decodes the full image into bottom-left `ABGR` pixels (`TIFFReadRGBAImage`).
///
/// # Safety
///
/// `tif` must be null or live; `raster` must be valid for `width * height` `u32` writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBAImage(
    tif: *mut Tiff,
    width: u32,
    height: u32,
    raster: *mut u32,
    stop: c_int,
) -> c_int {
    catch_c(0, || {
        // SAFETY: Forwards validated arguments to `TIFFReadRGBAImageOriented`.
        unsafe {
            TIFFReadRGBAImageOriented(
                tif,
                width,
                height,
                raster,
                color::Orientation::BotLeft as c_int,
                stop,
            )
        }
    })
}

fn read_rgba_strip_inner(
    tif: *mut Tiff,
    row: u32,
    stop_on_error: c_int,
) -> std::result::Result<Option<color::RgbaImage>, String> {
    // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return Ok(None);
    };
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let file = handle.file_mut();
    let header = build_rgba_header(file)
        .and_then(|hdr| {
            cabi_rgba_image_ok(&hdr)?;
            Ok(hdr)
        })
        .map_err(|e| e.to_string())?;
    if header.is_tiled {
        return Err(String::from("Not a stripped image"));
    }
    let rps = if header.rows_per_strip == 0 || header.rows_per_strip > header.height {
        header.height.max(1)
    } else {
        header.rows_per_strip
    };
    if !row.is_multiple_of(rps) {
        return Err(String::from(
            "Row passed to TIFFReadRGBAStrip() must be first in a strip",
        ));
    }
    file.read_rgba_strip(row, color::Orientation::BotLeft, stop_on_error != 0)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// Copies decoded RGBA pixels and forwards any non-fatal read errors to C error handlers.
///
/// # Safety
///
/// Caller guarantees `raster` can hold `rgba.width * rgba.height` writable `u32` pixels.
unsafe fn write_rgba_ext_output(
    tif: *mut Tiff,
    fn_name: &str,
    raster: *mut u32,
    rgba: &color::RgbaImage,
    stop_on_error: c_int,
) -> c_int {
    for err_msg in &rgba.read_errors {
        emit_tif_error(tif, fn_name, err_msg, &[]);
    }
    // SAFETY: Caller guarantees `raster` can hold `rgba.width * rgba.height` `u32` pixels.
    let Some(dst) = (unsafe { rgba_dst_slice(raster, rgba.width, rgba.height) }) else {
        return 0;
    };
    let copy_len = dst.len().min(rgba.pixels.len());
    dst[..copy_len].copy_from_slice(&rgba.pixels[..copy_len]);
    c_int::from(stop_on_error == 0 || rgba.read_errors.is_empty())
}

/// Reads and converts one strip starting at `row` into packed `ABGR` `raster`.
///
/// # Safety
///
/// `tif` must be null or live; `raster` must hold at least `width * rows_in_strip` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBAStripExt(
    tif: *mut Tiff,
    row: u32,
    raster: *mut u32,
    stop_on_error: c_int,
) -> c_int {
    catch_c(0, || {
        if raster.is_null() {
            return 0;
        }
        let rgba = match read_rgba_strip_inner(tif, row, stop_on_error) {
            Ok(Some(img)) => img,
            Ok(None) => return 0,
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadRGBAStripExt", &msg, &[]);
                return 0;
            }
        };
        // SAFETY: Caller guarantees `raster` holds `rgba.width * rgba.height` `u32` pixels.
        unsafe { write_rgba_ext_output(tif, "TIFFReadRGBAStripExt", raster, &rgba, stop_on_error) }
    })
}

/// Reads and converts one strip starting at `row` into packed `ABGR` `raster`.
///
/// # Safety
///
/// `tif` must be null or live; `raster` must hold at least `width * rows_in_strip` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBAStrip(tif: *mut Tiff, row: u32, raster: *mut u32) -> c_int {
    // SAFETY: Delegates to `TIFFReadRGBAStripExt`.
    unsafe { TIFFReadRGBAStripExt(tif, row, raster, 0) }
}

fn read_rgba_tile_inner(
    tif: *mut Tiff,
    col: u32,
    row: u32,
    stop_on_error: c_int,
) -> std::result::Result<Option<color::RgbaImage>, String> {
    // SAFETY: Caller guarantees `tif` is null or exclusively borrowed.
    let Some(handle) = (unsafe { borrow_tif_mut(tif) }) else {
        return Ok(None);
    };
    let _fax_guard = FaxFillTlsGuard::enter(handle.fax_fill_func);
    let file = handle.file_mut();
    let header = build_rgba_header(file)
        .and_then(|hdr| {
            cabi_rgba_image_ok(&hdr)?;
            Ok(hdr)
        })
        .map_err(|e| e.to_string())?;
    if !header.is_tiled {
        return Err(String::from("Not a tiled image"));
    }
    let tw = header.tile_width;
    let th = header.tile_length;
    if tw == 0 || th == 0 || !col.is_multiple_of(tw) || !row.is_multiple_of(th) {
        return Err(String::from("Coordinates must be a top-left tile corner"));
    }
    if rgba_dst_len(tw, th).is_none() {
        return Ok(None);
    }
    file.read_rgba_tile(col, row, color::Orientation::BotLeft, stop_on_error != 0)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// Reads and converts one tile with top-left corner `(col, row)` into `tile_width x tile_length` `ABGR`.
///
/// # Safety
///
/// `tif` must be null or live; `raster` must hold `tile_width * tile_length` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBATileExt(
    tif: *mut Tiff,
    col: u32,
    row: u32,
    raster: *mut u32,
    stop_on_error: c_int,
) -> c_int {
    catch_c(0, || {
        if raster.is_null() {
            return 0;
        }
        let rgba = match read_rgba_tile_inner(tif, col, row, stop_on_error) {
            Ok(Some(img)) => img,
            Ok(None) => return 0,
            Err(msg) => {
                emit_tif_error(tif, "TIFFReadRGBATileExt", &msg, &[]);
                return 0;
            }
        };
        // SAFETY: Caller guarantees `raster` holds `rgba.width * rgba.height` `u32` pixels.
        unsafe { write_rgba_ext_output(tif, "TIFFReadRGBATileExt", raster, &rgba, stop_on_error) }
    })
}

/// Reads and converts one tile with top-left corner `(col, row)` into `tile_width x tile_length` `ABGR`.
///
/// # Safety
///
/// `tif` must be null or live; `raster` must hold `tile_width * tile_length` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TIFFReadRGBATile(
    tif: *mut Tiff,
    col: u32,
    row: u32,
    raster: *mut u32,
) -> c_int {
    // SAFETY: Delegates to `TIFFReadRGBATileExt`.
    unsafe { TIFFReadRGBATileExt(tif, col, row, raster, 0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_bridge::raster::{SRational, TagValue};

    #[test]
    fn tag_to_f32s_handles_doubles_srationals_and_fallback() {
        assert_eq!(
            tag_to_f32s(&TagValue::Doubles(vec![1.5, -2.25])),
            vec![1.5f32, -2.25f32]
        );
        assert_eq!(
            tag_to_f32s(&TagValue::SRationals(vec![SRational::new(-3, 2)])),
            vec![-1.5f32]
        );
        assert!(tag_to_f32s(&TagValue::Shorts(vec![1])).is_empty());

        // Exercise default put_contig & put_separate & null guards cleanly.
        let mut dummy_img = TiffRgbaImage {
            tif: std::ptr::null_mut(),
            stoponerr: 0,
            is_contig: 1,
            alpha: 0,
            width: 2,
            height: 1,
            bitspersample: 8,
            samplesperpixel: 4,
            orientation: 1,
            req_orientation: 4,
            photometric: 2,
            redcmap: std::ptr::null_mut(),
            greencmap: std::ptr::null_mut(),
            bluecmap: std::ptr::null_mut(),
            get: None,
            put: TiffRgbaPut::default(),
            map: std::ptr::null_mut(),
            bw_map: std::ptr::null_mut(),
            pal_map: std::ptr::null_mut(),
            ycbcr: std::ptr::null_mut(),
            cielab: std::ptr::null_mut(),
            ua_to_aa: std::ptr::null_mut(),
            bitdepth16_to_8: std::ptr::null_mut(),
            row_offset: 0,
            col_offset: 0,
        };
        let mut dst = [0u32; 2];
        let mut c4 = [10u8, 20, 30, 40, 50, 60, 70, 80];
        // SAFETY: Valid 2-pixel buffers.
        unsafe {
            cabi_default_put_contig(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                c4.as_mut_ptr(),
            );
            assert_eq!(dst, [0x281E_140A, 0x5046_3C32]);
            dummy_img.samplesperpixel = 3;
            let mut c3 = [1u8, 2, 3, 4, 5, 6];
            cabi_default_put_contig(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                c3.as_mut_ptr(),
            );
            assert_eq!(dst, [0xFF03_0201, 0xFF06_0504]);
            dummy_img.samplesperpixel = 1;
            let mut c1 = [7u8, 9];
            cabi_default_put_contig(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                c1.as_mut_ptr(),
            );
            assert_eq!(dst, [0xFF07_0707, 0xFF09_0909]);
            dummy_img.samplesperpixel = 2;
            let mut c2 = [7u8, 128, 9, 255];
            cabi_default_put_contig(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                c2.as_mut_ptr(),
            );
            assert_eq!(dst, [0x8007_0707, 0xFF09_0909]);
            cabi_default_put_contig(
                std::ptr::null_mut(),
                dst.as_mut_ptr(),
                0,
                0,
                1,
                1,
                0,
                0,
                c4.as_mut_ptr(),
            );

            let (mut r, mut g, mut b, mut a) = ([1u8, 2], [3u8, 4], [5u8, 6], [7u8, 8]);
            cabi_default_put_separate(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                r.as_mut_ptr(),
                g.as_mut_ptr(),
                b.as_mut_ptr(),
                a.as_mut_ptr(),
            );
            assert_eq!(dst, [0x0705_0301, 0x0806_0402]);
            cabi_default_put_separate(
                &raw mut dummy_img,
                dst.as_mut_ptr(),
                0,
                0,
                2,
                1,
                0,
                0,
                r.as_mut_ptr(),
                g.as_mut_ptr(),
                b.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            assert_eq!(dst, [0xFF05_0301, 0xFF06_0402]);
            cabi_default_put_separate(
                std::ptr::null_mut(),
                dst.as_mut_ptr(),
                0,
                0,
                1,
                1,
                0,
                0,
                r.as_mut_ptr(),
                g.as_mut_ptr(),
                b.as_mut_ptr(),
                std::ptr::null_mut(),
            );
        }

        // Exercise remaining `tag_to_f32s`, `apply_f32_tag`, `alloc_palette_cmaps`, `build_rgba_header`,
        // `cabi_default_rgba_get`, `TIFFReadRGBAStripExt`, and `TIFFReadRGBATileExt` edge/error branches.
        assert_eq!(tag_to_f32s(&TagValue::Floats(vec![1.5, 2.5])), [1.5, 2.5]);
        assert!(tag_to_f32s(&TagValue::Longs(vec![1])).is_empty());

        let tmp_rgba =
            std::env::temp_dir().join(format!("cabi_rgba_unit_{}.tif", std::process::id()));
        let f1 = crate::io_adapter::open_std_file_with_mode(&tmp_rgba, "w").unwrap();
        let mem_io = CabiIo::from_std_file(f1, false);
        let mut tfile = TiffFile::create(
            mem_io,
            crate::core_bridge::raster::ContainerFormat::classic_le(),
            crate::core_bridge::raster::OpenOptions::default(),
        )
        .unwrap();
        let _ = tfile.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]));
        let _ = tfile.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
        let _ = tfile.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
        let _ = tfile.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
        let _ = tfile.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![3]));
        assert_eq!(
            alloc_palette_cmaps(&tfile, 8).unwrap(),
            [std::ptr::null_mut(); 3]
        );
        let mut small_cm = vec![0u16; 768];
        small_cm[0] = 100;
        let _ = tfile.set_field(tag_ids::COLORMAP, TagValue::Shorts(small_cm));
        assert_eq!(
            alloc_palette_cmaps(&tfile, 16).unwrap(),
            [std::ptr::null_mut(); 3]
        );
        let ptrs = alloc_palette_cmaps(&tfile, 8).unwrap();
        assert!(!ptrs[0].is_null());
        free_cmap_planes(ptrs[0], ptrs[1], ptrs[2]);
        assert!(build_rgba_header(&tfile).is_ok());

        // Cover `build_rgba_header` invalid enum / non-Short ExtraSamples / ColorMap / subsampling / `apply_f32_tag` short slice / float grayscale.
        let mut hbad = TiffFile::create(
            CabiIo::from_std_file(
                crate::io_adapter::open_std_file_with_mode(&tmp_rgba, "w").unwrap(),
                false,
            ),
            crate::core_bridge::raster::ContainerFormat::classic_le(),
            crate::core_bridge::raster::OpenOptions::default(),
        )
        .unwrap();
        let _ = hbad.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]));
        let _ = hbad.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
        let _ = hbad.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
        let _ = hbad.set_field(tag_ids::PLANARCONFIG, TagValue::Shorts(vec![1]));
        let _ = hbad.set_field(tag_ids::SAMPLEFORMAT, TagValue::Shorts(vec![3]));
        let _ = hbad.set_field(tag_ids::FILLORDER, TagValue::Shorts(vec![1]));
        let _ = hbad.set_field(tag_ids::YCBCRCOEFFICIENTS, TagValue::Floats(vec![0.3]));
        let hdr_fp = build_rgba_header(&hbad).unwrap();
        assert!(cabi_rgba_image_ok(&hdr_fp).is_err());
        let _ = hbad.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![2]));
        let _ = hbad.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]));
        let _ = hbad.set_field(tag_ids::EXTRASAMPLES, TagValue::Bytes(vec![1]));
        let hdr_rgb_fp = build_rgba_header(&hbad).unwrap();
        let _ = cabi_rgba_image_ok(&hdr_rgb_fp);
        drop(hbad);

        // Cover `try_direct_gray1_rgba` structural & bounds fallback guards directly.
        {
            let mut ds = DirectStripCache {
                none_ok: true,
                bps: 1,
                spp: 1,
                image_width: 8,
                image_length: 2,
                rows_per_strip: 1,
                strips_per_plane: 2,
                row_bytes: 1,
                photometric: 1,
                orientation: 1,
                offsets: vec![0],
                bytecounts: vec![1, 1],
                ..Default::default()
            };
            let mapped = [0u8; 4];
            let mut dst = [0u32; 16];
            assert!(!try_direct_gray1_rgba(
                &ds,
                &mapped,
                &mut dst,
                8,
                2,
                color::Orientation::TopLeft,
            ));
            ds.offsets = vec![usize::MAX as u64, 0];
            assert!(!try_direct_gray1_rgba(
                &ds,
                &mapped,
                &mut dst,
                8,
                2,
                color::Orientation::TopLeft,
            ));
            ds.offsets = vec![u64::MAX, 0];
            assert!(!try_direct_gray1_rgba(
                &ds,
                &mapped,
                &mut dst,
                8,
                2,
                color::Orientation::TopLeft,
            ));
        }

        // `alloc_palette_cmaps` AllocTracker budget exhaustion (cumulated budget hits 512-byte plane)
        let tight_opts = crate::core_bridge::raster::OpenOptions {
            max_single_mem_alloc: Some(2048),
            max_cumulated_mem_alloc: Some(1800),
            ..Default::default()
        };
        let tmp_rgba2 =
            std::env::temp_dir().join(format!("cabi_rgba_unit2_{}.tif", std::process::id()));
        let f2 = crate::io_adapter::open_std_file_with_mode(&tmp_rgba2, "w").unwrap();
        let mem_io2 = CabiIo::from_std_file(f2, false);
        let mut tfile2 = TiffFile::create(
            mem_io2,
            crate::core_bridge::raster::ContainerFormat::classic_le(),
            tight_opts,
        )
        .unwrap();
        let _ = tfile2.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
        tfile2
            .set_field(tag_ids::COLORMAP, TagValue::Shorts(vec![0u16; 768]))
            .unwrap();
        assert!(alloc_palette_cmaps(&tfile2, 8).is_err());
        drop(tfile);
        drop(tfile2);
        let _ = std::fs::remove_file(tmp_rgba);
        let _ = std::fs::remove_file(tmp_rgba2);

        assert_eq!(build_gray1_abgr_lut(false), GRAY1_ABGR_NORMAL);
        assert_eq!(build_gray1_abgr_lut(true), GRAY1_ABGR_INVERT);

        // Overflow `rgba_dst_len` & null-handle branches
        assert!(rgba_dst_len(u32::MAX, u32::MAX).is_none());
        assert!(rgba_dst_len(u32::MAX, 1u32 << 30).is_none());
        let mut dummy = [0u32; 4];
        {
            // SAFETY: Dummy callback for `put.contig` in null-handle error test.
            unsafe extern "C" fn cabi_test_dummy_put(
                _img: *mut TiffRgbaImage,
                _cp: *mut u32,
                _x: u32,
                _y: u32,
                _w: u32,
                _h: u32,
                _fs: i32,
                _ts: i32,
                _p: *mut u8,
            ) {
            }
            // SAFETY: Valid dummy callback check + null handle tests return `0` safely.
            unsafe {
                let mut px = 0u32;
                let mut byte = 0u8;
                cabi_test_dummy_put(
                    std::ptr::null_mut(),
                    &raw mut px,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &raw mut byte,
                );
                assert!(
                    decode_rgba_for_get(std::ptr::null_mut(), color::Orientation::TopLeft, false)
                        .is_err()
                );
                assert_eq!(
                    TIFFReadRGBAStripExt(std::ptr::null_mut(), 0, dummy.as_mut_ptr(), 1),
                    0
                );
                assert_eq!(
                    TIFFReadRGBATileExt(std::ptr::null_mut(), 0, 0, dummy.as_mut_ptr(), 1),
                    0
                );
                let mut st_null = TiffRgbaImage::default();
                let mut emsg = [0i8; 32];
                assert_eq!(
                    TIFFRGBAImageBegin(
                        &raw mut st_null,
                        std::ptr::null_mut(),
                        0,
                        emsg.as_mut_ptr()
                    ),
                    0
                );
                assert_eq!(
                    cabi_default_rgba_get(&raw mut st_null, dummy.as_mut_ptr(), 2, 2),
                    0
                );
                assert_eq!(
                    cabi_default_rgba_get(&raw mut st_null, dummy.as_mut_ptr(), u32::MAX, 2),
                    0
                );
                st_null.row_offset = 1;
                assert_eq!(
                    cabi_default_rgba_get(&raw mut st_null, dummy.as_mut_ptr(), 2, 2),
                    0
                );
                st_null.row_offset = 0;
                st_null.is_contig = 1;
                st_null.put = crate::abi_types::TiffRgbaPut::from_contig(Some(cabi_test_dummy_put));
                assert_eq!(
                    cabi_default_rgba_get(&raw mut st_null, dummy.as_mut_ptr(), 2, 2),
                    0
                );

                // Additional `cabi_default_put_contig` variants: 16-bit, MinIsWhite (photo=0), Palette (photo=3),
                // CMYK (photo=5, spp=4 & spp=5 alpha=1), and premultiplied alpha (alpha=2).
                let mut put_dst = [0u32; 2];
                let mut img_16 = TiffRgbaImage {
                    bitspersample: 16,
                    samplesperpixel: 3,
                    photometric: 2,
                    ..Default::default()
                };
                let mut p16 = Vec::with_capacity(6);
                p16.extend_from_slice(&0x1200u16.to_ne_bytes());
                p16.extend_from_slice(&0x3400u16.to_ne_bytes());
                p16.extend_from_slice(&0x5600u16.to_ne_bytes());
                cabi_default_put_contig(
                    &raw mut img_16,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p16.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0xFF56_3412);

                let mut img_inv = TiffRgbaImage {
                    bitspersample: 8,
                    samplesperpixel: 1,
                    photometric: 0,
                    ..Default::default()
                };
                let mut p_inv = [10u8];
                cabi_default_put_contig(
                    &raw mut img_inv,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p_inv.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0xFFF5_F5F5);

                let mut rc = [0u16; 256];
                let mut gc = [0u16; 256];
                let mut bc = [0u16; 256];
                rc[2] = 0x11;
                gc[2] = 0x22;
                bc[2] = 0x33;
                let mut img_pal = TiffRgbaImage {
                    bitspersample: 8,
                    samplesperpixel: 1,
                    photometric: 3,
                    redcmap: rc.as_mut_ptr(),
                    greencmap: gc.as_mut_ptr(),
                    bluecmap: bc.as_mut_ptr(),
                    ..Default::default()
                };
                let mut p_pal = [2u8];
                cabi_default_put_contig(
                    &raw mut img_pal,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p_pal.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0xFF33_2211);

                let mut img_cmyk = TiffRgbaImage {
                    bitspersample: 8,
                    samplesperpixel: 4,
                    photometric: 5,
                    alpha: 0,
                    ..Default::default()
                };
                let mut p_cmyk4 = [0u8, 255, 255, 0];
                cabi_default_put_contig(
                    &raw mut img_cmyk,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p_cmyk4.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0xFF00_00FF);

                img_cmyk.samplesperpixel = 5;
                img_cmyk.alpha = 1;
                let mut p_cmyk5 = [0u8, 255, 255, 0, 0x80];
                cabi_default_put_contig(
                    &raw mut img_cmyk,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p_cmyk5.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0x8000_00FF);

                let mut img_premul = TiffRgbaImage {
                    bitspersample: 8,
                    samplesperpixel: 4,
                    photometric: 2,
                    alpha: 2,
                    ..Default::default()
                };
                let mut p_premul = [255u8, 0, 0, 128];
                cabi_default_put_contig(
                    &raw mut img_premul,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    p_premul.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0x8000_0080);

                let (mut sr, mut sg, mut sb, mut sa) = ([255u8], [0u8], [0u8], [128u8]);
                cabi_default_put_separate(
                    &raw mut img_premul,
                    put_dst.as_mut_ptr(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    sr.as_mut_ptr(),
                    sg.as_mut_ptr(),
                    sb.as_mut_ptr(),
                    sa.as_mut_ptr(),
                );
                assert_eq!(put_dst[0], 0x8000_0080);
            }
        }

        // Cover `compute_clip_window` out-of-window bounds and `try_direct_cmyk8_rgba` guard failures.
        assert!(compute_clip_window(4, 4, 4, 4, 10, 0, false, true).is_none());
        assert!(compute_clip_window(4, 4, 4, 4, -10, 0, false, true).is_none());
        assert!(compute_clip_window(4, 4, 4, 4, 0, -1, false, true).is_none());
        assert!(compute_clip_window(4, 4, 4, 4, 0, 10, false, true).is_none());
        let cw_bl_3 = compute_clip_window(4, 4, 4, 3, 1, 0, false, true).unwrap();
        assert_eq!(
            (
                cw_bl_3.sy_start,
                cw_bl_3.dy_start,
                cw_bl_3.draw_w,
                cw_bl_3.draw_h
            ),
            (0, 0, 4, 3)
        );
        let cw_bl_4 = compute_clip_window(4, 4, 4, 4, 1, 0, false, true).unwrap();
        assert_eq!(
            (
                cw_bl_4.sy_start,
                cw_bl_4.dy_start,
                cw_bl_4.draw_w,
                cw_bl_4.draw_h
            ),
            (0, 1, 4, 3)
        );
        let cw_tl_4 = compute_clip_window(4, 4, 4, 4, 1, 0, false, false).unwrap();
        assert_eq!(
            (
                cw_tl_4.sy_start,
                cw_tl_4.dy_start,
                cw_tl_4.draw_w,
                cw_tl_4.draw_h
            ),
            (1, 0, 4, 3)
        );
        let mut cmyk_ds = DirectStripCache {
            all_none_ok: true,
            photometric: 5,
            bps: 8,
            spp: 4,
            ink_set: 1,
            extra_samples_empty: true,
            planes: 1,
            image_width: 4,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 16,
            orientation: 1,
            none_spans: vec![(0, 16)],
            ..Default::default()
        };
        let mapped_cmyk = [0u8; 16];
        let mut dst_cmyk = [0u32; 4];
        assert!(!try_direct_cmyk8_rgba(
            &cmyk_ds,
            &mapped_cmyk,
            &mut dst_cmyk,
            usize::MAX,
            1,
            color::Orientation::TopLeft
        ));
        assert!(!try_direct_cmyk8_rgba(
            &cmyk_ds,
            &mapped_cmyk,
            &mut dst_cmyk,
            4,
            1,
            color::Orientation::BotRight
        ));
        cmyk_ds.strips_per_plane = 2;
        assert!(!try_direct_cmyk8_rgba(
            &cmyk_ds,
            &mapped_cmyk,
            &mut dst_cmyk,
            4,
            1,
            color::Orientation::TopLeft
        ));

        // Cover `try_direct_gray1_rgba` `row_bytes` mismatch (`line 77`), `tag_to_u16s` fallback (`330`),
        // `alloc_tracked_zeroed` overflow (`891`), `read_raw_contig_for_put(null)` (`931`), and error paths (`936, 937`).
        let mut g1_bad_rb = DirectStripCache {
            none_ok: true,
            bps: 1,
            spp: 1,
            image_width: 8,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 99,
            photometric: 1,
            orientation: 1,
            offsets: vec![0],
            bytecounts: vec![1],
            ..Default::default()
        };
        let g1_map = [0u8; 4];
        let mut g1_dst = [0u32; 8];
        assert!(!try_direct_gray1_rgba(
            &g1_bad_rb,
            &g1_map,
            &mut g1_dst,
            8,
            1,
            color::Orientation::TopLeft,
        ));
        g1_bad_rb.row_bytes = 1;
        assert!(try_direct_gray1_rgba(
            &g1_bad_rb,
            &g1_map,
            &mut g1_dst,
            8,
            1,
            color::Orientation::TopLeft,
        ));
        assert!(tag_to_f32s(&TagValue::Ascii("x".into())).is_empty());
        assert!(compute_clip_window(usize::MAX, 1, 1, 1, 0, 0, false, false).is_some());
        assert!(compute_clip_window(4, 4, 0, 4, 0, 0, false, false).is_none());
        let mut cmyk_w8 = DirectStripCache {
            all_none_ok: true,
            photometric: 5,
            bps: 8,
            spp: 4,
            ink_set: 1,
            extra_samples_empty: true,
            planes: 1,
            image_width: 8,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 32,
            orientation: 1,
            none_spans: vec![(0, 32)],
            ..Default::default()
        };
        let mapped_w8 = [0u8; 32];
        let mut dst_w8 = [0u32; 8];
        assert!(try_direct_cmyk8_rgba(
            &cmyk_w8,
            &mapped_w8,
            &mut dst_w8,
            8,
            1,
            color::Orientation::TopLeft
        ));
        cmyk_w8.orientation = 2;
        assert!(!try_direct_cmyk8_rgba(
            &cmyk_w8,
            &mapped_w8,
            &mut dst_w8,
            8,
            1,
            color::Orientation::TopLeft
        ));
        let unlim_tr = AllocTracker::new(&crate::core_bridge::raster::OpenOptions::default());
        assert!(alloc_tracked_zeroed(&unlim_tr, usize::MAX).is_err());

        // Cover `try_direct_gray1_rgba` photometric/orient mismatches (`line 77`) and
        // `build_rgba_header` non-Shorts EXTRASAMPLES (`330`) & COLORMAP (`343`) from raw IFD.
        let mut g1_bad_ph = DirectStripCache {
            none_ok: true,
            bps: 1,
            spp: 1,
            image_width: 8,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 1,
            photometric: 2,
            orientation: 1,
            offsets: vec![0],
            bytecounts: vec![1],
            ..Default::default()
        };
        assert!(!try_direct_gray1_rgba(
            &g1_bad_ph,
            &mapped_w8[..4],
            &mut dst_w8,
            8,
            1,
            color::Orientation::TopLeft,
        ));
        g1_bad_ph.photometric = 1;
        assert!(!try_direct_gray1_rgba(
            &g1_bad_ph,
            &mapped_w8[..4],
            &mut dst_w8,
            8,
            1,
            color::Orientation::BotRight,
        ));

        let tmp_bad_tags =
            std::env::temp_dir().join(format!("cabi_bad_tags_{}.tif", std::process::id()));
        {
            let entries: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, 2),
                (257, 4, 1, 2),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 2),
                (273, 4, 1, 200),
                (277, 3, 1, 4),
                (278, 4, 1, 2),
                (279, 4, 1, 16),
                (318, 11, 1, 0x3F00_0000), // WhitePoint len=1 < 2 -> short slice
                (320, 11, 1, 0x3F80_0000), // FLOAT ColorMap -> non-Shorts arm (line 343)
                (338, 11, 1, 0x3F80_0000), // FLOAT ExtraSamples -> non-Shorts arm (line 330)
                (529, 11, 1, 0x3F00_0000), // YCbCrCoefficients len=1 < 3 -> apply_f32_tag false (406)
            ];
            let mut raw = Vec::new();
            raw.extend_from_slice(b"II*\0");
            raw.extend_from_slice(&8u32.to_le_bytes());
            raw.extend_from_slice(&u16::try_from(entries.len()).unwrap().to_le_bytes());
            for &(t, ty, cnt, val) in entries {
                raw.extend_from_slice(&t.to_le_bytes());
                raw.extend_from_slice(&ty.to_le_bytes());
                raw.extend_from_slice(&cnt.to_le_bytes());
                raw.extend_from_slice(&val.to_le_bytes());
            }
            raw.extend_from_slice(&0u32.to_le_bytes());
            raw.resize(224, 0);
            std::fs::write(&tmp_bad_tags, &raw).unwrap();
            let f_bt = crate::io_adapter::open_std_file_with_mode(&tmp_bad_tags, "r").unwrap();
            let tf_bt = TiffFile::open_with_options(
                CabiIo::from_std_file(f_bt, false),
                "r",
                crate::core_bridge::raster::OpenOptions::default(),
                crate::core_bridge::raster::IfdReadOptions::default(),
            )
            .unwrap();
            assert!(build_rgba_header(&tf_bt).is_ok());
            let mut wp3 = [0.0f32; 3];
            apply_f32_tag(&tf_bt, tag_ids::WHITEPOINT, &mut wp3);
            drop(tf_bt);

            // Cover invalid enum fallbacks (`313, 315, 317, 319, 355`) when accepted by open.
            for bad in [
                (262u16, 3u16, 1u32, 99u32),
                (266, 3, 1, 99),
                (284, 3, 1, 99),
                (339, 3, 1, 99),
                (530, 3, 2, 3 | (3 << 16)),
                (531, 3, 1, 99),
            ] {
                let mut e2 = vec![
                    (256u16, 4u16, 1u32, 2u32),
                    (257, 4, 1, 2),
                    (258, 3, 1, 8),
                    (259, 3, 1, 1),
                    (262, 3, 1, 2),
                    (273, 4, 1, 220),
                    (277, 3, 1, 1),
                    (278, 4, 1, 2),
                    (279, 4, 1, 4),
                ];
                if let Some(pos) = e2.iter().position(|x| x.0 == bad.0) {
                    e2[pos] = bad;
                } else {
                    e2.push(bad);
                }
                e2.sort_by_key(|x| x.0);
                let mut raw2 = Vec::new();
                raw2.extend_from_slice(b"II*\0");
                raw2.extend_from_slice(&8u32.to_le_bytes());
                raw2.extend_from_slice(&u16::try_from(e2.len()).unwrap().to_le_bytes());
                for &(t, ty, cnt, val) in &e2 {
                    raw2.extend_from_slice(&t.to_le_bytes());
                    raw2.extend_from_slice(&ty.to_le_bytes());
                    raw2.extend_from_slice(&cnt.to_le_bytes());
                    raw2.extend_from_slice(&val.to_le_bytes());
                }
                raw2.extend_from_slice(&0u32.to_le_bytes());
                raw2.resize(236, 0);
                std::fs::write(&tmp_bad_tags, &raw2).unwrap();
                let f_bt2 = crate::io_adapter::open_std_file_with_mode(&tmp_bad_tags, "r").unwrap();
                if let Ok(tf_bt2) = TiffFile::open_with_options(
                    CabiIo::from_std_file(f_bt2, false),
                    "r",
                    crate::core_bridge::raster::OpenOptions::default(),
                    crate::core_bridge::raster::IfdReadOptions::default(),
                ) {
                    assert!(build_rgba_header(&tf_bt2).is_err());
                }
            }
        }
        let _ = std::fs::remove_file(&tmp_bad_tags);
        assert!(
            read_raw_contig_for_put(
                std::ptr::null_mut(),
                3,
                8,
                color::Orientation::TopLeft,
                false
            )
            .unwrap()
            .is_none()
        );

        let tmp_raw_err =
            std::env::temp_dir().join(format!("cabi_raw_err_{}.tif", std::process::id()));
        let cp_err = crate::io_adapter::to_cstring_lossy(tmp_raw_err.to_str().unwrap());
        // SAFETY: Valid temporary C ABI handle used for `read_raw_contig_for_put` error paths.
        unsafe {
            let te = crate::open_close::TIFFOpen(cp_err.as_ptr(), c"w".as_ptr());
            assert!(!te.is_null());
            assert!(read_raw_contig_for_put(te, 1, 8, color::Orientation::TopLeft, false).is_err());
            assert!(
                read_raw_separate_for_put(te, 1, 8, 0, color::Orientation::TopLeft, false).is_err()
            );
            let setf: unsafe extern "C" fn(*mut Tiff, u32, ...) -> std::ffi::c_int =
                std::mem::transmute::<unsafe extern "C" fn() -> std::ffi::c_int, _>(
                    crate::fields::TIFFSetField,
                );
            setf(te, tag_ids::IMAGEWIDTH, 2u32);
            setf(te, tag_ids::IMAGELENGTH, 2u32);
            setf(te, tag_ids::BITSPERSAMPLE, 32u32);
            setf(te, tag_ids::SAMPLESPERPIXEL, 1u32);
            setf(te, tag_ids::PHOTOMETRIC, 1u32);
            setf(te, tag_ids::SAMPLEFORMAT, 3u32);
            assert!(
                read_raw_contig_for_put(te, 1, 32, color::Orientation::TopLeft, false).is_err()
            );
            assert!(
                read_raw_separate_for_put(te, 1, 32, 0, color::Orientation::TopLeft, false)
                    .is_err()
            );
            crate::open_close::TIFFCleanup(te);
        }
        let _ = std::fs::remove_file(&tmp_raw_err);

        assert!(
            alloc_sep_planes(
                &AllocTracker::new(&crate::core_bridge::raster::OpenOptions {
                    max_single_mem_alloc: Some(8),
                    ..Default::default()
                }),
                100,
                false
            )
            .is_err()
        );
        assert!(
            alloc_sep_planes(
                &AllocTracker::new(&crate::core_bridge::raster::OpenOptions::default()),
                usize::MAX / 4,
                false
            )
            .is_err()
        );
        let dummy_img = color::RgbaImage {
            width: 1,
            height: 1,
            pixels: vec![0],
            read_errors: Vec::new(),
            palette_warning: None,
        };
        // SAFETY: Passing null `raster` explicitly tests null-destination guard (`write_rgba_ext_output`).
        unsafe {
            assert_eq!(
                write_rgba_ext_output(
                    std::ptr::null_mut(),
                    "t",
                    std::ptr::null_mut(),
                    &dummy_img,
                    1
                ),
                0
            );
        }

        // Cover `try_direct_gray1_rgba` tail (`rem > 0`, MinIsWhite `photometric = 0`), bad spans,
        // and `cabi_default_rgba_get` null/0 guards (`1153, 1312`).
        let mut g1_rem = DirectStripCache {
            none_ok: true,
            bps: 1,
            spp: 1,
            image_width: 9,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 2,
            photometric: 0,
            orientation: 1,
            offsets: vec![0],
            bytecounts: vec![2],
            ..Default::default()
        };
        let g1_map2 = [0xAAu8; 4];
        let mut g1_dst9 = [0u32; 9];
        assert!(try_direct_gray1_rgba(
            &g1_rem,
            &g1_map2,
            &mut g1_dst9,
            9,
            1,
            color::Orientation::TopLeft,
        ));
        assert!(try_direct_gray1_rgba(
            &g1_rem,
            &g1_map2,
            &mut g1_dst9,
            9,
            1,
            color::Orientation::BotLeft,
        ));
        let cmyk_w11 = DirectStripCache {
            all_none_ok: true,
            photometric: 5,
            bps: 8,
            spp: 4,
            ink_set: 1,
            extra_samples_empty: true,
            planes: 1,
            image_width: 11,
            image_length: 1,
            rows_per_strip: 1,
            strips_per_plane: 1,
            row_bytes: 44,
            orientation: 1,
            none_spans: vec![(0, 44)],
            ..Default::default()
        };
        let mapped_w11 = [0u8; 44];
        let mut dst_w11 = [0u32; 11];
        assert!(try_direct_cmyk8_rgba(
            &cmyk_w11,
            &mapped_w11,
            &mut dst_w11,
            11,
            1,
            color::Orientation::BotLeft,
        ));
        let mut cmyk_w3 = cmyk_w11;
        cmyk_w3.image_width = 3;
        cmyk_w3.row_bytes = 12;
        cmyk_w3.none_spans = vec![(0, 12)];
        assert!(try_direct_cmyk8_rgba(
            &cmyk_w3,
            &mapped_w11[..12],
            &mut dst_w11[..3],
            3,
            1,
            color::Orientation::TopLeft,
        ));
        g1_rem.offsets = vec![99];
        assert!(!try_direct_gray1_rgba(
            &g1_rem,
            &g1_map2,
            &mut g1_dst9,
            9,
            1,
            color::Orientation::TopLeft,
        ));
        g1_rem.offsets = vec![3];
        assert!(!try_direct_gray1_rgba(
            &g1_rem,
            &g1_map2,
            &mut g1_dst9,
            9,
            1,
            color::Orientation::TopLeft,
        ));
        g1_rem.offsets = vec![0, 0];
        assert!(!try_direct_gray1_rgba(
            &g1_rem,
            &g1_map2,
            &mut g1_dst9,
            9,
            1,
            color::Orientation::TopLeft,
        ));

        {
            // SAFETY: Test-only `put.contig` callback to enter `dispatch_custom_put` with null `tif`.
            #[rustfmt::skip]
            unsafe extern "C" fn noop_put_contig(_: *mut TiffRgbaImage, _: *mut u32, _: u32, _: u32, _: u32, _: u32, _: i32, _: i32, _: *mut u8) {}
            let mut img_null = TiffRgbaImage {
                width: 1,
                height: 1,
                is_contig: 1,
                req_orientation: 1,
                ..Default::default()
            };
            img_null.put.contig = Some(noop_put_contig);
            // SAFETY: Valid `TiffRgbaImage` struct and stack buffer; tests `w == 0` and null `tif`.
            unsafe {
                noop_put_contig(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                );
                assert_eq!(
                    cabi_default_rgba_get(&raw mut img_null, g1_dst9.as_mut_ptr(), 0, 1),
                    0
                );
                assert_eq!(
                    cabi_default_rgba_get(&raw mut img_null, g1_dst9.as_mut_ptr(), 1, 1),
                    0
                );
            }
        }
        write_emsg(std::ptr::null_mut(), "ignored");
        let tmp_w_hdr = std::env::temp_dir().join(format!("cabi_w_hdr_{}.tif", std::process::id()));
        let f_wh = crate::io_adapter::open_std_file_with_mode(&tmp_w_hdr, "w").unwrap();
        let mut tf_wh = TiffFile::create(
            CabiIo::from_std_file(f_wh, false),
            crate::core_bridge::raster::ContainerFormat::classic_le(),
            crate::core_bridge::raster::OpenOptions::default(),
        )
        .unwrap();
        let _ = tf_wh.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![2]));
        let _ = tf_wh.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]));
        let _ = tf_wh.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]));
        let _ = tf_wh.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![1]));
        let _ = tf_wh.set_field(tag_ids::PHOTOMETRIC, TagValue::Shorts(vec![1]));
        let _ = tf_wh.set_field(tag_ids::EXTRASAMPLES, TagValue::Bytes(vec![1]));
        let _ = tf_wh.set_field(tag_ids::COLORMAP, TagValue::Bytes(vec![1]));
        let _ = tf_wh.set_field(tag_ids::YCBCRCOEFFICIENTS, TagValue::Floats(vec![0.5]));
        let _ = build_rgba_header(&tf_wh);
        assert_eq!(checked_raw_dims(usize::MAX, 2, 1), None);
        assert_eq!(checked_raw_dims(usize::MAX, 2, 2), None);
        assert_eq!(checked_raw_dims(2, usize::MAX, 2), None);
        assert!(alloc_sep_planes(tf_wh.tracker(), usize::MAX, false).is_err());
        assert!(!check_unit_span(usize::MAX, 2, 0));
        assert!(
            read_raw_separate_for_put(
                std::ptr::null_mut(),
                3,
                8,
                0,
                color::Orientation::TopLeft,
                false
            )
            .unwrap()
            .is_none()
        );
        assert!(alloc_unit_scratch(&tf_wh, tf_wh.tracker(), usize::MAX, 2, 2, false).is_err());
        assert!(alloc_unit_scratch(&tf_wh, tf_wh.tracker(), 100, 100, 1, false).is_err());
        tf_wh
            .set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![32]))
            .unwrap();
        tf_wh
            .set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![4]))
            .unwrap();
        tf_wh
            .set_field(tag_ids::TILEWIDTH, TagValue::Longs(vec![0x7FFF_FFF0]))
            .unwrap();
        tf_wh
            .set_field(tag_ids::TILELENGTH, TagValue::Longs(vec![0x7FFF_FFF0]))
            .unwrap();
        assert!(alloc_unit_scratch(&tf_wh, tf_wh.tracker(), 2, 2, 1, true).is_err());
        tf_wh
            .set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![0x7FFF_FFF0]))
            .unwrap();
        tf_wh
            .set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![0x7FFF_FFF0]))
            .unwrap();
        tf_wh
            .set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![0x7FFF_FFF0]))
            .unwrap();
        assert!(alloc_unit_scratch(&tf_wh, tf_wh.tracker(), 2, 2, 1, false).is_err());
        drop(tf_wh);
        let _ = std::fs::remove_file(&tmp_w_hdr);
    }
}
