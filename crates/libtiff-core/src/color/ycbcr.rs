// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! `YCbCr` (`Photometric = 6`) chroma upsampling across all 9 `{1, 2, 4} x {1, 2, 4}` ratios,
//! positioning (`Centered`, `Cosited`), `Luma`/`ReferenceBlackWhite` table setup, and
//! conversion to packed `ABGR` `u32` wired to `tiff_simd::color`.

use crate::common::{Result, TiffError};
use tiff_simd::SimdLevel;
use tiff_simd::color::{YCbCrTable, ycbcr_to_rgba_row_with_table};

use crate::rgba::{ExtraSample, pack_abgr, premultiply_alpha};

/// Supported TIFF `YCbCrSubsampling` (`530`) horizontal/vertical chroma sampling ratios.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum YCbCrSubsampling {
    /// `1x1` (`4:4:4`, no subsampling).
    H1V1,
    /// `1x2` (`4:4:0`, vertical half-rate).
    H1V2,
    /// `1x4` (vertical quarter-rate).
    H1V4,
    /// `2x1` (`4:2:2`, horizontal half-rate).
    H2V1,
    /// `2x2` (`4:2:0`, TIFF 6.0 default).
    #[default]
    H2V2,
    /// `2x4` (horizontal half-rate, vertical quarter-rate).
    H2V4,
    /// `4x1` (`4:1:1`, horizontal quarter-rate).
    H4V1,
    /// `4x2` (horizontal quarter-rate, vertical half-rate).
    H4V2,
    /// `4x4` (horizontal and vertical quarter-rate).
    H4V4,
}

impl YCbCrSubsampling {
    /// All nine supported `YCbCrSubsampling` variants (`{1, 2, 4} x {1, 2, 4}`).
    pub const ALL: [Self; 9] = [
        Self::H1V1,
        Self::H1V2,
        Self::H1V4,
        Self::H2V1,
        Self::H2V2,
        Self::H2V4,
        Self::H4V1,
        Self::H4V2,
        Self::H4V4,
    ];

    /// Parses `[horiz, vert]` subsampling factors into [`YCbCrSubsampling`].
    pub fn from_factors(horiz: u16, vert: u16) -> Result<Self> {
        match (horiz, vert) {
            (1, 1) => Ok(Self::H1V1),
            (1, 2) => Ok(Self::H1V2),
            (1, 4) => Ok(Self::H1V4),
            (2, 1) => Ok(Self::H2V1),
            (2, 2) => Ok(Self::H2V2),
            (2, 4) => Ok(Self::H2V4),
            (4, 1) => Ok(Self::H4V1),
            (4, 2) => Ok(Self::H4V2),
            (4, 4) => Ok(Self::H4V4),
            _ => Err(TiffError::InvalidTag(530)),
        }
    }

    /// Returns `(horiz, vert)` subsampling factors.
    #[must_use]
    pub const fn factors(self) -> (usize, usize) {
        match self {
            Self::H1V1 => (1, 1),
            Self::H1V2 => (1, 2),
            Self::H1V4 => (1, 4),
            Self::H2V1 => (2, 1),
            Self::H2V2 => (2, 2),
            Self::H2V4 => (2, 4),
            Self::H4V1 => (4, 1),
            Self::H4V2 => (4, 2),
            Self::H4V4 => (4, 4),
        }
    }

    /// Returns the number of bytes per contiguous macroblock (`h * v + 2`).
    #[must_use]
    pub const fn macroblock_bytes(self) -> usize {
        let (h, v) = self.factors();
        h * v + 2
    }
}

/// TIFF `YCbCrPositioning` (`531`) chroma sample alignment.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum YCbCrPositioning {
    /// Chroma centered halfway between luma samples (PostScript Level 2, value `1`).
    #[default]
    Centered = 1,
    /// Chroma co-sited with luma samples (ITU-R BT.601 / CCIR 601-1, value `2`).
    Cosited = 2,
}

impl YCbCrPositioning {
    /// Parses a numeric `YCbCrPositioning` value.
    pub const fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            1 => Ok(Self::Centered),
            2 => Ok(Self::Cosited),
            _ => Err(TiffError::InvalidTag(531)),
        }
    }
}

/// Upsampling interpolation mode when expanding subsampled chroma planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum YCbCrUpsampleMode {
    /// Nearest-sample macroblock replication matching `LibTIFF` `TIFFRGBAImage`.
    #[default]
    Nearest,
    /// Position-aware bilinear chroma interpolation honoring `Centered` vs `Cosited` offsets.
    Bilinear,
}

/// Configuration parameters for `YCbCr` (`Photometric = 6`) conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YCbCrConfig {
    /// `YCbCrCoefficients` (`529`): `[LumaRed, LumaGreen, LumaBlue]`.
    pub luma: [f32; 3],
    /// `ReferenceBlackWhite` (`532`): `[Y_black, Y_white, Cb_black, Cb_white, Cr_black, Cr_white]`.
    pub ref_bw: [f32; 6],
    /// `YCbCrSubsampling` (`530`).
    pub subsampling: YCbCrSubsampling,
    /// `YCbCrPositioning` (`531`).
    pub positioning: YCbCrPositioning,
    /// Chroma upsampling reconstruction filter.
    pub upsample_mode: YCbCrUpsampleMode,
}

impl YCbCrConfig {
    /// Canonical ITU-R BT.601 full-range default configuration (`2x2`, `Centered`).
    #[must_use]
    pub const fn bt601_default() -> Self {
        Self {
            luma: [0.299, 0.587, 0.114],
            ref_bw: [0.0, 255.0, 128.0, 255.0, 128.0, 255.0],
            subsampling: YCbCrSubsampling::H2V2,
            positioning: YCbCrPositioning::Centered,
            upsample_mode: YCbCrUpsampleMode::Nearest,
        }
    }
}

impl Default for YCbCrConfig {
    fn default() -> Self {
        Self::bt601_default()
    }
}

/// `YCbCr` -> `RGB`/`ABGR` converter backed by `tiff_simd::color::YCbCrTable`.
#[derive(Debug, Clone)]
pub struct YCbCrToRgb {
    table: YCbCrTable,
}

fn try_alloc_zeroed_u8(len: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| TiffError::AllocationLimitExceeded {
            requested: len as u64,
            limit: isize::MAX as u64,
        })?;
    v.resize(len, 0);
    Ok(v)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn abgr_from_y_offsets(
    y_tab: &[i32; 256],
    luma_sample: u8,
    cr_r: i32,
    g_off: i32,
    cb_b: i32,
    alpha: u8,
) -> u32 {
    let y_val = y_tab[usize::from(luma_sample)];
    let red = y_val.saturating_add(cr_r).clamp(0, 255) as u8;
    let green = y_val.saturating_add(g_off).clamp(0, 255) as u8;
    let blue = y_val.saturating_add(cb_b).clamp(0, 255) as u8;
    pack_abgr(red, green, blue, alpha)
}

impl YCbCrToRgb {
    /// Constructs tables from TIFF `YCbCrCoefficients` (`luma`) and `ReferenceBlackWhite` (`ref_bw`).
    #[must_use]
    pub fn new(luma: [f32; 3], ref_bw: [f32; 6]) -> Self {
        Self {
            table: YCbCrTable::from_luma_and_ref(luma, ref_bw),
        }
    }

    /// Returns the cached ITU-R BT.601 full-range converter.
    #[must_use]
    pub fn bt601_default() -> Self {
        Self {
            table: YCbCrTable::bt601_default().clone(),
        }
    }

    /// Exposes the underlying `tiff_simd::color::YCbCrTable`.
    #[must_use]
    pub const fn table(&self) -> &YCbCrTable {
        &self.table
    }

    /// Converts a single `(y, cb, cr)` triple to `[R, G, B]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn pixel_to_rgb(&self, y: u8, cb: u8, cr: u8) -> [u8; 3] {
        let y_val = self.table.y_tab()[usize::from(y)];
        let cb_idx = usize::from(cb);
        let cr_idx = usize::from(cr);
        let r = y_val
            .saturating_add(self.table.cr_r_tab()[cr_idx])
            .clamp(0, 255) as u8;
        let g = y_val
            .saturating_add(
                self.table.cr_g_tab()[cr_idx].saturating_add(self.table.cb_g_tab()[cb_idx]) >> 16,
            )
            .clamp(0, 255) as u8;
        let b = y_val
            .saturating_add(self.table.cb_b_tab()[cb_idx])
            .clamp(0, 255) as u8;
        [r, g, b]
    }

    /// Converts a single `(y, cb, cr)` triple to packed `ABGR` `u32` (`A = 255`).
    #[must_use]
    pub fn pixel_to_abgr(&self, y: u8, cb: u8, cr: u8) -> u32 {
        let [r, g, b] = self.pixel_to_rgb(y, cb, cr);
        pack_abgr(r, g, b, 255)
    }

    /// Converts un-subsampled (`1x1`) interleaved `Y, Cb, Cr` bytes into `RGBA` bytes
    /// using `tiff_simd::color::ycbcr_to_rgba_row_with_table` with explicit [`SimdLevel`].
    pub fn convert_1x1_to_rgba_bytes(
        &self,
        ycbcr: &[u8],
        rgba: &mut [u8],
        level: SimdLevel,
    ) -> Result<()> {
        ycbcr_to_rgba_row_with_table(ycbcr, rgba, &self.table, level)
            .map_err(|msg| TiffError::InvalidParameter(msg.to_owned()))
    }

    #[inline]
    fn convert_1x1_abgr_row(
        &self,
        ycbcr: &[u8],
        spp: usize,
        alpha_kind: Option<ExtraSample>,
        out_abgr: &mut [u32],
        flip_x: bool,
    ) {
        let y_tab = self.table.y_tab();
        let cr_r_tab = self.table.cr_r_tab();
        let cr_g_tab = self.table.cr_g_tab();
        let cb_g_tab = self.table.cb_g_tab();
        let cb_b_tab = self.table.cb_b_tab();
        let dst_len = out_abgr.len();
        if spp == 3 && !flip_x {
            let mut src_chunks = ycbcr.chunks_exact(12);
            let mut dst_chunks = out_abgr.chunks_exact_mut(4);
            for (src, dst) in (&mut src_chunks).zip(&mut dst_chunks) {
                for p in 0..4 {
                    let y = src[p * 3];
                    let cb = usize::from(src[p * 3 + 1]);
                    let cr = usize::from(src[p * 3 + 2]);
                    let g_off = cr_g_tab[cr].saturating_add(cb_g_tab[cb]) >> 16;
                    dst[p] = abgr_from_y_offsets(y_tab, y, cr_r_tab[cr], g_off, cb_b_tab[cb], 255);
                }
            }
            let rem_src = src_chunks.remainder();
            let rem_dst = dst_chunks.into_remainder();
            for (src, dst) in rem_src.chunks_exact(3).zip(rem_dst.iter_mut()) {
                let cb = usize::from(src[1]);
                let cr = usize::from(src[2]);
                let g_off = cr_g_tab[cr].saturating_add(cb_g_tab[cb]) >> 16;
                *dst = abgr_from_y_offsets(y_tab, src[0], cr_r_tab[cr], g_off, cb_b_tab[cb], 255);
            }
            return;
        }

        for (x, px) in ycbcr.chunks_exact(spp).take(dst_len).enumerate() {
            let [r, g, b] = self.pixel_to_rgb(px[0], px[1], px[2]);
            let abgr = match alpha_kind {
                Some(ExtraSample::UnassociatedAlpha) if spp >= 4 => {
                    let a = px[3];
                    pack_abgr(
                        premultiply_alpha(r, a),
                        premultiply_alpha(g, a),
                        premultiply_alpha(b, a),
                        a,
                    )
                }
                Some(_) if spp >= 4 => pack_abgr(r, g, b, px[3]),
                _ => pack_abgr(r, g, b, 255),
            };
            let dst_x = if flip_x { dst_len - 1 - x } else { x };
            out_abgr[dst_x] = abgr;
        }
    }

    /// Converts un-subsampled (`1x1`) interleaved `Y, Cb, Cr` bytes into packed `ABGR` `u32` pixels.
    pub fn convert_1x1_to_abgr(
        &self,
        ycbcr: &[u8],
        out_abgr: &mut [u32],
        _level: SimdLevel,
    ) -> Result<()> {
        if !ycbcr.len().is_multiple_of(3) {
            return Err(TiffError::InvalidParameter(String::from(
                "YCbCr buffer length must be a multiple of 3",
            )));
        }
        let pixels = ycbcr.len() / 3;
        if out_abgr.len() != pixels {
            return Err(TiffError::OutOfBounds(format!(
                "ABGR buffer length {} != expected {pixels}",
                out_abgr.len()
            )));
        }
        self.convert_1x1_abgr_row(ycbcr, 3, None, out_abgr, false);
        Ok(())
    }

    /// Converts a contiguous subsampled `YCbCr` strip or tile (`width x height` pixels) into
    /// packed `ABGR` `u32` pixels across all 9 subsampling ratios and both positioning modes.
    pub fn convert_contig_block(
        &self,
        src: &[u8],
        width: usize,
        height: usize,
        config: &YCbCrConfig,
        level: SimdLevel,
        out_abgr: &mut [u32],
    ) -> Result<()> {
        let expected_pixels = width
            .checked_mul(height)
            .ok_or(TiffError::Overflow("YCbCr pixel count"))?;
        if out_abgr.len() < expected_pixels {
            return Err(TiffError::OutOfBounds(format!(
                "output ABGR buffer length {} < expected {expected_pixels}",
                out_abgr.len()
            )));
        }
        self.convert_contig_block_into(
            src, width, width, height, 3, None, config, level, out_abgr, 0, 0, width, false, false,
        )
    }

    /// Converts a contiguous `YCbCr` block (`stride_w` source width, `actual_w x actual_h` valid area)
    /// directly into `dst_abgr` at `(x0, y0)` with `dst_stride`, `flip_x`, and `flip_y`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_contig_block_into(
        &self,
        src: &[u8],
        stride_w: usize,
        actual_w: usize,
        actual_h: usize,
        spp: usize,
        alpha_kind: Option<ExtraSample>,
        config: &YCbCrConfig,
        _level: SimdLevel,
        dst_abgr: &mut [u32],
        x0: usize,
        y0: usize,
        dst_stride: usize,
        flip_x: bool,
        flip_y: bool,
    ) -> Result<()> {
        if actual_w == 0 || actual_h == 0 {
            return Ok(());
        }
        if actual_w > stride_w {
            return Err(TiffError::InvalidDimensions(format!(
                "YCbCr actual_w {actual_w} exceeds stride_w {stride_w}"
            )));
        }
        let spp = spp.max(3);

        if config.subsampling == YCbCrSubsampling::H1V1 {
            let row_bytes = stride_w
                .checked_mul(spp)
                .ok_or(TiffError::Overflow("YCbCr 1x1 row bytes"))?;
            let needed = row_bytes
                .checked_mul(actual_h)
                .ok_or(TiffError::Overflow("YCbCr 1x1 buffer bytes"))?;
            if src.len() < needed {
                return Err(TiffError::OutOfBounds(format!(
                    "YCbCr 1x1 buffer truncated: got {}, need {needed}",
                    src.len()
                )));
            }
            let valid_row_bytes = actual_w * spp;
            for row in 0..actual_h {
                let dy = if flip_y { y0 - row } else { y0 + row };
                let dst_row = &mut dst_abgr[dy * dst_stride + x0..dy * dst_stride + x0 + actual_w];
                let src_row = &src[row * row_bytes..row * row_bytes + valid_row_bytes];
                self.convert_1x1_abgr_row(src_row, spp, alpha_kind, dst_row, flip_x);
            }
            return Ok(());
        }

        let (sh, sv) = config.subsampling.factors();
        let mb_cols = stride_w.div_ceil(sh);
        let mb_rows = actual_h.div_ceil(sv);
        let y_count = sh * sv;
        let mb_size = y_count + 2 + (spp - 3) * y_count;
        let needed = mb_cols
            .checked_mul(mb_rows)
            .and_then(|m| m.checked_mul(mb_size))
            .ok_or(TiffError::Overflow("YCbCr macroblock buffer size"))?;
        if src.len() < needed {
            return Err(TiffError::OutOfBounds(format!(
                "YCbCr macroblock buffer truncated: got {}, need {needed}",
                src.len()
            )));
        }

        let y_tab = self.table.y_tab();
        let cr_r_tab = self.table.cr_r_tab();
        let cr_g_tab = self.table.cr_g_tab();
        let cb_g_tab = self.table.cb_g_tab();
        let cb_b_tab = self.table.cb_b_tab();

        match config.upsample_mode {
            YCbCrUpsampleMode::Nearest => {
                let valid_mb_cols = actual_w.div_ceil(sh);
                for mb_y in 0..mb_rows {
                    let py_base = mb_y * sv;
                    let mb_row_off = mb_y * mb_cols;
                    for mb_x in 0..valid_mb_cols {
                        let mb_offset = (mb_row_off + mb_x) * mb_size;
                        let cb = usize::from(src[mb_offset + y_count]);
                        let cr = usize::from(src[mb_offset + y_count + 1]);
                        let cr_r = cr_r_tab[cr];
                        let g_off = cr_g_tab[cr].saturating_add(cb_g_tab[cb]) >> 16;
                        let cb_b = cb_b_tab[cb];
                        let px_base = mb_x * sh;
                        let max_dx = sh.min(actual_w - px_base);
                        let max_dy = sv.min(actual_h - py_base);
                        for dy in 0..max_dy {
                            let py = py_base + dy;
                            let out_y = if flip_y { y0 - py } else { y0 + py };
                            let row_base = out_y * dst_stride + x0;
                            let y_src_base = mb_offset + dy * sh;
                            for dx in 0..max_dx {
                                let px = px_base + dx;
                                let y_val = src[y_src_base + dx];
                                let abgr =
                                    abgr_from_y_offsets(y_tab, y_val, cr_r, g_off, cb_b, 255);
                                let out_x = if flip_x { actual_w - 1 - px } else { px };
                                dst_abgr[row_base + out_x] = abgr;
                            }
                        }
                    }
                }
            }
            YCbCrUpsampleMode::Bilinear => {
                let chroma_len = mb_cols
                    .checked_mul(mb_rows)
                    .ok_or(TiffError::Overflow("YCbCr chroma plane"))?;
                let mut cb_plane = try_alloc_zeroed_u8(chroma_len)?;
                let mut cr_plane = try_alloc_zeroed_u8(chroma_len)?;
                for mb_y in 0..mb_rows {
                    for mb_x in 0..mb_cols {
                        let mb_offset = (mb_y * mb_cols + mb_x) * mb_size;
                        cb_plane[mb_y * mb_cols + mb_x] = src[mb_offset + y_count];
                        cr_plane[mb_y * mb_cols + mb_x] = src[mb_offset + y_count + 1];
                    }
                }
                interpolate_chroma_and_write(
                    &cb_plane,
                    &cr_plane,
                    mb_cols,
                    mb_rows,
                    actual_w,
                    actual_h,
                    sh,
                    sv,
                    config.positioning,
                    |px, py, cb, cr| {
                        let mb_x = px / sh;
                        let mb_y = py / sv;
                        let dx = px % sh;
                        let dy = py % sv;
                        let mb_offset = (mb_y * mb_cols + mb_x) * mb_size;
                        let y_val = src[mb_offset + dy * sh + dx];
                        let [r, g, b] = self.pixel_to_rgb(y_val, cb, cr);
                        let out_y = if flip_y { y0 - py } else { y0 + py };
                        let out_x = if flip_x { actual_w - 1 - px } else { px };
                        dst_abgr[out_y * dst_stride + x0 + out_x] = pack_abgr(r, g, b, 255);
                    },
                );
            }
        }
        Ok(())
    }

    /// Converts separate `Y`, `Cb`, `Cr` (and optional alpha) planes into packed `ABGR` `u32` pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn convert_separate_planes(
        &self,
        y_plane: &[u8],
        cb_plane: &[u8],
        cr_plane: &[u8],
        alpha_plane: Option<(&[u8], ExtraSample)>,
        width: usize,
        height: usize,
        config: &YCbCrConfig,
        level: SimdLevel,
        out_abgr: &mut [u32],
    ) -> Result<()> {
        let expected_pixels = width
            .checked_mul(height)
            .ok_or(TiffError::Overflow("separate YCbCr pixel count"))?;
        if out_abgr.len() < expected_pixels {
            return Err(TiffError::OutOfBounds(format!(
                "output ABGR buffer length {} < expected {expected_pixels}",
                out_abgr.len()
            )));
        }
        self.convert_separate_planes_into(
            y_plane,
            cb_plane,
            cr_plane,
            alpha_plane,
            width,
            width,
            height,
            config,
            level,
            out_abgr,
            0,
            0,
            width,
            false,
            false,
        )
    }

    /// Converts separate `Y`, `Cb`, `Cr` (and optional alpha) planes directly into `dst_abgr`
    /// at `(x0, y0)` with `dst_stride`, `flip_x`, and `flip_y`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_separate_planes_into(
        &self,
        y_plane: &[u8],
        cb_plane: &[u8],
        cr_plane: &[u8],
        alpha_plane: Option<(&[u8], ExtraSample)>,
        stride_w: usize,
        actual_w: usize,
        actual_h: usize,
        config: &YCbCrConfig,
        _level: SimdLevel,
        dst_abgr: &mut [u32],
        x0: usize,
        y0: usize,
        dst_stride: usize,
        flip_x: bool,
        flip_y: bool,
    ) -> Result<()> {
        let plane_pixels = stride_w
            .checked_mul(actual_h)
            .ok_or(TiffError::Overflow("separate YCbCr plane pixel count"))?;
        if y_plane.len() < plane_pixels {
            return Err(TiffError::OutOfBounds(format!(
                "Y plane length {} < expected {plane_pixels}",
                y_plane.len()
            )));
        }
        if let Some((alpha, _)) = alpha_plane
            && alpha.len() < plane_pixels
        {
            return Err(TiffError::OutOfBounds(format!(
                "alpha plane length {} < expected {plane_pixels}",
                alpha.len()
            )));
        }
        let (sh, sv) = config.subsampling.factors();
        let cw = stride_w.div_ceil(sh);
        let ch = actual_h.div_ceil(sv);
        let chroma_needed = cw
            .checked_mul(ch)
            .ok_or(TiffError::Overflow("separate YCbCr chroma size"))?;
        if cb_plane.len() < chroma_needed || cr_plane.len() < chroma_needed {
            return Err(TiffError::OutOfBounds(format!(
                "Cb/Cr plane lengths ({}, {}) < expected {chroma_needed}",
                cb_plane.len(),
                cr_plane.len()
            )));
        }
        if actual_w == 0 || actual_h == 0 {
            return Ok(());
        }
        if actual_w > stride_w {
            return Err(TiffError::InvalidDimensions(format!(
                "separate YCbCr actual_w {actual_w} exceeds stride_w {stride_w}"
            )));
        }

        let y_tab = self.table.y_tab();
        let cr_r_tab = self.table.cr_r_tab();
        let cr_g_tab = self.table.cr_g_tab();
        let cb_g_tab = self.table.cb_g_tab();
        let cb_b_tab = self.table.cb_b_tab();

        match config.upsample_mode {
            YCbCrUpsampleMode::Nearest => {
                for py in 0..actual_h {
                    let cy = py / sv;
                    let c_row = cy * cw;
                    let y_row = py * stride_w;
                    let out_y = if flip_y { y0 - py } else { y0 + py };
                    let dst_row =
                        &mut dst_abgr[out_y * dst_stride + x0..out_y * dst_stride + x0 + actual_w];
                    for px in 0..actual_w {
                        let c_idx = c_row + (px / sh);
                        let cb = usize::from(cb_plane[c_idx]);
                        let cr = usize::from(cr_plane[c_idx]);
                        let y_val = y_plane[y_row + px];
                        let g_off = cr_g_tab[cr].saturating_add(cb_g_tab[cb]) >> 16;
                        let mut abgr = abgr_from_y_offsets(
                            y_tab,
                            y_val,
                            cr_r_tab[cr],
                            g_off,
                            cb_b_tab[cb],
                            255,
                        );
                        if let Some((alpha, extra)) = alpha_plane {
                            let a = alpha[y_row + px];
                            let [r, g, b, _] = crate::rgba::unpack_abgr(abgr);
                            abgr = match extra {
                                ExtraSample::Unspecified | ExtraSample::AssociatedAlpha => {
                                    pack_abgr(r, g, b, a)
                                }
                                ExtraSample::UnassociatedAlpha => pack_abgr(
                                    premultiply_alpha(r, a),
                                    premultiply_alpha(g, a),
                                    premultiply_alpha(b, a),
                                    a,
                                ),
                            };
                        }
                        let dst_x = if flip_x { actual_w - 1 - px } else { px };
                        dst_row[dst_x] = abgr;
                    }
                }
            }
            YCbCrUpsampleMode::Bilinear => {
                interpolate_chroma_and_write(
                    cb_plane,
                    cr_plane,
                    cw,
                    ch,
                    actual_w,
                    actual_h,
                    sh,
                    sv,
                    config.positioning,
                    |px, py, cb, cr| {
                        let y_val = y_plane[py * stride_w + px];
                        let [r, g, b] = self.pixel_to_rgb(y_val, cb, cr);
                        let abgr = if let Some((alpha, extra)) = alpha_plane {
                            let a = alpha[py * stride_w + px];
                            match extra {
                                ExtraSample::Unspecified | ExtraSample::AssociatedAlpha => {
                                    pack_abgr(r, g, b, a)
                                }
                                ExtraSample::UnassociatedAlpha => pack_abgr(
                                    premultiply_alpha(r, a),
                                    premultiply_alpha(g, a),
                                    premultiply_alpha(b, a),
                                    a,
                                ),
                            }
                        } else {
                            pack_abgr(r, g, b, 255)
                        };
                        let out_y = if flip_y { y0 - py } else { y0 + py };
                        let out_x = if flip_x { actual_w - 1 - px } else { px };
                        dst_abgr[out_y * dst_stride + x0 + out_x] = abgr;
                    },
                );
            }
        }
        Ok(())
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn interpolate_chroma_and_write(
    cb_plane: &[u8],
    cr_plane: &[u8],
    cw: usize,
    ch: usize,
    width: usize,
    height: usize,
    sh: usize,
    sv: usize,
    positioning: YCbCrPositioning,
    mut write_px: impl FnMut(usize, usize, u8, u8),
) {
    // Centered: chroma sample j sits at luma (j + 0.5) * s - 0.5 -> coord_c = (p + 0.5)/s - 0.5.
    // Cosited: chroma sample j sits at luma j * s -> coord_c = p / s.
    let offset = match positioning {
        YCbCrPositioning::Centered => 0.5_f32,
        YCbCrPositioning::Cosited => 0.0_f32,
    };
    let sh_f = sh as f32;
    let sv_f = sv as f32;
    let max_cx = cw.saturating_sub(1);
    let max_cy = ch.saturating_sub(1);

    for py in 0..height {
        let fy = if sv == 1 {
            py as f32
        } else {
            ((py as f32 + offset) / sv_f - offset).clamp(0.0, max_cy as f32)
        };
        let y0 = (fy.floor() as usize).min(max_cy);
        let y1 = (y0 + 1).min(max_cy);
        let wy = fy - (y0 as f32);

        for px in 0..width {
            let fx = if sh == 1 {
                px as f32
            } else {
                ((px as f32 + offset) / sh_f - offset).clamp(0.0, max_cx as f32)
            };
            let x0 = (fx.floor() as usize).min(max_cx);
            let x1 = (x0 + 1).min(max_cx);
            let wx = fx - (x0 as f32);

            let i00 = y0 * cw + x0;
            let i10 = y0 * cw + x1;
            let i01 = y1 * cw + x0;
            let i11 = y1 * cw + x1;

            let cb = bilerp_u8(
                cb_plane[i00],
                cb_plane[i10],
                cb_plane[i01],
                cb_plane[i11],
                wx,
                wy,
            );
            let cr = bilerp_u8(
                cr_plane[i00],
                cr_plane[i10],
                cr_plane[i01],
                cr_plane[i11],
                wx,
                wy,
            );
            write_px(px, py, cb, cr);
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn bilerp_u8(c00: u8, c10: u8, c01: u8, c11: u8, wx: f32, wy: f32) -> u8 {
    let top = f32::from(c00) * (1.0 - wx) + f32::from(c10) * wx;
    let bot = f32::from(c01) * (1.0 - wx) + f32::from(c11) * wx;
    let val = top * (1.0 - wy) + bot * wy;
    (val + 0.5_f32).clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_alloc_zeroed_u8_rejects_excessive_len() {
        let oom = try_alloc_zeroed_u8(usize::MAX);
        assert_eq!(
            oom,
            Err(TiffError::AllocationLimitExceeded {
                requested: usize::MAX as u64,
                limit: isize::MAX as u64,
            })
        );
    }
}
