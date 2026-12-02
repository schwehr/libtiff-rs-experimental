// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Palette (`Photometric = 3`, `ColorMap = 320`) 16-bit -> 8-bit lookup, 8-bit scaled
//! colormap detection/warning, and sub-byte/16-bit indexed raster expansion.

use crate::common::{ByteOrder, FillOrder, PlanarConfig, Result, TiffError};
use tiff_simd::swab::bit_rev_table;

use crate::rgba::{ExtraSample, pack_abgr, premultiply_alpha, unpack_abgr};

/// Warning emitted when a `ColorMap` uses legacy 8-bit unscaled values (`all < 256`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaletteWarning {
    /// All `ColorMap` entries were `< 256`, matching `LibTIFF`'s `"Assuming 8-bit colormap"`.
    AssumedEightBitColormap,
}

/// Detected scaling convention of a TIFF `ColorMap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaletteKind {
    /// Standard TIFF 6.0 16-bit palette entries scaled to 8-bit via `entry >> 8`.
    SixteenBit,
    /// Legacy 8-bit palette entries stored unshifted in `0..=255`.
    EightBitScaled,
}

/// Planar `ColorMap` (`320`) channels `[Red[0..N], Green[0..N], Blue[0..N]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorMap {
    /// Red channel LUT (`1 << BitsPerSample` entries).
    pub red: Vec<u16>,
    /// Green channel LUT (`1 << BitsPerSample` entries).
    pub green: Vec<u16>,
    /// Blue channel LUT (`1 << BitsPerSample` entries).
    pub blue: Vec<u16>,
}

impl ColorMap {
    /// Constructs a [`ColorMap`] from separate `red`, `green`, and `blue` channel slices,
    /// validating equal power-of-two lengths matching `1 << bits_per_sample`.
    pub fn from_channels(
        red: &[u16],
        green: &[u16],
        blue: &[u16],
        bits_per_sample: u16,
    ) -> Result<Self> {
        let expected_len = expected_colormap_entries(bits_per_sample)?;
        if red.len() != expected_len || green.len() != expected_len || blue.len() != expected_len {
            return Err(TiffError::InvalidTag(320));
        }
        Ok(Self {
            red: red.to_vec(),
            green: green.to_vec(),
            blue: blue.to_vec(),
        })
    }

    /// Parses a contiguous TIFF tag `320` array (`[R..., G..., B...]`, length `3 * (1 << bps)`).
    pub fn from_tag_slice(data: &[u16], bits_per_sample: u16) -> Result<Self> {
        let entries = expected_colormap_entries(bits_per_sample)?;
        let expected_total = entries * 3;
        if data.len() != expected_total {
            return Err(TiffError::InvalidTag(320));
        }
        let (red, rest) = data.split_at(entries);
        let (green, blue) = rest.split_at(entries);
        Ok(Self {
            red: red.to_vec(),
            green: green.to_vec(),
            blue: blue.to_vec(),
        })
    }
}

fn expected_colormap_entries(bits_per_sample: u16) -> Result<usize> {
    match bits_per_sample {
        1 | 2 | 4 | 8 | 16 => Ok(1usize << bits_per_sample),
        _ => Err(TiffError::InvalidTag(258)),
    }
}

/// Packed `ABGR` `u32` palette lookup table built from a [`ColorMap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteTable {
    entries: Vec<u32>,
    bits_per_sample: u16,
    kind: PaletteKind,
    warning: Option<PaletteWarning>,
}

impl PaletteTable {
    /// Builds a [`PaletteTable`] from a [`ColorMap`] and `bits_per_sample` (`1, 2, 4, 8, 16`),
    /// matching `LibTIFF`'s `checkcmap` 8-bit scaled colormap detection.
    pub fn from_colormap(cmap: &ColorMap, bits_per_sample: u16) -> Result<Self> {
        let expected = expected_colormap_entries(bits_per_sample)?;
        if cmap.red.len() != expected || cmap.green.len() != expected || cmap.blue.len() != expected
        {
            return Err(TiffError::InvalidTag(320));
        }

        let all_under_256 = cmap
            .red
            .iter()
            .chain(&cmap.green)
            .chain(&cmap.blue)
            .all(|&v| v < 256);

        let (kind, warning, shift) = if all_under_256 {
            (
                PaletteKind::EightBitScaled,
                Some(PaletteWarning::AssumedEightBitColormap),
                0u32,
            )
        } else {
            (PaletteKind::SixteenBit, None, 8u32)
        };

        let mut entries = Vec::with_capacity(expected);
        for i in 0..expected {
            #[allow(clippy::cast_possible_truncation)]
            let r = (cmap.red[i] >> shift) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let g = (cmap.green[i] >> shift) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let b = (cmap.blue[i] >> shift) as u8;
            entries.push(pack_abgr(r, g, b, 255));
        }

        Ok(Self {
            entries,
            bits_per_sample,
            kind,
            warning,
        })
    }

    /// Returns the detected [`PaletteKind`] (`SixteenBit` or `EightBitScaled`).
    #[must_use]
    pub const fn kind(&self) -> PaletteKind {
        self.kind
    }

    /// Returns [`Some(PaletteWarning::AssumedEightBitColormap)`] if 8-bit unscaled entries were detected.
    #[must_use]
    pub const fn warning(&self) -> Option<PaletteWarning> {
        self.warning
    }

    /// Returns the underlying packed `ABGR` `u32` lookup slice.
    #[must_use]
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// Looks up a single palette index, clamping safely to table bounds.
    #[must_use]
    #[inline]
    pub fn lookup(&self, index: usize) -> u32 {
        self.entries[index.min(self.entries.len() - 1)]
    }

    /// Expands one encoded scanline of indexed palette pixels (`1, 2, 4, 8, 16` bits per sample,
    /// `Contig` or `Separate`, with optional alpha channel) into packed `ABGR` `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_row(
        &self,
        src: &[u8],
        width: usize,
        samples_per_pixel: u16,
        alpha_kind: Option<ExtraSample>,
        planar: PlanarConfig,
        fill_order: FillOrder,
        byte_order: ByteOrder,
        out_abgr: &mut [u32],
    ) -> Result<()> {
        if out_abgr.len() < width {
            return Err(TiffError::OutOfBounds(format!(
                "palette output length {} < row width {width}",
                out_abgr.len()
            )));
        }
        if width == 0 {
            return Ok(());
        }
        let spp = usize::from(samples_per_pixel.max(1));
        if planar == PlanarConfig::Separate {
            return self.unpack_separate_index_row(
                src,
                width,
                fill_order,
                byte_order,
                &mut out_abgr[..width],
            );
        }

        let rev = bit_rev_table(fill_order == FillOrder::Lsb2Msb);
        match self.bits_per_sample {
            1 | 2 | 4 => {
                if spp == 1 {
                    unpack_subbyte_indices(src, width, self.bits_per_sample, rev, |x, idx| {
                        out_abgr[x] = self.lookup(idx);
                    })?;
                } else {
                    unpack_subbyte_interleaved(
                        src,
                        width,
                        self.bits_per_sample,
                        spp,
                        rev,
                        |x, idx, alpha_raw| {
                            let base = self.lookup(idx);
                            out_abgr[x] = apply_palette_alpha(
                                base,
                                scale_subbyte_to_u8(alpha_raw, self.bits_per_sample),
                                alpha_kind,
                            );
                        },
                    )?;
                }
            }
            8 => {
                let needed = width
                    .checked_mul(spp)
                    .ok_or(TiffError::Overflow("palette 8-bit row"))?;
                let slice = src.get(..needed).ok_or_else(|| {
                    TiffError::OutOfBounds(format!(
                        "palette 8-bit row short: got {}, need {needed}",
                        src.len()
                    ))
                })?;
                if spp == 1 && self.entries.len() == 256 {
                    let entries = &self.entries;
                    for (dst, &idx) in out_abgr[..width].iter_mut().zip(slice) {
                        *dst = entries[usize::from(idx)];
                    }
                } else {
                    for (x, px) in slice.chunks_exact(spp).enumerate() {
                        let base = self.lookup(usize::from(px[0]));
                        out_abgr[x] = if let Some(kind) = alpha_kind
                            && spp >= 2
                        {
                            apply_palette_alpha(base, px[1], Some(kind))
                        } else {
                            base
                        };
                    }
                }
            }
            _ => {
                let stride = spp * 2;
                let needed = width
                    .checked_mul(stride)
                    .ok_or(TiffError::Overflow("palette 16-bit row"))?;
                let slice = src.get(..needed).ok_or_else(|| {
                    TiffError::OutOfBounds(format!(
                        "palette 16-bit row short: got {}, need {needed}",
                        src.len()
                    ))
                })?;
                for (x, px) in slice.chunks_exact(stride).enumerate() {
                    let idx = usize::from(byte_order.read_u16([px[0], px[1]]));
                    let base = self.lookup(idx);
                    out_abgr[x] = if let Some(kind) = alpha_kind
                        && spp >= 2
                    {
                        let a16 = byte_order.read_u16([px[2], px[3]]);
                        apply_palette_alpha(base, (a16 >> 8) as u8, Some(kind))
                    } else {
                        base
                    };
                }
            }
        }
        Ok(())
    }

    fn unpack_separate_index_row(
        &self,
        src: &[u8],
        width: usize,
        fill_order: FillOrder,
        byte_order: ByteOrder,
        out_abgr: &mut [u32],
    ) -> Result<()> {
        let rev = bit_rev_table(fill_order == FillOrder::Lsb2Msb);
        match self.bits_per_sample {
            1 | 2 | 4 => unpack_subbyte_indices(src, width, self.bits_per_sample, rev, |x, idx| {
                out_abgr[x] = self.lookup(idx);
            }),
            8 => {
                let slice = src.get(..width).ok_or_else(|| {
                    TiffError::OutOfBounds(format!(
                        "palette separate 8-bit row short: got {}, need {width}",
                        src.len()
                    ))
                })?;
                for (dst, &idx) in out_abgr.iter_mut().zip(slice) {
                    *dst = self.lookup(usize::from(idx));
                }
                Ok(())
            }
            _ => {
                let needed = width
                    .checked_mul(2)
                    .ok_or(TiffError::Overflow("palette separate 16-bit row"))?;
                let slice = src.get(..needed).ok_or_else(|| {
                    TiffError::OutOfBounds(format!(
                        "palette separate 16-bit row short: got {}, need {needed}",
                        src.len()
                    ))
                })?;
                for (dst, pair) in out_abgr.iter_mut().zip(slice.chunks_exact(2)) {
                    let idx = usize::from(byte_order.read_u16([pair[0], pair[1]]));
                    *dst = self.lookup(idx);
                }
                Ok(())
            }
        }
    }
}

#[inline]
pub(crate) fn apply_palette_alpha(base: u32, alpha: u8, alpha_kind: Option<ExtraSample>) -> u32 {
    let Some(kind) = alpha_kind else {
        return base;
    };
    let [r, g, b, _] = unpack_abgr(base);
    match kind {
        ExtraSample::Unspecified | ExtraSample::AssociatedAlpha => pack_abgr(r, g, b, alpha),
        ExtraSample::UnassociatedAlpha => pack_abgr(
            premultiply_alpha(r, alpha),
            premultiply_alpha(g, alpha),
            premultiply_alpha(b, alpha),
            alpha,
        ),
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn scale_subbyte_to_u8(val: usize, bps: u16) -> u8 {
    let max_val = (1usize << bps) - 1;
    ((val * 255) / max_val) as u8
}

pub(crate) fn unpack_subbyte_indices(
    src: &[u8],
    width: usize,
    bps: u16,
    rev: &[u8; 256],
    mut emit: impl FnMut(usize, usize),
) -> Result<()> {
    let bps_usize = usize::from(bps);
    let total_bits = width
        .checked_mul(bps_usize)
        .ok_or(TiffError::Overflow("sub-byte bit count"))?;
    let needed_bytes = total_bits.div_ceil(8);
    if src.len() < needed_bytes {
        return Err(TiffError::OutOfBounds(format!(
            "sub-byte row truncated: got {}, need {needed_bytes}",
            src.len()
        )));
    }
    let ppb = 8 / bps_usize;
    let mask = (1u8 << bps) - 1;
    let mut x = 0usize;
    for &raw_byte in &src[..needed_bytes] {
        let b = rev[usize::from(raw_byte)];
        for slot in (0..ppb).rev() {
            if x >= width {
                break;
            }
            let idx = usize::from((b >> (slot * bps_usize)) & mask);
            emit(x, idx);
            x += 1;
        }
    }
    Ok(())
}

fn unpack_subbyte_interleaved(
    src: &[u8],
    width: usize,
    bps: u16,
    spp: usize,
    rev: &[u8; 256],
    mut emit: impl FnMut(usize, usize, usize),
) -> Result<()> {
    let bps_usize = usize::from(bps);
    let total_bits = width
        .checked_mul(spp)
        .and_then(|s| s.checked_mul(bps_usize))
        .ok_or(TiffError::Overflow("interleaved sub-byte bit count"))?;
    let needed_bytes = total_bits.div_ceil(8);
    if src.len() < needed_bytes {
        return Err(TiffError::OutOfBounds(format!(
            "interleaved sub-byte row short: got {}, need {needed_bytes}",
            src.len()
        )));
    }

    let mask = (1u8 << bps) - 1;
    let mut bit_pos = 0usize;
    for x in 0..width {
        let mut s0 = 0usize;
        let mut s1 = 0usize;
        for s in 0..spp {
            let byte_idx = bit_pos / 8;
            let bit_in_byte = bit_pos % 8;
            let shift = 8 - bit_in_byte - bps_usize;
            let byte_val = rev[usize::from(src[byte_idx])];
            let val = usize::from((byte_val >> shift) & mask);
            if s == 0 {
                s0 = val;
            } else if s == 1 {
                s1 = val;
            }
            bit_pos += bps_usize;
        }
        emit(x, s0, s1);
    }
    Ok(())
}
