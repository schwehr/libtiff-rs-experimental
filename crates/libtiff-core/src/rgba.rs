// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Packed `ABGR` `u32` raster assembly (`RgbaImage` / `RgbaImageReader` / `RasterSource`),
//! `CMYK`, `MinIsWhite`/`MinIsBlack` (`1/2/4/8/16/32/f32`), `RGB`, `Palette`, `YCbCr`,
//! `CIELab`/`ICCLab`/`ITULab`, `LogL`/`LogLuv`, `AssociatedAlpha` vs `UnassociatedAlpha`,
//! contiguous & separate strips/tiles, and all 8 `Orientation` (`1..=8`) transforms.

use std::sync::{Arc, OnceLock};

use crate::codecs::sgilog::{log_l16_to_y, xyz_to_rgb24};
use crate::common::{
    AllocReservation, AllocTracker, ByteOrder, FillOrder, OwnedAllocReservation, Photometric,
    PlanarConfig, Result, SampleFormat, TiffError,
};
use tiff_simd::SimdLevel;
use tiff_simd::swab::bit_rev_table;

use crate::color::cielab::{
    CieLabToRgb, D50_WHITE, ItuLabDecode, LabEncoding, TiffDisplay, white_point_xy_to_xyz,
};
use crate::color::palette::{ColorMap, PaletteTable, PaletteWarning, unpack_subbyte_indices};
use crate::color::ycbcr::{YCbCrConfig, YCbCrSubsampling, YCbCrToRgb};

/// `ExtraSamples` (`338`) interpretation matching `tiff.h` `EXTRASAMPLE_*`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExtraSample {
    /// Unspecified extra channel (`0`).
    #[default]
    Unspecified = 0,
    /// Premultiplied (associated) alpha (`1`).
    AssociatedAlpha = 1,
    /// Straight (unassociated) alpha (`2`).
    UnassociatedAlpha = 2,
}

impl ExtraSample {
    /// Parses a numeric `ExtraSamples` entry.
    pub const fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            0 => Ok(Self::Unspecified),
            1 => Ok(Self::AssociatedAlpha),
            2 => Ok(Self::UnassociatedAlpha),
            _ => Err(TiffError::InvalidTag(338)),
        }
    }
}

/// How unspecified or omitted `ExtraSamples` on alpha-capable configurations are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AlphaPolicy {
    /// Matches `LibTIFF` `DEFAULT_EXTRASAMPLE_AS_ALPHA`: treats missing or `Unspecified`
    /// extra sample on 4+-channel RGB / YCbCr as `AssociatedAlpha`.
    #[default]
    DefaultLibTiff,
    /// Strictly follows TIFF 6.0 spec: `Unspecified` is ignored (`alpha = 255`).
    StrictSpec,
}

/// TIFF `Orientation` (`274`) values `1..=8`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Orientation {
    /// Row 0 top, col 0 left (`1`).
    #[default]
    TopLeft = 1,
    /// Row 0 top, col 0 right (`2`, horizontal flip).
    TopRight = 2,
    /// Row 0 bottom, col 0 right (`3`, 180° rotation).
    BotRight = 3,
    /// Row 0 bottom, col 0 left (`4`, vertical flip, default for `TIFFReadRGBAImage`).
    BotLeft = 4,
    /// Row 0 left, col 0 top (`5`, transpose).
    LeftTop = 5,
    /// Row 0 right, col 0 top (`6`, 90° CW rotation to display `TopLeft`).
    RightTop = 6,
    /// Row 0 right, col 0 bottom (`7`, anti-diagonal transpose).
    RightBot = 7,
    /// Row 0 left, col 0 bottom (`8`, 90° CCW / 270° CW rotation to display `TopLeft`).
    LeftBot = 8,
}

impl Orientation {
    /// All eight orientations `1..=8`.
    pub const ALL: [Self; 8] = [
        Self::TopLeft,
        Self::TopRight,
        Self::BotRight,
        Self::BotLeft,
        Self::LeftTop,
        Self::RightTop,
        Self::RightBot,
        Self::LeftBot,
    ];

    /// Parses a numeric TIFF `Orientation` (`1..=8`).
    pub const fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            1 => Ok(Self::TopLeft),
            2 => Ok(Self::TopRight),
            3 => Ok(Self::BotRight),
            4 => Ok(Self::BotLeft),
            5 => Ok(Self::LeftTop),
            6 => Ok(Self::RightTop),
            7 => Ok(Self::RightBot),
            8 => Ok(Self::LeftBot),
            _ => Err(TiffError::InvalidTag(274)),
        }
    }

    /// Returns `true` for orientations `5..=8` which swap visual width and height relative to `1..=4`.
    #[must_use]
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::LeftTop | Self::RightTop | Self::RightBot | Self::LeftBot
        )
    }

    /// Returns `(visual_width, visual_height)` when interpreting a stored `src_w x src_h` buffer
    /// tagged with `self` in canonical `TopLeft` visual coordinates.
    #[must_use]
    pub const fn visual_dims(self, src_w: usize, src_h: usize) -> (usize, usize) {
        if self.swaps_axes() {
            (src_h, src_w)
        } else {
            (src_w, src_h)
        }
    }

    /// Maps stored pixel coordinate `(sx, sy)` inside a `src_w x src_h` image with orientation `self`
    /// to canonical visual `TopLeft` coordinate `(vx, vy)`.
    #[must_use]
    #[inline]
    pub const fn to_visual(
        self,
        sx: usize,
        sy: usize,
        src_w: usize,
        src_h: usize,
    ) -> (usize, usize) {
        let mw = src_w.saturating_sub(1);
        let mh = src_h.saturating_sub(1);
        match self {
            Self::TopLeft => (sx, sy),
            Self::TopRight => (mw.saturating_sub(sx), sy),
            Self::BotRight => (mw.saturating_sub(sx), mh.saturating_sub(sy)),
            Self::BotLeft => (sx, mh.saturating_sub(sy)),
            Self::LeftTop => (sy, sx),
            Self::RightTop => (mh.saturating_sub(sy), sx),
            Self::RightBot => (mh.saturating_sub(sy), mw.saturating_sub(sx)),
            Self::LeftBot => (sy, mw.saturating_sub(sx)),
        }
    }

    /// Inverse of [`Orientation::to_visual`]: maps visual `TopLeft` coordinate `(vx, vy)` inside a
    /// `vis_w x vis_h` image to stored coordinate `(dx, dy)` in orientation `self`.
    #[must_use]
    #[inline]
    pub const fn from_visual(
        self,
        vx: usize,
        vy: usize,
        vis_w: usize,
        vis_h: usize,
    ) -> (usize, usize) {
        let mw = vis_w.saturating_sub(1);
        let mh = vis_h.saturating_sub(1);
        match self {
            Self::TopLeft => (vx, vy),
            Self::TopRight => (mw.saturating_sub(vx), vy),
            Self::BotRight => (mw.saturating_sub(vx), mh.saturating_sub(vy)),
            Self::BotLeft => (vx, mh.saturating_sub(vy)),
            Self::LeftTop => (vy, vx),
            Self::RightTop => (vy, mw.saturating_sub(vx)),
            Self::RightBot => (mh.saturating_sub(vy), mw.saturating_sub(vx)),
            Self::LeftBot => (mh.saturating_sub(vy), vx),
        }
    }

    /// Returns `(flip_horiz, flip_vert)` flags matching `LibTIFF` `tif_getimage.c` `setorientation`
    /// non-transposing flip-only semantics (`5≡1`, `6≡2`, `7≡3`, `8≡4`).
    #[must_use]
    #[inline]
    pub const fn libtiff_flip_flags(self) -> (bool, bool) {
        match self {
            Self::TopLeft | Self::LeftTop => (false, false),
            Self::TopRight | Self::RightTop => (true, false),
            Self::BotRight | Self::RightBot => (true, true),
            Self::BotLeft | Self::LeftBot => (false, true),
        }
    }
}

/// Computes `(flip_x, flip_y)` relative axis flips from `src_orient` to `dst_orient` matching
/// `LibTIFF` `TIFFReadRGBAImageOriented` (which keeps `width x height` without transposing).
#[must_use]
#[inline]
const fn oriented_flips(src_orient: Orientation, dst_orient: Orientation) -> (bool, bool) {
    let (sx, sy) = src_orient.libtiff_flip_flags();
    let (dx, dy) = dst_orient.libtiff_flip_flags();
    (sx != dx, sy != dy)
}

/// Packs `(r, g, b, a)` into `LibTIFF` `ABGR` `u32` (`TIFFGetR/G/B/A` bit layout).
#[must_use]
#[inline]
pub const fn pack_abgr(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

/// Unpacks a `LibTIFF` `ABGR` `u32` into `[r, g, b, a]`.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub const fn unpack_abgr(abgr: u32) -> [u8; 4] {
    [
        (abgr & 0xff) as u8,
        ((abgr >> 8) & 0xff) as u8,
        ((abgr >> 16) & 0xff) as u8,
        ((abgr >> 24) & 0xff) as u8,
    ]
}

/// Converts a slice of packed `ABGR` `u32` pixels into `[R, G, B, A, ...]` bytes.
#[must_use]
pub fn abgr_to_rgba_bytes(abgr: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(abgr.len() * 4);
    for &px in abgr {
        out.extend_from_slice(&unpack_abgr(px));
    }
    out
}

static UA_TO_AA_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();

/// Returns `LibTIFF`'s cached `65536`-entry `UaToAa` premultiplication lookup table
/// indexed by `alpha * 256 + sample`.
#[must_use]
pub fn ua_to_aa_lut() -> &'static [u8; 65536] {
    UA_TO_AA_LUT.get_or_init(|| {
        let mut table = vec![0u8; 65536].into_boxed_slice();
        for alpha in 0..=255usize {
            for sample in 0..=255usize {
                #[allow(clippy::cast_possible_truncation)]
                let val = ((sample * alpha + 127) / 255) as u8;
                table[alpha * 256 + sample] = val;
            }
        }
        table
            .try_into()
            .expect("boxed 65536-byte slice converts to fixed array")
    })
}

/// Converts an unassociated-alpha 8-bit color `sample` with `alpha` into premultiplied (associated)
/// form using `LibTIFF`'s `UaToAa` lookup table.
#[must_use]
#[inline]
pub fn ua_to_aa(sample: u8, alpha: u8) -> u8 {
    ua_to_aa_lut()[usize::from(alpha) * 256 + usize::from(sample)]
}

#[inline]
pub(crate) fn premultiply_alpha(sample: u8, alpha: u8) -> u8 {
    ua_to_aa(sample, alpha)
}

/// Converts a 16-bit unsigned sample to 8-bit matching `LibTIFF`'s `Bitdepth16To8`
/// (`((val as u32) + 128) / 257`).
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub const fn bitdepth_16_to_8(val: u16) -> u8 {
    (((val as u32) + 128) / 257) as u8
}

/// Converts 8-bit `CMYK` (`Photometric = 5`) into `[R, G, B]` matching `LibTIFF` `putRGBcontig8bitCMYK`.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub const fn cmyk_to_rgb(cyan: u8, magenta: u8, yellow: u8, black: u8) -> [u8; 3] {
    let k_inv = 255 - (black as u32);
    let red = (k_inv * (255 - (cyan as u32))) / 255;
    let green = (k_inv * (255 - (magenta as u32))) / 255;
    let blue = (k_inv * (255 - (yellow as u32))) / 255;
    [red as u8, green as u8, blue as u8]
}

const GRAY1_MAP_NORMAL: [[u32; 8]; 256] = build_gray1_map(false);
const GRAY1_MAP_INVERT: [[u32; 8]; 256] = build_gray1_map(true);

const fn build_gray1_map(invert: bool) -> [[u32; 8]; 256] {
    let mut table = [[0u32; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            let raw = (b >> (7 - bit)) & 1;
            let on = if invert { raw == 0 } else { raw != 0 };
            table[b][bit] = if on { 0xFFFF_FFFF } else { 0xFF00_0000 };
            bit += 1;
        }
        b += 1;
    }
    table
}

const GRAY4_MAP_NORMAL: [[u32; 2]; 256] = build_gray4_map(false);
const GRAY4_MAP_INVERT: [[u32; 2]; 256] = build_gray4_map(true);

#[allow(clippy::cast_possible_truncation)]
const fn build_gray4_map(invert: bool) -> [[u32; 2]; 256] {
    let mut table = [[0u32; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        let hi = (b >> 4) & 0xF;
        let lo = b & 0xF;
        let g_hi = (hi * 255) / 15;
        let g_lo = (lo * 255) / 15;
        let v_hi = (if invert { 255 - g_hi } else { g_hi }) as u32;
        let v_lo = (if invert { 255 - g_lo } else { g_lo }) as u32;
        table[b][0] = 0xFF00_0000 | v_hi | (v_hi << 8) | (v_hi << 16);
        table[b][1] = 0xFF00_0000 | v_lo | (v_lo << 8) | (v_lo << 16);
        b += 1;
    }
    table
}

/// Allocates a zeroed `Vec<u32>` of `pixel_count` pixels with overflow checking,
/// `isize::MAX` byte bound, `AllocTracker` enforcement, and `Vec::try_reserve_exact`,
/// returning the live `AllocReservation` guard so cumulative budget stays accounted.
fn alloc_abgr_buffer(
    pixel_count: usize,
    tracker: Option<&AllocTracker>,
) -> Result<(Vec<u32>, Option<AllocReservation<'_>>)> {
    let byte_count_u64 = abgr_byte_len(pixel_count)?;
    let reservation = tracker.map(|t| t.try_alloc(byte_count_u64)).transpose()?;
    let buf = try_alloc_zeroed_u32(pixel_count, byte_count_u64)?;
    Ok((buf, reservation))
}

fn abgr_byte_len(pixel_count: usize) -> Result<u64> {
    let byte_count_u64 = u64::try_from(pixel_count)
        .ok()
        .and_then(|p| p.checked_mul(4))
        .ok_or(TiffError::Overflow("RGBA buffer byte length"))?;
    let _ = isize::try_from(byte_count_u64)
        .map_err(|_| TiffError::Overflow("RGBA buffer exceeds isize::MAX"))?;
    Ok(byte_count_u64)
}

#[cold]
fn alloc_limit_err(requested: u64) -> TiffError {
    TiffError::AllocationLimitExceeded {
        requested,
        limit: isize::MAX as u64,
    }
}

fn try_reserve_exact_rgba<T>(buf: &mut Vec<T>, additional: usize, requested: u64) -> Result<()> {
    if buf.try_reserve_exact(additional).is_err() {
        return Err(alloc_limit_err(requested));
    }
    Ok(())
}

fn try_alloc_zeroed_u32(pixel_count: usize, byte_count_u64: u64) -> Result<Vec<u32>> {
    let mut buf = Vec::new();
    try_reserve_exact_rgba(&mut buf, pixel_count, byte_count_u64)?;
    buf.resize(pixel_count, 0);
    Ok(buf)
}

fn alloc_abgr_buffer_owned(
    pixel_count: usize,
    tracker_arc: Option<&Arc<AllocTracker>>,
    fallback_tracker: Option<&AllocTracker>,
) -> Result<(Vec<u32>, Option<OwnedAllocReservation>)> {
    if let Some(arc) = tracker_arc {
        let byte_count_u64 = abgr_byte_len(pixel_count)?;
        let res = arc.try_alloc_owned(byte_count_u64)?;
        let buf = try_alloc_zeroed_u32(pixel_count, byte_count_u64)?;
        Ok((buf, Some(res)))
    } else {
        let (buf, _guard) = alloc_abgr_buffer(pixel_count, fallback_tracker)?;
        Ok((buf, None))
    }
}

fn checked_pixel_count(width: usize, height: usize, ctx: &'static str) -> Result<usize> {
    width.checked_mul(height).ok_or(TiffError::Overflow(ctx))
}

fn check_cumulated_total(t: &AllocTracker, total: u64) -> Result<()> {
    if total > 0
        && let Some(rem) = t.remaining_cumulated()
        && total > rem
    {
        let used = t.used_bytes();
        let requested = used
            .checked_add(total)
            .ok_or(TiffError::Overflow("RGBA budget bytes"))?;
        let limit = used.saturating_add(rem);
        return Err(TiffError::AllocationLimitExceeded { requested, limit });
    }
    Ok(())
}

fn check_rgba_budget(tracker: Option<&AllocTracker>, live_bytes: &[u64]) -> Result<()> {
    let Some(t) = tracker else {
        return Ok(());
    };
    if !t.is_capped() {
        return Ok(());
    }
    let mut total = 0u64;
    for &bytes in live_bytes {
        if bytes > 0 {
            t.check_single(bytes)?;
            total = total
                .checked_add(bytes)
                .ok_or(TiffError::Overflow("RGBA budget bytes"))?;
        }
    }
    check_cumulated_total(t, total)
}

fn check_separate_planes_budget(
    tracker: Option<&AllocTracker>,
    base_live: &[u64],
    plane_bufs: &[Vec<u8>],
    active_plane: Option<usize>,
    est_unit: u64,
) -> Result<()> {
    let Some(t) = tracker else {
        return Ok(());
    };
    if !t.is_capped() {
        return Ok(());
    }
    let mut total = 0u64;
    for &bytes in base_live {
        if bytes > 0 {
            t.check_single(bytes)?;
            total = total
                .checked_add(bytes)
                .ok_or(TiffError::Overflow("RGBA budget bytes"))?;
        }
    }
    for (i, pb) in plane_bufs.iter().enumerate() {
        let cap = pb.capacity() as u64;
        let bytes = if active_plane == Some(i) {
            cap.max(est_unit)
        } else {
            cap
        };
        if bytes > 0 {
            t.check_single(bytes)?;
            total = total
                .checked_add(bytes)
                .ok_or(TiffError::Overflow("RGBA budget bytes"))?;
        }
    }
    check_cumulated_total(t, total)
}

struct SeparatePlaneReservations {
    inline: [Option<OwnedAllocReservation>; 4],
    extra: Vec<OwnedAllocReservation>,
    tracker: Arc<AllocTracker>,
}

impl SeparatePlaneReservations {
    fn new(tracker: Arc<AllocTracker>) -> Self {
        Self {
            inline: [None, None, None, None],
            extra: Vec::new(),
            tracker,
        }
    }

    fn ensure_len(&mut self, n: usize) -> Result<()> {
        if n > self.inline.len() {
            let need = n - self.inline.len();
            if self.extra.len() < need {
                let add = need - self.extra.len();
                let req = (need as u64)
                    .saturating_mul(core::mem::size_of::<OwnedAllocReservation>() as u64);
                self.tracker.check_single(req)?;
                check_cumulated_total(&self.tracker, req)?;
                try_reserve_exact_rgba(&mut self.extra, add, req)?;
                while self.extra.len() < need {
                    self.extra
                        .push(OwnedAllocReservation::zero(Arc::clone(&self.tracker)));
                }
            }
        }
        Ok(())
    }

    fn release_plane(&mut self, idx: usize) {
        if idx < self.inline.len() {
            if let Some(res) = self.inline[idx].as_mut() {
                res.release_all();
            }
        } else if let Some(res) = self.extra.get_mut(idx - self.inline.len()) {
            res.release_all();
        }
    }

    fn reserve_plane(&mut self, idx: usize, bytes: u64) -> Result<()> {
        if idx < self.inline.len() {
            let slot = &mut self.inline[idx];
            if let Some(res) = slot.as_mut() {
                res.resize(bytes)?;
            } else if bytes > 0 {
                *slot = Some(self.tracker.try_alloc_owned(bytes)?);
            }
        } else {
            let extra_idx = idx - self.inline.len();
            if let Some(res) = self.extra.get_mut(extra_idx) {
                res.resize(bytes)?;
            }
        }
        Ok(())
    }
}

fn estimate_unit_bytes(header: &RgbaImageHeader, stride_w: usize, rows: usize) -> u64 {
    let spp = if header.planar_config == PlanarConfig::Separate {
        1u64
    } else {
        u64::from(header.samples_per_pixel.max(1))
    };
    let row_bits = (stride_w as u64)
        .saturating_mul(spp)
        .saturating_mul(u64::from(header.bits_per_sample));
    let slice_bytes = row_bits.div_ceil(8).saturating_mul(rows as u64);
    if header.is_tiled {
        slice_bytes.saturating_mul(u64::from(header.tile_depth.max(1)))
    } else {
        slice_bytes
    }
}

/// Transforms a packed `ABGR` `u32` raster from `src_orient` to `dst_orient`, returning
/// `(dst_width, dst_height, transformed_pixels)` across all `8 x 8 = 64` full-dihedral orientation pairs.
pub fn transform_orientation(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    src_orient: Orientation,
    dst_orient: Orientation,
) -> Result<(usize, usize, Vec<u32>)> {
    let total = src_w
        .checked_mul(src_h)
        .ok_or(TiffError::Overflow("orientation raster dimensions"))?;
    if src.len() != total {
        return Err(TiffError::OutOfBounds(format!(
            "source raster length {} != {src_w}x{src_h} ({total})",
            src.len()
        )));
    }
    if src_orient == dst_orient || total == 0 {
        let (dw, dh) = if src_orient == dst_orient {
            (src_w, src_h)
        } else {
            let (vw, vh) = src_orient.visual_dims(src_w, src_h);
            if dst_orient.swaps_axes() {
                (vh, vw)
            } else {
                (vw, vh)
            }
        };
        let (mut dst, _) = alloc_abgr_buffer(total, None)?;
        dst.copy_from_slice(src);
        return Ok((dw, dh, dst));
    }

    let (vis_w, vis_h) = src_orient.visual_dims(src_w, src_h);
    let (dst_w, dst_h) = if dst_orient.swaps_axes() {
        (vis_h, vis_w)
    } else {
        (vis_w, vis_h)
    };
    let (mut dst, _) = alloc_abgr_buffer(total, None)?;
    for sy in 0..src_h {
        let row_off = sy * src_w;
        for sx in 0..src_w {
            let (vx, vy) = src_orient.to_visual(sx, sy, src_w, src_h);
            let (dx, dy) = dst_orient.from_visual(vx, vy, vis_w, vis_h);
            dst[dy * dst_w + dx] = src[row_off + sx];
        }
    }
    Ok((dst_w, dst_h, dst))
}

/// Image metadata describing a decoded TIFF directory for RGBA conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbaImageHeader {
    /// Image width in pixels (`256`).
    pub width: u32,
    /// Image length/height in pixels (`257`).
    pub height: u32,
    /// Bits per sample (`258`): `1, 2, 4, 8, 16, 32`.
    pub bits_per_sample: u16,
    /// Samples per pixel (`277`).
    pub samples_per_pixel: u16,
    /// Photometric interpretation (`262`).
    pub photometric: Photometric,
    /// Planar configuration (`284`): `Contig` or `Separate`.
    pub planar_config: PlanarConfig,
    /// Sample format (`339`): `Uint`, `Int`, `IeeeFp`.
    pub sample_format: SampleFormat,
    /// Bit fill order (`266`): `Msb2Lsb` or `Lsb2Msb`.
    pub fill_order: FillOrder,
    /// File byte order (`II` or `MM`) for multi-byte samples.
    pub byte_order: ByteOrder,
    /// Stored image orientation (`274`).
    pub orientation: Orientation,
    /// Extra samples metadata (`338`).
    pub extra_samples: Vec<ExtraSample>,
    /// Policy governing unspecified extra samples.
    pub alpha_policy: AlphaPolicy,
    /// `true` if image is organized as tiles (`TileWidth`/`TileLength`) rather than strips.
    pub is_tiled: bool,
    /// `RowsPerStrip` (`278`, ignored when `is_tiled == true`; `0` means `height`).
    pub rows_per_strip: u32,
    /// `TileWidth` (`322`, used when `is_tiled == true`).
    pub tile_width: u32,
    /// `TileLength` (`323`, used when `is_tiled == true`).
    pub tile_length: u32,
    /// Effective 3D tile depth (`TileDepth`, tag `32998`, `>= 1`).
    pub tile_depth: u32,
    /// Full 3D image depth (`ImageDepth`, tag `32997`, `>= 1`).
    pub image_depth: u32,
    /// Palette `ColorMap` (`320`, required when `photometric == Photometric::Palette`).
    pub color_map: Option<ColorMap>,
    /// `YCbCr` configuration (`529..=532`, used when `photometric == Photometric::YCbCr`).
    pub ycbcr: YCbCrConfig,
    /// Optional `WhitePoint` (`318`) chromaticity `[x, y]` for `CIELab`/`ICCLab`/`ITULab`.
    pub white_point: Option<[f32; 2]>,
    /// Optional custom `TiffDisplay` characterization for Lab/LogLuv -> RGB.
    pub display: Option<TiffDisplay>,
    /// Optional `ITULab` `Decode` range (`433`).
    pub itu_decode: Option<ItuLabDecode>,
    /// Explicit SIMD execution tier (passed to `tiff-simd`).
    pub simd_level: SimdLevel,
}

impl RgbaImageHeader {
    /// Creates a baseline `8`-bit `Contig` `TopLeft` `Rgb` striped header of size `width x height`.
    #[must_use]
    pub fn new_rgb(width: u32, height: u32, samples_per_pixel: u16) -> Self {
        Self {
            width,
            height,
            bits_per_sample: 8,
            samples_per_pixel,
            photometric: Photometric::Rgb,
            planar_config: PlanarConfig::Contig,
            sample_format: SampleFormat::Uint,
            fill_order: FillOrder::Msb2Lsb,
            byte_order: ByteOrder::native(),
            orientation: Orientation::TopLeft,
            extra_samples: Vec::new(),
            alpha_policy: AlphaPolicy::DefaultLibTiff,
            is_tiled: false,
            rows_per_strip: height.max(1),
            tile_width: 0,
            tile_length: 0,
            tile_depth: 1,
            image_depth: 1,
            color_map: None,
            ycbcr: YCbCrConfig::bt601_default(),
            white_point: None,
            display: None,
            itu_decode: None,
            simd_level: SimdLevel::detect(),
        }
    }
}

/// Abstract source providing decoded strip/tile byte buffers to the RGBA raster engine.
pub trait RasterSource {
    /// Returns the directory header describing sample encoding and geometry.
    fn header(&self) -> &RgbaImageHeader;

    /// Returns decoded sample bytes for strip `strip_idx`.
    fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>>;

    /// Returns decoded sample bytes for tile `tile_idx`.
    fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>>;

    /// Optional memory allocation budget tracker (`OpenOptions` limits).
    fn alloc_tracker(&self) -> Option<&AllocTracker> {
        None
    }

    /// Optional shared [`Arc<AllocTracker>`] enabling long-lived output reservations.
    fn alloc_tracker_arc(&self) -> Option<Arc<AllocTracker>> {
        None
    }

    /// TIFF `InkSet` (`332`) tag value for `Photometric::Separated` (`1 = CMYK`).
    fn ink_set(&self) -> u16 {
        1
    }

    /// Reads decoded sample bytes for strip `strip_idx` into caller-provided `buf`, returning byte count.
    fn read_decoded_strip_into(&mut self, strip_idx: u32, buf: &mut Vec<u8>) -> Result<usize> {
        *buf = self.read_decoded_strip(strip_idx)?;
        Ok(buf.len())
    }

    /// Reads decoded sample bytes for tile `tile_idx` into caller-provided `buf`, returning byte count.
    fn read_decoded_tile_into(&mut self, tile_idx: u32, buf: &mut Vec<u8>) -> Result<usize> {
        *buf = self.read_decoded_tile(tile_idx)?;
        Ok(buf.len())
    }

    /// Configures codec decode options for RGBA output (e.g., `JPEGCOLORMODE_RGB` / `SGILOGDATAFMT_8BIT`).
    fn prepare_for_rgba(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Sink receiving converted `ABGR` pixels for a decoded strip or tile block (analogous to
/// `TIFFRGBAImage`'s `put.contig` / `put.separate` callbacks).
pub trait PixelSink {
    /// Returns live heap bytes currently owned by the sink (for cumulative budget accounting).
    fn live_bytes(&self) -> u64 {
        0
    }

    /// Writes a `block_w x block_h` converted `ABGR` block at stored top-left coordinate `(x0, y0)`.
    fn put_block(
        &mut self,
        x0: usize,
        y0: usize,
        block_w: usize,
        block_h: usize,
        abgr_block: &[u32],
    ) -> Result<()>;
}

/// Custom raw-sample block hook analogous to `LibTIFF`'s `TIFFRGBAImage.put.contig` / `put.separate`.
pub trait RawPutHook {
    /// Converts and writes a decoded contiguous strip/tile block at `(x0, y0)` into `dst_raster`.
    #[allow(clippy::too_many_arguments)]
    fn put_contig(
        &mut self,
        header: &RgbaImageHeader,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stride_w: usize,
        src: &[u8],
        dst_raster: &mut [u32],
        dst_stride: usize,
    ) -> Result<()>;

    /// Converts and writes decoded separate sample planes for a strip/tile block at `(x0, y0)` into `dst_raster`.
    #[allow(clippy::too_many_arguments)]
    fn put_separate(
        &mut self,
        header: &RgbaImageHeader,
        x0: u32,
        y0: u32,
        w: u32,
        h: u32,
        stride_w: usize,
        planes: &[&[u8]],
        dst_raster: &mut [u32],
        dst_stride: usize,
    ) -> Result<()>;
}

/// Default [`PixelSink`] assembling a full image buffer of `width * height` `u32` `ABGR` pixels.
#[derive(Debug, Clone)]
pub struct AbgrBufferSink {
    width: usize,
    pixels: Vec<u32>,
}

impl AbgrBufferSink {
    /// Creates a zero-initialized sink for a `width x height` raster with checked allocation.
    pub fn try_new(width: usize, height: usize, tracker: Option<&AllocTracker>) -> Result<Self> {
        let total = checked_pixel_count(width, height, "AbgrBufferSink dimensions")?;
        let (pixels, _) = alloc_abgr_buffer(total, tracker)?;
        Ok(Self { width, pixels })
    }

    /// Consumes the sink and returns the raw `ABGR` pixel buffer.
    #[must_use]
    pub fn into_pixels(self) -> Vec<u32> {
        self.pixels
    }
}

impl PixelSink for AbgrBufferSink {
    fn live_bytes(&self) -> u64 {
        (self
            .pixels
            .capacity()
            .saturating_mul(core::mem::size_of::<u32>())) as u64
    }

    fn put_block(
        &mut self,
        x0: usize,
        y0: usize,
        block_w: usize,
        block_h: usize,
        abgr_block: &[u32],
    ) -> Result<()> {
        let x_end = x0
            .checked_add(block_w)
            .ok_or(TiffError::Overflow("put_block x_end"))?;
        let y_end = y0
            .checked_add(block_h)
            .ok_or(TiffError::Overflow("put_block y_end"))?;
        let src_total = block_w
            .checked_mul(block_h)
            .ok_or(TiffError::Overflow("put_block pixel count"))?;
        if x_end > self.width {
            return Err(TiffError::OutOfBounds(format!(
                "put_block x range [{x0}, {x_end}) exceeds sink width {}",
                self.width
            )));
        }
        let sink_h = self.pixels.len().checked_div(self.width).unwrap_or(0);
        if y_end > sink_h {
            return Err(TiffError::OutOfBounds(format!(
                "put_block y range [{y0}, {y_end}) exceeds sink height {sink_h}"
            )));
        }
        if abgr_block.len() < src_total {
            return Err(TiffError::OutOfBounds(format!(
                "put_block source length {} < {block_w}x{block_h} ({src_total})",
                abgr_block.len()
            )));
        }
        for row in 0..block_h {
            let dst_start = (y0 + row) * self.width + x0;
            let src_start = row * block_w;
            self.pixels[dst_start..dst_start + block_w]
                .copy_from_slice(&abgr_block[src_start..src_start + block_w]);
        }
        Ok(())
    }
}

/// Result of assembling an image into packed `ABGR` `u32` pixels (`TIFFReadRGBAImageOriented`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Packed `ABGR` `u32` pixels (`0xAA_BB_GG_RR` bit layout).
    pub pixels: Vec<u32>,
    /// Non-fatal palette warning emitted during setup (e.g., 8-bit scaled colormap).
    pub palette_warning: Option<PaletteWarning>,
    /// Errors recorded and tolerated when `stop_on_err == false`.
    pub read_errors: Vec<String>,
}

impl RgbaImage {
    /// Returns `[R, G, B, A]` bytes in row-major order.
    #[must_use]
    pub fn to_rgba_bytes(&self) -> Vec<u8> {
        abgr_to_rgba_bytes(&self.pixels)
    }
}

/// Stateful `TIFFRGBAImage` reader mirroring `TIFFRGBAImageBegin` / `TIFFRGBAImageGet` /
/// `TIFFRGBAImageEnd`, supporting `row_offset` / `col_offset`, `req_orientation`, and custom
/// [`RawPutHook`] callbacks.
pub struct RgbaImageReader {
    header: RgbaImageHeader,
    converter: RowConverter,
    /// Whether to abort immediately on strip/tile decode errors.
    pub stop_on_err: bool,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Stored image orientation.
    pub orientation: Orientation,
    /// Requested output orientation (defaults to [`Orientation::BotLeft`]).
    pub req_orientation: Orientation,
    /// Detected alpha interpretation, if any.
    pub alpha: Option<ExtraSample>,
    /// Vertical pixel offset into the destination raster (`TIFFRGBAImage.row_offset`).
    pub row_offset: i32,
    /// Horizontal pixel offset into the destination raster (`TIFFRGBAImage.col_offset`).
    pub col_offset: i32,
    /// Non-fatal palette warning emitted during setup.
    pub palette_warning: Option<PaletteWarning>,
    /// Errors recorded when `stop_on_err == false`.
    pub read_errors: Vec<String>,
}

impl RgbaImageReader {
    /// Initializes an [`RgbaImageReader`] from `header` and `ink_set` (`TIFFRGBAImageBegin`).
    pub fn begin(header: RgbaImageHeader, ink_set: u16, stop_on_err: bool) -> Result<Self> {
        let converter = RowConverter::prepare_with_ink_set(&header, ink_set)?;
        let palette_warning = converter.palette_warning();
        let alpha = converter.alpha_kind;
        let width = header.width;
        let height = header.height;
        let orientation = header.orientation;
        Ok(Self {
            header,
            converter,
            stop_on_err,
            width,
            height,
            orientation,
            req_orientation: Orientation::BotLeft,
            alpha,
            row_offset: 0,
            col_offset: 0,
            palette_warning,
            read_errors: Vec::new(),
        })
    }

    /// Initializes an [`RgbaImageReader`] from a [`RasterSource`] (`TIFFRGBAImageBegin`).
    pub fn begin_source<S: RasterSource + ?Sized>(source: &S, stop_on_err: bool) -> Result<Self> {
        Self::begin(source.header().clone(), source.ink_set(), stop_on_err)
    }

    /// Decodes and converts image pixels into caller-provided `w x h` `ABGR` `raster`
    /// (`TIFFRGBAImageGet`), honoring `req_orientation`, `row_offset`, and `col_offset`.
    pub fn get<S: RasterSource>(
        &mut self,
        source: &mut S,
        raster: &mut [u32],
        w: u32,
        h: u32,
    ) -> Result<()> {
        self.get_inner(source, raster, w, h, None)
    }

    /// Decodes and converts image pixels into caller-provided `w x h` `ABGR` `raster` using a
    /// custom raw-sample [`RawPutHook`] (`TIFFRGBAImage.put.contig` / `put.separate`).
    pub fn get_with_hook<S: RasterSource, H: RawPutHook>(
        &mut self,
        source: &mut S,
        raster: &mut [u32],
        w: u32,
        h: u32,
        hook: &mut H,
    ) -> Result<()> {
        self.get_inner(source, raster, w, h, Some(hook))
    }

    fn get_inner(
        &mut self,
        source: &mut dyn RasterSource,
        raster: &mut [u32],
        w: u32,
        h: u32,
        mut hook: Option<&mut dyn RawPutHook>,
    ) -> Result<()> {
        let dst_w = usize::try_from(w).map_err(|_| TiffError::Overflow("dst width"))?;
        let dst_h = usize::try_from(h).map_err(|_| TiffError::Overflow("dst height"))?;
        let dst_len = checked_pixel_count(dst_w, dst_h, "RgbaImageReader::get raster dimensions")?;
        if raster.len() < dst_len {
            return Err(TiffError::OutOfBounds(format!(
                "destination raster length {} < {w}x{h} ({dst_len})",
                raster.len()
            )));
        }
        self.read_errors.clear();
        if dst_len == 0 {
            return Ok(());
        }

        let pre_hdr = source.header().clone();
        source.prepare_for_rgba()?;
        let post_hdr = source.header();
        if post_hdr != &pre_hdr {
            if self.header == pre_hdr {
                self.header = post_hdr.clone();
            } else {
                self.header.photometric = post_hdr.photometric;
                self.header.bits_per_sample = post_hdr.bits_per_sample;
                self.header.sample_format = post_hdr.sample_format;
                self.header.ycbcr = post_hdr.ycbcr;
            }
            self.converter = RowConverter::prepare_with_ink_set(&self.header, source.ink_set())?;
            self.alpha = self.converter.alpha_kind;
            self.palette_warning = self.converter.palette_warning();
        }

        let (Ok(col_off), Ok(row_off)) = (
            usize::try_from(self.col_offset),
            usize::try_from(self.row_offset),
        ) else {
            return Err(TiffError::OutOfBounds(format!(
                "RgbaImageReader::get negative offset ({}, {})",
                self.col_offset, self.row_offset
            )));
        };

        let img_w = self.header.width as usize;
        let img_h = self.header.height as usize;
        if col_off >= img_w {
            return Err(TiffError::OutOfBounds(format!(
                "col offset {col_off} exceeds image width {img_w}"
            )));
        }
        if row_off >= img_h {
            return Err(TiffError::OutOfBounds(format!(
                "row offset {row_off} exceeds image height {img_h}"
            )));
        }

        if hook.is_none() && row_off == 0 && col_off == 0 && dst_w >= img_w && dst_h >= img_h {
            let (flip_x, flip_y) = oriented_flips(self.header.orientation, self.req_orientation);
            let dst_y_base = dst_h - img_h;
            let mut errs = drive_blocks_into_dst(
                source,
                &self.header,
                &self.converter,
                &mut raster[dst_y_base * dst_w..dst_len],
                dst_w,
                img_w,
                img_h,
                flip_x,
                flip_y,
                self.stop_on_err,
                false,
                false,
            )?;
            self.read_errors.append(&mut errs);
            return Ok(());
        }

        // General clipped / offset / hook path: decode full source image in top-down
        // unflipped coordinates, then slice `(col_offset, row_offset, cw, ch)` and orient
        // into `raster` anchored at `(0, dst_h - ch)`.
        let total_src = checked_pixel_count(img_w, img_h, "RgbaImageReader::get source raster")?;
        let tracker_arc = source.alloc_tracker_arc();
        let (mut src_pixels, src_owned) =
            alloc_abgr_buffer_owned(total_src, tracker_arc.as_ref(), source.alloc_tracker())?;
        let src_live_bytes = if src_owned.is_some() {
            0
        } else {
            (total_src as u64).saturating_mul(4)
        };
        if let Some(ref mut h_ref) = hook {
            let mut raw_buf = Vec::new();
            let mut plane_bufs: Vec<Vec<u8>> = Vec::new();
            let img_w_u32 = self.header.width;
            let img_h_u32 = self.header.height;
            let stop_on_err = self.stop_on_err;
            let mut errs = Vec::new();
            if self.header.is_tiled {
                let tw = self.header.tile_width;
                let th = self.header.tile_length;
                let tiles_x = img_w_u32.div_ceil(tw);
                let tiles_y = img_h_u32.div_ceil(th);
                let units_per_plane = tiles_per_plane_checked(&self.header)?;
                for ty in 0..tiles_y {
                    let y0 = ty * th;
                    let actual_h = th.min(img_h_u32 - y0);
                    for tx in 0..tiles_x {
                        let x0 = tx * tw;
                        let actual_w = tw.min(img_w_u32 - x0);
                        let tile_idx = ty * tiles_x + tx;
                        let res = run_hook_block(
                            source,
                            &self.header,
                            true,
                            tile_idx,
                            units_per_plane,
                            tw as usize,
                            x0,
                            y0,
                            actual_w,
                            actual_h,
                            src_live_bytes,
                            &mut raw_buf,
                            &mut plane_bufs,
                            *h_ref,
                            &mut src_pixels,
                            img_w,
                        );
                        if let Err(err) = res {
                            if stop_on_err {
                                return Err(err);
                            }
                            errs.push(err.to_string());
                        }
                    }
                }
            } else {
                let rps = effective_rows_per_strip(&self.header);
                let strips_per_plane = img_h_u32.div_ceil(rps);
                for strip in 0..strips_per_plane {
                    let y0 = strip * rps;
                    let actual_h = rps.min(img_h_u32 - y0);
                    let res = run_hook_block(
                        source,
                        &self.header,
                        false,
                        strip,
                        strips_per_plane,
                        img_w,
                        0,
                        y0,
                        img_w_u32,
                        actual_h,
                        src_live_bytes,
                        &mut raw_buf,
                        &mut plane_bufs,
                        *h_ref,
                        &mut src_pixels,
                        img_w,
                    );
                    if let Err(err) = res {
                        if stop_on_err {
                            return Err(err);
                        }
                        errs.push(err.to_string());
                    }
                }
            }
            self.read_errors.append(&mut errs);
        } else {
            let mut errs = drive_blocks_into_dst(
                source,
                &self.header,
                &self.converter,
                &mut src_pixels,
                img_w,
                img_w,
                img_h,
                false,
                false,
                self.stop_on_err,
                src_owned.is_some(),
                true,
            )?;
            self.read_errors.append(&mut errs);
        }

        let cw = dst_w.min(img_w - col_off);
        let ch = dst_h.min(img_h - row_off);
        let dst_y_base = dst_h - ch;
        let (flip_x, flip_y) = oriented_flips(self.header.orientation, self.req_orientation);
        for wy in 0..ch {
            let sy = row_off + wy;
            let dy = dst_y_base + if flip_y { ch - 1 - wy } else { wy };
            let src_row_off = sy * img_w + col_off;
            let dst_row_off = dy * dst_w;
            if flip_x {
                for wx in 0..cw {
                    raster[dst_row_off + (cw - 1 - wx)] = src_pixels[src_row_off + wx];
                }
            } else {
                raster[dst_row_off..dst_row_off + cw]
                    .copy_from_slice(&src_pixels[src_row_off..src_row_off + cw]);
            }
        }
        Ok(())
    }

    /// Releases resources associated with this reader (`TIFFRGBAImageEnd`).
    pub fn end(self) {}
}

/// Validates whether `header` can be converted by the RGBA raster engine (`TIFFRGBAImageOK`).
pub fn rgba_image_ok(header: &RgbaImageHeader) -> Result<()> {
    rgba_image_ok_with_ink_set(header, 1)
}

/// Validates whether `header` and `ink_set` can be converted by the RGBA raster engine (`TIFFRGBAImageOK`).
pub fn rgba_image_ok_with_ink_set(header: &RgbaImageHeader, ink_set: u16) -> Result<()> {
    RowConverter::prepare_with_ink_set(header, ink_set).map(|_| ())
}

/// Reads and converts the full image from `source` into packed `ABGR` `u32` oriented according
/// to `req_orientation` (`Orientation::BotLeft` matches C `TIFFReadRGBAImage`,
/// `Orientation::TopLeft` matches `TIFFReadRGBAImageOriented(..., ORIENTATION_TOPLEFT, ...)`).
pub fn read_rgba_image_oriented<S: RasterSource>(
    source: &mut S,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    read_rgba_image_oriented_dyn(source, req_orientation, stop_on_err)
}

fn read_rgba_image_oriented_dyn(
    source: &mut dyn RasterSource,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    source.prepare_for_rgba()?;
    let header = source.header().clone();
    let converter = RowConverter::prepare_with_ink_set(&header, source.ink_set())?;
    let w = header.width as usize;
    let h = header.height as usize;
    let total = checked_pixel_count(w, h, "read_rgba_image_oriented dimensions")?;
    let tracker_arc = source.alloc_tracker_arc();
    let (mut pixels, pixels_owned) =
        alloc_abgr_buffer_owned(total, tracker_arc.as_ref(), source.alloc_tracker())?;
    let (flip_x, flip_y) = oriented_flips(header.orientation, req_orientation);
    let read_errors = drive_blocks_into_dst(
        source,
        &header,
        &converter,
        &mut pixels,
        w,
        w,
        h,
        flip_x,
        flip_y,
        stop_on_err,
        pixels_owned.is_some(),
        true,
    )?;
    Ok(RgbaImage {
        width: header.width,
        height: header.height,
        pixels,
        palette_warning: converter.palette_warning(),
        read_errors,
    })
}

/// Reads and converts the full image from `source` into caller-supplied `dst` (`ABGR` `u32`)
/// oriented according to `req_orientation` without allocating an output `Vec<u32>`.
pub fn read_rgba_image_oriented_into<S: RasterSource>(
    source: &mut S,
    dst: &mut [u32],
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<(Option<PaletteWarning>, Vec<String>)> {
    read_rgba_image_oriented_into_dyn(source, dst, req_orientation, stop_on_err)
}

fn read_rgba_image_oriented_into_dyn(
    source: &mut dyn RasterSource,
    dst: &mut [u32],
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<(Option<PaletteWarning>, Vec<String>)> {
    source.prepare_for_rgba()?;
    let header = source.header().clone();
    let converter = RowConverter::prepare_with_ink_set(&header, source.ink_set())?;
    let w = header.width as usize;
    let h = header.height as usize;
    let total = checked_pixel_count(w, h, "read_rgba_image_oriented_into dimensions")?;
    if dst.len() < total {
        return Err(TiffError::OutOfBounds(format!(
            "destination RGBA buffer length {} < {w}x{h} ({total})",
            dst.len()
        )));
    }
    let (flip_x, flip_y) = oriented_flips(header.orientation, req_orientation);
    let read_errors = drive_blocks_into_dst(
        source,
        &header,
        &converter,
        &mut dst[..total],
        w,
        w,
        h,
        flip_x,
        flip_y,
        stop_on_err,
        false,
        false,
    )?;
    Ok((converter.palette_warning(), read_errors))
}

/// Streams converted `ABGR` strip/tile blocks from `source` directly into `sink` (without
/// orientation re-mapping), returning `(palette_warning, read_errors)`.
pub fn read_rgba_image_with_sink<S: RasterSource, K: PixelSink>(
    source: &mut S,
    sink: &mut K,
    stop_on_err: bool,
) -> Result<(Option<PaletteWarning>, Vec<String>)> {
    read_rgba_image_with_sink_dyn(source, sink, stop_on_err)
}

fn read_rgba_image_with_sink_dyn(
    source: &mut dyn RasterSource,
    sink: &mut dyn PixelSink,
    stop_on_err: bool,
) -> Result<(Option<PaletteWarning>, Vec<String>)> {
    source.prepare_for_rgba()?;
    let header = source.header().clone();
    let converter = RowConverter::prepare_with_ink_set(&header, source.ink_set())?;
    let read_errors = drive_sink_blocks(source, &header, &converter, sink, stop_on_err)?;
    Ok((converter.palette_warning(), read_errors))
}

fn clear_block_pixels(
    dst: &mut [u32],
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    actual_w: usize,
    actual_h: usize,
    flip_y: bool,
) {
    let y_start = if flip_y {
        dst_y0 + 1 - actual_h
    } else {
        dst_y0
    };
    for y in y_start..y_start + actual_h {
        let off = y * dst_stride + dst_x0;
        dst[off..off + actual_w].fill(0);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::fn_params_excessive_bools
)]
fn drive_blocks_into_dst(
    source: &mut dyn RasterSource,
    header: &RgbaImageHeader,
    converter: &RowConverter,
    dst: &mut [u32],
    dst_stride: usize,
    total_w: usize,
    total_h: usize,
    flip_x: bool,
    flip_y: bool,
    stop_on_err: bool,
    dst_already_reserved: bool,
    dst_is_zeroed: bool,
) -> Result<Vec<String>> {
    let mut read_errors = Vec::new();
    let mut raw_buf = Vec::new();
    let mut plane_bufs: Vec<Vec<u8>> = Vec::new();
    let tracker_arc = source.alloc_tracker_arc();
    let mut sep_scratch = SeparateRowScratch::with_tracker(tracker_arc.clone());
    let dst_live_bytes = (dst.len() as u64).saturating_mul(4);
    let dst_owned = if dst_already_reserved {
        None
    } else {
        tracker_arc
            .as_ref()
            .map(|arc| arc.try_alloc_owned(dst_live_bytes))
            .transpose()?
    };
    let base_live = if dst_already_reserved || dst_owned.is_some() {
        [0u64, 0u64]
    } else {
        [dst_live_bytes, 0u64]
    };
    let mut plane_res = tracker_arc.map(SeparatePlaneReservations::new);

    if header.is_tiled {
        let tw = header.tile_width as usize;
        let th = header.tile_length as usize;
        let tiles_x = total_w.div_ceil(tw);
        let tiles_y = total_h.div_ceil(th);
        let tiles_per_plane = tiles_per_plane_checked(header)?;
        let est_unit = estimate_unit_bytes(header, tw, th);

        for ty in 0..tiles_y {
            let y0 = ty * th;
            let actual_h = th.min(total_h - y0);
            let dst_y0 = if flip_y { total_h - 1 - y0 } else { y0 };
            for tx in 0..tiles_x {
                let x0 = tx * tw;
                let actual_w = tw.min(total_w - x0);
                let dst_x0 = if flip_x { total_w - x0 - actual_w } else { x0 };
                let tile_in_plane = (ty * tiles_x + tx) as u32;
                let res = read_and_convert_block_into(
                    source,
                    converter,
                    header,
                    true,
                    tile_in_plane,
                    tiles_per_plane,
                    tw,
                    actual_w,
                    actual_h,
                    est_unit,
                    base_live,
                    dst,
                    dst_x0,
                    dst_y0,
                    dst_stride,
                    flip_x,
                    flip_y,
                    &mut raw_buf,
                    &mut plane_bufs,
                    plane_res.as_mut(),
                    &mut sep_scratch,
                );
                if let Err(err) = res {
                    if stop_on_err {
                        return Err(err);
                    }
                    if !dst_is_zeroed {
                        clear_block_pixels(
                            dst, dst_stride, dst_x0, dst_y0, actual_w, actual_h, flip_y,
                        );
                    }
                    read_errors.push(err.to_string());
                }
            }
        }
    } else {
        let rps_raw = effective_rows_per_strip(header);
        let rps = rps_raw as usize;
        let strips_per_plane = header.height.div_ceil(rps_raw);
        let full_est_unit = estimate_unit_bytes(header, total_w, rps.min(total_h));

        for strip in 0..strips_per_plane {
            let y0 = (strip as usize) * rps;
            let actual_h = rps.min(total_h - y0);
            let dst_y0 = if flip_y { total_h - 1 - y0 } else { y0 };
            let est_unit = if actual_h == rps || strips_per_plane == 1 {
                full_est_unit
            } else {
                estimate_unit_bytes(header, total_w, actual_h)
            };
            let res = read_and_convert_block_into(
                source,
                converter,
                header,
                false,
                strip,
                strips_per_plane,
                total_w,
                total_w,
                actual_h,
                est_unit,
                base_live,
                dst,
                0,
                dst_y0,
                dst_stride,
                flip_x,
                flip_y,
                &mut raw_buf,
                &mut plane_bufs,
                plane_res.as_mut(),
                &mut sep_scratch,
            );
            if let Err(err) = res {
                if stop_on_err {
                    return Err(err);
                }
                if !dst_is_zeroed {
                    clear_block_pixels(dst, dst_stride, 0, dst_y0, total_w, actual_h, flip_y);
                }
                read_errors.push(err.to_string());
            }
        }
    }
    Ok(read_errors)
}

#[allow(clippy::cast_possible_truncation)]
fn drive_sink_blocks(
    source: &mut dyn RasterSource,
    header: &RgbaImageHeader,
    converter: &RowConverter,
    sink: &mut dyn PixelSink,
    stop_on_err: bool,
) -> Result<Vec<String>> {
    let mut read_errors = Vec::new();
    let img_w = header.width as usize;
    let img_h = header.height as usize;
    let mut raw_buf = Vec::new();
    let mut plane_bufs: Vec<Vec<u8>> = Vec::new();

    let (max_bw, max_bh) = if header.is_tiled {
        (
            (header.tile_width as usize).min(img_w),
            (header.tile_length as usize).min(img_h),
        )
    } else {
        let rps = effective_rows_per_strip(header) as usize;
        (img_w, rps.min(img_h))
    };
    let block_cap = checked_pixel_count(max_bw, max_bh, "PixelSink block buffer dimensions")?;
    let block_live_bytes = (block_cap as u64).saturating_mul(4);
    let tracker_arc = source.alloc_tracker_arc();
    let mut sep_scratch = SeparateRowScratch::with_tracker(tracker_arc.clone());
    let mut sink_owned = tracker_arc
        .as_ref()
        .map(|arc| arc.try_alloc_owned(sink.live_bytes()))
        .transpose()?;
    if sink_owned.is_none() {
        check_rgba_budget(
            source.alloc_tracker(),
            &[sink.live_bytes(), block_live_bytes],
        )?;
    }
    let (mut block_buf, block_owned) =
        alloc_abgr_buffer_owned(block_cap, tracker_arc.as_ref(), source.alloc_tracker())?;
    let mut base_live = if block_owned.is_some() {
        [0u64, 0u64]
    } else {
        [sink.live_bytes(), block_live_bytes]
    };
    let mut plane_res = tracker_arc.map(SeparatePlaneReservations::new);

    if header.is_tiled {
        let tw = header.tile_width as usize;
        let th = header.tile_length as usize;
        let tiles_x = img_w.div_ceil(tw);
        let tiles_y = img_h.div_ceil(th);
        let tiles_per_plane = tiles_per_plane_checked(header)?;
        let est_unit = estimate_unit_bytes(header, tw, th);

        for ty in 0..tiles_y {
            let y0 = ty * th;
            let actual_h = th.min(img_h - y0);
            for tx in 0..tiles_x {
                let x0 = tx * tw;
                let actual_w = tw.min(img_w - x0);
                let tile_in_plane = (ty * tiles_x + tx) as u32;
                let n = actual_w * actual_h;
                let res = read_and_convert_block_into(
                    source,
                    converter,
                    header,
                    true,
                    tile_in_plane,
                    tiles_per_plane,
                    tw,
                    actual_w,
                    actual_h,
                    est_unit,
                    base_live,
                    &mut block_buf[..n],
                    0,
                    0,
                    actual_w,
                    false,
                    false,
                    &mut raw_buf,
                    &mut plane_bufs,
                    plane_res.as_mut(),
                    &mut sep_scratch,
                );
                match res {
                    Ok(()) => {
                        sink.put_block(x0, y0, actual_w, actual_h, &block_buf[..n])?;
                        if let Some(res) = sink_owned.as_mut() {
                            res.resize(sink.live_bytes())?;
                        } else {
                            base_live[0] = sink.live_bytes();
                        }
                    }
                    Err(err) => {
                        if stop_on_err {
                            return Err(err);
                        }
                        read_errors.push(err.to_string());
                    }
                }
            }
        }
    } else {
        let rps_raw = effective_rows_per_strip(header);
        let rps = rps_raw as usize;
        let strips_per_plane = header.height.div_ceil(rps_raw);
        let full_est_unit = estimate_unit_bytes(header, img_w, rps.min(img_h));

        for strip in 0..strips_per_plane {
            let y0 = (strip as usize) * rps;
            let actual_h = rps.min(img_h - y0);
            let n = img_w * actual_h;
            let est_unit = if actual_h == rps || strips_per_plane == 1 {
                full_est_unit
            } else {
                estimate_unit_bytes(header, img_w, actual_h)
            };
            let res = read_and_convert_block_into(
                source,
                converter,
                header,
                false,
                strip,
                strips_per_plane,
                img_w,
                img_w,
                actual_h,
                est_unit,
                base_live,
                &mut block_buf[..n],
                0,
                0,
                img_w,
                false,
                false,
                &mut raw_buf,
                &mut plane_bufs,
                plane_res.as_mut(),
                &mut sep_scratch,
            );
            match res {
                Ok(()) => {
                    sink.put_block(0, y0, img_w, actual_h, &block_buf[..n])?;
                    if let Some(res) = sink_owned.as_mut() {
                        res.resize(sink.live_bytes())?;
                    } else {
                        base_live[0] = sink.live_bytes();
                    }
                }
                Err(err) => {
                    if stop_on_err {
                        return Err(err);
                    }
                    read_errors.push(err.to_string());
                }
            }
        }
    }

    Ok(read_errors)
}

const fn effective_rows_per_strip(header: &RgbaImageHeader) -> u32 {
    if header.rows_per_strip == 0 || header.rows_per_strip > header.height {
        header.height
    } else {
        header.rows_per_strip
    }
}

fn tiles_per_plane_checked(header: &RgbaImageHeader) -> Result<u32> {
    let tiles_x = header.width.div_ceil(header.tile_width);
    let tiles_y = header.height.div_ceil(header.tile_length);
    let tiles_z = header.image_depth.max(1).div_ceil(header.tile_depth.max(1));
    tiles_x
        .checked_mul(tiles_y)
        .and_then(|v| v.checked_mul(tiles_z))
        .ok_or(TiffError::Overflow("tiles_per_plane"))
}

fn sep_scratch_needed_bytes(converter: &RowConverter, width: usize) -> u64 {
    if converter.bits_per_sample == 8 {
        return 0;
    }
    match converter.photometric {
        Photometric::MinIsWhite | Photometric::MinIsBlack => {
            let planes = if converter.alpha_kind.is_some() {
                2u64
            } else {
                1u64
            };
            (width as u64).saturating_mul(planes)
        }
        Photometric::Rgb => {
            let planes = if converter.alpha_kind.is_some() {
                4u64
            } else {
                3u64
            };
            (width as u64).saturating_mul(planes)
        }
        Photometric::Separated => (width as u64).saturating_mul(4),
        Photometric::CieLab | Photometric::IccLab | Photometric::ItuLab => {
            (width as u64).saturating_mul(6)
        }
        _ => 0,
    }
}

fn finish_plane_read_budget(
    plane_res: Option<&mut SeparatePlaneReservations>,
    plane_idx: usize,
    cap: u64,
    read_res: Result<usize>,
) -> Result<usize> {
    if let Some(res) = plane_res {
        let reserve_res = res.reserve_plane(plane_idx, cap);
        let n = read_res?;
        reserve_res?;
        Ok(n)
    } else {
        read_res
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hook_block(
    source: &mut dyn RasterSource,
    header: &RgbaImageHeader,
    is_tile: bool,
    idx_in_plane: u32,
    units_per_plane: u32,
    stride_w: usize,
    x0: u32,
    y0: u32,
    actual_w: u32,
    actual_h: u32,
    base_live_bytes: u64,
    raw_buf: &mut Vec<u8>,
    plane_bufs: &mut Vec<Vec<u8>>,
    hook: &mut dyn RawPutHook,
    dst_raster: &mut [u32],
    dst_stride: usize,
) -> Result<()> {
    let unit_rows = if is_tile {
        header.tile_length as usize
    } else {
        actual_h as usize
    };
    let est_unit = estimate_unit_bytes(header, stride_w, unit_rows);
    let tracker = source.alloc_tracker();
    match header.planar_config {
        PlanarConfig::Contig => {
            check_rgba_budget(
                tracker,
                &[base_live_bytes, (raw_buf.capacity() as u64).max(est_unit)],
            )?;
            let n = if is_tile {
                source.read_decoded_tile_into(idx_in_plane, raw_buf)?
            } else {
                source.read_decoded_strip_into(idx_in_plane, raw_buf)?
            };
            check_rgba_budget(
                source.alloc_tracker(),
                &[base_live_bytes, raw_buf.capacity() as u64],
            )?;
            hook.put_contig(
                header,
                x0,
                y0,
                actual_w,
                actual_h,
                stride_w,
                &raw_buf[..n],
                dst_raster,
                dst_stride,
            )
        }
        PlanarConfig::Separate => {
            let spp = usize::from(header.samples_per_pixel);
            let pb_meta_bytes = (plane_bufs.capacity().max(spp) as u64)
                .saturating_mul(core::mem::size_of::<Vec<u8>>() as u64);
            let lens_bytes = (spp as u64).saturating_mul(core::mem::size_of::<usize>() as u64);
            let slices_bytes = (spp as u64).saturating_mul(core::mem::size_of::<&[u8]>() as u64);
            let tracker_arc = source.alloc_tracker_arc();
            let extra_res_bytes = if tracker_arc.is_some() && spp > 4 {
                ((spp - 4) as u64)
                    .saturating_mul(core::mem::size_of::<OwnedAllocReservation>() as u64)
            } else {
                0
            };
            let existing_len = plane_bufs.len().min(spp);
            check_separate_planes_budget(
                source.alloc_tracker(),
                &[
                    base_live_bytes,
                    pb_meta_bytes,
                    lens_bytes,
                    slices_bytes,
                    extra_res_bytes,
                    if existing_len == 0 { est_unit } else { 0 },
                ],
                &plane_bufs[..existing_len],
                (existing_len > 0).then_some(0),
                est_unit,
            )?;

            if plane_bufs.len() < spp {
                let add = spp - plane_bufs.len();
                try_reserve_exact_rgba(plane_bufs, add, pb_meta_bytes)?;
                plane_bufs.resize_with(spp, Vec::new);
            }
            let mut lens = Vec::new();
            try_reserve_exact_rgba(&mut lens, spp, lens_bytes)?;

            let _pb_meta_owned = tracker_arc
                .as_ref()
                .map(|arc| arc.try_alloc_owned(pb_meta_bytes))
                .transpose()?;
            let _lens_owned = tracker_arc
                .as_ref()
                .map(|arc| arc.try_alloc_owned(lens_bytes))
                .transpose()?;
            let mut plane_res = tracker_arc
                .as_ref()
                .map(|arc| SeparatePlaneReservations::new(Arc::clone(arc)));
            if let Some(res) = plane_res.as_mut() {
                res.ensure_len(spp)?;
                for (i, pb) in plane_bufs[..spp].iter().enumerate() {
                    let cap = pb.capacity() as u64;
                    if cap > 0 {
                        res.reserve_plane(i, cap)?;
                    }
                }
            }

            for p in 0..header.samples_per_pixel {
                let p_idx = usize::from(p);
                if let Some(res) = plane_res.as_mut() {
                    res.release_plane(p_idx);
                    check_rgba_budget(
                        source.alloc_tracker(),
                        &[
                            slices_bytes,
                            (plane_bufs[p_idx].capacity() as u64).max(est_unit),
                        ],
                    )?;
                } else {
                    check_separate_planes_budget(
                        source.alloc_tracker(),
                        &[base_live_bytes, pb_meta_bytes, lens_bytes, slices_bytes],
                        &plane_bufs[..spp],
                        Some(p_idx),
                        est_unit,
                    )?;
                }
                let unit_idx = u32::from(p)
                    .checked_mul(units_per_plane)
                    .and_then(|base| base.checked_add(idx_in_plane))
                    .ok_or(TiffError::Overflow("separate strile unit index"))?;
                let pb = &mut plane_bufs[p_idx];
                let read_res = if is_tile {
                    source.read_decoded_tile_into(unit_idx, pb)
                } else {
                    source.read_decoded_strip_into(unit_idx, pb)
                };
                let n = finish_plane_read_budget(
                    plane_res.as_mut(),
                    p_idx,
                    pb.capacity() as u64,
                    read_res,
                )?;
                lens.push(n);
            }
            if plane_res.is_none() {
                check_separate_planes_budget(
                    source.alloc_tracker(),
                    &[base_live_bytes, pb_meta_bytes, lens_bytes, slices_bytes],
                    &plane_bufs[..spp],
                    None,
                    0,
                )?;
            } else {
                check_rgba_budget(source.alloc_tracker(), &[slices_bytes])?;
            }
            let _slices_owned = tracker_arc
                .as_ref()
                .map(|arc| arc.try_alloc_owned(slices_bytes))
                .transpose()?;
            let mut plane_slices: Vec<&[u8]> = Vec::new();
            try_reserve_exact_rgba(&mut plane_slices, spp, slices_bytes)?;
            for (v, &n) in plane_bufs[..spp].iter().zip(&lens) {
                plane_slices.push(&v[..n]);
            }
            hook.put_separate(
                header,
                x0,
                y0,
                actual_w,
                actual_h,
                stride_w,
                &plane_slices,
                dst_raster,
                dst_stride,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_and_convert_block_into(
    source: &mut dyn RasterSource,
    converter: &RowConverter,
    header: &RgbaImageHeader,
    is_tile: bool,
    idx_in_plane: u32,
    units_per_plane: u32,
    stride_w: usize,
    actual_w: usize,
    actual_h: usize,
    est_unit: u64,
    base_live: [u64; 2],
    dst: &mut [u32],
    x0: usize,
    y0: usize,
    dst_stride: usize,
    flip_x: bool,
    flip_y: bool,
    raw_buf: &mut Vec<u8>,
    plane_bufs: &mut Vec<Vec<u8>>,
    mut plane_res: Option<&mut SeparatePlaneReservations>,
    sep_scratch: &mut SeparateRowScratch,
) -> Result<()> {
    match header.planar_config {
        PlanarConfig::Contig => {
            check_rgba_budget(
                source.alloc_tracker(),
                &[
                    base_live[0],
                    base_live[1],
                    (raw_buf.capacity() as u64).max(est_unit),
                ],
            )?;
            let n = if is_tile {
                source.read_decoded_tile_into(idx_in_plane, raw_buf)?
            } else {
                source.read_decoded_strip_into(idx_in_plane, raw_buf)?
            };
            check_rgba_budget(
                source.alloc_tracker(),
                &[base_live[0], base_live[1], raw_buf.capacity() as u64],
            )?;
            converter.convert_contig_block_into(
                &raw_buf[..n],
                stride_w,
                actual_w,
                actual_h,
                dst,
                x0,
                y0,
                dst_stride,
                flip_x,
                flip_y,
            )
        }
        PlanarConfig::Separate => {
            let spp = usize::from(header.samples_per_pixel);
            let n_needed = converter.needed_planes().min(spp);
            if plane_bufs.len() < n_needed {
                let pb_bytes =
                    (n_needed as u64).saturating_mul(core::mem::size_of::<Vec<u8>>() as u64);
                let add = n_needed - plane_bufs.len();
                try_reserve_exact_rgba(plane_bufs, add, pb_bytes)?;
                plane_bufs.resize_with(n_needed, Vec::new);
            }
            if let Some(res) = plane_res.as_deref_mut() {
                res.ensure_len(n_needed)?;
            }
            let mut lens = [0usize; 4];
            let mut extra_lens = Vec::new();
            if n_needed > lens.len() {
                let extra_count = n_needed - lens.len();
                let req = (extra_count as u64).saturating_mul(core::mem::size_of::<usize>() as u64);
                check_rgba_budget(source.alloc_tracker(), &[base_live[0], base_live[1], req])?;
                try_reserve_exact_rgba(&mut extra_lens, extra_count, req)?;
            }
            for p in 0..n_needed {
                if let Some(res) = plane_res.as_deref_mut() {
                    res.release_plane(p);
                    check_rgba_budget(
                        source.alloc_tracker(),
                        &[(plane_bufs[p].capacity() as u64).max(est_unit)],
                    )?;
                } else {
                    check_separate_planes_budget(
                        source.alloc_tracker(),
                        &base_live,
                        &plane_bufs[..n_needed],
                        Some(p),
                        est_unit,
                    )?;
                }
                let unit_idx = u32::try_from(p)
                    .ok()
                    .and_then(|pu| pu.checked_mul(units_per_plane))
                    .and_then(|base| base.checked_add(idx_in_plane))
                    .ok_or(TiffError::Overflow("separate strile unit index"))?;
                let pb = &mut plane_bufs[p];
                let read_res = if is_tile {
                    source.read_decoded_tile_into(unit_idx, pb)
                } else {
                    source.read_decoded_strip_into(unit_idx, pb)
                };
                let n = finish_plane_read_budget(
                    plane_res.as_deref_mut(),
                    p,
                    pb.capacity() as u64,
                    read_res,
                )?;
                if p < lens.len() {
                    lens[p] = n;
                } else {
                    extra_lens.push(n);
                }
            }
            if plane_res.is_none() {
                check_separate_planes_budget(
                    source.alloc_tracker(),
                    &base_live,
                    &plane_bufs[..n_needed],
                    None,
                    0,
                )?;
            }
            if sep_scratch.tracker.is_none() {
                let sep_bytes = sep_scratch_needed_bytes(converter, actual_w);
                if sep_bytes > 0 {
                    check_separate_planes_budget(
                        source.alloc_tracker(),
                        &[base_live[0], base_live[1], sep_bytes],
                        &plane_bufs[..n_needed],
                        None,
                        0,
                    )?;
                }
            }
            if n_needed <= 4 {
                let mut stack_slices: [&[u8]; 4] = [&[]; 4];
                for (i, v) in plane_bufs[..n_needed].iter().enumerate() {
                    stack_slices[i] = &v[..lens[i]];
                }
                converter.convert_separate_block_into(
                    &stack_slices[..n_needed],
                    stride_w,
                    actual_w,
                    actual_h,
                    dst,
                    x0,
                    y0,
                    dst_stride,
                    flip_x,
                    flip_y,
                    sep_scratch,
                )
            } else {
                let slices_bytes =
                    (n_needed as u64).saturating_mul(core::mem::size_of::<&[u8]>() as u64);
                check_rgba_budget(
                    source.alloc_tracker(),
                    &[base_live[0], base_live[1], slices_bytes],
                )?;
                let mut plane_slices: Vec<&[u8]> = Vec::new();
                try_reserve_exact_rgba(&mut plane_slices, n_needed, slices_bytes)?;
                for (i, v) in plane_bufs[..n_needed].iter().enumerate() {
                    let n = if i < lens.len() {
                        lens[i]
                    } else {
                        extra_lens[i - lens.len()]
                    };
                    plane_slices.push(&v[..n]);
                }
                converter.convert_separate_block_into(
                    &plane_slices,
                    stride_w,
                    actual_w,
                    actual_h,
                    dst,
                    x0,
                    y0,
                    dst_stride,
                    flip_x,
                    flip_y,
                    sep_scratch,
                )
            }
        }
    }
}

/// Reads and converts a single strip starting at `row` (`TIFFReadRGBAStripExt`), returning an
/// [`RgbaImage`] sized `width x rows_in_strip` oriented per `req_orientation`.
pub fn read_rgba_strip<S: RasterSource>(
    source: &mut S,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    read_rgba_strip_dyn(source, row, req_orientation, stop_on_err)
}

fn read_rgba_strip_dyn(
    source: &mut dyn RasterSource,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    source.prepare_for_rgba()?;
    let header = source.header().clone();
    let converter = RowConverter::prepare_with_ink_set(&header, source.ink_set())?;
    if header.is_tiled {
        return Err(TiffError::InvalidParameter(String::from(
            "read_rgba_strip invoked on tiled image",
        )));
    }
    if row >= header.height {
        return Err(TiffError::OutOfBounds(format!(
            "strip row {row} >= height {}",
            header.height
        )));
    }
    let rps_raw = effective_rows_per_strip(&header);
    if !row.is_multiple_of(rps_raw) {
        return Err(TiffError::InvalidParameter(format!(
            "strip row {row} is not at strip start (rows_per_strip={rps_raw})"
        )));
    }
    let strip_idx = row / rps_raw;
    let actual_h = (header.height - row).min(rps_raw);
    let strips_per_plane = header.height.div_ceil(rps_raw);
    finish_single_unit(
        source,
        &header,
        &converter,
        false,
        strip_idx,
        strips_per_plane,
        header.width as usize,
        header.width,
        actual_h,
        header.width,
        actual_h,
        req_orientation,
        stop_on_err,
    )
}

/// Reads and converts a single tile with top-left origin `(col, row)` (`TIFFReadRGBATileExt`),
/// returning a full `tile_width x tile_length` zero-padded [`RgbaImage`] oriented per
/// `req_orientation` matching `LibTIFF` `TIFFReadRGBATile`.
pub fn read_rgba_tile<S: RasterSource>(
    source: &mut S,
    col: u32,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    read_rgba_tile_impl(source, col, row, req_orientation, stop_on_err, true)
}

/// Reads and converts a single tile with top-left origin `(col, row)`, returning an edge-clipped
/// [`RgbaImage`] sized `actual_w x actual_h` oriented per `req_orientation`.
pub fn read_rgba_tile_clipped<S: RasterSource>(
    source: &mut S,
    col: u32,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    read_rgba_tile_impl(source, col, row, req_orientation, stop_on_err, false)
}

/// Reads and converts a single tile with top-left origin `(col, row)`, returning a full
/// `tile_width x tile_length` zero-padded [`RgbaImage`] matching `LibTIFF` `TIFFReadRGBATile`.
pub fn read_rgba_tile_padded<S: RasterSource>(
    source: &mut S,
    col: u32,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    read_rgba_tile_impl(source, col, row, req_orientation, stop_on_err, true)
}

fn read_rgba_tile_impl(
    source: &mut dyn RasterSource,
    col: u32,
    row: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
    padded: bool,
) -> Result<RgbaImage> {
    source.prepare_for_rgba()?;
    let header = source.header().clone();
    let converter = RowConverter::prepare_with_ink_set(&header, source.ink_set())?;
    if !header.is_tiled {
        return Err(TiffError::InvalidParameter(String::from(
            "read_rgba_tile invoked on striped image",
        )));
    }
    if col >= header.width || row >= header.height {
        return Err(TiffError::OutOfBounds(format!(
            "tile coord ({col}, {row}) out of bounds ({}x{})",
            header.width, header.height
        )));
    }
    if !col.is_multiple_of(header.tile_width) || !row.is_multiple_of(header.tile_length) {
        return Err(TiffError::InvalidParameter(format!(
            "tile coord ({col}, {row}) is not a top-left tile origin ({}x{})",
            header.tile_width, header.tile_length
        )));
    }
    let tx = col / header.tile_width;
    let ty = row / header.tile_length;
    let tiles_x = header.width.div_ceil(header.tile_width);
    let tiles_per_plane = tiles_per_plane_checked(&header)?;
    let tile_idx = ty * tiles_x + tx;
    let actual_w = (header.width - col).min(header.tile_width);
    let actual_h = (header.height - row).min(header.tile_length);
    let (out_w, out_h) = if padded {
        (header.tile_width, header.tile_length)
    } else {
        (actual_w, actual_h)
    };
    finish_single_unit(
        source,
        &header,
        &converter,
        true,
        tile_idx,
        tiles_per_plane,
        header.tile_width as usize,
        actual_w,
        actual_h,
        out_w,
        out_h,
        req_orientation,
        stop_on_err,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_single_unit(
    source: &mut dyn RasterSource,
    header: &RgbaImageHeader,
    converter: &RowConverter,
    is_tile: bool,
    unit_idx: u32,
    units_per_plane: u32,
    stride_w: usize,
    actual_w_u32: u32,
    actual_h_u32: u32,
    out_w_u32: u32,
    out_h_u32: u32,
    req_orientation: Orientation,
    stop_on_err: bool,
) -> Result<RgbaImage> {
    let actual_w = actual_w_u32 as usize;
    let actual_h = actual_h_u32 as usize;
    let out_w = out_w_u32 as usize;
    let out_h = out_h_u32 as usize;
    let total = checked_pixel_count(out_w, out_h, "single-unit RGBA buffer dimensions")?;
    let tracker_arc = source.alloc_tracker_arc();
    let (mut pixels, pixels_owned) =
        alloc_abgr_buffer_owned(total, tracker_arc.as_ref(), source.alloc_tracker())?;
    let base_live = if pixels_owned.is_some() {
        [0u64, 0u64]
    } else {
        [(total as u64).saturating_mul(4), 0u64]
    };
    let (flip_x, flip_y) = oriented_flips(header.orientation, req_orientation);
    let req_bottom = matches!(
        req_orientation,
        Orientation::BotLeft | Orientation::BotRight | Orientation::LeftBot | Orientation::RightBot
    );
    let dst_y0 = match (req_bottom, flip_y) {
        (true, true) => out_h.saturating_sub(1),
        (true, false) => out_h.saturating_sub(actual_h),
        (false, true) => actual_h.saturating_sub(1),
        (false, false) => 0,
    };
    let dst_x0 = 0;

    let mut raw_buf = Vec::new();
    let mut plane_bufs = Vec::new();
    let mut sep_scratch = SeparateRowScratch::with_tracker(tracker_arc.clone());
    let mut plane_res = tracker_arc.map(SeparatePlaneReservations::new);
    let mut read_errors = Vec::new();
    let unit_rows = if is_tile {
        header.tile_length as usize
    } else {
        actual_h
    };
    let est_unit = estimate_unit_bytes(header, stride_w, unit_rows);
    if let Err(err) = read_and_convert_block_into(
        source,
        converter,
        header,
        is_tile,
        unit_idx,
        units_per_plane,
        stride_w,
        actual_w,
        actual_h,
        est_unit,
        base_live,
        &mut pixels,
        dst_x0,
        dst_y0,
        out_w,
        flip_x,
        flip_y,
        &mut raw_buf,
        &mut plane_bufs,
        plane_res.as_mut(),
        &mut sep_scratch,
    ) {
        if stop_on_err {
            return Err(err);
        }
        read_errors.push(err.to_string());
        pixels.fill(0);
    }

    Ok(RgbaImage {
        width: out_w_u32,
        height: out_h_u32,
        pixels,
        palette_warning: converter.palette_warning(),
        read_errors,
    })
}

#[derive(Default)]
struct SeparateRowScratch {
    c0: Vec<u8>,
    c1: Vec<u8>,
    c2: Vec<u8>,
    c3: Vec<u8>,
    u0: Vec<u16>,
    u1: Vec<u16>,
    u2: Vec<u16>,
    res_c: [Option<OwnedAllocReservation>; 4],
    res_u: [Option<OwnedAllocReservation>; 3],
    tracker: Option<Arc<AllocTracker>>,
}

impl SeparateRowScratch {
    fn with_tracker(tracker: Option<Arc<AllocTracker>>) -> Self {
        Self {
            tracker,
            ..Self::default()
        }
    }
}

fn compute_scratch_bytes(width: usize, elem_bytes: u64) -> Result<u64> {
    u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(elem_bytes))
        .ok_or(TiffError::Overflow("SeparateRowScratch buffer size"))
}

fn prepare_separate_scratch_reservation(
    res_slot: &mut Option<OwnedAllocReservation>,
    tracker: Option<&Arc<AllocTracker>>,
    needed_bytes: u64,
) -> Result<()> {
    if let Some(arc) = tracker {
        if let Some(res) = res_slot.as_mut() {
            res.resize(needed_bytes)?;
        } else if needed_bytes > 0 {
            *res_slot = Some(arc.try_alloc_owned(needed_bytes)?);
        }
    }
    Ok(())
}

fn rollback_separate_scratch_reservation(
    res_slot: &mut Option<OwnedAllocReservation>,
    prev_cap: usize,
    elem_bytes: u64,
) {
    let prev_bytes = (prev_cap as u64).saturating_mul(elem_bytes);
    if let Some(res) = res_slot.as_mut()
        && res.resize(prev_bytes).is_err()
    {
        res.release_all();
    }
}

fn sync_separate_scratch_reservation(
    res_slot: &mut Option<OwnedAllocReservation>,
    cur_cap: usize,
    elem_bytes: u64,
) -> Result<()> {
    if let Some(res) = res_slot.as_mut() {
        let cap_bytes = (cur_cap as u64).saturating_mul(elem_bytes);
        if cap_bytes != res.bytes() {
            res.resize(cap_bytes)?;
        }
    }
    Ok(())
}

fn reserve_separate_scratch_vec<T>(
    buf: &mut Vec<T>,
    res_slot: &mut Option<OwnedAllocReservation>,
    tracker: Option<&Arc<AllocTracker>>,
    width: usize,
) -> Result<()> {
    buf.clear();
    if buf.capacity() >= width {
        return Ok(());
    }
    let elem_bytes = core::mem::size_of::<T>() as u64;
    let needed_bytes = compute_scratch_bytes(width, elem_bytes)?;
    prepare_separate_scratch_reservation(res_slot, tracker, needed_bytes)?;
    let add = width - buf.len();
    if let Err(err) = try_reserve_exact_rgba(buf, add, needed_bytes) {
        rollback_separate_scratch_reservation(res_slot, buf.capacity(), elem_bytes);
        return Err(err);
    }
    sync_separate_scratch_reservation(res_slot, buf.capacity(), elem_bytes)
}

struct RowConverter {
    photometric: Photometric,
    bits_per_sample: u16,
    samples_per_pixel: u16,
    sample_format: SampleFormat,
    fill_order: FillOrder,
    byte_order: ByteOrder,
    alpha_kind: Option<ExtraSample>,
    alpha_premultiply: bool,
    palette: Option<PaletteTable>,
    ycbcr_conv: Option<YCbCrToRgb>,
    ycbcr_cfg: YCbCrConfig,
    cielab: Option<CieLabToRgb>,
    itu_decode: Option<ItuLabDecode>,
    simd_level: SimdLevel,
}

impl RowConverter {
    fn prepare_with_ink_set(header: &RgbaImageHeader, ink_set: u16) -> Result<Self> {
        if header.width == 0 || header.height == 0 {
            return Err(TiffError::InvalidDimensions(String::from(
                "width and height must be non-zero",
            )));
        }
        let spp = header.samples_per_pixel;
        if header.is_tiled {
            if header.tile_width == 0 || header.tile_length == 0 {
                return Err(TiffError::InvalidDimensions(String::from(
                    "tiled image requires non-zero tile_width and tile_length",
                )));
            }
            let tiles_per_plane = tiles_per_plane_checked(header)?;
            if header.planar_config == PlanarConfig::Separate {
                let _ = tiles_per_plane
                    .checked_mul(u32::from(spp))
                    .ok_or(TiffError::Overflow("total separate tiles"))?;
            }
        } else if header.planar_config == PlanarConfig::Separate {
            let rps_raw = effective_rows_per_strip(header);
            let strips_per_plane = header.height.div_ceil(rps_raw);
            let _ = strips_per_plane
                .checked_mul(u32::from(spp))
                .ok_or(TiffError::Overflow("total separate strips"))?;
        }
        if !matches!(
            header.sample_format,
            SampleFormat::Uint | SampleFormat::Int | SampleFormat::IeeeFp | SampleFormat::Void
        ) {
            return Err(TiffError::InvalidTag(339));
        }

        let bps = header.bits_per_sample;
        match header.photometric {
            Photometric::Mask => {
                return Err(TiffError::InvalidParameter(String::from(
                    "Photometric::Mask is not supported for standalone RGBA conversion",
                )));
            }
            Photometric::MinIsWhite | Photometric::MinIsBlack => {
                if !matches!(bps, 1 | 2 | 4 | 8 | 16 | 32) || spp == 0 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported grayscale bps={bps}, spp={spp}"
                    )));
                }
                if header.planar_config == PlanarConfig::Contig && bps < 8 && spp > 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported contiguous grayscale bps={bps}, spp={spp}"
                    )));
                }
                if header.sample_format == SampleFormat::IeeeFp && bps != 32 {
                    return Err(TiffError::InvalidParameter(format!(
                        "IEEE float grayscale requires 32 bps, got {bps}"
                    )));
                }
            }
            Photometric::Palette => {
                if header.sample_format == SampleFormat::IeeeFp {
                    return Err(TiffError::InvalidParameter(String::from(
                        "IEEE float sample format is not supported for Palette",
                    )));
                }
                if !matches!(bps, 1 | 2 | 4 | 8) || spp == 0 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported palette bps={bps}, spp={spp}"
                    )));
                }
                if header.planar_config == PlanarConfig::Contig && bps < 8 && spp > 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported contiguous palette bps={bps}, spp={spp}"
                    )));
                }
                if header.planar_config == PlanarConfig::Separate && spp > 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported separate palette with spp={spp}"
                    )));
                }
            }
            Photometric::Rgb => {
                if !matches!(bps, 8 | 16 | 32) || spp < 3 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported RGB bps={bps}, spp={spp}"
                    )));
                }
                if header.sample_format == SampleFormat::IeeeFp && bps != 32 {
                    return Err(TiffError::InvalidParameter(format!(
                        "IEEE float RGB requires 32 bps, got {bps}"
                    )));
                }
            }
            Photometric::Separated => {
                if ink_set != 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "cannot handle separated image with InkSet={ink_set}"
                    )));
                }
                if header.sample_format == SampleFormat::IeeeFp {
                    return Err(TiffError::InvalidParameter(String::from(
                        "IEEE float sample format is not supported for Separated/CMYK",
                    )));
                }
                if bps != 8 || spp < 4 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported Separated/CMYK bps={bps}, spp={spp}"
                    )));
                }
                if header.planar_config == PlanarConfig::Separate && spp > 4 {
                    return Err(TiffError::InvalidParameter(format!(
                        "unsupported Separate CMYK with spp={spp}"
                    )));
                }
            }
            Photometric::YCbCr => {
                if header.sample_format == SampleFormat::IeeeFp {
                    return Err(TiffError::InvalidParameter(String::from(
                        "IEEE float sample format is not supported for YCbCr",
                    )));
                }
                if bps != 8 || spp < 3 {
                    return Err(TiffError::InvalidParameter(format!(
                        "YCbCr requires 8 bps and >= 3 spp, got bps={bps}, spp={spp}"
                    )));
                }
                if header.planar_config == PlanarConfig::Contig
                    && header.ycbcr.subsampling != YCbCrSubsampling::H1V1
                    && spp > 3
                {
                    return Err(TiffError::InvalidParameter(format!(
                        "subsampled contiguous YCbCr does not support spp={spp}"
                    )));
                }
            }
            Photometric::CieLab | Photometric::IccLab | Photometric::ItuLab => {
                if header.planar_config == PlanarConfig::Separate {
                    return Err(TiffError::InvalidParameter(String::from(
                        "Separate Lab is not supported for RGBA conversion",
                    )));
                }
                if header.sample_format == SampleFormat::IeeeFp {
                    return Err(TiffError::InvalidParameter(String::from(
                        "IEEE float sample format is not supported for Lab",
                    )));
                }
                if !matches!(bps, 8 | 16) || spp != 3 {
                    return Err(TiffError::InvalidParameter(format!(
                        "Lab requires 8 or 16 bps and spp == 3, got bps={bps}, spp={spp}"
                    )));
                }
            }
            Photometric::LogL => {
                let valid_fmt = matches!(
                    (bps, header.sample_format),
                    (8, SampleFormat::Uint) | (16, SampleFormat::Int) | (32, SampleFormat::IeeeFp)
                );
                if !valid_fmt || spp < 1 {
                    return Err(TiffError::InvalidParameter(format!(
                        "LogL requires (8,Uint), (16,Int), or (32,IeeeFp), got bps={bps}, fmt={:?}, spp={spp}",
                        header.sample_format
                    )));
                }
            }
            Photometric::LogLuv => {
                let valid_fmt = matches!(
                    (bps, header.sample_format),
                    (8, SampleFormat::Uint) | (16, SampleFormat::Int) | (32, SampleFormat::IeeeFp)
                );
                if !valid_fmt || spp < 3 {
                    return Err(TiffError::InvalidParameter(format!(
                        "LogLuv requires (8,Uint), (16,Int), or (32,IeeeFp) and >= 3 spp, got bps={bps}, fmt={:?}, spp={spp}",
                        header.sample_format
                    )));
                }
            }
            _ => {
                return Err(TiffError::InvalidTag(262));
            }
        }

        // Port `tif_getimage.c` alpha detection semantics (`T20-5`):
        // - RGB (spp >= 4) and YCbCr (spp >= 4): missing or Unspecified ExtraSamples -> AssociatedAlpha under DefaultLibTiff.
        // - Grayscale: Contig uses alpha only when bps == 8 && spp == 2 (no premul);
        //   Separate uses plane-1 alpha for all spp >= 2 (with premul on UnassociatedAlpha),
        //   and defaults missing/Unspecified ExtraSamples to AssociatedAlpha when spp >= 4 under DefaultLibTiff.
        // - Palette, Gray32/Contig-Gray16/Contig-Gray spp>=3, and Contig CMYK spp >= 5 ignore alpha.
        let (alpha_kind, alpha_premultiply) = match header.photometric {
            Photometric::MinIsWhite | Photometric::MinIsBlack => {
                let gray_alpha_eligible = (header.planar_config == PlanarConfig::Separate
                    && spp >= 2)
                    || (bps == 8 && spp == 2);
                if gray_alpha_eligible {
                    match header.extra_samples.first().copied() {
                        Some(ExtraSample::AssociatedAlpha) => {
                            (Some(ExtraSample::AssociatedAlpha), false)
                        }
                        Some(ExtraSample::UnassociatedAlpha) => (
                            Some(ExtraSample::UnassociatedAlpha),
                            header.planar_config == PlanarConfig::Separate,
                        ),
                        Some(ExtraSample::Unspecified) | None => {
                            if header.planar_config == PlanarConfig::Separate
                                && spp >= 4
                                && header.alpha_policy == AlphaPolicy::DefaultLibTiff
                            {
                                (Some(ExtraSample::AssociatedAlpha), false)
                            } else {
                                (None, false)
                            }
                        }
                    }
                } else {
                    (None, false)
                }
            }
            Photometric::Rgb | Photometric::YCbCr if spp >= 4 => {
                match header.extra_samples.first().copied() {
                    Some(ExtraSample::AssociatedAlpha) => {
                        (Some(ExtraSample::AssociatedAlpha), false)
                    }
                    Some(ExtraSample::UnassociatedAlpha) => {
                        (Some(ExtraSample::UnassociatedAlpha), true)
                    }
                    Some(ExtraSample::Unspecified) | None => match header.alpha_policy {
                        AlphaPolicy::DefaultLibTiff => (Some(ExtraSample::AssociatedAlpha), false),
                        AlphaPolicy::StrictSpec => (None, false),
                    },
                }
            }
            _ => (None, false),
        };

        let palette = if header.photometric == Photometric::Palette {
            let cmap = header
                .color_map
                .as_ref()
                .ok_or(TiffError::InvalidTag(320))?;
            Some(PaletteTable::from_colormap(cmap, header.bits_per_sample)?)
        } else {
            None
        };

        let ycbcr_conv = if header.photometric == Photometric::YCbCr {
            Some(YCbCrToRgb::new(header.ycbcr.luma, header.ycbcr.ref_bw))
        } else {
            None
        };

        let cielab = if matches!(
            header.photometric,
            Photometric::CieLab | Photometric::IccLab | Photometric::ItuLab
        ) {
            let display = header.display.unwrap_or_else(TiffDisplay::srgb);
            let ref_white = if let Some([wx, wy]) = header.white_point {
                white_point_xy_to_xyz(wx, wy)?
            } else {
                D50_WHITE
            };
            Some(CieLabToRgb::init(&display, ref_white)?)
        } else {
            None
        };

        Ok(Self {
            photometric: header.photometric,
            bits_per_sample: header.bits_per_sample,
            samples_per_pixel: header.samples_per_pixel,
            sample_format: header.sample_format,
            fill_order: header.fill_order,
            byte_order: header.byte_order,
            alpha_kind,
            alpha_premultiply,
            palette,
            ycbcr_conv,
            ycbcr_cfg: header.ycbcr,
            cielab,
            itu_decode: header.itu_decode,
            simd_level: header.simd_level,
        })
    }

    const fn palette_warning(&self) -> Option<PaletteWarning> {
        match self.palette.as_ref() {
            Some(p) => p.warning(),
            None => None,
        }
    }

    const fn needed_planes(&self) -> usize {
        match self.photometric {
            Photometric::Palette | Photometric::LogL => 1,
            Photometric::MinIsWhite | Photometric::MinIsBlack => {
                if self.alpha_kind.is_some() {
                    2
                } else {
                    1
                }
            }
            Photometric::Rgb | Photometric::YCbCr => {
                if self.alpha_kind.is_some() {
                    4
                } else {
                    3
                }
            }
            Photometric::Separated => 4,
            Photometric::CieLab
            | Photometric::IccLab
            | Photometric::ItuLab
            | Photometric::LogLuv => 3,
            _ => self.samples_per_pixel as usize,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_contig_block_into(
        &self,
        src: &[u8],
        stride_w: usize,
        actual_w: usize,
        actual_h: usize,
        dst: &mut [u32],
        x0: usize,
        y0: usize,
        dst_stride: usize,
        flip_x: bool,
        flip_y: bool,
    ) -> Result<()> {
        if self.photometric == Photometric::YCbCr {
            let conv = self
                .ycbcr_conv
                .as_ref()
                .expect("YCbCr converter initialized");
            return conv.convert_contig_block_into(
                src,
                stride_w,
                actual_w,
                actual_h,
                usize::from(self.samples_per_pixel),
                self.alpha_kind,
                &self.ycbcr_cfg,
                self.simd_level,
                dst,
                x0,
                y0,
                dst_stride,
                flip_x,
                flip_y,
            );
        }

        let row_bytes =
            contig_row_byte_len(stride_w, self.samples_per_pixel, self.bits_per_sample)?;
        let needed = row_bytes
            .checked_mul(actual_h)
            .ok_or(TiffError::Overflow("contig block bytes"))?;
        if src.len() < needed {
            return Err(TiffError::OutOfBounds(format!(
                "contig strip/tile short: got {}, need {needed}",
                src.len()
            )));
        }
        for y in 0..actual_h {
            let row_slice = &src[y * row_bytes..(y + 1) * row_bytes];
            let dy = if flip_y { y0 - y } else { y0 + y };
            let dst_row = &mut dst[dy * dst_stride + x0..dy * dst_stride + x0 + actual_w];
            self.convert_contig_row(row_slice, actual_w, dst_row);
            if flip_x {
                dst_row.reverse();
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_separate_block_into(
        &self,
        planes: &[&[u8]],
        stride_w: usize,
        actual_w: usize,
        actual_h: usize,
        dst: &mut [u32],
        x0: usize,
        y0: usize,
        dst_stride: usize,
        flip_x: bool,
        flip_y: bool,
        scratch: &mut SeparateRowScratch,
    ) -> Result<()> {
        if self.photometric == Photometric::YCbCr {
            let conv = self
                .ycbcr_conv
                .as_ref()
                .expect("YCbCr converter initialized");
            let alpha_plane = if let Some(kind) = self.alpha_kind
                && planes.len() >= 4
            {
                Some((planes[3], kind))
            } else {
                None
            };
            return conv.convert_separate_planes_into(
                planes[0],
                planes[1],
                planes[2],
                alpha_plane,
                stride_w,
                actual_w,
                actual_h,
                &self.ycbcr_cfg,
                self.simd_level,
                dst,
                x0,
                y0,
                dst_stride,
                flip_x,
                flip_y,
            );
        }

        let plane_row_bytes = contig_row_byte_len(stride_w, 1, self.bits_per_sample)?;
        let needed = plane_row_bytes
            .checked_mul(actual_h)
            .ok_or(TiffError::Overflow("separate plane bytes"))?;
        for plane in planes {
            if plane.len() < needed {
                return Err(TiffError::OutOfBounds(format!(
                    "separate plane short: got {}, need {needed}",
                    plane.len()
                )));
            }
        }

        let mut row_slices = [planes[0]; 4];
        let mut extra_slices = Vec::new();
        let n_planes = planes.len();
        for y in 0..actual_h {
            let off = y * plane_row_bytes;
            let end = off + plane_row_bytes;
            let dy = if flip_y { y0 - y } else { y0 + y };
            let dst_row = &mut dst[dy * dst_stride + x0..dy * dst_stride + x0 + actual_w];
            if n_planes <= row_slices.len() {
                for (i, plane) in planes.iter().enumerate() {
                    row_slices[i] = &plane[off..end];
                }
                self.convert_separate_row(&row_slices[..n_planes], actual_w, dst_row, scratch)?;
            } else {
                extra_slices.clear();
                for plane in planes {
                    extra_slices.push(&plane[off..end]);
                }
                self.convert_separate_row(&extra_slices, actual_w, dst_row, scratch)?;
            }
            if flip_x {
                dst_row.reverse();
            }
        }
        Ok(())
    }

    fn convert_contig_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        match self.photometric {
            Photometric::Palette => {
                let pal = self.palette.as_ref().expect("palette initialized");
                let _ = pal.unpack_row(
                    row,
                    width,
                    self.samples_per_pixel,
                    None,
                    PlanarConfig::Contig,
                    self.fill_order,
                    self.byte_order,
                    out,
                );
            }
            Photometric::MinIsWhite | Photometric::MinIsBlack => {
                let invert = self.photometric == Photometric::MinIsWhite;
                self.convert_gray_contig_row(row, width, invert, out);
            }
            Photometric::Rgb => {
                self.convert_rgb_contig_row(row, width, out);
            }
            Photometric::Separated => {
                self.convert_cmyk_contig_row(row, width, out);
            }
            Photometric::CieLab | Photometric::IccLab | Photometric::ItuLab => {
                self.convert_lab_contig_row(row, width, out);
            }
            Photometric::LogL => {
                self.convert_logl_row(row, width, out);
            }
            _ => {
                self.convert_logluv_contig_row(row, width, out);
            }
        }
    }

    fn convert_separate_row(
        &self,
        planes: &[&[u8]],
        width: usize,
        out: &mut [u32],
        scratch: &mut SeparateRowScratch,
    ) -> Result<()> {
        match self.photometric {
            Photometric::Palette => {
                let pal = self.palette.as_ref().expect("palette initialized");
                let _ = pal.unpack_row(
                    planes[0],
                    width,
                    1,
                    None,
                    PlanarConfig::Separate,
                    self.fill_order,
                    self.byte_order,
                    out,
                );
            }
            Photometric::MinIsWhite | Photometric::MinIsBlack => {
                // Note (`BUG-LIBTIFF-012`): `libtiff` `putRGB*separate*` omits `MinIsWhite`
                // inversion on `PlanarConfig::Separate` (`spp >= 2`), whereas we consistently
                // honor `MinIsWhite` across both `Contig` and `Separate`.
                let invert = self.photometric == Photometric::MinIsWhite;
                if self.bits_per_sample == 8 {
                    let g_plane = &planes[0][..width];
                    if let Some(kind) = self.alpha_kind
                        && planes.len() >= 2
                    {
                        let a_plane = &planes[1][..width];
                        let premul =
                            self.alpha_premultiply && kind == ExtraSample::UnassociatedAlpha;
                        for (x, (&raw_g, &a)) in g_plane.iter().zip(a_plane).enumerate() {
                            let g = if invert { 255 - raw_g } else { raw_g };
                            let pg = if premul { premultiply_alpha(g, a) } else { g };
                            out[x] = pack_abgr(pg, pg, pg, a);
                        }
                    } else {
                        for (dst, &raw_g) in out[..width].iter_mut().zip(g_plane) {
                            let g = u32::from(if invert { 255 - raw_g } else { raw_g });
                            *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                        }
                    }
                    return Ok(());
                }
                let use_16 = self.bits_per_sample == 16
                    && (self.samples_per_pixel >= 2 || planes.len() >= 2);
                let tracker = scratch.tracker.as_ref();
                self.decode_plane_to_u8_into(
                    planes[0],
                    width,
                    use_16,
                    &mut scratch.c0,
                    &mut scratch.res_c[0],
                    tracker,
                )?;
                if let Some(kind) = self.alpha_kind
                    && planes.len() >= 2
                {
                    self.decode_plane_to_u8_into(
                        planes[1],
                        width,
                        use_16,
                        &mut scratch.c1,
                        &mut scratch.res_c[1],
                        tracker,
                    )?;
                    let premul = self.alpha_premultiply && kind == ExtraSample::UnassociatedAlpha;
                    for ((dst, &raw_g), &a) in out[..width]
                        .iter_mut()
                        .zip(&scratch.c0[..width])
                        .zip(&scratch.c1[..width])
                    {
                        let g = if invert { 255 - raw_g } else { raw_g };
                        let pg = if premul { premultiply_alpha(g, a) } else { g };
                        *dst = pack_abgr(pg, pg, pg, a);
                    }
                } else {
                    for (dst, &raw_g) in out[..width].iter_mut().zip(&scratch.c0[..width]) {
                        let g = u32::from(if invert { 255 - raw_g } else { raw_g });
                        *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                    }
                }
            }
            Photometric::Rgb => {
                if self.bits_per_sample == 8 {
                    let rp = &planes[0][..width];
                    let gp = &planes[1][..width];
                    let bp = &planes[2][..width];
                    if let Some(kind) = self.alpha_kind
                        && planes.len() >= 4
                    {
                        let ap = &planes[3][..width];
                        if kind == ExtraSample::UnassociatedAlpha && self.alpha_premultiply {
                            for x in 0..width {
                                let a = ap[x];
                                out[x] = pack_abgr(
                                    premultiply_alpha(rp[x], a),
                                    premultiply_alpha(gp[x], a),
                                    premultiply_alpha(bp[x], a),
                                    a,
                                );
                            }
                        } else {
                            for x in 0..width {
                                out[x] = pack_abgr(rp[x], gp[x], bp[x], ap[x]);
                            }
                        }
                    } else {
                        for x in 0..width {
                            out[x] = pack_abgr(rp[x], gp[x], bp[x], 255);
                        }
                    }
                    return Ok(());
                }
                let use_16_rgb = self.bits_per_sample == 16;
                let tracker = scratch.tracker.as_ref();
                let [res0, res1, res2, res3] = &mut scratch.res_c;
                for (p, (buf, res)) in [
                    (&mut scratch.c0, res0),
                    (&mut scratch.c1, res1),
                    (&mut scratch.c2, res2),
                ]
                .into_iter()
                .enumerate()
                {
                    self.decode_plane_to_u8_into(planes[p], width, use_16_rgb, buf, res, tracker)?;
                }
                if let Some(kind) = self.alpha_kind
                    && planes.len() >= 4
                {
                    self.decode_plane_to_u8_into(
                        planes[3],
                        width,
                        use_16_rgb,
                        &mut scratch.c3,
                        res3,
                        tracker,
                    )?;
                    if kind == ExtraSample::UnassociatedAlpha && self.alpha_premultiply {
                        for (x, dst) in out.iter_mut().enumerate().take(width) {
                            let a = scratch.c3[x];
                            *dst = pack_abgr(
                                premultiply_alpha(scratch.c0[x], a),
                                premultiply_alpha(scratch.c1[x], a),
                                premultiply_alpha(scratch.c2[x], a),
                                a,
                            );
                        }
                    } else {
                        for (x, dst) in out.iter_mut().enumerate().take(width) {
                            *dst = pack_abgr(
                                scratch.c0[x],
                                scratch.c1[x],
                                scratch.c2[x],
                                scratch.c3[x],
                            );
                        }
                    }
                } else {
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        *dst = pack_abgr(scratch.c0[x], scratch.c1[x], scratch.c2[x], 255);
                    }
                }
            }
            Photometric::Separated => {
                if self.bits_per_sample == 8 {
                    let cp = &planes[0][..width];
                    let mp = &planes[1][..width];
                    let yp = &planes[2][..width];
                    let kp = &planes[3][..width];
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        let [r, g, b] = cmyk_to_rgb(cp[x], mp[x], yp[x], kp[x]);
                        *dst = pack_abgr(r, g, b, 255);
                    }
                    return Ok(());
                }
                let tracker = scratch.tracker.as_ref();
                let [res0, res1, res2, res3] = &mut scratch.res_c;
                for (p, (buf, res)) in [
                    (&mut scratch.c0, res0),
                    (&mut scratch.c1, res1),
                    (&mut scratch.c2, res2),
                    (&mut scratch.c3, res3),
                ]
                .into_iter()
                .enumerate()
                {
                    self.decode_plane_to_u8_into(planes[p], width, false, buf, res, tracker)?;
                }
                for (x, dst) in out.iter_mut().enumerate().take(width) {
                    let [r, g, b] =
                        cmyk_to_rgb(scratch.c0[x], scratch.c1[x], scratch.c2[x], scratch.c3[x]);
                    *dst = pack_abgr(r, g, b, 255);
                }
            }
            Photometric::CieLab | Photometric::IccLab | Photometric::ItuLab => {
                let enc = lab_encoding(self.photometric);
                let conv = self.cielab.as_ref().expect("cielab initialized");
                if self.bits_per_sample == 8 {
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        let [r, g, b] = conv.lab_u8_to_rgb8(
                            enc,
                            planes[0][x],
                            planes[1][x],
                            planes[2][x],
                            self.itu_decode.as_ref(),
                        );
                        *dst = pack_abgr(r, g, b, 255);
                    }
                } else {
                    let tracker = scratch.tracker.as_ref();
                    let [res0, res1, res2] = &mut scratch.res_u;
                    for (p, (buf, res)) in [
                        (&mut scratch.u0, res0),
                        (&mut scratch.u1, res1),
                        (&mut scratch.u2, res2),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        self.decode_plane_raw_u16_into(planes[p], width, buf, res, tracker)?;
                    }
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        let [r, g, b] = conv.lab_u16_to_rgb8(
                            enc,
                            scratch.u0[x],
                            scratch.u1[x],
                            scratch.u2[x],
                            self.itu_decode.as_ref(),
                        );
                        *dst = pack_abgr(r, g, b, 255);
                    }
                }
            }
            Photometric::LogL => {
                self.convert_logl_plane_row(planes[0], width, out);
            }
            _ => match self.bits_per_sample {
                8 => {
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        *dst = pack_abgr(planes[0][x], planes[1][x], planes[2][x], 255);
                    }
                }
                16 => {
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        let off = x * 2;
                        let l16 = self
                            .byte_order
                            .read_i16([planes[0][off], planes[0][off + 1]]);
                        let u15 = self
                            .byte_order
                            .read_u16([planes[1][off], planes[1][off + 1]]);
                        let v15 = self
                            .byte_order
                            .read_u16([planes[2][off], planes[2][off + 1]]);
                        let [r, g, b] = logluv_16_to_rgb24(l16, u15, v15);
                        *dst = pack_abgr(r, g, b, 255);
                    }
                }
                _ => {
                    for (x, dst) in out.iter_mut().enumerate().take(width) {
                        let off = x * 4;
                        let vx = self.byte_order.read_f32([
                            planes[0][off],
                            planes[0][off + 1],
                            planes[0][off + 2],
                            planes[0][off + 3],
                        ]);
                        let vy = self.byte_order.read_f32([
                            planes[1][off],
                            planes[1][off + 1],
                            planes[1][off + 2],
                            planes[1][off + 3],
                        ]);
                        let vz = self.byte_order.read_f32([
                            planes[2][off],
                            planes[2][off + 1],
                            planes[2][off + 2],
                            planes[2][off + 3],
                        ]);
                        let [r, g, b] = xyz_to_rgb24([vx, vy, vz]);
                        *dst = pack_abgr(r, g, b, 255);
                    }
                }
            },
        }
        Ok(())
    }

    fn decode_plane_to_u8_into(
        &self,
        plane: &[u8],
        width: usize,
        use_16_bitdepth: bool,
        out: &mut Vec<u8>,
        res_slot: &mut Option<OwnedAllocReservation>,
        tracker: Option<&Arc<AllocTracker>>,
    ) -> Result<()> {
        reserve_separate_scratch_vec(out, res_slot, tracker, width)?;
        match self.bits_per_sample {
            1 | 2 | 4 => {
                let max_val = (1usize << self.bits_per_sample) - 1;
                let rev = bit_rev_table(self.fill_order == FillOrder::Lsb2Msb);
                let _ = unpack_subbyte_indices(plane, width, self.bits_per_sample, rev, |_, v| {
                    #[allow(clippy::cast_possible_truncation)]
                    out.push(((v * 255) / max_val) as u8);
                });
            }
            16 => {
                for chunk in plane[..width * 2].chunks_exact(2) {
                    let raw = self.byte_order.read_u16([chunk[0], chunk[1]]);
                    out.push(if use_16_bitdepth {
                        bitdepth_16_to_8(raw)
                    } else {
                        (raw >> 8) as u8
                    });
                }
            }
            _ => {
                for chunk in plane[..width * 4].chunks_exact(4) {
                    let raw = self
                        .byte_order
                        .read_u32([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(sample_u32_to_u8(raw, self.sample_format));
                }
            }
        }
        Ok(())
    }

    fn decode_plane_raw_u16_into(
        &self,
        plane: &[u8],
        width: usize,
        out: &mut Vec<u16>,
        res_slot: &mut Option<OwnedAllocReservation>,
        tracker: Option<&Arc<AllocTracker>>,
    ) -> Result<()> {
        reserve_separate_scratch_vec(out, res_slot, tracker, width)?;
        for chunk in plane[..width * 2].chunks_exact(2) {
            out.push(self.byte_order.read_u16([chunk[0], chunk[1]]));
        }
        Ok(())
    }

    fn convert_gray_contig_row(&self, row: &[u8], width: usize, invert: bool, out: &mut [u32]) {
        let spp = usize::from(self.samples_per_pixel.max(1));
        match self.bits_per_sample {
            1 => {
                if self.fill_order == FillOrder::Lsb2Msb {
                    let map = if invert {
                        &GRAY1_MAP_INVERT
                    } else {
                        &GRAY1_MAP_NORMAL
                    };
                    let full_bytes = width / 8;
                    let dst_full = &mut out[..full_bytes * 8];
                    let src_full = &row[..full_bytes];
                    let rev = bit_rev_table(true);
                    for (dst, &raw_b) in dst_full.chunks_exact_mut(8).zip(src_full) {
                        let b = rev[usize::from(raw_b)];
                        dst.copy_from_slice(&map[usize::from(b)]);
                    }
                    let rem = width % 8;
                    if rem > 0 {
                        let b = rev[usize::from(row[full_bytes])];
                        out[full_bytes * 8..width].copy_from_slice(&map[usize::from(b)][..rem]);
                    }
                } else {
                    tiff_simd::expand_gray1_to_abgr_row(
                        row,
                        &mut out[..width],
                        width,
                        invert,
                        self.simd_level,
                    );
                }
            }
            2 => {
                let rev = bit_rev_table(self.fill_order == FillOrder::Lsb2Msb);
                let _ = unpack_subbyte_indices(row, width, 2, rev, |x, v| {
                    #[allow(clippy::cast_possible_truncation)]
                    let raw_g = ((v * 255) / 3) as u8;
                    let g = u32::from(if invert { 255 - raw_g } else { raw_g });
                    out[x] = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                });
            }
            4 => {
                let rev = bit_rev_table(self.fill_order == FillOrder::Lsb2Msb);
                let map = if invert {
                    &GRAY4_MAP_INVERT
                } else {
                    &GRAY4_MAP_NORMAL
                };
                let full_bytes = width / 2;
                for (bi, &raw_b) in row[..full_bytes].iter().enumerate() {
                    let b = rev[usize::from(raw_b)];
                    out[bi * 2..bi * 2 + 2].copy_from_slice(&map[usize::from(b)]);
                }
                if !width.is_multiple_of(2) {
                    let b = rev[usize::from(row[full_bytes])];
                    out[full_bytes * 2] = map[usize::from(b)][0];
                }
            }
            8 => {
                if spp == 1 {
                    if invert {
                        for (dst, &raw_g) in out[..width].iter_mut().zip(&row[..width]) {
                            let g = u32::from(255 - raw_g);
                            *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                        }
                    } else {
                        for (dst, &raw_g) in out[..width].iter_mut().zip(&row[..width]) {
                            let g = u32::from(raw_g);
                            *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                        }
                    }
                    return;
                }
                if self.alpha_kind.is_some() && spp == 2 {
                    // Contig Gray8 never premultiplies UnassociatedAlpha (matching `put8bitbwtile`).
                    for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(2)) {
                        let g = if invert { 255 - px[0] } else { px[0] };
                        *dst = pack_abgr(g, g, g, px[1]);
                    }
                } else {
                    for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(spp)) {
                        let g = u32::from(if invert { 255 - px[0] } else { px[0] });
                        *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                    }
                }
            }
            16 => {
                // Gray16 uses `raw >> 8` (matching C `tif_getimage.c` `put16bitbwtile`).
                let hi_off = match self.byte_order {
                    ByteOrder::Little => 1,
                    ByteOrder::Big => 0,
                };
                if spp == 1 {
                    let full = width / 8;
                    let src_blocks = row[..full * 16].chunks_exact(16);
                    let dst_blocks = out[..full * 8].chunks_exact_mut(8);
                    if invert {
                        for (src, dst) in src_blocks.zip(dst_blocks) {
                            for i in 0..8 {
                                let g = u32::from(255 - src[i * 2 + hi_off]);
                                dst[i] = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                            }
                        }
                        for (dst, px) in out[full * 8..width]
                            .iter_mut()
                            .zip(row[full * 16..width * 2].chunks_exact(2))
                        {
                            let g = u32::from(255 - px[hi_off]);
                            *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                        }
                    } else {
                        for (src, dst) in src_blocks.zip(dst_blocks) {
                            for i in 0..8 {
                                let g = u32::from(src[i * 2 + hi_off]);
                                dst[i] = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                            }
                        }
                        for (dst, px) in out[full * 8..width]
                            .iter_mut()
                            .zip(row[full * 16..width * 2].chunks_exact(2))
                        {
                            let g = u32::from(px[hi_off]);
                            *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                        }
                    }
                } else {
                    let stride = spp * 2;
                    for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                        let raw_g = px[hi_off];
                        let g = u32::from(if invert { 255 - raw_g } else { raw_g });
                        *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                    }
                }
            }
            _ => {
                let stride = spp * 4;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let raw_g = sample_u32_to_u8(
                        self.byte_order.read_u32([px[0], px[1], px[2], px[3]]),
                        self.sample_format,
                    );
                    let g = u32::from(if invert { 255 - raw_g } else { raw_g });
                    *dst = 0xFF00_0000 | g.wrapping_mul(0x0001_0101);
                }
            }
        }
    }

    fn convert_rgb_contig_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        let spp = usize::from(self.samples_per_pixel);
        match (self.bits_per_sample, spp, self.alpha_kind) {
            (8, 3, _) => {
                tiff_simd::pack_rgb24_to_abgr_row(row, &mut out[..width], width, self.simd_level);
            }
            (8, 4, Some(ExtraSample::AssociatedAlpha | ExtraSample::Unspecified)) => {
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                }
            }
            (8, 4, Some(ExtraSample::UnassociatedAlpha)) => {
                let lut = ua_to_aa_lut();
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(4)) {
                    let a = px[3];
                    let a_off = usize::from(a) * 256;
                    *dst = pack_abgr(
                        lut[a_off + usize::from(px[0])],
                        lut[a_off + usize::from(px[1])],
                        lut[a_off + usize::from(px[2])],
                        a,
                    );
                }
            }
            (8, 4, None) => {
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([px[0], px[1], px[2], 255]);
                }
            }
            (16, _, _) => {
                let stride = spp * 2;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let r = bitdepth_16_to_8(self.byte_order.read_u16([px[0], px[1]]));
                    let g = bitdepth_16_to_8(self.byte_order.read_u16([px[2], px[3]]));
                    let b = bitdepth_16_to_8(self.byte_order.read_u16([px[4], px[5]]));
                    let a_info = if let Some(kind) = self.alpha_kind
                        && spp >= 4
                    {
                        Some((
                            bitdepth_16_to_8(self.byte_order.read_u16([px[6], px[7]])),
                            kind,
                        ))
                    } else {
                        None
                    };
                    *dst = apply_alpha_to_rgb(r, g, b, a_info);
                }
            }
            _ => {
                let sample_bytes = usize::from(self.bits_per_sample / 8);
                let stride = spp * sample_bytes;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let r = self.read_sample_u8(px, 0);
                    let g = self.read_sample_u8(px, 1);
                    let b = self.read_sample_u8(px, 2);
                    let a_info = if let Some(kind) = self.alpha_kind
                        && spp >= 4
                    {
                        Some((self.read_sample_u8(px, 3), kind))
                    } else {
                        None
                    };
                    *dst = apply_alpha_to_rgb(r, g, b, a_info);
                }
            }
        }
    }

    fn convert_cmyk_contig_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        let spp = usize::from(self.samples_per_pixel);
        let sample_bytes = usize::from(self.bits_per_sample / 8);
        let stride = spp * sample_bytes;
        for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
            let cyan = self.read_sample_u8(px, 0);
            let magenta = self.read_sample_u8(px, 1);
            let yellow = self.read_sample_u8(px, 2);
            let black = self.read_sample_u8(px, 3);
            let [red, green, blue] = cmyk_to_rgb(cyan, magenta, yellow, black);
            *dst = pack_abgr(red, green, blue, 255);
        }
    }

    fn convert_lab_contig_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        let enc = lab_encoding(self.photometric);
        let conv = self.cielab.as_ref().expect("cielab initialized");
        let spp = usize::from(self.samples_per_pixel);
        if self.bits_per_sample == 8 {
            for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(spp)) {
                let [red, green, blue] =
                    conv.lab_u8_to_rgb8(enc, px[0], px[1], px[2], self.itu_decode.as_ref());
                *dst = pack_abgr(red, green, blue, 255);
            }
        } else {
            let stride = spp * 2;
            for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                let l_raw = self.byte_order.read_u16([px[0], px[1]]);
                let a_raw = self.byte_order.read_u16([px[2], px[3]]);
                let b_raw = self.byte_order.read_u16([px[4], px[5]]);
                let [red, green, blue] =
                    conv.lab_u16_to_rgb8(enc, l_raw, a_raw, b_raw, self.itu_decode.as_ref());
                *dst = pack_abgr(red, green, blue, 255);
            }
        }
    }

    fn convert_logl_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        let spp = usize::from(self.samples_per_pixel.max(1));
        self.convert_logl_strided_row(row, width, spp, out);
    }

    fn convert_logl_plane_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        self.convert_logl_strided_row(row, width, 1, out);
    }

    fn convert_logl_strided_row(&self, row: &[u8], width: usize, spp: usize, out: &mut [u32]) {
        match self.bits_per_sample {
            8 => {
                if spp == 1 {
                    for (dst, &g) in out[..width].iter_mut().zip(&row[..width]) {
                        let gu = u32::from(g);
                        *dst = 0xFF00_0000 | gu.wrapping_mul(0x0001_0101);
                    }
                } else {
                    for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(spp)) {
                        let gu = u32::from(px[0]);
                        *dst = 0xFF00_0000 | gu.wrapping_mul(0x0001_0101);
                    }
                }
            }
            16 => {
                let stride = spp * 2;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let l16 = self.byte_order.read_i16([px[0], px[1]]);
                    let g = sgi_y_to_u8(log_l16_to_y(i32::from(l16)));
                    *dst = pack_abgr(g, g, g, 255);
                }
            }
            _ => {
                let stride = spp * 4;
                for (dst, chunk) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let y = f64::from(
                        self.byte_order
                            .read_f32([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    );
                    let g = sgi_y_to_u8(y);
                    *dst = pack_abgr(g, g, g, 255);
                }
            }
        }
    }

    fn convert_logluv_contig_row(&self, row: &[u8], width: usize, out: &mut [u32]) {
        let spp = usize::from(self.samples_per_pixel);
        match self.bits_per_sample {
            8 => {
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(spp)) {
                    *dst = pack_abgr(px[0], px[1], px[2], 255);
                }
            }
            16 => {
                let stride = spp * 2;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let l16 = self.byte_order.read_i16([px[0], px[1]]);
                    let u15 = self.byte_order.read_u16([px[2], px[3]]);
                    let v15 = self.byte_order.read_u16([px[4], px[5]]);
                    let [r, g, b] = logluv_16_to_rgb24(l16, u15, v15);
                    *dst = pack_abgr(r, g, b, 255);
                }
            }
            _ => {
                let stride = spp * 4;
                for (dst, px) in out[..width].iter_mut().zip(row.chunks_exact(stride)) {
                    let vx = self.byte_order.read_f32([px[0], px[1], px[2], px[3]]);
                    let vy = self.byte_order.read_f32([px[4], px[5], px[6], px[7]]);
                    let vz = self.byte_order.read_f32([px[8], px[9], px[10], px[11]]);
                    let [r, g, b] = xyz_to_rgb24([vx, vy, vz]);
                    *dst = pack_abgr(r, g, b, 255);
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn read_sample_u8(&self, px: &[u8], sample_idx: usize) -> u8 {
        match self.bits_per_sample {
            8 => px[sample_idx],
            16 => {
                let off = sample_idx * 2;
                let raw = self.byte_order.read_u16([px[off], px[off + 1]]);
                (raw >> 8) as u8
            }
            _ => {
                let off = sample_idx * 4;
                sample_u32_to_u8(
                    self.byte_order
                        .read_u32([px[off], px[off + 1], px[off + 2], px[off + 3]]),
                    self.sample_format,
                )
            }
        }
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn sgi_y_to_u8(y: f64) -> u8 {
    if !y.is_finite() || y <= 0.0 {
        0
    } else if y >= 1.0 {
        255
    } else {
        (256.0 * y.sqrt()).clamp(0.0, 255.0) as u8
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn logluv_16_to_rgb24(l16: i16, u15: u16, v15: u16) -> [u8; 3] {
    let cie_y = log_l16_to_y(i32::from(l16));
    if cie_y <= 0.0 || !cie_y.is_finite() {
        return [0, 0, 0];
    }
    let u_coord = f64::from(u15) / 32768.0;
    let v_coord = f64::from(v15) / 32768.0;
    if v_coord <= 0.0 {
        return [0, 0, 0];
    }
    let cie_x = (9.0 * u_coord / (4.0 * v_coord)) * cie_y;
    let cie_z = ((12.0 - 3.0 * u_coord - 20.0 * v_coord) / (4.0 * v_coord)) * cie_y;
    xyz_to_rgb24([cie_x as f32, cie_y as f32, cie_z as f32])
}

#[inline]
fn apply_alpha_to_rgb(r: u8, g: u8, b: u8, alpha_info: Option<(u8, ExtraSample)>) -> u32 {
    match alpha_info {
        Some((a, ExtraSample::UnassociatedAlpha)) => pack_abgr(
            premultiply_alpha(r, a),
            premultiply_alpha(g, a),
            premultiply_alpha(b, a),
            a,
        ),
        Some((a, ExtraSample::AssociatedAlpha | ExtraSample::Unspecified)) => pack_abgr(r, g, b, a),
        None => pack_abgr(r, g, b, 255),
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn sample_u32_to_u8(raw: u32, fmt: SampleFormat) -> u8 {
    match fmt {
        SampleFormat::IeeeFp => {
            let f = f32::from_bits(raw);
            if f.is_nan() {
                0
            } else {
                (f.clamp(0.0, 1.0) * 255.0_f32 + 0.5_f32).floor() as u8
            }
        }
        // `LibTIFF` `tif_getimage.c` treats integer samples identically to unsigned bit patterns.
        _ => (raw >> 24) as u8,
    }
}

const fn lab_encoding(photometric: Photometric) -> LabEncoding {
    match photometric {
        Photometric::IccLab => LabEncoding::IccLab,
        Photometric::ItuLab => LabEncoding::ItuLab,
        _ => LabEncoding::CieLab,
    }
}

fn contig_row_byte_len(width: usize, spp: u16, bps: u16) -> Result<usize> {
    let bits = width
        .checked_mul(usize::from(spp))
        .and_then(|s| s.checked_mul(usize::from(bps)))
        .ok_or(TiffError::Overflow("contig row byte length"))?;
    Ok(bits.div_ceil(8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::OpenOptions;

    struct MockRaster {
        header: RgbaImageHeader,
        units: Vec<Vec<u8>>,
        tracker: Option<AllocTracker>,
        tracker_arc: Option<Arc<AllocTracker>>,
        ink: u16,
        prepare_to: Option<RgbaImageHeader>,
        prepare_err: bool,
        read_calls: usize,
        observed_used_bytes: Vec<u64>,
    }

    impl MockRaster {
        fn new(header: RgbaImageHeader, units: Vec<Vec<u8>>) -> Self {
            Self {
                header,
                units,
                tracker: None,
                tracker_arc: None,
                ink: 1,
                prepare_to: None,
                prepare_err: false,
                read_calls: 0,
                observed_used_bytes: Vec::new(),
            }
        }
    }

    impl RasterSource for MockRaster {
        fn header(&self) -> &RgbaImageHeader {
            &self.header
        }
        fn alloc_tracker(&self) -> Option<&AllocTracker> {
            self.tracker_arc.as_deref().or(self.tracker.as_ref())
        }
        fn alloc_tracker_arc(&self) -> Option<Arc<AllocTracker>> {
            self.tracker_arc.clone()
        }
        fn ink_set(&self) -> u16 {
            self.ink
        }
        fn prepare_for_rgba(&mut self) -> Result<()> {
            if self.prepare_err {
                return Err(TiffError::InvalidParameter("prepare failed".into()));
            }
            if let Some(next) = self.prepare_to.take() {
                self.header = next;
            }
            Ok(())
        }
        fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
            self.read_calls += 1;
            if let Some(t) = self.alloc_tracker() {
                self.observed_used_bytes.push(t.used_bytes());
            }
            self.units
                .get(strip_idx as usize)
                .cloned()
                .ok_or_else(|| TiffError::OutOfBounds(format!("missing strip {strip_idx}")))
        }
        fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
            self.read_calls += 1;
            if let Some(t) = self.alloc_tracker() {
                self.observed_used_bytes.push(t.used_bytes());
            }
            self.units
                .get(tile_idx as usize)
                .cloned()
                .ok_or_else(|| TiffError::OutOfBounds(format!("missing tile {tile_idx}")))
        }
    }

    struct TestHook {
        contig_calls: usize,
        separate_calls: usize,
    }

    impl RawPutHook for TestHook {
        fn put_contig(
            &mut self,
            _header: &RgbaImageHeader,
            _x0: u32,
            y0: u32,
            actual_w: u32,
            actual_h: u32,
            stride_w: usize,
            raw: &[u8],
            dst_raster: &mut [u32],
            dst_stride: usize,
        ) -> Result<()> {
            self.contig_calls += 1;
            for y in 0..actual_h as usize {
                for x in 0..actual_w as usize {
                    let s = (y * stride_w + x) * 3;
                    dst_raster[(y0 as usize + y) * dst_stride + _x0 as usize + x] =
                        pack_abgr(raw[s], raw[s + 1], raw[s + 2], 255);
                }
            }
            Ok(())
        }

        fn put_separate(
            &mut self,
            _header: &RgbaImageHeader,
            x0: u32,
            y0: u32,
            actual_w: u32,
            actual_h: u32,
            stride_w: usize,
            planes: &[&[u8]],
            dst_raster: &mut [u32],
            dst_stride: usize,
        ) -> Result<()> {
            self.separate_calls += 1;
            for y in 0..actual_h as usize {
                for x in 0..actual_w as usize {
                    let s = y * stride_w + x;
                    dst_raster[(y0 as usize + y) * dst_stride + x0 as usize + x] =
                        pack_abgr(planes[0][s], planes[1][s], planes[2][s], 255);
                }
            }
            Ok(())
        }
    }

    #[test]
    fn unit_convert_separate_row_complete_coverage() {
        let mut scratch = SeparateRowScratch::default();
        let mut out = [0u32; 4];

        // Grayscale (MinIsWhite + MinIsBlack) across 1/2/4/8/16/32 bps with AssociatedAlpha & UnassociatedAlpha.
        for &photo in &[Photometric::MinIsWhite, Photometric::MinIsBlack] {
            for &bps in &[1u16, 2, 4, 8, 16, 32] {
                let mut hdr = RgbaImageHeader::new_rgb(4, 2, 1);
                hdr.photometric = photo;
                hdr.bits_per_sample = bps;
                hdr.planar_config = PlanarConfig::Separate;
                if bps == 32 {
                    hdr.sample_format = SampleFormat::IeeeFp;
                }
                let conv = RowConverter::prepare_with_ink_set(&hdr, 1).unwrap();
                let plane = vec![0x3Fu8; 16];
                conv.convert_separate_row(&[&plane], 4, &mut out, &mut scratch)
                    .unwrap();

                if bps != 2 && bps <= 8 {
                    let mut hdr_a = hdr.clone();
                    hdr_a.samples_per_pixel = 2;
                    hdr_a.extra_samples = vec![ExtraSample::UnassociatedAlpha];
                    let conv_a = RowConverter::prepare_with_ink_set(&hdr_a, 1).unwrap();
                    conv_a
                        .convert_separate_row(&[&plane, &plane], 4, &mut out, &mut scratch)
                        .unwrap();
                }
            }
        }

        // RGB 8/16/32 with 3, 4 (Associated/Unassociated/StrictSpec), and 5 samples (>4 planes).
        for &(bps, sf) in &[
            (8u16, SampleFormat::Uint),
            (16, SampleFormat::Uint),
            (32, SampleFormat::Uint),
            (32, SampleFormat::IeeeFp),
        ] {
            let mut hdr3 = RgbaImageHeader::new_rgb(4, 2, 3);
            hdr3.bits_per_sample = bps;
            hdr3.planar_config = PlanarConfig::Separate;
            hdr3.sample_format = sf;
            let p = vec![0x40u8; 16];
            RowConverter::prepare_with_ink_set(&hdr3, 1)
                .unwrap()
                .convert_separate_row(&[&p, &p, &p], 4, &mut out, &mut scratch)
                .unwrap();

            for &(ex, pol) in &[
                (ExtraSample::AssociatedAlpha, AlphaPolicy::DefaultLibTiff),
                (ExtraSample::UnassociatedAlpha, AlphaPolicy::DefaultLibTiff),
                (ExtraSample::Unspecified, AlphaPolicy::StrictSpec),
            ] {
                let mut hdr4 = hdr3.clone();
                hdr4.samples_per_pixel = 4;
                hdr4.extra_samples = vec![ex];
                hdr4.alpha_policy = pol;
                RowConverter::prepare_with_ink_set(&hdr4, 1)
                    .unwrap()
                    .convert_separate_row(&[&p, &p, &p, &p], 4, &mut out, &mut scratch)
                    .unwrap();
            }
        }

        // Palette 1/4/8 Separate.
        for &bps in &[1u16, 4, 8] {
            let entries = 1usize << bps;
            let mut hp = RgbaImageHeader::new_rgb(4, 2, 1);
            hp.bits_per_sample = bps;
            hp.photometric = Photometric::Palette;
            hp.planar_config = PlanarConfig::Separate;
            hp.color_map = Some(ColorMap {
                red: vec![0x1000; entries],
                green: vec![0x2000; entries],
                blue: vec![0x3000; entries],
            });
            let p = vec![0x12u8; 8];
            RowConverter::prepare_with_ink_set(&hp, 1)
                .unwrap()
                .convert_separate_row(&[&p], 4, &mut out, &mut scratch)
                .unwrap();
        }

        // Separated (CMYK) 8-bit, LogL 16-bit, LogLuv 16-bit & 32-bit IEEE float.
        let mut h_cmyk = RgbaImageHeader::new_rgb(4, 2, 4);
        h_cmyk.photometric = Photometric::Separated;
        h_cmyk.planar_config = PlanarConfig::Separate;
        let p8 = [0x22u8; 4];
        RowConverter::prepare_with_ink_set(&h_cmyk, 1)
            .unwrap()
            .convert_separate_row(&[&p8, &p8, &p8, &p8], 4, &mut out, &mut scratch)
            .unwrap();

        let mut h_logl = RgbaImageHeader::new_rgb(4, 2, 1);
        h_logl.bits_per_sample = 16;
        h_logl.photometric = Photometric::LogL;
        h_logl.planar_config = PlanarConfig::Separate;
        h_logl.sample_format = SampleFormat::Int;
        let p16 = [0x10u8; 8];
        RowConverter::prepare_with_ink_set(&h_logl, 1)
            .unwrap()
            .convert_separate_row(&[&p16], 4, &mut out, &mut scratch)
            .unwrap();

        let mut h_luv16 = RgbaImageHeader::new_rgb(4, 2, 3);
        h_luv16.bits_per_sample = 16;
        h_luv16.photometric = Photometric::LogLuv;
        h_luv16.planar_config = PlanarConfig::Separate;
        h_luv16.sample_format = SampleFormat::Int;
        RowConverter::prepare_with_ink_set(&h_luv16, 1)
            .unwrap()
            .convert_separate_row(&[&p16, &p16, &p16], 4, &mut out, &mut scratch)
            .unwrap();

        let mut h_luv32 = h_luv16.clone();
        h_luv32.bits_per_sample = 32;
        h_luv32.sample_format = SampleFormat::IeeeFp;
        let p32 = vec![0u8; 16];
        RowConverter::prepare_with_ink_set(&h_luv32, 1)
            .unwrap()
            .convert_separate_row(&[&p32, &p32, &p32], 4, &mut out, &mut scratch)
            .unwrap();

        let mut luv_conv8 = RowConverter::prepare_with_ink_set(&h_luv16, 1).unwrap();
        luv_conv8.bits_per_sample = 8;
        let p8 = [10u8, 20, 30, 40];
        luv_conv8
            .convert_separate_row(&[&p8, &p8, &p8], 4, &mut out, &mut scratch)
            .unwrap();

        let mut h_ga8 = RgbaImageHeader::new_rgb(2, 1, 2);
        h_ga8.photometric = Photometric::MinIsWhite;
        h_ga8.bits_per_sample = 8;
        h_ga8.planar_config = PlanarConfig::Separate;
        h_ga8.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let mut conv_ga8 = RowConverter::prepare_with_ink_set(&h_ga8, 1).unwrap();
        conv_ga8.alpha_premultiply = true;
        conv_ga8
            .convert_separate_row(&[&[100u8, 200], &[128u8, 255]], 2, &mut out, &mut scratch)
            .unwrap();
        conv_ga8.alpha_premultiply = false;
        conv_ga8
            .convert_separate_row(&[&[100u8, 200], &[128u8, 255]], 2, &mut out, &mut scratch)
            .unwrap();
    }

    #[test]
    fn const_gray_luts_match_expected_entries() {
        let g1_norm = build_gray1_map(false);
        let g1_inv = build_gray1_map(true);
        assert_eq!(g1_norm[0x80][0], 0xFFFF_FFFF);
        assert_eq!(g1_norm[0x80][1], 0xFF00_0000);
        assert_eq!(g1_inv[0x80][0], 0xFF00_0000);
        assert_eq!(g1_inv[0x80][1], 0xFFFF_FFFF);

        let g4_norm = build_gray4_map(false);
        let g4_inv = build_gray4_map(true);
        assert_eq!(g4_norm[0xF0], [0xFFFF_FFFF, 0xFF00_0000]);
        assert_eq!(g4_inv[0xF0], [0xFF00_0000, 0xFFFF_FFFF]);
    }

    #[test]
    fn edge_tile_padding_origin_32_orient_combos_and_clipped_alias() {
        let tw = 16u32;
        let th = 16u32;
        let actual_w = 5u32;
        let actual_h = 3u32;
        let mut tile = vec![0u8; (tw * th * 3) as usize];
        for y in 0..actual_h {
            for x in 0..actual_w {
                let off = ((y * tw + x) * 3) as usize;
                tile[off] = u8::try_from(x + 10).unwrap();
                tile[off + 1] = u8::try_from(y + 20).unwrap();
                tile[off + 2] = 77;
            }
        }
        let reqs = [
            Orientation::TopLeft,
            Orientation::TopRight,
            Orientation::BotRight,
            Orientation::BotLeft,
        ];
        for file_orient in Orientation::ALL {
            let mut hdr = RgbaImageHeader::new_rgb(16 + actual_w, 16 + actual_h, 3);
            hdr.is_tiled = true;
            hdr.tile_width = tw;
            hdr.tile_length = th;
            hdr.orientation = file_orient;
            for req in reqs {
                let mut src = MockRaster::new(
                    hdr.clone(),
                    vec![vec![0; tile.len()]; 3]
                        .into_iter()
                        .chain(std::iter::once(tile.clone()))
                        .collect(),
                );
                let padded = read_rgba_tile(&mut src, 16, 16, req, true).unwrap();
                let padded_alias = read_rgba_tile_padded(&mut src, 16, 16, req, true).unwrap();
                assert_eq!(padded, padded_alias);
                assert_eq!((padded.width, padded.height), (tw, th));

                let clipped = read_rgba_tile_clipped(&mut src, 16, 16, req, true).unwrap();
                assert_eq!((clipped.width, clipped.height), (actual_w, actual_h));

                let (flip_x, flip_y) = oriented_flips(file_orient, req);
                let req_bot = matches!(req, Orientation::BotLeft | Orientation::BotRight);
                let y_start = if req_bot { (th - actual_h) as usize } else { 0 };
                for wy in 0..actual_h as usize {
                    let sy = if flip_y {
                        actual_h as usize - 1 - wy
                    } else {
                        wy
                    };
                    for wx in 0..actual_w as usize {
                        let sx = if flip_x {
                            actual_w as usize - 1 - wx
                        } else {
                            wx
                        };
                        let px = padded.pixels[(y_start + wy) * tw as usize + wx];
                        assert_eq!(px, clipped.pixels[wy * actual_w as usize + wx]);
                        assert_eq!(
                            px,
                            pack_abgr(
                                u8::try_from(sx + 10).unwrap(),
                                u8::try_from(sy + 20).unwrap(),
                                77,
                                255
                            )
                        );
                    }
                    for wx in actual_w as usize..tw as usize {
                        assert_eq!(padded.pixels[(y_start + wy) * tw as usize + wx], 0);
                    }
                }
                let pad_rows = if req_bot {
                    0..(th - actual_h) as usize
                } else {
                    actual_h as usize..th as usize
                };
                for py in pad_rows {
                    for px_x in 0..tw as usize {
                        assert_eq!(padded.pixels[py * tw as usize + px_x], 0);
                    }
                }
            }
        }
    }

    #[test]
    fn abgr_sink_bounds_and_rgba_reader_windows_and_hooks() {
        let mut sink = AbgrBufferSink::try_new(2, 2, None).unwrap();
        assert!(sink.put_block(10, 0, 1, 1, &[1]).is_err());
        assert!(sink.put_block(0, 10, 1, 1, &[1]).is_err());
        assert!(sink.put_block(0, 0, 2, 2, &[1, 2]).is_err());
        assert!(sink.put_block(usize::MAX, 0, 2, 1, &[1, 2]).is_err());
        assert!(AbgrBufferSink::try_new(usize::MAX, 2, None).is_err());

        // 4x4 TopLeft RGB image with rps=2.
        let mut hdr = RgbaImageHeader::new_rgb(4, 4, 3);
        hdr.rows_per_strip = 2;
        let make_strip = |y_base: u8| -> Vec<u8> {
            let mut v = Vec::with_capacity(24);
            for y in 0..2u8 {
                for x in 0..4u8 {
                    v.extend_from_slice(&[(y_base + y) * 50 + x, x, y_base + y]);
                }
            }
            v
        };
        let mut src = MockRaster::new(hdr, vec![make_strip(0), make_strip(2)]);
        let mut reader = RgbaImageReader::begin_source(&src, true).unwrap();
        // Cropped BotLeft sub-window: w=2, h=2, col_offset=1, row_offset=1 -> rows 2, 1 (cols 1, 2).
        reader.col_offset = 1;
        reader.row_offset = 1;
        let mut out = vec![0u32; 4];
        reader.get(&mut src, &mut out, 2, 2).unwrap();
        assert_eq!(out[0] & 0xFF, 101);
        assert_eq!(out[1] & 0xFF, 102);
        assert_eq!(out[2] & 0xFF, 51);
        assert_eq!(out[3] & 0xFF, 52);

        // Oversized dst buffer anchored at bottom (dst_h - img_h).
        reader.col_offset = 0;
        reader.row_offset = 0;
        let mut big = vec![0u32; 4 * 6];
        reader.get(&mut src, &mut big, 4, 6).unwrap();
        assert_eq!(&big[..8], &[0u32; 8]);
        assert_eq!(big[8] & 0xFF, 150);

        // Zero-sized raster is Ok, short raster is Err, negative offset is Err.
        reader.get(&mut src, &mut [], 0, 0).unwrap();
        assert!(reader.get(&mut src, &mut out[..2], 2, 2).is_err());
        reader.row_offset = -1;
        assert!(reader.get(&mut src, &mut out, 2, 2).is_err());

        // Hook path with Separate tiled source + header mutation via prepare_for_rgba.
        let mut thdr = RgbaImageHeader::new_rgb(2, 2, 3);
        thdr.is_tiled = true;
        thdr.tile_width = 16;
        thdr.tile_length = 16;
        thdr.planar_config = PlanarConfig::Separate;
        let mut tsrc = MockRaster::new(
            thdr.clone(),
            vec![vec![10u8; 256], vec![20u8; 256], vec![30u8; 256]],
        );
        let mut mut_hdr = thdr.clone();
        mut_hdr.ycbcr = YCbCrConfig::bt601_default();
        let mut reader2 = RgbaImageReader::begin_source(&tsrc, true).unwrap();
        let mut hook = TestHook {
            contig_calls: 0,
            separate_calls: 0,
        };
        let mut hout = vec![0u32; 4];
        reader2.req_orientation = Orientation::TopLeft;
        reader2
            .get_with_hook(&mut tsrc, &mut hout, 2, 2, &mut hook)
            .unwrap();
        assert_eq!(hook.separate_calls, 1);
        assert_eq!(hout[0], pack_abgr(10, 20, 30, 255));

        // Contig hook + stop_on_err = false on missing strip.
        let mut shdr = RgbaImageHeader::new_rgb(2, 2, 3);
        shdr.rows_per_strip = 1;
        let mut ssrc = MockRaster::new(shdr, vec![vec![1, 2, 3, 4, 5, 6]]);
        let mut sreader = RgbaImageReader::begin_source(&ssrc, false).unwrap();
        let mut sh_out = vec![0u32; 4];
        sreader
            .get_with_hook(&mut ssrc, &mut sh_out, 2, 2, &mut hook)
            .unwrap();
        assert_eq!(hook.contig_calls, 1);
        assert_eq!(sreader.read_errors.len(), 1);
        sreader.end();
    }

    #[test]
    fn sample_format_void_cmyk_palette_lab_and_separate_gray16_alpha() {
        let mut void_hdr = RgbaImageHeader::new_rgb(2, 1, 3);
        void_hdr.sample_format = SampleFormat::Void;
        assert!(rgba_image_ok(&void_hdr).is_ok());

        let mut cmyk16 = RgbaImageHeader::new_rgb(2, 1, 4);
        cmyk16.photometric = Photometric::Separated;
        cmyk16.bits_per_sample = 16;
        assert!(rgba_image_ok(&cmyk16).is_err());

        let mut pal16 = RgbaImageHeader::new_rgb(2, 1, 1);
        pal16.photometric = Photometric::Palette;
        pal16.bits_per_sample = 16;
        assert!(rgba_image_ok(&pal16).is_err());

        let mut sep_pal2 = RgbaImageHeader::new_rgb(2, 1, 2);
        sep_pal2.photometric = Photometric::Palette;
        sep_pal2.planar_config = PlanarConfig::Separate;
        assert!(rgba_image_ok(&sep_pal2).is_err());

        let mut sep_lab = RgbaImageHeader::new_rgb(2, 1, 3);
        sep_lab.photometric = Photometric::CieLab;
        sep_lab.planar_config = PlanarConfig::Separate;
        assert!(rgba_image_ok(&sep_lab).is_err());

        // Separate Gray16 with UnassociatedAlpha uses bitdepth_16_to_8 + ua_to_aa.
        let mut g16_sep = RgbaImageHeader::new_rgb(2, 1, 2);
        g16_sep.photometric = Photometric::MinIsBlack;
        g16_sep.planar_config = PlanarConfig::Separate;
        g16_sep.bits_per_sample = 16;
        g16_sep.byte_order = ByteOrder::Little;
        g16_sep.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let g_plane = vec![0xFF, 0xFF, 0x00, 0x80]; // 65535 -> 255, 32768 -> 128
        let a_plane = vec![0x00, 0x80, 0xFF, 0xFF]; // 32768 -> 128, 65535 -> 255
        let mut src16 = MockRaster::new(g16_sep, vec![g_plane, a_plane]);
        let img16 = read_rgba_image_oriented(&mut src16, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            img16.pixels[0],
            pack_abgr(
                ua_to_aa(255, 128),
                ua_to_aa(255, 128),
                ua_to_aa(255, 128),
                128
            )
        );
        assert_eq!(img16.pixels[1], pack_abgr(128, 128, 128, 255));

        // Contig Gray1 (Msb2Lsb & Lsb2Msb, >= 8px + remainder) and Gray16 fast path (LE & BE).
        let mut g1_hdr = RgbaImageHeader::new_rgb(10, 1, 1);
        g1_hdr.photometric = Photometric::MinIsBlack;
        g1_hdr.bits_per_sample = 1;
        g1_hdr.fill_order = FillOrder::Msb2Lsb;
        let mut g1_src = MockRaster::new(g1_hdr.clone(), vec![vec![0b1000_0000, 0b0100_0000]]);
        let g1_img = read_rgba_image_oriented(&mut g1_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(g1_img.pixels[0], 0xFFFF_FFFF);
        assert_eq!(g1_img.pixels[9], 0xFFFF_FFFF);
        g1_hdr.fill_order = FillOrder::Lsb2Msb;
        g1_hdr.photometric = Photometric::MinIsWhite;
        let mut g1_lsb = MockRaster::new(g1_hdr, vec![vec![0x01, 0x02]]);
        let g1_lsb_img = read_rgba_image_oriented(&mut g1_lsb, Orientation::TopLeft, true).unwrap();
        assert_eq!(g1_lsb_img.pixels[0], 0xFF00_0000);
        assert_eq!(g1_lsb_img.pixels[9], 0xFF00_0000);

        let mut g16_contig = RgbaImageHeader::new_rgb(9, 1, 1);
        g16_contig.photometric = Photometric::MinIsWhite;
        g16_contig.bits_per_sample = 16;
        g16_contig.byte_order = ByteOrder::Little;
        let raw16: Vec<u8> = (0..9u16)
            .flat_map(|i| (i * 256 + 7).to_le_bytes())
            .collect();
        let mut g16_csrc = MockRaster::new(g16_contig, vec![raw16]);
        let g16_cimg = read_rgba_image_oriented(&mut g16_csrc, Orientation::TopLeft, true).unwrap();
        assert_eq!(g16_cimg.pixels[0], pack_abgr(255, 255, 255, 255));
        assert_eq!(g16_cimg.pixels[8], pack_abgr(247, 247, 247, 255));

        // Budget enforcement for Separate spp = 1000 (needed_planes == 1, plus cumulative check).
        let mut sep1000 = RgbaImageHeader::new_rgb(4096, 1, 1000);
        sep1000.photometric = Photometric::MinIsBlack;
        sep1000.planar_config = PlanarConfig::Separate;
        let mut bsrc = MockRaster::new(sep1000, vec![vec![0u8; 4096]]);
        bsrc.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16_384),
            max_cumulated_mem_alloc: Some(16_384),
            ..OpenOptions::default()
        }));
        assert!(read_rgba_image_oriented(&mut bsrc, Orientation::TopLeft, true).is_err());
    }

    #[test]
    fn separate_18_planes_palette_cmyk16_lab16_mock_tile_and_sample16() {
        // 1. MockRaster::prepare_for_rgba error/header-override & tiled read_decoded_tile path.
        let tile_hdr = RgbaImageHeader {
            is_tiled: true,
            tile_width: 16,
            tile_length: 16,
            tile_depth: 1,
            image_depth: 1,
            ..RgbaImageHeader::new_rgb(2, 1, 3)
        };
        let mut tile_buf = vec![0u8; 16 * 16 * 3];
        tile_buf[0..3].copy_from_slice(&[11, 22, 33]);
        let mut tile_mock = MockRaster::new(tile_hdr.clone(), vec![tile_buf]);
        let tile_img =
            read_rgba_image_oriented(&mut tile_mock, Orientation::TopLeft, true).unwrap();
        assert_eq!(tile_img.pixels[0], pack_abgr(11, 22, 33, 255));

        assert_oob(tile_mock.read_decoded_tile(99));

        let mut err_mock = MockRaster::new(RgbaImageHeader::new_rgb(2, 1, 3), vec![vec![0; 6]]);
        err_mock.prepare_err = true;
        assert!(read_rgba_image_oriented(&mut err_mock, Orientation::TopLeft, true).is_err());

        let mut swap_mock = MockRaster::new(RgbaImageHeader::new_rgb(1, 1, 3), vec![vec![9; 12]]);
        swap_mock.prepare_to = Some(RgbaImageHeader::new_rgb(2, 2, 3));
        assert!(read_rgba_image_oriented(&mut swap_mock, Orientation::TopLeft, true).is_ok());

        // Exercise RgbaImageReader header mutation else-arm (L804-809), overflow (L784-786), & clipped copy_from_slice (L968).
        let mut swap_mock2 = MockRaster::new(RgbaImageHeader::new_rgb(1, 1, 3), vec![vec![9; 12]]);
        swap_mock2.prepare_to = Some(RgbaImageHeader::new_rgb(2, 2, 3));
        let mut rdr_swap = RgbaImageReader::begin_source(&swap_mock2, true).unwrap();
        rdr_swap.header.photometric = Photometric::MinIsBlack;
        let mut dst_swap = vec![0u32; 4];
        rdr_swap.get(&mut swap_mock2, &mut dst_swap, 2, 2).unwrap();
        assert_eq!(dst_swap, [0, 0, pack_abgr(9, 9, 9, 255), 0]);
        let mut overflow_mock =
            MockRaster::new(RgbaImageHeader::new_rgb(2, 2, 3), vec![vec![9; 12]]);
        let mut rdr_ov = RgbaImageReader::begin_source(&overflow_mock, true).unwrap();
        assert!(
            rdr_ov
                .get(&mut overflow_mock, &mut dst_swap, u32::MAX, 2)
                .is_err()
        );
        rdr_ov.row_offset = 1;
        rdr_ov.col_offset = 0;
        rdr_ov.get(&mut overflow_mock, &mut dst_swap, 2, 2).unwrap();

        // Direct Mask 9-plane RowConverter + drive_blocks_into_dst + convert_separate_block_into (L1481-1482, 1498, 2062, 2199-2203).
        let mut mask_conv9 =
            RowConverter::prepare_with_ink_set(&RgbaImageHeader::new_rgb(2, 1, 3), 1).unwrap();
        mask_conv9.photometric = Photometric::Mask;
        mask_conv9.samples_per_pixel = 9;
        assert_eq!(mask_conv9.needed_planes(), 9);
        let mut sep9_hdr = RgbaImageHeader::new_rgb(2, 1, 9);
        sep9_hdr.planar_config = PlanarConfig::Separate;
        let mut sep9_src = MockRaster::new(sep9_hdr, vec![vec![10u8, 20]; 9]);
        let mut mask_dst = vec![0u32; 2];
        let mut sep9_scratch = SeparateRowScratch::default();
        let sep9_hdr_copy = sep9_src.header.clone();
        drive_blocks_into_dst(
            &mut sep9_src,
            &sep9_hdr_copy,
            &mask_conv9,
            &mut mask_dst,
            2,
            2,
            1,
            false,
            false,
            true,
            false,
            true,
        )
        .unwrap();
        let plane9 = [10u8, 20];
        let p9_ref: &[u8] = &plane9;
        mask_conv9
            .convert_separate_block_into(
                &[p9_ref; 9],
                2,
                2,
                1,
                &mut mask_dst,
                0,
                0,
                2,
                false,
                false,
                &mut sep9_scratch,
            )
            .unwrap();

        let mut flip_x_mock = MockRaster::new(
            RgbaImageHeader::new_rgb(2, 1, 3),
            vec![vec![1, 2, 3, 4, 5, 6]],
        );
        let mut rdr_fx = RgbaImageReader::begin_source(&flip_x_mock, true).unwrap();
        rdr_fx.req_orientation = Orientation::TopRight;
        let mut dst_fx = vec![0u32; 2];
        rdr_fx.get(&mut flip_x_mock, &mut dst_fx, 2, 1).unwrap();
        assert_eq!(dst_fx[0], pack_abgr(4, 5, 6, 255));

        // 2. PlanarConfig::Separate with > 16 planes (18 planes) exercises extra_lens / extra_slices
        //    in BOTH read_and_convert_block_into AND RgbaImageReader -> convert_separate_block_into (L1482, 1498, 2199-2203).
        let mut sep18 = RgbaImageHeader::new_rgb(2, 1, 18);
        sep18.planar_config = PlanarConfig::Separate;
        sep18.extra_samples = vec![ExtraSample::Unspecified; 15];
        let mut planes18 = vec![vec![0x10u8, 0x20]; 18];
        planes18[0] = vec![10, 40];
        planes18[1] = vec![20, 50];
        planes18[2] = vec![30, 60];
        let mut src18 = MockRaster::new(sep18, planes18);
        let img18 = read_rgba_image_oriented(&mut src18, Orientation::TopLeft, true).unwrap();
        assert_eq!(img18.pixels[0], pack_abgr(10, 20, 30, 0x10));
        let mut rdr18 = RgbaImageReader::begin_source(&src18, true).unwrap();
        let mut dst18 = vec![0u32; 2];
        rdr18.get(&mut src18, &mut dst18, 2, 1).unwrap();
        assert_eq!(dst18[0], pack_abgr(10, 20, 30, 0x10));

        // MinIsWhite 16-bit Separate spp=2 (L2309) & Gray16 Contig spp=2 (L2669) + OOM sweeps (L413,424,799,1047,1357,1375,1490,1537,1622).
        let mut g16_sep_hdr = RgbaImageHeader::new_rgb(2, 1, 2);
        g16_sep_hdr.photometric = Photometric::MinIsWhite;
        g16_sep_hdr.bits_per_sample = 16;
        g16_sep_hdr.planar_config = PlanarConfig::Separate;
        g16_sep_hdr.extra_samples = vec![ExtraSample::AssociatedAlpha];
        let g16_conv = RowConverter::prepare_with_ink_set(&g16_sep_hdr, 1).unwrap();
        let mut out_g16 = [0u32; 2];
        let mut scratch_g = SeparateRowScratch::default();
        g16_conv
            .convert_separate_row(
                &[&[0, 0, 0xFF, 0xFF], &[0, 0x80, 0, 0xFF]],
                2,
                &mut out_g16,
                &mut scratch_g,
            )
            .unwrap();

        let mut g16_ctg_hdr = g16_sep_hdr.clone();
        g16_ctg_hdr.planar_config = PlanarConfig::Contig;
        let g16_ctg_conv = RowConverter::prepare_with_ink_set(&g16_ctg_hdr, 1).unwrap();
        g16_ctg_conv.convert_gray_contig_row(
            &[0, 0x10, 0, 0x80, 0, 0x20, 0, 0xFF],
            2,
            true,
            &mut out_g16,
        );

        for lim in [1u64, 16, 48] {
            let lim_opts = OpenOptions {
                max_single_mem_alloc: Some(lim),
                max_cumulated_mem_alloc: Some(lim),
                ..OpenOptions::default()
            };
            let mut m_sep = MockRaster::new(src18.header.clone(), src18.units.clone());
            m_sep.tracker = Some(AllocTracker::new(&lim_opts));
            let res_img = read_rgba_image_oriented(&mut m_sep, Orientation::TopLeft, true);
            let res_strip = read_rgba_strip(&mut m_sep, 0, Orientation::TopLeft, true);
            if lim == 1 {
                assert_alloc_limit(res_img);
                assert_alloc_limit(res_strip);
            } else {
                assert_eq!(res_img.unwrap().pixels[0], pack_abgr(10, 20, 30, 0x10));
                assert_eq!(res_strip.unwrap().pixels[0], pack_abgr(10, 20, 30, 0x10));
            }
            let mut m_err = MockRaster::new(RgbaImageHeader::new_rgb(2, 1, 3), vec![vec![0; 6]]);
            m_err.prepare_err = true;
            let mut r = RgbaImageReader::begin_source(&m_err, true).unwrap();
            assert_invalid_param(r.get(&mut m_err, &mut [0u32; 2], 2, 1));
            assert_invalid_param(read_rgba_strip(&mut m_err, 0, Orientation::TopLeft, true));
            let mut m_tile_err = tile_mock.header.clone();
            m_tile_err.tile_width = 16;
            m_tile_err.tile_length = 16;
            let mut m_te = MockRaster::new(m_tile_err, tile_mock.units.clone());
            m_te.prepare_err = true;
            assert_invalid_param(read_rgba_tile(&mut m_te, 0, 0, Orientation::TopLeft, true));
        }

        // 3. Direct RowConverter::convert_separate_row for Palette, CMYK16, Lab8, Lab16, LogL + read_sample_u8(16).
        let mut pal_hdr = RgbaImageHeader::new_rgb(2, 1, 1);
        pal_hdr.photometric = Photometric::Palette;
        pal_hdr.color_map = Some(ColorMap::from_tag_slice(&[0u16; 256 * 3], 8).unwrap());
        let pal_conv = RowConverter::prepare_with_ink_set(&pal_hdr, 1).unwrap();
        let mut out2 = [0u32; 2];
        let mut scratch = SeparateRowScratch::default();
        pal_conv
            .convert_separate_row(&[&[0, 1]], 2, &mut out2, &mut scratch)
            .unwrap();

        let mut cmyk_hdr = RgbaImageHeader::new_rgb(2, 1, 4);
        cmyk_hdr.photometric = Photometric::Separated;
        let mut cmyk_conv = RowConverter::prepare_with_ink_set(&cmyk_hdr, 1).unwrap();
        cmyk_conv.bits_per_sample = 16;
        cmyk_conv
            .convert_separate_row(
                &[
                    &[0, 0, 0, 0xFF],
                    &[0, 0, 0, 0],
                    &[0, 0, 0, 0],
                    &[0, 0, 0, 0],
                ],
                2,
                &mut out2,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(out2[0], pack_abgr(255, 255, 255, 255));

        let mut lab8_hdr = RgbaImageHeader::new_rgb(2, 1, 3);
        lab8_hdr.photometric = Photometric::CieLab;
        let mut lab_conv = RowConverter::prepare_with_ink_set(&lab8_hdr, 1).unwrap();
        lab_conv
            .convert_separate_row(&[&[255, 0], &[0, 0], &[0, 0]], 2, &mut out2, &mut scratch)
            .unwrap();
        lab_conv.bits_per_sample = 16;
        lab_conv
            .convert_separate_row(
                &[&[0xFF, 0xFF, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 0]],
                2,
                &mut out2,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(lab_conv.read_sample_u8(&[0x00, 0xAB, 0x00, 0xCD], 1), 0xCD);
        lab_conv.bits_per_sample = 8;
        assert_eq!(lab_conv.read_sample_u8(&[11, 42], 1), 42);
        lab_conv.bits_per_sample = 32;
        lab_conv.sample_format = SampleFormat::Uint;
        let expected_u32_byte = (lab_conv.byte_order.read_u32([0, 0, 0, 0x55]) >> 24) as u8;
        assert_eq!(
            lab_conv.read_sample_u8(&[0, 0, 0, 0, 0, 0, 0, 0x55], 1),
            expected_u32_byte
        );

        let mut logl_hdr = RgbaImageHeader::new_rgb(2, 1, 1);
        logl_hdr.photometric = Photometric::LogL;
        let logl_conv = RowConverter::prepare_with_ink_set(&logl_hdr, 1).unwrap();
        logl_conv
            .convert_separate_row(&[&[0; 4]], 2, &mut out2, &mut scratch)
            .unwrap();
    }

    #[test]
    fn wave3a_separate_gray16_bitdepth_and_spp4_default_alpha() {
        // S1-T20-CONF-W3A-001 (part 1): Separate MinIsBlack 16-bit spp=1 uses >> 8,
        // while spp=2,3 without alpha use Bitdepth16To8 ((v + 128) / 257).
        let vals = [129u16, 4836, 32768, 57997];
        let g_plane: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut hdr1 = RgbaImageHeader::new_rgb(4, 1, 1);
        hdr1.photometric = Photometric::MinIsBlack;
        hdr1.bits_per_sample = 16;
        hdr1.planar_config = PlanarConfig::Separate;
        hdr1.byte_order = ByteOrder::Little;
        let mut src1 = MockRaster::new(hdr1, vec![g_plane.clone()]);
        let img1 = read_rgba_image_oriented(&mut src1, Orientation::TopLeft, true).unwrap();
        assert_eq!(
            img1.pixels,
            [0u8, 18, 128, 226].map(|g| pack_abgr(g, g, g, 255))
        );

        for spp in [2u16, 3] {
            for extra in [
                Vec::new(),
                vec![ExtraSample::Unspecified; usize::from(spp - 1)],
            ] {
                let mut hdr = RgbaImageHeader::new_rgb(4, 1, spp);
                hdr.photometric = Photometric::MinIsBlack;
                hdr.bits_per_sample = 16;
                hdr.planar_config = PlanarConfig::Separate;
                hdr.byte_order = ByteOrder::Little;
                hdr.extra_samples = extra;
                let mut units = vec![g_plane.clone()];
                units.resize(usize::from(spp), vec![0xAAu8; 8]);
                let mut src = MockRaster::new(hdr, units);
                let img = read_rgba_image_oriented(&mut src, Orientation::TopLeft, true).unwrap();
                assert_eq!(
                    img.pixels,
                    [1u8, 19, 128, 226].map(|g| pack_abgr(g, g, g, 255)),
                    "Separate MinIsBlack 16-bit spp={spp}"
                );
            }
        }

        // S1-T20-CONF-W3A-001 (part 2): Separate MinIsBlack spp >= 4 uses plane-1 alpha under DefaultLibTiff
        // when extra_samples is empty or Unspecified, and alpha=255 under StrictSpec.
        for spp in [4u16, 5] {
            for policy in [AlphaPolicy::DefaultLibTiff, AlphaPolicy::StrictSpec] {
                for extra in [
                    Vec::new(),
                    vec![ExtraSample::Unspecified; usize::from(spp - 1)],
                ] {
                    // 8-bit
                    let mut h8 = RgbaImageHeader::new_rgb(2, 1, spp);
                    h8.photometric = Photometric::MinIsBlack;
                    h8.planar_config = PlanarConfig::Separate;
                    h8.alpha_policy = policy;
                    h8.extra_samples = extra.clone();
                    let mut u8_planes = vec![vec![10u8, 50], vec![100u8, 200]];
                    u8_planes.resize(usize::from(spp), vec![77u8; 2]);
                    let mut s8 = MockRaster::new(h8, u8_planes);
                    let img8 =
                        read_rgba_image_oriented(&mut s8, Orientation::TopLeft, true).unwrap();
                    let (a0, a1) = if policy == AlphaPolicy::DefaultLibTiff {
                        (100, 200)
                    } else {
                        (255, 255)
                    };
                    assert_eq!(img8.pixels[0], pack_abgr(10, 10, 10, a0));
                    assert_eq!(img8.pixels[1], pack_abgr(50, 50, 50, a1));

                    // 16-bit
                    let mut h16 = RgbaImageHeader::new_rgb(2, 1, spp);
                    h16.photometric = Photometric::MinIsBlack;
                    h16.bits_per_sample = 16;
                    h16.byte_order = ByteOrder::Little;
                    h16.planar_config = PlanarConfig::Separate;
                    h16.alpha_policy = policy;
                    h16.extra_samples = extra;
                    let a_plane16: Vec<u8> = [25700u16, 51400u16]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect();
                    let mut u16_planes = vec![g_plane[..4].to_vec(), a_plane16];
                    u16_planes.resize(usize::from(spp), vec![0u8; 4]);
                    let mut s16 = MockRaster::new(h16, u16_planes);
                    let img16 =
                        read_rgba_image_oriented(&mut s16, Orientation::TopLeft, true).unwrap();
                    let (a16_0, a16_1) = if policy == AlphaPolicy::DefaultLibTiff {
                        (100, 200)
                    } else {
                        (255, 255)
                    };
                    assert_eq!(img16.pixels[0], pack_abgr(1, 1, 1, a16_0));
                    assert_eq!(img16.pixels[1], pack_abgr(19, 19, 19, a16_1));
                }
            }
        }
    }

    #[test]
    fn wave3a_oob_offsets_and_ieeefp_rejection() {
        // S1-T20-CONF-W3A-002: OOB col_offset or row_offset fails before decoding.
        for is_tiled in [false, true] {
            let mut hdr = RgbaImageHeader::new_rgb(4, 3, 3);
            if is_tiled {
                hdr.is_tiled = true;
                hdr.tile_width = 4;
                hdr.tile_length = 4;
            }
            let mut src = MockRaster::new(hdr, Vec::new());
            let mut reader = RgbaImageReader::begin_source(&src, true).unwrap();
            let mut out = vec![0u32; 4 * 3];
            let mut hook = TestHook {
                contig_calls: 0,
                separate_calls: 0,
            };

            reader.col_offset = 4;
            reader.row_offset = 0;
            assert_oob(reader.get(&mut src, &mut out, 4, 3));
            assert_oob(reader.get_with_hook(&mut src, &mut out, 4, 3, &mut hook));

            reader.col_offset = 0;
            reader.row_offset = 3;
            assert_oob(reader.get(&mut src, &mut out, 4, 3));
            assert_oob(reader.get_with_hook(&mut src, &mut out, 4, 3, &mut hook));
            assert_eq!(src.read_calls, 0);
            assert_eq!(hook.contig_calls, 0);
        }

        // S1-T20-CONF-W3A-003: SampleFormat::IeeeFp rejected for Palette, Separated, YCbCr, and Lab.
        let mut pal_hdr = RgbaImageHeader::new_rgb(2, 1, 1);
        pal_hdr.photometric = Photometric::Palette;
        pal_hdr.sample_format = SampleFormat::IeeeFp;
        pal_hdr.color_map = Some(ColorMap::from_tag_slice(&[0u16; 256 * 3], 8).unwrap());
        assert_invalid_param(rgba_image_ok(&pal_hdr));

        let mut sep_hdr = RgbaImageHeader::new_rgb(2, 1, 4);
        sep_hdr.photometric = Photometric::Separated;
        sep_hdr.sample_format = SampleFormat::IeeeFp;
        assert_invalid_param(rgba_image_ok(&sep_hdr));

        let mut ycbcr_hdr = RgbaImageHeader::new_rgb(2, 1, 3);
        ycbcr_hdr.photometric = Photometric::YCbCr;
        ycbcr_hdr.sample_format = SampleFormat::IeeeFp;
        assert_invalid_param(rgba_image_ok(&ycbcr_hdr));

        for lab_photo in [
            Photometric::CieLab,
            Photometric::IccLab,
            Photometric::ItuLab,
        ] {
            let mut lab_hdr = RgbaImageHeader::new_rgb(2, 1, 3);
            lab_hdr.photometric = lab_photo;
            lab_hdr.sample_format = SampleFormat::IeeeFp;
            assert_invalid_param(rgba_image_ok(&lab_hdr));
        }
    }

    #[test]
    fn wave3a_run_hook_block_oom_tiledepth_and_sink_live_accounting() {
        // SAFE-S1T20-W3-001: run_hook_block enforces spp metadata + est_unit BEFORE resizing plane_bufs/lens.
        let mut hook = TestHook {
            contig_calls: 0,
            separate_calls: 0,
        };
        let mut hdr_huge_spp = RgbaImageHeader::new_rgb(1, 1, u16::MAX);
        hdr_huge_spp.planar_config = PlanarConfig::Separate;
        let mut src_huge = MockRaster::new(hdr_huge_spp, Vec::new());
        src_huge.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1_024),
            max_cumulated_mem_alloc: Some(1_024),
            ..OpenOptions::default()
        }));
        let mut rdr_huge = RgbaImageReader::begin_source(&src_huge, true).unwrap();
        let mut out1 = [0u32; 1];
        assert_alloc_limit(rdr_huge.get_with_hook(&mut src_huge, &mut out1, 1, 1, &mut hook));
        assert_eq!(src_huge.read_calls, 0);

        let mut hdr_1000 = RgbaImageHeader::new_rgb(4096, 1, 1000);
        hdr_1000.planar_config = PlanarConfig::Separate;
        let mut src_1000 = MockRaster::new(hdr_1000, Vec::new());
        src_1000.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(24_576),
            max_cumulated_mem_alloc: Some(24_576),
            ..OpenOptions::default()
        })));
        let mut rdr_1000 = RgbaImageReader::begin_source(&src_1000, true).unwrap();
        let mut out_4k = vec![0u32; 4096];
        assert_alloc_limit(rdr_1000.get_with_hook(&mut src_1000, &mut out_4k, 4096, 1, &mut hook));
        assert_eq!(src_1000.read_calls, 0);
        assert_eq!(src_1000.tracker_arc.as_ref().unwrap().used_bytes(), 0);

        // SAFE-S1T20-W3-003: estimate_unit_bytes multiplies by tile_depth.max(1) when is_tiled.
        let mut td_hdr = RgbaImageHeader::new_rgb(2048, 2048, 3);
        td_hdr.is_tiled = true;
        td_hdr.tile_width = 16;
        td_hdr.tile_length = 16;
        td_hdr.tile_depth = 16_384;
        assert_eq!(estimate_unit_bytes(&td_hdr, 16, 16), 16 * 3 * 16 * 16_384);
        td_hdr.tile_depth = 0;
        assert_eq!(estimate_unit_bytes(&td_hdr, 16, 16), 16 * 3 * 16);
        td_hdr.tile_depth = 16_384;
        let mut td_src = MockRaster::new(td_hdr, Vec::new());
        td_src.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(18 * 1024 * 1024),
            max_cumulated_mem_alloc: Some(18 * 1024 * 1024),
            ..OpenOptions::default()
        })));
        assert_alloc_limit(read_rgba_image_oriented(
            &mut td_src,
            Orientation::TopLeft,
            true,
        ));
        assert_eq!(td_src.read_calls, 0);
        assert_eq!(td_src.tracker_arc.as_ref().unwrap().used_bytes(), 0);

        // SAFE-S1T20-W3-002 & SAFE-S1T20-W3-004: OwnedAllocReservation stays live across decode
        // and AbgrBufferSink::live_bytes() is reserved & enforced in drive_sink_blocks.
        let mut live_hdr = RgbaImageHeader::new_rgb(16, 8, 3);
        live_hdr.rows_per_strip = 4;
        let arc_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            ..OpenOptions::default()
        }));
        let mut live_src = MockRaster::new(live_hdr.clone(), vec![vec![7u8; 16 * 4 * 3]; 2]);
        live_src.tracker_arc = Some(Arc::clone(&arc_tracker));
        let img = read_rgba_image_oriented(&mut live_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img.pixels.len(), 128);
        assert_eq!(live_src.observed_used_bytes, vec![512, 512]);
        assert_eq!(arc_tracker.used_bytes(), 0);

        // AbgrBufferSink::try_new preserves signature and accounts sink.live_bytes() (512 B) + block (256 B) = 768 B.
        let mut sink = AbgrBufferSink::try_new(16, 8, Some(&arc_tracker)).unwrap();
        assert_eq!(sink.live_bytes(), 512);
        assert_eq!(arc_tracker.used_bytes(), 0);
        let tight_arc = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(600),
            max_cumulated_mem_alloc: Some(600),
            ..OpenOptions::default()
        }));
        live_src.tracker_arc = Some(Arc::clone(&tight_arc));
        live_src.observed_used_bytes.clear();
        assert_alloc_limit(read_rgba_image_with_sink(&mut live_src, &mut sink, true));
        assert_eq!(tight_arc.used_bytes(), 0);

        // Fallback (alloc_tracker_arc == None) also enforces sink.live_bytes() + block_live_bytes.
        live_src.tracker_arc = None;
        live_src.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(600),
            max_cumulated_mem_alloc: Some(600),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(read_rgba_image_with_sink(&mut live_src, &mut sink, true));

        // check_rgba_budget validates single per-element, not falsely failing max_single on sum.
        let split_tracker = AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(100),
            max_cumulated_mem_alloc: Some(200),
            ..OpenOptions::default()
        });
        assert!(check_rgba_budget(Some(&split_tracker), &[80, 60]).is_ok());
        assert_alloc_limit(check_rgba_budget(Some(&split_tracker), &[80, 60, 70]));
    }

    struct GrowingSink(u64);

    impl PixelSink for GrowingSink {
        fn live_bytes(&self) -> u64 {
            self.0
        }
        fn put_block(
            &mut self,
            _x0: usize,
            _y0: usize,
            _block_w: usize,
            _block_h: usize,
            _abgr_block: &[u32],
        ) -> Result<()> {
            self.0 = 10_000;
            Ok(())
        }
    }

    #[test]
    fn wave3a_coverage_closure_rgba_hooks_separate_planes_and_budgets() {
        use crate::common::compression;
        use crate::ifd::ContainerFormat;
        use crate::io::MemIo;
        use crate::raster_io::TiffFile;
        use crate::tags::{TagValue, tag_ids};

        // 1. try_reserve_exact_rgba helper (success + OOM error)
        let mut reserve_vec = Vec::<u8>::new();
        try_reserve_exact_rgba(&mut reserve_vec, 8, 8).unwrap();
        assert_alloc_limit(try_reserve_exact_rgba(&mut reserve_vec, usize::MAX, 99));

        // 2. Direct SeparatePlaneReservations with spp = 5 and 6
        let arc_res_t = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            ..OpenOptions::default()
        }));
        let mut spr = SeparatePlaneReservations::new(Arc::clone(&arc_res_t));
        spr.ensure_len(3).unwrap();
        spr.ensure_len(5).unwrap();
        spr.ensure_len(5).unwrap();
        spr.ensure_len(6).unwrap();
        spr.reserve_plane(0, 0).unwrap();
        spr.reserve_plane(0, 64).unwrap();
        spr.reserve_plane(0, 128).unwrap();
        spr.reserve_plane(4, 32).unwrap();
        spr.reserve_plane(4, 64).unwrap();
        spr.reserve_plane(99, 64).unwrap();
        assert_eq!(arc_res_t.used_bytes(), 192);
        spr.release_plane(0);
        spr.release_plane(1);
        spr.release_plane(4);
        spr.release_plane(99);
        assert_eq!(arc_res_t.used_bytes(), 0);

        let tiny_spr_t = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            max_cumulated_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        let mut tiny_spr = SeparatePlaneReservations::new(tiny_spr_t);
        assert_alloc_limit(tiny_spr.ensure_len(5));

        // 3. Real TiffFile with get_with_hook in PlanarConfig::Separate, spp = 5 (2 strips -> exercises
        //    check_separate_planes_budget uncapped L430, SeparatePlaneReservations spp=5, and strip-2 reuse)
        for opts in [
            OpenOptions::default(),
            OpenOptions {
                max_single_mem_alloc: Some(4096),
                max_cumulated_mem_alloc: Some(4096),
                ..OpenOptions::default()
            },
        ] {
            let mut tf =
                TiffFile::create(MemIo::new(), ContainerFormat::classic_le(), opts.clone())
                    .unwrap();
            tf.set_field(tag_ids::IMAGEWIDTH, TagValue::Longs(vec![4]))
                .unwrap();
            tf.set_field(tag_ids::IMAGELENGTH, TagValue::Longs(vec![2]))
                .unwrap();
            tf.set_field(tag_ids::BITSPERSAMPLE, TagValue::Shorts(vec![8]))
                .unwrap();
            tf.set_field(tag_ids::SAMPLESPERPIXEL, TagValue::Shorts(vec![5]))
                .unwrap();
            tf.set_field(
                tag_ids::PHOTOMETRIC,
                TagValue::Shorts(vec![Photometric::MinIsBlack as u16]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::PLANARCONFIG,
                TagValue::Shorts(vec![PlanarConfig::Separate as u16]),
            )
            .unwrap();
            tf.set_field(
                tag_ids::COMPRESSION,
                TagValue::Shorts(vec![compression::NONE]),
            )
            .unwrap();
            tf.set_field(tag_ids::ROWSPERSTRIP, TagValue::Longs(vec![1]))
                .unwrap();
            tf.set_field(tag_ids::EXTRASAMPLES, TagValue::Shorts(vec![1, 0, 0, 0]))
                .unwrap();
            // 2 strips * 5 planes = 10 strips total
            for strip in 0..10u32 {
                let val = u8::try_from(20 + strip * 10).unwrap();
                tf.write_encoded_strip(strip, &[val; 4]).unwrap();
            }
            assert!(tf.write_directory().unwrap() >= 8);
            let raw = tf.into_io().into_vec();

            let mut rt = TiffFile::open_with_options(
                MemIo::read_only(raw),
                "r",
                opts,
                crate::ifd::IfdReadOptions::default(),
            )
            .unwrap();
            let mut rdr = RgbaImageReader::begin_source(&rt, true).unwrap();
            let mut out = vec![0u32; 8];
            let mut hook = TestHook {
                contig_calls: 0,
                separate_calls: 0,
            };
            rdr.get_with_hook(&mut rt, &mut out, 4, 2, &mut hook)
                .unwrap();
            assert_eq!(hook.separate_calls, 2);
            // BotLeft flips strip 0 (y0=0) -> row 1, strip 1 (y0=1) -> row 0
            assert_eq!(out[0], pack_abgr(30, 50, 70, 255));
            assert_eq!(out[4], pack_abgr(20, 40, 60, 255));
        }

        // 4. MockRaster get_with_hook error/budget edge cases (tracker_arc Some + None, spp=5)
        let mut sep5_hdr = RgbaImageHeader::new_rgb(4, 2, 5);
        sep5_hdr.photometric = Photometric::MinIsBlack;
        sep5_hdr.planar_config = PlanarConfig::Separate;
        sep5_hdr.rows_per_strip = 1;
        sep5_hdr.extra_samples = vec![ExtraSample::AssociatedAlpha; 4];
        let mut sep5_units = vec![vec![50u8; 4]; 10];
        // Uncapped non-arc tracker & capped non-arc tracker (L1695, L1724)
        let mut m_non_arc = MockRaster::new(sep5_hdr.clone(), sep5_units.clone());
        m_non_arc.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(2048),
            max_cumulated_mem_alloc: Some(2048),
            ..OpenOptions::default()
        }));
        let mut hook = TestHook {
            contig_calls: 0,
            separate_calls: 0,
        };
        let mut out_sep5 = vec![0u32; 8];
        RgbaImageReader::begin_source(&m_non_arc, true)
            .unwrap()
            .get_with_hook(&mut m_non_arc, &mut out_sep5, 4, 2, &mut hook)
            .unwrap();
        assert_eq!(hook.separate_calls, 2);

        // Oversized last-plane unit causes post-loop check_separate_planes_budget failure in run_hook_block (L1729)
        sep5_units[8] = vec![0u8; 400];
        let mut m_post_err = MockRaster::new(sep5_hdr.clone(), sep5_units.clone());
        m_post_err.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(300),
            max_cumulated_mem_alloc: Some(300),
            ..OpenOptions::default()
        }));
        let mut r_post = RgbaImageReader::begin_source(&m_post_err, true).unwrap();
        assert_alloc_limit(r_post.get_with_hook(&mut m_post_err, &mut out_sep5, 4, 2, &mut hook));

        // Mid-loop check_separate_planes_budget failure in run_hook_block (L1695)
        let mut m_mid_err = MockRaster::new(sep5_hdr.clone(), vec![vec![0u8; 100]; 10]);
        m_mid_err.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(280),
            max_cumulated_mem_alloc: Some(280),
            ..OpenOptions::default()
        }));
        let mut r_mid = RgbaImageReader::begin_source(&m_mid_err, true).unwrap();
        assert_alloc_limit(r_mid.get_with_hook(&mut m_mid_err, &mut out_sep5, 4, 2, &mut hook));

        // Arc tracker on MockRaster in run_hook_block: missing plane with stop_on_err=false (L1708-1713)
        // and tight arc cap failing check_rgba_budget inside loop (L1694) and Contig hook edge paths (L1604, 1606, 1613)
        let mut m_arc_missing = MockRaster::new(sep5_hdr.clone(), vec![vec![1u8; 4]; 4]);
        m_arc_missing.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        })));
        let mut r_miss = RgbaImageReader::begin_source(&m_arc_missing, false).unwrap();
        r_miss
            .get_with_hook(&mut m_arc_missing, &mut out_sep5, 4, 2, &mut hook)
            .unwrap();
        assert_eq!(r_miss.read_errors.len(), 2);

        let mut m_arc_loop_oom = MockRaster::new(sep5_hdr.clone(), vec![vec![1u8; 30]; 10]);
        m_arc_loop_oom.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(320),
            max_cumulated_mem_alloc: Some(320),
            ..OpenOptions::default()
        })));
        let mut r_aoom = RgbaImageReader::begin_source(&m_arc_loop_oom, true).unwrap();
        assert_alloc_limit(r_aoom.get_with_hook(
            &mut m_arc_loop_oom,
            &mut out_sep5,
            4,
            2,
            &mut hook,
        ));

        // Contig hook: tiled read_decoded_tile_into (L1606), pre-read OOM (L1604), post-read OOM (L1613)
        let mut ctg_tile_hdr = RgbaImageHeader::new_rgb(2, 2, 3);
        ctg_tile_hdr.is_tiled = true;
        ctg_tile_hdr.tile_width = 16;
        ctg_tile_hdr.tile_length = 16;
        let mut ctg_tile_src = MockRaster::new(ctg_tile_hdr, vec![vec![7u8; 16 * 16 * 3]]);
        let mut ctg_tile_out = vec![0u32; 4];
        RgbaImageReader::begin_source(&ctg_tile_src, true)
            .unwrap()
            .get_with_hook(&mut ctg_tile_src, &mut ctg_tile_out, 2, 2, &mut hook)
            .unwrap();

        let mut ctg_hook_oom =
            MockRaster::new(RgbaImageHeader::new_rgb(2, 1, 3), vec![vec![1u8; 40]]);
        ctg_hook_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            max_cumulated_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        let mut out_2 = [0u32; 2];
        assert_alloc_limit(
            RgbaImageReader::begin_source(&ctg_hook_oom, true)
                .unwrap()
                .get_with_hook(&mut ctg_hook_oom, &mut out_2, 2, 1, &mut hook),
        );
        ctg_hook_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(32),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(
            RgbaImageReader::begin_source(&ctg_hook_oom, true)
                .unwrap()
                .get_with_hook(&mut ctg_hook_oom, &mut out_2, 2, 1, &mut hook),
        );

        // 5. drive_sink_blocks: tiled with tracker_arc (L1476), tiled without tracker_arc (L1477),
        //    tiled errors (L1480-1484), partial trailing strip (L1503), and sink growth failure
        let mut tiled_hdr = RgbaImageHeader::new_rgb(16, 16, 3);
        tiled_hdr.is_tiled = true;
        tiled_hdr.tile_width = 16;
        tiled_hdr.tile_length = 16;
        let mut tiled_src = MockRaster::new(tiled_hdr.clone(), vec![vec![5u8; 16 * 16 * 3]]);
        tiled_src.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        })));
        let mut tiled_sink = AbgrBufferSink::try_new(16, 16, None).unwrap();
        let (_, tiled_errs) =
            read_rgba_image_with_sink(&mut tiled_src, &mut tiled_sink, true).unwrap();
        assert!(tiled_errs.is_empty());
        assert_eq!(tiled_src.observed_used_bytes.len(), 1); // L3511 hit!

        let mut tiled_no_arc = MockRaster::new(tiled_hdr.clone(), vec![vec![5u8; 16 * 16 * 3]]);
        let mut tiled_sink2 = AbgrBufferSink::try_new(16, 16, None).unwrap();
        let (_, tiled_errs2) =
            read_rgba_image_with_sink(&mut tiled_no_arc, &mut tiled_sink2, true).unwrap();
        assert!(tiled_errs2.is_empty());

        let mut tiled_err_src = MockRaster::new(tiled_hdr, Vec::new());
        let mut tiled_sink_err = AbgrBufferSink::try_new(16, 16, None).unwrap();
        assert!(read_rgba_image_with_sink(&mut tiled_err_src, &mut tiled_sink_err, true).is_err());
        let (_, tiled_tol_errs) =
            read_rgba_image_with_sink(&mut tiled_err_src, &mut tiled_sink_err, false).unwrap();
        assert_eq!(tiled_tol_errs.len(), 1);

        // Partial trailing strip in drive_sink_blocks (height=5, rps=4 -> strip 0 has 4 rows, strip 1 has 1 row)
        let mut partial_hdr = RgbaImageHeader::new_rgb(4, 5, 3);
        partial_hdr.rows_per_strip = 4;
        let mut partial_src =
            MockRaster::new(partial_hdr, vec![vec![9u8; 4 * 4 * 3], vec![7u8; 4 * 3]]);
        let mut partial_sink = AbgrBufferSink::try_new(4, 5, None).unwrap();
        let (_, partial_errs) =
            read_rgba_image_with_sink(&mut partial_src, &mut partial_sink, true).unwrap();
        assert!(partial_errs.is_empty());

        let mut grow_sink = GrowingSink(64);
        assert_alloc_limit(read_rgba_image_with_sink(
            &mut tiled_src,
            &mut grow_sink,
            true,
        ));

        // 6. read_and_convert_block_into remaining branches (L1799, L1822, L1840, L1857, L1874-1876, L1880, L1918):
        // L1822 (2-strip separate reuse) and L1857 (tiled separate read_decoded_tile_into)
        let mut sep_2strip_hdr = RgbaImageHeader::new_rgb(2, 2, 3);
        sep_2strip_hdr.planar_config = PlanarConfig::Separate;
        sep_2strip_hdr.rows_per_strip = 1;
        let mut sep_2strip_src = MockRaster::new(sep_2strip_hdr, vec![vec![3u8; 2]; 6]);
        let img_2s =
            read_rgba_image_oriented(&mut sep_2strip_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img_2s.pixels.len(), 4);

        let mut sep_tiled_hdr = RgbaImageHeader::new_rgb(2, 2, 3);
        sep_tiled_hdr.planar_config = PlanarConfig::Separate;
        sep_tiled_hdr.is_tiled = true;
        sep_tiled_hdr.tile_width = 16;
        sep_tiled_hdr.tile_length = 16;
        let mut sep_tiled_src = MockRaster::new(sep_tiled_hdr, vec![vec![4u8; 256]; 3]);
        let img_ts =
            read_rgba_image_oriented(&mut sep_tiled_src, Orientation::TopLeft, true).unwrap();
        assert_eq!(img_ts.pixels[0], pack_abgr(4, 4, 4, 255));

        // L1799: Contig buffer grows larger than est_unit during read_decoded_strip_into
        let mut ctg_oversize =
            MockRaster::new(RgbaImageHeader::new_rgb(2, 1, 3), vec![vec![1u8; 200]]);
        ctg_oversize.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(128),
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(read_rgba_image_oriented(
            &mut ctg_oversize,
            Orientation::TopLeft,
            true,
        ));

        // L1840: Separate plane_res_arc runs out of cumulated budget on plane 1 after plane 0 reserves
        let mut sep_rgb_hdr = RgbaImageHeader::new_rgb(8, 1, 3);
        sep_rgb_hdr.planar_config = PlanarConfig::Separate;
        let mut sep_p1_oom = MockRaster::new(sep_rgb_hdr.clone(), vec![vec![1u8; 24]; 3]);
        sep_p1_oom.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(58),
            max_cumulated_mem_alloc: Some(58),
            ..OpenOptions::default()
        })));
        assert_alloc_limit(read_rgba_image_oriented(
            &mut sep_p1_oom,
            Orientation::TopLeft,
            true,
        ));

        // L1874-1876: Separate plane_res_arc with missing plane 1 and stop_on_err=false
        let mut sep_miss = MockRaster::new(sep_rgb_hdr.clone(), vec![vec![1u8; 8]]);
        sep_miss.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(512),
            max_cumulated_mem_alloc: Some(512),
            ..OpenOptions::default()
        })));
        let img_miss =
            read_rgba_image_oriented(&mut sep_miss, Orientation::TopLeft, false).unwrap();
        assert_eq!(img_miss.read_errors.len(), 1);

        // L1880: Separate non-arc post-loop check_separate_planes_budget fails when last plane buffer grew past est_unit
        let mut sep_post_grow =
            MockRaster::new(sep_rgb_hdr, vec![vec![1u8; 8], vec![2u8; 8], vec![3u8; 20]]);
        sep_post_grow.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(read_rgba_image_oriented(
            &mut sep_post_grow,
            Orientation::TopLeft,
            true,
        ));

        // L1918: n_needed > 4 (`mask_conv9`) failing check_rgba_budget on slices_bytes
        let mut mask_conv9 =
            RowConverter::prepare_with_ink_set(&RgbaImageHeader::new_rgb(2, 1, 3), 1).unwrap();
        mask_conv9.photometric = Photometric::Mask;
        mask_conv9.samples_per_pixel = 9;
        let mut sep9_hdr = RgbaImageHeader::new_rgb(2, 1, 9);
        sep9_hdr.planar_config = PlanarConfig::Separate;
        let mut sep9_src = MockRaster::new(sep9_hdr, vec![vec![10u8, 20]; 9]);
        sep9_src.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(80),
            max_cumulated_mem_alloc: Some(80),
            ..OpenOptions::default()
        }));
        let mut mask_dst = vec![0u32; 2];
        let sep9_hdr_copy = sep9_src.header.clone();
        assert_alloc_limit(drive_blocks_into_dst(
            &mut sep9_src,
            &sep9_hdr_copy,
            &mask_conv9,
            &mut mask_dst,
            2,
            2,
            1,
            false,
            false,
            true,
            false,
            true,
        ));
    }

    fn assert_err_variant<T: core::fmt::Debug>(res: Result<T>, sample: &TiffError) {
        let err = res.unwrap_err();
        assert_eq!(
            core::mem::discriminant(&err),
            core::mem::discriminant(sample)
        );
    }

    fn assert_alloc_limit<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_variant(
            res,
            &TiffError::AllocationLimitExceeded {
                requested: 0,
                limit: 0,
            },
        );
    }

    fn assert_invalid_param<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_variant(res, &TiffError::InvalidParameter(String::new()));
    }

    fn assert_oob<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_variant(res, &TiffError::OutOfBounds(String::new()));
    }

    fn assert_overflow<T: core::fmt::Debug>(res: Result<T>) {
        assert_err_variant(res, &TiffError::Overflow(""));
    }

    struct SplitTrackerSource {
        inner: MockRaster,
        arc: Arc<AllocTracker>,
    }

    impl RasterSource for SplitTrackerSource {
        fn header(&self) -> &RgbaImageHeader {
            self.inner.header()
        }
        fn alloc_tracker(&self) -> Option<&AllocTracker> {
            self.inner.tracker.as_ref()
        }
        fn alloc_tracker_arc(&self) -> Option<Arc<AllocTracker>> {
            Some(Arc::clone(&self.arc))
        }
        fn read_decoded_strip(&mut self, strip_idx: u32) -> Result<Vec<u8>> {
            self.inner.read_decoded_strip(strip_idx)
        }
        fn read_decoded_tile(&mut self, tile_idx: u32) -> Result<Vec<u8>> {
            self.inner.read_decoded_tile(tile_idx)
        }
    }

    #[test]
    fn wave3a_region_coverage_edges() {
        // 1. Overflow in alloc_abgr_buffer_owned, budget checks, and contig_row_byte_len
        let uncapped_arc = Arc::new(AllocTracker::new(&OpenOptions::default()));
        assert_overflow(alloc_abgr_buffer_owned(
            usize::MAX,
            Some(&uncapped_arc),
            None,
        ));
        assert_overflow(contig_row_byte_len(usize::MAX, 1, 8));

        let cap_only_cum = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(u64::MAX),
            max_single_mem_alloc: None,
            ..OpenOptions::default()
        });
        let half_plus = (u64::MAX / 2) + 1;
        assert_overflow(check_rgba_budget(
            Some(&cap_only_cum),
            &[half_plus, half_plus],
        ));
        assert_overflow(check_separate_planes_budget(
            Some(&cap_only_cum),
            &[half_plus, half_plus],
            &[],
            None,
            0,
        ));
        assert_overflow(check_separate_planes_budget(
            Some(&cap_only_cum),
            &[u64::MAX - 5],
            &[Vec::new()],
            Some(0),
            10,
        ));

        let cum_overflow_t = AllocTracker::new(&OpenOptions {
            max_cumulated_mem_alloc: Some(100),
            max_single_mem_alloc: None,
            ..OpenOptions::default()
        });
        let _hold = cum_overflow_t.try_alloc(10).unwrap();
        assert_overflow(check_cumulated_total(&cum_overflow_t, u64::MAX));

        // 2. OOM on try_reserve_exact_rgba across remaining element types
        let oom = |elem_size: usize| -> usize { (isize::MAX as usize / elem_size) + 1 };
        assert_alloc_limit(try_reserve_exact_rgba(&mut Vec::<u32>::new(), oom(4), 1));
        assert_alloc_limit(try_reserve_exact_rgba(
            &mut Vec::<usize>::new(),
            oom(size_of::<usize>()),
            1,
        ));
        assert_alloc_limit(try_reserve_exact_rgba(
            &mut Vec::<Vec<u8>>::new(),
            oom(size_of::<Vec<u8>>()),
            1,
        ));
        assert_alloc_limit(try_reserve_exact_rgba(
            &mut Vec::<&[u8]>::new(),
            oom(size_of::<&[u8]>()),
            1,
        ));
        assert_alloc_limit(try_reserve_exact_rgba(
            &mut Vec::<OwnedAllocReservation>::new(),
            oom(size_of::<OwnedAllocReservation>()),
            1,
        ));

        // 3. SeparatePlaneReservations error arms & finish_plane_read_budget
        let single_ok_cum_fail = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        let mut spr_cum = SeparatePlaneReservations::new(single_ok_cum_fail);
        assert_alloc_limit(spr_cum.ensure_len(5));

        let mut spr_oom = SeparatePlaneReservations::new(Arc::clone(&uncapped_arc));
        assert_alloc_limit(spr_oom.ensure_len(usize::MAX));

        let spr_limit = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(128),
            max_cumulated_mem_alloc: Some(128),
            ..OpenOptions::default()
        }));
        let mut spr_err = SeparatePlaneReservations::new(spr_limit);
        spr_err.ensure_len(5).unwrap();
        spr_err.reserve_plane(0, 64).unwrap();
        assert_alloc_limit(spr_err.reserve_plane(0, 512));
        assert_alloc_limit(spr_err.reserve_plane(1, 512));
        assert_alloc_limit(spr_err.reserve_plane(4, 512));
        assert_alloc_limit(finish_plane_read_budget(Some(&mut spr_err), 0, 512, Ok(8)));

        // 4. drive_sink_blocks sink_owned initial OOM (L1415) & GrowingSink strip resize failure (L1531)
        let mut strip_hdr = RgbaImageHeader::new_rgb(4, 2, 3);
        strip_hdr.rows_per_strip = 2;
        let mut strip_src = MockRaster::new(strip_hdr, vec![vec![5u8; 4 * 2 * 3]]);
        strip_src.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(4096),
            max_cumulated_mem_alloc: Some(4096),
            ..OpenOptions::default()
        })));
        let mut too_big_sink = GrowingSink(10_000);
        assert_alloc_limit(read_rgba_image_with_sink(
            &mut strip_src,
            &mut too_big_sink,
            true,
        ));
        let mut grow_strip_sink = GrowingSink(64);
        assert_alloc_limit(read_rgba_image_with_sink(
            &mut strip_src,
            &mut grow_strip_sink,
            true,
        ));

        // 5. run_hook_block & read_and_convert_block_into spp=5 ensure_len & slices_bytes fail
        let mut sep5_hdr = RgbaImageHeader::new_rgb(4, 1, 5);
        sep5_hdr.planar_config = PlanarConfig::Separate;
        let mut sep5_small_cap = MockRaster::new(sep5_hdr.clone(), vec![vec![1u8; 4]; 5]);
        sep5_small_cap.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(100),
            max_cumulated_mem_alloc: Some(12),
            ..OpenOptions::default()
        })));
        let mut hook = TestHook {
            contig_calls: 0,
            separate_calls: 0,
        };
        let mut out4 = [0u32; 4];
        assert_alloc_limit(
            RgbaImageReader::begin_source(&sep5_small_cap, true)
                .unwrap()
                .get_with_hook(&mut sep5_small_cap, &mut out4, 4, 1, &mut hook),
        );
        assert_alloc_limit(read_rgba_image_oriented(
            &mut sep5_small_cap,
            Orientation::TopLeft,
            true,
        ));

        let mut sep5_slices_cap = MockRaster::new(sep5_hdr, vec![vec![1u8; 4]; 5]);
        sep5_slices_cap.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(40),
            max_cumulated_mem_alloc: Some(256),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(
            RgbaImageReader::begin_source(&sep5_slices_cap, true)
                .unwrap()
                .get_with_hook(&mut sep5_slices_cap, &mut out4, 4, 1, &mut hook),
        );

        // 6. Block byte length overflow checks (L2563, 2566, 2631, 2634)
        let conv =
            RowConverter::prepare_with_ink_set(&RgbaImageHeader::new_rgb(4, 1, 3), 1).unwrap();
        assert_overflow(conv.convert_contig_block_into(
            &[],
            usize::MAX,
            1,
            1,
            &mut out4,
            0,
            0,
            4,
            false,
            false,
        ));
        assert_overflow(conv.convert_contig_block_into(
            &[],
            usize::MAX / 24,
            1,
            9,
            &mut out4,
            0,
            0,
            4,
            false,
            false,
        ));
        let mut sep_scratch = SeparateRowScratch::default();
        assert_overflow(conv.convert_separate_block_into(
            &[&[], &[], &[]],
            usize::MAX,
            1,
            1,
            &mut out4,
            0,
            0,
            4,
            false,
            false,
            &mut sep_scratch,
        ));
        assert_overflow(conv.convert_separate_block_into(
            &[&[], &[], &[]],
            usize::MAX / 8,
            1,
            9,
            &mut out4,
            0,
            0,
            4,
            false,
            false,
            &mut sep_scratch,
        ));

        // 7. Gray 1-bit Lsb2Msb with remainder bits (width = 5, rem = 5) and exact byte multiple (width = 8, rem = 0) (L3019)
        let mut g1_hdr = RgbaImageHeader::new_rgb(5, 1, 1);
        g1_hdr.photometric = Photometric::MinIsBlack;
        g1_hdr.bits_per_sample = 1;
        g1_hdr.fill_order = FillOrder::Lsb2Msb;
        let g1_conv = RowConverter::prepare_with_ink_set(&g1_hdr, 1).unwrap();
        let mut g1_out = [0u32; 5];
        g1_conv.convert_contig_row(&[0b0000_0101], 5, &mut g1_out);
        assert_eq!(g1_out[0], pack_abgr(255, 255, 255, 255));
        assert_eq!(g1_out[1], pack_abgr(0, 0, 0, 255));
        assert_eq!(g1_out[2], pack_abgr(255, 255, 255, 255));

        let mut g1_exact = [0u32; 8];
        g1_conv.convert_contig_row(&[0b0000_0001], 8, &mut g1_exact);
        assert_eq!(g1_exact[0], pack_abgr(255, 255, 255, 255));
        assert_eq!(g1_exact[7], pack_abgr(0, 0, 0, 255));

        // 8. S1-T20-CONF-W3A2-002: 3D tiled Separate RGBA decode uses tiles_z = image_depth.div_ceil(tile_depth).
        let mut hdr_3d = RgbaImageHeader::new_rgb(4, 4, 3);
        hdr_3d.planar_config = PlanarConfig::Separate;
        hdr_3d.is_tiled = true;
        hdr_3d.tile_width = 16;
        hdr_3d.tile_length = 16;
        hdr_3d.tile_depth = 1;
        hdr_3d.image_depth = 2;
        let tile_sz = 16 * 16;
        // 3 planes * 2 z-slices = 6 tiles total; z=0 slice must pick tiles 0 (R), 2 (G), 4 (B).
        let tiles_3d = vec![
            vec![10u8; tile_sz], // plane 0, z=0
            vec![11u8; tile_sz], // plane 0, z=1
            vec![20u8; tile_sz], // plane 1, z=0
            vec![21u8; tile_sz], // plane 1, z=1
            vec![30u8; tile_sz], // plane 2, z=0
            vec![31u8; tile_sz], // plane 2, z=1
        ];
        let mut src_3d = MockRaster::new(hdr_3d.clone(), tiles_3d);
        let img_3d = read_rgba_image_oriented(&mut src_3d, Orientation::TopLeft, true).unwrap();
        assert_eq!(img_3d.width, 4);
        assert_eq!(img_3d.height, 4);
        assert_eq!(img_3d.pixels[0], pack_abgr(10, 20, 30, 255));
        let tile_img = read_rgba_tile(&mut src_3d, 0, 0, Orientation::TopLeft, true).unwrap();
        assert_eq!(tile_img.pixels[0], pack_abgr(10, 20, 30, 255));
        {
            struct CaptureSink(Vec<u32>);
            impl PixelSink for CaptureSink {
                fn put_block(
                    &mut self,
                    _x0: usize,
                    _y0: usize,
                    _block_w: usize,
                    _block_h: usize,
                    abgr_block: &[u32],
                ) -> Result<()> {
                    self.0.extend_from_slice(abgr_block);
                    Ok(())
                }
            }
            let mut sink_3d = CaptureSink(Vec::new());
            read_rgba_image_with_sink(&mut src_3d, &mut sink_3d, true).unwrap();
            assert_eq!(sink_3d.0[0], pack_abgr(10, 20, 30, 255));
        }
        let mut reader_3d = RgbaImageReader::begin_source(&src_3d, true).unwrap();
        let mut hook_3d = TestHook {
            contig_calls: 0,
            separate_calls: 0,
        };
        let mut hook_out = vec![0u32; 4 * 4];
        reader_3d
            .get_with_hook(&mut src_3d, &mut hook_out, 4, 4, &mut hook_3d)
            .unwrap();
        assert_eq!(hook_out[0], pack_abgr(10, 20, 30, 255));

        // Check checked tiles_per_plane overflow on absurd 3D tile grid.
        let mut ovf_hdr = hdr_3d;
        ovf_hdr.width = u32::MAX;
        ovf_hdr.height = u32::MAX;
        ovf_hdr.image_depth = u32::MAX;
        assert!(tiles_per_plane_checked(&ovf_hdr).is_err());

        // 9. SAFE-S1T20-W3R-002: SeparateRowScratch enforces OwnedAllocReservation against AllocTracker.
        let sep_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(32),
            max_cumulated_mem_alloc: Some(64),
            ..OpenOptions::default()
        }));
        let mut sep16_hdr = RgbaImageHeader::new_rgb(64, 1, 3);
        sep16_hdr.planar_config = PlanarConfig::Separate;
        sep16_hdr.bits_per_sample = 16;
        let conv16 = RowConverter::prepare_with_ink_set(&sep16_hdr, 1).unwrap();
        let plane16 = vec![0u8; 64 * 2];
        let mut out64 = [0u32; 64];
        let mut tracked_scratch = SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        let res_sep_oom = conv16.convert_separate_row(
            &[&plane16, &plane16, &plane16],
            64,
            &mut out64,
            &mut tracked_scratch,
        );
        assert_alloc_limit(res_sep_oom);

        let mut tracked_u16_scratch =
            SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        let res_u16_oom = conv16.decode_plane_raw_u16_into(
            &plane16,
            64,
            &mut tracked_u16_scratch.u0,
            &mut tracked_u16_scratch.res_u[0],
            tracked_u16_scratch.tracker.as_ref(),
        );
        assert_alloc_limit(res_u16_oom);

        // 10. SeparateRowScratch reservation resize, rollback, sync, and try_reserve_exact_rgba<u16>.
        assert_alloc_limit(try_reserve_exact_rgba(
            &mut Vec::<u16>::new(),
            oom(size_of::<u16>()),
            1,
        ));
        let mut grow_slot: Option<OwnedAllocReservation> = None;
        let grow_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            max_cumulated_mem_alloc: Some(256),
            ..OpenOptions::default()
        }));
        prepare_separate_scratch_reservation(&mut grow_slot, Some(&grow_tracker), 64).unwrap();
        prepare_separate_scratch_reservation(&mut grow_slot, Some(&grow_tracker), 128).unwrap();
        assert_alloc_limit(prepare_separate_scratch_reservation(
            &mut grow_slot,
            Some(&grow_tracker),
            512,
        ));
        sync_separate_scratch_reservation(&mut grow_slot, 128, 1).unwrap();
        sync_separate_scratch_reservation(&mut grow_slot, 160, 1).unwrap();
        assert_alloc_limit(sync_separate_scratch_reservation(&mut grow_slot, 512, 1));
        rollback_separate_scratch_reservation(&mut grow_slot, 64, 1);
        assert_eq!(grow_slot.as_ref().unwrap().bytes(), 64);
        rollback_separate_scratch_reservation(&mut grow_slot, 512, 1);
        assert_eq!(grow_slot.as_ref().unwrap().bytes(), 0);

        // Trigger rollback inside reserve_separate_scratch_vec when try_reserve_exact fails with uncapped tracker.
        let mut u16_oom_buf = Vec::<u16>::new();
        let mut u16_oom_res: Option<OwnedAllocReservation> = None;
        assert_alloc_limit(reserve_separate_scratch_vec(
            &mut u16_oom_buf,
            &mut u16_oom_res,
            Some(&uncapped_arc),
            oom(size_of::<u16>()),
        ));

        // 11. sep_scratch_needed_bytes for 16-bit Separate Gray+Alpha & Rgb+Alpha + L1931 budget fail.
        let mut sep_g16_hdr = RgbaImageHeader::new_rgb(16, 1, 2);
        sep_g16_hdr.photometric = Photometric::MinIsBlack;
        sep_g16_hdr.planar_config = PlanarConfig::Separate;
        sep_g16_hdr.bits_per_sample = 16;
        sep_g16_hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let mut sep_g16_src = MockRaster::new(sep_g16_hdr, vec![vec![0u8; 32]; 2]);
        sep_g16_src.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(1024),
            ..OpenOptions::default()
        }));
        assert_eq!(
            read_rgba_image_oriented(&mut sep_g16_src, Orientation::TopLeft, true)
                .unwrap()
                .pixels
                .len(),
            16
        );

        let mut sep_rgb16_hdr = RgbaImageHeader::new_rgb(16, 1, 4);
        sep_rgb16_hdr.planar_config = PlanarConfig::Separate;
        sep_rgb16_hdr.bits_per_sample = 16;
        sep_rgb16_hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let mut sep_rgb16_src = MockRaster::new(sep_rgb16_hdr, vec![vec![0u8; 32]; 4]);
        // base_live[0] = 64 B, 4 plane_bufs = 4*32 = 128 B, sep_bytes = 16*4 = 64 B -> total 256 B > 220 B!
        sep_rgb16_src.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            max_cumulated_mem_alloc: Some(220),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(read_rgba_image_oriented(
            &mut sep_rgb16_src,
            Orientation::TopLeft,
            true,
        ));

        // 12. convert_separate_row OOM across MinIsBlack (L2865), MinIsBlack+Alpha (L2876), Rgb+Alpha (L2961), Separated, and CieLab.
        let mut gray16_hdr = RgbaImageHeader::new_rgb(64, 1, 2);
        gray16_hdr.photometric = Photometric::MinIsBlack;
        gray16_hdr.planar_config = PlanarConfig::Separate;
        gray16_hdr.bits_per_sample = 16;
        gray16_hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let conv_gray16 = RowConverter::prepare_with_ink_set(&gray16_hdr, 1).unwrap();
        let mut scratch_g0 = SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        assert_alloc_limit(conv_gray16.convert_separate_row(
            &[&plane16, &plane16],
            64,
            &mut out64,
            &mut scratch_g0,
        ));

        let one_plane_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(96),
            ..OpenOptions::default()
        }));
        let mut scratch_g1 = SeparateRowScratch::with_tracker(Some(Arc::clone(&one_plane_tracker)));
        assert_alloc_limit(conv_gray16.convert_separate_row(
            &[&plane16, &plane16],
            64,
            &mut out64,
            &mut scratch_g1,
        ));

        let mut rgba16_hdr = RgbaImageHeader::new_rgb(64, 1, 4);
        rgba16_hdr.planar_config = PlanarConfig::Separate;
        rgba16_hdr.bits_per_sample = 16;
        rgba16_hdr.extra_samples = vec![ExtraSample::UnassociatedAlpha];
        let conv_rgba16 = RowConverter::prepare_with_ink_set(&rgba16_hdr, 1).unwrap();
        let three_plane_tracker = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(64),
            max_cumulated_mem_alloc: Some(200),
            ..OpenOptions::default()
        }));
        let mut scratch_rgb3 =
            SeparateRowScratch::with_tracker(Some(Arc::clone(&three_plane_tracker)));
        assert_alloc_limit(conv_rgba16.convert_separate_row(
            &[&plane16, &plane16, &plane16, &plane16],
            64,
            &mut out64,
            &mut scratch_rgb3,
        ));

        let mut sep_cmyk16_hdr = RgbaImageHeader::new_rgb(64, 1, 4);
        sep_cmyk16_hdr.photometric = Photometric::Separated;
        sep_cmyk16_hdr.planar_config = PlanarConfig::Separate;
        sep_cmyk16_hdr.bits_per_sample = 8;
        let mut conv_cmyk16 = RowConverter::prepare_with_ink_set(&sep_cmyk16_hdr, 1).unwrap();
        conv_cmyk16.bits_per_sample = 16;
        let mut scratch_cmyk = SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        assert_alloc_limit(conv_cmyk16.convert_separate_row(
            &[&plane16, &plane16, &plane16, &plane16],
            64,
            &mut out64,
            &mut scratch_cmyk,
        ));

        let mut sep_lab16_hdr = RgbaImageHeader::new_rgb(64, 1, 3);
        sep_lab16_hdr.photometric = Photometric::CieLab;
        sep_lab16_hdr.planar_config = PlanarConfig::Contig;
        sep_lab16_hdr.bits_per_sample = 16;
        let conv_lab16 = RowConverter::prepare_with_ink_set(&sep_lab16_hdr, 1).unwrap();
        let mut scratch_lab = SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        assert_alloc_limit(conv_lab16.convert_separate_row(
            &[&plane16, &plane16, &plane16],
            64,
            &mut out64,
            &mut scratch_lab,
        ));

        // 13. Close remaining reachable regions: alloc_abgr_buffer_owned OOM, RgbaImageReader::get dst OOM,
        // sep_scratch_needed_bytes CMYK/Lab, prepare_separate_scratch_reservation & reserve_separate_scratch_vec
        // overflow, run_hook_block overflow/post-read slices budget, n_needed > 4 paths & convert_separate_block_into.
        assert_alloc_limit(alloc_abgr_buffer_owned(
            (isize::MAX as usize) / 8,
            Some(&uncapped_arc),
            None,
        ));

        let mut get_oom_src =
            MockRaster::new(RgbaImageHeader::new_rgb(4, 1, 3), vec![vec![0u8; 12]]);
        get_oom_src.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            ..OpenOptions::default()
        })));
        let mut get_oom_rdr = RgbaImageReader::begin_source(&get_oom_src, true).unwrap();
        assert_alloc_limit(get_oom_rdr.get(&mut get_oom_src, &mut out4, 4, 1));

        assert_eq!(sep_scratch_needed_bytes(&conv_cmyk16, 16), 64);
        assert_eq!(sep_scratch_needed_bytes(&conv_lab16, 16), 96);

        let mut res_none: Option<OwnedAllocReservation> = None;
        let tight_slot_arc = Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(8),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(prepare_separate_scratch_reservation(
            &mut res_none,
            Some(&tight_slot_arc),
            512,
        ));
        assert_overflow(reserve_separate_scratch_vec(
            &mut Vec::<u16>::new(),
            &mut None,
            None,
            usize::MAX,
        ));

        // run_hook_block unit index overflow (L1754) & post-read slices_bytes check_rgba_budget OOM (L1778).
        let mut hk_sep_hdr = RgbaImageHeader::new_rgb(1, 1, 3);
        hk_sep_hdr.planar_config = PlanarConfig::Separate;
        let mut hk_ov_src = MockRaster::new(hk_sep_hdr.clone(), vec![vec![1u8]; 3]);
        let mut hk_raw = Vec::new();
        let mut hk_planes = Vec::new();
        assert_overflow(run_hook_block(
            &mut hk_ov_src,
            &hk_sep_hdr,
            false,
            1,
            u32::MAX,
            1,
            0,
            0,
            1,
            1,
            0,
            &mut hk_raw,
            &mut hk_planes,
            &mut hook,
            &mut out4,
            4,
        ));

        let pb_b = 3u64 * (size_of::<Vec<u8>>() as u64);
        let len_b = 3u64 * (size_of::<usize>() as u64);
        let sl_b = 3u64 * (size_of::<&[u8]>() as u64);
        let mut hk_grow_src = MockRaster::new(
            hk_sep_hdr.clone(),
            vec![vec![1u8; 64], vec![2u8; 64], vec![3u8; 64]],
        );
        hk_grow_src.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(256),
            max_cumulated_mem_alloc: Some(pb_b + len_b + 3 * 64 + sl_b - 1),
            ..OpenOptions::default()
        })));
        let mut hk_planes2 = Vec::new();
        assert_alloc_limit(run_hook_block(
            &mut hk_grow_src,
            &hk_sep_hdr,
            false,
            0,
            1,
            1,
            0,
            0,
            1,
            1,
            0,
            &mut hk_raw,
            &mut hk_planes2,
            &mut hook,
            &mut out4,
            4,
        ));

        // n_needed > 4 paths in read_and_convert_block_into (L1878, 1879, 1967) and convert_separate_block_into (L2792, 2798).
        let mut mask_conv9_ok =
            RowConverter::prepare_with_ink_set(&RgbaImageHeader::new_rgb(2, 1, 3), 1).unwrap();
        mask_conv9_ok.photometric = Photometric::Mask;
        mask_conv9_ok.samples_per_pixel = 9;
        let mut sep9_hdr2 = RgbaImageHeader::new_rgb(2, 1, 9);
        sep9_hdr2.planar_config = PlanarConfig::Separate;
        let mut sep9_uncapped = MockRaster::new(sep9_hdr2.clone(), vec![vec![10u8, 20]; 9]);
        let mut mask_dst2 = vec![0u32; 2];
        let mask_errs = drive_blocks_into_dst(
            &mut sep9_uncapped,
            &sep9_hdr2,
            &mask_conv9_ok,
            &mut mask_dst2,
            2,
            2,
            1,
            false,
            false,
            true,
            false,
            true,
        )
        .unwrap();
        assert!(mask_errs.is_empty());

        let mut sep9_extra_lens_oom = MockRaster::new(sep9_hdr2.clone(), vec![vec![10u8, 20]; 9]);
        sep9_extra_lens_oom.tracker = Some(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(16),
            ..OpenOptions::default()
        }));
        assert_alloc_limit(drive_blocks_into_dst(
            &mut sep9_extra_lens_oom,
            &sep9_hdr2,
            &mask_conv9_ok,
            &mut mask_dst2,
            2,
            2,
            1,
            false,
            false,
            true,
            false,
            true,
        ));

        let mut scratch_blk_fail = SeparateRowScratch::with_tracker(Some(Arc::clone(&sep_tracker)));
        assert_alloc_limit(conv_cmyk16.convert_separate_block_into(
            &[&plane16, &plane16, &plane16, &plane16],
            64,
            64,
            1,
            &mut out64,
            0,
            0,
            64,
            false,
            false,
            &mut scratch_blk_fail,
        ));
        let mut conv_rgb5_hdr = RgbaImageHeader::new_rgb(2, 1, 5);
        conv_rgb5_hdr.planar_config = PlanarConfig::Separate;
        conv_rgb5_hdr.extra_samples = vec![ExtraSample::AssociatedAlpha, ExtraSample::Unspecified];
        let conv_rgb5 = RowConverter::prepare_with_ink_set(&conv_rgb5_hdr, 1).unwrap();
        let p5 = [10u8, 20];
        let mut out5 = [0u32; 2];
        let mut scratch_rgb5 = SeparateRowScratch::default();
        conv_rgb5
            .convert_separate_block_into(
                &[&p5, &p5, &p5, &p5, &p5],
                2,
                2,
                1,
                &mut out5,
                0,
                0,
                2,
                false,
                false,
                &mut scratch_rgb5,
            )
            .unwrap();

        // Additional region closure: L2277 (needed_bytes==0), L2798 (Err on >=5 slices),
        // L1901 (read_and_convert_block_into unit overflow), L1871 (plane_res.ensure_len Err),
        // L1302 & L1445 (tiles_per_plane_checked overflow with huge image_depth).
        prepare_separate_scratch_reservation(&mut res_none, Some(&uncapped_arc), 0).unwrap();
        assert_alloc_limit(conv_cmyk16.convert_separate_block_into(
            &[&plane16, &plane16, &plane16, &plane16, &plane16],
            64,
            64,
            1,
            &mut out64,
            0,
            0,
            64,
            false,
            false,
            &mut scratch_blk_fail,
        ));

        let mut rc_planes = Vec::new();
        let mut rc_raw = Vec::new();
        let mut rc_scratch = SeparateRowScratch::default();
        let mut rc_src = MockRaster::new(hk_sep_hdr.clone(), vec![vec![1u8]; 3]);
        let conv_rgb3 = RowConverter::prepare_with_ink_set(&hk_sep_hdr, 1).unwrap();
        assert_overflow(read_and_convert_block_into(
            &mut rc_src,
            &conv_rgb3,
            &hk_sep_hdr,
            false,
            1,
            u32::MAX,
            1,
            1,
            1,
            1,
            [0, 0],
            &mut out4,
            0,
            0,
            4,
            false,
            false,
            &mut rc_raw,
            &mut rc_planes,
            None,
            &mut rc_scratch,
        ));

        let mut sep9_res_oom = MockRaster::new(sep9_hdr2.clone(), vec![vec![10u8, 20]; 9]);
        sep9_res_oom.tracker_arc = Some(Arc::new(AllocTracker::new(&OpenOptions {
            max_single_mem_alloc: Some(1024),
            max_cumulated_mem_alloc: Some(4),
            ..OpenOptions::default()
        })));
        assert_alloc_limit(drive_blocks_into_dst(
            &mut sep9_res_oom,
            &sep9_hdr2,
            &mask_conv9_ok,
            &mut mask_dst2,
            2,
            2,
            1,
            false,
            false,
            true,
            true,
            true,
        ));

        let mut deep_tile_hdr = RgbaImageHeader::new_rgb(2, 1, 3);
        deep_tile_hdr.is_tiled = true;
        deep_tile_hdr.tile_width = 1;
        deep_tile_hdr.tile_length = 1;
        deep_tile_hdr.image_depth = u32::MAX;
        deep_tile_hdr.tile_depth = 1;
        let mut deep_tile_src = MockRaster::new(deep_tile_hdr.clone(), Vec::new());
        assert_overflow(drive_blocks_into_dst(
            &mut deep_tile_src,
            &deep_tile_hdr,
            &conv_rgb3,
            &mut out4,
            4,
            1,
            1,
            false,
            false,
            true,
            true,
            true,
        ));
        let mut deep_sink = AbgrBufferSink::try_new(1, 1, None).unwrap();
        assert_overflow(drive_sink_blocks(
            &mut deep_tile_src,
            &deep_tile_hdr,
            &conv_rgb3,
            &mut deep_sink,
            true,
        ));

        // Close L1713, L1717, L1722, L1726, L1783 in run_hook_block by stepping tight tracker_arc limits.
        let mut hk5_hdr = RgbaImageHeader::new_rgb(1, 1, 5);
        hk5_hdr.planar_config = PlanarConfig::Separate;
        let pb5 = 5u64 * (size_of::<Vec<u8>>() as u64);
        let len5 = 5u64 * (size_of::<usize>() as u64);
        let sl5 = 5u64 * (size_of::<&[u8]>() as u64);
        let ex5 = size_of::<OwnedAllocReservation>() as u64;
        for (limit, pre_alloc) in [
            (1u64, false),
            (pb5, false),
            (pb5 + len5, false),
            (pb5 + len5 + ex5 + 8, true),
            (pb5 + len5 + 5 + sl5 - 1, false),
        ] {
            let mut split_src = SplitTrackerSource {
                inner: MockRaster::new(hk5_hdr.clone(), vec![vec![1u8]; 5]),
                arc: Arc::new(AllocTracker::new(&OpenOptions {
                    max_single_mem_alloc: Some(1024),
                    max_cumulated_mem_alloc: Some(limit),
                    ..OpenOptions::default()
                })),
            };
            let mut pbufs = if pre_alloc {
                let mut v = Vec::with_capacity(5);
                for _ in 0..5 {
                    v.push(Vec::with_capacity(64));
                }
                v
            } else {
                Vec::new()
            };
            assert_alloc_limit(run_hook_block(
                &mut split_src,
                &hk5_hdr,
                false,
                0,
                1,
                1,
                0,
                0,
                1,
                1,
                0,
                &mut hk_raw,
                &mut pbufs,
                &mut hook,
                &mut out4,
                4,
            ));
        }
        let mut hk5_tile_hdr = hk5_hdr;
        hk5_tile_hdr.is_tiled = true;
        hk5_tile_hdr.tile_width = 16;
        hk5_tile_hdr.tile_length = 16;
        let mut split_tile_src = SplitTrackerSource {
            inner: MockRaster::new(hk5_tile_hdr.clone(), vec![vec![1u8; 256]; 5]),
            arc: Arc::new(AllocTracker::new(&OpenOptions {
                max_single_mem_alloc: Some(1024),
                max_cumulated_mem_alloc: Some(pb5 + len5 + 5 * 256 + sl5 - 1),
                ..OpenOptions::default()
            })),
        };
        assert_eq!(split_tile_src.header().width, 1);
        let mut tile_pbufs = Vec::new();
        assert_alloc_limit(run_hook_block(
            &mut split_tile_src,
            &hk5_tile_hdr,
            true,
            0,
            1,
            16,
            0,
            0,
            1,
            1,
            0,
            &mut hk_raw,
            &mut tile_pbufs,
            &mut hook,
            &mut out4,
            4,
        ));
    }
}
