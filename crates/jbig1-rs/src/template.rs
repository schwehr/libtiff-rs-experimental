// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.82 pixel templates, resolution reduction, and deterministic prediction (`DPON`).

use crate::bih::DP_TABLE_SIZE;
use crate::error::{JbigError, Result};

/// Default 3-line lowest-resolution-layer AT horizontal offset (`+2`).
pub const DEFAULT_AT_TX_3LINE: i8 = 2;

/// Default 2-line lowest-resolution-layer AT horizontal offset (`+2`).
pub const DEFAULT_AT_TX_2LINE: i8 = 2;

/// Default lowest-resolution-layer AT vertical offset (`1`, i.e., `y - 1`).
pub const DEFAULT_AT_TY: u8 = 1;

/// Default differential-layer AT horizontal offset (`-1`, i.e., `x - 1`, ITU-T T.82 Table 7).
pub const DEFAULT_DIFF_AT_TX: i8 = -1;

/// Default differential-layer AT vertical offset (`1`, i.e., `y - 1`, ITU-T T.82 Table 7).
pub const DEFAULT_DIFF_AT_TY: u8 = 1;

/// `SLNTP` context index for 3-line lowest-resolution typical prediction (`LRLTWO = 0`).
///
/// ITU-T T.82 §6.5.1 Figure 11 pattern `0011100101` (`0x0e5`) or `0110010101` (`0x195`):
/// bits from top-left to bottom-right of the 3-line template `(a0..a2, b0..b4, c0..c1)`.
pub const CX_TPB3: usize = 0x0e5;

/// `SLNTP` context index for 2-line lowest-resolution typical prediction (`LRLTWO = 1`).
pub const CX_TPB2: usize = 0x195;

/// `SLNTP` context index for differential-layer typical prediction (`TPDON`, ITU-T T.82 Fig. 15).
pub const CX_TPD: usize = 0xc3f;

/// Active context template kind governing `ATMOVE` fixed-pixel overlap validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TemplateKind {
    Base3Line,
    Base2Line,
    Differential,
}

impl TemplateKind {
    #[must_use]
    pub(crate) const fn for_layer(layer: u8, lrltwo: bool) -> Self {
        if layer > 0 {
            Self::Differential
        } else if lrltwo {
            Self::Base2Line
        } else {
            Self::Base3Line
        }
    }
}

/// Adaptive template pixel offset `(tx, ty)` where pixel coordinate is `(x + tx, y - ty)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtOffset {
    /// Signed horizontal displacement `tx` (`|tx| <= mx <= 127`).
    pub tx: i8,
    /// Unsigned upward vertical displacement `ty` (`0 <= ty <= my <= 255`).
    pub ty: u8,
}

impl Default for AtOffset {
    fn default() -> Self {
        Self {
            tx: DEFAULT_AT_TX_3LINE,
            ty: DEFAULT_AT_TY,
        }
    }
}

impl AtOffset {
    /// Return the default ITU-T T.82 AT offset for lowest-resolution (`d == 0`) coding.
    #[must_use]
    pub const fn default_base(lrltwo: bool) -> Self {
        Self {
            tx: if lrltwo {
                DEFAULT_AT_TX_2LINE
            } else {
                DEFAULT_AT_TX_3LINE
            },
            ty: DEFAULT_AT_TY,
        }
    }

    /// Return the default ITU-T T.82 Table 7 AT offset for differential-layer (`d > 0`) coding.
    #[must_use]
    pub(crate) const fn default_diff() -> Self {
        Self {
            tx: DEFAULT_DIFF_AT_TX,
            ty: DEFAULT_DIFF_AT_TY,
        }
    }

    /// Resolve and validate an ITU-T T.82 §6.2.6.2 `ATMOVE` wire offset `(tx, ty)` into an [`AtOffset`].
    ///
    /// Enforces `u64::from(y_at) < stripe_lines`, `(mx, my)` bounds, causality, and
    /// non-overlap with fixed template pixels of `template`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_atmove(
        y_at: u32,
        tx: i8,
        ty: u8,
        mx: u8,
        my: u8,
        stripe_lines: u64,
        template: TemplateKind,
        default_at: Self,
    ) -> Result<Self> {
        if u64::from(y_at) >= stripe_lines {
            return Err(JbigError::InvalidAtmove { y_at, tx, ty });
        }
        if tx == 0 && ty == 0 {
            return Ok(default_at);
        }
        if tx.unsigned_abs() > mx || ty > my || (ty == 0 && tx < 0) {
            return Err(JbigError::InvalidAtmove { y_at, tx, ty });
        }
        let overlaps_fixed = match template {
            TemplateKind::Base3Line => {
                (ty == 0 && tx < 3)
                    || (ty == 1 && (-1..=2).contains(&tx))
                    || (ty == 2 && (-1..=1).contains(&tx))
            }
            TemplateKind::Base2Line => (ty == 0 && tx < 5) || (ty == 1 && (-1..=3).contains(&tx)),
            TemplateKind::Differential => {
                (ty == 0 && tx < 3) || (ty == 1 && (-1..=0).contains(&tx)) || (ty == 2 && tx == 0)
            }
        };
        if overlaps_fixed {
            return Err(JbigError::InvalidAtmove { y_at, tx, ty });
        }
        Ok(Self { tx: -tx, ty })
    }
}

/// Bit-packed image plane (1 bit per pixel, MSB-first within each byte, padded per row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitPlane {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes per scanline (`ceil(width / 8)`).
    pub stride: usize,
    /// Packed 1-bit pixel data (`height * stride` bytes).
    pub data: Vec<u8>,
}

impl BitPlane {
    /// Allocate a zero-initialized [`BitPlane`] for `(width, height)`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let stride = (width as usize).div_ceil(8);
        let len = stride.saturating_mul(height as usize);
        Self {
            width,
            height,
            stride,
            data: vec![0u8; len],
        }
    }

    /// Wrap an existing packed MSB-first byte buffer as a [`BitPlane`].
    #[must_use]
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        let stride = (width as usize).div_ceil(8);
        let expected = stride.checked_mul(height as usize)?;
        if data.len() != expected {
            return None;
        }
        Some(Self {
            width,
            height,
            stride,
            data,
        })
    }

    /// Read pixel at `(x, y)` as `0` or `1`, returning `0` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, x: isize, y: isize) -> u8 {
        if x < 0 || y < 0 {
            return 0;
        }
        let ux = x.cast_unsigned();
        let uy = y.cast_unsigned();
        if ux >= self.width as usize || uy >= self.height as usize {
            return 0;
        }
        let Some(row_off) = uy.checked_mul(self.stride) else {
            return 0;
        };
        let Some(idx) = row_off.checked_add(ux >> 3) else {
            return 0;
        };
        let Some(&byte) = self.data.get(idx) else {
            return 0;
        };
        (byte >> (7 - (ux & 7))) & 1
    }

    /// Read pixel within bounds (caller ensures `x < width` and `y < height`).
    #[inline]
    #[must_use]
    pub fn get_in_bounds(&self, x: usize, y: usize) -> u8 {
        let Some(row_off) = y.checked_mul(self.stride) else {
            return 0;
        };
        let Some(idx) = row_off.checked_add(x >> 3) else {
            return 0;
        };
        let Some(&byte) = self.data.get(idx) else {
            return 0;
        };
        (byte >> (7 - (x & 7))) & 1
    }

    /// Set pixel at `(x, y)` to `bit & 1`.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, bit: u8) {
        if x >= self.width as usize || y >= self.height as usize {
            return;
        }
        let Some(row_off) = y.checked_mul(self.stride) else {
            return;
        };
        let Some(idx) = row_off.checked_add(x >> 3) else {
            return;
        };
        let Some(slot) = self.data.get_mut(idx) else {
            return;
        };
        let mask = 1u8 << (7 - (x & 7));
        if bit & 1 != 0 {
            *slot |= mask;
        } else {
            *slot &= !mask;
        }
    }

    /// Copy scanline `y - 1` into scanline `y` (or zero-fill if `y == 0`).
    pub fn copy_prev_row(&mut self, y: usize) {
        if self.stride == 0 || y >= self.height as usize {
            return;
        }
        let Some(dst_start) = y.checked_mul(self.stride) else {
            return;
        };
        let Some(dst_end) = dst_start.checked_add(self.stride) else {
            return;
        };
        if dst_end > self.data.len() {
            return;
        }
        if y == 0 {
            self.data[dst_start..dst_end].fill(0);
        } else {
            let src_start = (y - 1) * self.stride;
            self.data
                .copy_within(src_start..src_start + self.stride, dst_start);
        }
    }

    /// Return whether scanline `y` equals scanline `y - 1` (with line `-1` all zeros).
    #[must_use]
    pub fn row_equals_prev(&self, y: usize, prev_row_zeroed: bool) -> bool {
        if self.stride == 0 {
            return true;
        }
        let Some(cur_start) = y.checked_mul(self.stride) else {
            return false;
        };
        let Some(cur_end) = cur_start.checked_add(self.stride) else {
            return false;
        };
        let Some(cur) = self.data.get(cur_start..cur_end) else {
            return false;
        };
        let rem_bits = (self.width as usize) & 7;
        let last_mask = if rem_bits == 0 {
            0xFF
        } else {
            0xFFu8 << (8 - rem_bits)
        };
        let full = self.stride - 1;
        if y == 0 || prev_row_zeroed {
            return cur[..full].iter().all(|&b| b == 0) && (cur[full] & last_mask) == 0;
        }
        let prev_start = (y - 1) * self.stride;
        let prev = &self.data[prev_start..prev_start + self.stride];
        cur[..full] == prev[..full] && (cur[full] & last_mask) == (prev[full] & last_mask)
    }

    /// Mask unused padding bits at the end of every row to `0`.
    pub fn mask_padding_bits(&mut self) {
        let rem = (self.width as usize) & 7;
        if rem == 0 || self.stride == 0 {
            return;
        }
        let mask = 0xFFu8 << (8 - rem);
        for y in 0..self.height as usize {
            let Some(idx) = y
                .checked_mul(self.stride)
                .and_then(|s| s.checked_add(self.stride - 1))
            else {
                break;
            };
            if let Some(slot) = self.data.get_mut(idx) {
                *slot &= mask;
            }
        }
    }
}

#[inline]
fn get_in_reset_bounds(
    plane: &BitPlane,
    x: usize,
    dx: isize,
    y: usize,
    dy: isize,
    y_reset: usize,
) -> usize {
    let Some(px) = x.checked_add_signed(dx) else {
        return 0;
    };
    let Some(py) = y.checked_add_signed(dy) else {
        return 0;
    };
    if py < y_reset || px >= plane.width as usize || py >= plane.height as usize {
        return 0;
    }
    usize::from(plane.get_in_bounds(px, py))
}

/// Compute the 10-bit context for lowest-resolution 3-line template (`LRLTWO = 0`, T.82 Fig. 14).
///
/// Fixed 9 pixels: `y - 2` (`x - 1..=x + 1`, bits 9..=7),
/// `y - 1` (`x - 2..=x + 1`, bits 6..=3), and `y` (`x - 2, x - 1`, bits 1..=0),
/// plus AT pixel `(x + tx, y - ty)` at bit 2 (default `(+2, -1)`).
///
/// Note: `y_reset` is the top line of the current reset stripe (lines `< y_reset` read as `0`).
#[inline]
#[must_use]
pub fn context_3line(plane: &BitPlane, x: usize, y: usize, y_reset: usize, at: AtOffset) -> usize {
    let g = |dx: isize, dy: isize| -> usize { get_in_reset_bounds(plane, x, dx, y, dy, y_reset) };

    let at_val = g(isize::from(at.tx), -isize::from(at.ty));
    (g(-1, -2) << 9)
        | (g(0, -2) << 8)
        | (g(1, -2) << 7)
        | (g(-2, -1) << 6)
        | (g(-1, -1) << 5)
        | (g(0, -1) << 4)
        | (g(1, -1) << 3)
        | (at_val << 2)
        | (g(-2, 0) << 1)
        | g(-1, 0)
}

/// Compute the 10-bit context for lowest-resolution 2-line template (`LRLTWO = 1`, T.82 Fig. 15).
///
/// Fixed 9 pixels: `y - 1` (`x - 3..=x + 1`, bits 9..=5) and
/// `y` (`x - 4..=x - 1`, bits 3..=0),
/// plus AT pixel `(x + tx, y - ty)` at bit 4 (default `(+2, -1)`).
#[inline]
#[must_use]
pub fn context_2line(plane: &BitPlane, x: usize, y: usize, y_reset: usize, at: AtOffset) -> usize {
    let g = |dx: isize, dy: isize| -> usize { get_in_reset_bounds(plane, x, dx, y, dy, y_reset) };

    let at_val = g(isize::from(at.tx), -isize::from(at.ty));
    (g(-3, -1) << 9)
        | (g(-2, -1) << 8)
        | (g(-1, -1) << 7)
        | (g(0, -1) << 6)
        | (g(1, -1) << 5)
        | (at_val << 4)
        | (g(-4, 0) << 3)
        | (g(-3, 0) << 2)
        | (g(-2, 0) << 1)
        | g(-1, 0)
}

/// Compute the 12-bit differential-layer context (10 pixels + 2 phase bits, ITU-T T.82 §6.2.5.2 Figs. 8–11).
///
/// Uses 6 high-resolution causal pixels (`(-2,0), (-1,0), AT [default (-1,-1)], (0,-1), (+1,-1), (0,-2)`)
/// and 4 low-resolution reference pixels clamped to `[0, low.height)` per phase `(y & 1, x & 1)`.
#[inline]
#[must_use]
pub fn context_differential(
    high: &BitPlane,
    low: &BitPlane,
    x: usize,
    y: usize,
    y_reset: usize,
    at: AtOffset,
) -> usize {
    context_differential_in_stripe(
        high,
        low,
        x,
        y,
        y_reset,
        (low.height as usize).cast_signed(),
        at,
    )
}

/// Differential-layer context clamping `ly + 1` to the bottom of the current stripe (`low_stripe_end`).
#[inline]
#[must_use]
pub(crate) fn context_differential_in_stripe(
    high: &BitPlane,
    low: &BitPlane,
    x: usize,
    y: usize,
    y_reset: usize,
    low_stripe_end: isize,
    at: AtOffset,
) -> usize {
    let phase = ((y & 1) << 1) | (x & 1);
    let gh = |dx: isize, dy: isize| -> usize { get_in_reset_bounds(high, x, dx, y, dy, y_reset) };

    let lx = x >> 1;
    let ly = y >> 1;
    let low_end = low_stripe_end.max(0).cast_unsigned();
    let gl = |dx: isize, dy: isize| -> usize {
        let Some(px) = lx.checked_add_signed(dx) else {
            return 0;
        };
        let raw_py = ly.saturating_add_signed(dy);
        let py = if dy > 0 && low_end > 0 {
            raw_py.min(low_end - 1)
        } else {
            raw_py
        };
        if px >= low.width as usize || py >= low.height as usize {
            return 0;
        }
        usize::from(low.get_in_bounds(px, py))
    };

    let lo_dx = if phase & 1 == 0 { -1 } else { 0 };
    let lo_bits = (gl(lo_dx, 0) << 9)
        | (gl(lo_dx + 1, 0) << 8)
        | (gl(lo_dx, 1) << 7)
        | (gl(lo_dx + 1, 1) << 6);
    let at_val = gh(isize::from(at.tx), -isize::from(at.ty));
    let hi_bits = (gh(-2, 0) << 5)
        | (gh(-1, 0) << 4)
        | (at_val << 3)
        | (gh(0, -1) << 2)
        | (gh(1, -1) << 1)
        | gh(0, -2);

    (phase << 10) | lo_bits | hi_bits
}

/// Evaluate ITU-T T.82 §6.3 resolution reduction for a single low-resolution pixel `L(X, Y)`.
///
/// Inputs `a..=i` are high-res pixels `(2X-1..=2X+1, 2Y-1..=2Y+1)`, and
/// `prev_a = L(X-1, Y-1)`, `prev_b = L(X, Y-1)`, `prev_c = L(X-1, Y)`.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub const fn reduce_pixel_formula(
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    e: u8,
    f: u8,
    g: u8,
    h: u8,
    i: u8,
    prev_a: u8,
    prev_b: u8,
    prev_c: u8,
) -> u8 {
    let score = 4 * (e as i32)
        + 2 * ((b as i32) + (d as i32) + (f as i32) + (h as i32))
        + ((a as i32) + (c as i32) + (g as i32) + (i as i32))
        - 3 * ((prev_b as i32) + (prev_c as i32))
        - (prev_a as i32);
    if score >= 5 { 1 } else { 0 }
}

/// Downsample a high-resolution [`BitPlane`] by 2x in both dimensions per ITU-T T.82 §6.3.
#[must_use]
pub fn reduce_resolution(high: &BitPlane) -> BitPlane {
    reduce_resolution_with_resets(high, &[])
}

/// Downsample `high` by 2x while treating lines `< y_reset` as `0` at `SDRST` stripe seams.
#[must_use]
pub fn reduce_resolution_with_resets(high: &BitPlane, reset_ys: &[usize]) -> BitPlane {
    let lw = high.width.div_ceil(2);
    let lh = high.height.div_ceil(2);
    let mut low = BitPlane::new(lw, lh);
    for ly in 0..lh as usize {
        let hy = (ly * 2).cast_signed();
        let yr = reset_ys
            .iter()
            .copied()
            .filter(|&r| r <= ly * 2)
            .max()
            .unwrap_or(0)
            .cast_signed();
        let gh = |x: isize, y: isize| -> u8 { if y < yr { 0 } else { high.get(x, y) } };
        for lx in 0..lw as usize {
            let hx = (lx * 2).cast_signed();
            let bit = reduce_pixel_formula(
                gh(hx - 1, hy - 1),
                gh(hx, hy - 1),
                gh(hx + 1, hy - 1),
                gh(hx - 1, hy),
                gh(hx, hy),
                gh(hx + 1, hy),
                gh(hx - 1, hy + 1),
                gh(hx, hy + 1),
                gh(hx + 1, hy + 1),
                low.get(lx.cast_signed() - 1, ly.cast_signed() - 1),
                low.get(lx.cast_signed(), ly.cast_signed() - 1),
                low.get(lx.cast_signed() - 1, ly.cast_signed()),
            );
            if bit != 0 {
                low.set(lx, ly, 1);
            }
        }
    }
    low
}

/// Deterministic Prediction (`DP`) lookup table covering all 4 phases (6912 entries).
///
/// Entry encoding: `0` = predict 0, `1` = predict 1, `2` = unpredictable, `3` = impossible/unused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpTable {
    /// Phase 0 table (`2^8 = 256` entries).
    pub phase0: [u8; 256],
    /// Phase 1 table (`2^9 = 512` entries).
    pub phase1: [u8; 512],
    /// Phase 2 table (`2^11 = 2048` entries).
    pub phase2: Vec<u8>,
    /// Phase 3 table (`2^12 = 4096` entries).
    pub phase3: Vec<u8>,
}

impl DpTable {
    /// Generate the ITU-T T.82 DP table matching [`reduce_pixel_formula`].
    ///
    /// Index layout matches ITU-T T.82 §6.2.5.3: low-resolution reference pixels
    /// `(L(0,0) << 3) | (L(-1,0) << 2) | (L(0,-1) << 1) | L(-1,-1)` occupy bits `3..=0`,
    /// while known causal high-resolution neighborhood pixels occupy bits `4..`.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn default_table() -> Self {
        let mut phase0 = [2u8; 256];
        let mut phase1 = [2u8; 512];
        let mut phase2 = vec![2u8; 2048];
        let mut phase3 = vec![2u8; 4096];

        // Phase 0: idx = (d, c, b, a, l4, prev_c, prev_b, prev_a)
        for (idx, slot) in phase0.iter_mut().enumerate() {
            let (pa, pb, pc, l4) = unpack_low_t82(idx & 0x0F);
            let d = bit_u8(idx, 7);
            let c = bit_u8(idx, 6);
            let b = bit_u8(idx, 5);
            let a = bit_u8(idx, 4);
            let mut can0 = false;
            let mut can1 = false;
            for fghi in 0..16usize {
                let f = bit_u8(fghi, 3);
                let g = bit_u8(fghi, 2);
                let h = bit_u8(fghi, 1);
                let i = bit_u8(fghi, 0);
                if reduce_pixel_formula(a, b, c, d, 0, f, g, h, i, pa, pb, pc) == l4 {
                    can0 = true;
                }
                if reduce_pixel_formula(a, b, c, d, 1, f, g, h, i, pa, pb, pc) == l4 {
                    can1 = true;
                }
            }
            *slot = dp_state(can0, can1);
        }

        // Phase 1: idx = (e, d, c, b, a, l4, prev_c, prev_b, prev_a)
        for (idx, slot) in phase1.iter_mut().enumerate() {
            let (pa, pb, pc, l4) = unpack_low_t82(idx & 0x0F);
            let e = bit_u8(idx, 8);
            let d = bit_u8(idx, 7);
            let c = bit_u8(idx, 6);
            let b = bit_u8(idx, 5);
            let a = bit_u8(idx, 4);
            let mut can0 = false;
            let mut can1 = false;
            for ghi in 0..8usize {
                let g = bit_u8(ghi, 2);
                let h = bit_u8(ghi, 1);
                let i = bit_u8(ghi, 0);
                if reduce_pixel_formula(a, b, c, d, e, 0, g, h, i, pa, pb, pc) == l4 {
                    can0 = true;
                }
                if reduce_pixel_formula(a, b, c, d, e, 1, g, h, i, pa, pb, pc) == l4 {
                    can1 = true;
                }
            }
            *slot = dp_state(can0, can1);
        }

        // Phase 2: idx = (g, f, e, d, c, b, a, l4, prev_c, prev_b, prev_a)
        for (idx, slot) in phase2.iter_mut().enumerate() {
            let (pa, pb, pc, l4) = unpack_low_t82(idx & 0x0F);
            let g = bit_u8(idx, 10);
            let f = bit_u8(idx, 9);
            let e = bit_u8(idx, 8);
            let d = bit_u8(idx, 7);
            let c = bit_u8(idx, 6);
            let b = bit_u8(idx, 5);
            let a = bit_u8(idx, 4);
            let mut can0 = false;
            let mut can1 = false;
            for i in 0..2u8 {
                if reduce_pixel_formula(a, b, c, d, e, f, g, 0, i, pa, pb, pc) == l4 {
                    can0 = true;
                }
                if reduce_pixel_formula(a, b, c, d, e, f, g, 1, i, pa, pb, pc) == l4 {
                    can1 = true;
                }
            }
            *slot = dp_state(can0, can1);
        }

        // Phase 3: idx = (h, g, f, e, d, c, b, a, l4, prev_c, prev_b, prev_a)
        for (idx, slot) in phase3.iter_mut().enumerate() {
            let (pa, pb, pc, l4) = unpack_low_t82(idx & 0x0F);
            let h = bit_u8(idx, 11);
            let g = bit_u8(idx, 10);
            let f = bit_u8(idx, 9);
            let e = bit_u8(idx, 8);
            let d = bit_u8(idx, 7);
            let c = bit_u8(idx, 6);
            let b = bit_u8(idx, 5);
            let a = bit_u8(idx, 4);
            let can0 = reduce_pixel_formula(a, b, c, d, e, f, g, h, 0, pa, pb, pc) == l4;
            let can1 = reduce_pixel_formula(a, b, c, d, e, f, g, h, 1, pa, pb, pc) == l4;
            *slot = dp_state(can0, can1);
        }

        Self {
            phase0,
            phase1,
            phase2,
            phase3,
        }
    }

    /// Return whether `phase2` and `phase3` backing vectors have the required ITU-T T.82 sizes.
    #[must_use]
    pub fn has_valid_sizes(&self) -> bool {
        self.phase2.len() >= 2048 && self.phase3.len() >= 4096
    }

    /// Parse a 1728-byte private `DPTABLE` (packed 4 x 2-bit entries per byte, MSB first).
    #[must_use]
    pub fn from_bytes(bytes: &[u8; DP_TABLE_SIZE]) -> Self {
        let mut phase0 = [0u8; 256];
        let mut phase1 = [0u8; 512];
        let mut phase2 = vec![0u8; 2048];
        let mut phase3 = vec![0u8; 4096];

        let unpack = |start_byte: usize, out: &mut [u8]| {
            for (i, slot) in out.iter_mut().enumerate() {
                let b = bytes[start_byte + (i >> 2)];
                *slot = (b >> (6 - 2 * (i & 3))) & 0x03;
            }
        };

        unpack(0, &mut phase0);
        unpack(64, &mut phase1);
        unpack(192, &mut phase2);
        unpack(704, &mut phase3);

        Self {
            phase0,
            phase1,
            phase2,
            phase3,
        }
    }

    /// Serialize this `DpTable` into the 1728-byte ITU-T T.82 `DPTABLE` format.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; DP_TABLE_SIZE] {
        let mut out = [0u8; DP_TABLE_SIZE];
        let mut pack = |start_byte: usize, inp: &[u8], count: usize| {
            for i in 0..count {
                let val = inp.get(i).copied().unwrap_or(2);
                out[start_byte + (i >> 2)] |= (val & 0x03) << (6 - 2 * (i & 3));
            }
        };
        pack(0, &self.phase0, 256);
        pack(64, &self.phase1, 512);
        pack(192, &self.phase2, 2048);
        pack(704, &self.phase3, 4096);
        out
    }

    /// Return `Some(0)` or `Some(1)` if high-res pixel `(x, y)` is deterministically predictable.
    #[must_use]
    pub fn predict(&self, high: &BitPlane, low: &BitPlane, x: usize, y: usize) -> Option<u8> {
        self.predict_in_stripe(high, low, x, y, 0)
    }

    /// Return `Some(0)` or `Some(1)` for `(x, y)` treating lines `< y_reset` in `high` as `0`.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn predict_in_stripe(
        &self,
        high: &BitPlane,
        low: &BitPlane,
        x: usize,
        y: usize,
        y_reset: usize,
    ) -> Option<u8> {
        let lx = x >> 1;
        let ly = y >> 1;
        let gl = |dx: isize, dy: isize| -> usize { get_in_reset_bounds(low, lx, dx, ly, dy, 0) };
        let hx = x & !1;
        let hy = y & !1;
        let gh =
            |dx: isize, dy: isize| -> usize { get_in_reset_bounds(high, hx, dx, hy, dy, y_reset) };
        let low4 = (gl(0, 0) << 3) | (gl(-1, 0) << 2) | (gl(0, -1) << 1) | gl(-1, -1);
        let phase = ((y & 1) << 1) | (x & 1);
        let a = gh(-1, -1);
        let b = gh(0, -1);
        let c = gh(1, -1);
        let d = gh(-1, 0);
        let val = match phase {
            0 => self.phase0[(d << 7) | (c << 6) | (b << 5) | (a << 4) | low4],
            1 => {
                let e = gh(0, 0);
                self.phase1[(e << 8) | (d << 7) | (c << 6) | (b << 5) | (a << 4) | low4]
            }
            2 => {
                let e = gh(0, 0);
                let f = gh(1, 0);
                let g = gh(-1, 1);
                let idx = (g << 10)
                    | (f << 9)
                    | (e << 8)
                    | (d << 7)
                    | (c << 6)
                    | (b << 5)
                    | (a << 4)
                    | low4;
                self.phase2.get(idx).copied().unwrap_or(2)
            }
            _ => {
                let e = gh(0, 0);
                let f = gh(1, 0);
                let g = gh(-1, 1);
                let h = gh(0, 1);
                let idx = (h << 11)
                    | (g << 10)
                    | (f << 9)
                    | (e << 8)
                    | (d << 7)
                    | (c << 6)
                    | (b << 5)
                    | (a << 4)
                    | low4;
                self.phase3.get(idx).copied().unwrap_or(2)
            }
        };
        if val <= 1 { Some(val) } else { None }
    }
}

/// Check whether `low` pixel `(lx, ly)` has a uniform 3x3 neighborhood (`all 0` or `all 1`).
#[inline]
#[must_use]
pub fn low_3x3_is_uniform(low: &BitPlane, lx: isize, ly: isize) -> Option<u8> {
    low_3x3_is_uniform_in_stripe(low, lx, ly, (low.height as usize).cast_signed())
}

/// Check whether `low` pixel `(lx, ly)` has a uniform 3x3 neighborhood clamping `ly + 1` to `low_stripe_end`.
#[inline]
#[must_use]
pub(crate) fn low_3x3_is_uniform_in_stripe(
    low: &BitPlane,
    lx: isize,
    ly: isize,
    low_stripe_end: isize,
) -> Option<u8> {
    let center = low.get(lx, ly);
    for dy in -1..=1 {
        let py = if dy > 0 && low_stripe_end > 0 {
            ly.checked_add(1).map(|y_val| y_val.min(low_stripe_end - 1))
        } else {
            ly.checked_add(dy)
        };
        for dx in -1..=1 {
            let val = match (lx.checked_add(dx), py) {
                (Some(px), Some(y_coord)) => low.get(px, y_coord),
                _ => 0,
            };
            if val != center {
                return None;
            }
        }
    }
    Some(center)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn bit_u8(bits: usize, shift: u32) -> u8 {
    ((bits >> shift) & 1) as u8
}

#[inline]
const fn unpack_low_t82(bits: usize) -> (u8, u8, u8, u8) {
    // Low4 = (L(0,0) << 3) | (prev_c << 2) | (prev_b << 1) | prev_a
    (
        bit_u8(bits, 0),
        bit_u8(bits, 1),
        bit_u8(bits, 2),
        bit_u8(bits, 3),
    )
}

#[inline]
const fn dp_state(can0: bool, can1: bool) -> u8 {
    match (can0, can1) {
        (true, false) => 0,
        (false, true) => 1,
        (true, true) => 2,
        (false, false) => 3,
    }
}
