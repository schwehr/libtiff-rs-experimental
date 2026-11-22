// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.82 Bi-level Image Header (`BIH`), marker codes, orderings, and `DoS` limits.

use crate::error::{JbigError, Result};

/// Size in bytes of the fixed ITU-T T.82 Bi-level Image Header (`BIH`).
pub const BIH_SIZE: usize = 20;

/// Size in bytes of a private Deterministic Prediction table (`DPTABLE`, 6912 x 2 bits).
pub const DP_TABLE_SIZE: usize = 1728;

/// Maximum permitted horizontal adaptive template offset `mx` per ITU-T T.82 §6.2.2.
pub const MAX_MX: u8 = 127;

/// Maximum permitted vertical adaptive template offset `my` per ITU-T T.82 §6.2.2.
pub const MAX_MY: u8 = 255;

/// BIH `order` flag bits (ITU-T T.82 §6.2.3).
pub mod order {
    /// Transmit highest resolution layer first (`HITOLO`).
    pub const HITOLO: u8 = 0x08;
    /// Sequential stripe order across layers (`SEQ`).
    pub const SEQ: u8 = 0x04;
    /// Interleave bit planes within layers/stripes (`ILEAVE`).
    pub const ILEAVE: u8 = 0x02;
    /// Stripe loop in the middle (`SMID`).
    pub const SMID: u8 = 0x01;
}

/// BIH `options` flag bits (ITU-T T.82 §6.2.4).
pub mod options {
    /// Use 2-line template instead of 3-line template for lowest-resolution layer `d == 0`.
    pub const LRLTWO: u8 = 0x40;
    /// Allow `NEWLEN` marker to shorten `yd` dynamically.
    pub const VLENGTH: u8 = 0x20;
    /// Enable Typical Prediction for Differential layers (`d > 0`).
    pub const TPDON: u8 = 0x10;
    /// Enable Typical Prediction for Bottom/lowest-resolution layer (`d == 0`).
    pub const TPBON: u8 = 0x08;
    /// Enable Deterministic Prediction for differential layers (`d > 0`).
    pub const DPON: u8 = 0x04;
    /// Use a private DP table instead of the ITU-T T.82 default DP table.
    pub const DPPRIV: u8 = 0x02;
    /// Reuse the previously transmitted private DP table rather than embedding `DPTABLE`.
    pub const DPLAST: u8 = 0x01;
}

/// ITU-T T.82 §6.2.6 marker codes (preceded by [`marker::ESC`] `0xFF`).
pub mod marker {
    /// Escape byte introducing marker codes or stuffed `0xFF` data bytes.
    pub const ESC: u8 = 0xFF;
    /// Literal `0xFF` byte in `PSCD` (`0xFF 0x00`).
    pub const STUFF: u8 = 0x00;
    /// Reserved marker code (`0x01`).
    pub const RESERVE: u8 = 0x01;
    /// End of Stripe Data Entity preserving coder/line/AT state (`0x02`).
    pub const SDNORM: u8 = 0x02;
    /// End of Stripe Data Entity resetting coder/line/AT state (`0x03`).
    pub const SDRST: u8 = 0x03;
    /// Abort coding/decoding immediately (`0x04`).
    pub const ABORT: u8 = 0x04;
    /// Redefine vertical image size `yd` when `VLENGTH` is enabled (`0x05`).
    pub const NEWLEN: u8 = 0x05;
    /// Move adaptive template pixel `(tx, ty)` starting at stripe line `y_at` (`0x06`).
    pub const ATMOVE: u8 = 0x06;
    /// Variable-length application comment segment (`0x07`).
    pub const COMMENT: u8 = 0x07;
}

/// Loop axes for ordering `(layer, plane, stripe)` SDEs inside a BID stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAxis {
    /// Resolution layer `d` (`dl..=d_max` or `d_max..=dl` if `HITOLO`).
    Layer,
    /// Bit-plane `p` (`0..p_count`).
    Plane,
    /// Stripe `s` (`0..num_stripes`).
    Stripe,
}

/// Configurable `DoS` and memory safety bounds enforced during decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum allowed width `xd` in pixels.
    pub max_width: u32,
    /// Maximum allowed height `yd` in pixels.
    pub max_height: u32,
    /// Maximum allowed total pixels `xd * yd` per plane at the target layer.
    pub max_total_pixels: u64,
    /// Maximum allowed number of bit-planes `p`.
    pub max_planes: u8,
    /// Maximum allowed number of resolution layers `(d - dl + 1)` and max layer index `d`.
    pub max_layers: u8,
    /// Maximum aggregate scratch/output allocation in bytes.
    pub max_alloc_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_width: 1 << 24,
            max_height: 1 << 24,
            max_total_pixels: 256 * 1024 * 1024,
            max_planes: 255,
            max_layers: 31,
            max_alloc_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Parsed 20-byte ITU-T T.82 Bi-level Image Header (`BIH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bih {
    /// Initial (lowest) resolution layer transmitted (`0 <= dl <= d`).
    pub dl: u8,
    /// Final (highest) resolution layer of the full image (`d >= dl`).
    pub d: u8,
    /// Number of bit-planes (`p >= 1`).
    pub p: u8,
    /// Reserved byte 3 (must be `0x00` per ITU-T T.82 §6.2.1).
    pub reserved: u8,
    /// Horizontal width in pixels at highest layer `d`.
    pub xd: u32,
    /// Vertical height in pixels at highest layer `d`.
    pub yd: u32,
    /// Lines per stripe at lowest resolution layer `0`.
    pub l0: u32,
    /// Maximum horizontal AT pixel offset (`0..=127`).
    pub mx: u8,
    /// Maximum vertical AT pixel offset (`0..=255`).
    pub my: u8,
    /// Ordering flags (`HITOLO`, `SEQ`, `ILEAVE`, `SMID`).
    pub order: u8,
    /// Option flags (`LRLTWO`, `VLENGTH`, `TPDON`, `TPBON`, `DPON`, `DPPRIV`, `DPLAST`).
    pub options: u8,
}

impl Bih {
    /// Construct a standard T.85 single-layer BIH (`dl=0, d=0, p=1, HITOLO, TPBON`).
    #[must_use]
    pub const fn t85(xd: u32, yd: u32, l0: u32, options: u8) -> Self {
        Self {
            dl: 0,
            d: 0,
            p: 1,
            reserved: 0,
            xd,
            yd,
            l0: if l0 == 0 { yd } else { l0 },
            mx: 8,
            my: 0,
            order: order::HITOLO,
            options,
        }
    }

    /// Parse a 20-byte big-endian `BIH` from `src` and validate header fields against `limits`.
    pub fn from_bytes(src: &[u8], limits: &DecodeLimits) -> Result<Self> {
        if src.len() < BIH_SIZE {
            return Err(JbigError::TruncatedInput {
                expected: BIH_SIZE,
                actual: src.len(),
            });
        }
        let bih = Self {
            dl: src[0],
            d: src[1],
            p: src[2],
            reserved: src[3],
            xd: u32::from_be_bytes([src[4], src[5], src[6], src[7]]),
            yd: u32::from_be_bytes([src[8], src[9], src[10], src[11]]),
            l0: u32::from_be_bytes([src[12], src[13], src[14], src[15]]),
            mx: src[16],
            my: src[17],
            order: src[18],
            options: src[19],
        };
        bih.validate(limits)?;
        Ok(bih)
    }

    /// Serialize this `BIH` into a 20-byte big-endian array.
    #[must_use]
    pub const fn to_bytes(&self) -> [u8; BIH_SIZE] {
        let xd = self.xd.to_be_bytes();
        let yd = self.yd.to_be_bytes();
        let l0 = self.l0.to_be_bytes();
        [
            self.dl,
            self.d,
            self.p,
            self.reserved,
            xd[0],
            xd[1],
            xd[2],
            xd[3],
            yd[0],
            yd[1],
            yd[2],
            yd[3],
            l0[0],
            l0[1],
            l0[2],
            l0[3],
            self.mx,
            self.my,
            self.order,
            self.options,
        ]
    }

    /// Validate all header fields, T.82 invariants, and `DoS` limits.
    pub fn validate(&self, limits: &DecodeLimits) -> Result<()> {
        if self.dl > self.d {
            return Err(JbigError::InvalidLayerRange {
                dl: self.dl,
                d: self.d,
            });
        }
        if self.p == 0 || self.p > limits.max_planes {
            return Err(JbigError::InvalidPlanes(self.p));
        }
        if self.reserved != 0 {
            return Err(JbigError::InvalidReservedByte(self.reserved));
        }
        if self.d > limits.max_layers {
            return Err(JbigError::InvalidLayerRange {
                dl: self.dl,
                d: self.d,
            });
        }
        if self.xd == 0 || self.yd == 0 || self.l0 == 0 {
            return Err(JbigError::InvalidDimensions {
                xd: self.xd,
                yd: self.yd,
                l0: self.l0,
            });
        }
        if self.mx > MAX_MX {
            return Err(JbigError::InvalidAtBounds {
                mx: self.mx,
                my: self.my,
            });
        }
        if self.order & 0xF0 != 0 {
            return Err(JbigError::InvalidOrder(self.order));
        }
        let seq_ileave_smid = self.order & 0x07;
        if seq_ileave_smid == 0x01 || seq_ileave_smid == 0x07 {
            return Err(JbigError::InvalidOrder(self.order));
        }
        if self.options & 0x80 != 0 {
            return Err(JbigError::InvalidOptions(self.options));
        }
        if self.has_vlength() && (self.p > 1 || self.d > self.dl) && (self.order & order::SEQ == 0)
        {
            return Err(JbigError::InvalidOptions(self.options));
        }
        if self.xd > limits.max_width {
            return Err(JbigError::DimensionLimitExceeded {
                width: self.xd,
                height: self.yd,
                max_width: limits.max_width,
                max_height: limits.max_height,
            });
        }
        // In VLENGTH mode, `yd` may be an oversized provisional bound later reduced by `NEWLEN`.
        if !self.has_vlength() {
            self.validate_resolved(limits)?;
        }
        Ok(())
    }

    /// Validate resolved image dimensions, cumulative pixel budget across all layers and planes,
    /// and memory budget against `limits`.
    pub(crate) fn validate_resolved(&self, limits: &DecodeLimits) -> Result<()> {
        Self::validate_dimensions(self.xd, self.yd, self.p, limits)?;
        let mut per_plane_pixels = 0u64;
        for layer in self.dl..=self.d {
            let lw = u64::from(self.layer_width(layer));
            let lh = u64::from(self.layer_height(layer));
            per_plane_pixels = per_plane_pixels.saturating_add(lw.saturating_mul(lh));
        }
        let total_pixels = per_plane_pixels.saturating_mul(u64::from(self.p));
        if total_pixels > limits.max_total_pixels {
            return Err(JbigError::AllocationLimitExceeded {
                requested: usize::try_from(total_pixels).unwrap_or(usize::MAX),
                limit: usize::try_from(limits.max_total_pixels).unwrap_or(usize::MAX),
            });
        }
        Ok(())
    }

    /// Validate concrete `(width, height, planes)` dimensions against `limits`.
    pub fn validate_dimensions(
        width: u32,
        height: u32,
        planes: u8,
        limits: &DecodeLimits,
    ) -> Result<()> {
        if width > limits.max_width || height > limits.max_height {
            return Err(JbigError::DimensionLimitExceeded {
                width,
                height,
                max_width: limits.max_width,
                max_height: limits.max_height,
            });
        }
        let total_pixels = u64::from(width) * u64::from(height);
        if total_pixels > limits.max_total_pixels {
            return Err(JbigError::AllocationLimitExceeded {
                requested: usize::try_from(total_pixels).unwrap_or(usize::MAX),
                limit: usize::try_from(limits.max_total_pixels).unwrap_or(usize::MAX),
            });
        }
        let row_bytes = u64::from(width).div_ceil(8);
        let plane_bytes = row_bytes.saturating_mul(u64::from(height));
        let total_bytes = plane_bytes.saturating_mul(u64::from(planes));
        let limit_u64 = u64::try_from(limits.max_alloc_bytes).unwrap_or(u64::MAX);
        if total_bytes > limit_u64 {
            return Err(JbigError::AllocationLimitExceeded {
                requested: usize::try_from(total_bytes).unwrap_or(usize::MAX),
                limit: limits.max_alloc_bytes,
            });
        }
        Ok(())
    }

    /// Whether `HITOLO` ordering is enabled.
    #[must_use]
    pub const fn has_hitolo(&self) -> bool {
        self.order & order::HITOLO != 0
    }

    /// Whether `LRLTWO` (2-line lowest-resolution template) is enabled.
    #[must_use]
    pub const fn has_lrltwo(&self) -> bool {
        self.options & options::LRLTWO != 0
    }

    /// Whether `VLENGTH` (`NEWLEN` marker permitted) is enabled.
    #[must_use]
    pub const fn has_vlength(&self) -> bool {
        self.options & options::VLENGTH != 0
    }

    /// Whether `TPDON` (differential-layer typical prediction) is enabled.
    #[must_use]
    pub const fn has_tpdon(&self) -> bool {
        self.options & options::TPDON != 0
    }

    /// Whether `TPBON` (lowest-resolution-layer typical prediction) is enabled.
    #[must_use]
    pub const fn has_tpbon(&self) -> bool {
        self.options & options::TPBON != 0
    }

    /// Whether `DPON` (deterministic prediction) is enabled.
    #[must_use]
    pub const fn has_dpon(&self) -> bool {
        self.options & options::DPON != 0
    }

    /// Whether `DPPRIV` (private DP table) is enabled.
    #[must_use]
    pub const fn has_dppriv(&self) -> bool {
        self.options & options::DPPRIV != 0
    }

    /// Whether `DPLAST` (reuse previous private DP table) is enabled.
    #[must_use]
    pub const fn has_dplast(&self) -> bool {
        self.options & options::DPLAST != 0
    }

    /// Return the `(outer, middle, inner)` loop nesting per ITU-T T.82 Table 11.
    #[must_use]
    pub const fn loop_order(&self) -> [LoopAxis; 3] {
        match self.order & 0x07 {
            0x00 => [LoopAxis::Plane, LoopAxis::Layer, LoopAxis::Stripe],
            0x02 => [LoopAxis::Layer, LoopAxis::Plane, LoopAxis::Stripe],
            0x03 => [LoopAxis::Layer, LoopAxis::Stripe, LoopAxis::Plane],
            0x04 => [LoopAxis::Stripe, LoopAxis::Plane, LoopAxis::Layer],
            0x05 => [LoopAxis::Plane, LoopAxis::Stripe, LoopAxis::Layer],
            // 0x06 (and fallback for unreachable validated values)
            _ => [LoopAxis::Stripe, LoopAxis::Layer, LoopAxis::Plane],
        }
    }

    /// Width in pixels at resolution layer `layer` (`0 <= layer <= self.d`).
    #[must_use]
    pub const fn layer_width(&self, layer: u8) -> u32 {
        let shift = self.d.saturating_sub(layer);
        ceil_div_pow2_u32(self.xd, shift)
    }

    /// Height in pixels at resolution layer `layer` (`0 <= layer <= self.d`).
    #[must_use]
    pub const fn layer_height(&self, layer: u8) -> u32 {
        let shift = self.d.saturating_sub(layer);
        ceil_div_pow2_u32(self.yd, shift)
    }

    /// Lines per stripe at resolution layer `layer` (`l0 * 2^layer`).
    #[must_use]
    pub const fn stripe_lines(&self, layer: u8) -> u64 {
        if layer >= 64 {
            return u64::MAX;
        }
        (self.l0 as u64).saturating_mul(1u64 << layer)
    }

    /// Total number of stripes for every layer at current `yd`.
    #[must_use]
    pub const fn num_stripes(&self) -> u64 {
        if self.l0 == 0 {
            return 0;
        }
        let y0 = self.layer_height(0) as u64;
        y0.div_ceil(self.l0 as u64)
    }

    /// Actual line count of stripe `s` at layer `layer`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn stripe_height(&self, layer: u8, stripe: u64) -> u32 {
        let total = self.layer_height(layer) as u64;
        let per_stripe = self.stripe_lines(layer);
        let start = stripe.saturating_mul(per_stripe);
        if start >= total {
            return 0;
        }
        let rem = total - start;
        let lines = if rem < per_stripe { rem } else { per_stripe };
        lines as u32
    }
}

#[inline]
const fn ceil_div_pow2_u32(val: u32, shift: u8) -> u32 {
    if val == 0 {
        return 0;
    }
    if shift >= 32 {
        return 1;
    }
    ((val - 1) >> shift) + 1
}

pub(crate) const fn axis_len(axis: LoopAxis, planes: usize, layers: &[usize], stripes: u64) -> u64 {
    match axis {
        LoopAxis::Plane => planes as u64,
        LoopAxis::Layer => layers.len() as u64,
        LoopAxis::Stripe => stripes,
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn resolve_indices(
    axes: [LoopAxis; 3],
    idx: [u64; 3],
    layers: &[usize],
) -> (usize, usize, u64) {
    let mut plane = 0usize;
    let mut layer = 0usize;
    let mut stripe = 0u64;
    for (&ax, &val) in axes.iter().zip(idx.iter()) {
        match ax {
            LoopAxis::Plane => plane = val as usize,
            LoopAxis::Layer => layer = layers[val as usize],
            LoopAxis::Stripe => stripe = val,
        }
    }
    (plane, layer, stripe)
}
