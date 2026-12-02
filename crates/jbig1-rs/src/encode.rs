// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.82 JBIG1 encoder (multi-layer, multi-plane, T.85 single-layer, markers).

use crate::bih::{Bih, DecodeLimits, axis_len, marker, options, resolve_indices};
use crate::error::{JbigError, Result};
use crate::qm::{Context, QmEncoder};
use crate::template::{
    AtOffset, BitPlane, CX_TPB2, CX_TPB3, CX_TPD, TemplateKind, context_differential_in_stripe,
    low_3x3_is_uniform_in_stripe, reduce_resolution_with_resets,
};

/// Scheduled `ATMOVE` event emitted into a stripe's `PSCD` before line `y_at`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtMoveEvent {
    /// Bit-plane index `0..p`.
    pub plane: u8,
    /// Resolution layer index `dl..=d`.
    pub layer: u8,
    /// Stripe index.
    pub stripe: u64,
    /// Stripe-relative line index where the new `(tx, ty)` takes effect.
    pub y_at: u32,
    /// New horizontal AT offset (`|tx| <= mx`).
    pub tx: i8,
    /// New upward vertical AT offset (`ty <= my`).
    pub ty: u8,
}

/// Configuration for encoding a BIE stream with [`encode_bie`].
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    /// Header parameters (`BIH`) controlling resolution layers, stripes, order, and options.
    pub bih: Bih,
    /// Optional private deterministic prediction table (required when `DPON | DPPRIV` without `DPLAST`).
    pub dp_table: Option<DpTable>,
    /// Stripes `(plane, layer, stripe)` that terminate with `SDRST` instead of `SDNORM`.
    pub reset_stripes: Vec<(u8, u8, u64)>,
    /// Optional `ATMOVE` events emitted inside specific stripes.
    pub at_moves: Vec<AtMoveEvent>,
    /// Optional `COMMENT` payloads emitted before the specified `(plane, layer, stripe)` (or at end).
    pub comments: Vec<Vec<u8>>,
    /// Optional `NEWLEN` value emitted during encoding when `VLENGTH` is enabled.
    pub newlen_yd: Option<u32>,
    /// Optional `ABORT` marker emitted after encoding `abort_after_stripes` stripes (for diagnostics/tests).
    pub emit_abort: bool,
}

use crate::template::DpTable;

impl EncodeConfig {
    /// Create a T.85 single-layer configuration (`dl=0, d=0, p=1, HITOLO`).
    #[must_use]
    pub fn t85(width: u32, height: u32, l0: u32, tpbon: bool, lrltwo: bool) -> Self {
        let mut opts = 0u8;
        if tpbon {
            opts |= options::TPBON;
        }
        if lrltwo {
            opts |= options::LRLTWO;
        }
        Self {
            bih: Bih::t85(width, height, l0, opts),
            dp_table: None,
            reset_stripes: Vec::new(),
            at_moves: Vec::new(),
            comments: Vec::new(),
            newlen_yd: None,
            emit_abort: false,
        }
    }

    /// Create a full ITU-T T.82 configuration with custom layers, planes, order, and options.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn t82(
        width: u32,
        height: u32,
        planes: u8,
        dl: u8,
        d: u8,
        l0: u32,
        order_flags: u8,
        option_flags: u8,
    ) -> Self {
        Self {
            bih: Bih {
                dl,
                d,
                p: planes,
                reserved: 0,
                xd: width,
                yd: height,
                l0: if l0 == 0 { height } else { l0 },
                mx: 8,
                my: 0,
                order: order_flags,
                options: option_flags,
            },
            dp_table: None,
            reset_stripes: Vec::new(),
            at_moves: Vec::new(),
            comments: Vec::new(),
            newlen_yd: None,
            emit_abort: false,
        }
    }
}

/// Borrowed view over a single MSB-first bitplane slice, avoiding whole-image clones.
#[derive(Clone, Copy)]
struct PlaneView<'a> {
    width: usize,
    height: usize,
    stride: usize,
    last_mask: u8,
    data: &'a [u8],
}

impl<'a> PlaneView<'a> {
    fn from_raw_parts(width: u32, height: u32, data: &'a [u8]) -> Option<Self> {
        let w = width as usize;
        let h = height as usize;
        let stride = w.div_ceil(8);
        let expected = stride.checked_mul(h)?;
        if data.len() != expected {
            return None;
        }
        let rem = w & 7;
        let last_mask = if rem == 0 { 0xFF } else { 0xFFu8 << (8 - rem) };
        Some(Self {
            width: w,
            height: h,
            stride,
            last_mask,
            data,
        })
    }

    fn from_plane(plane: &'a BitPlane) -> Result<Self> {
        let expected_stride = (plane.width as usize).div_ceil(8);
        let expected_len = expected_stride.checked_mul(plane.height as usize);
        if plane.stride != expected_stride || expected_len != Some(plane.data.len()) {
            return Err(JbigError::InvalidInput(
                "plane dimensions or stride do not match backing buffer",
            ));
        }
        Self::from_raw_parts(plane.width, plane.height, &plane.data).ok_or(JbigError::InvalidInput(
            "plane dimensions overflow buffer size",
        ))
    }

    #[inline]
    fn row(&self, y: usize) -> &'a [u8] {
        let start = y * self.stride;
        &self.data[start..start + self.stride]
    }

    #[inline]
    fn row_is_uniform(&self, y: usize) -> bool {
        let cur = self.row(y);
        let full = self.stride - 1;
        let first = cur[0];
        if first == 0 {
            cur[..full].iter().all(|&b| b == 0) && (cur[full] & self.last_mask) == 0
        } else if first == 0xFF {
            cur[..full].iter().all(|&b| b == 0xFF) && (cur[full] & self.last_mask) == self.last_mask
        } else {
            false
        }
    }

    #[inline]
    fn row_equals_prev(&self, y: usize, prev_row_zeroed: bool) -> bool {
        let cur = self.row(y);
        let full = self.stride - 1;
        if y == 0 || prev_row_zeroed {
            return cur[..full].iter().all(|&b| b == 0) && (cur[full] & self.last_mask) == 0;
        }
        let prev = self.row(y - 1);
        cur[..full] == prev[..full] && (cur[full] & self.last_mask) == (prev[full] & self.last_mask)
    }
}

/// Encode a single-layer T.85 bi-level image (`dl=0, d=0, p=1, HITOLO`) for TIFF `Compression = 34661`.
pub fn encode_t85_strip(
    packed_msb: &[u8],
    width: u32,
    height: u32,
    tpbon: bool,
    lrltwo: bool,
) -> Result<Vec<u8>> {
    encode_t85_strip_with_limit(packed_msb, width, height, tpbon, lrltwo, None)
}

/// Encode a single-layer T.85 bi-level image with an optional maximum output byte budget.
pub fn encode_t85_strip_with_limit(
    packed_msb: &[u8],
    width: u32,
    height: u32,
    tpbon: bool,
    lrltwo: bool,
    max_output_bytes: Option<usize>,
) -> Result<Vec<u8>> {
    let view = PlaneView::from_raw_parts(width, height, packed_msb).ok_or(
        JbigError::InvalidInput("packed_msb length does not match width/height"),
    )?;
    let cfg = EncodeConfig::t85(width, height, height.max(1), tpbon, lrltwo);
    let limits = DecodeLimits::default();
    cfg.bih.validate(&limits)?;
    cfg.bih.validate_resolved(&limits)?;
    encode_single_base_plane(view, &cfg, max_output_bytes)
}

/// Encode one or more full-resolution bi-level [`BitPlane`]s into a compliant ITU-T T.82 BIE.
#[allow(clippy::cast_possible_truncation)]
pub fn encode_bie(planes: &[BitPlane], config: &EncodeConfig) -> Result<Vec<u8>> {
    let bih = config.bih;
    let limits = DecodeLimits::default();
    bih.validate(&limits)?;
    if bih.dl != 0 {
        return Err(JbigError::InvalidLayerRange {
            dl: bih.dl,
            d: bih.d,
        });
    }
    if planes.len() != usize::from(bih.p) {
        return Err(JbigError::InvalidInput(
            "planes slice length does not match BIH p",
        ));
    }

    let target_yd = config.newlen_yd.unwrap_or(bih.yd);
    if config.newlen_yd.is_some() && (!bih.has_vlength() || target_yd == 0 || target_yd > bih.yd) {
        return Err(JbigError::InvalidInput(
            "invalid newlen_yd for BIH VLENGTH/yd",
        ));
    }

    let mut top_views = Vec::with_capacity(planes.len());
    for pl in planes {
        let view = PlaneView::from_plane(pl)?;
        if pl.width != bih.xd || pl.height != target_yd {
            return Err(JbigError::InvalidInput("plane dimensions do not match BIH"));
        }
        top_views.push(view);
    }

    let mut effective_bih = bih;
    effective_bih.yd = target_yd;
    effective_bih.validate_resolved(&limits)?;

    let dp_owned;
    let dp_table = if bih.has_dpon() {
        if bih.has_dppriv() {
            if let Some(custom) = &config.dp_table {
                if !custom.has_valid_sizes() {
                    return Err(JbigError::InvalidInput("invalid dp_table vector sizes"));
                }
                Some(custom)
            } else if bih.has_dplast() {
                return Err(JbigError::MissingPreviousDpTable);
            } else {
                dp_owned = DpTable::default_table();
                Some(&dp_owned)
            }
        } else {
            dp_owned = DpTable::default_table();
            Some(&dp_owned)
        }
    } else {
        None
    };

    let num_planes = usize::from(bih.p);
    let max_d = usize::from(bih.d);
    let num_stripes = effective_bih.num_stripes();

    // Validate all scheduled AT moves up front.
    for ev in &config.at_moves {
        if usize::from(ev.plane) >= num_planes
            || ev.layer < bih.dl
            || ev.layer > bih.d
            || ev.stripe >= num_stripes
        {
            return Err(JbigError::InvalidAtmove {
                y_at: ev.y_at,
                tx: ev.tx,
                ty: ev.ty,
            });
        }
        let stripe_lines = effective_bih.stripe_lines(ev.layer);
        let tmpl = TemplateKind::for_layer(ev.layer, bih.has_lrltwo());
        AtOffset::from_atmove(
            ev.y_at,
            ev.tx,
            ev.ty,
            bih.mx,
            bih.my,
            stripe_lines,
            tmpl,
            AtOffset::default(),
        )?;
    }

    // Fast single-layer, single-plane path avoids pyramid construction completely.
    if max_d == 0 && num_planes == 1 && dp_table.is_none() {
        return encode_single_base_plane(top_views[0], config, None);
    }

    // Build reduced resolution layers `0..max_d` for each bit-plane while borrowing layer `max_d`.
    let mut reduced_layers: Vec<Vec<BitPlane>> = Vec::with_capacity(planes.len());
    for (p_idx, pl) in planes.iter().enumerate() {
        let mut layers = vec![None; max_d];
        for d in (1..=max_d).rev() {
            let stripe_lines_d = effective_bih.stripe_lines(d as u8);
            let mut layer_resets: Vec<usize> = config
                .reset_stripes
                .iter()
                .filter(|&&(rp, rd, rs)| {
                    rp == p_idx as u8
                        && rd == d as u8
                        && rs.checked_add(1).is_some_and(|next| next < num_stripes)
                })
                .filter_map(|&(_, _, rs)| {
                    rs.checked_add(1)
                        .and_then(|next| next.checked_mul(stripe_lines_d))
                        .and_then(|v| usize::try_from(v).ok())
                })
                .collect();
            layer_resets.sort_unstable();
            let src_ref: &BitPlane = if d == max_d {
                pl
            } else {
                layers[d].as_ref().expect("higher reduced layer populated")
            };
            layers[d - 1] = Some(reduce_resolution_with_resets(src_ref, &layer_resets));
        }
        let concrete: Vec<BitPlane> = layers
            .into_iter()
            .map(|opt| opt.expect("reduced layer populated"))
            .collect();
        reduced_layers.push(concrete);
    }

    let raw_bytes: usize = planes.iter().map(|p| p.data.len()).sum();
    let mut out = Vec::with_capacity(256 + (raw_bytes / 8).min(2 * 1024 * 1024));
    out.extend_from_slice(&bih.to_bytes());
    if bih.has_dpon()
        && bih.has_dppriv()
        && !bih.has_dplast()
        && let Some(table) = dp_table
    {
        out.extend_from_slice(&table.to_bytes());
    }

    for comment in &config.comments {
        write_comment(&mut out, comment)?;
    }

    let min_d = usize::from(bih.dl);
    let num_layers = max_d + 1;
    let mut coders = vec![vec![QmEncoder::new(); num_layers]; num_planes];
    let mut contexts = vec![vec![Vec::<Context>::new(); num_layers]; num_planes];
    let mut at_offsets = vec![vec![AtOffset::default(); num_layers]; num_planes];
    let mut prev_lntp = vec![vec![1u8; num_layers]; num_planes];
    let mut line_reset_y = vec![vec![0usize; num_layers]; num_planes];

    for p in 0..num_planes {
        for d in min_d..=max_d {
            let ctx_count = if d == 0 { 1024 } else { 4096 };
            contexts[p][d] = vec![Context::default(); ctx_count];
            at_offsets[p][d] = if d == 0 {
                AtOffset::default_base(bih.has_lrltwo())
            } else {
                AtOffset::default_diff()
            };
        }
    }

    let layer_seq: Vec<usize> = if bih.has_hitolo() {
        (min_d..=max_d).rev().collect()
    } else {
        (min_d..=max_d).collect()
    };
    let axes = bih.loop_order();
    let mut newlen_emitted = false;
    let counts = [
        axis_len(axes[0], num_planes, &layer_seq, num_stripes),
        axis_len(axes[1], num_planes, &layer_seq, num_stripes),
        axis_len(axes[2], num_planes, &layer_seq, num_stripes),
    ];

    for i0 in 0..counts[0] {
        for i1 in 0..counts[1] {
            for i2 in 0..counts[2] {
                let (p, d, s) = resolve_indices(axes, [i0, i1, i2], &layer_seq);
                let layer_u8 = d as u8;
                let plane_u8 = p as u8;
                let stripe_lines = effective_bih.stripe_lines(layer_u8) as usize;
                let y_start = (s as usize) * stripe_lines;
                let h = effective_bih.stripe_height(layer_u8, s) as usize;

                let has_manual_moves_for_layer = config
                    .at_moves
                    .iter()
                    .any(|ev| ev.plane == plane_u8 && ev.layer == layer_u8);
                let mut stripe_moves: Vec<AtMoveEvent> = config
                    .at_moves
                    .iter()
                    .filter(|ev| ev.plane == plane_u8 && ev.layer == layer_u8 && ev.stripe == s)
                    .copied()
                    .collect();
                stripe_moves.sort_by_key(|ev| ev.y_at);

                let enc = &mut coders[p][d];
                let cx = &mut contexts[p][d];
                let at = &mut at_offsets[p][d];
                let lntp_prev = &mut prev_lntp[p][d];
                let y_reset = line_reset_y[p][d];

                if d == 0 {
                    let base_view = if max_d == 0 {
                        top_views[p]
                    } else {
                        PlaneView::from_plane(&reduced_layers[p][0])?
                    };
                    if !has_manual_moves_for_layer && bih.mx > 0 {
                        plan_auto_at_moves(
                            base_view,
                            plane_u8,
                            s,
                            y_start,
                            h,
                            y_reset,
                            bih.has_lrltwo(),
                            bih.mx,
                            *at,
                            &mut stripe_moves,
                        );
                    }
                    encode_base_stripe(
                        base_view,
                        y_start,
                        h,
                        y_reset,
                        bih.has_lrltwo(),
                        bih.has_tpbon(),
                        enc,
                        cx,
                        at,
                        lntp_prev,
                        &stripe_moves,
                    );
                } else {
                    let high_ref: &BitPlane = if d == max_d {
                        &planes[p]
                    } else {
                        &reduced_layers[p][d]
                    };
                    let low_ref = &reduced_layers[p][d - 1];
                    encode_diff_stripe(
                        high_ref,
                        low_ref,
                        y_start,
                        h,
                        y_reset,
                        bih.has_tpdon(),
                        dp_table,
                        enc,
                        cx,
                        at,
                        lntp_prev,
                        &stripe_moves,
                    );
                }

                if config.emit_abort {
                    enc.take_bytes_into(&mut out);
                    out.push(marker::ESC);
                    out.push(marker::ABORT);
                    return Ok(out);
                }

                enc.flush();
                enc.take_bytes_into(&mut out);

                if let Some(new_yd) = config.newlen_yd
                    && !newlen_emitted
                    && s + 1 == num_stripes
                {
                    let bytes = new_yd.to_be_bytes();
                    out.extend_from_slice(&[
                        marker::ESC,
                        marker::NEWLEN,
                        bytes[0],
                        bytes[1],
                        bytes[2],
                        bytes[3],
                    ]);
                    newlen_emitted = true;
                }

                let is_reset = config
                    .reset_stripes
                    .iter()
                    .any(|&(rp, rd, rs)| rp == plane_u8 && rd == layer_u8 && rs == s);
                out.push(marker::ESC);
                if is_reset {
                    out.push(marker::SDRST);
                    for c in cx.iter_mut() {
                        c.reset();
                    }
                    *at = if d == 0 {
                        AtOffset::default_base(bih.has_lrltwo())
                    } else {
                        AtOffset::default_diff()
                    };
                    *lntp_prev = 1;
                    line_reset_y[p][d] = y_start + h;
                } else {
                    out.push(marker::SDNORM);
                    line_reset_y[p][d] = 0;
                }
            }
        }
    }

    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
fn encode_single_base_plane(
    view: PlaneView<'_>,
    config: &EncodeConfig,
    max_output_bytes: Option<usize>,
) -> Result<Vec<u8>> {
    let bih = config.bih;
    let target_yd = config.newlen_yd.unwrap_or(bih.yd);
    let mut effective_bih = bih;
    effective_bih.yd = target_yd;
    let num_stripes = effective_bih.num_stripes();

    if let Some(limit) = max_output_bytes
        && limit < crate::bih::BIH_SIZE
    {
        return Err(JbigError::OutputLimitExceeded { limit });
    }

    let est = 256usize.saturating_add((view.data.len() / 8).min(2 * 1024 * 1024));
    let mut enc = QmEncoder::new();
    if let Some(limit) = max_output_bytes {
        enc.reserve_exact(est.min(limit));
        enc.set_max_bytes(Some(limit));
    } else {
        enc.reserve(est);
    }
    enc.push_raw_bytes(&bih.to_bytes());
    for comment in &config.comments {
        write_comment(enc.out_mut(), comment)?;
    }
    let mut cx = vec![Context::default(); 1024];
    let mut at = AtOffset::default_base(bih.has_lrltwo());
    let mut lntp_prev = 1u8;
    let mut y_reset = 0usize;
    let stripe_lines = effective_bih.stripe_lines(0) as usize;
    let has_manual_moves = config
        .at_moves
        .iter()
        .any(|ev| ev.plane == 0 && ev.layer == 0);
    let mut newlen_emitted = false;

    let mut stripe_moves: Vec<AtMoveEvent> = Vec::new();
    for s in 0..num_stripes {
        let y_start = (s as usize) * stripe_lines;
        let h = effective_bih.stripe_height(0, s) as usize;
        stripe_moves.clear();
        stripe_moves.extend(
            config
                .at_moves
                .iter()
                .filter(|ev| ev.plane == 0 && ev.layer == 0 && ev.stripe == s)
                .copied(),
        );
        stripe_moves.sort_by_key(|ev| ev.y_at);

        if !has_manual_moves && bih.mx > 0 {
            plan_auto_at_moves(
                view,
                0,
                s,
                y_start,
                h,
                y_reset,
                bih.has_lrltwo(),
                bih.mx,
                at,
                &mut stripe_moves,
            );
        }

        encode_base_stripe(
            view,
            y_start,
            h,
            y_reset,
            bih.has_lrltwo(),
            bih.has_tpbon(),
            &mut enc,
            &mut cx,
            &mut at,
            &mut lntp_prev,
            &stripe_moves,
        );

        if let Some(limit) = max_output_bytes
            && enc.exceeded_limit()
        {
            return Err(JbigError::OutputLimitExceeded { limit });
        }

        if config.emit_abort {
            enc.push_raw_bytes(&[marker::ESC, marker::ABORT]);
            return Ok(enc.into_bytes());
        }

        enc.flush();

        if let Some(new_yd) = config.newlen_yd
            && !newlen_emitted
            && s + 1 == num_stripes
        {
            let bytes = new_yd.to_be_bytes();
            enc.push_raw_bytes(&[
                marker::ESC,
                marker::NEWLEN,
                bytes[0],
                bytes[1],
                bytes[2],
                bytes[3],
            ]);
            newlen_emitted = true;
        }

        let is_reset = config
            .reset_stripes
            .iter()
            .any(|&(rp, rd, rs)| rp == 0 && rd == 0 && rs == s);
        if is_reset {
            enc.push_raw_bytes(&[marker::ESC, marker::SDRST]);
            for c in &mut cx {
                c.reset();
            }
            at = AtOffset::default_base(bih.has_lrltwo());
            lntp_prev = 1;
            y_reset = y_start + h;
        } else {
            enc.push_raw_bytes(&[marker::ESC, marker::SDNORM]);
            y_reset = 0;
        }

        if let Some(limit) = max_output_bytes
            && enc.exceeded_limit()
        {
            return Err(JbigError::OutputLimitExceeded { limit });
        }
    }

    Ok(enc.into_bytes())
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn plan_auto_at_moves(
    plane: PlaneView<'_>,
    plane_idx: u8,
    stripe: u64,
    y_start: usize,
    height: usize,
    y_reset: usize,
    lrltwo: bool,
    mx: u8,
    initial_at: AtOffset,
    out_moves: &mut Vec<AtMoveEvent>,
) {
    const CHECKPOINT_STEP: usize = 64;
    const MAX_SAMPLE_ROWS: usize = 12;

    let default_at = AtOffset::default_base(lrltwo);
    let min_tx = usize::from(if lrltwo { 5u8 } else { 3u8 });
    let max_tx = usize::from(mx.min(127)).min(plane.width.saturating_sub(1));
    if max_tx < min_tx || height == 0 {
        return;
    }

    let mut cur_at = initial_at;
    let mut dy = 0usize;
    let mut saw_content = false;

    while dy < height {
        // Skip uniform all-zero / all-one rows (and synthetic row-0 reset boundary if more rows exist).
        while dy < height && plane.row_is_uniform(y_start + dy) {
            dy += 1;
        }
        if dy >= height {
            break;
        }
        let first_content_dy = dy;
        if saw_content && height - first_content_dy < 16 {
            break;
        }
        saw_content = true;

        let mut sampled_rows = [0usize; MAX_SAMPLE_ROWS];
        let mut n_sampled = 0usize;
        let scan_end = (dy + 32).min(height);
        let mut scan_dy = dy;
        while scan_dy < scan_end && n_sampled < MAX_SAMPLE_ROWS {
            let y = y_start + scan_dy;
            if !(plane.row_is_uniform(y) || y == y_reset && height > 1) {
                sampled_rows[n_sampled] = y;
                n_sampled += 1;
            }
            scan_dy += 1;
        }

        if n_sampled > 0 {
            let total_bits = n_sampled * plane.width;
            if total_bits >= 256 {
                let target = evaluate_at_window(
                    plane,
                    &sampled_rows[..n_sampled],
                    y_reset,
                    min_tx,
                    max_tx,
                    default_at,
                    cur_at,
                );
                if target != cur_at {
                    let wire_tx = if target == default_at {
                        0i8
                    } else {
                        -target.tx
                    };
                    let wire_ty = if target == default_at { 0u8 } else { target.ty };
                    out_moves.push(AtMoveEvent {
                        plane: plane_idx,
                        layer: 0,
                        stripe,
                        y_at: first_content_dy as u32,
                        tx: wire_tx,
                        ty: wire_ty,
                    });
                    cur_at = target;
                }
            }
        }

        dy = first_content_dy + CHECKPOINT_STEP;
    }
}

fn evaluate_at_window(
    plane: PlaneView<'_>,
    sampled_rows: &[usize],
    y_reset: usize,
    min_tx: usize,
    max_tx: usize,
    default_at: AtOffset,
    cur_at: AtOffset,
) -> AtOffset {
    let total_bits = sampled_rows.len() * plane.width;
    let stride = plane.stride;
    let last_mask = plane.last_mask;
    let mut def_miss = 0usize;
    let mut lag_miss = [0usize; 128];

    for &y in sampled_rows {
        let cur = plane.row(y);
        let prev = if y > y_reset {
            Some(plane.row(y - 1))
        } else {
            None
        };
        let mut prev2_word = 0u64;
        let mut prev1_word = 0u64;
        for byte_idx in (0..stride).step_by(8) {
            let cur_w = load_masked_u64(cur, byte_idx, last_mask);
            let next_prev_top = match prev {
                Some(pr) if byte_idx + 8 < stride => {
                    u64::from(load_masked_byte(pr, byte_idx + 8, stride, last_mask)) >> 6
                }
                _ => 0,
            };
            let prev_w = match prev {
                Some(pr) => load_masked_u64(pr, byte_idx, last_mask),
                None => 0,
            };
            let prev_plus2 = (prev_w << 2) | next_prev_top;
            let valid_bits = (plane.width - byte_idx * 8).min(64);
            let valid_mask = if valid_bits == 64 {
                u64::MAX
            } else {
                u64::MAX << (64 - valid_bits)
            };
            def_miss += ((cur_w ^ prev_plus2) & valid_mask).count_ones() as usize;

            let byte_x = byte_idx * 8;
            for (lag, slot) in lag_miss
                .iter_mut()
                .enumerate()
                .skip(min_tx)
                .take(max_tx - min_tx + 1)
            {
                let left_ignore = lag.saturating_sub(byte_x);
                if left_ignore >= 64 {
                    continue;
                }
                let shifted_cur = match lag.cmp(&64) {
                    core::cmp::Ordering::Less => (prev1_word << (64 - lag)) | (cur_w >> lag),
                    core::cmp::Ordering::Equal => prev1_word,
                    core::cmp::Ordering::Greater => {
                        let s = lag - 64;
                        (prev2_word << (64 - s)) | (prev1_word >> s)
                    }
                };
                let lag_mask = valid_mask & (u64::MAX >> left_ignore);
                *slot += ((cur_w ^ shifted_cur) & lag_mask).count_ones() as usize;
            }
            prev2_word = prev1_word;
            prev1_word = cur_w;
        }
    }

    let mut best_lag = min_tx;
    let mut best_miss = lag_miss[min_tx];
    for (lag, &miss) in lag_miss
        .iter()
        .enumerate()
        .skip(min_tx + 1)
        .take(max_tx - min_tx)
    {
        if miss < best_miss {
            best_miss = miss;
            best_lag = lag;
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    let best_at = AtOffset {
        tx: -(best_lag as i8),
        ty: 0,
    };

    if cur_at == default_at {
        if best_miss.saturating_mul(10) < def_miss.saturating_mul(6)
            && def_miss.saturating_sub(best_miss) > total_bits / 16
        {
            best_at
        } else {
            default_at
        }
    } else {
        let cur_lag = usize::from((-cur_at.tx).cast_unsigned());
        let cur_miss = lag_miss[cur_lag];
        if def_miss.saturating_mul(10) < cur_miss.saturating_mul(8)
            && cur_miss.saturating_sub(def_miss) > total_bits / 64
            && def_miss <= best_miss
        {
            default_at
        } else if best_miss.saturating_mul(10) < cur_miss.saturating_mul(6)
            && cur_miss.saturating_sub(best_miss) > total_bits / 64
        {
            best_at
        } else {
            cur_at
        }
    }
}

#[inline]
fn load_masked_byte(row: &[u8], idx: usize, stride: usize, last_mask: u8) -> u8 {
    let b = row[idx];
    if idx + 1 == stride { b & last_mask } else { b }
}

#[inline]
fn load_masked_u64(row: &[u8], start: usize, last_mask: u8) -> u64 {
    let mut buf = [0u8; 8];
    let stride = row.len();
    let take = (stride - start).min(8);
    buf[..take].copy_from_slice(&row[start..start + take]);
    if start + take == stride && take > 0 {
        buf[take - 1] &= last_mask;
    }
    u64::from_be_bytes(buf)
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn encode_base_stripe(
    plane: PlaneView<'_>,
    y_start: usize,
    height: usize,
    y_reset: usize,
    lrltwo: bool,
    tpbon: bool,
    enc: &mut QmEncoder,
    cx: &mut [Context],
    at: &mut AtOffset,
    prev_lntp: &mut u8,
    at_moves: &[AtMoveEvent],
) {
    let cx = &mut cx[..1024];
    let tpb_cx = if lrltwo { CX_TPB2 } else { CX_TPB3 };
    let default_at = AtOffset::default_base(lrltwo);
    let mut move_idx = 0;

    emit_stripe_at_moves(at_moves, enc);

    for dy in 0..height {
        apply_at_moves_for_line(dy as u32, &mut move_idx, at_moves, default_at, at);
        let y = y_start + dy;
        if tpbon {
            let typical = plane.row_equals_prev(y, y == y_reset);
            let lntp = u8::from(!typical);
            let slntp = (!(lntp ^ *prev_lntp)) & 1;
            *prev_lntp = lntp;
            enc.encode_bit_fast(&mut cx[tpb_cx], slntp);
            if typical {
                continue;
            }
        }

        let row_cur = plane.row(y);
        let row_m1 = if y > y_reset {
            Some(plane.row(y - 1))
        } else {
            None
        };
        let row_m2 = if !lrltwo && y >= y_reset + 2 {
            Some(plane.row(y - 2))
        } else {
            None
        };

        let active_at = *at;
        if active_at == default_at {
            if lrltwo {
                encode_row_2line_default(plane.width, row_m1, row_cur, plane.last_mask, enc, cx);
            } else {
                encode_row_3line_default(
                    plane.width,
                    row_m2,
                    row_m1,
                    row_cur,
                    plane.last_mask,
                    enc,
                    cx,
                );
            }
        } else if active_at.ty == 0 && (-56..=-1).contains(&active_at.tx) {
            let lag = u32::from((-active_at.tx).cast_unsigned());
            if lrltwo {
                encode_row_2line_horiz(plane.width, row_m1, row_cur, plane.last_mask, lag, enc, cx);
            } else {
                encode_row_3line_horiz(
                    plane.width,
                    row_m2,
                    row_m1,
                    row_cur,
                    plane.last_mask,
                    lag,
                    enc,
                    cx,
                );
            }
        } else {
            encode_row_general_at(plane, y, y_reset, lrltwo, active_at, row_cur, enc, cx);
        }
        if enc.exceeded_limit() {
            return;
        }
    }
}

#[inline]
fn row_byte(row: Option<&[u8]>, idx: usize, stride: usize, last_mask: u8) -> u32 {
    match row {
        Some(r) if idx + 1 < stride => u32::from(r[idx]),
        Some(r) if idx + 1 == stride => u32::from(r[idx] & last_mask),
        _ => 0,
    }
}

fn encode_row_3line_default(
    width: usize,
    row_m2: Option<&[u8]>,
    row_m1: Option<&[u8]>,
    row_cur: &[u8],
    last_mask: u8,
    enc: &mut QmEncoder,
    cx: &mut [Context],
) {
    let stride = row_cur.len();
    let mut r_m2 =
        (row_byte(row_m2, 0, stride, last_mask) << 8) | row_byte(row_m2, 1, stride, last_mask);
    let mut r_m1 =
        (row_byte(row_m1, 0, stride, last_mask) << 8) | row_byte(row_m1, 1, stride, last_mask);
    let mut r_cur = 0u32;

    for (byte_idx, &raw_b) in row_cur.iter().enumerate() {
        let rem_w = width - byte_idx * 8;
        let cur_b = if byte_idx + 1 == stride {
            raw_b & last_mask
        } else {
            raw_b
        };

        if rem_w >= 8
            && cur_b == 0
            && cx[0].mps == 0
            && (r_m2 & 0x0001_FF80) == 0
            && (r_m1 & 0x0003_FFC0) == 0
            && r_cur.trailing_zeros() >= 2
            && enc.try_encode_8_mps_fast(cx[0])
        {
            r_m2 = (r_m2 << 8) | row_byte(row_m2, byte_idx + 2, stride, last_mask);
            r_m1 = (r_m1 << 8) | row_byte(row_m1, byte_idx + 2, stride, last_mask);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut sh = cur_b;
        for _ in 0..n_bits {
            let ctx_id =
                (((r_m2 >> 7) & 0x0380) | ((r_m1 >> 11) & 0x007C) | (r_cur & 0x0003)) as usize;
            let bit = sh >> 7;
            enc.encode_bit_fast(&mut cx[ctx_id & 0x3FF], bit);
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
            sh <<= 1;
        }
        if n_bits == 8 {
            r_m2 |= row_byte(row_m2, byte_idx + 2, stride, last_mask);
            r_m1 |= row_byte(row_m1, byte_idx + 2, stride, last_mask);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn encode_row_3line_horiz(
    width: usize,
    row_m2: Option<&[u8]>,
    row_m1: Option<&[u8]>,
    row_cur: &[u8],
    last_mask: u8,
    lag: u32,
    enc: &mut QmEncoder,
    cx: &mut [Context],
) {
    let stride = row_cur.len();
    let mut r_m2 =
        (row_byte(row_m2, 0, stride, last_mask) << 8) | row_byte(row_m2, 1, stride, last_mask);
    let mut r_m1 =
        (row_byte(row_m1, 0, stride, last_mask) << 8) | row_byte(row_m1, 1, stride, last_mask);
    let mut r_cur = 0u64;
    let lag_m1 = lag - 1;
    let lag_mask = u64::MAX >> (64 - lag.max(2));

    for (byte_idx, &raw_b) in row_cur.iter().enumerate() {
        let rem_w = width - byte_idx * 8;
        let cur_b = if byte_idx + 1 == stride {
            raw_b & last_mask
        } else {
            raw_b
        };

        if rem_w >= 8
            && cur_b == 0
            && cx[0].mps == 0
            && (r_m2 & 0x0001_FF80) == 0
            && (r_m1 & 0x0003_FF80) == 0
            && (r_cur & lag_mask) == 0
            && enc.try_encode_8_mps_fast(cx[0])
        {
            r_m2 = (r_m2 << 8) | row_byte(row_m2, byte_idx + 2, stride, last_mask);
            r_m1 = (r_m1 << 8) | row_byte(row_m1, byte_idx + 2, stride, last_mask);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut sh = cur_b;
        for _ in 0..n_bits {
            let at_bit = (((r_cur >> lag_m1) & 1) as u32) << 2;
            let ctx_id = (((r_m2 >> 7) & 0x0380)
                | ((r_m1 >> 11) & 0x0078)
                | at_bit
                | ((r_cur as u32) & 0x0003)) as usize;
            let bit = sh >> 7;
            enc.encode_bit_fast(&mut cx[ctx_id & 0x3FF], bit);
            r_cur = (r_cur << 1) | u64::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
            sh <<= 1;
        }
        if n_bits == 8 {
            r_m2 |= row_byte(row_m2, byte_idx + 2, stride, last_mask);
            r_m1 |= row_byte(row_m1, byte_idx + 2, stride, last_mask);
        }
    }
}

fn encode_row_2line_default(
    width: usize,
    row_m1: Option<&[u8]>,
    row_cur: &[u8],
    last_mask: u8,
    enc: &mut QmEncoder,
    cx: &mut [Context],
) {
    let stride = row_cur.len();
    let mut r_m1 =
        (row_byte(row_m1, 0, stride, last_mask) << 8) | row_byte(row_m1, 1, stride, last_mask);
    let mut r_cur = 0u32;

    for (byte_idx, &raw_b) in row_cur.iter().enumerate() {
        let rem_w = width - byte_idx * 8;
        let cur_b = if byte_idx + 1 == stride {
            raw_b & last_mask
        } else {
            raw_b
        };

        if rem_w >= 8
            && cur_b == 0
            && cx[0].mps == 0
            && (r_m1 & 0x0007_FFC0) == 0
            && r_cur.trailing_zeros() >= 4
            && enc.try_encode_8_mps_fast(cx[0])
        {
            r_m1 = (r_m1 << 8) | row_byte(row_m1, byte_idx + 2, stride, last_mask);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut sh = cur_b;
        for _ in 0..n_bits {
            let ctx_id = (((r_m1 >> 9) & 0x03F0) | (r_cur & 0x000F)) as usize;
            let bit = sh >> 7;
            enc.encode_bit_fast(&mut cx[ctx_id & 0x3FF], bit);
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m1 <<= 1;
            sh <<= 1;
        }
        if n_bits == 8 {
            r_m1 |= row_byte(row_m1, byte_idx + 2, stride, last_mask);
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn encode_row_2line_horiz(
    width: usize,
    row_m1: Option<&[u8]>,
    row_cur: &[u8],
    last_mask: u8,
    lag: u32,
    enc: &mut QmEncoder,
    cx: &mut [Context],
) {
    let stride = row_cur.len();
    let mut r_m1 =
        (row_byte(row_m1, 0, stride, last_mask) << 8) | row_byte(row_m1, 1, stride, last_mask);
    let mut r_cur = 0u64;
    let lag_m1 = lag - 1;
    let lag_mask = u64::MAX >> (64 - lag.max(4));

    for (byte_idx, &raw_b) in row_cur.iter().enumerate() {
        let rem_w = width - byte_idx * 8;
        let cur_b = if byte_idx + 1 == stride {
            raw_b & last_mask
        } else {
            raw_b
        };

        if rem_w >= 8
            && cur_b == 0
            && cx[0].mps == 0
            && (r_m1 & 0x0007_FF80) == 0
            && (r_cur & lag_mask) == 0
            && enc.try_encode_8_mps_fast(cx[0])
        {
            r_m1 = (r_m1 << 8) | row_byte(row_m1, byte_idx + 2, stride, last_mask);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut sh = cur_b;
        for _ in 0..n_bits {
            let at_bit = (((r_cur >> lag_m1) & 1) as u32) << 4;
            let ctx_id = (((r_m1 >> 9) & 0x03E0) | at_bit | ((r_cur as u32) & 0x000F)) as usize;
            let bit = sh >> 7;
            enc.encode_bit_fast(&mut cx[ctx_id & 0x3FF], bit);
            r_cur = (r_cur << 1) | u64::from(bit);
            r_m1 <<= 1;
            sh <<= 1;
        }
        if n_bits == 8 {
            r_m1 |= row_byte(row_m1, byte_idx + 2, stride, last_mask);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_row_general_at(
    plane: PlaneView<'_>,
    y: usize,
    y_reset: usize,
    lrltwo: bool,
    at: AtOffset,
    row_cur: &[u8],
    enc: &mut QmEncoder,
    cx: &mut [Context],
) {
    let at_y = y.cast_signed() - isize::from(at.ty);
    let at_row = if at_y >= y_reset.cast_signed() && (at_y.cast_unsigned()) < plane.height {
        Some(plane.row(at_y.cast_unsigned()))
    } else {
        None
    };
    let row_m1 = if y > y_reset {
        Some(plane.row(y - 1))
    } else {
        None
    };
    let row_m2 = if !lrltwo && y >= y_reset + 2 {
        Some(plane.row(y - 2))
    } else {
        None
    };

    let stride = row_cur.len();
    let mut r_m2 = (row_byte(row_m2, 0, stride, plane.last_mask) << 8)
        | row_byte(row_m2, 1, stride, plane.last_mask);
    let mut r_m1 = (row_byte(row_m1, 0, stride, plane.last_mask) << 8)
        | row_byte(row_m1, 1, stride, plane.last_mask);
    let mut r_cur = 0u32;

    for (byte_idx, &raw_b) in row_cur.iter().enumerate() {
        let n_bits = (plane.width - byte_idx * 8).min(8);
        let mut sh = raw_b;
        for k in 0..n_bits {
            let x = byte_idx * 8 + k;
            let ax = x.cast_signed() + isize::from(at.tx);
            let at_bit = match at_row {
                Some(ar) if ax >= 0 && (ax.cast_unsigned()) < plane.width => {
                    let uax = ax.cast_unsigned();
                    u32::from((ar[uax >> 3] >> (7 - (uax & 7))) & 1)
                }
                _ => 0,
            };
            let ctx_id = if lrltwo {
                (((r_m1 >> 9) & 0x03E0) | (at_bit << 4) | (r_cur & 0x000F)) as usize
            } else {
                (((r_m2 >> 7) & 0x0380)
                    | ((r_m1 >> 11) & 0x0078)
                    | (at_bit << 2)
                    | (r_cur & 0x0003)) as usize
            };
            let bit = sh >> 7;
            enc.encode_bit_fast(&mut cx[ctx_id & 0x3FF], bit);
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
            sh <<= 1;
        }
        if n_bits == 8 {
            r_m2 |= row_byte(row_m2, byte_idx + 2, stride, plane.last_mask);
            r_m1 |= row_byte(row_m1, byte_idx + 2, stride, plane.last_mask);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn encode_diff_stripe(
    high: &BitPlane,
    low: &BitPlane,
    y_start: usize,
    height: usize,
    y_reset: usize,
    tpdon: bool,
    dp_table: Option<&DpTable>,
    enc: &mut QmEncoder,
    cx: &mut [Context],
    at: &mut AtOffset,
    _prev_lntp: &mut u8,
    at_moves: &[AtMoveEvent],
) {
    let width = high.width as usize;
    let default_at = AtOffset::default_diff();
    let low_stripe_end = (y_start + height).div_ceil(2).cast_signed();
    let mut move_idx = 0;
    let mut pair_typical = false;

    emit_stripe_at_moves(at_moves, enc);

    for dy in 0..height {
        apply_at_moves_for_line(dy as u32, &mut move_idx, at_moves, default_at, at);
        let y = y_start + dy;

        if tpdon && (y & 1 == 0) {
            pair_typical = is_diff_pair_typical(high, low, y, low_stripe_end);
            let slntp = u8::from(!pair_typical);
            enc.encode_bit(&mut cx[CX_TPD], slntp);
        }

        let ly = (y >> 1).cast_signed();
        for x in 0..width {
            if tpdon
                && pair_typical
                && low_3x3_is_uniform_in_stripe(low, (x >> 1).cast_signed(), ly, low_stripe_end)
                    .is_some()
            {
                continue;
            }
            if let Some(dp) = dp_table
                && dp.predict_in_stripe(high, low, x, y, y_reset).is_some()
            {
                continue;
            }
            let ctx_id =
                context_differential_in_stripe(high, low, x, y, y_reset, low_stripe_end, *at);
            let bit = high.get_in_bounds(x, y);
            enc.encode_bit(&mut cx[ctx_id], bit);
        }
    }
}

fn is_diff_pair_typical(
    high: &BitPlane,
    low: &BitPlane,
    y_even: usize,
    low_stripe_end: isize,
) -> bool {
    let ly = (y_even >> 1).cast_signed();
    let lw = low.width as usize;
    let hw = high.width as usize;
    let hh = high.height as usize;

    for lx in 0..lw {
        if let Some(val) = low_3x3_is_uniform_in_stripe(low, lx.cast_signed(), ly, low_stripe_end) {
            let hx = lx * 2;
            for py in [y_even, y_even + 1] {
                if py >= hh {
                    continue;
                }
                for px in [hx, hx + 1] {
                    if px < hw && high.get_in_bounds(px, py) != val {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn emit_stripe_at_moves(at_moves: &[AtMoveEvent], enc: &mut QmEncoder) {
    for ev in at_moves {
        let y_bytes = ev.y_at.to_be_bytes();
        enc.push_raw_bytes(&[
            marker::ESC,
            marker::ATMOVE,
            y_bytes[0],
            y_bytes[1],
            y_bytes[2],
            y_bytes[3],
            ev.tx.cast_unsigned(),
            ev.ty,
        ]);
    }
}

fn apply_at_moves_for_line(
    dy: u32,
    move_idx: &mut usize,
    at_moves: &[AtMoveEvent],
    default_at: AtOffset,
    at: &mut AtOffset,
) {
    while *move_idx < at_moves.len() && at_moves[*move_idx].y_at <= dy {
        let ev = at_moves[*move_idx];
        *at = if ev.tx == 0 && ev.ty == 0 {
            default_at
        } else {
            AtOffset {
                tx: -ev.tx,
                ty: ev.ty,
            }
        };
        *move_idx += 1;
    }
}

fn write_comment(out: &mut Vec<u8>, comment: &[u8]) -> Result<()> {
    let len = u32::try_from(comment.len())
        .map_err(|_| JbigError::InvalidInput("comment length exceeds u32::MAX"))?;
    out.push(marker::ESC);
    out.push(marker::COMMENT);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(comment);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_t85_strip_with_limit_covers_success_and_overflow_paths() {
        // Sub-BIH limit rejects immediately before allocating any output.
        let zero_small = vec![0u8; 8 * 8 / 8];
        assert!(matches!(
            encode_t85_strip_with_limit(&zero_small, 8, 8, false, false, Some(10)),
            Err(JbigError::OutputLimitExceeded { limit: 10 })
        ));

        // Tiny limit >= BIH_SIZE hits limit during flush / SDNORM trailer.
        assert!(matches!(
            encode_t85_strip_with_limit(&zero_small, 8, 8, false, false, Some(22)),
            Err(JbigError::OutputLimitExceeded { limit: 22 })
        ));

        // Large noisy strip hits limit mid-stripe inside encode_base_stripe.
        let mut noisy = vec![0u8; (256 / 8) * 128];
        let mut s = 0x9E37_79B9_u32;
        for b in &mut noisy {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *b = u8::try_from((s >> 16) & 0xFF).unwrap();
        }
        let err = encode_t85_strip_with_limit(&noisy, 256, 128, false, false, Some(128));
        assert!(matches!(
            err,
            Err(JbigError::OutputLimitExceeded { limit: 128 })
        ));

        // Generous limit succeeds and matches unlimited encode_t85_strip.
        let unlim = encode_t85_strip(&zero_small, 8, 8, true, true).unwrap();
        let lim_ok =
            encode_t85_strip_with_limit(&zero_small, 8, 8, true, true, Some(unlim.len())).unwrap();
        assert_eq!(lim_ok, unlim);
    }
}
