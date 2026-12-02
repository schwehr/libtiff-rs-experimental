// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.82 JBIG1 decoder (multi-layer, multi-plane, T.85 single-layer, floating markers).

use core::ops::Range;

use crate::bih::{
    BIH_SIZE, Bih, DP_TABLE_SIZE, DecodeLimits, LoopAxis, axis_len, marker, resolve_indices,
};
use crate::error::{JbigError, Result};
use crate::qm::{Context, FastScdReader, QmDecoder};
use crate::template::{
    AtOffset, BitPlane, CX_TPB2, CX_TPB3, CX_TPD, DpTable, TemplateKind,
    context_differential_in_stripe, low_3x3_is_uniform_in_stripe,
};

/// Result of decoding an ITU-T T.82 BIE stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Parsed `BIH` with `yd` updated if `NEWLEN` occurred.
    pub bih: Bih,
    /// Decoded width in pixels at highest transmitted layer `bih.d`.
    pub width: u32,
    /// Decoded height in pixels at highest transmitted layer `bih.d`.
    pub height: u32,
    /// Decoded bit-planes (`bih.p` planes, each `width x height`, MSB-first per row).
    pub planes: Vec<BitPlane>,
    /// Extracted `COMMENT` payloads in stream order.
    pub comments: Vec<Vec<u8>>,
    /// Private deterministic prediction table if present in this BIE.
    pub dp_table: Option<DpTable>,
}

#[derive(Debug, Clone, Copy)]
struct ParsedAtMove {
    y_at: u32,
    offset: Option<AtOffset>,
}

#[derive(Debug, Clone)]
struct ParsedSde {
    scd: Range<usize>,
    at_moves: Vec<ParsedAtMove>,
    reset: bool,
}

/// Charge `bytes` against cumulative `alloc_used` / `limit`, rejecting before unbounded heap growth.
#[inline]
fn try_account_alloc(alloc_used: &mut usize, bytes: usize, limit: usize) -> Result<()> {
    let next = alloc_used.saturating_add(bytes);
    if next > limit {
        return Err(JbigError::AllocationLimitExceeded {
            requested: next,
            limit,
        });
    }
    *alloc_used = next;
    Ok(())
}

/// Decode a T.85 single-layer JBIG1 stream (used by TIFF `Compression = 34661`).
pub fn decode_t85_strip(src: &[u8], expected_width: u32, expected_height: u32) -> Result<Vec<u8>> {
    let defaults = DecodeLimits::default();
    Bih::validate_dimensions(expected_width, expected_height, 1, &defaults)?;
    let peek_bih = Bih::from_bytes(src, &defaults)?;
    if peek_bih.dl != 0 || peek_bih.d != 0 {
        return Err(JbigError::InvalidLayerRange {
            dl: peek_bih.dl,
            d: peek_bih.d,
        });
    }
    if peek_bih.p != 1
        || peek_bih.xd != expected_width
        || (!peek_bih.has_vlength() && peek_bih.yd != expected_height)
        || (peek_bih.has_vlength() && peek_bih.yd < expected_height)
    {
        return Err(JbigError::InvalidDimensions {
            xd: peek_bih.xd,
            yd: peek_bih.yd,
            l0: peek_bih.l0,
        });
    }

    let stride = (expected_width as usize).div_ceil(8);
    let expected_bytes = stride.saturating_mul(expected_height as usize);
    let total_pixels = u64::from(expected_width).saturating_mul(u64::from(expected_height));
    let strict_limits = DecodeLimits {
        max_width: expected_width,
        max_height: expected_height,
        max_total_pixels: total_pixels.min(defaults.max_total_pixels),
        max_planes: 1,
        max_layers: 0,
        max_alloc_bytes: expected_bytes
            .saturating_mul(2)
            .saturating_add(64 * 1024)
            .min(defaults.max_alloc_bytes),
    };

    let (_, _, pos) = parse_dp_table(src, &peek_bih, None)?;
    let img = decode_single_layer_streaming(
        src,
        pos,
        peek_bih,
        None,
        &strict_limits,
        Some(expected_height),
    )?;
    Ok(img
        .planes
        .into_iter()
        .next()
        .expect("single-plane decode")
        .data)
}

fn parse_dp_table(
    src: &[u8],
    bih: &Bih,
    prev_dp_table: Option<&DpTable>,
) -> Result<(Option<DpTable>, Option<DpTable>, usize)> {
    let mut pos = BIH_SIZE;
    let mut private_dp: Option<DpTable> = None;
    let dp_table: Option<DpTable> = if bih.has_dpon() {
        if bih.has_dppriv() {
            if bih.has_dplast() {
                if let Some(prev) = prev_dp_table {
                    if !prev.has_valid_sizes() {
                        return Err(JbigError::InvalidInput("invalid dp_table vector sizes"));
                    }
                    Some(prev.clone())
                } else if bih.d == 0 {
                    // Base-only streams have no differential layer consuming `DPTABLE`.
                    None
                } else {
                    return Err(JbigError::MissingPreviousDpTable);
                }
            } else {
                if src.len() - pos < DP_TABLE_SIZE {
                    return Err(JbigError::TruncatedInput {
                        expected: pos + DP_TABLE_SIZE,
                        actual: src.len(),
                    });
                }
                let arr: [u8; DP_TABLE_SIZE] = src[pos..pos + DP_TABLE_SIZE]
                    .try_into()
                    .expect("slice len checked");
                pos += DP_TABLE_SIZE;
                let tbl = DpTable::from_bytes(&arr);
                private_dp = Some(tbl.clone());
                Some(tbl)
            }
        } else {
            Some(DpTable::default_table())
        }
    } else {
        None
    };
    Ok((dp_table, private_dp, pos))
}

#[allow(clippy::cast_possible_truncation)]
fn decode_single_layer_streaming(
    src: &[u8],
    mut pos: usize,
    mut bih: Bih,
    private_dp: Option<DpTable>,
    limits: &DecodeLimits,
    expected_height: Option<u32>,
) -> Result<DecodedImage> {
    let plane_h = expected_height.unwrap_or(bih.yd);
    Bih::validate_dimensions(bih.xd, plane_h, 1, limits)?;
    let stride = (bih.xd as usize).div_ceil(8);
    let plane_bytes = stride.saturating_mul(plane_h as usize);
    let mut alloc_used: usize = 0;
    try_account_alloc(&mut alloc_used, plane_bytes, limits.max_alloc_bytes)?;

    let mut plane = BitPlane::new(bih.xd, plane_h);
    let mut cx = vec![Context::default(); 1024];
    let has_lrltwo = bih.has_lrltwo();
    let has_tpbon = bih.has_tpbon();
    let mut at = AtOffset::default_base(has_lrltwo);
    let mut prev_lntp = 1u8;
    let mut y_reset = 0usize;
    let mut comments = Vec::new();
    let mut dec = QmDecoder::new();
    let stripe_lines = bih.stripe_lines(0);
    let mut at_moves = Vec::new();

    let mut s = 0u64;
    loop {
        if s >= bih.num_stripes() {
            break;
        }
        let min_yd_now = if s == 0 {
            1
        } else {
            u32::try_from(
                s.saturating_sub(1)
                    .saturating_mul(stripe_lines)
                    .saturating_add(1),
            )
            .unwrap_or(u32::MAX)
        };
        pos = skip_inter_sde_markers(
            src,
            pos,
            &mut bih,
            min_yd_now,
            limits,
            &mut alloc_used,
            &mut comments,
            Some(s),
        )?;
        if s >= bih.num_stripes() {
            break;
        }

        let y_start_u64 = s.saturating_mul(stripe_lines);
        if let Some(exp_h) = expected_height
            && y_start_u64 >= u64::from(exp_h)
        {
            return Err(JbigError::InvalidDimensions {
                xd: bih.xd,
                yd: bih.yd,
                l0: bih.l0,
            });
        }
        let y_start = usize::try_from(y_start_u64).unwrap_or(usize::MAX);
        let min_yd_in_sde = u32::try_from(y_start_u64.saturating_add(1)).unwrap_or(u32::MAX);

        let (scd_range, reset, next_pos, transient_bytes) = read_one_sde_into(
            src,
            pos,
            0,
            &mut bih,
            min_yd_in_sde,
            limits,
            &mut alloc_used,
            &mut comments,
            &mut at_moves,
        )?;
        pos = next_pos;

        if let Some(exp_h) = expected_height
            && bih.has_vlength()
            && bih.yd > exp_h
            && y_start_u64.saturating_add(stripe_lines) >= u64::from(exp_h)
        {
            pos = skip_inter_sde_markers(
                src,
                pos,
                &mut bih,
                min_yd_in_sde,
                limits,
                &mut alloc_used,
                &mut comments,
                Some(s + 1),
            )?;
        }

        let h = bih.stripe_height(0, s) as usize;
        if let Some(exp_h) = expected_height
            && y_start.saturating_add(h) > exp_h as usize
        {
            return Err(JbigError::InvalidDimensions {
                xd: bih.xd,
                yd: bih.yd,
                l0: bih.l0,
            });
        }

        let scd_slice = &src[scd_range];
        let mut reader = FastScdReader::new(scd_slice);
        dec.init_fast(&mut reader);
        decode_base_stripe(
            &mut plane,
            y_start,
            h,
            y_reset,
            has_lrltwo,
            has_tpbon,
            &mut dec,
            &mut reader,
            &mut cx,
            &mut at,
            &mut prev_lntp,
            &at_moves,
        );
        if reader.remaining().iter().any(|&b| b != 0) {
            return Err(JbigError::TrailingData(reader.remaining().len()));
        }

        if reset {
            for c in &mut cx {
                c.reset();
            }
            at = AtOffset::default_base(has_lrltwo);
            prev_lntp = 1;
            y_reset = y_start + h;
        } else {
            y_reset = 0;
        }

        at_moves.clear();
        alloc_used = alloc_used.saturating_sub(transient_bytes);
        s += 1;
    }

    if let Some(exp_h) = expected_height
        && bih.yd != exp_h
    {
        return Err(JbigError::InvalidDimensions {
            xd: bih.xd,
            yd: bih.yd,
            l0: bih.l0,
        });
    }
    bih.validate_resolved(limits)?;
    plane.mask_padding_bits();

    Ok(DecodedImage {
        bih,
        width: bih.xd,
        height: bih.yd,
        planes: vec![plane],
        comments,
        dp_table: private_dp,
    })
}

/// Decode an ITU-T T.82 BIE byte stream using default `DoS` limits.
pub fn decode_bie(src: &[u8]) -> Result<DecodedImage> {
    decode_bie_with_options(src, &DecodeLimits::default(), None)
}

/// Decode an ITU-T T.82 BIE byte stream with custom `DoS` [`DecodeLimits`] and optional prior [`DpTable`].
#[allow(clippy::cast_possible_truncation)]
pub fn decode_bie_with_options(
    src: &[u8],
    limits: &DecodeLimits,
    prev_dp_table: Option<&DpTable>,
) -> Result<DecodedImage> {
    let mut bih = Bih::from_bytes(src, limits)?;
    let (dp_table, private_dp, mut pos) = parse_dp_table(src, &bih, prev_dp_table)?;

    if !bih.has_vlength() && bih.d == 0 && bih.p == 1 {
        return decode_single_layer_streaming(src, pos, bih, private_dp, limits, None);
    }

    let mut alloc_used: usize = 0;
    let mut comments = Vec::new();
    let num_planes = usize::from(bih.p);
    let min_d = usize::from(bih.dl);
    let max_d = usize::from(bih.d);
    let layer_seq: Vec<usize> = if bih.has_hitolo() {
        (min_d..=max_d).rev().collect()
    } else {
        (min_d..=max_d).collect()
    };
    let axes = bih.loop_order();

    // Charge outer SDE metadata table skeleton before filling stripe vectors.
    let skeleton_bytes = num_planes
        .saturating_mul(max_d + 1)
        .saturating_mul(core::mem::size_of::<Vec<ParsedSde>>());
    try_account_alloc(&mut alloc_used, skeleton_bytes, limits.max_alloc_bytes)?;

    let mut sdes: Vec<Vec<Vec<ParsedSde>>> = vec![vec![Vec::new(); max_d + 1]; num_planes];
    let mut max_started_stripe: Option<u64> = None;

    let min_yd_between_sdes = |bih: &Bih, highest_stripe: Option<u64>| -> u32 {
        let Some(s_max) = highest_stripe else {
            return 1;
        };
        let full_lines = bih.stripe_lines(bih.d);
        u32::try_from(s_max.saturating_mul(full_lines).saturating_add(1)).unwrap_or(u32::MAX)
    };

    let mut outer_idx = 0u64;
    'outer: loop {
        let num_stripes = bih.num_stripes();
        let c0 = axis_len(axes[0], num_planes, &layer_seq, num_stripes);
        if outer_idx >= c0 {
            break;
        }
        let mut mid_idx = 0u64;
        'mid: loop {
            let num_stripes = bih.num_stripes();
            let c1 = axis_len(axes[1], num_planes, &layer_seq, num_stripes);
            if mid_idx >= c1 {
                break;
            }
            let mut inner_idx = 0u64;
            loop {
                let num_stripes = bih.num_stripes();
                let c2 = axis_len(axes[2], num_planes, &layer_seq, num_stripes);
                if inner_idx >= c2 {
                    break;
                }
                let (p, d, s) = resolve_indices(axes, [outer_idx, mid_idx, inner_idx], &layer_seq);
                let stop_after_stripe = if axes[0] == LoopAxis::Stripe {
                    Some(outer_idx)
                } else if outer_idx + 1 == c0 && (axes[1] == LoopAxis::Stripe || mid_idx + 1 == c1)
                {
                    Some(s)
                } else {
                    None
                };
                let min_yd_now = min_yd_between_sdes(&bih, max_started_stripe);
                pos = skip_inter_sde_markers(
                    src,
                    pos,
                    &mut bih,
                    min_yd_now,
                    limits,
                    &mut alloc_used,
                    &mut comments,
                    stop_after_stripe,
                )?;
                let updated_stripes = bih.num_stripes();
                if outer_idx >= axis_len(axes[0], num_planes, &layer_seq, updated_stripes) {
                    break 'outer;
                }
                if mid_idx >= axis_len(axes[1], num_planes, &layer_seq, updated_stripes) {
                    break 'mid;
                }
                if inner_idx >= axis_len(axes[2], num_planes, &layer_seq, updated_stripes) {
                    break;
                }

                max_started_stripe = Some(max_started_stripe.map_or(s, |prev_s| prev_s.max(s)));
                let min_yd_in_sde = min_yd_between_sdes(&bih, max_started_stripe);
                let (parsed, next_pos) = read_one_sde(
                    src,
                    pos,
                    d as u8,
                    &mut bih,
                    min_yd_in_sde,
                    limits,
                    &mut alloc_used,
                    &mut comments,
                )?;
                pos = next_pos;

                try_account_alloc(
                    &mut alloc_used,
                    core::mem::size_of::<ParsedSde>(),
                    limits.max_alloc_bytes,
                )?;
                sdes[p][d].push(parsed);

                inner_idx += 1;
            }
            mid_idx += 1;
        }
        outer_idx += 1;
    }

    bih.validate_resolved(limits)?;

    // Check peak concurrent allocation: comments + buffered SDEs + finished planes + active (d-1, d).
    let mut finished_plane_bytes = 0usize;
    let per_layer_bytes = |layer: u8| -> Result<usize> {
        let lw = usize::try_from(bih.layer_width(layer)).unwrap_or(usize::MAX);
        let lh = usize::try_from(bih.layer_height(layer)).unwrap_or(usize::MAX);
        lw.div_ceil(8)
            .checked_mul(lh)
            .ok_or(JbigError::AllocationLimitExceeded {
                requested: usize::MAX,
                limit: limits.max_alloc_bytes,
            })
    };
    let final_plane_bytes = per_layer_bytes(bih.d)?;
    for p_idx in 0..num_planes {
        let mut prev_layer_bytes = 0usize;
        for d in min_d..=max_d {
            let curr_bytes = per_layer_bytes(d as u8)?;
            let needed = alloc_used
                .saturating_add(finished_plane_bytes)
                .saturating_add(prev_layer_bytes)
                .saturating_add(curr_bytes);
            if needed > limits.max_alloc_bytes {
                return Err(JbigError::AllocationLimitExceeded {
                    requested: needed,
                    limit: limits.max_alloc_bytes,
                });
            }
            prev_layer_bytes = curr_bytes;
        }
        let _ = p_idx;
        finished_plane_bytes = finished_plane_bytes.saturating_add(final_plane_bytes);
    }

    let final_stripes = usize::try_from(bih.num_stripes()).unwrap_or(usize::MAX);
    let mut out_planes = Vec::with_capacity(num_planes);
    let has_lrltwo = bih.has_lrltwo();
    let has_tpbon = bih.has_tpbon();
    let has_tpdon = bih.has_tpdon();

    for plane_sdes in &sdes {
        let mut prev_layer: Option<BitPlane> = None;
        for (d, layer_sdes) in plane_sdes.iter().enumerate().take(max_d + 1).skip(min_d) {
            let lw = bih.layer_width(d as u8);
            let lh = bih.layer_height(d as u8);
            let mut layer_plane = BitPlane::new(lw, lh);
            let ctx_count = if d == 0 { 1024 } else { 4096 };
            let mut cx = vec![Context::default(); ctx_count];
            let mut dec = QmDecoder::new();
            let mut at = if d == 0 {
                AtOffset::default_base(has_lrltwo)
            } else {
                AtOffset::default_diff()
            };
            let mut prev_lntp = 1u8;
            let mut y_reset = 0usize;
            let stripe_lines = bih.stripe_lines(d as u8) as usize;

            for (s, sde) in layer_sdes.iter().take(final_stripes).enumerate() {
                let y_start = s * stripe_lines;
                let h = bih.stripe_height(d as u8, s as u64) as usize;
                let mut reader = FastScdReader::new(&src[sde.scd.clone()]);
                dec.init_fast(&mut reader);

                if d == 0 {
                    decode_base_stripe(
                        &mut layer_plane,
                        y_start,
                        h,
                        y_reset,
                        has_lrltwo,
                        has_tpbon,
                        &mut dec,
                        &mut reader,
                        &mut cx,
                        &mut at,
                        &mut prev_lntp,
                        &sde.at_moves,
                    );
                } else {
                    let prev_ref = prev_layer.as_ref().ok_or(JbigError::InvalidLayerRange {
                        dl: bih.dl,
                        d: bih.d,
                    })?;
                    decode_diff_stripe(
                        &mut layer_plane,
                        prev_ref,
                        y_start,
                        h,
                        y_reset,
                        has_tpdon,
                        dp_table.as_ref(),
                        &mut dec,
                        &mut reader,
                        &mut cx,
                        &mut at,
                        &mut prev_lntp,
                        &sde.at_moves,
                    );
                }
                if reader.remaining().iter().any(|&b| b != 0) {
                    return Err(JbigError::TrailingData(reader.remaining().len()));
                }

                if sde.reset {
                    for c in &mut cx {
                        c.reset();
                    }
                    at = if d == 0 {
                        AtOffset::default_base(has_lrltwo)
                    } else {
                        AtOffset::default_diff()
                    };
                    prev_lntp = 1;
                    y_reset = y_start + h;
                } else {
                    y_reset = 0;
                }
            }
            layer_plane.mask_padding_bits();
            if d == max_d {
                drop(prev_layer.take());
                out_planes.push(layer_plane);
            } else {
                prev_layer = Some(layer_plane);
            }
        }
    }

    Ok(DecodedImage {
        bih,
        width: bih.xd,
        height: bih.yd,
        planes: out_planes,
        comments,
        dp_table: private_dp,
    })
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn decode_base_stripe(
    plane: &mut BitPlane,
    y_start: usize,
    height: usize,
    y_reset: usize,
    lrltwo: bool,
    tpbon: bool,
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
    at: &mut AtOffset,
    prev_lntp: &mut u8,
    at_moves: &[ParsedAtMove],
) {
    let cx = &mut cx[..1024];
    let width = plane.width as usize;
    let stride = plane.stride;
    let tpb_cx = if lrltwo { CX_TPB2 } else { CX_TPB3 };
    let default_at = AtOffset::default_base(lrltwo);
    let mut move_idx = 0;

    for dy in 0..height {
        let y = y_start + dy;
        apply_at_moves(dy as u32, &mut move_idx, at_moves, default_at, at);
        if tpbon {
            let slntp = dec.decode_bit_fast(src, &mut cx[tpb_cx]);
            let lntp = (!(slntp ^ *prev_lntp)) & 1;
            *prev_lntp = lntp;
            if lntp == 0 {
                if y == y_reset {
                    let start = y * stride;
                    plane.data[start..start + stride].fill(0);
                } else {
                    plane.copy_prev_row(y);
                }
                continue;
            }
        }

        let active_at = *at;
        let data_split = y * stride;
        let (prev_rows, cur_rows) = plane.data.split_at_mut(data_split);
        let out_row = &mut cur_rows[..stride];

        let row_m1 = if y > y_reset {
            Some(&prev_rows[(y - 1) * stride..y * stride])
        } else {
            None
        };
        let row_m2 = if !lrltwo && y >= y_reset + 2 {
            Some(&prev_rows[(y - 2) * stride..(y - 1) * stride])
        } else {
            None
        };

        if active_at == default_at {
            if lrltwo {
                decode_row_2line_default(width, row_m1, out_row, dec, src, cx);
            } else {
                decode_row_3line_default(width, row_m2, row_m1, out_row, dec, src, cx);
            }
        } else if active_at.ty == 0 && (-56..=-1).contains(&active_at.tx) {
            let lag = u32::from((-active_at.tx).cast_unsigned());
            if lrltwo {
                decode_row_2line_horiz(width, row_m1, out_row, lag, dec, src, cx);
            } else {
                decode_row_3line_horiz(width, row_m2, row_m1, out_row, lag, dec, src, cx);
            }
        } else {
            decode_row_general_at(
                width,
                plane.height as usize,
                y,
                y_reset,
                lrltwo,
                active_at,
                prev_rows,
                row_m2,
                row_m1,
                out_row,
                dec,
                src,
                cx,
            );
        }
    }
}

#[inline]
fn prev_row_byte(row: Option<&[u8]>, idx: usize) -> u32 {
    match row {
        Some(r) if idx < r.len() => u32::from(r[idx]),
        _ => 0,
    }
}

fn decode_row_3line_default(
    width: usize,
    row_m2: Option<&[u8]>,
    row_m1: Option<&[u8]>,
    out_row: &mut [u8],
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
) {
    let full_bytes = width >> 3;
    let tail_bits = width & 7;
    let mut r_m2 = (prev_row_byte(row_m2, 0) << 8) | prev_row_byte(row_m2, 1);
    let mut r_m1 = (prev_row_byte(row_m1, 0) << 8) | prev_row_byte(row_m1, 1);
    let mut r_cur = 0u32;

    for (byte_idx, slot) in out_row[..full_bytes].iter_mut().enumerate() {
        if (r_m2 & 0x0001_FF80) == 0
            && (r_m1 & 0x0003_FFC0) == 0
            && r_cur.trailing_zeros() >= 2
            && dec.try_decode_8_mps_zero_fast(cx[0])
        {
            *slot = 0;
            r_m2 = (r_m2 << 8) | prev_row_byte(row_m2, byte_idx + 2);
            r_m1 = (r_m1 << 8) | prev_row_byte(row_m1, byte_idx + 2);
            r_cur <<= 8;
            continue;
        }

        let mut out_byte = 0u8;
        for _ in 0..8 {
            let ctx_id =
                (((r_m2 >> 7) & 0x0380) | ((r_m1 >> 11) & 0x007C) | (r_cur & 0x0003)) as usize;
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
        }
        *slot = out_byte;
        r_m2 |= prev_row_byte(row_m2, byte_idx + 2);
        r_m1 |= prev_row_byte(row_m1, byte_idx + 2);
    }

    if tail_bits > 0 {
        let mut out_byte = 0u8;
        for _ in 0..tail_bits {
            let ctx_id =
                (((r_m2 >> 7) & 0x0380) | ((r_m1 >> 11) & 0x007C) | (r_cur & 0x0003)) as usize;
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
        }
        out_row[full_bytes] = out_byte << (8 - tail_bits);
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn decode_row_3line_horiz(
    width: usize,
    row_m2: Option<&[u8]>,
    row_m1: Option<&[u8]>,
    out_row: &mut [u8],
    lag: u32,
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
) {
    let stride = out_row.len();
    let mut r_m2 = (prev_row_byte(row_m2, 0) << 8) | prev_row_byte(row_m2, 1);
    let mut r_m1 = (prev_row_byte(row_m1, 0) << 8) | prev_row_byte(row_m1, 1);
    let mut r_cur = 0u64;
    let lag_m1 = lag - 1;
    let lag_mask = u64::MAX >> (64 - lag.max(2));

    for (byte_idx, slot) in out_row.iter_mut().enumerate() {
        let rem_w = width - byte_idx * 8;
        if rem_w >= 8
            && (r_m2 & 0x0001_FF80) == 0
            && (r_m1 & 0x0003_FF80) == 0
            && (r_cur & lag_mask) == 0
            && dec.try_decode_8_mps_zero_fast(cx[0])
        {
            *slot = 0;
            r_m2 = (r_m2 << 8) | prev_row_byte(row_m2, byte_idx + 2);
            r_m1 = (r_m1 << 8) | prev_row_byte(row_m1, byte_idx + 2);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut out_byte = 0u8;
        for _ in 0..n_bits {
            let at_bit = (((r_cur >> lag_m1) & 1) as u32) << 2;
            let ctx_id = (((r_m2 >> 7) & 0x0380)
                | ((r_m1 >> 11) & 0x0078)
                | at_bit
                | ((r_cur as u32) & 0x0003)) as usize;
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u64::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
        }
        *slot = out_byte << (8 - n_bits);
        if byte_idx + 2 < stride {
            r_m2 |= prev_row_byte(row_m2, byte_idx + 2);
            r_m1 |= prev_row_byte(row_m1, byte_idx + 2);
        }
    }
}

fn decode_row_2line_default(
    width: usize,
    row_m1: Option<&[u8]>,
    out_row: &mut [u8],
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
) {
    let stride = out_row.len();
    let mut r_m1 = (prev_row_byte(row_m1, 0) << 8) | prev_row_byte(row_m1, 1);
    let mut r_cur = 0u32;

    for (byte_idx, slot) in out_row.iter_mut().enumerate() {
        let rem_w = width - byte_idx * 8;
        if rem_w >= 8
            && (r_m1 & 0x0007_FFC0) == 0
            && r_cur.trailing_zeros() >= 4
            && dec.try_decode_8_mps_zero_fast(cx[0])
        {
            *slot = 0;
            r_m1 = (r_m1 << 8) | prev_row_byte(row_m1, byte_idx + 2);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut out_byte = 0u8;
        for _ in 0..n_bits {
            let ctx_id = (((r_m1 >> 9) & 0x03F0) | (r_cur & 0x000F)) as usize;
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m1 <<= 1;
        }
        *slot = out_byte << (8 - n_bits);
        if byte_idx + 2 < stride {
            r_m1 |= prev_row_byte(row_m1, byte_idx + 2);
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn decode_row_2line_horiz(
    width: usize,
    row_m1: Option<&[u8]>,
    out_row: &mut [u8],
    lag: u32,
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
) {
    let stride = out_row.len();
    let mut r_m1 = (prev_row_byte(row_m1, 0) << 8) | prev_row_byte(row_m1, 1);
    let mut r_cur = 0u64;
    let lag_m1 = lag - 1;
    let lag_mask = u64::MAX >> (64 - lag.max(4));

    for (byte_idx, slot) in out_row.iter_mut().enumerate() {
        let rem_w = width - byte_idx * 8;
        if rem_w >= 8
            && (r_m1 & 0x0007_FF80) == 0
            && (r_cur & lag_mask) == 0
            && dec.try_decode_8_mps_zero_fast(cx[0])
        {
            *slot = 0;
            r_m1 = (r_m1 << 8) | prev_row_byte(row_m1, byte_idx + 2);
            r_cur <<= 8;
            continue;
        }

        let n_bits = rem_w.min(8);
        let mut out_byte = 0u8;
        for _ in 0..n_bits {
            let at_bit = (((r_cur >> lag_m1) & 1) as u32) << 4;
            let ctx_id = (((r_m1 >> 9) & 0x03E0) | at_bit | ((r_cur as u32) & 0x000F)) as usize;
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u64::from(bit);
            r_m1 <<= 1;
        }
        *slot = out_byte << (8 - n_bits);
        if byte_idx + 2 < stride {
            r_m1 |= prev_row_byte(row_m1, byte_idx + 2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_row_general_at(
    width: usize,
    height: usize,
    y: usize,
    y_reset: usize,
    lrltwo: bool,
    at: AtOffset,
    prev_rows: &[u8],
    row_m2: Option<&[u8]>,
    row_m1: Option<&[u8]>,
    out_row: &mut [u8],
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
) {
    let stride = out_row.len();
    let at_y = y.cast_signed() - isize::from(at.ty);
    let at_row: Option<&[u8]> =
        if at.ty > 0 && at_y >= y_reset.cast_signed() && (at_y.cast_unsigned()) < height {
            let uay = at_y.cast_unsigned();
            Some(&prev_rows[uay * stride..(uay + 1) * stride])
        } else {
            None
        };

    let mut r_m2 = (prev_row_byte(row_m2, 0) << 8) | prev_row_byte(row_m2, 1);
    let mut r_m1 = (prev_row_byte(row_m1, 0) << 8) | prev_row_byte(row_m1, 1);
    let mut r_cur = 0u32;

    for byte_idx in 0..stride {
        let n_bits = (width - byte_idx * 8).min(8);
        let mut out_byte = 0u8;
        for k in 0..n_bits {
            let x = byte_idx * 8 + k;
            let ax = x.cast_signed() + isize::from(at.tx);
            let at_bit = if at.ty == 0 {
                let lag = usize::from((-at.tx).cast_unsigned());
                if x >= lag {
                    let ux = x - lag;
                    u32::from((out_row[ux >> 3] >> (7 - (ux & 7))) & 1)
                } else {
                    0
                }
            } else {
                match at_row {
                    Some(ar) if ax >= 0 && (ax.cast_unsigned()) < width => {
                        let uax = ax.cast_unsigned();
                        u32::from((ar[uax >> 3] >> (7 - (uax & 7))) & 1)
                    }
                    _ => 0,
                }
            };

            let ctx_id = if lrltwo {
                (((r_m1 >> 9) & 0x03E0) | (at_bit << 4) | (r_cur & 0x000F)) as usize
            } else {
                (((r_m2 >> 7) & 0x0380)
                    | ((r_m1 >> 11) & 0x0078)
                    | (at_bit << 2)
                    | (r_cur & 0x0003)) as usize
            };
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id & 0x3FF]);
            out_byte = (out_byte << 1) | bit;
            r_cur = (r_cur << 1) | u32::from(bit);
            r_m2 <<= 1;
            r_m1 <<= 1;
        }
        out_row[byte_idx] = out_byte << (8 - n_bits);
        if byte_idx + 2 < stride {
            r_m2 |= prev_row_byte(row_m2, byte_idx + 2);
            r_m1 |= prev_row_byte(row_m1, byte_idx + 2);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn decode_diff_stripe(
    high: &mut BitPlane,
    low: &BitPlane,
    y_start: usize,
    height: usize,
    y_reset: usize,
    tpdon: bool,
    dp_table: Option<&DpTable>,
    dec: &mut QmDecoder,
    src: &mut FastScdReader<'_>,
    cx: &mut [Context],
    at: &mut AtOffset,
    _prev_lntp: &mut u8,
    at_moves: &[ParsedAtMove],
) {
    let width = high.width as usize;
    let default_at = AtOffset::default_diff();
    let low_stripe_end = (y_start + height).div_ceil(2).cast_signed();
    let mut move_idx = 0;
    let mut pair_typical = false;

    for dy in 0..height {
        let y = y_start + dy;
        apply_at_moves(dy as u32, &mut move_idx, at_moves, default_at, at);

        if tpdon && (y & 1 == 0) {
            let slntp = dec.decode_bit_fast(src, &mut cx[CX_TPD]);
            pair_typical = slntp == 0;
        }

        let ly = (y >> 1).cast_signed();
        for x in 0..width {
            if tpdon
                && pair_typical
                && let Some(val) =
                    low_3x3_is_uniform_in_stripe(low, (x >> 1).cast_signed(), ly, low_stripe_end)
            {
                if val != 0 {
                    high.set(x, y, 1);
                }
                continue;
            }
            if let Some(dp) = dp_table
                && let Some(pred) = dp.predict_in_stripe(high, low, x, y, y_reset)
            {
                if pred != 0 {
                    high.set(x, y, 1);
                }
                continue;
            }
            let ctx_id =
                context_differential_in_stripe(high, low, x, y, y_reset, low_stripe_end, *at);
            let bit = dec.decode_bit_fast(src, &mut cx[ctx_id]);
            if bit != 0 {
                high.set(x, y, 1);
            }
        }
    }
}

fn apply_at_moves(
    dy: u32,
    move_idx: &mut usize,
    at_moves: &[ParsedAtMove],
    default_at: AtOffset,
    at: &mut AtOffset,
) {
    while *move_idx < at_moves.len() && at_moves[*move_idx].y_at <= dy {
        *at = at_moves[*move_idx].offset.unwrap_or(default_at);
        *move_idx += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn skip_inter_sde_markers(
    src: &[u8],
    mut pos: usize,
    bih: &mut Bih,
    min_yd: u32,
    limits: &DecodeLimits,
    alloc_used: &mut usize,
    comments: &mut Vec<Vec<u8>>,
    stop_after_stripe: Option<u64>,
) -> Result<usize> {
    while pos + 1 < src.len() && src[pos] == marker::ESC {
        match src[pos + 1] {
            marker::ABORT => return Err(JbigError::Aborted),
            marker::NEWLEN => {
                pos = handle_newlen(src, pos + 2, bih, min_yd)?;
                if stop_after_stripe.is_some_and(|st| st >= bih.num_stripes()) {
                    break;
                }
            }
            marker::COMMENT => {
                pos = handle_comment(src, pos + 2, limits, alloc_used, comments)?;
            }
            _ => break,
        }
    }
    Ok(pos)
}

#[allow(clippy::too_many_arguments)]
fn read_one_sde(
    src: &[u8],
    pos: usize,
    layer: u8,
    bih: &mut Bih,
    min_yd: u32,
    limits: &DecodeLimits,
    alloc_used: &mut usize,
    comments: &mut Vec<Vec<u8>>,
) -> Result<(ParsedSde, usize)> {
    let mut at_moves = Vec::new();
    let (scd, reset, next_pos, _) = read_one_sde_into(
        src,
        pos,
        layer,
        bih,
        min_yd,
        limits,
        alloc_used,
        comments,
        &mut at_moves,
    )?;
    Ok((
        ParsedSde {
            scd,
            at_moves,
            reset,
        },
        next_pos,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_sde(
    scd_range: Range<usize>,
    reset: bool,
    end_pos: usize,
    mut transient_bytes: usize,
    at_moves: &mut [ParsedAtMove],
    limits: &DecodeLimits,
    alloc_used: &mut usize,
) -> Result<(Range<usize>, bool, usize, usize)> {
    if !at_moves.is_sorted_by_key(|m: &ParsedAtMove| m.y_at) {
        let sort_scratch =
            (at_moves.len() / 2).saturating_mul(core::mem::size_of::<ParsedAtMove>());
        try_account_alloc(alloc_used, sort_scratch, limits.max_alloc_bytes)?;
        transient_bytes = transient_bytes.saturating_add(sort_scratch);
        at_moves.sort_by_key(|m: &ParsedAtMove| m.y_at);
    }
    Ok((scd_range, reset, end_pos, transient_bytes))
}

#[allow(clippy::too_many_arguments)]
fn read_post_pscd_markers(
    src: &[u8],
    mut pos: usize,
    first_marker: u8,
    bih: &mut Bih,
    min_yd: u32,
    limits: &DecodeLimits,
    alloc_used: &mut usize,
    comments: &mut Vec<Vec<u8>>,
) -> Result<(bool, usize)> {
    while pos < src.len() {
        if src[pos] != marker::ESC {
            return Err(JbigError::UnexpectedMarker {
                marker: first_marker,
                context: "PSCD resumed after floating marker",
            });
        }
        if pos + 1 >= src.len() {
            return Err(JbigError::TruncatedInput {
                expected: pos + 2,
                actual: src.len(),
            });
        }
        let code = src[pos + 1];
        pos += 2;
        match code {
            marker::STUFF => {
                return Err(JbigError::UnexpectedMarker {
                    marker: first_marker,
                    context: "PSCD resumed after floating marker",
                });
            }
            marker::SDNORM | marker::SDRST => return Ok((code == marker::SDRST, pos)),
            marker::ABORT => return Err(JbigError::Aborted),
            marker::NEWLEN => pos = handle_newlen(src, pos, bih, min_yd)?,
            marker::ATMOVE => {
                return Err(JbigError::UnexpectedMarker {
                    marker: marker::ATMOVE,
                    context: "ATMOVE inside or after PSCD",
                });
            }
            marker::COMMENT => pos = handle_comment(src, pos, limits, alloc_used, comments)?,
            other => return Err(JbigError::InvalidMarker(other)),
        }
    }
    Err(JbigError::MissingStripeTerminator)
}

#[allow(clippy::too_many_arguments)]
fn read_one_sde_into(
    src: &[u8],
    mut pos: usize,
    layer: u8,
    bih: &mut Bih,
    min_yd: u32,
    limits: &DecodeLimits,
    alloc_used: &mut usize,
    comments: &mut Vec<Vec<u8>>,
    at_moves: &mut Vec<ParsedAtMove>,
) -> Result<(Range<usize>, bool, usize, usize)> {
    let mut chunk_start = pos;
    let mut transient_bytes = 0usize;
    let stripe_lines = bih.stripe_lines(layer);
    let template = TemplateKind::for_layer(layer, bih.has_lrltwo());

    while let Some(rel) = src[pos..].iter().position(|&b| b == marker::ESC) {
        let marker_pos = pos + rel;
        if marker_pos + 1 >= src.len() {
            return Err(JbigError::TruncatedInput {
                expected: marker_pos + 2,
                actual: src.len(),
            });
        }
        let code = src[marker_pos + 1];
        pos = marker_pos + 2;
        match code {
            marker::STUFF => {}
            marker::SDNORM | marker::SDRST => {
                return finish_sde(
                    chunk_start..marker_pos,
                    code == marker::SDRST,
                    pos,
                    transient_bytes,
                    at_moves,
                    limits,
                    alloc_used,
                );
            }
            marker::ABORT => return Err(JbigError::Aborted),
            marker::NEWLEN | marker::COMMENT => {
                let pscd_started = marker_pos > chunk_start;
                if code == marker::NEWLEN {
                    pos = handle_newlen(src, pos, bih, min_yd)?;
                } else {
                    pos = handle_comment(src, pos, limits, alloc_used, comments)?;
                }
                if pscd_started {
                    let (reset, end_pos) = read_post_pscd_markers(
                        src, pos, code, bih, min_yd, limits, alloc_used, comments,
                    )?;
                    return finish_sde(
                        chunk_start..marker_pos,
                        reset,
                        end_pos,
                        transient_bytes,
                        at_moves,
                        limits,
                        alloc_used,
                    );
                }
                chunk_start = pos;
            }
            marker::ATMOVE => {
                if marker_pos > chunk_start {
                    return Err(JbigError::UnexpectedMarker {
                        marker: marker::ATMOVE,
                        context: "ATMOVE inside or after PSCD",
                    });
                }
                if pos + 6 > src.len() {
                    return Err(JbigError::TruncatedInput {
                        expected: pos + 6,
                        actual: src.len(),
                    });
                }
                let y_at = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                let tx = src[pos + 4].cast_signed();
                let ty = src[pos + 5];
                pos += 6;
                AtOffset::from_atmove(
                    y_at,
                    tx,
                    ty,
                    bih.mx,
                    bih.my,
                    stripe_lines,
                    template,
                    AtOffset::default(),
                )?;
                let offset = if tx == 0 && ty == 0 {
                    None
                } else {
                    Some(AtOffset { tx: -tx, ty })
                };
                try_account_alloc(
                    alloc_used,
                    core::mem::size_of::<ParsedAtMove>(),
                    limits.max_alloc_bytes,
                )?;
                transient_bytes =
                    transient_bytes.saturating_add(core::mem::size_of::<ParsedAtMove>());
                at_moves.push(ParsedAtMove { y_at, offset });
                chunk_start = pos;
            }
            other => return Err(JbigError::InvalidMarker(other)),
        }
    }

    Err(JbigError::MissingStripeTerminator)
}

fn handle_newlen(src: &[u8], pos: usize, bih: &mut Bih, min_yd: u32) -> Result<usize> {
    if pos + 4 > src.len() {
        return Err(JbigError::TruncatedInput {
            expected: pos + 4,
            actual: src.len(),
        });
    }
    let new_yd = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
    if !bih.has_vlength() || new_yd == 0 || new_yd > bih.yd || new_yd < min_yd {
        return Err(JbigError::InvalidNewlen {
            new_yd,
            current_yd: bih.yd,
            min_yd,
        });
    }
    bih.yd = new_yd;
    Ok(pos + 4)
}

fn handle_comment(
    src: &[u8],
    pos: usize,
    limits: &DecodeLimits,
    alloc_used: &mut usize,
    comments: &mut Vec<Vec<u8>>,
) -> Result<usize> {
    if pos + 4 > src.len() {
        return Err(JbigError::TruncatedInput {
            expected: pos + 4,
            actual: src.len(),
        });
    }
    let len = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
    let body_start = pos + 4;
    let cost = len.saturating_add(core::mem::size_of::<Vec<u8>>());
    try_account_alloc(alloc_used, cost, limits.max_alloc_bytes)?;
    let rem = src.len() - body_start;
    if len > rem {
        return Err(JbigError::TruncatedInput {
            expected: body_start.saturating_add(len),
            actual: src.len(),
        });
    }
    let end = body_start + len;
    comments.push(src[body_start..end].to_vec());
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bih::options;

    #[test]
    fn streaming_enforces_max_total_pixels_before_bitplane_alloc() {
        let bih = Bih::t85(32768, 32768, 32768, options::VLENGTH);
        let mut src = bih.to_bytes().to_vec();
        src.extend_from_slice(&[marker::ESC, marker::SDNORM]);
        let limits = DecodeLimits::default();
        assert!(matches!(
            decode_single_layer_streaming(&src, BIH_SIZE, bih, None, &limits, Some(32768)),
            Err(JbigError::AllocationLimitExceeded { .. })
        ));
    }
}
