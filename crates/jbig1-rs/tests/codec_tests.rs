// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive unit & conformance tests for ITU-T T.82 JBIG1 codec (`jbig1-rs`).

use jbig1_rs::template::{
    CX_TPB2, CX_TPB3, CX_TPD, context_2line, context_3line, context_differential,
    low_3x3_is_uniform, reduce_pixel_formula,
};
use jbig1_rs::{
    AtMoveEvent, AtOffset, BIH_SIZE, Bih, ByteSource, Context, DP_TABLE_SIZE, DecodeLimits,
    DpTable, EncodeConfig, JbigError, LoopAxis, MAX_MX, MAX_MY, QmDecoder, QmEncoder,
    SliceByteSource, TABLE24, decode_bie, decode_bie_with_options, decode_t85_strip, encode_bie,
    encode_t85_strip, marker, options, order, reduce_resolution,
};

fn lcg_plane(width: u32, height: u32, seed: u64, threshold: u8) -> jbig1_rs::BitPlane {
    let mut plane = jbig1_rs::BitPlane::new(width, height);
    let mut state = seed;
    for y in 0..height as usize {
        for x in 0..width as usize {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if ((state >> 56) as u8) < threshold {
                plane.set(x, y, 1);
            }
        }
    }
    plane
}

#[test]
fn qm_table24_all_113_states_mps_and_lps_transitions() {
    assert_eq!(TABLE24.len(), 113);

    // Explicitly step every state 0..=112 through both MPS (bit == mps) and LPS (bit != mps)
    // across multiple `a` / `c` regimes (including conditional exchange and renorm), and round-trip.
    for st in 0u8..113 {
        for mps in [0u8, 1] {
            for symbol in [mps, mps ^ 1] {
                for pre_fill in 0u8..6 {
                    let mut enc = QmEncoder::new();
                    let mut c_pre = Context::default();
                    for i in 0..pre_fill {
                        enc.encode_bit(&mut c_pre, i & 1);
                    }
                    let mut target = Context { st, mps };
                    let expected_entry = TABLE24[usize::from(st)];
                    enc.encode_bit(&mut target, symbol);
                    // Emit trailing biased symbols to trigger all renorms/flush carry variations.
                    for i in 0..16u8 {
                        enc.encode_bit(&mut c_pre, (i.wrapping_add(pre_fill)) & 1);
                    }
                    enc.flush();

                    let bytes = enc.into_bytes();
                    let mut src = SliceByteSource::new(&bytes);
                    let mut dec = QmDecoder::default();
                    dec.init(&mut src).unwrap();
                    let mut dc_pre = Context::default();
                    for i in 0..pre_fill {
                        assert_eq!(dec.decode_bit(&mut src, &mut dc_pre).unwrap(), i & 1);
                    }
                    let mut d_target = Context { st, mps };
                    let decoded = dec.decode_bit(&mut src, &mut d_target).unwrap();
                    assert_eq!(
                        decoded, symbol,
                        "state={st} mps={mps} sym={symbol} pre={pre_fill}"
                    );
                    assert_eq!(d_target, target);
                    if symbol != mps && expected_entry.switch {
                        assert_eq!(target.mps, mps ^ 1);
                    }
                    for i in 0..16u8 {
                        assert_eq!(
                            dec.decode_bit(&mut src, &mut dc_pre).unwrap(),
                            (i.wrapping_add(pre_fill)) & 1
                        );
                    }
                }
            }
        }
    }
}

struct FailingSource {
    data: Vec<u8>,
    pos: usize,
    fail_at: usize,
}

impl ByteSource for FailingSource {
    fn next_byte(&mut self) -> jbig1_rs::Result<u8> {
        if self.pos == self.fail_at {
            return Err(JbigError::Aborted);
        }
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        Ok(b)
    }
}

#[test]
fn qm_coder_stuffing_carry_overflow_flush_and_cond_exchange() {
    // Exercise `temp == 0xFF` stacking (`sc > 0`), carry (`temp > 0xFF` emitting `0x00`),
    // non-carry `0xFF 0x00` stuffing, flush carry (`0x0800_0000`), flush non-carry `sc` stuffing,
    // conditional exchange branches (`a < lsz` on MPS and `a < lsz` on LPS), and `SliceByteSource`.
    let mut all_states_hit = [false; 113];
    let mut enc = QmEncoder::default();

    for trial in 0u64..120 {
        enc.clear();
        let mut ctxs = [Context::default(); 8];
        let mut bits = Vec::with_capacity(600);
        let mut s = trial.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        for i in 0..600 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Force periodic high-0xFF biased patterns + 50/50 noise so every QM branch triggers.
            let bit = if trial < 20 {
                0
            } else if trial < 40 {
                1
            } else if trial < 60 {
                u8::from((i % 2) == 0)
            } else {
                ((s >> 63) & 1) as u8
            };
            let cx_idx = i % 8;
            all_states_hit[usize::from(ctxs[cx_idx].st)] = true;
            enc.encode_bit(&mut ctxs[cx_idx], bit);
            bits.push((cx_idx, bit));
        }
        enc.flush();
        let raw_start = enc.as_bytes().len();
        enc.push_raw_bytes(&[marker::ESC, marker::SDNORM]);
        let stream = &enc.as_bytes()[raw_start.saturating_sub(raw_start)..];
        let coded = &stream[..stream.len() - 2];

        let mut src = SliceByteSource::new(coded);
        let mut dec = QmDecoder::new();
        dec.init(&mut src).unwrap();
        let mut d_ctxs = [Context::default(); 8];
        for &(cx_idx, want) in &bits {
            let got = dec.decode_bit(&mut src, &mut d_ctxs[cx_idx]).unwrap();
            assert_eq!(got, want, "trial={trial} mismatch");
        }
        // Exhaust SliceByteSource past end -> returns 0.
        for _ in 0..4 {
            assert_eq!(src.next_byte().unwrap(), 0);
        }
        enc = QmEncoder::new();
    }

    // Also drive biased LCG runs across many lengths so `flush` carry (`c & 0x0800_0000`)
    // occurs both with and without stacked `0xFF` (`sc > 0`), plus `b2 == 0` and `has_buffer == false`.
    for seed in 1u64..800 {
        let mut e = QmEncoder::new();
        let mut cx = Context {
            st: (seed % 113) as u8,
            mps: 0,
        };
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let len = 8 + (seed % 96) as usize;
        let mut expected = Vec::with_capacity(len);
        for k in 0..len {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Bias towards LPS (`1`) early and `0xFF`-producing states to trigger flush carries & sc stacks.
            let bit = if seed < 300 {
                u8::from(k % 3 != 0)
            } else {
                u8::from((s >> 60) > 10)
            };
            e.encode_bit(&mut cx, bit);
            expected.push(bit);
        }
        e.flush();
        let bytes = e.into_bytes();
        let mut src = SliceByteSource::new(&bytes);
        let mut d = QmDecoder::new();
        d.init(&mut src).unwrap();
        let mut dcx = Context {
            st: (seed % 113) as u8,
            mps: 0,
        };
        for want in expected {
            assert_eq!(d.decode_bit(&mut src, &mut dcx).unwrap(), want);
        }
    }

    let hit_count = all_states_hit.iter().filter(|&&v| v).count();
    assert!(
        hit_count > 30,
        "expected broad state exploration, got {hit_count}"
    );

    // Exercise ByteSource error propagation across QmDecoder::init and all 4 renormd paths!
    for fail_at in [0usize, 1] {
        let mut fs = FailingSource {
            data: vec![0x11, 0x22],
            pos: 0,
            fail_at,
        };
        let mut d = QmDecoder::new();
        assert!(matches!(d.init(&mut fs), Err(JbigError::Aborted)));
    }
    // Probe decode_bit error paths during renormd across all 4 `(chigh < a, a < lsz)` combos
    for &(st, mps, sym, pre) in &[
        (36u8, 0u8, 0u8, 1u8), // normal MPS renorm (lsz <= a < 0x8000)
        (110, 0, 0, 0),        // cond-exchange MPS (chigh >= a, a < lsz)
        (0, 0, 1, 0),          // normal LPS (chigh >= a, a >= lsz)
        (110, 0, 1, 0),        // cond-exchange LPS (chigh < a, a < lsz)
    ] {
        let mut e = QmEncoder::new();
        let mut cp = Context::default();
        for _ in 0..pre {
            e.encode_bit(&mut cp, 0);
        }
        let mut c = Context { st, mps };
        e.encode_bit(&mut c, sym);
        e.flush();
        let bytes = e.into_bytes();
        // Force failure right after the initial 2 bytes read by init() (fail_at = 2 or 3)
        for fail_at in 2..=4usize {
            let mut fs = FailingSource {
                data: bytes.clone(),
                pos: 0,
                fail_at,
            };
            let mut d = QmDecoder::new();
            d.init(&mut fs).unwrap();
            let mut dcp = Context::default();
            for _ in 0..pre {
                let _ = d.decode_bit(&mut fs, &mut dcp);
            }
            let mut dc = Context { st, mps };
            let _ = d.decode_bit(&mut fs, &mut dc);
        }
    }

    // Direct flush when completely empty (`has_buffer == false`, `b1 == 0 && b2 == 0`).
    let mut empty_enc = QmEncoder::new();
    empty_enc.flush();
    assert!(empty_enc.as_bytes().is_empty());
}

#[test]
fn bih_validation_geometry_and_orderings() {
    let limits = DecodeLimits::default();

    let t85_auto = Bih::t85(17, 9, 0, options::TPBON);
    assert_eq!(t85_auto.l0, 9);
    assert_eq!(t85_auto.to_bytes().len(), BIH_SIZE);
    let parsed = Bih::from_bytes(&t85_auto.to_bytes(), &limits).unwrap();
    assert_eq!(parsed, t85_auto);
    assert_eq!(parsed.num_stripes(), 1);
    assert_eq!(parsed.stripe_height(0, 0), 9);
    assert_eq!(parsed.stripe_height(0, 1), 0);
    assert_eq!(Bih { xd: 0, ..t85_auto }.layer_width(0), 0);
    assert_eq!(Bih { d: 40, ..t85_auto }.layer_width(0), 1);
    assert_eq!(t85_auto.stripe_lines(64), u64::MAX);

    // Every error condition in Bih::from_bytes / validate:
    assert!(matches!(
        Bih::from_bytes(&[0u8; 10], &limits),
        Err(JbigError::TruncatedInput {
            expected: 20,
            actual: 10
        })
    ));
    let mut bad_20 = t85_auto.to_bytes();
    bad_20[3] = 7;
    assert!(matches!(
        Bih::from_bytes(&bad_20, &limits),
        Err(JbigError::InvalidReservedByte(7))
    ));
    let mut bad = t85_auto;
    bad.dl = 2;
    bad.d = 1;
    assert!(matches!(
        bad.validate(&limits),
        Err(JbigError::InvalidLayerRange { dl: 2, d: 1 })
    ));

    bad = t85_auto;
    bad.d = limits.max_layers + 1;
    assert!(matches!(
        bad.validate(&limits),
        Err(JbigError::InvalidLayerRange { .. })
    ));

    for p in [0u8, limits.max_planes.saturating_add(0)] {
        let mut bp = t85_auto;
        bp.p = p;
        let low_lim = DecodeLimits {
            max_planes: 4,
            ..limits
        };
        if p == 0 || p > 4 {
            assert!(matches!(
                bp.validate(&low_lim),
                Err(JbigError::InvalidPlanes(_))
            ));
        }
    }

    bad = t85_auto;
    bad.reserved = 1;
    assert!(matches!(
        bad.validate(&limits),
        Err(JbigError::InvalidReservedByte(1))
    ));

    for (xd, yd, l0) in [(0, 8, 8), (8, 0, 8), (8, 8, 0)] {
        bad = t85_auto;
        bad.xd = xd;
        bad.yd = yd;
        bad.l0 = l0;
        assert!(matches!(
            bad.validate(&limits),
            Err(JbigError::InvalidDimensions { .. })
        ));
    }

    bad = t85_auto;
    bad.mx = MAX_MX + 1;
    assert!(matches!(
        bad.validate(&limits),
        Err(JbigError::InvalidAtBounds { mx: 128, my: 0 })
    ));
    assert_eq!(MAX_MY, 255);

    for invalid_ord in [0x10u8, 0x01, 0x07, order::SMID] {
        bad = t85_auto;
        bad.order = invalid_ord;
        assert!(matches!(
            bad.validate(&limits),
            Err(JbigError::InvalidOrder(_))
        ));
    }

    bad = t85_auto;
    bad.options = 0x80;
    assert!(matches!(
        bad.validate(&limits),
        Err(JbigError::InvalidOptions(0x80))
    ));

    // DoS bounds: max_width, max_height, max_total_pixels, max_alloc_bytes
    let tight = DecodeLimits {
        max_width: 100,
        max_height: 100,
        max_total_pixels: 500,
        max_alloc_bytes: 50,
        max_planes: 8,
        max_layers: 10,
    };
    let mut big = t85_auto;
    big.xd = 101;
    assert!(matches!(
        big.validate(&tight),
        Err(JbigError::DimensionLimitExceeded { .. })
    ));
    big = t85_auto;
    big.xd = 50;
    big.yd = 101;
    assert!(matches!(
        big.validate(&tight),
        Err(JbigError::DimensionLimitExceeded { .. })
    ));
    big = t85_auto;
    big.xd = 25;
    big.yd = 25; // 625 > 500
    assert!(matches!(
        big.validate(&tight),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));
    big = t85_auto;
    big.xd = 24;
    big.yd = 20; // 480 <= 500, 3*20=60 bytes > 50
    assert!(matches!(
        big.validate(&tight),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // VLENGTH bypasses yd height limit at BIH time until NEWLEN resolves concrete yd
    big.xd = 24;
    big.yd = 1000;
    big.options |= options::VLENGTH;
    big.validate(&tight).unwrap();

    // All 6 legal Table 11 orderings
    assert_eq!(
        Bih {
            order: 0x00,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Plane, LoopAxis::Layer, LoopAxis::Stripe]
    );
    assert_eq!(
        Bih {
            order: order::ILEAVE,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Layer, LoopAxis::Plane, LoopAxis::Stripe]
    );
    assert_eq!(
        Bih {
            order: order::ILEAVE | order::SMID,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Layer, LoopAxis::Stripe, LoopAxis::Plane]
    );
    assert_eq!(
        Bih {
            order: order::SEQ,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Stripe, LoopAxis::Plane, LoopAxis::Layer]
    );
    assert_eq!(
        Bih {
            order: order::SEQ | order::SMID,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Plane, LoopAxis::Stripe, LoopAxis::Layer]
    );
    assert_eq!(
        Bih {
            order: order::SEQ | order::ILEAVE,
            ..t85_auto
        }
        .loop_order(),
        [LoopAxis::Stripe, LoopAxis::Layer, LoopAxis::Plane]
    );
}

#[test]
fn templates_dp_table_and_bitplane_edge_cases() {
    assert_eq!(CX_TPB3, 0x0e5);
    assert_eq!(CX_TPB2, 0x195);
    assert_eq!(CX_TPD, 0xc3f);

    // Zero-size BitPlane paths (stride == 0)
    let mut empty = jbig1_rs::BitPlane::new(0, 0);
    empty.copy_prev_row(0);
    assert!(empty.row_equals_prev(0, false));
    empty.mask_padding_bits();
    assert!(jbig1_rs::BitPlane::from_raw(0, 0, vec![]).is_some());
    assert!(jbig1_rs::BitPlane::from_raw(8, 2, vec![0]).is_none());
    assert!(jbig1_rs::BitPlane::from_raw(u32::MAX, u32::MAX, vec![]).is_none());

    // Aligned width (rem == 0) & non-aligned width row helpers
    let mut p8 = jbig1_rs::BitPlane::new(8, 2);
    p8.mask_padding_bits();
    p8.set(0, 0, 1);
    assert!(!p8.row_equals_prev(0, false));
    assert!(!p8.row_equals_prev(1, false));
    p8.copy_prev_row(1);
    assert!(p8.row_equals_prev(1, false));
    p8.copy_prev_row(0);
    assert!(p8.row_equals_prev(0, false));
    p8.set(0, 0, 1);
    p8.set(0, 1, 1);
    assert!(!p8.row_equals_prev(1, true));

    let mut p10 = jbig1_rs::BitPlane::new(10, 3);
    p10.set(9, 0, 1);
    p10.set(9, 1, 1);
    p10.set(0, 1, 1);
    assert!(!p10.row_equals_prev(1, false));
    p10.set(0, 1, 0);
    assert!(p10.row_equals_prev(1, false));
    p10.set(1, 2, 1);
    assert!(!p10.row_equals_prev(2, false));
    p10.set(1, 2, 0);
    p10.set(9, 2, 1);
    assert!(p10.row_equals_prev(2, false));

    // Contexts across y_reset boundaries
    let mut p = lcg_plane(16, 8, 99, 128);
    p.set(15, 0, 1);
    let at = AtOffset::default();
    let _ = context_3line(&p, 3, 2, 2, at);
    let _ = context_3line(&p, 3, 2, 0, at);
    let _ = context_2line(&p, 5, 2, 2, AtOffset::default_base(true));
    let _ = context_2line(&p, 5, 2, 0, AtOffset::default_base(true));

    // Reduction + DpTable round-trip and prediction consistency
    let low = reduce_resolution(&p);
    let _ = context_differential(&p, &low, 2, 2, 2, AtOffset::default());
    let _ = context_differential(&p, &low, 3, 3, 0, AtOffset::default());
    assert_eq!(
        low_3x3_is_uniform(&jbig1_rs::BitPlane::new(8, 8), 4, 4),
        Some(0)
    );
    let dp = DpTable::default_table();
    let raw_dp = dp.to_bytes();
    assert_eq!(raw_dp.len(), DP_TABLE_SIZE);
    let dp2 = DpTable::from_bytes(&raw_dp);
    assert_eq!(dp, dp2);

    // Phase 0..=3 DP consistency against `reduce_resolution` and `y_reset` boundary behavior
    let _ = dp.predict(&p, &low, 4, 4);
    let _ = dp.predict_in_stripe(&p, &low, 4, 4, 4);
    assert_eq!(reduce_pixel_formula(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0), 1);
    assert_eq!(reduce_pixel_formula(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1), 0);
}

#[test]
fn full_t82_multilayer_multiplane_all_orders_options_and_markers() {
    // Exercise all 12 valid Table 11 orderings with 3 planes, 3 layers (d=2), odd 33x27 dims,
    // multi-stripe (l0=4), SDRST resets, TPDON + TPBON + DPON + LRLTWO + ATMOVE + COMMENT!
    let w = 33u32;
    let h = 27u32;
    let planes = vec![
        lcg_plane(w, h, 10, 40),
        lcg_plane(w, h, 20, 128),
        lcg_plane(w, h, 30, 210),
    ];

    let dp_custom = DpTable::default_table();

    for &ord_base in &[
        0x00u8,
        order::ILEAVE,
        order::ILEAVE | order::SMID,
        order::SEQ,
        order::SEQ | order::SMID,
        order::SEQ | order::ILEAVE,
    ] {
        for hitolo in [false, true] {
            let ord = ord_base | if hitolo { order::HITOLO } else { 0 };
            let mut cfg = EncodeConfig::t82(
                w,
                h,
                3,
                0,
                2,
                4,
                ord,
                options::TPBON | options::TPDON | options::DPON | options::LRLTWO,
            );
            cfg.bih.mx = 8;
            cfg.bih.my = 2;
            cfg.comments = vec![b"layer-order".to_vec(), b"".to_vec()];
            cfg.reset_stripes = vec![(0, 0, 1), (1, 1, 0)];
            cfg.at_moves = vec![
                AtMoveEvent {
                    plane: 0,
                    layer: 0,
                    stripe: 0,
                    y_at: 2,
                    tx: 5,
                    ty: 0,
                },
                AtMoveEvent {
                    plane: 0,
                    layer: 0,
                    stripe: 0,
                    y_at: 3,
                    tx: 0,
                    ty: 0,
                },
                AtMoveEvent {
                    plane: 1,
                    layer: 1,
                    stripe: 1,
                    y_at: 1,
                    tx: -2,
                    ty: 2,
                },
            ];
            let bie = encode_bie(&planes, &cfg).unwrap();
            let decoded = decode_bie(&bie).unwrap();
            assert_eq!(decoded.width, w);
            assert_eq!(decoded.height, h);
            assert_eq!(decoded.planes, planes, "order=0x{ord:02x}");
            assert_eq!(decoded.comments, cfg.comments);
        }
    }

    // Exercise DPPRIV + DPLAST workflow across two images + un-uniform TPDON lines & all-zeros stripe
    let zero_plane = jbig1_rs::BitPlane::new(33, 27);
    let mut cfg_priv = EncodeConfig::t82(
        33,
        27,
        1,
        0,
        1,
        4,
        order::SEQ,
        options::TPBON | options::TPDON | options::DPON | options::DPPRIV,
    );
    cfg_priv.dp_table = Some(dp_custom);
    cfg_priv.reset_stripes = vec![(0, 0, 1)];
    let bie1 = encode_bie(std::slice::from_ref(&zero_plane), &cfg_priv).unwrap();
    let dec1 = decode_bie(&bie1).unwrap();
    assert_eq!(dec1.planes, vec![zero_plane]);
    let saved_dp = dec1.dp_table.expect("private DPTABLE returned");

    // Reuse saved_dp via DPLAST
    let mut cfg_last = EncodeConfig::t82(
        w,
        h,
        1,
        0,
        1,
        0,
        0,
        options::TPBON | options::TPDON | options::DPON | options::DPPRIV | options::DPLAST,
    );
    cfg_last.dp_table = Some(saved_dp.clone());
    // Missing DP table error on encode:
    let mut cfg_missing_dp = cfg_last.clone();
    cfg_missing_dp.dp_table = None;
    assert!(matches!(
        encode_bie(&[planes[0].clone()], &cfg_missing_dp),
        Err(JbigError::MissingPreviousDpTable)
    ));
    let bie2 = encode_bie(&[planes[0].clone()], &cfg_last).unwrap();
    // Missing DP table error on decode:
    assert!(matches!(
        decode_bie(&bie2),
        Err(JbigError::MissingPreviousDpTable)
    ));
    let dec2 = decode_bie_with_options(&bie2, &DecodeLimits::default(), Some(&saved_dp)).unwrap();
    assert_eq!(dec2.planes, vec![planes[0].clone()]);

    // DPPRIV without custom table on encode falls back to default table
    let mut cfg_dp_default =
        EncodeConfig::t82(16, 8, 1, 0, 1, 8, 0, options::DPON | options::DPPRIV);
    cfg_dp_default.bih.l0 = 4;
    let p_small = lcg_plane(16, 8, 5, 128);
    let bie3 = encode_bie(std::slice::from_ref(&p_small), &cfg_dp_default).unwrap();
    assert_eq!(decode_bie(&bie3).unwrap().planes[0], p_small);
}

#[test]
fn t85_convenience_newlen_abort_comments_and_error_paths() {
    let w = 24u32;
    let h = 10u32;
    let p = lcg_plane(w, h, 42, 128);
    let raw = p.data.clone();
    let t85 = encode_t85_strip(&raw, w, h, true, true).unwrap();
    assert_eq!(decode_t85_strip(&t85, w, h).unwrap(), raw);

    // Wrong raw slice length
    assert!(matches!(
        encode_t85_strip(&[0u8; 3], w, h, true, false),
        Err(JbigError::InvalidInput(_))
    ));
    // Wrong expected dimensions on decode_t85_strip
    assert!(matches!(
        decode_t85_strip(&t85, w + 1, h),
        Err(JbigError::InvalidDimensions { .. })
    ));

    // Encode validation errors
    let mut bad_cfg = EncodeConfig::t85(w, h, h, false, false);
    assert!(matches!(
        encode_bie(&[p.clone(), p.clone()], &bad_cfg),
        Err(JbigError::InvalidInput(_))
    ));
    bad_cfg.newlen_yd = Some(h);
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &bad_cfg),
        Err(JbigError::InvalidInput(_))
    ));
    bad_cfg.bih.options |= options::VLENGTH;
    bad_cfg.newlen_yd = Some(0);
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &bad_cfg),
        Err(JbigError::InvalidInput(_))
    ));
    bad_cfg.newlen_yd = Some(h + 1);
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &bad_cfg),
        Err(JbigError::InvalidInput(_))
    ));
    bad_cfg.newlen_yd = None;
    let wrong_p = lcg_plane(w + 1, h, 1, 128);
    assert!(matches!(
        encode_bie(&[wrong_p], &bad_cfg),
        Err(JbigError::InvalidInput(_))
    ));

    // Invalid AtMoveEvent on encode (both in upfront validate & inside stripe)
    bad_cfg.at_moves.push(AtMoveEvent {
        plane: 0,
        layer: 0,
        stripe: 0,
        y_at: 0,
        tx: -2,
        ty: 0,
    });
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &bad_cfg),
        Err(JbigError::InvalidAtmove { .. })
    ));

    // NEWLEN mid-stream truncating provisional 2-stripe stream into 1 stripe, plus trailing NEWLEN & COMMENT
    let mut cfg_nl = EncodeConfig::t85(w, h, 5, true, false);
    cfg_nl.bih.yd = 20;
    cfg_nl.bih.options |= options::VLENGTH;
    cfg_nl.newlen_yd = Some(10);
    let bie_nl = encode_bie(std::slice::from_ref(&p), &cfg_nl).unwrap();
    let dec_nl = decode_bie(&bie_nl).unwrap();
    assert_eq!(dec_nl.height, 10);
    assert_eq!(dec_nl.planes[0], p);

    // Inter-SDE NEWLEN cutting remaining stripes before stripe 1 starts
    let two_stripe_plain = encode_bie(
        std::slice::from_ref(&p),
        &EncodeConfig::t85(w, h, 5, false, false),
    )
    .unwrap();
    // Build a header saying yd=15 (3 stripes of 5) with VLENGTH, keep 2 stripes + inter-SDE NEWLEN=10
    let mut custom_nl = two_stripe_plain.clone();
    custom_nl[8..12].copy_from_slice(&15u32.to_be_bytes());
    custom_nl[19] |= options::VLENGTH;
    // Append inter-SDE COMMENT and NEWLEN=10 after stripe 1 (before missing stripe 2)
    custom_nl.extend_from_slice(&[marker::ESC, marker::COMMENT, 0, 0, 0, 2, b'o', b'k']);
    custom_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 10]);
    let dec_inter = decode_bie(&custom_nl).unwrap();
    assert_eq!(dec_inter.height, 10);
    assert_eq!(dec_inter.comments, vec![b"ok".to_vec()]);
    assert_eq!(dec_inter.planes[0], p);

    // ABORT via EncodeConfig::emit_abort
    let mut cfg_abort = EncodeConfig::t85(w, h, h, false, false);
    cfg_abort.emit_abort = true;
    let bie_abort = encode_bie(std::slice::from_ref(&p), &cfg_abort).unwrap();
    assert!(matches!(decode_bie(&bie_abort), Err(JbigError::Aborted)));

    // ABORT between SDEs (`skip_inter_sde_markers`)
    let mut inter_abort = vec![];
    inter_abort.extend_from_slice(&Bih::t85(w, h, h, 0).to_bytes());
    inter_abort.extend_from_slice(&[marker::ESC, marker::ABORT]);
    assert!(matches!(decode_bie(&inter_abort), Err(JbigError::Aborted)));

    // Truncated DPTABLE
    let mut trunc_dp = vec![];
    trunc_dp.extend_from_slice(&Bih::t85(w, h, h, options::DPON | options::DPPRIV).to_bytes());
    trunc_dp.extend_from_slice(&[0u8; 10]);
    assert!(matches!(
        decode_bie(&trunc_dp),
        Err(JbigError::TruncatedInput { .. })
    ));

    // S1-T04-CONF-R2-002: Trailing bytes/markers after final expected stripe are ignored cleanly
    for tail in [
        vec![0x42],
        vec![marker::ESC],
        vec![marker::ESC, marker::ABORT],
        vec![marker::ESC, marker::ATMOVE, 0, 0, 0, 0, 3, 0],
        vec![marker::ESC, marker::RESERVE, 0xAA, 0xBB],
    ] {
        let mut with_tail = bie_nl.clone();
        with_tail.extend_from_slice(&tail);
        let dec = decode_bie(&with_tail).unwrap();
        assert_eq!(dec.height, 10);
        assert_eq!(dec.planes[0], p);
    }

    // Truncated inside SDE, MissingStripeTerminator, InvalidMarker, ATMOVE truncated/invalid
    let base_hdr = Bih::t85(w, h, h, options::VLENGTH).to_bytes();
    let mut no_term = base_hdr.to_vec();
    no_term.extend_from_slice(&[0x00, 0x00]);
    assert!(matches!(
        decode_bie(&no_term),
        Err(JbigError::MissingStripeTerminator)
    ));

    let mut trunc_esc = base_hdr.to_vec();
    trunc_esc.push(marker::ESC);
    assert!(matches!(
        decode_bie(&trunc_esc),
        Err(JbigError::TruncatedInput { .. })
    ));

    let mut bad_marker = base_hdr.to_vec();
    bad_marker.extend_from_slice(&[marker::ESC, marker::RESERVE]);
    assert!(matches!(
        decode_bie(&bad_marker),
        Err(JbigError::InvalidMarker(marker::RESERVE))
    ));

    let mut trunc_atmove = base_hdr.to_vec();
    trunc_atmove.extend_from_slice(&[marker::ESC, marker::ATMOVE, 0, 0]);
    assert!(matches!(
        decode_bie(&trunc_atmove),
        Err(JbigError::TruncatedInput { .. })
    ));

    let mut bad_atmove = base_hdr.to_vec();
    bad_atmove.extend_from_slice(&[
        marker::ESC,
        marker::ATMOVE,
        0,
        0,
        0,
        0,
        (-1i8).cast_unsigned(),
        0,
    ]);
    assert!(matches!(
        decode_bie(&bad_atmove),
        Err(JbigError::InvalidAtmove { .. })
    ));

    // NEWLEN errors (truncated, disabled VLENGTH, ==0, >yd, <min_yd, duplicate)
    let mut trunc_nl = base_hdr.to_vec();
    trunc_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0]);
    assert!(matches!(
        decode_bie(&trunc_nl),
        Err(JbigError::TruncatedInput { .. })
    ));

    // Repeated NEWLEN inside active stream (last wins, S1-T04-CONF-R3-002), while increasing NEWLEN is rejected
    let mut dup_nl = two_stripe_plain.clone();
    dup_nl[8..12].copy_from_slice(&20u32.to_be_bytes());
    dup_nl[19] |= options::VLENGTH;
    // Place first NEWLEN=15 between stripe 1 and stripe 2, then second NEWLEN=10 before stripe 2
    dup_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 15]);
    dup_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 10]);
    let dec_dup_nl = decode_bie(&dup_nl).unwrap();
    assert_eq!(dec_dup_nl.height, 10);
    assert_eq!(dec_dup_nl.planes[0], p);

    let mut inc_nl = two_stripe_plain.clone();
    inc_nl[8..12].copy_from_slice(&20u32.to_be_bytes());
    inc_nl[19] |= options::VLENGTH;
    inc_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 15]);
    inc_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 18]);
    assert!(matches!(
        decode_bie(&inc_nl),
        Err(JbigError::InvalidNewlen { .. })
    ));

    // Inter-SDE NEWLEN that finishes all remaining stripes stops before trailing ABORT
    let mut inter_nl_abort = two_stripe_plain.clone();
    inter_nl_abort[8..12].copy_from_slice(&15u32.to_be_bytes());
    inter_nl_abort[19] |= options::VLENGTH;
    inter_nl_abort.extend_from_slice(&[
        marker::ESC,
        marker::NEWLEN,
        0,
        0,
        0,
        10,
        marker::ESC,
        marker::ABORT,
    ]);
    assert_eq!(decode_bie(&inter_nl_abort).unwrap().planes[0], p);

    let mut invalid_nl = base_hdr.to_vec();
    invalid_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 0]);
    assert!(matches!(
        decode_bie(&invalid_nl),
        Err(JbigError::InvalidNewlen { .. })
    ));

    // Inter-SDE & inside-SDE NEWLEN / COMMENT / trailing ABORT / post-NEWLEN dimension checks
    let mut sde_nl = base_hdr.to_vec();
    sde_nl.extend_from_slice(&[
        0,
        marker::ESC,
        marker::NEWLEN,
        0,
        0,
        0,
        10,
        marker::ESC,
        marker::SDNORM,
    ]);
    assert!(decode_bie(&sde_nl).is_ok());
    let mut sde_nl_bad = base_hdr.to_vec();
    sde_nl_bad.extend_from_slice(&[0, marker::ESC, marker::NEWLEN, 0, 0, 0, 99]);
    assert!(matches!(
        decode_bie(&sde_nl_bad),
        Err(JbigError::InvalidNewlen { .. })
    ));

    // Trailing ABORT / lone ESC / ATMOVE / garbage after final SDE is ignored cleanly (S1-T04-CONF-R2-002)
    let mut trailing_abort = t85.clone();
    trailing_abort.extend_from_slice(&[marker::ESC, marker::ABORT]);
    assert_eq!(decode_bie(&trailing_abort).unwrap().planes[0], p);
    assert_eq!(decode_t85_strip(&trailing_abort, w, h).unwrap(), raw);

    // Post-NEWLEN dimension limit check
    let mut post_nl_big = encode_bie(std::slice::from_ref(&p), &{
        let mut c = EncodeConfig::t85(w, h, h, false, false);
        c.bih.yd = 200;
        c.bih.options |= options::VLENGTH;
        c.newlen_yd = Some(h);
        c
    })
    .unwrap();
    assert!(matches!(
        decode_bie_with_options(
            &post_nl_big,
            &DecodeLimits {
                max_height: h - 1,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::DimensionLimitExceeded { .. })
    ));
    let _ = post_nl_big.pop();

    // decode_t85_strip rejecting multi-plane input (`p != 1`)
    let two_plane_bie = encode_bie(
        &[p.clone(), p.clone()],
        &EncodeConfig::t82(w, h, 2, 0, 0, h, 0, options::TPBON),
    )
    .unwrap();
    assert!(matches!(
        decode_t85_strip(&two_plane_bie, w, h),
        Err(JbigError::InvalidDimensions { .. })
    ));

    // TPBON with an all-zero reset line (`y == y_reset` in decode_base_stripe)
    let zero_half = {
        let mut z = lcg_plane(16, 8, 1, 128);
        for yy in 4..8 {
            for xx in 0..16 {
                z.set(xx, yy, 0);
            }
        }
        z
    };
    let mut cfg_zrst = EncodeConfig::t85(16, 8, 4, true, false);
    cfg_zrst.reset_stripes = vec![(0, 0, 0)];
    let zrst_bie = encode_bie(std::slice::from_ref(&zero_half), &cfg_zrst).unwrap();
    assert_eq!(decode_bie(&zrst_bie).unwrap().planes[0], zero_half);

    // COMMENT errors (truncated len, alloc limit, truncated body, inside SDE both ok and err)
    let mut trunc_cmt = base_hdr.to_vec();
    trunc_cmt.extend_from_slice(&[marker::ESC, marker::COMMENT, 0, 0]);
    assert!(matches!(
        decode_bie(&trunc_cmt),
        Err(JbigError::TruncatedInput { .. })
    ));

    let mut big_cmt = base_hdr.to_vec();
    big_cmt.extend_from_slice(&[marker::ESC, marker::COMMENT]);
    big_cmt.extend_from_slice(&1000u32.to_be_bytes());
    assert!(matches!(
        decode_bie_with_options(
            &big_cmt,
            &DecodeLimits {
                max_alloc_bytes: 100,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    let mut short_cmt = base_hdr.to_vec();
    short_cmt.extend_from_slice(&[marker::ESC, marker::COMMENT, 0, 0, 0, 10, 1, 2]);
    assert!(matches!(
        decode_bie(&short_cmt),
        Err(JbigError::TruncatedInput { .. })
    ));

    // COMMENT after PSCD (before SDNORM) in SDE is valid, whereas coded bytes resuming after COMMENT are rejected
    let mut cmt_in_sde = base_hdr.to_vec();
    cmt_in_sde.extend_from_slice(&[
        0,
        0,
        marker::ESC,
        marker::COMMENT,
        0,
        0,
        0,
        3,
        b'a',
        b'b',
        b'c',
        marker::ESC,
        marker::SDNORM,
    ]);
    let dec_cmt = decode_bie(&cmt_in_sde).unwrap();
    assert_eq!(dec_cmt.comments, vec![b"abc".to_vec()]);

    let mut cmt_mid_pscd = base_hdr.to_vec();
    cmt_mid_pscd.extend_from_slice(&[
        0,
        0,
        marker::ESC,
        marker::COMMENT,
        0,
        0,
        0,
        3,
        b'a',
        b'b',
        b'c',
        0,
        0,
        marker::ESC,
        marker::SDNORM,
    ]);
    assert!(matches!(
        decode_bie(&cmt_mid_pscd),
        Err(JbigError::UnexpectedMarker {
            marker: marker::COMMENT,
            ..
        })
    ));

    let mut bad_cmt_in_sde = base_hdr.to_vec();
    bad_cmt_in_sde.extend_from_slice(&[0, marker::ESC, marker::COMMENT, 0]);
    assert!(matches!(
        decode_bie(&bad_cmt_in_sde),
        Err(JbigError::TruncatedInput { .. })
    ));

    // Standalone dl > 0 BIE fails with InvalidLayerRange
    let dl1_hdr = Bih {
        dl: 1,
        d: 1,
        ..Bih::t85(8, 8, 8, 0)
    };
    let mut dl1_bie = dl1_hdr.to_bytes().to_vec();
    dl1_bie.extend_from_slice(&[0, 0, marker::ESC, marker::SDNORM]);
    assert!(matches!(
        decode_bie(&dl1_bie),
        Err(JbigError::InvalidLayerRange { dl: 1, d: 1 })
    ));

    // Very deep layer shift >= 32 edge test for min_start_yd in decode.rs
    let mut deep_bih = Bih::t85(8, 1, 1, options::VLENGTH);
    deep_bih.d = 33;
    deep_bih.yd = 2;
    let deep_limits = DecodeLimits {
        max_layers: 40,
        ..DecodeLimits::default()
    };
    // Construct minimal two-layer/stripe test or dl=0,d=33 would need 34 layers; use dl=33 is caught above,
    // wait: instead exercise deep_bih only up to 34 zero layers? Let's encode 1x2 image with d=33!
    let _tiny = jbig1_rs::BitPlane::new(1, 2);
    let mut deep_cfg = EncodeConfig::t82(1, 2, 1, 0, 33, 1, 0, 0);
    let _ = deep_cfg.bih.validate(&deep_limits);
    deep_cfg.bih.l0 = 1;
    let deep_bie = {
        let mut hdr = deep_bih.to_bytes();
        // Force dl=0, d=33, l0=1, yd=1 << 33? yd is u32 so yd = 1u32<<31 with l0=1 (1 stripe at d=0!) -> wait 2 stripes if yd=2
        hdr[1] = 33;
        hdr[8..12].copy_from_slice(&2u32.to_be_bytes());
        hdr
    };
    let _ = decode_bie_with_options(&deep_bie, &deep_limits, None);

    // Exercise Display formatting for all 19 JbigError variants
    let all_errs = [
        JbigError::TruncatedInput {
            expected: 20,
            actual: 5,
        },
        JbigError::InvalidLayerRange { dl: 2, d: 1 },
        JbigError::InvalidPlanes(0),
        JbigError::InvalidReservedByte(0x55),
        JbigError::InvalidDimensions {
            xd: 0,
            yd: 0,
            l0: 0,
        },
        JbigError::InvalidAtBounds { mx: 128, my: 0 },
        JbigError::InvalidOrder(1),
        JbigError::InvalidOptions(0x80),
        JbigError::DimensionLimitExceeded {
            width: 99,
            height: 99,
            max_width: 10,
            max_height: 10,
        },
        JbigError::AllocationLimitExceeded {
            requested: 200,
            limit: 100,
        },
        JbigError::MissingPreviousDpTable,
        JbigError::InvalidMarker(0x01),
        JbigError::UnexpectedMarker {
            marker: 0x02,
            context: "header",
        },
        JbigError::Aborted,
        JbigError::InvalidNewlen {
            new_yd: 10,
            current_yd: 5,
            min_yd: 6,
        },
        JbigError::InvalidAtmove {
            y_at: 1,
            tx: -1,
            ty: 0,
        },
        JbigError::MissingStripeTerminator,
        JbigError::TrailingData(3),
        JbigError::InvalidInput("bad"),
    ];
    for e in &all_errs {
        assert!(!e.to_string().is_empty());
        let std_err: &dyn std::error::Error = e;
        assert!(std_err.source().is_none());
    }
}

#[test]
fn spec_vlength_newlen_multi_layer_and_multi_plane() {
    use jbig1_rs::order;

    // T.82 §6.2.4: VLENGTH with multiple planes or layers requires SEQ progression.
    for invalid_bih in [
        EncodeConfig::t82(16, 20, 1, 0, 1, 5, 0, options::VLENGTH).bih,
        EncodeConfig::t82(16, 20, 2, 0, 0, 5, 0, options::VLENGTH).bih,
        EncodeConfig::t82(16, 20, 2, 0, 1, 5, order::ILEAVE, options::VLENGTH).bih,
    ] {
        assert!(matches!(
            invalid_bih.validate(&DecodeLimits::default()),
            Err(JbigError::InvalidOptions(_))
        ));
    }

    // Reproducer 1: single plane, 2 layers (d=1), SEQ & HITOLO|SEQ, NEWLEN=7
    let pl7 = lcg_plane(16, 7, 11, 128);
    for ord in [
        order::SEQ,
        order::SEQ | order::HITOLO,
        order::SEQ | order::ILEAVE,
    ] {
        let mut cfg = EncodeConfig::t82(16, 20, 1, 0, 1, 5, ord, options::VLENGTH | options::TPBON);
        cfg.newlen_yd = Some(7);
        let bie = encode_bie(std::slice::from_ref(&pl7), &cfg).unwrap();
        let dec = decode_bie(&bie).unwrap();
        assert_eq!(dec.height, 7);
        assert_eq!(dec.planes, vec![pl7.clone()]);
    }

    // Reproducer 2: multi-plane (p=2), single layer (d=0), SEQ, NEWLEN=7
    let pl7_b = lcg_plane(16, 7, 29, 96);
    for ord in [
        order::SEQ,
        order::SEQ | order::SMID,
        order::SEQ | order::ILEAVE,
    ] {
        let mut cfg = EncodeConfig::t82(16, 20, 2, 0, 0, 5, ord, options::VLENGTH | options::TPBON);
        cfg.newlen_yd = Some(7);
        let bie = encode_bie(&[pl7.clone(), pl7_b.clone()], &cfg).unwrap();
        let dec = decode_bie(&bie).unwrap();
        assert_eq!(dec.height, 7);
        assert_eq!(dec.planes, vec![pl7.clone(), pl7_b.clone()]);
    }

    // Combined multi-layer + multi-plane NEWLEN=7
    let mut cfg_both = EncodeConfig::t82(
        16,
        20,
        2,
        0,
        1,
        5,
        order::SEQ | order::ILEAVE | order::HITOLO,
        options::VLENGTH | options::TPBON | options::TPDON,
    );
    cfg_both.newlen_yd = Some(7);
    let bie_both = encode_bie(&[pl7.clone(), pl7_b.clone()], &cfg_both).unwrap();
    let dec_both = decode_bie(&bie_both).unwrap();
    assert_eq!(dec_both.height, 7);
    assert_eq!(dec_both.planes, vec![pl7, pl7_b]);

    // Reject inter-SDE NEWLEN smaller than already-started stripe boundary
    let p_10 = lcg_plane(16, 10, 3, 128);
    let mut cfg_2s = EncodeConfig::t85(16, 10, 5, false, false);
    let mut bad_nl = encode_bie(std::slice::from_ref(&p_10), &cfg_2s).unwrap();
    bad_nl[8..12].copy_from_slice(&15u32.to_be_bytes());
    bad_nl[19] |= options::VLENGTH;
    bad_nl.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 4]);
    assert!(matches!(
        decode_bie(&bad_nl),
        Err(JbigError::InvalidNewlen { .. })
    ));
    let _ = &mut cfg_2s;
}

#[test]
fn spec_encode_rejects_dl_nonzero_and_atmove_overlap() {
    let p = lcg_plane(32, 16, 5, 128);

    // Reject dl != 0 on encode_bie
    let cfg_dl = EncodeConfig::t82(32, 16, 1, 1, 1, 16, 0, 0);
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &cfg_dl),
        Err(JbigError::InvalidLayerRange { dl: 1, d: 1 })
    ));

    // Out-of-bounds plane / layer / stripe for AtMoveEvent
    let mut bad_coord = cfg_dl;
    bad_coord.bih.dl = 0;
    bad_coord.at_moves.push(AtMoveEvent {
        plane: 2,
        layer: 0,
        stripe: 0,
        y_at: 0,
        tx: 3,
        ty: 0,
    });
    assert!(matches!(
        encode_bie(std::slice::from_ref(&p), &bad_coord),
        Err(JbigError::InvalidAtmove { .. })
    ));

    // Exercise emit_abort in multi-layer encode_bie path
    let mut cfg_d1_abort = EncodeConfig::t82(32, 16, 1, 0, 1, 8, 0, 0);
    cfg_d1_abort.emit_abort = true;
    let d1_abort_bie = encode_bie(std::slice::from_ref(&p), &cfg_d1_abort).unwrap();
    assert!(matches!(decode_bie(&d1_abort_bie), Err(JbigError::Aborted)));

    let assert_atmove_rejected = |lrltwo: bool, d: u8, y_at: u32, tx: i8, ty: u8| {
        let mut cfg = EncodeConfig::t82(
            32,
            16,
            1,
            0,
            d,
            4,
            0,
            if lrltwo { options::LRLTWO } else { 0 },
        );
        cfg.bih.mx = 8;
        cfg.bih.my = 4;
        cfg.at_moves.push(AtMoveEvent {
            plane: 0,
            layer: d,
            stripe: 0,
            y_at,
            tx,
            ty,
        });
        assert!(
            matches!(
                encode_bie(std::slice::from_ref(&p), &cfg),
                Err(JbigError::InvalidAtmove { .. })
            ),
            "expected encode InvalidAtmove for lrltwo={lrltwo} d={d} y_at={y_at} tx={tx} ty={ty}"
        );

        let mut raw = EncodeConfig::t82(
            32,
            16,
            1,
            0,
            d,
            4,
            0,
            if lrltwo { options::LRLTWO } else { 0 },
        );
        raw.bih.mx = 8;
        raw.bih.my = 4;
        let mut bie = encode_bie(std::slice::from_ref(&p), &raw).unwrap();
        let hdr = &bie[..20];
        let mut crafted = hdr.to_vec();
        if d == 0 {
            crafted.extend_from_slice(&[marker::ESC, marker::ATMOVE]);
            crafted.extend_from_slice(&y_at.to_be_bytes());
            crafted.extend_from_slice(&[tx.cast_unsigned(), ty, marker::ESC, marker::SDNORM]);
            assert!(
                matches!(decode_bie(&crafted), Err(JbigError::InvalidAtmove { .. })),
                "expected decode InvalidAtmove for lrltwo={lrltwo} y_at={y_at} tx={tx} ty={ty}"
            );
        } else {
            // Insert ATMOVE inside the d=1 stripe 0 (after the 2 d=0 stripes when yd=16, l0=4)
            let mut pos = 20usize;
            for _ in 0..2 {
                while pos + 1 < bie.len()
                    && !(bie[pos] == marker::ESC && bie[pos + 1] == marker::SDNORM)
                {
                    pos += 1;
                }
                pos += 2;
            }
            let mut at_bytes = vec![marker::ESC, marker::ATMOVE];
            at_bytes.extend_from_slice(&y_at.to_be_bytes());
            at_bytes.push(tx.cast_unsigned());
            at_bytes.push(ty);
            bie.splice(pos..pos, at_bytes);
            assert!(
                matches!(decode_bie(&bie), Err(JbigError::InvalidAtmove { .. })),
                "expected d=1 decode InvalidAtmove for y_at={y_at} tx={tx} ty={ty}"
            );
        }
    };

    // Out-of-bounds y_at >= stripe_lines(layer)
    assert_atmove_rejected(false, 0, 4, 3, 0);
    assert_atmove_rejected(false, 1, 8, 3, 0);

    // Base 3-line fixed pixel overlaps
    for (tx, ty) in [
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (2, 1),
        (-1, 2),
        (0, 2),
        (1, 2),
    ] {
        assert_atmove_rejected(false, 0, 0, tx, ty);
    }

    // Base 2-line fixed pixel overlaps
    for (tx, ty) in [(3, 0), (4, 0), (-1, 1), (0, 1), (1, 1), (2, 1), (3, 1)] {
        assert_atmove_rejected(true, 0, 0, tx, ty);
    }

    // Differential layer fixed pixel overlaps
    for (tx, ty) in [(1, 0), (2, 0), (-1, 1), (0, 1), (0, 2)] {
        assert_atmove_rejected(false, 1, 0, tx, ty);
    }
}

#[test]
fn safety_dos_limits_and_panic_free_public_types() {
    // SAFE-S1T04-001: decode_t85_strip rejects 36-byte bomb + VLENGTH yd mismatch before returning
    let mut bomb = vec![0u8; 20];
    bomb[2] = 8; // p=8
    bomb[4..8].copy_from_slice(&16_777_216u32.to_be_bytes());
    bomb[8..12].copy_from_slice(&16u32.to_be_bytes());
    bomb[12..16].copy_from_slice(&16u32.to_be_bytes());
    bomb.extend_from_slice(&[0u8; 16]);
    assert!(decode_t85_strip(&bomb, 16, 16).is_err());

    let pl_small = lcg_plane(16, 8, 9, 128);
    let mut cfg_vlen_strip = EncodeConfig::t85(16, 20, 20, false, false);
    cfg_vlen_strip.bih.options |= options::VLENGTH;
    cfg_vlen_strip.newlen_yd = Some(8);
    let vlen_strip = encode_bie(std::slice::from_ref(&pl_small), &cfg_vlen_strip).unwrap();
    assert!(matches!(
        decode_t85_strip(&vlen_strip, 16, 12),
        Err(JbigError::InvalidDimensions { .. })
    ));

    // Reject d != 0 in decode_t85_strip immediately
    let mut d1_hdr = Bih::t85(16, 16, 16, 0).to_bytes().to_vec();
    d1_hdr[1] = 1;
    assert!(matches!(
        decode_t85_strip(&d1_hdr, 16, 16),
        Err(JbigError::InvalidLayerRange { dl: 0, d: 1 })
    ));

    // SAFE-S1T04-002 (1): VLENGTH empty SDNORM flood bounded by max_alloc_bytes
    let mut vlen_flood = Bih::t85(8, 1_000_000, 1, options::VLENGTH)
        .to_bytes()
        .to_vec();
    for _ in 0..500 {
        vlen_flood.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    }
    assert!(matches!(
        decode_bie_with_options(
            &vlen_flood,
            &DecodeLimits {
                max_alloc_bytes: 1024,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // SAFE-S1T04-002 (2): Concurrent 2-layer memory accounted against max_alloc_bytes
    let mut two_layer_hdr = Bih::t85(8, 500_000, 500_000, 0).to_bytes().to_vec();
    two_layer_hdr[1] = 19; // d = 19 -> layer 19 = 500KB + layer 18 = 250KB = 750KB
    for _ in 0..20 {
        two_layer_hdr.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    }
    assert!(matches!(
        decode_bie_with_options(
            &two_layer_hdr,
            &DecodeLimits {
                max_alloc_bytes: 500_000,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // SAFE-S1T04-002 (3): Cumulative COMMENT payloads counted against max_alloc_bytes
    let mut many_cmt = Bih::t85(8, 8, 8, 0).to_bytes().to_vec();
    for _ in 0..4 {
        many_cmt.extend_from_slice(&[marker::ESC, marker::COMMENT]);
        many_cmt.extend_from_slice(&400u32.to_be_bytes());
        many_cmt.extend_from_slice(&[b'x'; 400]);
    }
    many_cmt.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    assert!(matches!(
        decode_bie_with_options(
            &many_cmt,
            &DecodeLimits {
                max_alloc_bytes: 1024,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // SAFE-S1T04-003: Cumulative max_total_pixels across planes & layers
    let mut multi_plane_hdr = Bih::t85(2000, 1000, 1000, 0).to_bytes().to_vec();
    multi_plane_hdr[2] = 4; // 4 * 2M = 8M total pixels
    assert!(matches!(
        decode_bie_with_options(
            &multi_plane_hdr,
            &DecodeLimits {
                max_total_pixels: 5_000_000,
                ..DecodeLimits::default()
            },
            None
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // SAFE-S1T04-004: reset_stripes with u64::MAX does not panic or wrap
    let pl_small = lcg_plane(8, 8, 9, 128);
    let mut cfg_max_rst = EncodeConfig::t82(8, 8, 1, 0, 1, 4, 0, 0);
    cfg_max_rst.reset_stripes = vec![(0, 1, u64::MAX)];
    let bie_rst = encode_bie(std::slice::from_ref(&pl_small), &cfg_max_rst).unwrap();
    assert_eq!(decode_bie(&bie_rst).unwrap().planes, vec![pl_small.clone()]);

    // SAFE-S1T04-005: Public structs never panic on invalid caller-constructed states
    let zero_l0 = Bih {
        l0: 0,
        ..Bih::t85(8, 8, 1, 0)
    };
    assert_eq!(zero_l0.num_stripes(), 0);

    let mut enc = QmEncoder::new();
    let mut bad_cx = Context { st: 200, mps: 5 };
    enc.encode_bit(&mut bad_cx, 1);
    enc.flush();
    let mut src = jbig1_rs::SliceByteSource::new(enc.as_bytes());
    let mut dec = QmDecoder::new();
    dec.init(&mut src).unwrap();
    let mut bad_cx_dec = Context { st: 200, mps: 5 };
    let _ = dec.decode_bit(&mut src, &mut bad_cx_dec).unwrap();

    let bad_plane = jbig1_rs::BitPlane {
        width: 16,
        height: 16,
        stride: 2,
        data: vec![],
    };
    assert!(matches!(
        encode_bie(&[bad_plane], &EncodeConfig::t85(16, 16, 16, false, false)),
        Err(JbigError::InvalidInput(_))
    ));

    let bad_dp = DpTable {
        phase0: [2u8; 256],
        phase1: [2u8; 512],
        phase2: vec![],
        phase3: vec![],
    };
    assert!(!bad_dp.has_valid_sizes());
    let mut cfg_bad_dp = EncodeConfig::t82(8, 8, 1, 0, 1, 8, 0, options::DPON | options::DPPRIV);
    cfg_bad_dp.dp_table = Some(bad_dp.clone());
    assert!(matches!(
        encode_bie(std::slice::from_ref(&pl_small), &cfg_bad_dp),
        Err(JbigError::InvalidInput(_))
    ));
    let mut dplast_bie = encode_bie(
        std::slice::from_ref(&pl_small),
        &EncodeConfig::t82(8, 8, 1, 0, 1, 8, 0, options::DPON | options::DPPRIV),
    )
    .unwrap();
    dplast_bie[19] |= options::DPLAST;
    assert!(matches!(
        decode_bie_with_options(&dplast_bie, &DecodeLimits::default(), Some(&bad_dp)),
        Err(JbigError::InvalidInput(_))
    ));

    // S1-T04-CONF-004: trailing zero padding, extra SDNORM, DPLAST on d==0, and trailing errors
    let mut ok_bie = encode_t85_strip(&pl_small.data, 8, 8, true, false).unwrap();
    ok_bie[19] |= options::DPON | options::DPPRIV | options::DPLAST;
    let mut stuff_trail = ok_bie.clone();
    stuff_trail.extend_from_slice(&[
        0x00,
        marker::ESC,
        marker::STUFF,
        marker::ESC,
        marker::SDNORM,
    ]);
    assert_eq!(
        decode_bie(&stuff_trail).unwrap().planes,
        vec![pl_small.clone()]
    );
    ok_bie.extend_from_slice(&[marker::ESC, marker::SDNORM, 0x00, 0x00, 0x00]);
    assert_eq!(decode_bie(&ok_bie).unwrap().planes, vec![pl_small.clone()]);

    for extra_tail in [
        vec![0x11, marker::ESC],
        vec![0x11, marker::ESC, marker::RESERVE],
        vec![0x11, 0x22],
        vec![0x11, marker::ESC, marker::ABORT],
        vec![marker::ESC, marker::ATMOVE, 0, 0, 0, 0, 3, 0],
    ] {
        let mut s = ok_bie.clone();
        s.extend_from_slice(&extra_tail);
        assert_eq!(decode_bie(&s).unwrap().planes, vec![pl_small.clone()]);
    }

    // Multiple comments in one SDE before/after contiguous PSCD (not mid-PSCD)
    let mut dbl_cmt = Bih::t85(8, 8, 8, 0).to_bytes().to_vec();
    dbl_cmt.extend_from_slice(&[
        0x00,
        marker::ESC,
        marker::COMMENT,
        0,
        0,
        0,
        1,
        b'x',
        marker::ESC,
        marker::COMMENT,
        0,
        0,
        0,
        1,
        b'y',
        marker::ESC,
        marker::SDNORM,
    ]);
    let dec_dbl = decode_bie(&dbl_cmt).unwrap();
    assert_eq!(dec_dbl.comments, vec![b"x".to_vec(), b"y".to_vec()]);

    // Coded byte / STUFF after floating marker inside SDE is rejected
    let mut stuff_after_cmt = Bih::t85(8, 8, 8, 0).to_bytes().to_vec();
    stuff_after_cmt.extend_from_slice(&[
        0x00,
        marker::ESC,
        marker::COMMENT,
        0,
        0,
        0,
        1,
        b'x',
        marker::ESC,
        marker::STUFF,
        marker::ESC,
        marker::SDNORM,
    ]);
    assert!(matches!(
        decode_bie(&stuff_after_cmt),
        Err(JbigError::UnexpectedMarker {
            marker: marker::COMMENT,
            ..
        })
    ));

    // Exercise malformed BitPlane methods directly without panicking (SAFE-S1T04-005)
    let mut small_bp = jbig1_rs::BitPlane::new(16, 2);
    small_bp.set(0, 0, 1);
    assert!(!small_bp.row_equals_prev(0, true));
    let mut bad_bp = jbig1_rs::BitPlane {
        width: 13,
        height: 4,
        stride: usize::MAX,
        data: vec![],
    };
    assert_eq!(bad_bp.get(-1, 0), 0);
    assert_eq!(bad_bp.get(99, 0), 0);
    assert_eq!(bad_bp.get(0, 0), 0);
    assert_eq!(bad_bp.get(8, 1), 0);
    assert_eq!(bad_bp.get(0, 2), 0);
    assert_eq!(bad_bp.get_in_bounds(8, 1), 0);
    assert_eq!(bad_bp.get_in_bounds(0, 2), 0);
    bad_bp.set(99, 0, 1);
    bad_bp.set(0, 0, 1);
    bad_bp.set(8, 1, 1);
    bad_bp.set(0, 2, 1);
    bad_bp.copy_prev_row(99);
    bad_bp.copy_prev_row(1);
    bad_bp.copy_prev_row(2);
    assert!(!bad_bp.row_equals_prev(1, false));
    assert!(!bad_bp.row_equals_prev(2, false));
    bad_bp.mask_padding_bits();
    let mut short_bp = jbig1_rs::BitPlane {
        width: 13,
        height: 4,
        stride: 2,
        data: vec![0u8; 2],
    };
    assert_eq!(short_bp.get(0, 2), 0);
    assert_eq!(short_bp.get_in_bounds(0, 2), 0);
    short_bp.set(0, 2, 1);
    short_bp.copy_prev_row(2);
    assert!(!short_bp.row_equals_prev(2, false));
    short_bp.mask_padding_bits();
    let mut trunc_row_bp = jbig1_rs::BitPlane {
        width: 16,
        height: 2,
        stride: 2,
        data: vec![0u8; 3],
    };
    trunc_row_bp.copy_prev_row(1);
    assert!(!trunc_row_bp.row_equals_prev(1, false));
}

#[test]
fn auto_atmove_bayer8x8_compression_and_general_at_paths() {
    // 128x128 8x8 Bayer ordered dither pattern triggers horizontal auto-ATMOVE
    #[rustfmt::skip]
    const BAYER8: [[u8; 8]; 8] = [
        [ 0, 32,  8, 40,  2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44,  4, 36, 14, 46,  6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [ 3, 35, 11, 43,  1, 33,  9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47,  7, 39, 13, 45,  5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ];
    let w = 256u32;
    let h = 256u32;
    let mut bayer_plane = jbig1_rs::BitPlane::new(w, h);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let gx = (x & 63).cast_signed() - 31;
            let gy = (y & 63).cast_signed() - 31;
            let g = 63 - isize::midpoint(gx.abs(), gy.abs());
            if g > isize::from(BAYER8[y & 7][x & 7]) {
                bayer_plane.set(x, y, 1);
            }
        }
    }

    for lrltwo in [false, true] {
        let mut cfg_auto = EncodeConfig::t85(w, h, h, true, lrltwo);
        cfg_auto.bih.mx = 16;
        let bie_auto = encode_bie(std::slice::from_ref(&bayer_plane), &cfg_auto).unwrap();
        assert!(
            bie_auto
                .windows(2)
                .any(|w2| w2 == [marker::ESC, marker::ATMOVE]),
            "expected auto ATMOVE marker for Bayer 8x8 (lrltwo={lrltwo})"
        );

        let mut cfg_fixed = cfg_auto.clone();
        cfg_fixed.bih.mx = 0;
        let bie_fixed = encode_bie(std::slice::from_ref(&bayer_plane), &cfg_fixed).unwrap();
        if lrltwo {
            assert!(
                bie_auto.len() < bie_fixed.len(),
                "2-line auto ATMOVE ({}) should be smaller than fixed template ({})",
                bie_auto.len(),
                bie_fixed.len()
            );
        } else {
            assert!(
                bie_auto.len() * 3 < bie_fixed.len() * 2,
                "3-line auto ATMOVE ({}) should be materially smaller than fixed template ({})",
                bie_auto.len(),
                bie_fixed.len()
            );
        }
        assert_eq!(
            decode_bie(&bie_auto).unwrap().planes,
            vec![bayer_plane.clone()]
        );
    }

    // Exercise multi-stripe auto-ATMOVE: Bayer 8x8 -> Bayer 8x8 (keep lag) -> solid diag (reset default)
    let mut mixed = jbig1_rs::BitPlane::new(256, 96);
    for y in 0..64usize {
        for x in 0..256usize {
            let gx = (x & 63).cast_signed() - 31;
            let gy = (y & 63).cast_signed() - 31;
            let g = 63 - isize::midpoint(gx.abs(), gy.abs());
            if g > isize::from(BAYER8[y & 7][x & 7]) {
                mixed.set(x, y, 1);
            }
        }
    }
    for y in 64..96usize {
        for x in 0..256usize {
            // Diagonal period aligned with default (+2, -1) with period 37 (> mx=16)
            // so no horizontal lag beats default (+2, -1), triggering reset back to default AT.
            if ((x + 2 * y) % 37) < 18 {
                mixed.set(x, y, 1);
            }
        }
    }
    let mut cfg_mix = EncodeConfig::t85(256, 96, 32, true, false);
    cfg_mix.bih.mx = 16;
    let bie_mix = encode_bie(std::slice::from_ref(&mixed), &cfg_mix).unwrap();
    assert_eq!(decode_bie(&bie_mix).unwrap().planes, vec![mixed]);

    // Exercise both 3-line and 2-line horizontal AT fast all-zero path (encode & decode)
    let mut p_hl_zero = jbig1_rs::BitPlane::new(96, 12);
    for x in 0..8usize {
        p_hl_zero.set(x, 0, 1);
        p_hl_zero.set(x + 64, 0, 1);
    }
    for lrltwo in [false, true] {
        let mut cfg_hl_z = EncodeConfig::t85(96, 12, 12, false, lrltwo);
        cfg_hl_z.bih.mx = 8;
        cfg_hl_z.at_moves = vec![AtMoveEvent {
            plane: 0,
            layer: 0,
            stripe: 0,
            y_at: 0,
            tx: 6,
            ty: 0,
        }];
        let bie_hl_z = encode_bie(std::slice::from_ref(&p_hl_zero), &cfg_hl_z).unwrap();
        assert_eq!(
            decode_bie(&bie_hl_z).unwrap().planes,
            vec![p_hl_zero.clone()]
        );
    }

    // Exercise ty > 0 general AT path at y=0 (at_row=None) and mid-stripe (at_row=Some) + lag > 32
    let p_wide = lcg_plane(96, 24, 77, 128);
    for lrltwo in [false, true] {
        let mut cfg = EncodeConfig::t85(96, 24, 24, false, lrltwo);
        cfg.bih.mx = 40;
        cfg.bih.my = 3;
        cfg.at_moves = vec![
            AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 0,
                tx: -2,
                ty: 3,
            },
            AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 4,
                tx: 36,
                ty: 0,
            },
            AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 16,
                tx: 0,
                ty: 0,
            },
        ];
        let bie = encode_bie(std::slice::from_ref(&p_wide), &cfg).unwrap();
        assert_eq!(decode_bie(&bie).unwrap().planes, vec![p_wide.clone()]);
    }
}

#[test]
fn round2_safety_atmove_flood_l0_1_vlength_and_midstripe_atmove() {
    // 1. SAFE-S1T04-R2-001: 100,000 ATMOVE markers bounded immediately by max_alloc_bytes
    let hdr = Bih::t85(16, 16, 16, 0).to_bytes();
    let mut at_flood = hdr.to_vec();
    at_flood.reserve(100_000 * 8 + 2);
    for _ in 0..100_000 {
        at_flood.extend_from_slice(&[marker::ESC, marker::ATMOVE, 0, 0, 0, 0, 0, 0]);
    }
    // Without SDNORM:
    assert!(matches!(
        decode_bie_with_options(
            &at_flood,
            &DecodeLimits {
                max_alloc_bytes: 1024,
                ..DecodeLimits::default()
            },
            None,
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        decode_t85_strip(&at_flood, 16, 16),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));
    // With SDNORM:
    at_flood.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    assert!(matches!(
        decode_bie_with_options(
            &at_flood,
            &DecodeLimits {
                max_alloc_bytes: 1024,
                ..DecodeLimits::default()
            },
            None,
        ),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        decode_t85_strip(&at_flood, 16, 16),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // Unsorted ATMOVEs inside one SDE (exercises sort scratch accounting)
    let p32 = lcg_plane(32, 16, 123, 128);
    let mut unsorted_at = Bih::t85(32, 16, 16, 0).to_bytes().to_vec();
    unsorted_at.extend_from_slice(&[
        marker::ESC,
        marker::ATMOVE,
        0,
        0,
        0,
        8,
        4,
        0,
        marker::ESC,
        marker::ATMOVE,
        0,
        0,
        0,
        2,
        5,
        0,
    ]);
    let body = encode_bie(std::slice::from_ref(&p32), &{
        let mut c = EncodeConfig::t85(32, 16, 16, false, false);
        c.bih.mx = 8;
        c.at_moves = vec![
            AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 2,
                tx: 5,
                ty: 0,
            },
            AtMoveEvent {
                plane: 0,
                layer: 0,
                stripe: 0,
                y_at: 8,
                tx: 4,
                ty: 0,
            },
        ];
        c
    })
    .unwrap();
    // Skip BIH + the 2 sorted ATMOVEs (16 bytes) and splice our unsorted ATMOVEs
    unsorted_at.extend_from_slice(&body[20 + 16..]);
    assert_eq!(decode_bie(&unsorted_at).unwrap().planes[0], p32);
    assert_eq!(decode_t85_strip(&unsorted_at, 32, 16).unwrap(), p32.data);

    // 2. S1-T04-CONF-R2-001 / SPEC-S1T04-R2-001: valid narrow/tall L0=1 T.85 strips & VLENGTH edge cases
    for &(lw, lh, seed) in &[(8u32, 2000u32, 11u64), (64, 2000, 22), (1, 5000, 33)] {
        let pl = lcg_plane(lw, lh, seed, 64);
        let bie = encode_bie(
            std::slice::from_ref(&pl),
            &EncodeConfig::t85(lw, lh, 1, true, false),
        )
        .unwrap();
        assert_eq!(decode_t85_strip(&bie, lw, lh).unwrap(), pl.data);
        assert_eq!(decode_bie(&bie).unwrap().planes[0], pl);
    }

    // VLENGTH bombs in decode_t85_strip:
    // (a) 28B header bomb declaring yd=1_000_000 with VLENGTH=1 and l0=1, expected_height=16 + 500 SDNORMs
    let mut vlen_strip_flood = Bih::t85(8, 1_000_000, 1, options::VLENGTH)
        .to_bytes()
        .to_vec();
    for _ in 0..500 {
        vlen_strip_flood.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    }
    assert!(matches!(
        decode_t85_strip(&vlen_strip_flood, 8, 16),
        Err(JbigError::InvalidDimensions { .. })
    ));
    // (b) VLENGTH inter-SDE NEWLEN=8 right after stripe 1 (l0=5, yd=20)
    let p_16x8 = lcg_plane(16, 8, 55, 128);
    let two_s_16x8 = encode_bie(
        std::slice::from_ref(&p_16x8),
        &EncodeConfig::t85(16, 8, 5, false, false),
    )
    .unwrap();
    let mut inter_vlen_strip = two_s_16x8.clone();
    inter_vlen_strip[8..12].copy_from_slice(&20u32.to_be_bytes());
    inter_vlen_strip[19] |= options::VLENGTH;
    inter_vlen_strip.extend_from_slice(&[
        marker::ESC,
        marker::NEWLEN,
        0,
        0,
        0,
        8,
        marker::ESC,
        marker::ABORT,
    ]);
    assert_eq!(
        decode_t85_strip(&inter_vlen_strip, 16, 8).unwrap(),
        p_16x8.data
    );
    // (c) VLENGTH l0=20, yd=20 without NEWLEN rejected for expected_height=8 (y_start + h > exp_h)
    let mut no_nl_vlen = encode_t85_strip(&p_16x8.data, 16, 8, false, false).unwrap();
    no_nl_vlen[8..12].copy_from_slice(&20u32.to_be_bytes());
    no_nl_vlen[12..16].copy_from_slice(&20u32.to_be_bytes());
    no_nl_vlen[19] |= options::VLENGTH;
    assert!(matches!(
        decode_t85_strip(&no_nl_vlen, 16, 8),
        Err(JbigError::InvalidDimensions { .. })
    ));
    // (d) VLENGTH l0=5, yd=20 with NEWLEN=10 when expected_height=12 (breaks at top loop + yd != exp_h)
    let mut inter_vlen_wrong_h = two_s_16x8;
    inter_vlen_wrong_h[8..12].copy_from_slice(&20u32.to_be_bytes());
    inter_vlen_wrong_h[19] |= options::VLENGTH;
    inter_vlen_wrong_h.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 10]);
    assert!(matches!(
        decode_t85_strip(&inter_vlen_wrong_h, 16, 12),
        Err(JbigError::InvalidDimensions { .. })
    ));
    // (e) VLENGTH l0=20, yd=20 with ABORT right after stripe 0 hits post-SDE skip_inter_sde_markers err
    let mut post_sde_abort_vlen = no_nl_vlen;
    post_sde_abort_vlen.extend_from_slice(&[marker::ESC, marker::ABORT]);
    assert!(matches!(
        decode_t85_strip(&post_sde_abort_vlen, 16, 8),
        Err(JbigError::Aborted)
    ));

    // Inter-SDE NEWLEN cutting stripes in SEQ (axes[0] == Stripe) and SEQ|SMID (axes[1] == Stripe)
    for ord in [order::SEQ, order::SEQ | order::SMID] {
        let p_a = lcg_plane(16, 8, 61, 128);
        let p_b = lcg_plane(16, 8, 62, 128);
        let mut cfg = EncodeConfig::t82(16, 8, 2, 0, 0, 4, ord, 0);
        let mut bie = encode_bie(&[p_a.clone(), p_b.clone()], &cfg).unwrap();
        bie[8..12].copy_from_slice(&12u32.to_be_bytes());
        bie[19] |= options::VLENGTH;
        if ord == order::SEQ {
            bie.extend_from_slice(&[marker::ESC, marker::NEWLEN, 0, 0, 0, 8]);
        } else {
            // In Plane-major SEQ|SMID, splice NEWLEN=8 right after p=0's 2 stripes (so p=0 breaks mid, then p=1 runs 2 stripes)
            let mut sdn_positions = Vec::new();
            let mut i = 20usize;
            while i + 1 < bie.len() {
                if bie[i] == marker::ESC && bie[i + 1] == marker::SDNORM {
                    sdn_positions.push(i + 2);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            let splice_at = sdn_positions[1];
            bie.splice(
                splice_at..splice_at,
                [marker::ESC, marker::NEWLEN, 0, 0, 0, 8],
            );
        }
        let dec = decode_bie(&bie).unwrap();
        assert_eq!(dec.planes, vec![p_a, p_b]);
        let _ = &mut cfg;
    }

    // 3. PERF-S1T04-R2-001: mid-stripe ATMOVE with blank top, all-1 top, mixed content, & mx > 64
    {
        #[rustfmt::skip]
        const BAYER8: [[u8; 8]; 8] = [
            [ 0, 32,  8, 40,  2, 34, 10, 42],
            [48, 16, 56, 24, 50, 18, 58, 26],
            [12, 44,  4, 36, 14, 46,  6, 38],
            [60, 28, 52, 20, 62, 30, 54, 22],
            [ 3, 35, 11, 43,  1, 33,  9, 41],
            [51, 19, 59, 27, 49, 17, 57, 25],
            [15, 47,  7, 39, 13, 45,  5, 37],
            [63, 31, 55, 23, 61, 29, 53, 21],
        ];
        // (a) 256 blank rows above 8x8 Bayer in encode_t85_strip (1 stripe)
        let w = 256u32;
        let h = 384u32;
        let mut blank_top = jbig1_rs::BitPlane::new(w, h);
        for y in 256..h as usize {
            for x in 0..w as usize {
                let g = u8::try_from((x / 4 + y / 4) % 64).unwrap();
                if g > BAYER8[y & 7][x & 7] {
                    blank_top.set(x, y, 1);
                }
            }
        }
        let bie_blank_top = encode_t85_strip(&blank_top.data, w, h, true, false).unwrap();
        assert!(
            bie_blank_top
                .windows(2)
                .any(|w2| w2 == [marker::ESC, marker::ATMOVE]),
            "expected mid-stripe ATMOVE after 256 blank rows"
        );
        assert_eq!(
            decode_t85_strip(&bie_blank_top, w, h).unwrap(),
            blank_top.data
        );

        // (b) 160 all-1 rows above inverted non-periodic pattern -> must NOT emit ATMOVE on all-1 top
        let mut inv_top =
            jbig1_rs::BitPlane::from_raw(w, h, vec![0xFFu8; (w as usize / 8) * h as usize])
                .unwrap();
        let noise_bot = lcg_plane(w, h - 160, 777, 128);
        let stride = w as usize / 8;
        inv_top.data[160 * stride..].copy_from_slice(&noise_bot.data);
        let bie_inv_top = encode_t85_strip(&inv_top.data, w, h, true, false).unwrap();
        assert!(
            !bie_inv_top
                .windows(2)
                .any(|w2| w2 == [marker::ESC, marker::ATMOVE]),
            "must not emit ATMOVE from uniform all-1 top rows"
        );
        assert_eq!(decode_t85_strip(&bie_inv_top, w, h).unwrap(), inv_top.data);

        // (c) Bayer top (0..128) + diagonal line bottom (128..256) in 1 stripe -> switches to tx=8 then back to default!
        let mut bayer_to_diag = jbig1_rs::BitPlane::new(256, 256);
        for y in 0..128usize {
            for x in 0..256usize {
                let g = u8::try_from((x / 4 + y / 4) % 64).unwrap();
                if g > BAYER8[y & 7][x & 7] {
                    bayer_to_diag.set(x, y, 1);
                }
            }
        }
        for y in 128..256usize {
            for x in 0..256usize {
                if ((x + 2 * y) % 13) < 6 {
                    bayer_to_diag.set(x, y, 1);
                }
            }
        }
        let bie_b2d = encode_t85_strip(&bayer_to_diag.data, 256, 256, true, false).unwrap();
        assert_eq!(
            decode_t85_strip(&bie_b2d, 256, 256).unwrap(),
            bayer_to_diag.data
        );
        assert!(
            bie_b2d
                .windows(2)
                .filter(|&w2| w2 == [marker::ESC, marker::ATMOVE])
                .count()
                >= 2,
            "expected ATMOVE to tx=8 and reset back to default (0,0)"
        );

        // (d) Large mx = 96 with lag=48 (33..=56 fast horiz, non-aligned width) and lag=72 (>64 general AT)
        for (width_px, period, lrltwo) in
            [(253u32, 48usize, false), (253, 48, true), (253, 72, false)]
        {
            let mut p_big = jbig1_rs::BitPlane::new(width_px, 64);
            for y in 0..64usize {
                for x in 0..width_px as usize {
                    if ((x % period) + ((y * 7) % 11)) % 5 < 2 {
                        p_big.set(x, y, 1);
                    }
                }
            }
            let mut cfg = EncodeConfig::t85(width_px, 64, 64, true, lrltwo);
            cfg.bih.mx = 96;
            let bie = encode_bie(std::slice::from_ref(&p_big), &cfg).unwrap();
            assert_eq!(decode_bie(&bie).unwrap().planes[0], p_big);
        }

        // (e) Period-5 top -> Period-11 bottom in 1 stripe (lag-to-lag switch tx=-5 -> tx=-11),
        //     plus 1-row wide stripe (y == y_reset sampled) and 2-row non-uniform+uniform (n_sampled == 0)
        let mut p5_to_p11 = jbig1_rs::BitPlane::new(256, 256);
        for y in 0..128usize {
            for x in 0..256usize {
                if ((x % 5) < 2) ^ ((y & 1) == 1) {
                    p5_to_p11.set(x, y, 1);
                }
            }
        }
        for y in 128..256usize {
            for x in 0..256usize {
                if ((x % 11) < 5) ^ ((y & 1) == 1) {
                    p5_to_p11.set(x, y, 1);
                }
            }
        }
        let bie_5to11 = encode_t85_strip(&p5_to_p11.data, 256, 256, true, false).unwrap();
        assert_eq!(
            decode_t85_strip(&bie_5to11, 256, 256).unwrap(),
            p5_to_p11.data
        );
        assert!(
            bie_5to11
                .windows(2)
                .filter(|&w2| w2 == [marker::ESC, marker::ATMOVE])
                .count()
                >= 2,
            "expected tx=-5 -> tx=-11 lag-to-lag ATMOVE switch"
        );

        let one_row = lcg_plane(300, 1, 88, 128);
        let bie_1r = encode_t85_strip(&one_row.data, 300, 1, true, false).unwrap();
        assert_eq!(decode_t85_strip(&bie_1r, 300, 1).unwrap(), one_row.data);

        let mut two_row_empty = lcg_plane(64, 2, 91, 128);
        for x in 0..64usize {
            two_row_empty.set(x, 1, 0);
        }
        let bie_2r = encode_t85_strip(&two_row_empty.data, 64, 2, false, false).unwrap();
        assert_eq!(
            decode_t85_strip(&bie_2r, 64, 2).unwrap(),
            two_row_empty.data
        );
    }
}

#[test]
fn round3_safety_vlength_pixel_cap_template_extremes_and_qm_poison() {
    // SAFE-S1T04-R3-001: crafted 22-byte 32768x32768 VLENGTH=1 BIE rejects immediately before BitPlane alloc
    let mut bie_32k = Bih::t85(32768, 32768, 32768, options::VLENGTH)
        .to_bytes()
        .to_vec();
    bie_32k.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    assert_eq!(bie_32k.len(), 22);
    assert!(matches!(
        decode_t85_strip(&bie_32k, 32768, 32768),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));
    assert!(matches!(
        decode_bie(&bie_32k),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    let mut bie_wide = Bih::t85(16_777_216, 128, 128, options::VLENGTH)
        .to_bytes()
        .to_vec();
    bie_wide.extend_from_slice(&[marker::ESC, marker::SDNORM]);
    assert!(matches!(
        decode_t85_strip(&bie_wide, 16_777_216, 128),
        Err(JbigError::AllocationLimitExceeded { .. })
    ));

    // SAFE-S1T04-R3-002 (1): extreme coordinates on public template helpers never panic
    let plane = lcg_plane(8, 8, 7, 128);
    let low = reduce_resolution(&plane);
    let dp = DpTable::default_table();
    let at_def = AtOffset::default();
    let at_2 = AtOffset::default_base(true);
    for &(x, y) in &[
        (usize::MAX, usize::MAX),
        (usize::MAX, 0),
        (0, usize::MAX),
        (isize::MAX.cast_unsigned(), isize::MAX.cast_unsigned()),
        (isize::MIN.cast_unsigned(), isize::MIN.cast_unsigned()),
        (isize::MAX.cast_unsigned(), 0),
        (0, isize::MIN.cast_unsigned()),
    ] {
        assert_eq!(context_3line(&plane, x, y, 0, at_def), 0);
        assert_eq!(context_2line(&plane, x, y, 0, at_2), 0);
        assert_eq!(
            context_differential(&plane, &low, x, y, 0, at_def),
            (((y & 1) << 1) | (x & 1)) << 10
        );
        let _ = dp.predict(&plane, &low, x, y);
        let _ = dp.predict_in_stripe(&plane, &low, x, y, 0);
    }
    for &(lx, ly) in &[
        (isize::MAX, 0isize),
        (isize::MIN, 0),
        (0, isize::MAX),
        (0, isize::MIN),
        (isize::MAX, isize::MAX),
        (isize::MIN, isize::MIN),
    ] {
        assert_eq!(low_3x3_is_uniform(&low, lx, ly), Some(0));
    }

    // SAFE-S1T04-R3-002 (2): QmDecoder::decode_bit after ByteSource Err mid-renormd returns Err instead of panicking
    let mut e = QmEncoder::new();
    let mut ce = Context::default();
    for _ in 0..8 {
        e.encode_bit(&mut ce, 1);
    }
    e.flush();
    let coded = e.into_bytes();
    let mut fs = FailingSource {
        data: coded,
        pos: 0,
        fail_at: 2,
    };
    let mut dec = QmDecoder::new();
    dec.init(&mut fs).unwrap();
    let mut dc = Context::default();
    assert!(matches!(
        dec.decode_bit(&mut fs, &mut dc),
        Err(JbigError::Aborted)
    ));
    // Subsequent decode_bit must cleanly return Err rather than underflowing `self.a -= lsz`.
    assert!(matches!(
        dec.decode_bit(&mut fs, &mut dc),
        Err(JbigError::InvalidInput(_))
    ));
}

#[test]
fn round3_spec_and_conformance_pscd_markers_trailing_and_repeated_newlen() {
    let p = lcg_plane(32, 16, 42, 110);
    let base_t85 = encode_t85_strip(&p.data, 32, 16, true, false).unwrap();

    // SPEC-S1T04-R3-001: trailing 0x00 bytes before SDNORM are allowed; non-zero leftover bytes are rejected
    let mut pad_00 = base_t85.clone();
    pad_00.splice(pad_00.len() - 2..pad_00.len() - 2, [0x00, 0x00]);
    assert_eq!(decode_t85_strip(&pad_00, 32, 16).unwrap(), p.data);
    assert_eq!(decode_bie(&pad_00).unwrap().planes[0], p);

    let mut pad_nz = base_t85.clone();
    pad_nz.splice(pad_nz.len() - 2..pad_nz.len() - 2, [0x00, 0x5A]);
    assert!(matches!(
        decode_t85_strip(&pad_nz, 32, 16),
        Err(JbigError::TrailingData(_))
    ));
    assert!(matches!(
        decode_bie(&pad_nz),
        Err(JbigError::TrailingData(_))
    ));

    // Also test non-zero trailing PSCD bytes in d=1 differential stripe (`decode_bie_with_options`)
    let cfg_d1 = EncodeConfig::t82(32, 16, 1, 0, 1, 16, 0, options::TPBON | options::TPDON);
    let mut d1_nz = encode_bie(std::slice::from_ref(&p), &cfg_d1).unwrap();
    d1_nz.splice(d1_nz.len() - 2..d1_nz.len() - 2, [0x7F; 4]);
    assert!(matches!(
        decode_bie(&d1_nz),
        Err(JbigError::TrailingData(_))
    ));

    // S1-T04-CONF-R3-001: mid-PSCD spliced ATMOVE / COMMENT / NEWLEN / ABORT / invalid marker rejected,
    // and ATMOVE after PSCD rejected.
    let mid = 20 + (base_t85.len() - 22) / 2;
    for &(marker_code, seg) in &[
        (
            marker::ATMOVE,
            &[marker::ESC, marker::ATMOVE, 0, 0, 0, 2, 3, 0][..],
        ),
        (
            marker::COMMENT,
            &[marker::ESC, marker::COMMENT, 0, 0, 0, 2, b'h', b'i'],
        ),
    ] {
        let mut s = base_t85.clone();
        s.splice(mid..mid, seg.iter().copied());
        assert!(
            matches!(
                decode_t85_strip(&s, 32, 16),
                Err(JbigError::UnexpectedMarker { marker: m, .. }) if m == marker_code
            ),
            "expected UnexpectedMarker for mid-PSCD marker 0x{marker_code:02x}"
        );
        assert!(decode_bie(&s).is_err());
    }
    // ATMOVE right after PSCD before SDNORM is also rejected
    let mut atm_after = base_t85.clone();
    atm_after.splice(
        atm_after.len() - 2..atm_after.len() - 2,
        [marker::ESC, marker::ATMOVE, 0, 0, 0, 2, 3, 0],
    );
    assert!(matches!(
        decode_t85_strip(&atm_after, 32, 16),
        Err(JbigError::UnexpectedMarker {
            marker: marker::ATMOVE,
            ..
        })
    ));
    // Post-PSCD marker followed by ATMOVE / ABORT / InvalidMarker / lone ESC / EOF
    for (suffix, check_err) in [
        (
            vec![marker::ESC, marker::ATMOVE, 0, 0, 0, 2, 3, 0],
            "atmove",
        ),
        (vec![marker::ESC, marker::ABORT], "abort"),
        (vec![marker::ESC, marker::RESERVE], "reserve"),
        (vec![marker::ESC], "trunc"),
        (vec![], "eof"),
    ] {
        let mut s = base_t85.clone();
        s.truncate(s.len() - 2);
        s.extend_from_slice(&[marker::ESC, marker::COMMENT, 0, 0, 0, 1, b'z']);
        s.extend_from_slice(&suffix);
        let err = decode_t85_strip(&s, 32, 16).unwrap_err();
        match check_err {
            "atmove" => assert!(matches!(
                err,
                JbigError::UnexpectedMarker {
                    marker: marker::ATMOVE,
                    ..
                }
            )),
            "abort" => assert!(matches!(err, JbigError::Aborted)),
            "reserve" => assert!(matches!(err, JbigError::InvalidMarker(marker::RESERVE))),
            "trunc" => assert!(matches!(err, JbigError::TruncatedInput { .. })),
            _ => assert!(matches!(err, JbigError::MissingStripeTerminator)),
        }
    }
    // Mid-PSCD NEWLEN (with VLENGTH=1) rejected
    let mut vlen_mid = base_t85.clone();
    vlen_mid[8..12].copy_from_slice(&32u32.to_be_bytes());
    vlen_mid[19] |= options::VLENGTH;
    vlen_mid.splice(mid..mid, [marker::ESC, marker::NEWLEN, 0, 0, 0, 16]);
    assert!(matches!(
        decode_t85_strip(&vlen_mid, 32, 16),
        Err(JbigError::UnexpectedMarker {
            marker: marker::NEWLEN,
            ..
        })
    ));

    // S1-T04-CONF-R3-002: repeated NEWLEN (last wins) in single-layer streaming (`decode_t85_strip`) and `decode_bie`
    let mut rep_nl = encode_bie(
        std::slice::from_ref(&p),
        &EncodeConfig::t85(32, 16, 8, true, false),
    )
    .unwrap();
    rep_nl[8..12].copy_from_slice(&40u32.to_be_bytes());
    rep_nl[19] |= options::VLENGTH;
    rep_nl.splice(
        rep_nl.len() - 2..rep_nl.len() - 2,
        [
            marker::ESC,
            marker::NEWLEN,
            0,
            0,
            0,
            24,
            marker::ESC,
            marker::NEWLEN,
            0,
            0,
            0,
            16,
        ],
    );
    assert_eq!(decode_t85_strip(&rep_nl, 32, 16).unwrap(), p.data);
    let rep_dec = decode_bie(&rep_nl).unwrap();
    assert_eq!(rep_dec.height, 16);
    assert_eq!(rep_dec.planes[0], p);
}
