// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ITU-T T.81 §H lossless JPEG (`SOF3`) encoding and decoding (`2..=16`-bit,
//! predictors `1..=7`, point transform `Pt`, restart markers, and multi-component MCUs).

use std::borrow::Cow;

use crate::error::{JpegError, Result, try_vec};
use crate::huffman::{BitReader, BitWriter, HuffDecodeTable, HuffEncodeTable, LosslessFastLut};
use crate::markers::{FrameHeader, ScanHeader};

const DIFF_CAT_U8: [u8; 1021] = {
    let mut t = [0u8; 1021];
    let mut i = 0usize;
    while i < 1021 {
        let diff = (i as i32) - 510;
        let abs = diff.unsigned_abs();
        t[i] = if abs == 0 {
            0
        } else {
            (32 - abs.leading_zeros()) as u8
        };
        i += 1;
    }
    t
};

#[inline]
fn cat_u8_diff(diff: i32) -> usize {
    usize::from(DIFF_CAT_U8[(diff + 510) as usize])
}

/// Fast 8-bit interleaved (`nc == 1` or `3`, `1x1`, `pt == 0`, `ri == 0`) frequency counter.
pub(crate) fn count_lossless_freqs_u8_interleaved(
    pixels: &[u8],
    w: usize,
    h: usize,
    nc: usize,
    psv: u8,
    freqs: &mut [[u64; 257]; 2],
) {
    debug_assert!(w > 0 && h > 0);
    if nc == 1 {
        let f = &mut freqs[0];
        f[cat_u8_diff(i32::from(pixels[0]) - 128)] += 1;
        let row0 = &pixels[..w];
        for x in 1..w {
            f[cat_u8_diff(i32::from(row0[x]) - i32::from(row0[x - 1]))] += 1;
        }
        macro_rules! count_u8_1c {
            ($calc:expr) => {
                for y in 1..h {
                    let prev = &pixels[(y - 1) * w..y * w];
                    let cur = &pixels[y * w..(y + 1) * w];
                    let mut ra = i32::from(cur[0]);
                    let mut rc = i32::from(prev[0]);
                    f[cat_u8_diff(ra - rc)] += 1;
                    for (&rb_u, &s_u) in prev[1..].iter().zip(&cur[1..]) {
                        let rb = i32::from(rb_u);
                        let s = i32::from(s_u);
                        let px = $calc(ra, rb, rc);
                        f[cat_u8_diff(s - px)] += 1;
                        ra = s;
                        rc = rb;
                    }
                }
            };
        }
        match psv {
            1 => count_u8_1c!(|ra, _, _| ra),
            2 => count_u8_1c!(|_, rb, _| rb),
            3 => count_u8_1c!(|_, _, rc| rc),
            4 => count_u8_1c!(|ra, rb, rc| ra + rb - rc),
            5 => count_u8_1c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
            6 => count_u8_1c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
            _ => count_u8_1c!(|ra, rb, _| (ra + rb) >> 1),
        }
        return;
    }

    // nc == 3 interleaved: component 0 -> freqs[0], components 1 & 2 -> freqs[1].
    let (f0_sl, f1_sl) = freqs.split_at_mut(1);
    let f0 = &mut f0_sl[0];
    let f1 = &mut f1_sl[0];
    let stride = w * 3;
    let row0 = &pixels[..stride];
    let mut ra0 = i32::from(row0[0]);
    let mut ra1 = i32::from(row0[1]);
    let mut ra2 = i32::from(row0[2]);
    f0[cat_u8_diff(ra0 - 128)] += 1;
    f1[cat_u8_diff(ra1 - 128)] += 1;
    f1[cat_u8_diff(ra2 - 128)] += 1;
    for px in row0[3..].chunks_exact(3) {
        let s0 = i32::from(px[0]);
        let s1 = i32::from(px[1]);
        let s2 = i32::from(px[2]);
        f0[cat_u8_diff(s0 - ra0)] += 1;
        f1[cat_u8_diff(s1 - ra1)] += 1;
        f1[cat_u8_diff(s2 - ra2)] += 1;
        ra0 = s0;
        ra1 = s1;
        ra2 = s2;
    }

    macro_rules! count_u8_3c {
        ($calc:expr) => {
            for y in 1..h {
                let prev = &pixels[(y - 1) * stride..y * stride];
                let cur = &pixels[y * stride..(y + 1) * stride];
                let mut ra0 = i32::from(cur[0]);
                let mut ra1 = i32::from(cur[1]);
                let mut ra2 = i32::from(cur[2]);
                let mut rc0 = i32::from(prev[0]);
                let mut rc1 = i32::from(prev[1]);
                let mut rc2 = i32::from(prev[2]);
                f0[cat_u8_diff(ra0 - rc0)] += 1;
                f1[cat_u8_diff(ra1 - rc1)] += 1;
                f1[cat_u8_diff(ra2 - rc2)] += 1;
                for (p_px, c_px) in prev[3..].chunks_exact(3).zip(cur[3..].chunks_exact(3)) {
                    let rb0 = i32::from(p_px[0]);
                    let rb1 = i32::from(p_px[1]);
                    let rb2 = i32::from(p_px[2]);
                    let s0 = i32::from(c_px[0]);
                    let s1 = i32::from(c_px[1]);
                    let s2 = i32::from(c_px[2]);
                    f0[cat_u8_diff(s0 - $calc(ra0, rb0, rc0))] += 1;
                    f1[cat_u8_diff(s1 - $calc(ra1, rb1, rc1))] += 1;
                    f1[cat_u8_diff(s2 - $calc(ra2, rb2, rc2))] += 1;
                    ra0 = s0;
                    ra1 = s1;
                    ra2 = s2;
                    rc0 = rb0;
                    rc1 = rb1;
                    rc2 = rb2;
                }
            }
        };
    }

    match psv {
        1 => count_u8_3c!(|ra, _, _| ra),
        2 => count_u8_3c!(|_, rb, _| rb),
        3 => count_u8_3c!(|_, _, rc| rc),
        4 => count_u8_3c!(|ra, rb, rc| ra + rb - rc),
        5 => count_u8_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => count_u8_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => count_u8_3c!(|ra, rb, _| (ra + rb) >> 1),
    }
}

/// Fast 8-bit interleaved (`nc == 1` or `3`, `1x1`, `pt == 0`, `ri == 0`) entropy encoder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lossless_u8_interleaved(
    pixels: &[u8],
    w: usize,
    h: usize,
    nc: usize,
    psv: u8,
    tbl0: &HuffEncodeTable,
    tbl1: &HuffEncodeTable,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    debug_assert!(w > 0 && h > 0);
    let lut0 = LosslessFastLut::from_table(tbl0);
    let mut writer = BitWriter::new_bounded(out, max_out_len);

    macro_rules! emit_lut {
        ($lut:expr, $diff:expr) => {{
            let entry = $lut.lookup_diff($diff);
            if entry == 0 {
                return Err(JpegError::InvalidHuffmanCode);
            }
            writer.write_raw_bits_u32(entry >> 5, (entry & 31) as u8)?;
        }};
    }

    if nc == 1 {
        emit_lut!(lut0, i32::from(pixels[0]) - 128);
        let row0 = &pixels[..w];
        let mut ra = i32::from(row0[0]);
        for &s_u in &row0[1..] {
            let s = i32::from(s_u);
            emit_lut!(lut0, s - ra);
            ra = s;
        }
        macro_rules! write_u8_1c {
            ($calc:expr) => {
                for y in 1..h {
                    let prev = &pixels[(y - 1) * w..y * w];
                    let cur = &pixels[y * w..(y + 1) * w];
                    let mut ra = i32::from(cur[0]);
                    let mut rc = i32::from(prev[0]);
                    emit_lut!(lut0, ra - rc);
                    for (&rb_u, &s_u) in prev[1..].iter().zip(&cur[1..]) {
                        let rb = i32::from(rb_u);
                        let s = i32::from(s_u);
                        emit_lut!(lut0, s - $calc(ra, rb, rc));
                        ra = s;
                        rc = rb;
                    }
                }
            };
        }
        match psv {
            1 => write_u8_1c!(|ra, _, _| ra),
            2 => write_u8_1c!(|_, rb, _| rb),
            3 => write_u8_1c!(|_, _, rc| rc),
            4 => write_u8_1c!(|ra, rb, rc| ra + rb - rc),
            5 => write_u8_1c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
            6 => write_u8_1c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
            _ => write_u8_1c!(|ra, rb, _| (ra + rb) >> 1),
        }
        return writer.flush_ones();
    }

    let lut1 = LosslessFastLut::from_table(tbl1);
    let stride = w * 3;
    let row0 = &pixels[..stride];
    let mut ra0 = i32::from(row0[0]);
    let mut ra1 = i32::from(row0[1]);
    let mut ra2 = i32::from(row0[2]);
    emit_lut!(lut0, ra0 - 128);
    emit_lut!(lut1, ra1 - 128);
    emit_lut!(lut1, ra2 - 128);
    for px in row0[3..].chunks_exact(3) {
        let s0 = i32::from(px[0]);
        let s1 = i32::from(px[1]);
        let s2 = i32::from(px[2]);
        emit_lut!(lut0, s0 - ra0);
        emit_lut!(lut1, s1 - ra1);
        emit_lut!(lut1, s2 - ra2);
        ra0 = s0;
        ra1 = s1;
        ra2 = s2;
    }

    macro_rules! write_u8_3c {
        ($calc:expr) => {
            for y in 1..h {
                let prev = &pixels[(y - 1) * stride..y * stride];
                let cur = &pixels[y * stride..(y + 1) * stride];
                let mut ra0 = i32::from(cur[0]);
                let mut ra1 = i32::from(cur[1]);
                let mut ra2 = i32::from(cur[2]);
                let mut rc0 = i32::from(prev[0]);
                let mut rc1 = i32::from(prev[1]);
                let mut rc2 = i32::from(prev[2]);
                emit_lut!(lut0, ra0 - rc0);
                emit_lut!(lut1, ra1 - rc1);
                emit_lut!(lut1, ra2 - rc2);
                for (p_px, c_px) in prev[3..].chunks_exact(3).zip(cur[3..].chunks_exact(3)) {
                    let rb0 = i32::from(p_px[0]);
                    let rb1 = i32::from(p_px[1]);
                    let rb2 = i32::from(p_px[2]);
                    let s0 = i32::from(c_px[0]);
                    let s1 = i32::from(c_px[1]);
                    let s2 = i32::from(c_px[2]);
                    emit_lut!(lut0, s0 - $calc(ra0, rb0, rc0));
                    emit_lut!(lut1, s1 - $calc(ra1, rb1, rc1));
                    emit_lut!(lut1, s2 - $calc(ra2, rb2, rc2));
                    ra0 = s0;
                    ra1 = s1;
                    ra2 = s2;
                    rc0 = rb0;
                    rc1 = rb1;
                    rc2 = rb2;
                }
            }
        };
    }

    match psv {
        1 => write_u8_3c!(|ra, _, _| ra),
        2 => write_u8_3c!(|_, rb, _| rb),
        3 => write_u8_3c!(|_, _, rc| rc),
        4 => write_u8_3c!(|ra, rb, rc| ra + rb - rc),
        5 => write_u8_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => write_u8_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => write_u8_3c!(|ra, rb, _| (ra + rb) >> 1),
    }
    writer.flush_ones()
}

/// Fast direct-to-interleaved 8-bit `SOF3` lossless decode (`nc == 1` or `3`, `1x1`, `pt == 0`, `ri == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lossless_u8_interleaved(
    data: &[u8],
    scan_start: usize,
    w: usize,
    h: usize,
    nc: usize,
    psv: u8,
    tbls: &[&HuffDecodeTable; 3],
    strict: bool,
    warnings: &mut usize,
    out: &mut [u8],
) -> Result<(usize, Option<u8>)> {
    let mut reader = BitReader::new(data, scan_start).with_conceal(!strict);
    debug_assert!(w > 0 && h > 0);
    let mut bc = reader.cache();

    if nc == 1 {
        let t0 = tbls[0];
        let row0 = &mut out[..w];
        let mut ra = (128 + reader.decode_diff_cached(&mut bc, t0)?) as u8;
        row0[0] = ra;
        for dst in &mut row0[1..] {
            ra = (i32::from(ra) + reader.decode_diff_cached(&mut bc, t0)?) as u8;
            *dst = ra;
        }
        *warnings += reader.take_bad_huff_warnings();
        if reader.hit_eof() {
            *warnings += 1;
            if h > 1 {
                out[w..].fill(128);
            }
            reader.commit(bc);
            return Ok((reader.position(), None));
        }
        macro_rules! dec_u8_1c {
            ($calc:expr) => {
                for y in 1..h {
                    let (upper, lower) = out.split_at_mut(y * w);
                    let prev = &upper[(y - 1) * w..y * w];
                    let cur = &mut lower[..w];
                    let mut rc = i32::from(prev[0]);
                    let mut ra = (rc + reader.decode_diff_cached(&mut bc, t0)?) as u8;
                    cur[0] = ra;
                    for (&rb_u, dst) in prev[1..].iter().zip(&mut cur[1..]) {
                        let rb = i32::from(rb_u);
                        let px = $calc(i32::from(ra), rb, rc);
                        ra = (px + reader.decode_diff_cached(&mut bc, t0)?) as u8;
                        *dst = ra;
                        rc = rb;
                    }
                    *warnings += reader.take_bad_huff_warnings();
                    if reader.hit_eof() {
                        *warnings += 1;
                        if y + 1 < h {
                            out[(y + 1) * w..].fill(128);
                        }
                        reader.commit(bc);
                        return Ok((reader.position(), None));
                    }
                }
            };
        }
        match psv {
            1 => dec_u8_1c!(|ra, _, _| ra),
            2 => dec_u8_1c!(|_, rb, _| rb),
            3 => dec_u8_1c!(|_, _, rc| rc),
            4 => dec_u8_1c!(|ra, rb, rc| ra + rb - rc),
            5 => dec_u8_1c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
            6 => dec_u8_1c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
            _ => dec_u8_1c!(|ra, rb, _| (ra + rb) >> 1),
        }
        reader.commit(bc);
        let next = reader.finish_scan();
        return Ok((reader.position(), next));
    }

    let (t0, t1, t2) = (tbls[0], tbls[1], tbls[2]);
    let stride = w * 3;
    let row0 = &mut out[..stride];
    let mut ra0 = (128 + reader.decode_diff_cached(&mut bc, t0)?) as u8;
    let mut ra1 = (128 + reader.decode_diff_cached(&mut bc, t1)?) as u8;
    let mut ra2 = (128 + reader.decode_diff_cached(&mut bc, t2)?) as u8;
    row0[0] = ra0;
    row0[1] = ra1;
    row0[2] = ra2;
    for dst in row0[3..].chunks_exact_mut(3) {
        ra0 = (i32::from(ra0) + reader.decode_diff_cached(&mut bc, t0)?) as u8;
        ra1 = (i32::from(ra1) + reader.decode_diff_cached(&mut bc, t1)?) as u8;
        ra2 = (i32::from(ra2) + reader.decode_diff_cached(&mut bc, t2)?) as u8;
        dst[0] = ra0;
        dst[1] = ra1;
        dst[2] = ra2;
    }
    *warnings += reader.take_bad_huff_warnings();
    if reader.hit_eof() {
        *warnings += 1;
        if h > 1 {
            out[stride..].fill(128);
        }
        reader.commit(bc);
        return Ok((reader.position(), None));
    }

    macro_rules! dec_u8_3c {
        ($calc:expr) => {
            for y in 1..h {
                let (upper, lower) = out.split_at_mut(y * stride);
                let prev = &upper[(y - 1) * stride..y * stride];
                let cur = &mut lower[..stride];
                let mut rc0 = i32::from(prev[0]);
                let mut rc1 = i32::from(prev[1]);
                let mut rc2 = i32::from(prev[2]);
                let mut ra0 = (rc0 + reader.decode_diff_cached(&mut bc, t0)?) as u8;
                let mut ra1 = (rc1 + reader.decode_diff_cached(&mut bc, t1)?) as u8;
                let mut ra2 = (rc2 + reader.decode_diff_cached(&mut bc, t2)?) as u8;
                cur[0] = ra0;
                cur[1] = ra1;
                cur[2] = ra2;
                for (p_px, c_px) in prev[3..].chunks_exact(3).zip(cur[3..].chunks_exact_mut(3)) {
                    let rb0 = i32::from(p_px[0]);
                    let rb1 = i32::from(p_px[1]);
                    let rb2 = i32::from(p_px[2]);
                    let d0 = reader.decode_diff_cached(&mut bc, t0)?;
                    let d1 = reader.decode_diff_cached(&mut bc, t1)?;
                    let d2 = reader.decode_diff_cached(&mut bc, t2)?;
                    ra0 = ($calc(i32::from(ra0), rb0, rc0) + d0) as u8;
                    ra1 = ($calc(i32::from(ra1), rb1, rc1) + d1) as u8;
                    ra2 = ($calc(i32::from(ra2), rb2, rc2) + d2) as u8;
                    c_px[0] = ra0;
                    c_px[1] = ra1;
                    c_px[2] = ra2;
                    rc0 = rb0;
                    rc1 = rb1;
                    rc2 = rb2;
                }
                *warnings += reader.take_bad_huff_warnings();
                if reader.hit_eof() {
                    *warnings += 1;
                    if y + 1 < h {
                        out[(y + 1) * stride..].fill(128);
                    }
                    reader.commit(bc);
                    return Ok((reader.position(), None));
                }
            }
        };
    }

    match psv {
        1 => dec_u8_3c!(|ra, _, _| ra),
        2 => dec_u8_3c!(|_, rb, _| rb),
        3 => dec_u8_3c!(|_, _, rc| rc),
        4 => dec_u8_3c!(|ra, rb, rc| ra + rb - rc),
        5 => dec_u8_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => dec_u8_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => dec_u8_3c!(|ra, rb, _| (ra + rb) >> 1),
    }

    reader.commit(bc);
    let next = reader.finish_scan();
    Ok((reader.position(), next))
}

/// Compute ITU-T T.81 Table H.1 lossless prediction value.
#[inline]
#[allow(clippy::too_many_arguments)]
fn predict_sample(
    plane: &[u16],
    plane_w: usize,
    x: usize,
    y: usize,
    psv: u8,
    first_in_restart: bool,
    in_restart_first_line: bool,
    default_pred: i32,
) -> i32 {
    if first_in_restart {
        return default_pred;
    }
    if in_restart_first_line || y == 0 {
        debug_assert!(x > 0);
        return i32::from(plane[y * plane_w + x - 1]);
    }
    if x == 0 {
        return i32::from(plane[(y - 1) * plane_w]);
    }
    let ra = i32::from(plane[y * plane_w + x - 1]);
    let rb = i32::from(plane[(y - 1) * plane_w + x]);
    let rc = i32::from(plane[(y - 1) * plane_w + x - 1]);
    predict_interior(psv, ra, rb, rc)
}

#[inline]
const fn predict_interior(psv: u8, ra: i32, rb: i32, rc: i32) -> i32 {
    match psv {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        _ => (ra + rb) >> 1,
    }
}

/// Fast single-component frequency counting (`ns == 1, ri == 0`) with hoisted predictor.
fn count_lossless_freqs_single(
    plane: &[u16],
    w: usize,
    h: usize,
    psv: u8,
    default_pred: i32,
    freq: &mut [u64; 257],
) {
    debug_assert!(w > 0 && h > 0);
    // Row 0: x = 0 uses default_pred, x >= 1 uses Ra.
    let diff0 = (i32::from(plane[0]) - default_pred) as i16;
    let (cat0, _) = BitWriter::encode_category_bits(i32::from(diff0));
    freq[usize::from(cat0)] += 1;
    let row0 = &plane[..w];
    for x in 1..w {
        let diff = (i32::from(row0[x]) - i32::from(row0[x - 1])) as i16;
        let (cat, _) = BitWriter::encode_category_bits(i32::from(diff));
        freq[usize::from(cat)] += 1;
    }

    macro_rules! count_rows {
        ($calc:expr) => {
            for y in 1..h {
                let prev = &plane[(y - 1) * w..y * w];
                let cur = &plane[y * w..(y + 1) * w];
                let diff_edge = (i32::from(cur[0]) - i32::from(prev[0])) as i16;
                let (cat_edge, _) = BitWriter::encode_category_bits(i32::from(diff_edge));
                freq[usize::from(cat_edge)] += 1;
                for x in 1..w {
                    let ra = i32::from(cur[x - 1]);
                    let rb = i32::from(prev[x]);
                    let rc = i32::from(prev[x - 1]);
                    let px = $calc(ra, rb, rc);
                    let diff = (i32::from(cur[x]) - px) as i16;
                    let (cat, _) = BitWriter::encode_category_bits(i32::from(diff));
                    freq[usize::from(cat)] += 1;
                }
            }
        };
    }

    match psv {
        1 => count_rows!(|ra, _, _| ra),
        2 => count_rows!(|_, rb, _| rb),
        3 => count_rows!(|_, _, rc| rc),
        4 => count_rows!(|ra, rb, rc| ra + rb - rc),
        5 => count_rows!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => count_rows!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => count_rows!(|ra, rb, _| (ra + rb) >> 1),
    }
}

/// Fast single-component entropy writing (`ns == 1, ri == 0`) with hoisted predictor.
#[allow(clippy::too_many_arguments)]
fn write_lossless_single(
    plane: &[u16],
    w: usize,
    h: usize,
    psv: u8,
    default_pred: i32,
    tbl: &HuffEncodeTable,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    debug_assert!(w > 0 && h > 0);
    let mut writer = BitWriter::new_bounded(out, max_out_len);
    let emit = |w: &mut BitWriter<'_>, diff: i16| -> Result<()> {
        let (cat, extra) = BitWriter::encode_category_bits(i32::from(diff));
        let extra_len = if cat == 16 { 0 } else { cat };
        w.write_huff_and_bits(tbl, cat, extra, extra_len)
    };

    emit(&mut writer, (i32::from(plane[0]) - default_pred) as i16)?;
    let row0 = &plane[..w];
    for x in 1..w {
        emit(
            &mut writer,
            (i32::from(row0[x]) - i32::from(row0[x - 1])) as i16,
        )?;
    }

    macro_rules! write_rows {
        ($calc:expr) => {
            for y in 1..h {
                let prev = &plane[(y - 1) * w..y * w];
                let cur = &plane[y * w..(y + 1) * w];
                emit(&mut writer, (i32::from(cur[0]) - i32::from(prev[0])) as i16)?;
                for x in 1..w {
                    let ra = i32::from(cur[x - 1]);
                    let rb = i32::from(prev[x]);
                    let rc = i32::from(prev[x - 1]);
                    let px = $calc(ra, rb, rc);
                    emit(&mut writer, (i32::from(cur[x]) - px) as i16)?;
                }
            }
        };
    }

    match psv {
        1 => write_rows!(|ra, _, _| ra),
        2 => write_rows!(|_, rb, _| rb),
        3 => write_rows!(|_, _, rc| rc),
        4 => write_rows!(|ra, rb, rc| ra + rb - rc),
        5 => write_rows!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => write_rows!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => write_rows!(|ra, rb, _| (ra + rb) >> 1),
    }
    writer.flush_ones()
}

type ShiftedPlanes<'a> = (Vec<Cow<'a, [u16]>>, Vec<(usize, usize)>);

/// Build shifted (and optionally edge-padded) component planes for lossless encoding.
fn prepare_lossless_encode_planes<'a>(
    planes: &'a [Cow<'a, [u16]>],
    plane_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    mcus_x: usize,
    mcus_y: usize,
) -> ShiftedPlanes<'a> {
    let ns = scan.components.len();
    let pt = scan.al;
    let mut out_planes: Vec<Cow<'a, [u16]>> = Vec::with_capacity(planes.len());
    let mut out_dims: Vec<(usize, usize)> = Vec::with_capacity(planes.len());

    for (comp_idx, p) in planes.iter().enumerate() {
        let (cw, ch) = plane_dims[comp_idx];
        let comp = &frame.components[comp_idx];
        let (pw, ph) = if ns > 1 {
            (
                mcus_x * usize::from(comp.h_samp),
                mcus_y * usize::from(comp.v_samp),
            )
        } else {
            (cw, ch)
        };
        if pw == cw && ph == ch {
            if pt == 0 {
                out_planes.push(Cow::Borrowed(p.as_ref()));
            } else {
                out_planes.push(Cow::Owned(p.iter().map(|&s| s >> pt).collect()));
            }
            out_dims.push((cw, ch));
        } else {
            let mut padded = vec![0u16; pw * ph];
            for py in 0..ph {
                let sy = py.min(ch - 1);
                for px in 0..pw {
                    let sx = px.min(cw - 1);
                    padded[py * pw + px] = p[sy * cw + sx] >> pt;
                }
            }
            out_planes.push(Cow::Owned(padded));
            out_dims.push((pw, ph));
        }
    }
    (out_planes, out_dims)
}

/// Encode a single `SOF3` lossless scan into `out`, or count Huffman frequencies if `freq_out`
/// is provided.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lossless_scan(
    planes: &[Cow<'_, [u16]>],
    plane_dims: &[(usize, usize)],
    frame: &FrameHeader,
    scan: &ScanHeader,
    restart_interval: u16,
    huff_tables: Option<&[&HuffEncodeTable]>,
    mut freq_out: Option<&mut [[u64; 257]]>,
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<()> {
    let precision = frame.precision;
    let psv = scan.ss;
    let pt = scan.al;

    let eff_bits = precision - pt;
    let default_pred = 1i32 << (eff_bits - 1);
    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);

    let ns = scan.components.len();
    let (mcus_x, mcus_y) = if ns == 1 {
        plane_dims[scan.components[0].comp_idx]
    } else {
        (
            usize::from(frame.width).div_ceil(usize::from(max_h)),
            usize::from(frame.height).div_ceil(usize::from(max_v)),
        )
    };
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);

    let (work_planes, work_dims) =
        prepare_lossless_encode_planes(planes, plane_dims, frame, scan, mcus_x, mcus_y);

    // Fast unguarded path for single-component lossless without restarts.
    if ns == 1 && ri == 0 {
        let sc = &scan.components[0];
        let plane = work_planes[sc.comp_idx].as_ref();
        let (cw, ch) = work_dims[sc.comp_idx];
        if let Some(freqs) = freq_out.as_mut() {
            let tbl_idx = usize::from(sc.dc_tbl_no).min(freqs.len() - 1);
            count_lossless_freqs_single(plane, cw, ch, psv, default_pred, &mut freqs[tbl_idx]);
        }
        if let Some(tbls) = huff_tables {
            let tbl = tbls[usize::from(sc.dc_tbl_no)];
            write_lossless_single(plane, cw, ch, psv, default_pred, tbl, out, max_out_len)?;
        }
        return Ok(());
    }

    // Fast path for unpadded multi-component 1x1 lossless without restarts (`u16` / Pass 1 & 2).
    if ns == 3 && ri == 0 && max_h == 1 && max_v == 1 && total_mcus > 0 {
        let w = mcus_x;
        let h = mcus_y;
        let p0 = work_planes[scan.components[0].comp_idx].as_ref();
        let p1 = work_planes[scan.components[1].comp_idx].as_ref();
        let p2 = work_planes[scan.components[2].comp_idx].as_ref();
        let slot0 = usize::from(scan.components[0].dc_tbl_no);
        let slot1 = usize::from(scan.components[1].dc_tbl_no);
        let slot2 = usize::from(scan.components[2].dc_tbl_no);

        if let Some(freqs) = freq_out.as_mut() {
            let f_len = freqs.len();
            let s0 = slot0.min(f_len - 1);
            let s1 = slot1.min(f_len - 1);
            let s2 = slot2.min(f_len - 1);
            macro_rules! bump {
                ($slot:expr, $diff:expr) => {{
                    let (cat, _) = BitWriter::encode_category_bits(i32::from($diff));
                    freqs[$slot][usize::from(cat)] += 1;
                }};
            }
            bump!(s0, (i32::from(p0[0]) - default_pred) as i16);
            bump!(s1, (i32::from(p1[0]) - default_pred) as i16);
            bump!(s2, (i32::from(p2[0]) - default_pred) as i16);
            for x in 1..w {
                bump!(s0, (i32::from(p0[x]) - i32::from(p0[x - 1])) as i16);
                bump!(s1, (i32::from(p1[x]) - i32::from(p1[x - 1])) as i16);
                bump!(s2, (i32::from(p2[x]) - i32::from(p2[x - 1])) as i16);
            }
            macro_rules! count_u16_3c {
                ($calc:expr) => {
                    for y in 1..h {
                        let ro = y * w;
                        let po = (y - 1) * w;
                        bump!(s0, (i32::from(p0[ro]) - i32::from(p0[po])) as i16);
                        bump!(s1, (i32::from(p1[ro]) - i32::from(p1[po])) as i16);
                        bump!(s2, (i32::from(p2[ro]) - i32::from(p2[po])) as i16);
                        for x in 1..w {
                            let d0 = (i32::from(p0[ro + x])
                                - $calc(
                                    i32::from(p0[ro + x - 1]),
                                    i32::from(p0[po + x]),
                                    i32::from(p0[po + x - 1]),
                                )) as i16;
                            let d1 = (i32::from(p1[ro + x])
                                - $calc(
                                    i32::from(p1[ro + x - 1]),
                                    i32::from(p1[po + x]),
                                    i32::from(p1[po + x - 1]),
                                )) as i16;
                            let d2 = (i32::from(p2[ro + x])
                                - $calc(
                                    i32::from(p2[ro + x - 1]),
                                    i32::from(p2[po + x]),
                                    i32::from(p2[po + x - 1]),
                                )) as i16;
                            bump!(s0, d0);
                            bump!(s1, d1);
                            bump!(s2, d2);
                        }
                    }
                };
            }
            match psv {
                1 => count_u16_3c!(|ra, _, _| ra),
                2 => count_u16_3c!(|_, rb, _| rb),
                3 => count_u16_3c!(|_, _, rc| rc),
                4 => count_u16_3c!(|ra, rb, rc| ra + rb - rc),
                5 => count_u16_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
                6 => count_u16_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
                _ => count_u16_3c!(|ra, rb, _| (ra + rb) >> 1),
            }
            if huff_tables.is_none() {
                return Ok(());
            }
        }
        if let Some(tbls) = huff_tables {
            let t0 = tbls[slot0];
            let t1 = tbls[slot1];
            let t2 = tbls[slot2];
            let mut writer = BitWriter::new_bounded(out, max_out_len);
            let mut emit = |tbl: &HuffEncodeTable, diff: i16| -> Result<()> {
                let (cat, extra) = BitWriter::encode_category_bits(i32::from(diff));
                let extra_len = if cat == 16 { 0 } else { cat };
                writer.write_huff_and_bits(tbl, cat, extra, extra_len)
            };
            emit(t0, (i32::from(p0[0]) - default_pred) as i16)?;
            emit(t1, (i32::from(p1[0]) - default_pred) as i16)?;
            emit(t2, (i32::from(p2[0]) - default_pred) as i16)?;
            for x in 1..w {
                emit(t0, (i32::from(p0[x]) - i32::from(p0[x - 1])) as i16)?;
                emit(t1, (i32::from(p1[x]) - i32::from(p1[x - 1])) as i16)?;
                emit(t2, (i32::from(p2[x]) - i32::from(p2[x - 1])) as i16)?;
            }
            macro_rules! write_u16_3c {
                ($calc:expr) => {
                    for y in 1..h {
                        let ro = y * w;
                        let po = (y - 1) * w;
                        emit(t0, (i32::from(p0[ro]) - i32::from(p0[po])) as i16)?;
                        emit(t1, (i32::from(p1[ro]) - i32::from(p1[po])) as i16)?;
                        emit(t2, (i32::from(p2[ro]) - i32::from(p2[po])) as i16)?;
                        for x in 1..w {
                            let d0 = (i32::from(p0[ro + x])
                                - $calc(
                                    i32::from(p0[ro + x - 1]),
                                    i32::from(p0[po + x]),
                                    i32::from(p0[po + x - 1]),
                                )) as i16;
                            let d1 = (i32::from(p1[ro + x])
                                - $calc(
                                    i32::from(p1[ro + x - 1]),
                                    i32::from(p1[po + x]),
                                    i32::from(p1[po + x - 1]),
                                )) as i16;
                            let d2 = (i32::from(p2[ro + x])
                                - $calc(
                                    i32::from(p2[ro + x - 1]),
                                    i32::from(p2[po + x]),
                                    i32::from(p2[po + x - 1]),
                                )) as i16;
                            emit(t0, d0)?;
                            emit(t1, d1)?;
                            emit(t2, d2)?;
                        }
                    }
                };
            }
            match psv {
                1 => write_u16_3c!(|ra, _, _| ra),
                2 => write_u16_3c!(|_, rb, _| rb),
                3 => write_u16_3c!(|_, _, rc| rc),
                4 => write_u16_3c!(|ra, rb, rc| ra + rb - rc),
                5 => write_u16_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
                6 => write_u16_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
                _ => write_u16_3c!(|ra, rb, _| (ra + rb) >> 1),
            }
            return writer.flush_ones();
        }
    }

    let mut writer = huff_tables.map(|_| BitWriter::new_bounded(out, max_out_len));
    let mut mcu_idx = 0usize;
    let mut rst_num = 0u8;
    let mut first_line_of_restart = vec![true; ns];

    for mcu_y in 0..mcus_y {
        for mcu_x in 0..mcus_x {
            let is_restart_start = mcu_idx == 0 || (ri > 0 && mcu_idx.is_multiple_of(ri));
            if is_restart_start {
                first_line_of_restart.fill(true);
            }

            for (scan_c_idx, sc) in scan.components.iter().enumerate() {
                let comp_idx = sc.comp_idx;
                let comp = &frame.components[comp_idx];
                let (pw, _ph) = work_dims[comp_idx];
                let plane = work_planes[comp_idx].as_ref();
                let (du_w, du_h) = if ns == 1 {
                    (1usize, 1usize)
                } else {
                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                };

                for dy in 0..du_h {
                    let y = mcu_y * du_h + dy;
                    for dx in 0..du_w {
                        let x = mcu_x * du_w + dx;
                        let is_first_sample = is_restart_start && dx == 0 && dy == 0;
                        let px = predict_sample(
                            plane,
                            pw,
                            x,
                            y,
                            psv,
                            is_first_sample,
                            first_line_of_restart[scan_c_idx] && dy == 0,
                            default_pred,
                        );
                        let sample = plane[y * pw + x];
                        // Difference modulo 2^16 per ITU-T T.81 §H.1.2.2.
                        let diff = (i32::from(sample) - px) as i16;
                        let (cat, extra) = BitWriter::encode_category_bits(i32::from(diff));

                        if let Some(ref mut freqs) = freq_out {
                            let tbl_idx = usize::from(sc.dc_tbl_no).min(freqs.len() - 1);
                            freqs[tbl_idx][usize::from(cat)] += 1;
                        }
                        if let (Some(w), Some(tbls)) = (writer.as_mut(), huff_tables) {
                            let tbl = tbls[usize::from(sc.dc_tbl_no)];
                            let extra_len = if cat == 16 { 0 } else { cat };
                            w.write_huff_and_bits(tbl, cat, extra, extra_len)?;
                        }
                    }
                    if mcu_x + 1 == mcus_x && dy + 1 == du_h {
                        first_line_of_restart[scan_c_idx] = false;
                    }
                }
            }

            mcu_idx += 1;
            if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                if let Some(ref mut w) = writer {
                    w.emit_restart(rst_num)?;
                }
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    if let Some(ref mut w) = writer {
        w.flush_ones()?;
    }
    Ok(())
}

/// Fast single-component lossless decode (`ns == 1, ri == 0`) with hoisted predictor & `BitCache`.
#[allow(clippy::too_many_arguments)]
fn decode_lossless_single(
    reader: &mut BitReader<'_>,
    plane: &mut [u16],
    w: usize,
    h: usize,
    psv: u8,
    default_pred: i32,
    mask: u16,
    tbl: &HuffDecodeTable,
    warnings: &mut usize,
) -> Result<bool> {
    debug_assert!(w > 0 && h > 0);
    let fill_val = (default_pred as u16) & mask;
    let mut bc = reader.cache();
    // Row 0.
    let diff0 = reader.decode_diff_cached(&mut bc, tbl)?;
    plane[0] = ((default_pred + diff0) as u16) & mask;
    let row0 = &mut plane[..w];
    for x in 1..w {
        let diff = reader.decode_diff_cached(&mut bc, tbl)?;
        let ra = i32::from(row0[x - 1]);
        row0[x] = ((ra + diff) as u16) & mask;
    }
    *warnings += reader.take_bad_huff_warnings();
    if reader.hit_eof() {
        *warnings += 1;
        if h > 1 {
            plane[w..].fill(fill_val);
        }
        reader.commit(bc);
        return Ok(true);
    }

    macro_rules! dec_rows {
        ($calc:expr) => {
            for y in 1..h {
                let (upper, lower) = plane.split_at_mut(y * w);
                let prev = &upper[(y - 1) * w..y * w];
                let cur = &mut lower[..w];
                let diff_edge = reader.decode_diff_cached(&mut bc, tbl)?;
                cur[0] = ((i32::from(prev[0]) + diff_edge) as u16) & mask;
                for x in 1..w {
                    let ra = i32::from(cur[x - 1]);
                    let rb = i32::from(prev[x]);
                    let rc = i32::from(prev[x - 1]);
                    let px = $calc(ra, rb, rc);
                    let diff = reader.decode_diff_cached(&mut bc, tbl)?;
                    cur[x] = ((px + diff) as u16) & mask;
                }
                *warnings += reader.take_bad_huff_warnings();
                if reader.hit_eof() {
                    *warnings += 1;
                    if y + 1 < h {
                        plane[(y + 1) * w..].fill(fill_val);
                    }
                    reader.commit(bc);
                    return Ok(true);
                }
            }
        };
    }

    match psv {
        1 => dec_rows!(|ra, _, _| ra),
        2 => dec_rows!(|_, rb, _| rb),
        3 => dec_rows!(|_, _, rc| rc),
        4 => dec_rows!(|ra, rb, rc| ra + rb - rc),
        5 => dec_rows!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
        6 => dec_rows!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
        _ => dec_rows!(|ra, rb, _| (ra + rb) >> 1),
    }
    reader.commit(bc);
    Ok(false)
}

/// Decode a single `SOF3` lossless scan into `planes`, returning `(end_pos, next_marker, restart_resyncs)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lossless_scan(
    data: &[u8],
    scan_start: usize,
    frame: &FrameHeader,
    scan: &ScanHeader,
    dc_tables: &[Option<HuffDecodeTable>; 4],
    restart_interval: u16,
    strict_restart: bool,
    strict: bool,
    max_extra_bytes: usize,
    planes: &mut [Vec<u16>],
    plane_dims: &[(usize, usize)],
    warnings: &mut usize,
) -> Result<(usize, Option<u8>, usize)> {
    let precision = frame.precision;
    let psv = scan.ss;
    let pt = scan.al;

    let eff_bits = precision - pt;
    let default_pred = 1i32 << (eff_bits - 1);
    let mask: u16 = if eff_bits == 16 {
        0xFFFF
    } else {
        (1u16 << eff_bits) - 1
    };
    let fill_val = (default_pred as u16) & mask;

    let ns = scan.components.len();
    for sc in &scan.components {
        if dc_tables[usize::from(sc.dc_tbl_no)].is_none() {
            return Err(JpegError::MissingTables(
                "lossless scan missing DC Huffman table",
            ));
        }
    }

    let max_h = frame.components.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = frame.components.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let (mcus_x, mcus_y) = if ns == 1 {
        plane_dims[scan.components[0].comp_idx]
    } else {
        (
            usize::from(frame.width).div_ceil(usize::from(max_h)),
            usize::from(frame.height).div_ceil(usize::from(max_v)),
        )
    };
    let total_mcus = mcus_x * mcus_y;
    let ri = usize::from(restart_interval);

    let mut reader = BitReader::new(data, scan_start).with_conceal(!strict);
    let mut resyncs = 0usize;
    let mut truncated = false;

    // Fast path for non-interleaved SOF3 without restarts.
    if ns == 1 && ri == 0 {
        let sc = &scan.components[0];
        let (cw, ch) = plane_dims[sc.comp_idx];
        let tbl = dc_tables[usize::from(sc.dc_tbl_no)]
            .as_ref()
            .expect("validated lossless table");
        truncated = decode_lossless_single(
            &mut reader,
            &mut planes[sc.comp_idx],
            cw,
            ch,
            psv,
            default_pred,
            mask,
            tbl,
            warnings,
        )?;
    } else if ns == 3
        && ri == 0
        && max_h == 1
        && max_v == 1
        && total_mcus > 0
        && scan
            .components
            .iter()
            .enumerate()
            .all(|(i, sc)| sc.comp_idx == i)
        && planes.len() >= 3
    {
        // Fast path for unpadded interleaved 3-component 1x1 SOF3 without restarts using `BitCache`.
        let w = mcus_x;
        let h = mcus_y;
        let t0 = dc_tables[usize::from(scan.components[0].dc_tbl_no)]
            .as_ref()
            .expect("validated lossless table");
        let t1 = dc_tables[usize::from(scan.components[1].dc_tbl_no)]
            .as_ref()
            .expect("validated lossless table");
        let t2 = dc_tables[usize::from(scan.components[2].dc_tbl_no)]
            .as_ref()
            .expect("validated lossless table");

        let (p0_sl, rest) = planes.split_at_mut(1);
        let (p1_sl, p2_sl) = rest.split_at_mut(1);
        let p0 = p0_sl[0].as_mut_slice();
        let p1 = p1_sl[0].as_mut_slice();
        let p2 = p2_sl[0].as_mut_slice();

        let mut bc = reader.cache();
        p0[0] = ((default_pred + reader.decode_diff_cached(&mut bc, t0)?) as u16) & mask;
        p1[0] = ((default_pred + reader.decode_diff_cached(&mut bc, t1)?) as u16) & mask;
        p2[0] = ((default_pred + reader.decode_diff_cached(&mut bc, t2)?) as u16) & mask;
        for x in 1..w {
            p0[x] =
                ((i32::from(p0[x - 1]) + reader.decode_diff_cached(&mut bc, t0)?) as u16) & mask;
            p1[x] =
                ((i32::from(p1[x - 1]) + reader.decode_diff_cached(&mut bc, t1)?) as u16) & mask;
            p2[x] =
                ((i32::from(p2[x - 1]) + reader.decode_diff_cached(&mut bc, t2)?) as u16) & mask;
        }
        *warnings += reader.take_bad_huff_warnings();
        if reader.hit_eof() {
            *warnings += 1;
            if h > 1 {
                p0[w..].fill(fill_val);
                p1[w..].fill(fill_val);
                p2[w..].fill(fill_val);
            }
            truncated = true;
        }
        macro_rules! dec_u16_3c {
            ($calc:expr) => {
                if !truncated {
                    for y in 1..h {
                        let ro = y * w;
                        let po = (y - 1) * w;
                        p0[ro] = ((i32::from(p0[po]) + reader.decode_diff_cached(&mut bc, t0)?)
                            as u16)
                            & mask;
                        p1[ro] = ((i32::from(p1[po]) + reader.decode_diff_cached(&mut bc, t1)?)
                            as u16)
                            & mask;
                        p2[ro] = ((i32::from(p2[po]) + reader.decode_diff_cached(&mut bc, t2)?)
                            as u16)
                            & mask;
                        for x in 1..w {
                            let px0 = $calc(
                                i32::from(p0[ro + x - 1]),
                                i32::from(p0[po + x]),
                                i32::from(p0[po + x - 1]),
                            );
                            let px1 = $calc(
                                i32::from(p1[ro + x - 1]),
                                i32::from(p1[po + x]),
                                i32::from(p1[po + x - 1]),
                            );
                            let px2 = $calc(
                                i32::from(p2[ro + x - 1]),
                                i32::from(p2[po + x]),
                                i32::from(p2[po + x - 1]),
                            );
                            p0[ro + x] =
                                ((px0 + reader.decode_diff_cached(&mut bc, t0)?) as u16) & mask;
                            p1[ro + x] =
                                ((px1 + reader.decode_diff_cached(&mut bc, t1)?) as u16) & mask;
                            p2[ro + x] =
                                ((px2 + reader.decode_diff_cached(&mut bc, t2)?) as u16) & mask;
                        }
                        *warnings += reader.take_bad_huff_warnings();
                        if reader.hit_eof() {
                            *warnings += 1;
                            if y + 1 < h {
                                p0[(y + 1) * w..].fill(fill_val);
                                p1[(y + 1) * w..].fill(fill_val);
                                p2[(y + 1) * w..].fill(fill_val);
                            }
                            truncated = true;
                            break;
                        }
                    }
                }
            };
        }
        match psv {
            1 => dec_u16_3c!(|ra, _, _| ra),
            2 => dec_u16_3c!(|_, rb, _| rb),
            3 => dec_u16_3c!(|_, _, rc| rc),
            4 => dec_u16_3c!(|ra, rb, rc| ra + rb - rc),
            5 => dec_u16_3c!(|ra, rb, rc| ra + ((rb - rc) >> 1)),
            6 => dec_u16_3c!(|ra, rb, rc| rb + ((ra - rc) >> 1)),
            _ => dec_u16_3c!(|ra, rb, _| (ra + rb) >> 1),
        }
        reader.commit(bc);
    } else if ns > 1 && ri == 0 && max_h == 1 && max_v == 1 && total_mcus > 0 {
        let w = mcus_x;
        let h = mcus_y;
        let tbls: Vec<&HuffDecodeTable> = scan
            .components
            .iter()
            .map(|sc| {
                dc_tables[usize::from(sc.dc_tbl_no)]
                    .as_ref()
                    .expect("validated lossless table")
            })
            .collect();
        let mut bc = reader.cache();
        for (i, sc) in scan.components.iter().enumerate() {
            let diff = reader.decode_diff_cached(&mut bc, tbls[i])?;
            planes[sc.comp_idx][0] = ((default_pred + diff) as u16) & mask;
        }
        for x in 1..w {
            for (i, sc) in scan.components.iter().enumerate() {
                let p = &mut planes[sc.comp_idx];
                let diff = reader.decode_diff_cached(&mut bc, tbls[i])?;
                let ra = i32::from(p[x - 1]);
                p[x] = ((ra + diff) as u16) & mask;
            }
        }
        *warnings += reader.take_bad_huff_warnings();
        if reader.hit_eof() {
            *warnings += 1;
            if h > 1 {
                for sc in &scan.components {
                    planes[sc.comp_idx][w..].fill(fill_val);
                }
            }
            truncated = true;
        } else {
            for y in 1..h {
                let row_off = y * w;
                let prev_off = (y - 1) * w;
                for (i, sc) in scan.components.iter().enumerate() {
                    let p = &mut planes[sc.comp_idx];
                    let diff = reader.decode_diff_cached(&mut bc, tbls[i])?;
                    p[row_off] = ((i32::from(p[prev_off]) + diff) as u16) & mask;
                }
                for x in 1..w {
                    for (i, sc) in scan.components.iter().enumerate() {
                        let p = &mut planes[sc.comp_idx];
                        let ra = i32::from(p[row_off + x - 1]);
                        let rb = i32::from(p[prev_off + x]);
                        let rc = i32::from(p[prev_off + x - 1]);
                        let px = predict_interior(psv, ra, rb, rc);
                        let diff = reader.decode_diff_cached(&mut bc, tbls[i])?;
                        p[row_off + x] = ((px + diff) as u16) & mask;
                    }
                }
                *warnings += reader.take_bad_huff_warnings();
                if reader.hit_eof() {
                    *warnings += 1;
                    if y + 1 < h {
                        for sc in &scan.components {
                            planes[sc.comp_idx][(y + 1) * w..].fill(fill_val);
                        }
                    }
                    truncated = true;
                    break;
                }
            }
        }
        reader.commit(bc);
    } else {
        // General path: allocate separate padded planes for any interleaved component with edge
        // padding so MCU boundary dummy samples never overwrite real row `(ch - 1)` samples.
        let mut padded_dims: Vec<(usize, usize)> = vec![(0, 0); planes.len()];
        let mut padded_bufs: Vec<Option<Vec<u16>>> = vec![None; planes.len()];
        let mut total_padded_bytes = 0usize;
        for sc in &scan.components {
            let comp_idx = sc.comp_idx;
            let (cw, ch) = plane_dims[comp_idx];
            let comp = &frame.components[comp_idx];
            let (pw, ph) = if ns > 1 {
                (
                    mcus_x * usize::from(comp.h_samp),
                    mcus_y * usize::from(comp.v_samp),
                )
            } else {
                (cw, ch)
            };
            padded_dims[comp_idx] = (pw, ph);
            if pw != cw || ph != ch {
                let bytes = pw
                    .checked_mul(ph)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(JpegError::LimitExceeded("lossless padded buffer overflow"))?;
                total_padded_bytes = total_padded_bytes
                    .checked_add(bytes)
                    .ok_or(JpegError::LimitExceeded("lossless padded buffer overflow"))?;
            }
        }
        if total_padded_bytes > max_extra_bytes {
            return Err(JpegError::LimitExceeded(
                "lossless padded buffer allocation exceeds DecodeOptions::max_memory_bytes",
            ));
        }
        for sc in &scan.components {
            let comp_idx = sc.comp_idx;
            let (cw, ch) = plane_dims[comp_idx];
            let (pw, ph) = padded_dims[comp_idx];
            if pw != cw || ph != ch {
                padded_bufs[comp_idx] = Some(try_vec(pw * ph, 0u16)?);
            }
        }

        let mut mcu_idx = 0usize;
        let mut rst_num = 0u8;
        let mut first_line_of_restart = vec![true; ns];

        'mcu_rows: for mcu_y in 0..mcus_y {
            for mcu_x in 0..mcus_x {
                let is_restart_start = mcu_idx == 0 || (ri > 0 && mcu_idx.is_multiple_of(ri));
                if is_restart_start {
                    first_line_of_restart.fill(true);
                }

                for (scan_c_idx, sc) in scan.components.iter().enumerate() {
                    let comp_idx = sc.comp_idx;
                    let comp = &frame.components[comp_idx];
                    let (pw, _ph) = padded_dims[comp_idx];
                    let plane = padded_bufs[comp_idx]
                        .as_mut()
                        .unwrap_or(&mut planes[comp_idx]);
                    let tbl = dc_tables[usize::from(sc.dc_tbl_no)]
                        .as_ref()
                        .expect("validated lossless table");
                    let (du_w, du_h) = if ns == 1 {
                        (1usize, 1usize)
                    } else {
                        (usize::from(comp.h_samp), usize::from(comp.v_samp))
                    };

                    for dy in 0..du_h {
                        let y = mcu_y * du_h + dy;
                        for dx in 0..du_w {
                            let x = mcu_x * du_w + dx;
                            let is_first_sample = is_restart_start && dx == 0 && dy == 0;
                            let px = predict_sample(
                                plane,
                                pw,
                                x,
                                y,
                                psv,
                                is_first_sample,
                                first_line_of_restart[scan_c_idx] && dy == 0,
                                default_pred,
                            );
                            let diff = reader.decode_diff(tbl)?;
                            let recon = ((px + diff) as u16) & mask;
                            plane[y * pw + x] = recon;
                        }
                        if mcu_x + 1 == mcus_x && dy + 1 == du_h {
                            first_line_of_restart[scan_c_idx] = false;
                        }
                    }
                }

                mcu_idx += 1;
                if ri > 0 && mcu_idx < total_mcus && mcu_idx.is_multiple_of(ri) {
                    match reader.align_and_expect_restart(rst_num, strict_restart) {
                        Ok(resynced) => {
                            if resynced {
                                resyncs += 1;
                            }
                        }
                        Err(JpegError::UnexpectedEof) if !strict && !strict_restart => {
                            *warnings += 1;
                            for sc in &scan.components {
                                let comp_idx = sc.comp_idx;
                                let (pw, ph) = padded_dims[comp_idx];
                                let (du_w, du_h) = if ns == 1 {
                                    (1usize, 1usize)
                                } else {
                                    let comp = &frame.components[comp_idx];
                                    (usize::from(comp.h_samp), usize::from(comp.v_samp))
                                };
                                let plane = padded_bufs[comp_idx]
                                    .as_mut()
                                    .unwrap_or(&mut planes[comp_idx]);
                                for dy in 0..du_h {
                                    let y = mcu_y * du_h + dy;
                                    if y < ph {
                                        let start_x = (mcu_x + 1) * du_w;
                                        if start_x < pw {
                                            plane[y * pw + start_x..y * pw + pw].fill(fill_val);
                                        }
                                    }
                                }
                                let rem_y = (mcu_y + 1) * du_h;
                                if rem_y < ph {
                                    plane[rem_y * pw..].fill(fill_val);
                                }
                            }
                            truncated = true;
                            break 'mcu_rows;
                        }
                        Err(e) => return Err(e),
                    }
                    rst_num = (rst_num + 1) & 7;
                }
            }
            *warnings += reader.take_bad_huff_warnings();
            if reader.hit_eof() {
                *warnings += 1;
                for sc in &scan.components {
                    let comp_idx = sc.comp_idx;
                    let (pw, ph) = padded_dims[comp_idx];
                    let du_h = if ns == 1 {
                        1usize
                    } else {
                        usize::from(frame.components[comp_idx].v_samp)
                    };
                    let rem_y = (mcu_y + 1) * du_h;
                    if rem_y < ph {
                        let plane = padded_bufs[comp_idx]
                            .as_mut()
                            .unwrap_or(&mut planes[comp_idx]);
                        plane[rem_y * pw..].fill(fill_val);
                    }
                }
                truncated = true;
                break;
            }
        }

        for sc in &scan.components {
            let comp_idx = sc.comp_idx;
            if let Some(src) = padded_bufs[comp_idx].as_ref() {
                let (cw, ch) = plane_dims[comp_idx];
                let (pw, _) = padded_dims[comp_idx];
                let dst = &mut planes[comp_idx];
                for y in 0..ch {
                    dst[y * cw..(y + 1) * cw].copy_from_slice(&src[y * pw..y * pw + cw]);
                }
            }
        }
    }

    // Apply point transform shift to reconstruct full P-bit sample values.
    if pt > 0 {
        for sc in &scan.components {
            for sample in &mut planes[sc.comp_idx] {
                *sample <<= pt;
            }
        }
    }

    let next_marker = if truncated {
        None
    } else {
        reader.finish_scan()
    };
    Ok((reader.position(), next_marker, resyncs))
}
