// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Legacy LERC1 (`CntZImage` v11) codec for inspection, decoding, and encoding.

use crate::bitstuffer::{
    BitStuffFlavor, bitstuff_decode, bitstuff_encode, rle_compress_mask, rle_decompress_mask,
};
use crate::error::{DEFAULT_MAX_ALLOC_BYTES, LercError, Result, checked_alloc_bytes};
use crate::header::{
    BlobInfo, DataType, LERC1_IMAGE_TYPE_CNT_Z, LERC1_VERSION, Lerc1Header, read_f32_le, same_f32,
};

/// Inspect a LERC1 (`CntZImage`) blob, computing `n_valid_pixels` and `[z_min, z_max]`.
pub fn inspect_blob(blob: &[u8], max_alloc_bytes: usize) -> Result<BlobInfo> {
    let hdr = Lerc1Header::parse(blob)?;
    let (values, mask) = decode_lerc1_parts(blob, &hdr, max_alloc_bytes)?;

    let mut n_valid = 0usize;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for (idx, &m) in mask.iter().enumerate() {
        if m != 0 {
            n_valid += 1;
            let v = f64::from(values[idx]);
            if v < z_min {
                z_min = v;
            }
            if v > z_max {
                z_max = v;
            }
        }
    }
    if n_valid == 0 {
        z_min = 0.0;
        z_max = 0.0;
    }
    let n_pixels = hdr
        .height
        .checked_mul(hdr.width)
        .ok_or(LercError::Overflow("LERC1 n_pixels"))?;

    Ok(BlobInfo {
        version: 0,
        data_type: DataType::Float,
        n_depth: 1,
        n_cols: hdr.width,
        n_rows: hdr.height,
        n_bands: 1,
        n_valid_pixels: n_valid,
        blob_size: hdr.blob_size,
        n_masks: usize::from(n_valid < n_pixels),
        n_uses_no_data_value: 0,
        z_min,
        z_max,
        max_z_error_used: hdr.max_z_error,
    })
}

/// Decode a LERC1 (`CntZImage` v11) stream into `width * height` `f32` values and `0`/`1` mask.
pub fn decode_lerc1(
    blob: &[u8],
    max_alloc_bytes: usize,
) -> Result<(Lerc1Header, Vec<f32>, Vec<u8>)> {
    decode_lerc1_checked(blob, max_alloc_bytes, None)
}

/// Decode a LERC1 (`CntZImage` v11) stream, validating `expected_dims` `(n_cols, n_rows)`
/// before allocating pixel buffers.
pub(crate) fn decode_lerc1_checked(
    blob: &[u8],
    max_alloc_bytes: usize,
    expected_dims: Option<(usize, usize)>,
) -> Result<(Lerc1Header, Vec<f32>, Vec<u8>)> {
    let hdr = Lerc1Header::parse(blob)?;
    if let Some((exp_w, exp_h)) = expected_dims
        && (hdr.width != exp_w || hdr.height != exp_h)
    {
        return Err(LercError::WrongParam("LERC1 dimensions mismatch"));
    }
    let (values, mask) = decode_lerc1_parts(blob, &hdr, max_alloc_bytes)?;
    Ok((hdr, values, mask))
}

fn decode_lerc1_parts(
    blob: &[u8],
    hdr: &Lerc1Header,
    max_alloc_bytes: usize,
) -> Result<(Vec<f32>, Vec<u8>)> {
    let n_pixels = hdr
        .height
        .checked_mul(hdr.width)
        .ok_or(LercError::Overflow("LERC1 height * width"))?;
    let _ = checked_alloc_bytes(n_pixels, core::mem::size_of::<f32>(), max_alloc_bytes)?;

    let cnt_slice = &blob[hdr.cnt_data_offset..hdr.cnt_data_offset + hdr.num_bytes_cnt];
    let mask = decode_cnt_mask(hdr, cnt_slice, n_pixels, max_alloc_bytes)?;
    let z_slice = &blob[hdr.z_data_offset..hdr.z_data_offset + hdr.num_bytes_z];
    let values = decode_z_tiles(hdr, z_slice, &mask, n_pixels)?;
    Ok((values, mask))
}

fn decode_cnt_mask(
    hdr: &Lerc1Header,
    cnt_slice: &[u8],
    n_pixels: usize,
    max_alloc_bytes: usize,
) -> Result<Vec<u8>> {
    if hdr.num_bytes_cnt == 0 {
        return Ok(vec![u8::from(hdr.max_cnt_in_img > 0.0); n_pixels]);
    }
    if hdr.num_tiles_vert_cnt == 0 && hdr.num_tiles_hori_cnt == 0 {
        return rle_decompress_mask(cnt_slice, n_pixels, max_alloc_bytes);
    }
    if hdr.num_tiles_vert_cnt == 0 || hdr.num_tiles_hori_cnt == 0 {
        return Err(LercError::InvalidHeader(
            "LERC1 Cnt part has only one zero tile count",
        ));
    }

    let tile_h = hdr.height / hdr.num_tiles_vert_cnt;
    let tile_w = hdr.width / hdr.num_tiles_hori_cnt;
    if tile_h == 0 || tile_w == 0 {
        return Err(LercError::InvalidHeader("LERC1 Cnt tile dimension is 0"));
    }

    let mut mask = vec![0u8; n_pixels];
    let mut pos = 0usize;
    let mut r0 = 0usize;
    while r0 < hdr.height {
        let r1 = (r0 + tile_h).min(hdr.height);
        let mut c0 = 0usize;
        while c0 < hdr.width {
            let c1 = (c0 + tile_w).min(hdr.width);
            let tile_count = (r1 - r0) * (c1 - c0);
            let tile_vals =
                decode_lerc1_tile(cnt_slice, &mut pos, tile_count, 0.0, hdr.max_cnt_in_img)?;
            let mut k = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    mask[r * hdr.width + c] = u8::from(tile_vals[k] > 0.0);
                    k += 1;
                }
            }
            c0 += tile_w;
        }
        r0 += tile_h;
    }

    if pos != cnt_slice.len() {
        return Err(LercError::CorruptData(
            "LERC1 legacy Cnt payload length mismatch",
        ));
    }
    Ok(mask)
}

fn decode_z_tiles(
    hdr: &Lerc1Header,
    z_slice: &[u8],
    mask: &[u8],
    n_pixels: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_pixels];
    let has_any_valid = mask.iter().any(|&m| m != 0);
    if hdr.num_bytes_z == 0 {
        if has_any_valid {
            return Err(LercError::Truncated(
                "LERC1 Z payload empty despite valid pixels",
            ));
        }
        return Ok(out);
    }

    let tile_h = hdr.height / hdr.num_tiles_vert_z;
    let tile_w = hdr.width / hdr.num_tiles_hori_z;
    if tile_h == 0 || tile_w == 0 {
        return Err(LercError::InvalidHeader("LERC1 Z tile dimension is 0"));
    }

    let mut pos = 0usize;
    let mut r0 = 0usize;
    while r0 < hdr.height {
        let r1 = (r0 + tile_h).min(hdr.height);
        let mut c0 = 0usize;
        while c0 < hdr.width {
            let c1 = (c0 + tile_w).min(hdr.width);
            let mut n_tile_valid = 0usize;
            for r in r0..r1 {
                let row = &mask[r * hdr.width..];
                for &m in &row[c0..c1] {
                    if m != 0 {
                        n_tile_valid += 1;
                    }
                }
            }

            let tile_vals = decode_lerc1_tile(
                z_slice,
                &mut pos,
                n_tile_valid,
                hdr.max_z_error,
                hdr.max_z_in_img,
            )?;
            if n_tile_valid > 0 {
                let mut k = 0usize;
                for r in r0..r1 {
                    for c in c0..c1 {
                        if mask[r * hdr.width + c] != 0 {
                            out[r * hdr.width + c] = tile_vals[k];
                            k += 1;
                        }
                    }
                }
            }
            c0 += tile_w;
        }
        r0 += tile_h;
    }

    Ok(out)
}

fn decode_lerc1_tile(
    src: &[u8],
    pos: &mut usize,
    n_valid: usize,
    max_z_error: f64,
    max_z_in_img: f32,
) -> Result<Vec<f32>> {
    let &flags = src
        .get(*pos)
        .ok_or(LercError::Truncated("LERC1 tile header byte missing"))?;
    *pos += 1;

    let otype = (flags >> 6) & 3;
    let mode = flags & 3;

    let offset = if mode == 1 || mode == 3 {
        read_lerc1_offset(src, pos, otype)?
    } else {
        0.0f32
    };

    match mode {
        2 => Ok(vec![0.0f32; n_valid]),
        3 => Ok(vec![offset; n_valid]),
        0 => {
            let byte_len = n_valid
                .checked_mul(4)
                .ok_or(LercError::Overflow("LERC1 raw tile bytes"))?;
            let end = pos
                .checked_add(byte_len)
                .ok_or(LercError::Overflow("LERC1 raw tile end"))?;
            if end > src.len() {
                return Err(LercError::Truncated("LERC1 raw tile truncated"));
            }
            let mut vals = Vec::with_capacity(n_valid);
            for i in 0..n_valid {
                let b = &src[*pos + i * 4..];
                vals.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            *pos = end;
            Ok(vals)
        }
        _ => {
            let (quants, used) =
                bitstuff_decode(&src[*pos..], BitStuffFlavor::V2, Some(n_valid), n_valid)?;
            *pos += used;
            let scale = 2.0 * max_z_error;
            let base = f64::from(offset);
            let mut vals = Vec::with_capacity(n_valid);
            for q in quants {
                vals.push(((base + f64::from(q) * scale) as f32).min(max_z_in_img));
            }
            Ok(vals)
        }
    }
}

fn read_lerc1_offset(src: &[u8], pos: &mut usize, otype: u8) -> Result<f32> {
    match otype {
        0 => {
            let v = read_f32_le(src, *pos)?;
            *pos += 4;
            Ok(v)
        }
        1 => {
            let Some(b) = pos.checked_add(2).and_then(|end| src.get(*pos..end)) else {
                return Err(LercError::Truncated("LERC1 i16 offset truncated"));
            };
            *pos += 2;
            Ok(f32::from(i16::from_le_bytes([b[0], b[1]])))
        }
        2 => {
            let &b = src
                .get(*pos)
                .ok_or(LercError::Truncated("LERC1 i8 offset truncated"))?;
            *pos += 1;
            Ok(f32::from(i8::from_le_bytes([b])))
        }
        _ => Err(LercError::CorruptData("invalid LERC1 offset type 3")),
    }
}

fn encode_lerc1_offset(offset: f32, out: &mut Vec<u8>) -> u8 {
    if offset.fract() == 0.0 {
        if offset >= f32::from(i8::MIN) && offset <= f32::from(i8::MAX) {
            let v = offset as i8;
            out.push(v.to_le_bytes()[0]);
            return 2;
        }
        if offset >= f32::from(i16::MIN) && offset <= f32::from(i16::MAX) {
            let v = offset as i16;
            out.extend_from_slice(&v.to_le_bytes());
            return 1;
        }
    }
    out.extend_from_slice(&offset.to_le_bytes());
    0
}

/// Encode a single-band single-depth `f32` raster into legacy LERC1 (`CntZImage` v11) format.
pub fn encode_lerc1(
    data: &[f32],
    n_cols: usize,
    n_rows: usize,
    mask: Option<&[u8]>,
    max_z_error: f64,
) -> Result<Vec<u8>> {
    if n_cols == 0 || n_rows == 0 {
        return Err(LercError::WrongParam("width and height must be >= 1"));
    }
    let n_pixels = n_cols
        .checked_mul(n_rows)
        .ok_or(LercError::Overflow("LERC1 n_cols * n_rows"))?;
    let _ = checked_alloc_bytes(n_pixels, 4, DEFAULT_MAX_ALLOC_BYTES)?;
    if data.len() != n_pixels {
        return Err(LercError::WrongParam("LERC1 input data length mismatch"));
    }
    if let Some(m) = mask
        && m.len() != n_pixels
    {
        return Err(LercError::WrongParam("LERC1 mask length mismatch"));
    }
    if !max_z_error.is_finite() || max_z_error < 0.0 || !(2.0 * max_z_error).is_finite() {
        return Err(LercError::WrongParam(
            "LERC1 max_z_error must be finite and >= 0",
        ));
    }

    let mut effective_mask = vec![1u8; n_pixels];
    let mut n_valid = 0usize;
    let mut max_z = f32::NEG_INFINITY;
    for px in 0..n_pixels {
        let user_valid = mask.is_none_or(|m| m[px] != 0);
        if user_valid && data[px].is_nan() {
            effective_mask[px] = 0;
        } else if user_valid {
            effective_mask[px] = 1;
            n_valid += 1;
            if data[px] > max_z {
                max_z = data[px];
            }
        } else {
            effective_mask[px] = 0;
        }
    }
    if n_valid == 0 {
        max_z = 0.0;
    }

    let (cnt_bytes, max_cnt) = if n_valid == n_pixels {
        (Vec::new(), 1.0f32)
    } else if n_valid == 0 {
        (Vec::new(), 0.0f32)
    } else {
        (rle_compress_mask(&effective_mask), 1.0f32)
    };

    let ntv_z = (n_rows / 8).max(1);
    let nth_z = (n_cols / 8).max(1);
    let tile_h = n_rows / ntv_z;
    let tile_w = n_cols / nth_z;

    let mut z_bytes = Vec::with_capacity(n_pixels * 2);
    let scale = 2.0 * max_z_error;
    let mut r0 = 0usize;
    while r0 < n_rows {
        let r1 = (r0 + tile_h).min(n_rows);
        let mut c0 = 0usize;
        while c0 < n_cols {
            let c1 = (c0 + tile_w).min(n_cols);
            encode_lerc1_z_tile(
                data,
                &effective_mask,
                n_cols,
                r0..r1,
                c0..c1,
                max_z_error,
                scale,
                &mut z_bytes,
            )?;
            c0 += tile_w;
        }
        r0 += tile_h;
    }

    let hdr = Lerc1Header {
        version: LERC1_VERSION,
        image_type: LERC1_IMAGE_TYPE_CNT_Z,
        height: n_rows,
        width: n_cols,
        max_z_error,
        num_tiles_vert_cnt: 0,
        num_tiles_hori_cnt: 0,
        num_bytes_cnt: cnt_bytes.len(),
        max_cnt_in_img: max_cnt,
        cnt_data_offset: 50,
        num_tiles_vert_z: ntv_z,
        num_tiles_hori_z: nth_z,
        num_bytes_z: z_bytes.len(),
        max_z_in_img: max_z,
        z_data_offset: 66 + cnt_bytes.len(),
        blob_size: 66 + cnt_bytes.len() + z_bytes.len(),
    };

    let mut out = Vec::with_capacity(hdr.blob_size);
    hdr.write_prefix(&mut out)?;
    out.extend_from_slice(&cnt_bytes);
    Lerc1Header::write_part_header(
        &mut out,
        hdr.num_tiles_vert_z,
        hdr.num_tiles_hori_z,
        hdr.num_bytes_z,
        hdr.max_z_in_img,
    )?;
    out.extend_from_slice(&z_bytes);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_lerc1_z_tile(
    data: &[f32],
    mask: &[u8],
    n_cols: usize,
    rows: core::ops::Range<usize>,
    cols: core::ops::Range<usize>,
    max_z_error: f64,
    scale: f64,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut tile_vals = Vec::with_capacity(rows.len() * cols.len());
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for r in rows {
        for c in cols.clone() {
            let px = r * n_cols + c;
            if mask[px] != 0 {
                let v = data[px];
                tile_vals.push(v);
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
    }

    if tile_vals.is_empty() || (min_v == 0.0 && max_v == 0.0) {
        out.push(0x02);
        return Ok(());
    }
    if same_f32(min_v, max_v) {
        let mut off_buf = Vec::with_capacity(4);
        let ot = encode_lerc1_offset(min_v, &mut off_buf);
        out.push((ot << 6) | 3);
        out.extend_from_slice(&off_buf);
        return Ok(());
    }

    if max_z_error > 0.0 {
        let base = f64::from(min_v);
        let range_steps = (f64::from(max_v) - base) / scale;
        if range_steps.is_finite() && range_steps >= 0.0 && range_steps < (u32::MAX as f64) {
            let mut quants = Vec::with_capacity(tile_vals.len());
            let mut exact = true;
            for &v in &tile_vals {
                let q = ((f64::from(v) - base) / scale).round() as u32;
                let recon = (base + f64::from(q) * scale) as f32;
                if (f64::from(recon) - f64::from(v)).abs() > max_z_error * 1.000_001 {
                    exact = false;
                    break;
                }
                quants.push(q);
            }
            if exact {
                if quants.iter().all(|&q| q == 0) {
                    if min_v == 0.0 {
                        out.push(0x02);
                    } else {
                        let mut off_buf = Vec::with_capacity(4);
                        let ot = encode_lerc1_offset(min_v, &mut off_buf);
                        out.push((ot << 6) | 3);
                        out.extend_from_slice(&off_buf);
                    }
                    return Ok(());
                }
                let mut cand = Vec::with_capacity(tile_vals.len());
                let mut off_buf = Vec::with_capacity(4);
                let ot = encode_lerc1_offset(min_v, &mut off_buf);
                cand.push((ot << 6) | 1);
                cand.extend_from_slice(&off_buf);
                bitstuff_encode(&quants, BitStuffFlavor::V2, &mut cand)?;
                if cand.len() < 1 + tile_vals.len() * 4 {
                    out.extend_from_slice(&cand);
                    return Ok(());
                }
            }
        }
    }

    out.push(0x00);
    for v in tile_vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}
