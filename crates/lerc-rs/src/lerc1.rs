// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Legacy LERC1 (`CntZImage` v11) codec for inspection, decoding, and encoding.

use crate::bitstuffer::{
    BitStuffFlavor, bitstuff_decode_v2_chunked, bitstuff_encode, rle_compress_mask,
    rle_decode_bytes, rle_decompress_mask,
};
use crate::error::{DEFAULT_MAX_ALLOC_BYTES, LercError, Result, checked_alloc_bytes};
use crate::header::{
    BlobInfo, DataType, LERC1_IMAGE_TYPE_CNT_Z, LERC1_VERSION, Lerc1Header, read_f32_le, same_f32,
};

const LERC1_TILE_SCRATCH_MAX: usize = 4096;

enum InspectMask {
    AllValid,
    AllInvalid,
    Packed(Vec<u8>),
}

fn lerc1_max_tile_scratch_bytes(hdr: &Lerc1Header) -> Result<usize> {
    let mut max_elems = 0usize;
    if hdr.num_bytes_cnt > 0 && (hdr.num_tiles_vert_cnt > 0 || hdr.num_tiles_hori_cnt > 0) {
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
        max_elems = max_elems.max(tile_h.saturating_mul(tile_w));
    }
    if hdr.num_bytes_z > 0 {
        let tile_h = hdr.height / hdr.num_tiles_vert_z;
        let tile_w = hdr.width / hdr.num_tiles_hori_z;
        if tile_h == 0 || tile_w == 0 {
            return Err(LercError::InvalidHeader("LERC1 Z tile dimension is 0"));
        }
        max_elems = max_elems.max(tile_h.saturating_mul(tile_w));
    }
    Ok(max_elems
        .min(LERC1_TILE_SCRATCH_MAX)
        .saturating_mul(core::mem::size_of::<u32>()))
}

fn try_alloc_filled<T: Clone>(
    len: usize,
    fill: T,
    budget_requested: usize,
    limit: usize,
) -> Result<Vec<T>> {
    let mut v = Vec::new();
    crate::error::reserve_exact_or_limit(&mut v, len, budget_requested, limit)?;
    v.resize(len, fill);
    Ok(v)
}

#[inline]
fn count_packed_bits(packed: &[u8], n_pixels: usize) -> usize {
    let full = n_pixels / 8;
    let mut n_valid = 0usize;
    for &b in &packed[..full] {
        n_valid += b.count_ones() as usize;
    }
    let rem = n_pixels & 7;
    if rem != 0 {
        let mask = 0xffu8 << (8 - rem);
        n_valid += (packed[full] & mask).count_ones() as usize;
    }
    n_valid
}

#[inline]
fn count_packed_tile_valid(
    packed: &[u8],
    width: usize,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
) -> usize {
    let mut cnt = 0usize;
    for r in r0..r1 {
        let row_base = r * width;
        for c in c0..c1 {
            let idx = row_base + c;
            cnt += usize::from((packed[idx >> 3] >> (7 - (idx & 7))) & 1);
        }
    }
    cnt
}

/// Inspect a LERC1 (`CntZImage`) blob, computing `n_valid_pixels` and `[z_min, z_max]`.
pub fn inspect_blob(blob: &[u8], max_alloc_bytes: usize) -> Result<BlobInfo> {
    let hdr = Lerc1Header::parse(blob)?;
    let n_pixels = hdr
        .height
        .checked_mul(hdr.width)
        .ok_or(LercError::Overflow("LERC1 n_pixels"))?;
    let max_scratch = lerc1_max_tile_scratch_bytes(&hdr)?;
    if max_scratch > max_alloc_bytes {
        return Err(LercError::AllocationLimit {
            requested: max_scratch,
            limit: max_alloc_bytes,
        });
    }

    let cnt_slice = &blob[hdr.cnt_data_offset..hdr.cnt_data_offset + hdr.num_bytes_cnt];
    let mut scratch: Vec<u32> = Vec::new();

    let (mask, n_valid) = if hdr.num_bytes_cnt == 0 {
        if hdr.max_cnt_in_img > 0.0 {
            (InspectMask::AllValid, n_pixels)
        } else {
            (InspectMask::AllInvalid, 0)
        }
    } else if hdr.num_tiles_vert_cnt == 0 && hdr.num_tiles_hori_cnt == 0 {
        let packed_len = n_pixels.div_ceil(8);
        let peak_cnt = packed_len
            .checked_add(max_scratch)
            .ok_or(LercError::Overflow("LERC1 inspect Cnt peak"))?;
        if peak_cnt > max_alloc_bytes {
            return Err(LercError::AllocationLimit {
                requested: peak_cnt,
                limit: max_alloc_bytes,
            });
        }
        let packed = rle_decode_bytes(
            cnt_slice,
            packed_len,
            max_alloc_bytes.saturating_sub(max_scratch),
        )?;
        let valid = count_packed_bits(&packed, n_pixels);
        (InspectMask::Packed(packed), valid)
    } else {
        let packed_len = n_pixels.div_ceil(8);
        let peak_cnt = packed_len
            .checked_add(max_scratch)
            .ok_or(LercError::Overflow("LERC1 inspect Cnt peak"))?;
        if peak_cnt > max_alloc_bytes {
            return Err(LercError::AllocationLimit {
                requested: peak_cnt,
                limit: max_alloc_bytes,
            });
        }
        let mut packed = try_alloc_filled(packed_len, 0u8, peak_cnt, max_alloc_bytes)?;
        let valid = decode_cnt_tiles_into_packed(
            &hdr,
            cnt_slice,
            &mut packed,
            &mut scratch,
            max_alloc_bytes,
        )?;
        (InspectMask::Packed(packed), valid)
    };

    if hdr.num_bytes_z == 0 {
        if n_valid > 0 {
            return Err(LercError::Truncated(
                "LERC1 Z payload empty despite valid pixels",
            ));
        }
        return Ok(BlobInfo {
            version: 0,
            data_type: DataType::Float,
            n_depth: 1,
            n_cols: hdr.width,
            n_rows: hdr.height,
            n_bands: 1,
            n_valid_pixels: 0,
            blob_size: hdr.blob_size,
            n_masks: usize::from(n_pixels > 0),
            n_uses_no_data_value: 0,
            z_min: 0.0,
            z_max: 0.0,
            max_z_error_used: hdr.max_z_error,
        });
    }

    let z_slice = &blob[hdr.z_data_offset..hdr.z_data_offset + hdr.num_bytes_z];
    let tile_h = hdr.height / hdr.num_tiles_vert_z;
    let tile_w = hdr.width / hdr.num_tiles_hori_z;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut pos = 0usize;
    let mut r0 = 0usize;
    while r0 < hdr.height {
        let r1 = (r0 + tile_h).min(hdr.height);
        let mut c0 = 0usize;
        while c0 < hdr.width {
            let c1 = (c0 + tile_w).min(hdr.width);
            let n_tile_valid = match &mask {
                InspectMask::AllValid => (r1 - r0) * (c1 - c0),
                InspectMask::AllInvalid => 0,
                InspectMask::Packed(packed) => {
                    count_packed_tile_valid(packed, hdr.width, r0, r1, c0, c1)
                }
            };
            stream_lerc1_tile(
                z_slice,
                &mut pos,
                n_tile_valid,
                hdr.max_z_error,
                hdr.max_z_in_img,
                &mut scratch,
                |piece| match piece {
                    Lerc1TilePiece::Const(v, count) => {
                        if count > 0 {
                            let vf = f64::from(v);
                            z_min = z_min.min(vf);
                            z_max = z_max.max(vf);
                        }
                    }
                    Lerc1TilePiece::Slice(chunk) => {
                        for &v in chunk {
                            let vf = f64::from(v);
                            if vf < z_min {
                                z_min = vf;
                            }
                            if vf > z_max {
                                z_max = vf;
                            }
                        }
                    }
                },
            )?;
            c0 += tile_w;
        }
        r0 += tile_h;
    }

    if n_valid == 0 {
        z_min = 0.0;
        z_max = 0.0;
    }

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
    let out_bytes = checked_alloc_bytes(n_pixels, core::mem::size_of::<f32>(), max_alloc_bytes)?;
    let max_scratch = lerc1_max_tile_scratch_bytes(hdr)?;
    let peak_bytes = n_pixels
        .checked_add(out_bytes)
        .and_then(|v| v.checked_add(max_scratch))
        .ok_or(LercError::Overflow("LERC1 concurrent peak allocation"))?;
    if peak_bytes > max_alloc_bytes {
        return Err(LercError::AllocationLimit {
            requested: peak_bytes,
            limit: max_alloc_bytes,
        });
    }
    if hdr.num_bytes_z == 0 && hdr.num_bytes_cnt == 0 && hdr.max_cnt_in_img > 0.0 {
        return Err(LercError::Truncated(
            "LERC1 Z payload empty despite valid pixels",
        ));
    }

    let mut scratch: Vec<u32> = Vec::new();
    let cnt_slice = &blob[hdr.cnt_data_offset..hdr.cnt_data_offset + hdr.num_bytes_cnt];
    let mask = decode_cnt_mask(hdr, cnt_slice, n_pixels, &mut scratch, max_alloc_bytes)?;
    let z_slice = &blob[hdr.z_data_offset..hdr.z_data_offset + hdr.num_bytes_z];
    let values = decode_z_tiles(
        hdr,
        z_slice,
        &mask,
        n_pixels,
        &mut scratch,
        peak_bytes,
        max_alloc_bytes,
    )?;
    Ok((values, mask))
}

fn decode_cnt_tiles_into_packed(
    hdr: &Lerc1Header,
    cnt_slice: &[u8],
    packed: &mut [u8],
    scratch: &mut Vec<u32>,
    max_alloc_bytes: usize,
) -> Result<usize> {
    let tile_h = hdr.height / hdr.num_tiles_vert_cnt;
    let tile_w = hdr.width / hdr.num_tiles_hori_cnt;
    let mut n_valid = 0usize;
    let mut pos = 0usize;
    let mut r0 = 0usize;
    while r0 < hdr.height {
        let r1 = (r0 + tile_h).min(hdr.height);
        let mut c0 = 0usize;
        while c0 < hdr.width {
            let c1 = (c0 + tile_w).min(hdr.width);
            let tile_count = (r1 - r0) * (c1 - c0);
            let cols_w = c1 - c0;
            let mut k = 0usize;
            stream_lerc1_tile(
                cnt_slice,
                &mut pos,
                tile_count,
                0.5,
                hdr.max_cnt_in_img,
                scratch,
                |piece| match piece {
                    Lerc1TilePiece::Const(v, count) => {
                        if v > 0.0 {
                            for r in r0..r1 {
                                let row_base = r * hdr.width;
                                for c in c0..c1 {
                                    let idx = row_base + c;
                                    packed[idx >> 3] |= 1u8 << (7 - (idx & 7));
                                }
                            }
                            n_valid += count;
                        }
                    }
                    Lerc1TilePiece::Slice(chunk) => {
                        for &v in chunk {
                            let r = r0 + k / cols_w;
                            let c = c0 + k % cols_w;
                            if v > 0.0 {
                                let idx = r * hdr.width + c;
                                packed[idx >> 3] |= 1u8 << (7 - (idx & 7));
                                n_valid += 1;
                            }
                            k += 1;
                        }
                    }
                },
            )?;
            c0 += tile_w;
        }
        r0 += tile_h;
    }
    let _ = max_alloc_bytes;
    if pos != cnt_slice.len() {
        return Err(LercError::CorruptData(
            "LERC1 legacy Cnt payload length mismatch",
        ));
    }
    Ok(n_valid)
}

fn decode_cnt_mask(
    hdr: &Lerc1Header,
    cnt_slice: &[u8],
    n_pixels: usize,
    scratch: &mut Vec<u32>,
    max_alloc_bytes: usize,
) -> Result<Vec<u8>> {
    if hdr.num_bytes_cnt == 0 {
        return try_alloc_filled(
            n_pixels,
            u8::from(hdr.max_cnt_in_img > 0.0),
            n_pixels,
            max_alloc_bytes,
        );
    }
    if hdr.num_tiles_vert_cnt == 0 && hdr.num_tiles_hori_cnt == 0 {
        return rle_decompress_mask(cnt_slice, n_pixels, max_alloc_bytes);
    }

    let tile_h = hdr.height / hdr.num_tiles_vert_cnt;
    let tile_w = hdr.width / hdr.num_tiles_hori_cnt;
    let mut mask = try_alloc_filled(n_pixels, 0u8, n_pixels, max_alloc_bytes)?;
    let mut pos = 0usize;
    let mut r0 = 0usize;
    while r0 < hdr.height {
        let r1 = (r0 + tile_h).min(hdr.height);
        let mut c0 = 0usize;
        while c0 < hdr.width {
            let c1 = (c0 + tile_w).min(hdr.width);
            let tile_count = (r1 - r0) * (c1 - c0);
            let cols_w = c1 - c0;
            let mut k = 0usize;
            stream_lerc1_tile(
                cnt_slice,
                &mut pos,
                tile_count,
                0.5,
                hdr.max_cnt_in_img,
                scratch,
                |piece| match piece {
                    Lerc1TilePiece::Const(v, _count) => {
                        let mv = u8::from(v > 0.0);
                        if mv != 0 {
                            for r in r0..r1 {
                                mask[r * hdr.width + c0..r * hdr.width + c1].fill(1);
                            }
                        }
                    }
                    Lerc1TilePiece::Slice(chunk) => {
                        for &v in chunk {
                            let r = r0 + k / cols_w;
                            let c = c0 + k % cols_w;
                            mask[r * hdr.width + c] = u8::from(v > 0.0);
                            k += 1;
                        }
                    }
                },
            )?;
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
    scratch: &mut Vec<u32>,
    peak_bytes: usize,
    max_alloc_bytes: usize,
) -> Result<Vec<f32>> {
    let has_any_valid = mask.iter().any(|&m| m != 0);
    if hdr.num_bytes_z == 0 {
        if has_any_valid {
            return Err(LercError::Truncated(
                "LERC1 Z payload empty despite valid pixels",
            ));
        }
        return try_alloc_filled(n_pixels, 0.0f32, peak_bytes, max_alloc_bytes);
    }

    let mut out = try_alloc_filled(n_pixels, 0.0f32, peak_bytes, max_alloc_bytes)?;
    let tile_h = hdr.height / hdr.num_tiles_vert_z;
    let tile_w = hdr.width / hdr.num_tiles_hori_z;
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

            let mut cur_r = r0;
            let mut cur_c = c0;
            stream_lerc1_tile(
                z_slice,
                &mut pos,
                n_tile_valid,
                hdr.max_z_error,
                hdr.max_z_in_img,
                scratch,
                |piece| match piece {
                    Lerc1TilePiece::Const(v, count) => {
                        if count == 0 || v == 0.0 {
                            return;
                        }
                        for r in r0..r1 {
                            let m_row = &mask[r * hdr.width..];
                            let out_row = &mut out[r * hdr.width..];
                            for c in c0..c1 {
                                if m_row[c] != 0 {
                                    out_row[c] = v;
                                }
                            }
                        }
                    }
                    Lerc1TilePiece::Slice(chunk) => {
                        for &v in chunk {
                            'seek: while cur_r < r1 {
                                while cur_c < c1 {
                                    let idx = cur_r * hdr.width + cur_c;
                                    cur_c += 1;
                                    if mask[idx] != 0 {
                                        out[idx] = v;
                                        break 'seek;
                                    }
                                }
                                cur_r += 1;
                                cur_c = c0;
                            }
                        }
                    }
                },
            )?;
            c0 += tile_w;
        }
        r0 += tile_h;
    }

    Ok(out)
}

enum Lerc1TilePiece<'a> {
    Const(f32, usize),
    Slice(&'a [f32]),
}

#[allow(clippy::too_many_arguments)]
fn stream_lerc1_tile(
    src: &[u8],
    pos: &mut usize,
    n_valid: usize,
    max_z_error: f64,
    max_z_in_img: f32,
    scratch: &mut Vec<u32>,
    mut on_piece: impl FnMut(Lerc1TilePiece<'_>),
) -> Result<()> {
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
        2 => {
            on_piece(Lerc1TilePiece::Const(0.0, n_valid));
            Ok(())
        }
        3 => {
            on_piece(Lerc1TilePiece::Const(offset, n_valid));
            Ok(())
        }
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
            let mut tmp = [0.0f32; 512];
            let raw = &src[*pos..end];
            for group in raw.chunks(512 * 4) {
                let mut n = 0usize;
                for c in group.chunks_exact(4) {
                    tmp[n] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    n += 1;
                }
                on_piece(Lerc1TilePiece::Slice(&tmp[..n]));
            }
            *pos = end;
            Ok(())
        }
        _ => {
            let scale = 2.0 * max_z_error;
            let base = f64::from(offset);
            let mut tmp = [0.0f32; 512];
            let used = bitstuff_decode_v2_chunked(&src[*pos..], n_valid, scratch, |q_chunk| {
                for sub in q_chunk.chunks(512) {
                    for (dst, &q) in tmp[..sub.len()].iter_mut().zip(sub.iter()) {
                        *dst = ((base + f64::from(q) * scale) as f32).min(max_z_in_img);
                    }
                    on_piece(Lerc1TilePiece::Slice(&tmp[..sub.len()]));
                }
            })?;
            *pos += used;
            Ok(())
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
