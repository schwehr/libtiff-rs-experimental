// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LERC `BitStuffer` (v1/v2 MSB-word-packed and v3+ LSB-byte-packed) and `RLE` bitmask codecs.

use crate::error::{LercError, Result, reserve_exact_or_limit};

/// Bit-packing flavor matching LERC format versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitStuffFlavor {
    /// LERC1 (`CntZImage`) and LERC2 v2: MSB-first packing into 32-bit little-endian words,
    /// with the trailing partial word right-aligned to `ceil(rem_bits / 8)` LE bytes.
    V2,
    /// LERC2 v3..=v6: LSB-first bit stream truncated to `ceil(total_bits / 8)` bytes.
    V3Plus,
}

/// Compress raw byte slice using LERC signed-16-bit RLE (`-32767..=-1` run, `1..=32767` literals,
/// `-32768` EOF sentinel).
#[must_use]
pub fn rle_encode_bytes(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() / 2 + 8);
    let mut i = 0usize;
    let n = src.len();

    while i < n {
        // Count run of identical bytes starting at `i` (capped at 32767 per token).
        let first = src[i];
        let mut run = 1usize;
        while i + run < n && run < 32767 && src[i + run] == first {
            run += 1;
        }
        if run >= 3 {
            let neg = -i16::try_from(run).expect("run <= 32767");
            out.extend_from_slice(&neg.to_le_bytes());
            out.push(first);
            i += run;
            continue;
        }

        // Accumulate literal bytes until a run of >= 3 identical bytes begins (or 32767 limit).
        let lit_start = i;
        i += run;
        while i < n && (i - lit_start) < 32767 {
            let b = src[i];
            if i + 2 < n && src[i + 1] == b && src[i + 2] == b {
                break;
            }
            i += 1;
        }
        let lit_len = i - lit_start;
        let pos_cnt = i16::try_from(lit_len).expect("lit_len <= 32767");
        out.extend_from_slice(&pos_cnt.to_le_bytes());
        out.extend_from_slice(&src[lit_start..i]);
    }

    // EOF marker (-32768 = 0x8000)
    out.extend_from_slice(&i16::MIN.to_le_bytes());
    out
}

#[inline]
fn ensure_rle_capacity(
    out: &mut Vec<u8>,
    next_len: usize,
    expected_len: usize,
    max_bytes: usize,
) -> Result<()> {
    if next_len > out.capacity() {
        let new_cap = out
            .capacity()
            .saturating_mul(2)
            .max(next_len)
            .min(expected_len);
        reserve_exact_or_limit(out, new_cap - out.len(), new_cap, max_bytes)?;
    }
    Ok(())
}

/// Decompress LERC RLE byte stream into `expected_len` bytes, enforcing bounds and anti-DoS caps.
pub fn rle_decode_bytes(src: &[u8], expected_len: usize, max_bytes: usize) -> Result<Vec<u8>> {
    if expected_len > max_bytes {
        return Err(LercError::AllocationLimit {
            requested: expected_len,
            limit: max_bytes,
        });
    }
    let init_cap = expected_len.min(64 * 1024);
    let mut out = Vec::new();
    if init_cap > 0 {
        reserve_exact_or_limit(&mut out, init_cap, init_cap, max_bytes)?;
    }
    let mut pos = 0usize;

    loop {
        if pos + 2 > src.len() {
            return Err(LercError::Truncated("LERC RLE stream missing EOF sentinel"));
        }
        let cmd = i16::from_le_bytes([src[pos], src[pos + 1]]);
        pos += 2;
        if cmd == i16::MIN {
            break;
        }
        if cmd == 0 {
            return Err(LercError::CorruptData("LERC RLE zero-length token"));
        }
        if cmd < 0 {
            let count = (-i32::from(cmd)) as usize;
            let val = *src
                .get(pos)
                .ok_or(LercError::Truncated("LERC RLE run byte missing"))?;
            pos += 1;
            let next_len = out.len().saturating_add(count);
            if next_len > expected_len {
                return Err(LercError::CorruptData(
                    "LERC RLE run exceeds expected mask byte size",
                ));
            }
            ensure_rle_capacity(&mut out, next_len, expected_len, max_bytes)?;
            out.resize(next_len, val);
        } else {
            let count = cmd as usize;
            let end = pos + count;
            let lits = src
                .get(pos..end)
                .ok_or(LercError::Truncated("LERC RLE literals truncated"))?;
            pos = end;
            let next_len = out.len().saturating_add(count);
            if next_len > expected_len {
                return Err(LercError::CorruptData(
                    "LERC RLE literals exceed expected mask byte size",
                ));
            }
            ensure_rle_capacity(&mut out, next_len, expected_len, max_bytes)?;
            out.extend_from_slice(lits);
        }
    }

    if out.len() != expected_len {
        return Err(LercError::CorruptData(
            "LERC RLE decoded byte count does not match mask size",
        ));
    }
    Ok(out)
}

/// Convert `n_pixels` valid-pixel bytes (`0` = invalid, non-zero = valid) to a packed MSB-first
/// bitmask (`0xff`-initialized so trailing padding bits are `1`) and RLE-compress it.
#[must_use]
pub fn rle_compress_mask(mask: &[u8]) -> Vec<u8> {
    let n_bytes = mask.len().div_ceil(8);
    let mut bitmask = vec![0xffu8; n_bytes];
    for (idx, &m) in mask.iter().enumerate() {
        if m == 0 {
            bitmask[idx >> 3] &= !(1u8 << (7 - (idx & 7)));
        }
    }
    rle_encode_bytes(&bitmask)
}

/// Decompress an RLE-compressed `BitMask` directly into `mask_out` (`0`/`1` bytes) and return the
/// count of valid (`!= 0`) pixels.
pub(crate) fn rle_decompress_mask_into(src: &[u8], mask_out: &mut [u8]) -> Result<usize> {
    let n_pixels = mask_out.len();
    let packed_len = n_pixels.div_ceil(8);
    let packed = rle_decode_bytes(src, packed_len, n_pixels.max(8))?;
    let mut valid = 0usize;
    let full_bytes = n_pixels / 8;
    for (chunk, &b) in mask_out[..full_bytes * 8]
        .chunks_exact_mut(8)
        .zip(packed[..full_bytes].iter())
    {
        chunk[0] = (b >> 7) & 1;
        chunk[1] = (b >> 6) & 1;
        chunk[2] = (b >> 5) & 1;
        chunk[3] = (b >> 4) & 1;
        chunk[4] = (b >> 3) & 1;
        chunk[5] = (b >> 2) & 1;
        chunk[6] = (b >> 1) & 1;
        chunk[7] = b & 1;
        valid += b.count_ones() as usize;
    }
    let rem = n_pixels & 7;
    if rem != 0 {
        let last_b = packed[full_bytes];
        for r in 0..rem {
            let bit = (last_b >> (7 - r)) & 1;
            mask_out[full_bytes * 8 + r] = bit;
            valid += usize::from(bit);
        }
    }
    Ok(valid)
}

/// Decompress an RLE-compressed `BitMask` into `n_pixels` (`0`/`1`) bytes.
pub fn rle_decompress_mask(src: &[u8], n_pixels: usize, max_bytes: usize) -> Result<Vec<u8>> {
    let packed_len = n_pixels.div_ceil(8);
    let total_req = n_pixels.saturating_add(packed_len);
    if total_req > max_bytes {
        return Err(LercError::AllocationLimit {
            requested: total_req,
            limit: max_bytes,
        });
    }
    let mut mask = Vec::new();
    if n_pixels > 0 {
        reserve_exact_or_limit(&mut mask, n_pixels, total_req, max_bytes)?;
        mask.resize(n_pixels, 0);
    }
    let _ = rle_decompress_mask_into(src, &mut mask)?;
    Ok(mask)
}

/// Write a `BitStuffer` element count header (`1`, `2`, or `4` bytes) and return the number of
/// bits per element (`0..=32`).
#[must_use]
pub fn bit_width_for_max(max_val: u32) -> usize {
    if max_val == 0 {
        0
    } else {
        (32 - max_val.leading_zeros()) as usize
    }
}

/// Encode `values` using `BitStuffer` with explicit `flavor` (`V2` or `V3Plus`).
pub fn bitstuff_encode(values: &[u32], flavor: BitStuffFlavor, out: &mut Vec<u8>) -> Result<()> {
    let max_val = values.iter().copied().max().unwrap_or(0);
    let num_bits = if values.is_empty() {
        0
    } else {
        bit_width_for_max(max_val).max(1)
    };
    bitstuff_encode_with_bits(values, num_bits, flavor, out)
}

/// Encode `values` when the caller has already determined `num_bits` (`>= 1` if non-empty).
pub(crate) fn bitstuff_encode_with_bits(
    values: &[u32],
    num_bits: usize,
    flavor: BitStuffFlavor,
    out: &mut Vec<u8>,
) -> Result<()> {
    let _ = bitstuff_encode_with_bits_budget(values, num_bits, flavor, usize::MAX, out)?;
    Ok(())
}

/// Encode `values` with known `num_bits`, skipping flat packing (`Ok(false)`) when the result
/// cannot be strictly smaller than `byte_budget`.
pub(crate) fn bitstuff_encode_with_bits_budget(
    values: &[u32],
    num_bits: usize,
    flavor: BitStuffFlavor,
    byte_budget: usize,
    out: &mut Vec<u8>,
) -> Result<bool> {
    let n = values.len();
    let num_bits = if n == 0 { 0 } else { num_bits.clamp(1, 32) };

    let Ok(n_u32) = u32::try_from(n) else {
        return Err(LercError::Overflow("BitStuffer element count exceeds u32"));
    };
    let (len_flag, len_bytes) = if u8::try_from(n).is_ok() {
        (2u8 << 6, 1usize)
    } else if u16::try_from(n).is_ok() {
        (1u8 << 6, 2usize)
    } else {
        (0u8, 4usize)
    };

    if n == 0 {
        if 1 + len_bytes >= byte_budget {
            return Ok(false);
        }
        out.push(len_flag);
        out.extend_from_slice(&n_u32.to_le_bytes()[..len_bytes]);
        return Ok(true);
    }

    let flat_bytes = match flavor {
        BitStuffFlavor::V2 => (n * num_bits).div_ceil(32) * 4,
        BitStuffFlavor::V3Plus => (n * num_bits).div_ceil(8),
    };
    let max_body_budget = byte_budget.saturating_sub(1 + len_bytes);
    let effective_limit = flat_bytes.min(max_body_budget);

    if flavor == BitStuffFlavor::V3Plus
        && n >= 8
        && (4..32).contains(&num_bits)
        && try_bitstuff_v3_lut(
            values,
            num_bits,
            len_flag,
            len_bytes,
            n_u32,
            effective_limit,
            out,
        )
    {
        return Ok(true);
    }

    if 1 + len_bytes + flat_bytes >= byte_budget {
        return Ok(false);
    }

    let hdr = len_flag | (num_bits as u8);
    out.push(hdr);
    out.extend_from_slice(&n_u32.to_le_bytes()[..len_bytes]);

    match flavor {
        BitStuffFlavor::V2 => bitstuff_v2_pack(values, num_bits, out),
        BitStuffFlavor::V3Plus => bitstuff_v3_pack(values, num_bits, out),
    }
    Ok(true)
}

fn try_bitstuff_v3_lut(
    values: &[u32],
    num_bits: usize,
    len_flag: u8,
    len_bytes: usize,
    n_u32: u32,
    effective_limit: usize,
    out: &mut Vec<u8>,
) -> bool {
    let n = values.len();
    let mut max_n_nz = 31usize;
    if 1 + (16 * num_bits).div_ceil(8) + (n * 5).div_ceil(8) >= effective_limit {
        max_n_nz = 15;
    }
    if 1 + (8 * num_bits).div_ceil(8) + (n * 4).div_ceil(8) >= effective_limit {
        max_n_nz = 7;
    }
    if 1 + (4 * num_bits).div_ceil(8) + (n * 3).div_ceil(8) >= effective_limit {
        max_n_nz = 3;
    }
    if 1 + (2 * num_bits).div_ceil(8) + (n * 2).div_ceil(8) >= effective_limit {
        max_n_nz = 1;
    }
    if 1 + num_bits.div_ceil(8) + n.div_ceil(8) >= effective_limit {
        return false;
    }

    if n <= 64 && (4..=15).contains(&max_n_nz) {
        let mut seen = 0u64;
        for &v in values {
            let bit = 1u64 << ((v.wrapping_mul(0x9E37_79B9) >> 26) & 63);
            if v != 0 {
                seen |= bit;
            }
        }
        if (seen.count_ones() as usize) > max_n_nz {
            return false;
        }
    }

    let mut uniq = [0u32; 32];
    let mut n_lut = 1usize; // index 0 is reserved for 0
    let mut raw_idxs = [0u8; 64];

    if n <= 64 && max_n_nz <= 3 {
        for (dst, &v) in raw_idxs[..n].iter_mut().zip(values.iter()) {
            if v == 0 {
                *dst = 0;
                continue;
            }
            let mut found = 0u8;
            for (k, &uk) in uniq[1..n_lut].iter().enumerate() {
                if uk == v {
                    found = (k + 1) as u8;
                    break;
                }
            }
            if found == 0 {
                if n_lut > max_n_nz {
                    return false;
                }
                found = n_lut as u8;
                uniq[n_lut] = v;
                n_lut += 1;
            }
            *dst = found;
        }
    } else if n <= 64 {
        let mut ids = [0u8; 64]; // 0 = empty, 1..=31 = index in uniq
        for (dst, &v) in raw_idxs[..n].iter_mut().zip(values.iter()) {
            if v == 0 {
                *dst = 0;
                continue;
            }
            let mut h = ((v.wrapping_mul(0x9E37_79B9)) >> 26) as usize & 63;
            let id = loop {
                let cur_id = ids[h];
                if cur_id == 0 {
                    if n_lut > max_n_nz {
                        return false;
                    }
                    let new_id = n_lut as u8;
                    ids[h] = new_id;
                    uniq[n_lut] = v;
                    n_lut += 1;
                    break new_id;
                }
                if uniq[usize::from(cur_id)] == v {
                    break cur_id;
                }
                h = (h + 1) & 63;
            };
            *dst = id;
        }
    } else {
        let mut ids = [0u8; 64]; // 0 = empty, 1..=31 = index in uniq
        for &v in values {
            if v == 0 {
                continue;
            }
            let mut h = ((v.wrapping_mul(0x9E37_79B9)) >> 26) as usize & 63;
            loop {
                let cur_id = ids[h];
                if cur_id == 0 {
                    if n_lut > max_n_nz {
                        return false;
                    }
                    ids[h] = n_lut as u8;
                    uniq[n_lut] = v;
                    n_lut += 1;
                    break;
                }
                if uniq[usize::from(cur_id)] == v {
                    break;
                }
                h = (h + 1) & 63;
            }
        }
    }

    if n_lut < 2 {
        return false;
    }
    let idx_bits = bit_width_for_max((n_lut - 1) as u32);
    let lut_bytes = ((n_lut - 1) * num_bits).div_ceil(8);
    let idx_bytes = (n * idx_bits).div_ceil(8);
    if 1 + lut_bytes + idx_bytes >= effective_limit {
        return false;
    }

    let hdr = len_flag | 0x20 | (num_bits as u8);
    out.push(hdr);
    out.extend_from_slice(&n_u32.to_le_bytes()[..len_bytes]);
    out.push(n_lut as u8);

    if n <= 64 {
        let n_nz = n_lut - 1;
        if n_nz == 1 {
            // Single unique non-zero value: already sorted, raw_idxs already contains only 0 and 1.
            bitstuff_v3_pack(&uniq[1..2], num_bits, out);
        } else {
            let mut packed = [0u64; 32];
            for (slot, k) in packed[..n_nz].iter_mut().zip(1..n_lut) {
                *slot = (u64::from(uniq[k]) << 8) | (k as u64);
            }
            for i in 1..n_nz {
                let x = packed[i];
                let mut j = i;
                while j > 0 && packed[j - 1] > x {
                    packed[j] = packed[j - 1];
                    j -= 1;
                }
                packed[j] = x;
            }
            let mut remap = [0u8; 32];
            for (pos, &p) in packed[..n_nz].iter().enumerate() {
                uniq[pos + 1] = (p >> 8) as u32;
                remap[(p as usize) & 0xff] = (pos + 1) as u8;
            }
            bitstuff_v3_pack(&uniq[1..n_lut], num_bits, out);
            for rid in &mut raw_idxs[..n] {
                *rid = remap[usize::from(*rid)];
            }
        }
        bitstuff_v3_pack_u8(&raw_idxs[..n], idx_bits, out);
    } else {
        uniq[1..n_lut].sort_unstable();
        bitstuff_v3_pack(&uniq[1..n_lut], num_bits, out);
        let mut idxs = Vec::with_capacity(n);
        for &v in values {
            if v == 0 {
                idxs.push(0);
            } else {
                let pos = uniq[1..n_lut]
                    .binary_search(&v)
                    .expect("value present in LUT");
                idxs.push((pos + 1) as u32);
            }
        }
        bitstuff_v3_pack(&idxs, idx_bits, out);
    }
    true
}

fn bitstuff_v2_pack(values: &[u32], num_bits: usize, out: &mut Vec<u8>) {
    let total_bits = values.len() * num_bits;
    let num_u32 = total_bits.div_ceil(32);
    let rem_bits = total_bits % 32;
    let last_bytes = if rem_bits == 0 {
        4
    } else {
        rem_bits.div_ceil(8)
    };

    let mut cur_word: u32 = 0;
    let mut bit_pos: usize = 32; // free bits remaining in `cur_word` from MSB down
    let mut words_emitted = 0usize;
    let mask = if num_bits == 32 {
        u32::MAX
    } else {
        (1u32 << num_bits) - 1
    };

    for &val in values {
        let masked = val & mask;
        if num_bits <= bit_pos {
            bit_pos -= num_bits;
            cur_word |= masked << bit_pos;
            if bit_pos == 0 {
                out.extend_from_slice(&cur_word.to_le_bytes());
                cur_word = 0;
                bit_pos = 32;
                words_emitted += 1;
            }
        } else {
            let hi_bits = bit_pos;
            let lo_bits = num_bits - hi_bits;
            cur_word |= masked >> lo_bits;
            out.extend_from_slice(&cur_word.to_le_bytes());
            words_emitted += 1;
            bit_pos = 32 - lo_bits;
            cur_word = masked << bit_pos;
        }
    }

    if words_emitted < num_u32 {
        debug_assert!(bit_pos < 32);
        let shifted = cur_word >> ((4 - last_bytes) * 8);
        out.extend_from_slice(&shifted.to_le_bytes()[..last_bytes]);
    }
}

fn bitstuff_v3_pack(values: &[u32], num_bits: usize, out: &mut Vec<u8>) {
    let total_bytes = (values.len() * num_bits).div_ceil(8);
    let start = out.len();
    out.resize(start + total_bytes, 0);
    let dst = &mut out[start..];

    if num_bits == 32 {
        for (chunk, &val) in dst.chunks_exact_mut(4).zip(values.iter()) {
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        return;
    }
    if num_bits == 16 {
        let mut word_chunks = dst.chunks_exact_mut(4);
        let mut pairs = values.chunks_exact(2);
        for (chunk, pair) in word_chunks.by_ref().zip(pairs.by_ref()) {
            let w = (pair[0] & 0xFFFF) | ((pair[1] & 0xFFFF) << 16);
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        if let [rem] = pairs.remainder() {
            let tail = dst.len() - 2;
            dst[tail..].copy_from_slice(&((*rem as u16).to_le_bytes()));
        }
        return;
    }
    if num_bits == 8 {
        let mut word_chunks = dst.chunks_exact_mut(4);
        let mut quads = values.chunks_exact(4);
        for (chunk, quad) in word_chunks.by_ref().zip(quads.by_ref()) {
            chunk[0] = quad[0] as u8;
            chunk[1] = quad[1] as u8;
            chunk[2] = quad[2] as u8;
            chunk[3] = quad[3] as u8;
        }
        let rem_off = (values.len() / 4) * 4;
        for (i, &val) in quads.remainder().iter().enumerate() {
            dst[rem_off + i] = val as u8;
        }
        return;
    }

    let mask = (1u64 << num_bits) - 1;
    let nb = num_bits as u32;
    let mut buf: u64 = 0;
    let mut bits_in_buf: u32 = 0;
    let mut full_words = 0usize;
    if num_bits <= 16 {
        let nb2 = nb * 2;
        let mut pairs = values.chunks_exact(2);
        for pair in pairs.by_ref() {
            let packed2 = (u64::from(pair[0]) & mask) | ((u64::from(pair[1]) & mask) << nb);
            buf |= packed2 << bits_in_buf;
            bits_in_buf += nb2;
            if bits_in_buf >= 32 {
                let p = full_words * 4;
                dst[p..p + 4].copy_from_slice(&(buf as u32).to_le_bytes());
                full_words += 1;
                buf >>= 32;
                bits_in_buf -= 32;
            }
        }
        if let [rem] = pairs.remainder() {
            buf |= (u64::from(*rem) & mask) << bits_in_buf;
            bits_in_buf += nb;
            if bits_in_buf >= 32 {
                let p = full_words * 4;
                dst[p..p + 4].copy_from_slice(&(buf as u32).to_le_bytes());
                full_words += 1;
                buf >>= 32;
                bits_in_buf -= 32;
            }
        }
    } else {
        for &val in values {
            buf |= (u64::from(val) & mask) << bits_in_buf;
            bits_in_buf += nb;
            if bits_in_buf >= 32 {
                let p = full_words * 4;
                dst[p..p + 4].copy_from_slice(&(buf as u32).to_le_bytes());
                full_words += 1;
                buf >>= 32;
                bits_in_buf -= 32;
            }
        }
    }

    if bits_in_buf > 0 {
        let p = full_words * 4;
        let rem_bytes = bits_in_buf.div_ceil(8) as usize;
        dst[p..p + rem_bytes].copy_from_slice(&(buf as u32).to_le_bytes()[..rem_bytes]);
    }
}

fn bitstuff_v3_pack_u8(values: &[u8], num_bits: usize, out: &mut Vec<u8>) {
    let total_bytes = (values.len() * num_bits).div_ceil(8);
    let start = out.len();
    out.resize(start + total_bytes, 0);
    let dst = &mut out[start..];

    if num_bits == 1 {
        let mut chunks = values.chunks_exact(8);
        for (d, c) in dst.iter_mut().zip(chunks.by_ref()) {
            *d = (c[0] & 1)
                | ((c[1] & 1) << 1)
                | ((c[2] & 1) << 2)
                | ((c[3] & 1) << 3)
                | ((c[4] & 1) << 4)
                | ((c[5] & 1) << 5)
                | ((c[6] & 1) << 6)
                | ((c[7] & 1) << 7);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut b = 0u8;
            for (i, &v) in rem.iter().enumerate() {
                b |= (v & 1) << i;
            }
            dst[total_bytes - 1] = b;
        }
        return;
    }
    if num_bits == 2 {
        let mut chunks = values.chunks_exact(4);
        for (d, c) in dst.iter_mut().zip(chunks.by_ref()) {
            *d = (c[0] & 3) | ((c[1] & 3) << 2) | ((c[2] & 3) << 4) | ((c[3] & 3) << 6);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut b = 0u8;
            for (i, &v) in rem.iter().enumerate() {
                b |= (v & 3) << (i * 2);
            }
            dst[total_bytes - 1] = b;
        }
        return;
    }
    if num_bits == 4 {
        let mut chunks = values.chunks_exact(2);
        for (d, c) in dst.iter_mut().zip(chunks.by_ref()) {
            *d = (c[0] & 15) | ((c[1] & 15) << 4);
        }
        if let [rem] = chunks.remainder() {
            dst[total_bytes - 1] = *rem & 15;
        }
        return;
    }

    let mask = (1u64 << num_bits) - 1;
    let nb = num_bits as u32;
    let nb2 = nb * 2;
    let mut buf: u64 = 0;
    let mut bits_in_buf: u32 = 0;
    let mut full_words = 0usize;
    let mut pairs = values.chunks_exact(2);
    for p in pairs.by_ref() {
        let packed2 = (u64::from(p[0]) & mask) | ((u64::from(p[1]) & mask) << nb);
        buf |= packed2 << bits_in_buf;
        bits_in_buf += nb2;
        if bits_in_buf >= 32 {
            let off = full_words * 4;
            dst[off..off + 4].copy_from_slice(&(buf as u32).to_le_bytes());
            full_words += 1;
            buf >>= 32;
            bits_in_buf -= 32;
        }
    }
    if let [rem] = pairs.remainder() {
        buf |= (u64::from(*rem) & mask) << bits_in_buf;
        bits_in_buf += nb;
        if bits_in_buf >= 32 {
            let off = full_words * 4;
            dst[off..off + 4].copy_from_slice(&(buf as u32).to_le_bytes());
            full_words += 1;
            buf >>= 32;
            bits_in_buf -= 32;
        }
    }

    if bits_in_buf > 0 {
        let p = full_words * 4;
        let rem_bytes = bits_in_buf.div_ceil(8) as usize;
        dst[p..p + rem_bytes].copy_from_slice(&(buf as u32).to_le_bytes()[..rem_bytes]);
    }
}

#[inline]
fn parse_bitstuff_header(
    src: &[u8],
    _flavor: BitStuffFlavor,
) -> Result<(usize, bool, usize, usize)> {
    let &hdr = src
        .first()
        .ok_or(LercError::Truncated("BitStuffer header byte missing"))?;
    let raw_bits = usize::from(hdr & 0x3f);
    let (is_lut, num_bits) = if raw_bits <= 32 {
        (false, raw_bits)
    } else {
        (true, raw_bits & 0x1f)
    };
    let len_flag = (hdr >> 6) & 3;
    if len_flag == 2 {
        let &cnt = src
            .get(1)
            .ok_or(LercError::Truncated("BitStuffer element count truncated"))?;
        return Ok((usize::from(cnt), is_lut, num_bits, 2));
    }
    let len_bytes = match len_flag {
        0 => 4usize,
        1 => 2usize,
        _ => return Err(LercError::CorruptData("BitStuffer invalid length width 3")),
    };
    let mut pos = 1usize;
    if pos + len_bytes > src.len() {
        return Err(LercError::Truncated("BitStuffer element count truncated"));
    }
    let mut cnt_buf = [0u8; 4];
    cnt_buf[..len_bytes].copy_from_slice(&src[pos..pos + len_bytes]);
    pos += len_bytes;
    let num_elements = u32::from_le_bytes(cnt_buf) as usize;
    Ok((num_elements, is_lut, num_bits, pos))
}

#[inline]
fn bitstuff_payload_slice(
    src: &[u8],
    pos: usize,
    num_elements: usize,
    num_bits: usize,
) -> Result<(&[u8], usize)> {
    let total_bits = num_elements
        .checked_mul(num_bits)
        .ok_or(LercError::Overflow("BitStuffer payload bit count"))?;
    let total_bytes = total_bits.div_ceil(8);
    let data_end = pos
        .checked_add(total_bytes)
        .ok_or(LercError::Overflow("BitStuffer payload end offset"))?;
    let data = src
        .get(pos..data_end)
        .ok_or(LercError::Truncated("BitStuffer payload truncated"))?;
    Ok((data, data_end))
}

/// Decode `BitStuffer` payload from `src`, returning `(values, bytes_consumed)`.
/// Rejects `num_bits > 32`, invalid `0x80` (`num_bits == 0` with `num_elements > 0`),
/// count mismatches, and truncation.
pub fn bitstuff_decode(
    src: &[u8],
    flavor: BitStuffFlavor,
    expected_count: Option<usize>,
    max_elements: usize,
) -> Result<(Vec<u32>, usize)> {
    let (num_elements, is_lut, num_bits, pos) = parse_bitstuff_header(src, flavor)?;
    if num_elements > max_elements {
        return Err(LercError::AllocationLimit {
            requested: num_elements,
            limit: max_elements,
        });
    }
    if let Some(exp) = expected_count
        && num_elements != exp
    {
        return Err(LercError::CorruptData(
            "BitStuffer element count does not match expected block size",
        ));
    }
    if num_elements > 0 && !is_lut && num_bits > 0 {
        let _ = bitstuff_payload_slice(src, pos, num_elements, num_bits)?;
    }
    let mut out = Vec::new();
    crate::error::reserve_exact_or_limit(&mut out, num_elements, num_elements, max_elements)?;
    out.resize(num_elements, 0);
    let used = bitstuff_decode_into(src, flavor, &mut out)?;
    Ok((out, used))
}

type PreparedBitstuffLut<'a> = ([u32; 256], u8, &'a [u8], usize, usize);

fn prepare_bitstuff_lut(
    src: &[u8],
    flavor: BitStuffFlavor,
    num_bits: usize,
    mut pos: usize,
    n_elems: usize,
) -> Result<PreparedBitstuffLut<'_>> {
    let &n_lut = src
        .get(pos)
        .ok_or(LercError::Truncated("BitStuffer2 LUT size missing"))?;
    pos += 1;
    if n_lut < 2 {
        return Err(LercError::CorruptData("BitStuffer2 LUT n_lut < 2"));
    }
    let n_nz = usize::from(n_lut) - 1;
    let lut_bits = n_nz
        .checked_mul(num_bits)
        .ok_or(LercError::Overflow("BitStuffer2 LUT bit count"))?;
    let lut_bytes = lut_bits.div_ceil(8);
    let lut_end = pos
        .checked_add(lut_bytes)
        .ok_or(LercError::Overflow("BitStuffer2 LUT end offset"))?;
    let lut_data = src
        .get(pos..lut_end)
        .ok_or(LercError::Truncated("BitStuffer2 LUT entries truncated"))?;
    let mut lut = [0u32; 256];
    match flavor {
        BitStuffFlavor::V2 => bitstuff_v2_unpack_slice(lut_data, &mut lut[1..=n_nz], num_bits),
        BitStuffFlavor::V3Plus => bitstuff_v3_unpack_slice(lut_data, &mut lut[1..=n_nz], num_bits),
    }
    pos = lut_end;

    let idx_bits = bit_width_for_max(u32::from(n_lut - 1));
    let idx_total_bits = n_elems
        .checked_mul(idx_bits)
        .ok_or(LercError::Overflow("BitStuffer2 LUT index bit count"))?;
    let idx_bytes = idx_total_bits.div_ceil(8);
    let idx_end = pos
        .checked_add(idx_bytes)
        .ok_or(LercError::Overflow("BitStuffer2 LUT index end offset"))?;
    let idx_data = src
        .get(pos..idx_end)
        .ok_or(LercError::Truncated("BitStuffer2 LUT indices truncated"))?;
    Ok((lut, n_lut, idx_data, idx_bits, idx_end))
}

#[inline(never)]
fn bitstuff_decode_lut(
    src: &[u8],
    flavor: BitStuffFlavor,
    num_bits: usize,
    pos: usize,
    out: &mut [u32],
) -> Result<usize> {
    let (lut, n_lut, idx_data, idx_bits, idx_end) =
        prepare_bitstuff_lut(src, flavor, num_bits, pos, out.len())?;
    match flavor {
        BitStuffFlavor::V2 => bitstuff_v2_unpack_slice(idx_data, out, idx_bits),
        BitStuffFlavor::V3Plus => bitstuff_v3_unpack_slice(idx_data, out, idx_bits),
    }
    let n_lut_u32 = u32::from(n_lut);
    for slot in out.iter_mut() {
        if *slot >= n_lut_u32 {
            return Err(LercError::CorruptData(
                "BitStuffer2 LUT index out of bounds",
            ));
        }
        *slot = lut[*slot as usize];
    }
    Ok(idx_end)
}

/// Decode `BitStuffer` v2 payload in bounded chunks using caller-provided scratch (`<= 4096` `u32`s),
/// never allocating a full-tile `Vec<u32>`. Returns total bytes consumed from `src`.
pub(crate) fn bitstuff_decode_v2_chunked(
    src: &[u8],
    expected_count: usize,
    scratch: &mut Vec<u32>,
    mut on_chunk: impl FnMut(&[u32]),
) -> Result<usize> {
    let (num_elements, is_lut, num_bits, pos) = parse_bitstuff_header(src, BitStuffFlavor::V2)?;
    if num_elements != expected_count {
        return Err(LercError::CorruptData(
            "BitStuffer element count does not match expected block size",
        ));
    }
    if num_elements == 0 {
        return Ok(pos);
    }
    if !is_lut && num_bits == 0 {
        return Err(LercError::CorruptData(
            "BitStuffer num_bits == 0 for non-empty block",
        ));
    }

    let chunk_cap = num_elements.min(4096);
    if scratch.len() < chunk_cap {
        let extra = chunk_cap - scratch.len();
        let req = chunk_cap.saturating_mul(core::mem::size_of::<u32>());
        crate::error::reserve_exact_or_limit(scratch, extra, req, req)?;
        scratch.resize(chunk_cap, 0);
    }

    if is_lut {
        let (lut, n_lut, idx_data, idx_bits, idx_end) =
            prepare_bitstuff_lut(src, BitStuffFlavor::V2, num_bits, pos, num_elements)?;
        let n_lut_u32 = u32::from(n_lut);
        let mut unpacker = BitStuffV2Unpacker::new(idx_data, num_elements, idx_bits);
        while unpacker.remaining > 0 {
            let take = unpacker.remaining.min(chunk_cap);
            let chunk = &mut scratch[..take];
            unpacker.unpack_next(chunk);
            for slot in chunk.iter_mut() {
                if *slot >= n_lut_u32 {
                    return Err(LercError::CorruptData(
                        "BitStuffer2 LUT index out of bounds",
                    ));
                }
                *slot = lut[*slot as usize];
            }
            on_chunk(chunk);
        }
        return Ok(idx_end);
    }

    let (data, data_end) = bitstuff_payload_slice(src, pos, num_elements, num_bits)?;
    let mut unpacker = BitStuffV2Unpacker::new(data, num_elements, num_bits);
    while unpacker.remaining > 0 {
        let take = unpacker.remaining.min(chunk_cap);
        let chunk = &mut scratch[..take];
        unpacker.unpack_next(chunk);
        on_chunk(chunk);
    }
    Ok(data_end)
}

/// Decode `BitStuffer` payload directly into caller-provided `out` without heap allocation.
#[inline]
pub(crate) fn bitstuff_decode_into(
    src: &[u8],
    flavor: BitStuffFlavor,
    out: &mut [u32],
) -> Result<usize> {
    let (num_elements, is_lut, num_bits, pos) = parse_bitstuff_header(src, flavor)?;
    if num_elements != out.len() {
        return Err(LercError::CorruptData(
            "BitStuffer element count does not match expected block size",
        ));
    }
    if num_elements == 0 {
        return Ok(pos);
    }
    if !is_lut && num_bits == 0 {
        return Err(LercError::CorruptData(
            "BitStuffer num_bits == 0 for non-empty block",
        ));
    }

    if is_lut {
        return bitstuff_decode_lut(src, flavor, num_bits, pos, out);
    }

    let (data, data_end) = bitstuff_payload_slice(src, pos, num_elements, num_bits)?;

    match flavor {
        BitStuffFlavor::V2 => bitstuff_v2_unpack_slice(data, out, num_bits),
        BitStuffFlavor::V3Plus => bitstuff_v3_unpack_slice(data, out, num_bits),
    }
    Ok(data_end)
}

struct BitStuffV2Unpacker<'a> {
    data: &'a [u8],
    num_u32: usize,
    rem_bits: usize,
    last_bytes: usize,
    w_idx: usize,
    cur_word: u32,
    bit_pos: usize,
    num_bits: usize,
    mask: u32,
    remaining: usize,
}

impl<'a> BitStuffV2Unpacker<'a> {
    #[inline]
    fn read_word(
        data: &[u8],
        w_idx: usize,
        num_u32: usize,
        rem_bits: usize,
        last_bytes: usize,
    ) -> u32 {
        let off = w_idx * 4;
        if w_idx + 1 < num_u32 || rem_bits == 0 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        } else {
            let mut b = [0u8; 4];
            b[..last_bytes].copy_from_slice(&data[off..off + last_bytes]);
            u32::from_le_bytes(b) << ((4 - last_bytes) * 8)
        }
    }

    fn new(data: &'a [u8], num_elements: usize, num_bits: usize) -> Self {
        let total_bits = num_elements * num_bits;
        let num_u32 = total_bits.div_ceil(32);
        let rem_bits = total_bits % 32;
        let last_bytes = if rem_bits == 0 {
            4
        } else {
            rem_bits.div_ceil(8)
        };
        let cur_word = if num_elements > 0 {
            Self::read_word(data, 0, num_u32, rem_bits, last_bytes)
        } else {
            0
        };
        let mask = if num_bits == 32 {
            u32::MAX
        } else {
            (1u32 << num_bits) - 1
        };
        Self {
            data,
            num_u32,
            rem_bits,
            last_bytes,
            w_idx: 0,
            cur_word,
            bit_pos: 32,
            num_bits,
            mask,
            remaining: num_elements,
        }
    }

    #[inline]
    fn unpack_next(&mut self, out: &mut [u32]) {
        for dst in out.iter_mut() {
            self.remaining -= 1;
            if self.num_bits <= self.bit_pos {
                self.bit_pos -= self.num_bits;
                *dst = (self.cur_word >> self.bit_pos) & self.mask;
                if self.bit_pos == 0 && self.remaining > 0 {
                    self.w_idx += 1;
                    self.cur_word = Self::read_word(
                        self.data,
                        self.w_idx,
                        self.num_u32,
                        self.rem_bits,
                        self.last_bytes,
                    );
                    self.bit_pos = 32;
                }
            } else {
                let hi_bits = self.bit_pos;
                let lo_bits = self.num_bits - hi_bits;
                let hi = (self.cur_word & ((1u32 << hi_bits) - 1)) << lo_bits;
                self.w_idx += 1;
                self.cur_word = Self::read_word(
                    self.data,
                    self.w_idx,
                    self.num_u32,
                    self.rem_bits,
                    self.last_bytes,
                );
                self.bit_pos = 32 - lo_bits;
                let lo = self.cur_word >> self.bit_pos;
                *dst = (hi | lo) & self.mask;
            }
        }
    }
}

fn bitstuff_v2_unpack_slice(data: &[u8], out: &mut [u32], num_bits: usize) {
    let mut unpacker = BitStuffV2Unpacker::new(data, out.len(), num_bits);
    unpacker.unpack_next(out);
}

#[inline]
fn bitstuff_v3_unpack_slice(data: &[u8], out: &mut [u32], num_bits: usize) {
    match num_bits {
        32 => {
            for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(4)) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        8 => {
            for (dst, &b) in out.iter_mut().zip(data.iter()) {
                *dst = u32::from(b);
            }
        }
        16 => {
            for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(2)) {
                *dst = u32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        4 => {
            let pairs = out.len() / 2;
            for (pair, &b) in out[..pairs * 2].chunks_exact_mut(2).zip(data.iter()) {
                pair[0] = u32::from(b & 0x0f);
                pair[1] = u32::from(b >> 4);
            }
            if out.len() & 1 != 0 {
                out[pairs * 2] = u32::from(data[pairs] & 0x0f);
            }
        }
        2 => {
            let quads = out.len() / 4;
            for (quad, &b) in out[..quads * 4].chunks_exact_mut(4).zip(data.iter()) {
                quad[0] = u32::from(b & 0x03);
                quad[1] = u32::from((b >> 2) & 0x03);
                quad[2] = u32::from((b >> 4) & 0x03);
                quad[3] = u32::from(b >> 6);
            }
            let rem = out.len() & 3;
            if rem != 0 {
                let b = data[quads];
                for r in 0..rem {
                    out[quads * 4 + r] = u32::from((b >> (r * 2)) & 0x03);
                }
            }
        }
        _ => {
            let nb = num_bits as u32;
            let mask = (1u64 << num_bits) - 1;
            let mut buf: u64 = 0;
            let mut bits_in_buf: u32 = 0;
            let mut byte_pos: usize = 0;
            let data_len = data.len();
            let mut idx = 0usize;

            let mut bit_off = 0usize;
            if num_bits <= 14 {
                while idx + 4 <= out.len() {
                    let b_pos = bit_off >> 3;
                    let Some(bytes) = data.get(b_pos..b_pos + 8) else {
                        break;
                    };
                    let w = u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                        bytes[7],
                    ]) >> (bit_off & 7);
                    out[idx] = (w & mask) as u32;
                    out[idx + 1] = ((w >> nb) & mask) as u32;
                    out[idx + 2] = ((w >> (nb * 2)) & mask) as u32;
                    out[idx + 3] = ((w >> (nb * 3)) & mask) as u32;
                    idx += 4;
                    bit_off += num_bits * 4;
                }
            } else if num_bits <= 28 {
                while idx + 2 <= out.len() {
                    let b_pos = bit_off >> 3;
                    let Some(bytes) = data.get(b_pos..b_pos + 8) else {
                        break;
                    };
                    let w = u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                        bytes[7],
                    ]) >> (bit_off & 7);
                    out[idx] = (w & mask) as u32;
                    out[idx + 1] = ((w >> nb) & mask) as u32;
                    idx += 2;
                    bit_off += num_bits * 2;
                }
            }
            if idx > 0 {
                byte_pos = bit_off >> 3;
                let used_bits = (bit_off & 7) as u32;
                if byte_pos < data_len && used_bits > 0 {
                    buf = u64::from(data[byte_pos]) >> used_bits;
                    bits_in_buf = 8 - used_bits;
                    byte_pos += 1;
                }
            }

            while idx < out.len() {
                if bits_in_buf < nb {
                    while bits_in_buf <= 32 && byte_pos + 4 <= data_len {
                        let w = u32::from_le_bytes([
                            data[byte_pos],
                            data[byte_pos + 1],
                            data[byte_pos + 2],
                            data[byte_pos + 3],
                        ]);
                        buf |= u64::from(w) << bits_in_buf;
                        bits_in_buf += 32;
                        byte_pos += 4;
                    }
                    while bits_in_buf < nb && byte_pos < data_len {
                        buf |= u64::from(data[byte_pos]) << bits_in_buf;
                        bits_in_buf += 8;
                        byte_pos += 1;
                    }
                }
                out[idx] = (buf & mask) as u32;
                buf >>= nb;
                bits_in_buf -= nb;
                idx += 1;
            }
        }
    }
}

#[cfg(test)]
mod bitstuffer_cov_tests {
    use super::*;

    #[test]
    fn lut_degenerate_single_value_falls_back_cleanly() {
        let mut out = Vec::new();
        bitstuff_encode_with_bits(&[0u32; 64], 5, BitStuffFlavor::V3Plus, &mut out).unwrap();
        let (dec, _) = bitstuff_decode(&out, BitStuffFlavor::V3Plus, Some(64), 64).unwrap();
        assert_eq!(dec, vec![0u32; 64]);

        // Empty encode with too-small budget returns false cleanly.
        let mut b_empty = Vec::new();
        assert!(
            !bitstuff_encode_with_bits_budget(&[], 0, BitStuffFlavor::V3Plus, 1, &mut b_empty)
                .unwrap()
        );

        // LUT effective_limit smaller than minimal 1-entry LUT skips LUT cleanly.
        let mut b_tight = Vec::new();
        assert!(
            !bitstuff_encode_with_bits_budget(
                &[0u32; 64],
                4,
                BitStuffFlavor::V3Plus,
                10,
                &mut b_tight
            )
            .unwrap()
        );

        // Hash-bucket collision inside 64-slot LUT open addressing + pack_u8 remainder paths.
        let h1 = (1u32.wrapping_mul(0x9E37_79B9) >> 26) & 63;
        let collider = (2u32..1000)
            .find(|&v| ((v.wrapping_mul(0x9E37_79B9) >> 26) & 63) == h1)
            .unwrap();
        let mut vals_col = vec![0u32; 64];
        vals_col[0] = 1;
        vals_col[1] = collider;
        vals_col[2] = 0x1000;
        let mut b_col = Vec::new();
        bitstuff_encode(&vals_col, BitStuffFlavor::V3Plus, &mut b_col).unwrap();
        let (dec_col, _) = bitstuff_decode(&b_col, BitStuffFlavor::V3Plus, Some(64), 64).unwrap();
        assert_eq!(dec_col, vals_col);

        // idx_bits == 2 remainder (n = 10, 4 distinct values) and idx_bits == 3 odd remainder word emit (n = 11, 6 distinct values).
        for (vals, name) in [
            (
                vec![0u32, 0xfff, 0xffe, 1, 0, 0xfff, 0xffe, 1, 0, 0xfff],
                "nb2_rem",
            ),
            (
                vec![0u32, 0xfff, 0xffe, 1, 2, 3, 0, 0xfff, 0xffe, 1, 3],
                "nb3_odd_word",
            ),
        ] {
            let mut pk = Vec::new();
            bitstuff_encode(&vals, BitStuffFlavor::V3Plus, &mut pk).unwrap();
            let (dec_v, _) =
                bitstuff_decode(&pk, BitStuffFlavor::V3Plus, Some(vals.len()), vals.len())
                    .expect(name);
            assert_eq!(dec_v, vals);
        }

        // V2 chunked decode: LUT path (constructed with bitstuff_v2_pack), bad LUT index, count mismatch, empty block, num_bits == 0.
        let v2_vals: Vec<u32> = (0..24)
            .map(|i| match i % 3 {
                0 => 0,
                1 => 1,
                _ => 0x0fff,
            })
            .collect();
        let v2_idxs: Vec<u32> = (0..24).map(|i| (i % 3) as u32).collect();
        let mut v2_lut = vec![0x80 | 0x20 | 0x0c, 24u8, 3u8];
        bitstuff_v2_pack(&[1u32, 0x0fff], 12, &mut v2_lut);
        bitstuff_v2_pack(&v2_idxs, 2, &mut v2_lut);
        let mut scratch = Vec::new();
        let mut dec_v2 = Vec::new();
        let mut collect = |c: &[u32]| dec_v2.extend_from_slice(c);
        let used_v2 = bitstuff_decode_v2_chunked(&v2_lut, 24, &mut scratch, &mut collect).unwrap();
        assert_eq!(used_v2, v2_lut.len());

        let mut bad_v2_lut = v2_lut.clone();
        *bad_v2_lut.last_mut().unwrap() = 0xff;
        assert!(bitstuff_decode_v2_chunked(&bad_v2_lut, 24, &mut scratch, &mut collect).is_err());

        // Truncated V2 LUT hits prepare_bitstuff_lut truncation + V2 chunked error propagation.
        assert!(
            bitstuff_decode_v2_chunked(
                &[0x80 | 0x20 | 0x0c, 24, 3, 0xff],
                24,
                &mut scratch,
                &mut collect,
            )
            .is_err()
        );

        let mut v2_empty = Vec::new();
        bitstuff_encode(&[], BitStuffFlavor::V2, &mut v2_empty).unwrap();
        assert!(bitstuff_decode_v2_chunked(&v2_empty, 1, &mut scratch, &mut collect).is_err());
        assert_eq!(
            bitstuff_decode_v2_chunked(&v2_empty, 0, &mut scratch, &mut collect).unwrap(),
            v2_empty.len()
        );
        assert!(bitstuff_decode_v2_chunked(&[0x80, 1], 1, &mut scratch, &mut collect).is_err());
        assert_eq!(dec_v2, v2_vals);

        let empty_u = BitStuffV2Unpacker::new(&[], 0, 1);
        assert_eq!(empty_u.cur_word, 0);
        let mut oom_buf: Vec<u8> = Vec::new();
        assert!(
            crate::error::reserve_exact_or_limit(&mut oom_buf, isize::MAX as usize, 1, 1).is_err()
        );

        // Large n > 64 LUT hash collision path (L399-400).
        let mut vals_80 = vec![0u32; 80];
        vals_80[0] = 1;
        vals_80[1] = collider;
        vals_80[2] = 0x1000;
        let mut pk_80 = Vec::new();
        bitstuff_encode(&vals_80, BitStuffFlavor::V3Plus, &mut pk_80).unwrap();
        let (dec_80, _) = bitstuff_decode(&pk_80, BitStuffFlavor::V3Plus, Some(80), 80).unwrap();
        assert_eq!(dec_80, vals_80);
    }
}
