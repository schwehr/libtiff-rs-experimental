// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Fast whole-buffer `LibdeflateCompressor` (levels `0..=12`, 4-byte/BT matchfinders,
//! entropy block splitting, near-optimal DP) and `LibdeflateDecompressor`
//! (11-bit multi-literal primary + secondary Huffman decode LUTs).

use crate::deflate::{MAX_MATCH, MAX_WINDOW_SIZE, MIN_MATCH};
use crate::error::{DeflateError, Result};
use crate::gzip::{GzipHeader, encode_gzip_header, parse_gzip_header_slice};
use crate::huffman::{
    CL_ORDER, DIST_BASE, DIST_EXTRA, END_OF_BLOCK, FIXED_DIST_CODES, FIXED_DIST_LENS,
    FIXED_LITLEN_CODES, FIXED_LITLEN_LENS, HuffmanScratch, LEN_TO_SYM, LENGTH_BASE, LENGTH_EXTRA,
    MAX_BITS, MAX_CL_BITS, NUM_ACTIVE_DIST_SYMS, NUM_ACTIVE_LITLEN_SYMS, NUM_CL_SYMS,
    NUM_DIST_SYMS, build_canonical_codes, compute_huffman_lengths,
};
use crate::inflate::copy_match_in_slice;
use crate::zlib::{adler32, crc32, encode_zlib_header, parse_zlib_header};

const HASH3_BITS: usize = 14;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const HASH4_BITS: usize = 14;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH4_L1_SIZE: usize = 1 << 16;
const HASH4_HC_BITS: usize = 16;
const HASH4_HC_SIZE: usize = 1 << HASH4_HC_BITS;
const HASH4_BT_BITS: usize = 17;
const HASH4_BT_SIZE: usize = 1 << HASH4_BT_BITS;
const OPT_CHUNK_SIZE: usize = 300_000;
const MIN_BLOCK_BYTES: usize = 32_768;
const SEGMENT_TARGET_SEQS: usize = 24_576;
const REBASE_STEP: usize = 32_256;
const REBASE_U16: u16 = 32_256;
const REBASE_STEP_L1: usize = 262_144;
const REBASE_L1_U32: u32 = 262_144;

const BITREV8: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = (i as u8).reverse_bits();
        i += 1;
    }
    t
};

#[inline(always)]
#[allow(clippy::inline_always)]
fn rev_bits_fast(code: u32, len: usize) -> usize {
    let r = (u32::from(BITREV8[(code & 0xFF) as usize]) << 8)
        | u32::from(BITREV8[((code >> 8) & 0xFF) as usize]);
    (r >> (16 - len)) as usize
}

const LL_ENT_BASE: [u32; 288] = {
    let mut t = [0u32; 288];
    let mut s = 0usize;
    while s < 256 {
        t[s] = 0x8000_0000 | ((s as u32) << 8);
        s += 1;
    }
    t[256] = 0x6000_0000;
    s = 257;
    while s <= 285 {
        let idx = s - 257;
        let ex = LENGTH_EXTRA[idx] as u32;
        t[s] = ((LENGTH_BASE[idx] as u32) << 16) | ((63 - ex) << 8) | ex;
        s += 1;
    }
    while s < 288 {
        t[s] = 0x7000_0000;
        s += 1;
    }
    t
};

const D_ENT_BASE: [u32; 32] = {
    let mut t = [0u32; 32];
    let mut s = 0usize;
    while s < 30 {
        let ex = DIST_EXTRA[s] as u32;
        t[s] = ((DIST_BASE[s] as u32) << 16) | ((63 - ex) << 8) | ex;
        s += 1;
    }
    while s < 32 {
        t[s] = 0xC000_0000;
        s += 1;
    }
    t
};

#[inline(always)]
#[allow(clippy::inline_always)]
const fn make_fast_ent(base_e: u32, sl: u32) -> u32 {
    base_e + sl
}

#[repr(C)]
struct FastDecompLuts {
    ll_lut: [u32; 3072],
    d_lut: [u32; 2048],
}

impl FastDecompLuts {
    fn new() -> Self {
        Self {
            ll_lut: [0u32; 3072],
            d_lut: [0u32; 2048],
        }
    }
}

static FAST_FIXED_LUTS: std::sync::LazyLock<FastDecompLuts> = std::sync::LazyLock::new(|| {
    let mut f = FastDecompLuts::new();
    let mut sorted_syms = [0u16; 288];
    let _ = build_fast_table_mode(
        false,
        false,
        &FIXED_LITLEN_LENS,
        &mut f.ll_lut,
        &mut sorted_syms,
    );
    let _ = build_fast_table_mode(
        false,
        true,
        &FIXED_DIST_LENS,
        &mut f.d_lut,
        &mut sorted_syms,
    );
    f
});

#[inline]
fn build_cl_fast7(cl_lens: &[u8; 19], cl_lut: &mut [u16; 128]) -> Result<()> {
    let mut count = [0u16; 8];
    let mut max_len = 0usize;
    for &l in cl_lens {
        let lu = usize::from(l);
        if lu > 0 {
            count[lu] += 1;
            if lu > max_len {
                max_len = lu;
            }
        }
    }
    if max_len == 0 {
        return Err(DeflateError::CorruptStream("empty code-length tree"));
    }
    let mut left = 1i32;
    for &c in &count[1..=max_len] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(DeflateError::CorruptStream("oversubscribed huffman tree"));
        }
    }
    if left > 0 {
        return Err(DeflateError::CorruptStream("incomplete huffman tree"));
    }
    let mut next_code = [0u32; 8];
    let mut code = 0u32;
    for b in 1..=7usize {
        code = (code + count[b - 1] as u32) << 1;
        next_code[b] = code;
    }
    cl_lut.fill(0);
    for (sym, &l) in cl_lens.iter().enumerate() {
        if l != 0 {
            let lu = usize::from(l);
            let c = next_code[lu];
            next_code[lu] = c + 1;
            let mut slot = rev_bits_fast(c, lu);
            let step = 1usize << lu;
            let e = ((sym as u16) << 8) | u16::from(l);
            while slot < 128 {
                cl_lut[slot] = e;
                slot += step;
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn apply_packed_lits(
    active_max: usize,
    count: &[u16; 16],
    offs: &[u16; 17],
    next_code: &[u32; 16],
    sorted_syms: &[u16; 288],
    out: &mut [u32],
) {
    let mut min_lit = 16usize;
    for len in 1..=active_max.min(5) {
        if count[len] != 0 {
            let start = usize::from(offs[len]);
            let end = start + usize::from(count[len]);
            if sorted_syms[start..end].iter().any(|&s| s < 256) {
                min_lit = len;
                break;
            }
        }
    }
    debug_assert!(min_lit <= 5);
    let max_pack = active_max.min(11 - min_lit);
    let mut lits = [(0u16, 0u8, 0u8); 256];
    let mut end_idx = [0usize; 11];
    let mut n_short = 0usize;
    for len in min_lit..=max_pack {
        let c = count[len];
        if c != 0 {
            let start = usize::from(offs[len]);
            let end = start + usize::from(c);
            for (cur_code, &sym16) in (next_code[len]..).zip(sorted_syms[start..end].iter()) {
                if sym16 < 256 && n_short < 256 {
                    lits[n_short] = (rev_bits_fast(cur_code, len) as u16, sym16 as u8, len as u8);
                    n_short += 1;
                }
            }
        }
        end_idx[len] = n_short;
    }
    let p_max = end_idx[max_pack];
    for &(r1, s1, l1) in &lits[..p_max] {
        let sh1 = usize::from(l1);
        let hi = end_idx[(11 - sh1).min(max_pack)];
        let base1 = 0xC000_0000u32 | (u32::from(l1) << 24) | (u32::from(s1) << 8);
        for &(r2, s2, l2) in &lits[..hi] {
            let tl = sh1 + usize::from(l2);
            let ent = base1 | (u32::from(s2) << 16) | (tl as u32);
            let step = 1usize << tl;
            let mut slot = usize::from(r1) | (usize::from(r2) << sh1);
            while slot < 2048 {
                out[slot] = ent;
                slot += step;
            }
        }
    }
}

#[inline]
fn chunk_has_skewed_window(chunk: &[u8]) -> bool {
    let span = chunk.len() - 1024;
    for w in 0..8 {
        let off = (span * w) / 7;
        let mut nib = [0u16; 16];
        for &b in &chunk[off..off + 1024] {
            nib[usize::from(b >> 4)] += 1;
        }
        if nib.iter().any(|&c| c >= 420) {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[inline(never)]
fn build_fast_table(is_dist: bool, lengths: &[u8], out: &mut [u32]) -> Result<bool> {
    let mut sorted_syms = [0u16; 288];
    build_fast_table_mode(true, is_dist, lengths, out, &mut sorted_syms)
}

const FAST_DIST_LUT_BITS: usize = 9;
const FAST_DIST_LUT_MASK: u64 = (1u64 << FAST_DIST_LUT_BITS) - 1;

#[inline(always)]
#[allow(clippy::inline_always)]
fn fast_ent_base(is_dist: bool, sym: u16) -> u32 {
    let idx = usize::from(sym);
    if is_dist {
        D_ENT_BASE[idx & 31]
    } else {
        LL_ENT_BASE[idx.min(287)]
    }
}

#[inline(never)]
fn build_fast_table_mode(
    allow_pack: bool,
    is_dist: bool,
    lengths: &[u8],
    out: &mut [u32],
    sorted_syms: &mut [u16; 288],
) -> Result<bool> {
    let primary_bits: usize = if is_dist { FAST_DIST_LUT_BITS } else { 11 };
    let primary_size: usize = 1usize << primary_bits;
    let inv: u32 = if is_dist { 0xC000_0001 } else { 0x7000_0001 };

    if !is_dist && (lengths.len() <= END_OF_BLOCK || lengths[END_OF_BLOCK] == 0) {
        return Err(DeflateError::CorruptStream("missing end-of-block code"));
    }

    let mut count = [0u16; 16];
    let mut active_max = 0usize;
    for &l in lengths {
        let lu = usize::from(l);
        if lu != 0 {
            count[lu] += 1;
            if lu > active_max {
                active_max = lu;
            }
        }
    }
    if active_max == 0 {
        out[..primary_size].fill(inv);
        return Ok(false);
    }
    let mut left = 1i32;
    for &c in &count[1..=active_max] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(DeflateError::CorruptStream("oversubscribed huffman tree"));
        }
    }
    if left > 0 && active_max != 1 {
        return Err(DeflateError::CorruptStream("incomplete huffman tree"));
    }

    let mut offs = [0u16; 17];
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    let mut off_acc = 0u16;
    for b in 1..=active_max {
        code = (code + u32::from(count[b - 1])) << 1;
        next_code[b] = code;
        offs[b] = off_acc;
        off_acc += count[b];
    }
    let mut offs_w = offs;
    for (s, &l) in lengths.iter().enumerate() {
        if l != 0 {
            let lu = usize::from(l);
            let p = usize::from(offs_w[lu]);
            offs_w[lu] += 1;
            sorted_syms[p.min(287)] = s as u16;
        }
    }
    if active_max == 1 && count[1] == 1 {
        out[..primary_size].fill(inv);
        let e = make_fast_ent(fast_ent_base(is_dist, sorted_syms[0]), 1);
        let mut s = 0usize;
        while s < primary_size {
            out[s] = e;
            s += 2;
        }
        return Ok(false);
    }

    let mut short_weight = 0usize;
    let mut match_weight = 0usize;

    let prim = &mut out[..primary_size];
    prim[..128].fill(inv);
    let max_short = active_max.min(7);
    for len in 1..=max_short {
        let c = count[len];
        if c != 0 {
            let start = usize::from(offs[len]);
            let end = start + usize::from(c);
            let step = 1usize << len;
            let sl = len as u32;
            for (cur_code, &sym16) in (next_code[len]..).zip(sorted_syms[start..end].iter()) {
                let e = make_fast_ent(fast_ent_base(is_dist, sym16), sl);
                let rev = rev_bits_fast(cur_code, len);
                if allow_pack && !is_dist && len <= 5 {
                    let w = 1usize << (5 - len);
                    if sym16 < 256 {
                        short_weight += w;
                    } else if sym16 >= 257 {
                        match_weight += w;
                    }
                }
                let mut slot = rev & 127;
                while slot < 128 {
                    prim[slot] = e;
                    slot += step;
                }
            }
        }
    }
    let pack_lits = allow_pack
        && !is_dist
        && short_weight >= 10
        && short_weight.saturating_mul(2) >= match_weight.saturating_mul(3);
    let mut tbl_sz = 128usize;
    while tbl_sz < primary_size {
        let (src, dst) = out[..tbl_sz << 1].split_at_mut(tbl_sz);
        dst.copy_from_slice(src);
        tbl_sz <<= 1;
        let len = tbl_sz.trailing_zeros() as usize;
        if len <= active_max {
            let c = count[len];
            if c != 0 {
                let start = usize::from(offs[len]);
                let end = start + usize::from(c);
                let sl = len as u32;
                let p = &mut out[..tbl_sz];
                for (cur_code, &sym16) in (next_code[len]..).zip(sorted_syms[start..end].iter()) {
                    p[rev_bits_fast(cur_code, len) & (tbl_sz - 1)] =
                        make_fast_ent(fast_ent_base(is_dist, sym16), sl);
                }
            }
        }
    }
    if pack_lits {
        apply_packed_lits(active_max, &count, &offs, &next_code, sorted_syms, out);
    }
    if active_max <= primary_bits {
        return Ok(pack_lits);
    }

    let mut table_len = primary_size;
    let sub_tag = if is_dist {
        0x8000_0000u32 | (primary_bits as u32)
    } else {
        0x4000_0000u32 | (primary_bits as u32)
    };
    // Descending length order: first visit to any prefix always sees its max subtable width.
    for len in ((primary_bits + 1)..=active_max).rev() {
        let c = count[len];
        if c == 0 {
            continue;
        }
        let start = usize::from(offs[len]);
        let end = start + usize::from(c);
        let shift = len - primary_bits;
        let step = 1usize << shift;
        let sl = len as u32;
        let mut prev_pfx = usize::MAX;
        let mut prev_sub_off = 0usize;
        let mut prev_sb = 0usize;
        for (cur_code, &sym16) in (next_code[len]..).zip(sorted_syms[start..end].iter()) {
            let pfx = (cur_code >> shift) as usize;
            let (sub_off, sb) = if pfx == prev_pfx {
                (prev_sub_off, prev_sb)
            } else {
                let rev_p = rev_bits_fast(pfx as u32, primary_bits);
                let existing = out[rev_p];
                let is_sub = if is_dist {
                    (existing & 0xC000_0000) == 0x8000_0000
                } else {
                    (existing & 0x6000_0000) == 0x4000_0000
                };
                let pair = if is_sub {
                    (
                        ((existing >> 16) & 0x1FFF) as usize,
                        ((existing >> 8) & 0xF) as usize,
                    )
                } else {
                    let sb = shift;
                    let off = table_len;
                    let sub_size = 1usize << sb;
                    assert!(
                        off + sub_size <= out.len(),
                        "huffman subtable overflows capacity"
                    );
                    out[off..off + sub_size].fill(inv);
                    table_len += sub_size;
                    out[rev_p] = sub_tag | ((off as u32) << 16) | ((sb as u32) << 8);
                    (off, sb)
                };
                prev_pfx = pfx;
                prev_sub_off = pair.0;
                prev_sb = pair.1;
                pair
            };
            let suffix = cur_code & ((1u32 << shift) - 1);
            let rev_s = rev_bits_fast(suffix, shift);
            let e = make_fast_ent(fast_ent_base(is_dist, sym16), sl);
            if shift == sb {
                out[sub_off + rev_s] = e;
            } else {
                let sub_size = 1usize << sb;
                let mut slot = rev_s;
                while slot < sub_size {
                    out[sub_off + slot] = e;
                    slot += step;
                }
            }
        }
    }
    Ok(pack_lits)
}

#[repr(C)]
struct FastDecompState {
    in_pos: usize,
    out_pos: usize,
    bitbuf: u64,
    bits: u8,
}

struct CopyInline;

#[inline(always)]
#[allow(clippy::inline_always)]
fn cpy_u8x8(sl: &mut [u8], src: usize, op: usize, off: usize) {
    let w8: [u8; 8] = sl[src + off..src + off + 8].try_into().unwrap();
    sl[op + off..op + off + 8].copy_from_slice(&w8);
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn cpy_u8x32(sl: &mut [u8], src: usize, dst: usize, off: usize) {
    let w32: [u8; 32] = sl[src + off..src + off + 32].try_into().unwrap();
    sl[dst + off..dst + off + 32].copy_from_slice(&w32);
}

impl CopyInline {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match(w_out: &mut [u8], dist: usize, m_op: usize, mlen: usize) -> bool {
        let m = mlen;
        let start = m_op - dist;
        let wm = &mut w_out[..m_op + 290][start..][..dist + 290];
        if dist >= 8 {
            if dist >= 32 {
                cpy_u8x32(wm, 0, dist, 0);
                if m > 32 {
                    cpy_u8x32(wm, 32, dist + 32, 0);
                    if m > 64 {
                        cpy_u8x32(wm, 64, dist + 64, 0);
                        if m > 96 {
                            cpy_u8x32(wm, 96, dist + 96, 0);
                            if m > 128 {
                                cpy_u8x32(wm, 128, dist + 128, 0);
                                cpy_u8x32(wm, 160, dist + 160, 0);
                                if m > 192 {
                                    cpy_u8x32(wm, 192, dist + 192, 0);
                                    cpy_u8x32(wm, 224, dist + 224, 0);
                                    if m > 256 {
                                        cpy_u8x32(wm, 256, dist + 256, 0);
                                    }
                                }
                            }
                        }
                    }
                }
                return true;
            }
            cpy_u8x8(wm, 0, dist, 0);
            cpy_u8x8(wm, 8, dist + 8, 0);
            if m > 16 {
                cpy_u8x8(wm, 16, dist + 16, 0);
                cpy_u8x8(wm, 24, dist + 24, 0);
                if m > 32 {
                    cpy_u8x8(wm, 32, dist + 32, 0);
                    cpy_u8x8(wm, 40, dist + 40, 0);
                    if m > 48 {
                        cpy_u8x8(wm, 48, dist + 48, 0);
                        cpy_u8x8(wm, 56, dist + 56, 0);
                        if m > 64 {
                            if m > 128 {
                                return false;
                            }
                            cpy_u8x8(wm, 64, dist + 64, 0);
                            cpy_u8x8(wm, 72, dist + 72, 0);
                            if m > 80 {
                                cpy_u8x8(wm, 80, dist + 80, 0);
                                cpy_u8x8(wm, 88, dist + 88, 0);
                                if m > 96 {
                                    cpy_u8x8(wm, 96, dist + 96, 0);
                                    cpy_u8x8(wm, 104, dist + 104, 0);
                                    if m > 112 {
                                        cpy_u8x8(wm, 112, dist + 112, 0);
                                        cpy_u8x8(wm, 120, dist + 120, 0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return true;
        }
        if dist == 1 {
            let b32 = [wm[0]; 32];
            wm[1..33].copy_from_slice(&b32);
            if m > 32 {
                wm[33..65].copy_from_slice(&b32);
                if m > 64 {
                    wm[65..97].copy_from_slice(&b32);
                    wm[97..129].copy_from_slice(&b32);
                    if m > 128 {
                        wm[129..161].copy_from_slice(&b32);
                        wm[161..193].copy_from_slice(&b32);
                        wm[193..225].copy_from_slice(&b32);
                        wm[225..257].copy_from_slice(&b32);
                        if m > 256 {
                            wm[257..289].copy_from_slice(&b32);
                        }
                    }
                }
            }
        } else {
            const SHORT_MASK: [u64; 8] = [
                0,
                0,
                0x0000_0000_0000_FFFF,
                0x0000_0000_00FF_FFFF,
                0x0000_0000_FFFF_FFFF,
                0x0000_00FF_FFFF_FFFF,
                0x0000_FFFF_FFFF_FFFF,
                0x00FF_FFFF_FFFF_FFFF,
            ];
            const SHORT_MUL: [u64; 8] = [
                0,
                0,
                0x0001_0001_0001_0001,
                0x0001_0000_0100_0001,
                0x0000_0001_0000_0001,
                0x0000_0100_0000_0001,
                0x0001_0000_0000_0001,
                0x0100_0000_0000_0001,
            ];
            const SHORT_STEP: [u8; 8] = [8, 8, 8, 6, 8, 5, 6, 7];
            const SHORT_P: [u8; 8] = [24, 24, 24, 24, 24, 25, 24, 28];
            let p_d = u64::from_le_bytes(wm[..8].try_into().unwrap()) & SHORT_MASK[dist];
            let pat = p_d.wrapping_mul(SHORT_MUL[dist]).to_le_bytes();
            wm[dist..dist + 8].copy_from_slice(&pat);
            if m > 8 {
                let step = usize::from(SHORT_STEP[dist]).min(8);
                let step2 = step << 1;
                let d1 = dist + step;
                let d2 = dist + step2;
                wm[d1..d1 + 8].copy_from_slice(&pat);
                wm[d2..d2 + 8].copy_from_slice(&pat);
                if m > 16 {
                    let d3 = d1 + step2;
                    let d4 = d2 + step2;
                    let d5 = d3 + step2;
                    wm[d3..d3 + 8].copy_from_slice(&pat);
                    wm[d4..d4 + 8].copy_from_slice(&pat);
                    wm[d5..d5 + 8].copy_from_slice(&pat);
                    if m > 32 {
                        let p = usize::from(SHORT_P[dist]).min(28);
                        cpy_u8x32(wm, dist, dist + p, 0);
                        if m > 56 {
                            if m > 152 {
                                return false;
                            }
                            cpy_u8x32(wm, dist, dist + 2 * p, 0);
                            cpy_u8x32(wm, dist, dist + 3 * p, 0);
                            if m > 104 {
                                cpy_u8x32(wm, dist, dist + 4 * p, 0);
                                cpy_u8x32(wm, dist, dist + 5 * p, 0);
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Policy for packed vs single literal decoding inside `decode_block_symbols_fast_impl`.
trait LitPackPolicy {
    const MATCH_FIRST: bool;

    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        win: &mut [u8; 8],
        is_direct_match: &mut bool,
    ) -> u8;

    fn write_sub_lit(e: u32, lit_out: &mut [u8]) -> usize;
}

struct PackOne;
struct PackTwo;

#[inline(always)]
#[allow(clippy::inline_always)]
fn refill_bb(rem: &mut &[u8], nbb: u64, b: &mut u8) -> u64 {
    let w = u64::from_le_bytes(rem[..8].try_into().unwrap());
    let next_bb = nbb | (w << (*b & 63));
    *rem = &rem[usize::from((63 - *b) >> 3) & 7..];
    *b |= 0x38;
    next_bb
}

impl LitPackPolicy for PackTwo {
    const MATCH_FIRST: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        win: &mut [u8; 8],
        is_direct_match: &mut bool,
    ) -> u8 {
        let cur_e = *e;
        let cur_nbb = *nbb;
        let e2 = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
        let lp1 = 1 + ((cur_e >> 30) & 1) as usize;
        if e2.cast_signed() < 0 {
            let nbb2 = cur_nbb.wrapping_shr(e2);
            *b = b.wrapping_sub(e2 as u8);
            let mut w64 = u64::from((cur_e >> 8) as u16);
            w64 |= u64::from((e2 >> 8) as u16) << (lp1 << 3);
            let lp12 = lp1 + 1 + ((e2 >> 30) & 1) as usize;
            let e3 = fast.ll_lut[(nbb2 & 0x7FF) as usize];
            if e3.cast_signed() < 0 {
                let lp3 = 1 + ((e3 >> 30) & 1) as usize;
                w64 |= u64::from((e3 >> 8) as u16) << (lp12 << 3);
                let lp123 = lp12 + lp3;
                win.copy_from_slice(&w64.to_le_bytes());
                let nbb3 = nbb2.wrapping_shr(e3);
                *b = b.wrapping_sub(e3 as u8);
                *e = fast.ll_lut[(nbb3 & 0x7FF) as usize];
                *bb = refill_bb(rem, nbb3, b);
                return 0x80 | (lp123 as u8);
            }
            win[..4].copy_from_slice(&(w64 as u32).to_le_bytes());
            let rbb = if *b < 38 {
                refill_bb(rem, nbb2, b)
            } else {
                nbb2
            };
            *bb = rbb;
            *is_direct_match = (e3 & 0x4000_0000) == 0;
            *nbb = rbb.wrapping_shr(e3);
            *b = b.wrapping_sub(e3 as u8);
            *e = e3;
            return lp12 as u8;
        }
        win[..2].copy_from_slice(&((cur_e >> 8) as u16).to_le_bytes());
        *bb = cur_nbb;
        *is_direct_match = (e2 & 0x4000_0000) == 0;
        *nbb = cur_nbb.wrapping_shr(e2);
        *b = b.wrapping_sub(e2 as u8);
        *e = e2;
        lp1 as u8
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_sub_lit(e: u32, lit_out: &mut [u8]) -> usize {
        let lp = 1 + ((e >> 30) & 1) as usize;
        lit_out[..2].copy_from_slice(&((e >> 8) as u16).to_le_bytes());
        lp
    }
}

impl LitPackPolicy for PackOne {
    const MATCH_FIRST: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        win: &mut [u8; 8],
        is_direct_match: &mut bool,
    ) -> u8 {
        let cur_e = *e;
        let cur_nbb = *nbb;
        win[0] = (cur_e >> 8) as u8;
        let e2 = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
        if e2.cast_signed() >= 0 {
            *bb = cur_nbb;
            *is_direct_match = (e2 & 0x4000_0000) == 0;
            *nbb = cur_nbb.wrapping_shr(e2);
            *b = b.wrapping_sub(e2 as u8);
            *e = e2;
            return 1;
        }
        let nbb2 = cur_nbb.wrapping_shr(e2);
        *b = b.wrapping_sub(e2 as u8);
        win[1] = (e2 >> 8) as u8;
        let e3 = fast.ll_lut[(nbb2 & 0x7FF) as usize];
        if e3.cast_signed() >= 0 {
            let rbb = refill_bb(rem, nbb2, b);
            *bb = rbb;
            *is_direct_match = (e3 & 0x4000_0000) == 0;
            *nbb = rbb.wrapping_shr(e3);
            *b = b.wrapping_sub(e3 as u8);
            *e = e3;
            return 2;
        }
        let nbb3 = nbb2.wrapping_shr(e3);
        *b = b.wrapping_sub(e3 as u8);
        win[2] = (e3 >> 8) as u8;
        let e4 = fast.ll_lut[(nbb3 & 0x7FF) as usize];
        if e4.cast_signed() >= 0 {
            let rbb = refill_bb(rem, nbb3, b);
            *bb = rbb;
            *is_direct_match = (e4 & 0x4000_0000) == 0;
            *nbb = rbb.wrapping_shr(e4);
            *b = b.wrapping_sub(e4 as u8);
            *e = e4;
            return 3;
        }
        let nbb4 = nbb3.wrapping_shr(e4);
        *b = b.wrapping_sub(e4 as u8);
        win[3] = (e4 >> 8) as u8;
        *e = fast.ll_lut[(nbb4 & 0x7FF) as usize];
        *bb = refill_bb(rem, nbb4, b);
        0x80 | 4
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_sub_lit(e: u32, lit_out: &mut [u8]) -> usize {
        lit_out[0] = (e >> 8) as u8;
        1
    }
}

#[inline]
fn decode_block_symbols_fast<P: LitPackPolicy>(
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    st: &mut FastDecompState,
) -> bool {
    let level = tiff_simd::SimdLevel::detect();
    let status = decode_block_symbols_fast_with_level::<P>(level, fast, input, output, st);
    st.bitbuf &= mask64(u32::from(st.bits & 63));
    status == 1
}

#[inline(never)]
fn decode_block_symbols_fast_with_level<P: LitPackPolicy>(
    level: tiff_simd::SimdLevel,
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    st: &mut FastDecompState,
) -> u64 {
    loop {
        let (status, new_in, new_op, new_bb, new_b) = tiff_simd::dispatch_fast_ctx_with_level(
            level,
            (
                fast,
                input,
                &mut *output,
                st.in_pos,
                st.out_pos,
                st.bitbuf,
                st.bits,
            ),
            |(f, i, o, ip, op, bb, b)| decode_block_symbols_fast_impl::<P>(f, i, o, ip, op, bb, b),
            |(f, i, o, ip, op, bb, b)| decode_block_symbols_fast_impl::<P>(f, i, o, ip, op, bb, b),
        );
        st.in_pos = new_in;
        st.out_pos = new_op;
        st.bitbuf = new_bb & mask64(u32::from(new_b & 63));
        st.bits = new_b;
        if (status & 0xFF) == 2 {
            let dist = ((status >> 8) & 0xFFFF) as usize;
            let mlen = (status >> 24) as usize;
            crate::inflate::copy_match_in_slice(output, st.out_pos, dist, mlen);
            st.out_pos += mlen;
            continue;
        }
        return status;
    }
}

#[cold]
#[inline(always)]
#[allow(clippy::inline_always)]
fn cold_hint() {}

#[inline(always)]
#[allow(clippy::inline_always)]
fn decode_block_symbols_fast_impl<P: LitPackPolicy>(
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    in_pos: usize,
    out_pos: usize,
    bitbuf: u64,
    bits: u8,
) -> (u64, usize, usize, u64, u8) {
    let mut rem = &input[in_pos..];
    let mut op = out_pos;
    let out_len = output.len();
    if out_len < 304 || op > out_len - 304 || rem.len() < 24 {
        return (0, in_pos, op, bitbuf, bits);
    }
    let out_limit = out_len - 304;
    let in_base = input.as_ptr() as usize;
    let mut bb = bitbuf;
    let mut b = bits;

    bb = refill_bb(&mut rem, bb, &mut b);
    let mut e = fast.ll_lut[(bb & 0x7FF) as usize];

    'outer: loop {
        if op > out_limit {
            return (0, rem.as_ptr() as usize - in_base, op, bb, b);
        }
        if rem.len() < 40 {
            return (0, rem.as_ptr() as usize - in_base, op, bb, b);
        }
        let mut nbb = bb.wrapping_shr(e);
        b = b.wrapping_sub(e as u8);
        let mut skip_sub = false;
        if e.cast_signed() < 0 {
            if P::MATCH_FIRST {
                cold_hint();
            }
            let lr = P::handle_lit(
                &mut e,
                &mut nbb,
                &mut bb,
                &mut b,
                &mut rem,
                fast,
                (&mut output[op..][..8]).try_into().unwrap(),
                &mut skip_sub,
            );
            if (lr & 0x80) != 0 {
                op += usize::from(lr & 15);
                continue 'outer;
            }
            op += usize::from(lr & 7);
        }

        if !skip_sub && (e & 0x4000_0000) != 0 {
            cold_hint();
            if (e & 0x2000_0000) != 0 {
                if (e & 0x1000_0000) == 0 {
                    return (1, rem.as_ptr() as usize - in_base, op, nbb, b);
                }
                return (0, rem.as_ptr() as usize - in_base, op, bb, 0xFD);
            }
            b = b.wrapping_add(e as u8);
            let so = ((e >> 16) & 0xFFF) as usize;
            let sb = (e >> 8) & 0xF;
            e = fast.ll_lut[(so + (((bb >> 11) as u32 & ((1u32 << sb) - 1)) as usize)).min(3071)];
            if b < 42 {
                bb = refill_bb(&mut rem, bb, &mut b);
            }
            nbb = bb.wrapping_shr(e);
            b = b.wrapping_sub(e as u8);
            if e.cast_signed() < 0 {
                cold_hint();
                op += P::write_sub_lit(e, &mut output[op..][..2]).min(2);
                e = fast.ll_lut[(nbb & 0x7FF) as usize];
                bb = refill_bb(&mut rem, nbb, &mut b);
                continue 'outer;
            }
            if (e & 0x4000_0000) != 0 {
                if (e & 0x1000_0000) != 0 {
                    return (0, rem.as_ptr() as usize - in_base, op, bb, 0xFD);
                }
                return (1, rem.as_ptr() as usize - in_base, op, nbb, b);
            }
        }

        // Valid symbols 257..=285 in LL_ENT_BASE produce lengths strictly in 3..=258.
        let mlen = (e >> 16) as usize
            + (((bb.wrapping_shl(e.wrapping_neg()) >> 1).wrapping_shr(e >> 8)) as usize);
        debug_assert!((3..=MAX_MATCH).contains(&mlen));
        bb = nbb;
        let mut de = fast.d_lut[(bb & FAST_DIST_LUT_MASK) as usize];

        if de.cast_signed() < 0 {
            cold_hint();
            if (de & 0x4000_0000) != 0 {
                return (0, rem.as_ptr() as usize - in_base, op, bb, 0xFE);
            }
            let dso = ((de >> 16) & 0x3FFF) as usize;
            let dsb = (de >> 8) & 0xF;
            de = fast.d_lut[(dso
                + (((bb >> FAST_DIST_LUT_BITS) as u32 & ((1u32 << dsb) - 1)) as usize))
                .min(2047)];
            // Note: DIST_BASE[28..=29] (16385, 24577) set bit 30 (0x4000_0000), while invalid
            // slots and distance symbols 30..=31 have BOTH bit 31 and bit 30 set (0xC000_xxxx).
            if (de & 0xC000_0000) == 0xC000_0000 {
                cold_hint();
                return (0, rem.as_ptr() as usize - in_base, op, bb, 0xFE);
            }
            bb = refill_bb(&mut rem, bb, &mut b);
        }
        let dist = (de >> 16) as usize
            + (((bb.wrapping_shl(de.wrapping_neg()) >> 1).wrapping_shr(de >> 8)) as usize);
        // D_ENT_BASE[0..30] produces distances in 1..=32768 (symbols 30/31 trigger 0x4000_0000 above).
        debug_assert!((1..=MAX_WINDOW_SIZE).contains(&dist));
        if dist > op {
            cold_hint();
            return (0, rem.as_ptr() as usize - in_base, op, bb, 0xFF);
        }
        bb = bb.wrapping_shr(de);
        b = b.wrapping_sub(de as u8);
        if b < 11 {
            cold_hint();
            bb = refill_bb(&mut rem, bb, &mut b);
        }
        let next_e = fast.ll_lut[(bb & 0x7FF) as usize];
        bb = refill_bb(&mut rem, bb, &mut b);
        if !CopyInline::copy_match(output, dist, op, mlen) {
            return (
                2 | ((dist as u64) << 8) | ((mlen.min(MAX_MATCH) as u64) << 24),
                rem.as_ptr() as usize - in_base,
                op,
                bb,
                b,
            );
        }
        e = next_e;
        op += mlen;
    }
}

#[cold]
fn fast_loop_err(err: u8) -> DeflateError {
    match err {
        2 => DeflateError::CorruptStream("invalid literal/length symbol"),
        3 => DeflateError::CorruptStream("invalid distance symbol"),
        _ => DeflateError::CorruptStream("distance exceeds decoded output"),
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
const fn mask64(n: u32) -> u64 {
    (1u64 << n) - 1
}

/// Outcome of a `*_decompress_ex` call reporting exact input bytes read and output bytes written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecompressResult {
    /// Compressed input bytes consumed (including headers and trailers).
    pub bytes_read: usize,
    /// Uncompressed output bytes written.
    pub bytes_written: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MatchMode {
    Stored,
    GreedyHt,
    LazyHt,
    LazyHc,
    NearOptBt,
}

#[derive(Clone, Copy)]
struct FastLevelCfg {
    mode: MatchMode,
    max_chain: usize,
    nice_len: usize,
    max_lazy: usize,
    good_len: usize,
}

const LIBDEFLATE_LEVELS: [FastLevelCfg; 13] = [
    FastLevelCfg {
        mode: MatchMode::Stored,
        max_chain: 0,
        nice_len: 0,
        max_lazy: 0,
        good_len: 0,
    },
    FastLevelCfg {
        mode: MatchMode::GreedyHt,
        max_chain: 2,
        nice_len: 32,
        max_lazy: 0,
        good_len: 4,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHt,
        max_chain: 2,
        nice_len: 24,
        max_lazy: 5,
        good_len: 4,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHt,
        max_chain: 3,
        nice_len: 32,
        max_lazy: 5,
        good_len: 5,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHt,
        max_chain: 4,
        nice_len: 40,
        max_lazy: 6,
        good_len: 6,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 6,
        nice_len: 24,
        max_lazy: 4,
        good_len: 5,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 7,
        nice_len: 32,
        max_lazy: 5,
        good_len: 6,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 8,
        nice_len: 36,
        max_lazy: 5,
        good_len: 7,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 18,
        nice_len: 72,
        max_lazy: 16,
        good_len: 8,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 112,
        nice_len: 192,
        max_lazy: 96,
        good_len: 16,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 12,
        nice_len: 64,
        max_lazy: 0,
        good_len: 12,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 17,
        nice_len: 128,
        max_lazy: 0,
        good_len: 16,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 48,
        nice_len: 258,
        max_lazy: 0,
        good_len: 24,
    },
];

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash3_bytes(b0: u8, b1: u8, b2: u8) -> usize {
    let v = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16);
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH3_BITS)) as usize
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash3_bytes_tag(b0: u8, b1: u8, b2: u8) -> (usize, u16) {
    let v = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16);
    let mix = v.wrapping_mul(0x1E35_A7BD);
    ((mix >> (32 - HASH3_BITS)) as usize, mix as u16)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash4_u32(v: u32) -> usize {
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH4_BITS)) as usize
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash4_hc_tag(v: u32) -> (usize, u16) {
    let mix = v.wrapping_mul(0x1E35_A7BD);
    ((mix >> (32 - HASH4_HC_BITS)) as usize, mix as u16)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash4_bt_u32(v: u32) -> usize {
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH4_BT_BITS)) as usize
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash3_u24(v3: u32) -> usize {
    (v3.wrapping_mul(0x1E35_A7BD) >> (32 - HASH3_BITS)) as usize
}

fn choose_match_min_length(block: &[u8], max_search_depth: usize) -> (usize, usize) {
    if block.len() < 512 {
        return (3, MAX_WINDOW_SIZE);
    }
    let mut seen_even = [0u8; 256];
    let mut seen_odd = [0u8; 256];
    let mut counts = [0u16; 256];
    let mut sampled = 0usize;
    let mut sample_window = |w: &[u8]| {
        sampled += w.len();
        let pairs = w.chunks_exact(2);
        let rem = pairs.remainder();
        for p in pairs {
            seen_even[usize::from(p[0])] = 1;
            seen_odd[usize::from(p[1])] = 1;
            counts[usize::from(p[0])] += 1;
            counts[usize::from(p[1])] += 1;
        }
        if let Some(&last) = rem.first() {
            seen_even[usize::from(last)] = 1;
            counts[usize::from(last)] += 1;
        }
    };
    if block.len() <= 4096 {
        sample_window(block);
    } else {
        let span = block.len() - 1024;
        for k in 0..4 {
            let off = ((k * span) / 3) & !1;
            sample_window(&block[off..off + 1024]);
        }
    }
    let mut distinct = 0usize;
    let mut d_even = 0usize;
    let mut d_odd = 0usize;
    let mut near_zero = 0usize;
    let mut max_c = 0u16;
    for i in 0..256 {
        let e = seen_even[i];
        let o = seen_odd[i];
        d_even += usize::from(e);
        d_odd += usize::from(o);
        distinct += usize::from((e | o) != 0);
        let c = counts[i];
        if c > max_c {
            max_c = c;
        }
        if (i as u8).wrapping_add(16) <= 32 {
            near_zero += usize::from(c);
        }
    }
    if max_search_depth <= 2
        && distinct <= 96
        && near_zero * 20 >= sampled * 19
        && (distinct <= 8
            || (usize::from(max_c) * 3 >= sampled && usize::from(max_c) * 2 < sampled))
    {
        return (4, MAX_WINDOW_SIZE);
    }
    if distinct >= 64 {
        let lo = d_even.min(d_odd);
        let hi = d_even.max(d_odd);
        if lo <= 56 && hi >= lo.saturating_mul(4) {
            return (4, MAX_WINDOW_SIZE);
        }
    } else if distinct <= 56 && near_zero * 10 >= sampled * 9 && usize::from(max_c) * 3 < sampled {
        let far4 =
            if distinct <= 48 && near_zero * 20 >= sampled * 19 && usize::from(max_c) * 4 < sampled
            {
                2048
            } else {
                MAX_WINDOW_SIZE
            };
        return (4, far4);
    }
    (3, MAX_WINDOW_SIZE)
}

fn dominant_literal_byte(block: &[u8]) -> (Option<u8>, bool) {
    let (dom, mild, _, _, _) = dominant_literal_stats_ex(block);
    (dom, mild)
}

fn dominant_literal_stats_ex(block: &[u8]) -> (Option<u8>, bool, bool, bool, u8) {
    if block.len() < 1024 {
        return (None, false, false, false, 0);
    }
    let mut counts = [0u16; 256];
    let step = (block.len() / 512).max(1);
    let mut n = 0usize;
    let mut i = 0usize;
    while i < block.len() && n < 512 {
        counts[usize::from(block[i])] += 1;
        n += 1;
        i += step;
    }
    let mut max_c = 0u16;
    let mut max_b = 0u8;
    let mut distinct = 0usize;
    let mut near_zero = 0usize;
    for (b, &c) in counts.iter().enumerate() {
        distinct += usize::from(c > 0);
        if c > max_c {
            max_c = c;
            max_b = b as u8;
        }
        if (b as u8).wrapping_add(16) <= 32 {
            near_zero += usize::from(c);
        }
    }
    if usize::from(max_c) * 5 >= n * 4 {
        (Some(max_b), false, false, false, 0)
    } else if (usize::from(max_c) * 2 >= n && distinct <= 160)
        || (usize::from(max_c) * 9 >= n * 4 && distinct <= 96)
    {
        (None, true, false, false, 0)
    } else {
        let flat = distinct >= 160 && usize::from(max_c) * 10 < n;
        let low_peak_norm = !flat && distinct >= 120 && usize::from(max_c) * 16 < n;
        let alpha_mode = if flat {
            if near_zero * 4 >= n { 3 } else { 0 }
        } else if distinct <= 96 && near_zero * 4 < n {
            2
        } else if low_peak_norm && near_zero * 4 < n * 3 {
            5
        } else if distinct <= 144 {
            if near_zero * 4 < n * 3 { 4 } else { 1 }
        } else {
            0
        };
        (None, false, flat, low_peak_norm, alpha_mode)
    }
}

#[cold]
#[inline(never)]
fn extend_match_fast20_tail(pw: &[u8], cw: &[u8], max_len: usize) -> usize {
    let mut len = 20usize;
    while len + 8 <= max_len {
        let a = u64::from_le_bytes(pw[len..len + 8].try_into().unwrap());
        let b = u64::from_le_bytes(cw[len..len + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < max_len && pw[len] == cw[len] {
        len += 1;
    }
    len
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_fast4_slim(pw: &[u8], cw: &[u8]) -> usize {
    let max_len = pw.len().min(cw.len()).min(MAX_MATCH);
    debug_assert!(max_len >= 20);
    let diff = u64::from_le_bytes(pw[4..12].try_into().unwrap())
        ^ u64::from_le_bytes(cw[4..12].try_into().unwrap());
    if diff != 0 {
        return 4 + (diff.trailing_zeros() >> 3) as usize;
    }
    let diff2 = u64::from_le_bytes(pw[12..20].try_into().unwrap())
        ^ u64::from_le_bytes(cw[12..20].try_into().unwrap());
    if diff2 != 0 {
        return 12 + (diff2.trailing_zeros() >> 3) as usize;
    }
    extend_match_fast20_tail(pw, cw, max_len)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_fast4_slices(pw: &[u8], cw: &[u8]) -> usize {
    let max_len = pw.len().min(cw.len()).min(MAX_MATCH);
    let mut len = 4usize;
    if max_len >= 12 {
        let a = u64::from_le_bytes(pw[4..12].try_into().unwrap());
        let b = u64::from_le_bytes(cw[4..12].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return 4 + (diff.trailing_zeros() >> 3) as usize;
        }
        len = 12;
    }
    while len + 8 <= max_len {
        let a = u64::from_le_bytes(pw[len..len + 8].try_into().unwrap());
        let b = u64::from_le_bytes(cw[len..len + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < max_len && pw[len] == cw[len] {
        len += 1;
    }
    len
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_258_from(pw: &[u8; MAX_MATCH], cw: &[u8; MAX_MATCH], start_len: usize) -> usize {
    let mut len = start_len;
    while len + 8 <= MAX_MATCH {
        let a = u64::from_le_bytes(pw[len..len + 8].try_into().unwrap());
        let b = u64::from_le_bytes(cw[len..len + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < MAX_MATCH && pw[len] == cw[len] {
        len += 1;
    }
    len
}

#[cold]
#[inline(never)]
fn extend_rle_fwd_tail(s: &[u8], b: u8, pat: u64, max_l: usize) -> usize {
    let mut len = 12usize;
    while len + 8 <= max_l {
        let v = u64::from_le_bytes(s[len..len + 8].try_into().unwrap());
        let diff = v ^ pat;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < max_l && s[len] == b {
        len += 1;
    }
    len
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_rle_fwd(w: &[u8], pos: usize, b: u8, max_l: usize) -> usize {
    debug_assert!(max_l >= 4 && pos + max_l <= w.len());
    let pat = u64::from_ne_bytes([b; 8]);
    let s = &w[pos..pos + max_l];
    if max_l >= 12 {
        let v = u64::from_le_bytes(s[4..12].try_into().unwrap());
        let diff = v ^ pat;
        if diff != 0 {
            return 4 + (diff.trailing_zeros() >> 3) as usize;
        }
        return extend_rle_fwd_tail(s, b, pat, max_l);
    }
    let mut len = 4usize;
    while len < max_l && s[len] == b {
        len += 1;
    }
    len
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_fast4(input: &[u8], pos: usize, cand: usize, max_len: usize) -> usize {
    debug_assert!(cand < pos && max_len >= 4 && pos + max_len <= input.len());
    let w = &input[..pos + max_len];
    extend_match_fast4_slices(&w[pos..], &w[cand..])
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_len(
    input: &[u8],
    pos: usize,
    cand: usize,
    max_len: usize,
    start_len: usize,
) -> usize {
    debug_assert!(cand < pos && start_len <= max_len && pos + max_len <= input.len());
    let w = &input[..pos + max_len];
    let pw = &w[pos..];
    let cw = &w[cand..];
    let mut len = start_len;
    while len + 8 <= max_len {
        let a = u64::from_le_bytes(pw[len..len + 8].try_into().unwrap());
        let b = u64::from_le_bytes(cw[len..len + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < max_len && pw[len] == cw[len] {
        len += 1;
    }
    len
}

#[inline]
fn log2_q4(n: u32) -> u32 {
    if n <= 1 {
        return 0;
    }
    let b = n.ilog2();
    let frac = if b >= 4 {
        (n >> (b - 4)) & 0xF
    } else {
        (n << (4 - b)) & 0xF
    };
    (b << 4) + frac
}

struct FastBitWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    bitbuf: u64,
    bits: u8,
    overflow: bool,
}

impl<'a> FastBitWriter<'a> {
    fn from_slice(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            bitbuf: 0,
            bits: 0,
            overflow: false,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn push_u64(&mut self, word: u64) {
        if self.pos + 8 <= self.buf.len() {
            self.buf[self.pos..self.pos + 8].copy_from_slice(&word.to_le_bytes());
            self.pos += 8;
        } else {
            self.overflow = true;
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn push_u8(&mut self, byte: u8) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = byte;
            self.pos += 1;
        } else {
            self.overflow = true;
        }
    }

    fn push_slice(&mut self, data: &[u8]) {
        if self.pos + data.len() <= self.buf.len() {
            self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
            self.pos += data.len();
        } else {
            self.overflow = true;
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_bits(&mut self, val: u64, nbits: u8) {
        let sum = self.bits + nbits;
        if sum < 64 {
            self.bitbuf |= val << self.bits;
            self.bits = sum;
        } else {
            let word = self.bitbuf | (val << self.bits);
            self.push_u64(word);
            self.bitbuf = val >> (64 - self.bits);
            self.bits = sum - 64;
        }
    }

    #[inline]
    fn align_to_byte(&mut self) {
        while self.bits >= 8 {
            self.push_u8(self.bitbuf as u8);
            self.bitbuf >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.push_u8(self.bitbuf as u8);
            self.bitbuf = 0;
            self.bits = 0;
        }
    }

    fn write_stored_block(&mut self, data: &[u8], bfinal: bool) {
        self.write_bits(u64::from(bfinal), 3);
        self.align_to_byte();
        let len = data.len() as u16;
        self.push_slice(&len.to_le_bytes());
        self.push_slice(&(!len).to_le_bytes());
        self.push_slice(data);
    }

    fn finish_len(&self) -> Result<usize> {
        if self.overflow {
            return Err(DeflateError::OutputBufferTooSmall);
        }
        Ok(self.pos)
    }
}

#[derive(Clone, Copy)]
struct MatchSeq {
    litrun: u32,
    len_m3: u8,
    d_sym: u8,
    dist: u16,
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn fast_dist_sym(dist: usize) -> u8 {
    let d = (dist - 1) as u32;
    let b = (d | 1).ilog2();
    let s = b.saturating_sub(1);
    ((b << 1) + ((d >> s) & 1)) as u8
}

impl MatchSeq {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn tail(litrun: u32) -> Self {
        Self {
            litrun,
            len_m3: 0,
            d_sym: 0,
            dist: 0,
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn new(litrun: u32, len: usize, dist: usize) -> Self {
        Self {
            litrun,
            len_m3: (len - MIN_MATCH) as u8,
            d_sym: fast_dist_sym(dist),
            dist: dist as u16,
        }
    }
}

#[derive(Clone, Copy)]
struct DpNode {
    cost: u32,
    len: u16,
    dist: u16,
}

struct BlockSegment {
    seq_start: usize,
    seq_end: usize,
    byte_start: usize,
    byte_end: usize,
    litlen_freq: [u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_freq: [u32; NUM_ACTIVE_DIST_SYMS],
    est_q4: u64,
}

struct EmitTables {
    huffman: HuffmanScratch,
    litlen_lens: [u8; NUM_ACTIVE_LITLEN_SYMS],
    dist_lens: [u8; NUM_ACTIVE_DIST_SYMS],
    litlen_codes: [u16; NUM_ACTIVE_LITLEN_SYMS],
    dist_codes: [u16; NUM_ACTIVE_DIST_SYMS],
    cl_luts: [u32; 608],
    cl_lens: [u8; NUM_CL_SYMS],
    cl_codes: [u16; NUM_CL_SYMS],
    cl_freqs: [u32; NUM_CL_SYMS],
    combined_lens: [u8; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
    rle_syms: Vec<(u8, u8, u8)>,
}

impl EmitTables {
    fn new() -> Self {
        let mut cl_luts = [0u32; 608];
        for (i, &b) in DIST_BASE.iter().enumerate() {
            cl_luts[576 + i] = u32::from(b);
        }
        Self {
            huffman: HuffmanScratch::new(),
            litlen_lens: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_lens: [0; NUM_ACTIVE_DIST_SYMS],
            litlen_codes: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_codes: [0; NUM_ACTIVE_DIST_SYMS],
            cl_luts,
            cl_lens: [0; NUM_CL_SYMS],
            cl_codes: [0; NUM_CL_SYMS],
            cl_freqs: [0; NUM_CL_SYMS],
            combined_lens: [0; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
            rle_syms: Vec::with_capacity(320),
        }
    }
}

struct CompressorState {
    ht4_l1: Vec<[u64; 2]>,
    ht4_l1_packed: bool,
    ht4_tagged: Vec<u32>,
    ht4_hc: Vec<u16>,
    ht3_u16: Vec<u16>,
    ht3_u32: Vec<u32>,
    prev_tagged: Vec<u32>,
    bt_child: Vec<[u16; 2]>,
    base_w: usize,
    l1_freqs: [u32; 320],
    seqs: Vec<MatchSeq>,
    emit: EmitTables,
    dp: Vec<DpNode>,
    match_offsets: Vec<u32>,
    match_pool: Vec<u32>,
    litlen_lens: [u8; NUM_ACTIVE_LITLEN_SYMS],
    litlen_cost: [u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_sym_cost: [u32; NUM_ACTIVE_DIST_SYMS],
    len_cost: [u32; 259],
    segments: Vec<BlockSegment>,
}

impl CompressorState {
    fn new_for_mode(mode: MatchMode) -> Self {
        let mut s = Self {
            ht4_l1: Vec::new(),
            ht4_l1_packed: false,
            ht4_tagged: Vec::new(),
            ht4_hc: Vec::new(),
            ht3_u16: Vec::new(),
            ht3_u32: Vec::new(),
            prev_tagged: Vec::new(),
            bt_child: Vec::new(),
            base_w: 0,
            l1_freqs: [0; 320],
            seqs: Vec::with_capacity(33_000),
            emit: EmitTables::new(),
            dp: Vec::new(),
            match_offsets: Vec::new(),
            match_pool: Vec::new(),
            litlen_lens: [0; NUM_ACTIVE_LITLEN_SYMS],
            litlen_cost: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_sym_cost: [0; NUM_ACTIVE_DIST_SYMS],
            len_cost: [0; 259],
            segments: Vec::with_capacity(64),
        };
        s.prepare_tables(mode, 0);
        s
    }

    fn prepare_tables(&mut self, mode: MatchMode, _input_len: usize) {
        self.base_w = 0;
        match mode {
            MatchMode::Stored => {}
            MatchMode::GreedyHt => {
                if self.ht3_u32.len() < HASH4_L1_SIZE {
                    self.ht3_u32.resize(HASH4_L1_SIZE, 0);
                }
                self.ht3_u32[..HASH4_L1_SIZE].fill(0);
            }
            MatchMode::LazyHt => {
                self.ht4_l1_packed = false;
                if self.ht4_l1.is_empty() {
                    self.ht4_l1.resize(HASH4_SIZE, [0, 0]);
                } else {
                    self.ht4_l1.fill([0, 0]);
                }
                if self.ht3_u32.is_empty() {
                    self.ht3_u32.resize(HASH3_SIZE, 0);
                } else {
                    self.ht3_u32.fill(0);
                }
            }
            MatchMode::LazyHc => {
                self.ht4_l1_packed = false;
                if self.ht4_tagged.is_empty() {
                    self.ht4_tagged.resize(HASH4_HC_SIZE, 0);
                    self.ht3_u16.resize(HASH3_SIZE, 0);
                    self.prev_tagged.resize(MAX_WINDOW_SIZE, 0);
                } else {
                    self.ht4_tagged.fill(0);
                    self.ht3_u16.fill(0);
                }
            }
            MatchMode::NearOptBt => {
                if self.ht4_hc.is_empty() {
                    self.ht4_hc.resize(HASH4_BT_SIZE, 0);
                    self.ht3_u32.resize(HASH3_SIZE, 0);
                } else {
                    self.ht4_hc.fill(0);
                    self.ht3_u32.fill(0);
                }
                if self.bt_child.is_empty() {
                    self.bt_child.resize(MAX_WINDOW_SIZE, [0, 0]);
                    self.dp.reserve(OPT_CHUNK_SIZE + 1);
                    self.match_offsets.reserve(OPT_CHUNK_SIZE + 1);
                    self.match_pool.reserve(OPT_CHUNK_SIZE * 4);
                }
            }
        }
    }

    fn rebase_bt(&mut self) {
        let threshold = (u32::from(REBASE_U16) + 1) << 16;
        let sub_top = u32::from(REBASE_U16) << 16;
        for x in &mut self.ht4_hc {
            *x = x.saturating_sub(REBASE_U16);
        }
        for x in &mut self.ht3_u32 {
            *x = if *x >= threshold { *x - sub_top } else { 0 };
        }
        for p in &mut self.bt_child {
            p[0] = p[0].saturating_sub(REBASE_U16);
            p[1] = p[1].saturating_sub(REBASE_U16);
        }
        self.base_w += REBASE_STEP;
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn hc_chain_search(
    win: &[u8],
    prev: &[u32; MAX_WINDOW_SIZE],
    pos: usize,
    mut cur: u32,
    stored: u16,
    cutoff: u16,
    tag: u16,
    mut best_len: usize,
    mut best_dist: usize,
    mut chain: usize,
    good_len: usize,
    nice: usize,
    max_len: usize,
) -> (usize, usize) {
    debug_assert!(pos + max_len <= win.len() && max_len >= 4);
    let w = &win[..pos + max_len];
    let cur_w = &w[pos..];

    if best_len < 4 {
        loop {
            let cur_pos = (cur >> 16) as u16;
            if chain == 0 || cur_pos < cutoff || cur_pos >= stored {
                break;
            }
            let dist = usize::from(stored - cur_pos);
            let cand = pos - dist;
            if (cur as u16) == tag {
                let cw = &w[cand..];
                best_len = extend_match_fast4_slices(cur_w, cw);
                best_dist = dist;
                chain -= 1;
                if best_len >= good_len {
                    chain >>= 1;
                }
                if chain > 0 {
                    cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
                }
                break;
            }
            chain -= 1;
            if chain == 0 {
                break;
            }
            cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
        }
    }
    let nice_cap = nice.min(max_len);
    if best_len >= 4 && best_len < nice_cap && chain > 0 {
        let mut off_m3 = best_len - 3;
        let mut scan_end = u32::from_le_bytes(cur_w[off_m3..off_m3 + 4].try_into().unwrap());
        let mut cut_chain = best_len >= good_len;
        loop {
            let cur_pos = (cur >> 16) as u16;
            if chain == 0 || cur_pos < cutoff || cur_pos >= stored {
                break;
            }
            let dist = usize::from(stored - cur_pos);
            let cand = pos - dist;
            if (cur as u16) == tag {
                let cw = &w[cand..];
                if u32::from_le_bytes(cw[off_m3..off_m3 + 4].try_into().unwrap()) == scan_end {
                    let mlen = extend_match_fast4_slices(cur_w, cw);
                    let min_gain = usize::from(best_dist == 1 && dist > 64);
                    if mlen > best_len + min_gain {
                        best_len = mlen;
                        best_dist = dist;
                        if best_len >= nice_cap {
                            break;
                        }
                        if !cut_chain && best_len >= good_len {
                            cut_chain = true;
                            chain >>= 2;
                        }
                        off_m3 = best_len - 3;
                        scan_end =
                            u32::from_le_bytes(cur_w[off_m3..off_m3 + 4].try_into().unwrap());
                    }
                }
            }
            chain = chain.saturating_sub(1);
            if chain == 0 {
                break;
            }
            cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
        }
    }
    if best_dist == 0 {
        (0, 0)
    } else {
        (best_len, best_dist)
    }
}

#[inline]
fn tally_literals(ll_freq: &mut [u32; NUM_ACTIVE_LITLEN_SYMS], lits: &[u8]) {
    let chunks = lits.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        ll_freq[usize::from(c[0])] += 1;
        ll_freq[usize::from(c[1])] += 1;
        ll_freq[usize::from(c[2])] += 1;
        ll_freq[usize::from(c[3])] += 1;
    }
    for &b in rem {
        ll_freq[usize::from(b)] += 1;
    }
}

fn fast_entropy_q4(
    litlen_freq: &[u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_freq: &[u32; NUM_ACTIVE_DIST_SYMS],
    byte_len: usize,
) -> u64 {
    let mut sum_ll = 1u32; // EOB = 1
    let mut nz_ll = 1u64;
    let mut extra_bits = 0u64;
    let mut weighted_ll = 0u64;
    for &f in &litlen_freq[..256] {
        if f != 0 {
            sum_ll += f;
            nz_ll += 1;
            weighted_ll += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    for (idx, &f) in litlen_freq[257..NUM_ACTIVE_LITLEN_SYMS].iter().enumerate() {
        if f != 0 {
            sum_ll += f;
            nz_ll += 1;
            extra_bits += u64::from(f) * u64::from(LENGTH_EXTRA[idx]);
            weighted_ll += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    let log_ll = u64::from(log2_q4(sum_ll));
    let ll_q4 = u64::from(sum_ll) * log_ll - weighted_ll;

    let mut sum_d = 0u32;
    let mut nz_d = 0u64;
    let mut weighted_d = 0u64;
    for (idx, &f) in dist_freq.iter().enumerate() {
        if f != 0 {
            sum_d += f;
            nz_d += 1;
            extra_bits += u64::from(f) * u64::from(DIST_EXTRA[idx]);
            weighted_d += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    let mut d_q4 = 0u64;
    if sum_d != 0 {
        d_q4 = u64::from(sum_d) * u64::from(log2_q4(sum_d)) - weighted_d;
    }

    let header_q4 = (180 + nz_ll * 3 + nz_d * 3) << 4;
    let dyn_q4 = header_q4 + ll_q4 + d_q4 + (extra_bits << 4);
    let stored_q4 = (40 + (byte_len as u64) * 8) << 4;
    dyn_q4.min(stored_q4)
}

fn fast_entropy_q4_merged(
    ll_a: &[u32; NUM_ACTIVE_LITLEN_SYMS],
    d_a: &[u32; NUM_ACTIVE_DIST_SYMS],
    ll_b: &[u32; NUM_ACTIVE_LITLEN_SYMS],
    d_b: &[u32; NUM_ACTIVE_DIST_SYMS],
    byte_len: usize,
) -> u64 {
    let mut sum_ll = 1u32;
    let mut nz_ll = 1u64;
    let mut extra_bits = 0u64;
    let mut weighted_ll = 0u64;
    for i in 0..256 {
        let f = ll_a[i] + ll_b[i];
        if f != 0 {
            sum_ll += f;
            nz_ll += 1;
            weighted_ll += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    for idx in 0..(NUM_ACTIVE_LITLEN_SYMS - 257) {
        let f = ll_a[257 + idx] + ll_b[257 + idx];
        if f != 0 {
            sum_ll += f;
            nz_ll += 1;
            extra_bits += u64::from(f) * u64::from(LENGTH_EXTRA[idx]);
            weighted_ll += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    let ll_q4 = u64::from(sum_ll) * u64::from(log2_q4(sum_ll)) - weighted_ll;

    let mut sum_d = 0u32;
    let mut nz_d = 0u64;
    let mut weighted_d = 0u64;
    for idx in 0..NUM_ACTIVE_DIST_SYMS {
        let f = d_a[idx] + d_b[idx];
        if f != 0 {
            sum_d += f;
            nz_d += 1;
            extra_bits += u64::from(f) * u64::from(DIST_EXTRA[idx]);
            weighted_d += u64::from(f) * u64::from(log2_q4(f));
        }
    }
    let mut d_q4 = 0u64;
    if sum_d != 0 {
        d_q4 = u64::from(sum_d) * u64::from(log2_q4(sum_d)) - weighted_d;
    }

    let header_q4 = (180 + nz_ll * 3 + nz_d * 3) << 4;
    let dyn_q4 = header_q4 + ll_q4 + d_q4 + (extra_bits << 4);
    let stored_q4 = (40 + (byte_len as u64) * 8) << 4;
    dyn_q4.min(stored_q4)
}

#[inline]
fn payload_bits(
    litlen_freq: &[u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_freq: &[u32; NUM_ACTIVE_DIST_SYMS],
    litlen_lens: &[u8],
    dist_lens: &[u8],
) -> u64 {
    let mut bits = 0u64;
    for sym in 0..=256 {
        bits += u64::from(litlen_freq[sym]) * u64::from(litlen_lens[sym]);
    }
    for (idx, &freq) in litlen_freq[257..NUM_ACTIVE_LITLEN_SYMS].iter().enumerate() {
        if freq != 0 {
            bits += u64::from(freq)
                * (u64::from(litlen_lens[257 + idx]) + u64::from(LENGTH_EXTRA[idx]));
        }
    }
    for (idx, &freq) in dist_freq.iter().enumerate() {
        if freq != 0 {
            bits += u64::from(freq) * (u64::from(dist_lens[idx]) + u64::from(DIST_EXTRA[idx]));
        }
    }
    bits
}

const FIXED_CL_LUTS: [u32; 320] = {
    let mut t = [0u32; 320];
    let mut i = 0usize;
    while i < NUM_ACTIVE_LITLEN_SYMS {
        let extra = if i >= 257 {
            LENGTH_EXTRA[i - 257] as u32
        } else {
            0
        };
        let cl = FIXED_LITLEN_LENS[i] as u32;
        t[i] = (FIXED_LITLEN_CODES[i] as u32) | (cl << 16) | ((cl + extra) << 24);
        i += 1;
    }
    let mut d = 0usize;
    while d < NUM_ACTIVE_DIST_SYMS {
        let cl = FIXED_DIST_LENS[d] as u32;
        t[288 + d] =
            (FIXED_DIST_CODES[d] as u32) | (cl << 16) | ((cl + (DIST_EXTRA[d] as u32)) << 24);
        d += 1;
    }
    t
};

const LENGTH_BASE32: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut s = 257usize;
    while s <= 285 {
        t[s & 31] = LENGTH_BASE[s - 257];
        s += 1;
    }
    t
};

const DIST_BASE32: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut i = 0usize;
    while i < 30 {
        t[i] = DIST_BASE[i];
        i += 1;
    }
    t
};

const FIXED_EMIT_LUTS: [u32; 608] = {
    let mut t = [0u32; 608];
    let mut i = 0usize;
    while i < 320 {
        t[i] = FIXED_CL_LUTS[i];
        i += 1;
    }
    i = 0;
    while i < 256 {
        let len = i + MIN_MATCH;
        let l_off = (LEN_TO_SYM[len] as usize) & 31;
        let lc = FIXED_CL_LUTS[256 + l_off];
        let l_len = (lc >> 16) & 0xFF;
        let l_tot = lc >> 24;
        let extra = (len - LENGTH_BASE32[l_off] as usize) as u32;
        t[320 + i] = (lc & 0xFFFF) | (extra << l_len) | (l_tot << 24);
        i += 1;
    }
    i = 0;
    while i < 30 {
        t[576 + i] = DIST_BASE32[i] as u32;
        i += 1;
    }
    t
};

fn emit_block_fast(
    writer: &mut FastBitWriter<'_>,
    raw_bytes: &[u8],
    seqs: &[MatchSeq],
    litlen_freq_in: &[u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_freq: &[u32; NUM_ACTIVE_DIST_SYMS],
    bfinal: bool,
    scratch: &mut EmitTables,
) {
    let mut litlen_freq = *litlen_freq_in;
    litlen_freq[END_OF_BLOCK] = 1;

    compute_huffman_lengths(
        &litlen_freq,
        MAX_BITS,
        &mut scratch.litlen_lens,
        &mut scratch.huffman,
    );
    compute_huffman_lengths(
        dist_freq,
        MAX_BITS,
        &mut scratch.dist_lens,
        &mut scratch.huffman,
    );

    let pad_bits = u64::from((8 - ((writer.bits + 3) % 8)) % 8);
    let num_stored_chunks = (raw_bytes.len().max(1) as u64).div_ceil(65535);
    let stored_bits =
        3 + pad_bits + 32 + (num_stored_chunks - 1) * 40 + (raw_bytes.len() as u64) * 8;
    let fixed_payload = payload_bits(
        &litlen_freq,
        dist_freq,
        &FIXED_LITLEN_LENS,
        &FIXED_DIST_LENS,
    );
    let fixed_bits = 3 + fixed_payload;

    let mut hlit = NUM_ACTIVE_LITLEN_SYMS;
    while hlit > 257 && scratch.litlen_lens[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = NUM_ACTIVE_DIST_SYMS;
    while hdist > 1 && scratch.dist_lens[hdist - 1] == 0 {
        hdist -= 1;
    }
    let total_lens = hlit + hdist;
    scratch.combined_lens[..hlit].copy_from_slice(&scratch.litlen_lens[..hlit]);
    scratch.combined_lens[hlit..total_lens].copy_from_slice(&scratch.dist_lens[..hdist]);

    crate::deflate::rle_encode_code_lengths(
        &scratch.combined_lens[..total_lens],
        &mut scratch.rle_syms,
        &mut scratch.cl_freqs,
    );
    compute_huffman_lengths(
        &scratch.cl_freqs,
        MAX_CL_BITS,
        &mut scratch.cl_lens,
        &mut scratch.huffman,
    );
    let mut hclen = NUM_CL_SYMS;
    while hclen > 4 && scratch.cl_lens[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }

    let mut cl_tree_bits = 14 + (hclen as u64) * 3;
    for &(sym, extra_bits, _) in &scratch.rle_syms {
        cl_tree_bits += u64::from(scratch.cl_lens[usize::from(sym)]) + u64::from(extra_bits);
    }
    let dyn_payload = payload_bits(
        &litlen_freq,
        dist_freq,
        &scratch.litlen_lens,
        &scratch.dist_lens,
    );
    let dyn_bits = 3 + cl_tree_bits + dyn_payload;

    if stored_bits <= dyn_bits && stored_bits <= fixed_bits {
        let total_chunks = raw_bytes.len().div_ceil(65535);
        for (idx, chunk) in raw_bytes.chunks(65535).enumerate() {
            writer.write_stored_block(chunk, bfinal && idx + 1 == total_chunks);
        }
        return;
    }

    if dyn_bits < fixed_bits {
        build_canonical_codes(&scratch.cl_lens, &mut scratch.cl_codes);
        build_canonical_codes(
            &scratch.litlen_lens[..hlit],
            &mut scratch.litlen_codes[..hlit],
        );
        build_canonical_codes(
            &scratch.dist_lens[..hdist],
            &mut scratch.dist_codes[..hdist],
        );
        for (dst, (&l, &c)) in scratch.cl_luts[..257].iter_mut().zip(
            scratch.litlen_lens[..257]
                .iter()
                .zip(&scratch.litlen_codes[..257]),
        ) {
            let cl = u32::from(l);
            *dst = u32::from(c) | (cl << 16) | (cl << 24);
        }
        for (idx, (&base, &ex)) in LENGTH_BASE.iter().zip(&LENGTH_EXTRA).enumerate() {
            let sym = 257 + idx;
            if sym >= hlit {
                break;
            }
            let l_len = u32::from(scratch.litlen_lens[sym]);
            let l_code = u32::from(scratch.litlen_codes[sym]);
            let l_tot = l_len + u32::from(ex);
            let start_m3 = usize::from(base) - MIN_MATCH;
            let end_m3 = (start_m3 + (1usize << ex)).min(256);
            let hdr = l_code | (l_tot << 24);
            for (off, slot) in scratch.cl_luts[320 + start_m3..320 + end_m3]
                .iter_mut()
                .enumerate()
            {
                *slot = hdr | ((off as u32) << l_len);
            }
            scratch.cl_luts[sym] = l_code | (l_len << 16) | (l_tot << 24);
        }
        for (d, ((&l, &c), &ex)) in scratch.dist_lens[..hdist]
            .iter()
            .zip(&scratch.dist_codes[..hdist])
            .zip(&DIST_EXTRA[..hdist])
            .enumerate()
        {
            let cl = u32::from(l);
            scratch.cl_luts[288 + d] = u32::from(c) | (cl << 16) | ((cl + u32::from(ex)) << 24);
        }

        writer.write_bits(u64::from(bfinal) | (2 << 1), 3);
        writer.write_bits((hlit - 257) as u64, 5);
        writer.write_bits((hdist - 1) as u64, 5);
        writer.write_bits((hclen - 4) as u64, 4);
        for &cl_idx in &CL_ORDER[..hclen] {
            writer.write_bits(u64::from(scratch.cl_lens[cl_idx]), 3);
        }
        for &(sym, extra_bits, extra_val) in &scratch.rle_syms {
            let si = usize::from(sym);
            writer.write_bits(u64::from(scratch.cl_codes[si]), scratch.cl_lens[si]);
            if extra_bits != 0 {
                writer.write_bits(u64::from(extra_val), extra_bits);
            }
        }
        emit_sequences_fast(writer, raw_bytes, seqs, dyn_payload, &scratch.cl_luts);
    } else {
        writer.write_bits(u64::from(bfinal) | (1 << 1), 3);
        emit_sequences_fast(writer, raw_bytes, seqs, fixed_payload, &FIXED_EMIT_LUTS);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn emit_lit_slice(
    mut l_cur: &[u8],
    luts: &[u32; 608],
    out: &mut [u8],
    pos: &mut usize,
    bitbuf: &mut u64,
    bits: &mut u8,
) {
    while let &[b0, b1, b2, ref l_rest @ ..] = l_cur {
        let Some(slot) = out.get_mut(*pos..*pos + 8) else {
            return;
        };
        l_cur = l_rest;
        let c0 = luts[usize::from(b0)];
        *bitbuf |= u64::from(c0 as u16) << *bits;
        *bits += (c0 >> 16) as u8;
        let c1 = luts[usize::from(b1)];
        *bitbuf |= u64::from(c1 as u16) << *bits;
        *bits += (c1 >> 16) as u8;
        let c2 = luts[usize::from(b2)];
        *bitbuf |= u64::from(c2 as u16) << *bits;
        *bits += (c2 >> 16) as u8;
        slot.copy_from_slice(&bitbuf.to_le_bytes());
        let adv = usize::from(*bits >> 3);
        *pos += adv;
        *bitbuf >>= adv << 3;
        *bits &= 7;
    }
    while let Some((&b, rest)) = l_cur.split_first() {
        l_cur = rest;
        let c = luts[usize::from(b)];
        *bitbuf |= u64::from(c as u16) << *bits;
        *bits += (c >> 16) as u8;
    }
}

#[inline(never)]
fn emit_sequences_fast(
    writer: &mut FastBitWriter<'_>,
    raw_bytes: &[u8],
    seqs: &[MatchSeq],
    payload_bits: u64,
    luts: &[u32; 608],
) {
    if writer.overflow {
        return;
    }
    let rem_bytes_needed = (usize::from(writer.bits) + payload_bits as usize).div_ceil(8);
    if writer.pos + rem_bytes_needed > writer.buf.len() {
        writer.overflow = true;
        return;
    }
    if writer.pos + rem_bytes_needed + 16 > writer.buf.len() {
        emit_sequences_slow(writer, raw_bytes, seqs, (&luts[..320]).try_into().unwrap());
        return;
    }
    let out_end = writer.pos + rem_bytes_needed + 16;
    let out = &mut writer.buf[..out_end];
    let mut pos = writer.pos;
    let mut bitbuf = writer.bitbuf;
    let mut bits = writer.bits;
    while bits >= 8 {
        if let Some(byte) = out.get_mut(pos) {
            *byte = bitbuf as u8;
        }
        bitbuf >>= 8;
        bits -= 8;
        pos += 1;
    }
    let (main_seqs, tail_lr) = if let Some((last, rest)) = seqs.split_last() {
        if last.dist == 0 {
            (rest, last.litrun as usize)
        } else {
            (seqs, 0)
        }
    } else {
        (seqs, 0)
    };
    let mut raw_rem = raw_bytes;

    for &seq in main_seqs {
        let lr = seq.litrun as usize;
        if lr == 1 {
            if let Some((&b0, rest)) = raw_rem.split_first() {
                raw_rem = rest;
                let c0 = luts[usize::from(b0)];
                bitbuf |= u64::from(c0 as u16) << bits;
                bits += (c0 >> 16) as u8;
            }
        } else if lr == 2 {
            if let Some(&[b0, b1, ..]) = raw_rem.get(..2) {
                raw_rem = &raw_rem[2..];
                let c0 = luts[usize::from(b0)];
                bitbuf |= u64::from(c0 as u16) << bits;
                bits += (c0 >> 16) as u8;
                let c1 = luts[usize::from(b1)];
                bitbuf |= u64::from(c1 as u16) << bits;
                bits += (c1 >> 16) as u8;
            }
        } else if lr > 2 {
            let (lits, rest) = if lr <= raw_rem.len() {
                raw_rem.split_at(lr)
            } else {
                (&[][..], raw_rem)
            };
            raw_rem = rest;
            emit_lit_slice(lits, luts, out, &mut pos, &mut bitbuf, &mut bits);
        }
        let lc = luts[320 + usize::from(seq.len_m3)];
        let l_tot = (lc >> 24) as u8;
        let l_bits = u64::from(lc & 0x00FF_FFFF);
        let d_sym = usize::from(seq.d_sym) & 31;
        let dc = luts[288 + d_sym];
        let d_len = (dc >> 16) as u8;
        let d_tot = (dc >> 24) as u8;
        let d_base = luts[576 + d_sym] as u16;
        let d_bits = u64::from(dc as u16) | (u64::from(seq.dist.wrapping_sub(d_base)) << d_len);
        let Some(slot) = out.get_mut(pos..pos + 16) else {
            break;
        };
        let flush_off = if bits > 15 {
            slot[..8].copy_from_slice(&bitbuf.to_le_bytes());
            let adv = usize::from(bits >> 3) & 7;
            pos += adv;
            bitbuf >>= adv << 3;
            bits &= 7;
            adv
        } else {
            0
        };
        let ld_bits = l_bits | (d_bits << l_tot);
        bitbuf |= ld_bits << bits;
        bits += l_tot + d_tot;
        slot[flush_off..flush_off + 8].copy_from_slice(&bitbuf.to_le_bytes());
        let adv = usize::from(bits >> 3);
        pos += adv;
        bitbuf >>= adv << 3;
        bits &= 7;
        let len = usize::from(seq.len_m3) + MIN_MATCH;
        raw_rem = raw_rem.get(len..).unwrap_or(&[]);
    }
    if tail_lr != 0 {
        let l_cur = raw_rem.get(..tail_lr).unwrap_or(&[]);
        emit_lit_slice(l_cur, luts, out, &mut pos, &mut bitbuf, &mut bits);
        if bits >= 8
            && let Some(slot) = out.get_mut(pos..pos + 8)
        {
            slot.copy_from_slice(&bitbuf.to_le_bytes());
            let adv = usize::from(bits >> 3);
            pos += adv;
            bitbuf >>= adv << 3;
            bits &= 7;
        }
    }

    let eob_c = luts[END_OF_BLOCK];
    let eob_val = u64::from(eob_c as u16);
    let eob_len = (eob_c >> 16) as u8;
    bitbuf |= eob_val << bits;
    bits += eob_len;
    while bits >= 8 {
        if let Some(byte) = out.get_mut(pos) {
            *byte = bitbuf as u8;
        }
        bitbuf >>= 8;
        bits -= 8;
        pos += 1;
    }
    writer.pos = pos;
    writer.bitbuf = bitbuf;
    writer.bits = bits;
}

#[cold]
#[inline(never)]
fn emit_sequences_slow(
    writer: &mut FastBitWriter<'_>,
    raw_bytes: &[u8],
    seqs: &[MatchSeq],
    cl_luts: &[u32; 320],
) {
    let litlen_cl = &cl_luts[..288];
    let dist_cl = &cl_luts[288..320];

    let buf_len = writer.buf.len();
    let mut pos = writer.pos;
    let mut bitbuf = writer.bitbuf;
    let mut bits = writer.bits;

    macro_rules! write_bits_local {
        ($val:expr, $nbits:expr) => {{
            let val = $val;
            let nbits = $nbits;
            let sum = bits + nbits;
            if sum < 64 {
                bitbuf |= val << bits;
                bits = sum;
            } else {
                let word = bitbuf | (val << bits);
                if pos + 8 <= buf_len {
                    writer.buf[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
                    pos += 8;
                    bitbuf = val >> (64 - bits);
                    bits = sum - 64;
                } else {
                    while bits >= 8 {
                        if pos < buf_len {
                            writer.buf[pos] = bitbuf as u8;
                            pos += 1;
                            bitbuf >>= 8;
                            bits -= 8;
                        } else {
                            writer.overflow = true;
                            break;
                        }
                    }
                    if !writer.overflow {
                        let sum2 = bits + nbits;
                        bitbuf |= val << bits;
                        bits = sum2;
                        while bits >= 8 {
                            if pos < buf_len {
                                writer.buf[pos] = bitbuf as u8;
                                pos += 1;
                                bitbuf >>= 8;
                                bits -= 8;
                            } else {
                                writer.overflow = true;
                                break;
                            }
                        }
                    }
                    if writer.overflow {
                        break;
                    }
                }
            }
        }};
    }

    let mut bpos = 0usize;
    for &seq in seqs {
        let lr = seq.litrun as usize;
        if lr != 0 {
            for &b in &raw_bytes[bpos..bpos + lr] {
                let c = litlen_cl[usize::from(b)];
                write_bits_local!(u64::from(c as u16), (c >> 16) as u8);
            }
            if writer.overflow {
                break;
            }
            bpos += lr;
        }
        if seq.dist != 0 {
            let len = usize::from(seq.len_m3) + MIN_MATCH;
            let dist = usize::from(seq.dist);
            let l_sym = usize::from(LEN_TO_SYM[len]);
            let l_idx = l_sym - 257;
            let lc = litlen_cl[l_sym];
            let l_len = (lc >> 16) as u8;
            let l_bits =
                u64::from(lc as u16) | (u64::from((len as u16) - LENGTH_BASE[l_idx]) << l_len);
            let d_sym = usize::from(seq.d_sym);
            let dc = dist_cl[d_sym];
            let d_len = (dc >> 16) as u8;
            let d_bits =
                u64::from(dc as u16) | (u64::from((dist as u16) - DIST_BASE[d_sym]) << d_len);
            let comb = l_bits | (d_bits << (l_len + LENGTH_EXTRA[l_idx]));
            write_bits_local!(
                comb,
                l_len + LENGTH_EXTRA[l_idx] + d_len + DIST_EXTRA[d_sym]
            );
            bpos += len;
        }
    }

    if !writer.overflow {
        while bits >= 8 {
            if pos < buf_len {
                writer.buf[pos] = bitbuf as u8;
                pos += 1;
                bitbuf >>= 8;
                bits -= 8;
            } else {
                writer.overflow = true;
                break;
            }
        }
        if !writer.overflow {
            let eob_c = litlen_cl[END_OF_BLOCK];
            let eob_val = u64::from(eob_c as u16);
            let eob_len = (eob_c >> 16) as u8;
            bitbuf |= eob_val << bits;
            bits += eob_len;
            while bits >= 8 {
                if pos < buf_len {
                    writer.buf[pos] = bitbuf as u8;
                    pos += 1;
                    bitbuf >>= 8;
                    bits -= 8;
                } else {
                    writer.overflow = true;
                    break;
                }
            }
        }
    }
    writer.pos = pos;
    writer.bitbuf = bitbuf;
    writer.bits = bits;
}

#[inline]
fn chunk_l1_divergence(chunk: &[u8]) -> i32 {
    const WIN: usize = 1024;
    if chunk.len() < WIN * 8 {
        return i32::MAX;
    }
    let span = chunk.len() - WIN;
    let mut hists = [[0i32; 16]; 8];
    for (k, h) in hists.iter_mut().enumerate() {
        let off = (k * span) / 7;
        for &b in &chunk[off..off + WIN] {
            h[usize::from(b >> 4)] += 1;
        }
    }
    let mut max_l1 = 0i32;
    for a in 0..7 {
        for b in (a + 1)..8 {
            let l1: i32 = hists[a]
                .iter()
                .zip(&hists[b])
                .map(|(x, y)| (x - y).abs())
                .sum();
            if l1 > max_l1 {
                max_l1 = l1;
            }
        }
    }
    max_l1
}

struct LazyHcParams {
    min_lazy: usize,
    eff_chain: usize,
    eff_lazy: usize,
    eff_insert: usize,
    eff_nice: usize,
    eff_good_len: usize,
    ins3_cap: usize,
    lazy_chain: usize,
}

fn lazy_hc_params(
    allow_len3: bool,
    skewed: bool,
    cfg: FastLevelCfg,
    min_len: usize,
    far4_max: usize,
) -> LazyHcParams {
    let fast_delta_hc = !allow_len3 && !skewed && far4_max < MAX_WINDOW_SIZE;
    let min_lazy = if !skewed || cfg.max_chain <= 16 {
        4
    } else {
        min_len
    };
    let eff_chain = if !allow_len3 {
        if fast_delta_hc {
            if cfg.max_chain <= 7 {
                7
            } else if cfg.max_chain <= 16 {
                8
            } else {
                9
            }
        } else if !skewed {
            if cfg.max_chain <= 7 {
                3
            } else if cfg.max_chain <= 16 {
                4
            } else {
                5
            }
        } else if cfg.max_chain <= 6 {
            12
        } else if cfg.max_chain < 8 {
            9
        } else {
            128
        }
    } else if skewed {
        if cfg.max_chain >= 80 {
            384
        } else if cfg.max_chain >= 16 {
            (cfg.max_chain * 5).clamp(80, 320)
        } else if cfg.max_chain >= 8 {
            56
        } else {
            (cfg.max_chain * 6).clamp(40, 320)
        }
    } else if cfg.max_chain <= 7 {
        4
    } else if cfg.max_chain <= 32 {
        5
    } else {
        7
    };
    let eff_lazy = if allow_len3 {
        if skewed {
            if cfg.max_chain >= 80 {
                128
            } else if cfg.max_chain >= 16 {
                (cfg.max_lazy * 4).max(20)
            } else if cfg.max_chain >= 8 {
                16
            } else {
                cfg.max_lazy
            }
        } else if cfg.max_chain <= 6 {
            0
        } else if cfg.max_chain < 16 {
            5
        } else {
            6
        }
    } else if fast_delta_hc {
        if cfg.max_chain <= 16 { 5 } else { 8 }
    } else if !skewed {
        if cfg.max_chain <= 8 {
            4
        } else if cfg.max_chain < 80 {
            6
        } else {
            8
        }
    } else if cfg.max_chain <= 6 {
        0
    } else if cfg.max_chain < 8 {
        4
    } else if cfg.max_chain < 80 {
        24
    } else {
        MAX_MATCH
    };
    let eff_insert = if !allow_len3 {
        if fast_delta_hc {
            if cfg.max_chain <= 8 { 4 } else { 5 }
        } else if !skewed {
            if cfg.max_chain <= 8 { 2 } else { 4 }
        } else if cfg.max_chain <= 6 {
            7
        } else if cfg.max_chain < 8 {
            6
        } else if cfg.max_chain < 80 {
            32
        } else {
            160
        }
    } else if skewed {
        if cfg.max_chain >= 80 {
            160
        } else if cfg.max_chain >= 16 {
            32
        } else {
            28
        }
    } else if cfg.max_chain <= 8 {
        3
    } else {
        5
    };
    let eff_nice = if allow_len3 {
        if skewed {
            if cfg.max_chain >= 80 {
                MAX_MATCH
            } else if cfg.max_chain >= 16 {
                cfg.nice_len.max(96)
            } else if cfg.max_chain >= 8 {
                72
            } else if cfg.max_chain == 7 {
                40
            } else {
                cfg.nice_len
            }
        } else if cfg.max_chain >= 16 {
            72
        } else if cfg.max_chain == 7 {
            cfg.nice_len
        } else {
            40
        }
    } else if skewed && cfg.max_chain >= 80 {
        MAX_MATCH
    } else if cfg.max_chain >= 80 {
        64
    } else if !skewed {
        if cfg.max_chain >= 8 { 48 } else { 36 }
    } else if cfg.max_chain >= 8 {
        96
    } else if cfg.max_chain <= 6 {
        40
    } else {
        56
    };
    let eff_good_len = if skewed {
        if cfg.max_chain >= 80 {
            64
        } else {
            (cfg.good_len * 2).max(16)
        }
    } else {
        cfg.good_len
    };
    let ins3_cap = if allow_len3 && skewed && cfg.max_chain >= 40 {
        eff_insert
    } else {
        0
    };
    let lazy_chain = if skewed {
        if cfg.max_chain >= 80 {
            176
        } else {
            (eff_chain >> 1).max(24)
        }
    } else if fast_delta_hc {
        3
    } else {
        2
    };
    LazyHcParams {
        min_lazy,
        eff_chain,
        eff_lazy,
        eff_insert,
        eff_nice,
        eff_good_len,
        ins3_cap,
        lazy_chain,
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hc_read_ht3(ht3: &mut [u16; HASH3_SIZE], scan4: u32, stored: u16, want_ht3: bool) -> u16 {
    if want_ht3 {
        let h3 = hash3_u24(scan4 & 0x00FF_FFFF);
        let c3 = ht3[h3];
        ht3[h3] = stored;
        c3
    } else {
        0
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn hc_resolve_ht3(
    w: &[u8],
    pos: usize,
    stored: u16,
    min_stored: u16,
    c3_raw: u16,
    scan4: u32,
    want_ht3: bool,
    best_len: &mut usize,
    best_dist: &mut usize,
) {
    if *best_len < 4 && want_ht3 && c3_raw > min_stored && c3_raw < stored {
        let d3 = usize::from(stored - c3_raw);
        #[allow(clippy::verbose_bit_mask)]
        if d3 <= 4096
            && let Some(cand3) = pos.checked_sub(d3)
            && ((u32::from_le_bytes(w[cand3..cand3 + 4].try_into().unwrap()) ^ scan4) & 0x00FF_FFFF)
                == 0
        {
            *best_len = 3;
            *best_dist = d3;
        }
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn hc_pick_req_chain(
    skewed: bool,
    have_prev: bool,
    min_len: usize,
    prev_len: usize,
    eff_chain: usize,
    lazy_chain: usize,
    max_chain: usize,
    misses: u32,
    match_ema: u32,
    dense_ema: u32,
    ema_floor: u32,
    allow_len3: bool,
) -> (usize, usize) {
    if skewed {
        return if have_prev {
            (prev_len, lazy_chain)
        } else {
            (min_len, eff_chain)
        };
    }
    if allow_len3 && match_ema >= 176 {
        if misses >= if eff_chain <= 4 { 8 } else { 12 } {
            (if have_prev { prev_len } else { min_len }, 3)
        } else {
            let (l_c, f_c) = if ema_floor >= 176 {
                match eff_chain {
                    4 if max_chain == 7 => (7, 14),
                    4 => (4, 9),
                    5 => (18, 38),
                    _ => (64, 128),
                }
            } else if match_ema >= 224 {
                match eff_chain {
                    4 if max_chain < 7 => (5, 10),
                    4 => (4, 7),
                    _ => (6, 12),
                }
            } else {
                match eff_chain {
                    4 if max_chain < 7 => (3, 6),
                    4 => (3, 5),
                    _ => (4, 8),
                }
            };
            if have_prev {
                (prev_len, l_c)
            } else {
                (min_len, f_c)
            }
        }
    } else if allow_len3
        && eff_chain <= 5
        && (dense_ema >= 112 || (dense_ema >= 72 && match_ema >= 56))
    {
        if misses >= 4 {
            (if have_prev { prev_len } else { min_len }, 2)
        } else if have_prev {
            let c = if eff_chain <= 4 {
                if max_chain >= 7 && dense_ema >= 112 {
                    4
                } else if max_chain >= 7 && dense_ema >= 88 && match_ema >= 56 {
                    3
                } else {
                    1
                }
            } else {
                2
            };
            (prev_len, c)
        } else {
            let c = if eff_chain <= 4 {
                if max_chain == 7 && dense_ema >= 88 && match_ema >= 56 {
                    6
                } else {
                    2
                }
            } else {
                3
            };
            (min_len, c)
        }
    } else if misses
        >= if allow_len3 && (eff_chain >= 7 || max_chain == 7) {
            2
        } else if allow_len3 {
            6
        } else if eff_chain >= 6 {
            5
        } else {
            3
        }
    {
        (
            if have_prev { prev_len } else { min_len },
            if eff_chain <= 5
                || (eff_chain >= 7
                    && allow_len3
                    && (dense_ema < 96 || (dense_ema < 112 && match_ema < 56)))
            {
                1
            } else {
                2
            },
        )
    } else if have_prev {
        (
            prev_len,
            if eff_chain >= 7 {
                if allow_len3 { 2 } else { lazy_chain }
            } else if allow_len3 && eff_chain <= 4 {
                1
            } else {
                lazy_chain
            },
        )
    } else {
        (
            min_len,
            if eff_chain >= 6 {
                if eff_chain >= 7
                    && allow_len3
                    && (dense_ema < 96 || (dense_ema < 112 && match_ema < 56))
                {
                    if match_ema < 56 {
                        1
                    } else if dense_ema >= 72 {
                        3
                    } else {
                        2
                    }
                } else if max_chain == 7 {
                    if match_ema < 56 {
                        6
                    } else if dense_ema >= 96 {
                        7
                    } else {
                        4
                    }
                } else {
                    5
                }
            } else if allow_len3
                && (eff_chain <= 4 || (eff_chain == 5 && dense_ema < 72 && match_ema < 56))
            {
                1
            } else if eff_chain == 5 {
                if allow_len3 {
                    if max_chain == 8 && dense_ema >= 56 {
                        1
                    } else {
                        3
                    }
                } else {
                    4
                }
            } else if max_chain == 7 && dense_ema < 64 {
                1
            } else if max_chain == 7 {
                2
            } else {
                3
            },
        )
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hc_miss_step(
    skewed: bool,
    misses: u32,
    match_ema: u32,
    dense_ema: u32,
    max_chain: usize,
    allow_len3: bool,
) -> usize {
    if skewed {
        1
    } else if allow_len3 && match_ema >= 176 {
        if misses >= 18 {
            (1 + ((misses - 18) >> 3) as usize).min(6)
        } else {
            1
        }
    } else if allow_len3 && (7..=8).contains(&max_chain) && dense_ema < 56 && match_ema < 56 {
        if misses >= 7 {
            (2 + ((misses - 7) >> 2) as usize).min(6)
        } else {
            1
        }
    } else if allow_len3 && dense_ema >= 96 {
        if misses >= 10 {
            (1 + ((misses - 10) >> 3) as usize).min(4)
        } else {
            1
        }
    } else if allow_len3 {
        if misses >= 10 {
            (1 + ((misses - 10) >> 2) as usize).min(8)
        } else {
            1
        }
    } else if misses >= 3 {
        (1 + ((misses - 3) >> 2) as usize).min(8)
    } else {
        1
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hc_filter_match(
    w: &[u8],
    pos: usize,
    dom_byte: u8,
    allow_len3: bool,
    best_len: usize,
    best_dist: &mut usize,
) {
    if allow_len3 {
        if (*best_dist == 1 && w[pos] == dom_byte && best_len < 6)
            || (*best_dist > 1
                && w[pos] == dom_byte
                && (best_len < 5 || (best_len == 5 && *best_dist > 4096)))
        {
            *best_dist = 0;
        }
    } else if *best_dist > 1
        && w[pos] == dom_byte
        && ((best_len == 4 && *best_dist > 4096) || (best_len == 5 && *best_dist > 16384))
    {
        *best_dist = 0;
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn record_match_seq(
    w: &[u8],
    emit_pos: usize,
    next_emit: usize,
    emit_mlen: usize,
    emit_dist: usize,
    seqs: &mut [MatchSeq],
    nseqs: &mut usize,
    freqs: &mut [u32; 320],
    lit_tally_thr: usize,
) {
    let litrun = emit_pos - next_emit;
    if litrun == 1 {
        freqs[usize::from(w[next_emit])] += 1;
    } else if litrun >= lit_tally_thr {
        tally_literals(
            (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
            &w[next_emit..emit_pos],
        );
    } else if litrun > 1 {
        for &b in &w[next_emit..emit_pos] {
            freqs[usize::from(b)] += 1;
        }
    }
    let seq = MatchSeq::new(litrun as u32, emit_mlen, emit_dist);
    if *nseqs < seqs.len() {
        seqs[*nseqs] = seq;
        *nseqs += 1;
    }
    freqs[256 + (usize::from(LEN_TO_SYM[emit_mlen]) & 31)] += 1;
    freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
}

/// Fast whole-buffer RFC 1950/1951/1952 compressor supporting levels `0..=12` (`default = 6`),
/// 4-byte/binary-tree matchfinding, entropy block splitting, and near-optimal DP.
pub struct LibdeflateCompressor {
    level: u8,
    state: Box<CompressorState>,
}

impl Default for LibdeflateCompressor {
    fn default() -> Self {
        Self::new(6).expect("default libdeflate level 6 is valid")
    }
}

impl LibdeflateCompressor {
    /// Allocate a whole-buffer compressor at `level` (`0..=12`, where `6` is default).
    pub fn new(level: i32) -> Result<Self> {
        if !(0..=12).contains(&level) {
            return Err(DeflateError::InvalidLevel(level));
        }
        Ok(Self {
            level: level.cast_unsigned() as u8,
            state: Box::new(CompressorState::new_for_mode(
                LIBDEFLATE_LEVELS[level.cast_unsigned() as usize].mode,
            )),
        })
    }

    /// Configured compression level (`0..=12`).
    #[must_use]
    pub const fn level(&self) -> i32 {
        self.level as i32
    }

    /// Worst-case raw DEFLATE compressed size for `in_nbytes` input bytes (`libdeflate` 1.23 bound).
    #[must_use]
    pub const fn deflate_bound(in_nbytes: usize) -> usize {
        let min_blocks = if in_nbytes == 0 {
            1
        } else {
            in_nbytes.div_ceil(5000)
        };
        let stored_blocks = if in_nbytes == 0 {
            1
        } else {
            in_nbytes.div_ceil(65535)
        };
        let blocks = if min_blocks > stored_blocks {
            min_blocks
        } else {
            stored_blocks
        };
        in_nbytes.saturating_add(blocks.saturating_mul(5))
    }

    /// Worst-case zlib compressed size for `in_nbytes` input bytes.
    #[must_use]
    pub const fn zlib_bound(in_nbytes: usize) -> usize {
        Self::deflate_bound(in_nbytes).saturating_add(6)
    }

    /// Worst-case gzip compressed size for `in_nbytes` input bytes.
    #[must_use]
    pub const fn gzip_bound(in_nbytes: usize) -> usize {
        Self::deflate_bound(in_nbytes).saturating_add(18)
    }

    /// Worst-case raw DEFLATE compressed size (`libdeflate_deflate_compress_bound` equivalent).
    #[must_use]
    pub const fn compress_bound(&self, in_nbytes: usize) -> usize {
        Self::deflate_bound(in_nbytes)
    }

    /// Worst-case raw DEFLATE compressed size (`libdeflate_deflate_compress_bound` alias).
    #[must_use]
    pub const fn deflate_compress_bound(&self, in_nbytes: usize) -> usize {
        Self::deflate_bound(in_nbytes)
    }

    /// Worst-case zlib compressed size (`libdeflate_zlib_compress_bound` equivalent).
    #[must_use]
    pub const fn zlib_compress_bound(&self, in_nbytes: usize) -> usize {
        Self::zlib_bound(in_nbytes)
    }

    /// Worst-case gzip compressed size (`libdeflate_gzip_compress_bound` equivalent).
    #[must_use]
    pub const fn gzip_compress_bound(&self, in_nbytes: usize) -> usize {
        Self::gzip_bound(in_nbytes)
    }

    /// Compress `input` into raw RFC 1951 DEFLATE bytes inside `output`.
    pub fn deflate_compress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let mut writer = FastBitWriter::from_slice(output);
        Self::encode_raw_into_writer(&mut self.state, self.level, input, &mut writer);
        writer.finish_len()
    }

    /// Compress `input` into RFC 1950 zlib bytes inside `output`.
    pub fn zlib_compress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let mut writer = FastBitWriter::from_slice(output);
        let hdr = encode_zlib_header(
            15,
            i32::from(self.level.min(9)),
            crate::error::Strategy::Default,
            false,
        );
        writer.push_slice(&hdr);
        Self::encode_raw_into_writer(&mut self.state, self.level, input, &mut writer);
        let sum = adler32(1, input);
        writer.push_slice(&sum.to_be_bytes());
        writer.finish_len()
    }

    /// Compress `input` into RFC 1952 gzip bytes inside `output`.
    pub fn gzip_compress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let mut hdr_bytes = Vec::with_capacity(10);
        let hdr = GzipHeader::default();
        encode_gzip_header(&hdr, i32::from(self.level.min(9)), &mut hdr_bytes)?;
        let mut writer = FastBitWriter::from_slice(output);
        writer.push_slice(&hdr_bytes);
        Self::encode_raw_into_writer(&mut self.state, self.level, input, &mut writer);
        let crc = crc32(0, input);
        writer.push_slice(&crc.to_le_bytes());
        writer.push_slice(&(input.len() as u32).to_le_bytes());
        writer.finish_len()
    }

    fn compress_into_new_vec(
        init_cap: usize,
        mut f: impl FnMut(&mut [u8]) -> Result<usize>,
    ) -> Vec<u8> {
        let mut cap = init_cap.max(64);
        loop {
            let mut out = vec![0u8; cap];
            if let Ok(n) = f(&mut out) {
                out.truncate(n);
                return out;
            }
            cap = cap.saturating_mul(2);
        }
    }

    /// Compress `input` into a newly allocated raw DEFLATE `Vec<u8>`.
    pub fn deflate_compress_to_vec(&mut self, input: &[u8]) -> Vec<u8> {
        let bound = Self::deflate_bound(input.len());
        Self::compress_into_new_vec(bound, |out| self.deflate_compress(input, out))
    }

    /// Compress `input` into a newly allocated zlib `Vec<u8>`.
    pub fn zlib_compress_to_vec(&mut self, input: &[u8]) -> Vec<u8> {
        let bound = Self::zlib_bound(input.len());
        Self::compress_into_new_vec(bound, |out| self.zlib_compress(input, out))
    }

    /// Compress `input` into a newly allocated gzip `Vec<u8>`.
    pub fn gzip_compress_to_vec(&mut self, input: &[u8]) -> Vec<u8> {
        let bound = Self::gzip_bound(input.len());
        Self::compress_into_new_vec(bound, |out| self.gzip_compress(input, out))
    }

    fn encode_raw_into_writer(
        state: &mut CompressorState,
        level: u8,
        input: &[u8],
        writer: &mut FastBitWriter<'_>,
    ) {
        let cfg = LIBDEFLATE_LEVELS[level as usize];
        if cfg.mode == MatchMode::Stored {
            Self::emit_stored_all(input, writer);
            return;
        }
        if input.is_empty() {
            writer.write_bits(0b011, 3);
            writer.write_bits(0, 7);
            writer.align_to_byte();
            return;
        }
        state.prepare_tables(cfg.mode, input.len());
        let mut hc_ht_ready = false;
        let mut hc_ht_base_w = 0usize;
        let l1_mode = if cfg.mode == MatchMode::GreedyHt {
            Self::classify_l1(input)
        } else {
            0
        };

        let chunk_size = match cfg.mode {
            MatchMode::GreedyHt => 131_072,
            MatchMode::LazyHt | MatchMode::LazyHc => 262_144,
            _ => OPT_CHUNK_SIZE,
        };
        let total_chunks = input.len().div_ceil(chunk_size);

        for chunk_idx in 0..total_chunks {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(input.len());
            let is_last = chunk_idx + 1 == total_chunks;

            if cfg.mode != MatchMode::GreedyHt
                && crate::deflate::is_incompressible_slice(input, start, end, MAX_WINDOW_SIZE)
            {
                Self::emit_stored_chunk(&input[start..end], is_last, writer);
                continue;
            }

            match cfg.mode {
                MatchMode::GreedyHt => {
                    let nseqs = Self::tokenize_greedy_ht(state, &input[..end], start, end, l1_mode);
                    emit_block_fast(
                        writer,
                        &input[start..end],
                        &state.seqs[..nseqs],
                        (&state.l1_freqs[..NUM_ACTIVE_LITLEN_SYMS])
                            .try_into()
                            .unwrap(),
                        (&state.l1_freqs[NUM_ACTIVE_LITLEN_SYMS
                            ..NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS])
                            .try_into()
                            .unwrap(),
                        is_last,
                        &mut state.emit,
                    );
                    continue;
                }
                MatchMode::LazyHt => {
                    let (min_len, far4_max) =
                        choose_match_min_length(&input[start..end], cfg.max_chain);
                    let nseqs = Self::tokenize_lazy_ht(
                        state,
                        &input[..end],
                        start,
                        end,
                        min_len,
                        far4_max,
                        cfg,
                    );
                    let div = if min_len == 3 && end - start >= 32_768 && nseqs > 2_048 {
                        chunk_l1_divergence(&input[start..end])
                    } else {
                        0
                    };
                    if (div > 800 || (nseqs < 12_000 && div > 200))
                        && (cfg.max_chain >= 3
                            || div > 1400
                            || chunk_has_skewed_window(&input[start..end]))
                    {
                        let (target_seqs, min_bytes, hyst) = if nseqs < 12_000 {
                            ((nseqs / 6).clamp(768, 4_096), 8_192usize, 112u64 << 4)
                        } else {
                            (4_096usize, 16_384usize, 320u64 << 4)
                        };
                        Self::emit_split_blocks(
                            state,
                            nseqs,
                            input,
                            start,
                            end,
                            is_last,
                            min_bytes,
                            target_seqs,
                            hyst,
                            writer,
                        );
                    } else {
                        emit_block_fast(
                            writer,
                            &input[start..end],
                            &state.seqs[..nseqs],
                            (&state.l1_freqs[..NUM_ACTIVE_LITLEN_SYMS])
                                .try_into()
                                .unwrap(),
                            (&state.l1_freqs[NUM_ACTIVE_LITLEN_SYMS
                                ..NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS])
                                .try_into()
                                .unwrap(),
                            is_last,
                            &mut state.emit,
                        );
                    }
                    continue;
                }
                MatchMode::LazyHc => {
                    let (min_len, far4_max) =
                        choose_match_min_length(&input[start..end], cfg.max_chain);
                    let (dom_opt, mild_skew, flat_entropy, low_peak_norm, alpha_ex) =
                        dominant_literal_stats_ex(&input[start..end]);
                    let use_ht_l6 =
                        cfg.max_chain == 7 && dom_opt.is_none() && !mild_skew && !low_peak_norm;
                    let nseqs = if min_len <= 3 && (flat_entropy || use_ht_l6) {
                        if !hc_ht_ready {
                            if state.ht4_l1.is_empty() {
                                state.ht4_l1.resize(HASH4_SIZE, [0, 0]);
                            } else {
                                state.ht4_l1.fill([0, 0]);
                            }
                            if state.ht3_u32.is_empty() {
                                state.ht3_u32.resize(HASH3_SIZE, 0);
                            } else {
                                state.ht3_u32.fill(0);
                            }
                            hc_ht_ready = true;
                        }
                        std::mem::swap(&mut state.base_w, &mut hc_ht_base_w);
                        let alpha_l6 = if flat_entropy && alpha_ex == 3 { 3 } else { 0 };
                        let ns = Self::tokenize_lazy_ht_inner(
                            state,
                            &input[..end],
                            start,
                            end,
                            min_len,
                            far4_max,
                            cfg,
                            flat_entropy,
                            alpha_l6,
                            true,
                            !flat_entropy,
                        );
                        std::mem::swap(&mut state.base_w, &mut hc_ht_base_w);
                        ns
                    } else {
                        Self::tokenize_lazy_hc_with_stats(
                            state,
                            &input[..end],
                            start,
                            end,
                            min_len,
                            far4_max,
                            cfg,
                            dom_opt,
                            mild_skew,
                        )
                    };
                    if cfg.max_chain >= 5
                        && min_len == 3
                        && end - start >= 32_768
                        && nseqs > 10_240
                        && chunk_l1_divergence(&input[start..end]) > 600
                    {
                        Self::emit_split_blocks(
                            state,
                            nseqs,
                            input,
                            start,
                            end,
                            is_last,
                            16_384,
                            4_096,
                            320 << 4,
                            writer,
                        );
                    } else {
                        emit_block_fast(
                            writer,
                            &input[start..end],
                            &state.seqs[..nseqs],
                            (&state.l1_freqs[..NUM_ACTIVE_LITLEN_SYMS])
                                .try_into()
                                .unwrap(),
                            (&state.l1_freqs[NUM_ACTIVE_LITLEN_SYMS
                                ..NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS])
                                .try_into()
                                .unwrap(),
                            is_last,
                            &mut state.emit,
                        );
                    }
                    continue;
                }
                _ => {
                    state.seqs.clear();
                    Self::tokenize_near_optimal(state, &input[..end], start, end, cfg);
                }
            }

            if end - start >= MIN_BLOCK_BYTES * 2 && state.seqs.len() > SEGMENT_TARGET_SEQS {
                let nseqs = state.seqs.len();
                Self::emit_split_blocks(
                    state,
                    nseqs,
                    input,
                    start,
                    end,
                    is_last,
                    MIN_BLOCK_BYTES,
                    SEGMENT_TARGET_SEQS,
                    1200 << 4,
                    writer,
                );
            } else {
                Self::emit_single_block(state, input, start, end, is_last, writer);
            }
        }

        writer.align_to_byte();
    }

    fn emit_stored_all(input: &[u8], writer: &mut FastBitWriter<'_>) {
        if input.is_empty() {
            writer.write_stored_block(&[], true);
            return;
        }
        Self::emit_stored_chunk(input, true, writer);
    }

    fn emit_stored_chunk(chunk: &[u8], is_last: bool, writer: &mut FastBitWriter<'_>) {
        let total = chunk.len().div_ceil(65535);
        for (idx, sub) in chunk.chunks(65535).enumerate() {
            writer.write_stored_block(sub, is_last && idx + 1 == total);
        }
    }

    #[cold]
    #[inline(never)]
    fn rebase_u32_packed13(entries: &mut [u32]) {
        for x in entries.iter_mut() {
            let p = (*x >> 13).saturating_sub(REBASE_L1_U32);
            *x = (p << 13) | (*x & 0x1FFF);
        }
    }

    #[cold]
    #[inline(never)]
    fn rebase_u64_pos_tags(entries: &mut [u64]) {
        for x in entries.iter_mut() {
            let p = ((*x >> 32) as u32).saturating_sub(REBASE_L1_U32);
            *x = (u64::from(p) << 32) | (*x & 0xFFFF_FFFF);
        }
    }

    #[cold]
    #[inline(never)]
    fn rebase_lazy_ht(ht4: &mut [u64], ht3: &mut [u32], rebase_ht3: bool, packed: bool) {
        if packed {
            for x in ht4.iter_mut() {
                let lo = *x as u32;
                let hi = (*x >> 32) as u32;
                let nlo = ((lo >> 13).saturating_sub(REBASE_L1_U32) << 13) | (lo & 0x1FFF);
                let nhi = ((hi >> 13).saturating_sub(REBASE_L1_U32) << 13) | (hi & 0x1FFF);
                *x = u64::from(nlo) | (u64::from(nhi) << 32);
            }
        } else {
            Self::rebase_u64_pos_tags(ht4);
        }
        if rebase_ht3 {
            for x in ht3.iter_mut() {
                *x = x.saturating_sub(REBASE_L1_U32);
            }
        }
    }
}

struct L1SpanCtx<'a> {
    seqs: &'a mut [MatchSeq],
    freqs: &'a mut [u32; 320],
    pos: usize,
    base_w: usize,
    next_emit: usize,
    nseqs: usize,
}

impl LibdeflateCompressor {
    fn classify_l1(block: &[u8]) -> u8 {
        if block.len() < 1024 {
            return 0;
        }
        let mut counts = [0u16; 256];
        let step = (block.len() / 1024).max(1);
        let mut n = 0usize;
        let mut adj_eq = 0usize;
        let mut i = 0usize;
        while i < block.len() && n < 1024 {
            let b = block[i];
            counts[usize::from(b)] += 1;
            if i + 1 < block.len() && block[i + 1] == b {
                adj_eq += 1;
            }
            n += 1;
            i += step;
        }
        let mut max_c = 0u16;
        let mut distinct = 0usize;
        let mut near_zero = 0usize;
        for (idx, &c) in counts.iter().enumerate() {
            distinct += usize::from(c > 0);
            if c > max_c {
                max_c = c;
            }
            if (idx as u8).wrapping_add(16) <= 32 {
                near_zero += usize::from(c);
            }
        }
        if distinct <= 24 && usize::from(max_c) * 2 >= n {
            3
        } else if usize::from(max_c) * 20 >= n * 11
            || (usize::from(max_c) * 5 >= n * 2 && adj_eq * 20 >= n * 7)
        {
            2
        } else if distinct > 96 && usize::from(max_c) * 5 >= n * 2 && near_zero * 2 >= n {
            4
        } else if distinct <= 96 && usize::from(max_c) * 10 >= n && near_zero * 2 < n {
            5
        } else {
            u8::from(usize::from(max_c) * 5 >= n * 2)
        }
    }

    #[cold]
    #[inline(never)]
    fn rebase_u32_plain(entries: &mut [u32], delta: u32) {
        for x in entries.iter_mut() {
            *x = x.saturating_sub(delta);
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn ht32_2way_insert(ht32: &mut [u32; HASH4_L1_SIZE], v4: u32, st: u32) {
        let idx = ((v4.wrapping_mul(0x1E35_A7BD) >> 17) as usize) << 1;
        let p0 = ht32[idx];
        ht32[idx] = st;
        ht32[idx + 1] = p0;
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn ht32_packed13_insert(ht32: &mut [u32; HASH4_L1_SIZE], v4: u32, st: u32) {
        let mix = v4.wrapping_mul(0x1E35_A7BD);
        let idx = ((mix >> 18) as usize) << 2;
        let [p0, p1, p2, _]: [u32; 4] = ht32[idx..idx + 4].try_into().unwrap();
        ht32[idx..idx + 4].copy_from_slice(&[(st << 13) | (mix & 0x1FFF), p0, p1, p2]);
    }

    #[inline(never)]
    fn tokenize_greedy_ht(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        mode: u8,
    ) -> usize {
        let mut base_w = state.base_w;
        let ht32: &mut [u32; HASH4_L1_SIZE] =
            (&mut state.ht3_u32[..HASH4_L1_SIZE]).try_into().unwrap();
        let max_seqs = (end - start) / 4 + 2;
        if state.seqs.len() < max_seqs {
            state.seqs.resize(max_seqs, MatchSeq::tail(0));
        }
        state.l1_freqs.fill(0);
        let w = &win[..end];
        let limit = w.len().saturating_sub(8);
        let fast_limit = w.len().saturating_sub(MAX_MATCH + 8);
        let mut ctx = L1SpanCtx {
            seqs: &mut state.seqs[..max_seqs],
            freqs: &mut state.l1_freqs,
            pos: start,
            base_w,
            next_emit: start,
            nseqs: 0,
        };

        while ctx.pos < fast_limit && ctx.nseqs < ctx.seqs.len() {
            if mode == 2 {
                while ctx.pos - ctx.base_w >= REBASE_STEP_L1 {
                    Self::rebase_u32_packed13(ht32);
                    ctx.base_w += REBASE_STEP_L1;
                }
                let fast_end = fast_limit.min(ctx.base_w + REBASE_STEP_L1);
                Self::tokenize_greedy_ht_span_m2(w, ht32, &mut ctx, fast_end);
            } else {
                while ctx.pos - ctx.base_w >= 0x4000_0000 {
                    Self::rebase_u32_plain(ht32, 0x4000_0000);
                    ctx.base_w += 0x4000_0000;
                }
                let fast_end = fast_limit.min(ctx.base_w + 0x4000_0000);
                match mode {
                    0 => Self::tokenize_greedy_ht_span_m0(w, ht32, &mut ctx, fast_end),
                    1 => Self::tokenize_greedy_ht_span_m1(w, ht32, &mut ctx, fast_end),
                    3 => Self::tokenize_greedy_ht_span_m3(w, ht32, &mut ctx, fast_end),
                    5 => Self::tokenize_greedy_ht_span_m5(w, ht32, &mut ctx, fast_end),
                    _ => Self::tokenize_greedy_ht_span_m4(w, ht32, &mut ctx, fast_end),
                }
            }
        }
        base_w = ctx.base_w;
        let mut next_emit = ctx.next_emit;
        let mut nseqs = ctx.nseqs;
        if ctx.pos < limit {
            let tail_mode = match mode {
                0 | 3 => 0,
                1 | 4 | 5 => 1,
                _ => 2,
            };
            (base_w, next_emit, nseqs) = Self::tokenize_greedy_ht_tail(
                w, ht32, ctx.seqs, ctx.freqs, ctx.pos, limit, base_w, next_emit, nseqs, tail_mode,
            );
        }
        let litrun = end - next_emit;
        if litrun == 1 {
            state.l1_freqs[usize::from(w[next_emit])] += 1;
        } else if litrun > 1 {
            tally_literals(
                (&mut state.l1_freqs[..NUM_ACTIVE_LITLEN_SYMS])
                    .try_into()
                    .unwrap(),
                &w[next_emit..end],
            );
        }
        if (litrun > 0 || nseqs == 0) && nseqs < max_seqs {
            state.seqs[nseqs] = MatchSeq::tail(litrun as u32);
            nseqs += 1;
        }
        state.base_w = base_w;
        nseqs
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m0(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        let w_tail = w.len() - (MAX_MATCH + 8);
        let loop_end = fast_end.min(w_tail);
        let w_safe = &w[..loop_end + MAX_MATCH + 4];
        let mut pos = ctx.pos;
        let mut next_emit = ctx.next_emit;
        let mut nseqs = ctx.nseqs;
        let seqs = &mut *ctx.seqs;
        let freqs = &mut *ctx.freqs;
        let stored_bias = (MAX_WINDOW_SIZE.wrapping_sub(ctx.base_w)) as u32;
        while pos < loop_end {
            let pw: &[u8; MAX_MATCH + 4] = w_safe[pos..pos + MAX_MATCH + 4].try_into().unwrap();
            let val4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
            let stored = (pos as u32).wrapping_add(stored_bias);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let h = (val4.wrapping_mul(0x1E35_A7BD) >> 16) as usize;
            let s0 = ht32[h];
            ht32[h] = stored;
            let d0 = stored.wrapping_sub(s0);
            if d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d0 as usize) <= pos {
                let cand0 = pos - (d0 as usize);
                let cw: &[u8; MAX_MATCH + 4] =
                    w_safe[cand0..cand0 + MAX_MATCH + 4].try_into().unwrap();
                if u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4 {
                    best_len = extend_match_fast4_slim(pw, cw);
                    best_dist = d0 as usize;
                }
            }
            if best_len >= 4 {
                record_match_seq(
                    w_safe, pos, next_emit, best_len, best_dist, seqs, &mut nseqs, freqs, 32,
                );
                if best_dist > 1 {
                    if best_len <= 7 {
                        let vp = u32::from_le_bytes(pw[1..5].try_into().unwrap());
                        let sp = ((pos + 1) as u32).wrapping_add(stored_bias);
                        ht32[(vp.wrapping_mul(0x1E35_A7BD) >> 16) as usize] = sp;
                    }
                    if best_len == 5 || best_len == 6 {
                        let vp2 = u32::from_le_bytes(pw[2..6].try_into().unwrap());
                        let sp2 = ((pos + 2) as u32).wrapping_add(stored_bias);
                        ht32[(vp2.wrapping_mul(0x1E35_A7BD) >> 16) as usize] = sp2;
                    }
                }
                if best_len > 4 {
                    let vt = u32::from_le_bytes(pw[best_len - 1..best_len + 3].try_into().unwrap());
                    let st = ((pos + best_len - 1) as u32).wrapping_add(stored_bias);
                    ht32[(vt.wrapping_mul(0x1E35_A7BD) >> 16) as usize] = st;
                }
                pos += best_len;
                next_emit = pos;
                continue;
            }
            let gap = pos - next_emit;
            let step = if gap >= 80 {
                (1 + ((gap - 72) >> 4)).min(3)
            } else {
                1
            };
            pos += step;
        }
        ctx.pos = pos;
        ctx.next_emit = next_emit;
        ctx.nseqs = nseqs;
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m5(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        Self::tokenize_greedy_ht_span_2way_const::<8, 14, 96, 0>(w, ht32, ctx, fast_end);
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m1(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        Self::tokenize_greedy_ht_span_2way_const::<4, 16, 128, 8>(w, ht32, ctx, fast_end);
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m4(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        Self::tokenize_greedy_ht_span_2way_const::<6, 6, 56, 0>(w, ht32, ctx, fast_end);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn tokenize_greedy_ht_span_2way_const<
        const D1_CAP: usize,
        const INS1_CAP: usize,
        const GAP_THR: usize,
        const INS2_CAP: usize,
    >(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        let w_tail = w.len() - (MAX_MATCH + 8);
        let loop_end = fast_end.min(w_tail);
        let w_safe = &w[..loop_end + MAX_MATCH + 4];
        let mut pos = ctx.pos;
        let mut next_emit = ctx.next_emit;
        let mut nseqs = ctx.nseqs;
        let seqs = &mut *ctx.seqs;
        let freqs = &mut *ctx.freqs;
        let stored_bias = (MAX_WINDOW_SIZE.wrapping_sub(ctx.base_w)) as u32;
        let gap_sub = GAP_THR - 8;
        while pos < loop_end {
            let pw: &[u8; MAX_MATCH + 4] = w_safe[pos..pos + MAX_MATCH + 4].try_into().unwrap();
            let val4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
            let stored = (pos as u32).wrapping_add(stored_bias);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let idx = ((val4.wrapping_mul(0x1E35_A7BD) >> 17) as usize) << 1;
            let s0 = ht32[idx];
            let s1 = ht32[idx + 1];
            ht32[idx] = stored;
            ht32[idx + 1] = s0;
            let d0 = stored.wrapping_sub(s0);
            if d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d0 as usize) <= pos {
                let cand0 = pos - (d0 as usize);
                let cw: &[u8; MAX_MATCH + 4] =
                    w_safe[cand0..cand0 + MAX_MATCH + 4].try_into().unwrap();
                if u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4 {
                    best_len = extend_match_fast4_slim(pw, cw);
                    best_dist = d0 as usize;
                }
            }
            if best_len < D1_CAP {
                let d1 = stored.wrapping_sub(s1);
                if d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d1 as usize) <= pos {
                    let cand1 = pos - (d1 as usize);
                    let cw: &[u8; MAX_MATCH + 4] =
                        w_safe[cand1..cand1 + MAX_MATCH + 4].try_into().unwrap();
                    if (best_len == 0 || cw[best_len] == pw[best_len])
                        && u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4
                    {
                        let l1 = extend_match_fast4_slim(pw, cw);
                        if l1 > best_len {
                            best_len = l1;
                            best_dist = d1 as usize;
                        }
                    }
                }
            }
            if best_len >= 4 {
                record_match_seq(
                    w_safe, pos, next_emit, best_len, best_dist, seqs, &mut nseqs, freqs, 32,
                );
                if best_len <= INS1_CAP {
                    let vp = u32::from_le_bytes(pw[1..5].try_into().unwrap());
                    let sp = ((pos + 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vp, sp);
                }
                if INS2_CAP >= 5 && best_len >= 5 && best_len <= INS2_CAP {
                    let vp2 = u32::from_le_bytes(pw[2..6].try_into().unwrap());
                    let sp2 = ((pos + 2) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vp2, sp2);
                }
                if best_len > 4 {
                    let vt = u32::from_le_bytes(pw[best_len - 1..best_len + 3].try_into().unwrap());
                    let st = ((pos + best_len - 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vt, st);
                }
                pos += best_len;
                next_emit = pos;
                continue;
            }
            let gap = pos - next_emit;
            let step = if gap >= GAP_THR {
                (1 + ((gap - gap_sub) >> 4)).min(4)
            } else {
                1
            };
            pos += step;
        }
        ctx.pos = pos;
        ctx.next_emit = next_emit;
        ctx.nseqs = nseqs;
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m2(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        Self::tokenize_greedy_ht_span_packed::<10, false, 12, 0, 128, true>(w, ht32, ctx, fast_end);
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn tokenize_greedy_ht_span_packed<
        const CAP: usize,
        const CHECK_S3: bool,
        const INS1_CAP: usize,
        const INS2_CAP: usize,
        const GAP_THR: usize,
        const RLE_TAIL: bool,
    >(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        let w_tail = w.len() - (MAX_MATCH + 8);
        let loop_end = fast_end.min(w_tail);
        let w_safe = &w[..loop_end + MAX_MATCH + 4];
        let mut pos = ctx.pos;
        let mut next_emit = ctx.next_emit;
        let stored_bias = (MAX_WINDOW_SIZE.wrapping_sub(ctx.base_w)) as u32;
        let gap_sub = GAP_THR - 8;
        while pos < loop_end {
            let pw = &w_safe[pos..];
            let val4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
            let stored = (pos as u32).wrapping_add(stored_bias);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let mix = val4.wrapping_mul(0x1E35_A7BD);
            let idx = ((mix >> 18) as usize) << 2;
            let tag = mix & 0x1FFF;
            let cur_entry = (stored << 13) | tag;
            let [s0, s1, s2, s3]: [u32; 4] = ht32[idx..idx + 4].try_into().unwrap();
            ht32[idx..idx + 4].copy_from_slice(&[cur_entry, s0, s1, s2]);
            let d0 = stored.wrapping_sub(s0 >> 13);
            if (s0 & 0x1FFF) == tag
                && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                && (d0 as usize) <= pos
            {
                let cand0 = pos - (d0 as usize);
                let cw = &w_safe[cand0..];
                if u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4 {
                    best_len = extend_match_fast4_slim(pw, cw);
                    best_dist = d0 as usize;
                }
            }
            if best_len < CAP {
                let cands_3 = [s1, s2, s3];
                let cands = if CHECK_S3 {
                    &cands_3[..]
                } else {
                    &cands_3[..2]
                };
                for &s_cand in cands {
                    let dc = stored.wrapping_sub(s_cand >> 13);
                    if (s_cand & 0x1FFF) == tag
                        && dc.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (dc as usize) <= pos
                    {
                        let cand_c = pos - (dc as usize);
                        let cw = &w_safe[cand_c..];
                        if (best_len == 0 || cw[best_len] == pw[best_len])
                            && u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4
                        {
                            let lc = extend_match_fast4_slim(pw, cw);
                            let d_u = dc as usize;
                            let min_req = if best_dist == 0 {
                                0
                            } else {
                                best_len + usize::from(d_u > 4096 && best_dist <= 512)
                            };
                            if lc > min_req {
                                best_len = lc;
                                best_dist = d_u;
                                if best_len >= CAP {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if best_len >= 4 {
                record_match_seq(
                    w_safe,
                    pos,
                    next_emit,
                    best_len,
                    best_dist,
                    ctx.seqs,
                    &mut ctx.nseqs,
                    ctx.freqs,
                    32,
                );
                if (best_dist > 1 || (RLE_TAIL && best_len <= 6)) && best_len <= INS1_CAP {
                    let vp = u32::from_le_bytes(pw[1..5].try_into().unwrap());
                    let sp = ((pos + 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_packed13_insert(ht32, vp, sp);
                }
                if INS2_CAP >= 5 && best_dist > 1 && best_len >= 5 && best_len <= INS2_CAP {
                    let vp2 = u32::from_le_bytes(pw[2..6].try_into().unwrap());
                    let sp2 = ((pos + 2) as u32).wrapping_add(stored_bias);
                    Self::ht32_packed13_insert(ht32, vp2, sp2);
                }
                if best_len > 4 || RLE_TAIL {
                    let vt = u32::from_le_bytes(pw[best_len - 1..best_len + 3].try_into().unwrap());
                    let st = ((pos + best_len - 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_packed13_insert(ht32, vt, st);
                }
                pos += best_len;
                next_emit = pos;
                continue;
            }
            let gap = pos - next_emit;
            let step = if gap >= GAP_THR {
                (1 + ((gap - gap_sub) >> 4)).min(4)
            } else {
                1
            };
            pos += step;
        }
        ctx.pos = pos;
        ctx.next_emit = next_emit;
    }

    #[inline(never)]
    fn tokenize_greedy_ht_span_m3(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        ctx: &mut L1SpanCtx<'_>,
        fast_end: usize,
    ) {
        let w_tail = w.len() - (MAX_MATCH + 8);
        let loop_end = fast_end.min(w_tail);
        let w_safe = &w[..loop_end + MAX_MATCH + 4];
        let mut pos = ctx.pos;
        let mut next_emit = ctx.next_emit;
        let stored_bias = (MAX_WINDOW_SIZE.wrapping_sub(ctx.base_w)) as u32;
        while pos < loop_end {
            let pw = &w_safe[pos..];
            let val4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
            let stored = (pos as u32).wrapping_add(stored_bias);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let idx = ((val4.wrapping_mul(0x1E35_A7BD) >> 17) as usize) << 1;
            let s0 = ht32[idx];
            let s1 = ht32[idx + 1];
            ht32[idx] = stored;
            ht32[idx + 1] = s0;
            let d0 = stored.wrapping_sub(s0);
            if d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d0 as usize) <= pos {
                let cand0 = pos - (d0 as usize);
                let cw = &w_safe[cand0..];
                if u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4 {
                    best_len = extend_match_fast4_slices(pw, cw);
                    best_dist = d0 as usize;
                }
            }
            if best_len < 12 {
                let d1 = stored.wrapping_sub(s1);
                if d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d1 as usize) <= pos {
                    let cand1 = pos - (d1 as usize);
                    let cw = &w_safe[cand1..];
                    if (best_len == 0 || cw[best_len] == pw[best_len])
                        && u32::from_le_bytes(cw[..4].try_into().unwrap()) == val4
                    {
                        let l1 = extend_match_fast4_slices(pw, cw);
                        let d_u = d1 as usize;
                        let min_req = if best_dist == 0 {
                            0
                        } else {
                            best_len
                                + usize::from(d_u > 2048 && best_dist <= 256)
                                + usize::from(d_u > 8192 && best_dist <= 512)
                        };
                        if l1 > min_req {
                            best_len = l1;
                            best_dist = d_u;
                        }
                    }
                }
            }
            if best_len >= 4 {
                record_match_seq(
                    w_safe,
                    pos,
                    next_emit,
                    best_len,
                    best_dist,
                    ctx.seqs,
                    &mut ctx.nseqs,
                    ctx.freqs,
                    32,
                );
                if best_dist > 1 {
                    let vp = u32::from_le_bytes(pw[1..5].try_into().unwrap());
                    let sp = ((pos + 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vp, sp);
                    let vp2 = u32::from_le_bytes(pw[2..6].try_into().unwrap());
                    let sp2 = ((pos + 2) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vp2, sp2);
                    if best_len >= 5 {
                        let vp3 = u32::from_le_bytes(pw[3..7].try_into().unwrap());
                        let sp3 = ((pos + 3) as u32).wrapping_add(stored_bias);
                        Self::ht32_2way_insert(ht32, vp3, sp3);
                        let vt =
                            u32::from_le_bytes(pw[best_len - 1..best_len + 3].try_into().unwrap());
                        let st = ((pos + best_len - 1) as u32).wrapping_add(stored_bias);
                        Self::ht32_2way_insert(ht32, vt, st);
                    }
                } else {
                    let vt = u32::from_le_bytes(pw[best_len - 1..best_len + 3].try_into().unwrap());
                    let st = ((pos + best_len - 1) as u32).wrapping_add(stored_bias);
                    Self::ht32_2way_insert(ht32, vt, st);
                }
                pos += best_len;
                next_emit = pos;
                continue;
            }
            let gap = pos - next_emit;
            let step = if gap >= 96 {
                (1 + ((gap - 88) >> 4)).min(4)
            } else {
                1
            };
            pos += step;
        }
        ctx.pos = pos;
        ctx.next_emit = next_emit;
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_greedy_ht_tail(
        w: &[u8],
        ht32: &mut [u32; HASH4_L1_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32; 320],
        mut pos: usize,
        limit: usize,
        mut base_w: usize,
        mut next_emit: usize,
        mut nseqs: usize,
        mode: u8,
    ) -> (usize, usize, usize) {
        while pos < limit && nseqs < seqs.len() {
            if mode < 2 {
                while pos - base_w >= 0x4000_0000 {
                    Self::rebase_u32_plain(ht32, 0x4000_0000);
                    base_w += 0x4000_0000;
                }
            } else {
                while pos - base_w >= REBASE_STEP_L1 {
                    Self::rebase_u32_packed13(ht32);
                    base_w += REBASE_STEP_L1;
                }
            }
            let span_end = if mode < 2 {
                limit.min(base_w + 0x4000_0000)
            } else {
                limit.min(base_w + REBASE_STEP_L1)
            };
            let stored = ((pos - base_w) + MAX_WINDOW_SIZE) as u32;
            let cur8 = &w[pos..pos + 8];
            let val4 = u32::from_le_bytes(cur8[..4].try_into().unwrap());
            let max_l = (w.len() - pos).min(MAX_MATCH);
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            if mode == 0 {
                let h = (val4.wrapping_mul(0x1E35_A7BD) >> 16) as usize;
                let s0 = ht32[h];
                ht32[h] = stored;
                let d0 = stored.wrapping_sub(s0);
                if d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d0 as usize) <= pos {
                    let cand0 = pos - (d0 as usize);
                    if u32::from_le_bytes(w[cand0..cand0 + 4].try_into().unwrap()) == val4 {
                        best_len = extend_match_fast4(w, pos, cand0, max_l);
                        best_dist = d0 as usize;
                    }
                }
            } else if mode == 1 {
                let idx = ((val4.wrapping_mul(0x1E35_A7BD) >> 17) as usize) << 1;
                let s0 = ht32[idx];
                let s1 = ht32[idx + 1];
                ht32[idx] = stored;
                ht32[idx + 1] = s0;
                let d0 = stored.wrapping_sub(s0);
                if d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d0 as usize) <= pos {
                    let cand0 = pos - (d0 as usize);
                    if u32::from_le_bytes(w[cand0..cand0 + 4].try_into().unwrap()) == val4 {
                        best_len = extend_match_fast4(w, pos, cand0, max_l);
                        best_dist = d0 as usize;
                    }
                }
                if best_len < 6 {
                    let d1 = stored.wrapping_sub(s1);
                    if d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1) && (d1 as usize) <= pos {
                        let cand1 = pos - (d1 as usize);
                        if u32::from_le_bytes(w[cand1..cand1 + 4].try_into().unwrap()) == val4 {
                            let l1 = extend_match_fast4(w, pos, cand1, max_l);
                            if l1 > best_len {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                }
            } else {
                let mix = val4.wrapping_mul(0x1E35_A7BD);
                let idx = ((mix >> 18) as usize) << 2;
                let tag = mix & 0x1FFF;
                let cur_entry = (stored << 13) | tag;
                let [s0, s1, s2, s3]: [u32; 4] = ht32[idx..idx + 4].try_into().unwrap();
                ht32[idx..idx + 4].copy_from_slice(&[cur_entry, s0, s1, s2]);
                for (k, sx) in [s0, s1, s2, s3].into_iter().enumerate() {
                    if k > 0 && best_len >= 8 {
                        break;
                    }
                    let d = stored.wrapping_sub(sx >> 13);
                    if (sx & 0x1FFF) == tag
                        && d.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (d as usize) <= pos
                    {
                        let cand = pos - (d as usize);
                        if u32::from_le_bytes(w[cand..cand + 4].try_into().unwrap()) == val4 {
                            let lc = extend_match_fast4(w, pos, cand, max_l);
                            if lc > best_len {
                                best_len = lc;
                                best_dist = d as usize;
                            }
                        }
                    }
                }
            }
            if best_len >= 4 {
                record_match_seq(
                    w, pos, next_emit, best_len, best_dist, seqs, &mut nseqs, freqs, 2,
                );
                if best_len <= 5 && pos + 1 < span_end {
                    let p1 = pos + 1;
                    let v1 = u32::from_le_bytes(w[p1..p1 + 4].try_into().unwrap());
                    let sp1 = ((p1 - base_w) + MAX_WINDOW_SIZE) as u32;
                    if mode == 0 {
                        ht32[(v1.wrapping_mul(0x1E35_A7BD) >> 16) as usize] = sp1;
                    } else if mode == 1 {
                        Self::ht32_2way_insert(ht32, v1, sp1);
                    } else {
                        Self::ht32_packed13_insert(ht32, v1, sp1);
                    }
                } else if best_len > 5 && pos + best_len < span_end {
                    let tp = pos + best_len - 1;
                    let vt = u32::from_le_bytes(w[tp..tp + 4].try_into().unwrap());
                    let st = ((tp - base_w) + MAX_WINDOW_SIZE) as u32;
                    if mode == 0 {
                        ht32[(vt.wrapping_mul(0x1E35_A7BD) >> 16) as usize] = st;
                    } else if mode == 1 {
                        Self::ht32_2way_insert(ht32, vt, st);
                    } else {
                        Self::ht32_packed13_insert(ht32, vt, st);
                    }
                }
                pos += best_len;
                next_emit = pos;
                continue;
            }
            let gap = pos - next_emit;
            let step = if mode == 0 {
                if gap >= 60 {
                    (1 + ((gap - 52) >> 4)).min(4)
                } else {
                    1
                }
            } else if gap >= 32 {
                1 + ((gap - 24) >> 4).min(5)
            } else {
                1
            };
            pos += step;
        }
        (base_w, next_emit, nseqs)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn ht4_packed13_insert(ht4: &mut [[u64; 2]; HASH4_SIZE], v4: u32, st_p: u32) {
        let mix = v4.wrapping_mul(0x1E35_A7BD);
        let h = (mix >> (32 - HASH4_BITS)) as usize;
        let cur32 = (st_p << 13) | (mix & 0x1FFF);
        let [o0, o1] = ht4[h];
        ht4[h] = [u64::from(cur32) | (o0 << 32), (o0 >> 32) | (o1 << 32)];
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn ht4_2way_insert(ht4: &mut [[u64; 2]; HASH4_SIZE], v4: u32, st_p: u32) {
        let h = hash4_u32(v4);
        ht4[h] = [(u64::from(st_p) << 32) | u64::from(v4), ht4[h][0]];
    }

    #[inline(never)]
    fn tokenize_lazy_ht(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        far4_max: usize,
        cfg: FastLevelCfg,
    ) -> usize {
        let allow_len3 = min_len <= 3;
        let (dom_opt, mild_skew, flat_entropy, low_peak_norm, alpha_mode) =
            dominant_literal_stats_ex(&win[start..end]);
        if dom_opt.is_some() || mild_skew {
            Self::tokenize_lazy_ht_inner(
                state,
                win,
                start,
                end,
                min_len,
                MAX_WINDOW_SIZE,
                cfg,
                false,
                0,
                allow_len3,
                true,
            )
        } else {
            Self::tokenize_lazy_ht_inner(
                state,
                win,
                start,
                end,
                min_len,
                far4_max,
                cfg,
                flat_entropy || (cfg.max_chain >= 3 && low_peak_norm),
                alpha_mode,
                allow_len3,
                false,
            )
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_ht_2way(
        w: &[u8],
        ht4: &mut [[u64; 2]; HASH4_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32; 320],
        bounds: [usize; 4], // [fast_end, span_end, hash_limit, base_w]
        mut pos: usize,
        mut next_emit: usize,
        mut nseqs: usize,
        mut misses: u32,
    ) -> (usize, usize, usize, usize, usize, u32) {
        let [fast_end, span_end, hash_limit, base_w] = bounds;
        let w = &w[..fast_end + MAX_MATCH + 4];
        let ins_lim = hash_limit.min(w.len() - 4);
        let stored_bias = MAX_WINDOW_SIZE.wrapping_sub(base_w) as u32;

        while pos < fast_end {
            let stored = (pos as u32).wrapping_add(stored_bias);
            let cur_w = &w[pos..pos + MAX_MATCH];
            let val4 = u32::from_le_bytes(cur_w[..4].try_into().unwrap());
            let is_rle4 = val4 == val4.rotate_right(8);
            let rle_cont = is_rle4 && pos > 0 && w[pos - 1] == val4 as u8;
            let mut best_len = 3usize;
            let mut best_dist = 0usize;
            if rle_cont {
                let rle_len = extend_rle_fwd(w, pos, val4 as u8, MAX_MATCH);
                if rle_len > best_len {
                    best_len = rle_len;
                    best_dist = 1;
                }
            } else {
                let mix = val4.wrapping_mul(0x1E35_A7BD);
                let h4 = (mix >> (32 - HASH4_BITS)) as usize;
                let tag = mix & 0x1FFF;
                let cur32 = (stored << 13) | tag;
                let [w01, w23] = ht4[h4];
                ht4[h4] = [u64::from(cur32) | (w01 << 32), (w01 >> 32) | (w23 << 32)];

                let s0 = w01 as u32;
                let d0 = stored.wrapping_sub(s0 >> 13);
                if (s0 & 0x1FFF) == tag
                    && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                    && (d0 as usize) <= pos
                {
                    let cand0 = pos - (d0 as usize);
                    let cand0_w = &w[cand0..cand0 + MAX_MATCH];
                    if u32::from_le_bytes(cand0_w[..4].try_into().unwrap()) == val4 {
                        let l0 = extend_match_fast4_slim(cur_w, cand0_w);
                        if l0 > best_len {
                            best_len = l0;
                            best_dist = d0 as usize;
                        }
                    }
                }
                if best_len < 9 {
                    let s1 = (w01 >> 32) as u32;
                    let d1 = stored.wrapping_sub(s1 >> 13);
                    if (s1 & 0x1FFF) == tag
                        && d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (d1 as usize) <= pos
                    {
                        let cand1 = pos - (d1 as usize);
                        let cand1_w = &w[cand1..cand1 + MAX_MATCH];
                        if (best_len < 4 || cand1_w[best_len] == cur_w[best_len])
                            && u32::from_le_bytes(cand1_w[..4].try_into().unwrap()) == val4
                        {
                            let l1 = extend_match_fast4_slim(cur_w, cand1_w);
                            if l1 > best_len {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                    if best_len < 9 {
                        for s_cand in [w23 as u32, (w23 >> 32) as u32] {
                            let dc = stored.wrapping_sub(s_cand >> 13);
                            if (s_cand & 0x1FFF) == tag
                                && dc.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                                && (dc as usize) <= pos
                            {
                                let cand = pos - (dc as usize);
                                let cand_w = &w[cand..cand + MAX_MATCH];
                                if (best_len < 4 || cand_w[best_len] == cur_w[best_len])
                                    && u32::from_le_bytes(cand_w[..4].try_into().unwrap()) == val4
                                {
                                    let lc = extend_match_fast4_slim(cur_w, cand_w);
                                    if lc > best_len {
                                        best_len = lc;
                                        best_dist = dc as usize;
                                        if best_len >= 9 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if best_dist == 0 {
                misses += 1;
                let step = if misses >= 4 {
                    (1 + ((misses - 4) >> 2) as usize).min(6)
                } else {
                    1
                };
                pos += step.min(span_end - pos);
                continue;
            }
            misses = 0;
            let emit_mlen = best_len.min(MAX_MATCH);
            let next_pos = pos + emit_mlen;
            record_match_seq(
                w, pos, next_emit, emit_mlen, best_dist, seqs, &mut nseqs, freqs, 16,
            );
            if best_dist > 1 || emit_mlen <= 6 {
                let ins_end = (pos + emit_mlen.min(6)).min(ins_lim);
                let mut prev_v4 = val4;
                for idx_p in (pos + 1)..ins_end {
                    let v4 = u32::from_le_bytes(w[idx_p..idx_p + 4].try_into().unwrap());
                    if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                        continue;
                    }
                    prev_v4 = v4;
                    Self::ht4_packed13_insert(ht4, v4, (idx_p as u32).wrapping_add(stored_bias));
                }
                if emit_mlen > 6 && next_pos >= 2 {
                    let p_extra = (next_pos - 2).min(ins_lim.saturating_sub(1));
                    if p_extra >= ins_end {
                        let v4 = u32::from_le_bytes(w[p_extra..p_extra + 4].try_into().unwrap());
                        if v4 != v4.rotate_right(8) {
                            Self::ht4_packed13_insert(
                                ht4,
                                v4,
                                (p_extra as u32).wrapping_add(stored_bias),
                            );
                        }
                    }
                }
            } else if next_pos > pos + 2 {
                let p_last = (next_pos - 2).min(ins_lim.saturating_sub(1));
                if p_last > pos {
                    let v4 = u32::from_le_bytes(w[p_last..p_last + 4].try_into().unwrap());
                    if v4 != v4.rotate_right(8) {
                        Self::ht4_packed13_insert(
                            ht4,
                            v4,
                            (p_last as u32).wrapping_add(stored_bias),
                        );
                    }
                }
            }
            pos = next_pos;
            next_emit = pos;
        }
        (pos, next_emit, nseqs, 0, 0, misses)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_ht_span_deep(
        w: &[u8],
        ht4: &mut [[u64; 2]; HASH4_SIZE],
        ht3: &mut [u32; HASH3_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32; 320],
        mut pos: usize,
        fast_end: usize,
        span_end: usize,
        hash_limit: usize,
        base_w: usize,
        min_len: usize,
        cfg: FastLevelCfg,
        allow_len3: bool,
        mut next_emit: usize,
        mut nseqs: usize,
        mut prev_len: usize,
        mut prev_dist: usize,
        mut misses: u32,
    ) -> (usize, usize, usize, usize, usize, u32) {
        let eff_nice = cfg.nice_len.max(40);
        let (s1_cap, s2_cap, eff_insert) = if cfg.max_chain <= 2 {
            (10, 8, 7)
        } else if allow_len3 {
            if cfg.max_chain == 4 {
                (12, 12, 9)
            } else {
                (14, 16, 11)
            }
        } else {
            (10, 10, 7)
        };
        let eff_lazy = if cfg.max_chain <= 2 {
            6
        } else if allow_len3 {
            7
        } else {
            8
        };
        let miss_thr = if allow_len3 && cfg.max_chain >= 3 {
            3
        } else if cfg.max_chain <= 2 {
            5
        } else {
            4
        };
        let ht3_miss_lim = if allow_len3 {
            if cfg.max_chain <= 2 { 7 } else { 8 }
        } else {
            0
        };
        let ht3_ins_lim = if allow_len3 {
            if cfg.max_chain <= 2 { 2 } else { 3 }
        } else {
            0
        };
        let miss_shift = if allow_len3 { 2u32 } else { 3u32 };

        let w = &w[..fast_end + MAX_MATCH + 4];
        let stored_bias = MAX_WINDOW_SIZE.wrapping_sub(base_w) as u32;

        while pos < fast_end {
            let have_prev = prev_len >= min_len;
            let min_req = if have_prev { prev_len } else { min_len };
            let stored = (pos as u32).wrapping_add(stored_bias);
            let cur_w = &w[pos..pos + MAX_MATCH];
            let val4 = u32::from_le_bytes(cur_w[..4].try_into().unwrap());
            let is_rle4 = val4 == val4.rotate_right(8);
            let rle_cont = is_rle4 && pos > 0 && w[pos - 1] == val4 as u8;
            let mut best_len = min_req - 1;
            let mut best_dist = 0usize;
            if rle_cont {
                let rle_len = extend_rle_fwd(w, pos, val4 as u8, MAX_MATCH);
                if rle_len > best_len {
                    best_len = rle_len;
                    best_dist = 1;
                }
            }
            let want_ht3 = !have_prev && misses < ht3_miss_lim && !rle_cont;
            let c3_raw = if want_ht3 {
                let h3 = hash3_u24(val4 & 0x00FF_FFFF);
                let c3 = ht3[h3];
                ht3[h3] = stored;
                c3
            } else {
                0
            };
            let mix = val4.wrapping_mul(0x1E35_A7BD);
            let h4 = (mix >> (32 - HASH4_BITS)) as usize;
            let tag = mix & 0x1FFF;
            let cur32 = (stored << 13) | tag;
            let [w01, w23] = ht4[h4];
            if !rle_cont {
                ht4[h4] = [u64::from(cur32) | (w01 << 32), (w01 >> 32) | (w23 << 32)];
            }
            if best_len < eff_nice {
                let s0 = w01 as u32;
                let d0 = stored.wrapping_sub(s0 >> 13);
                if (s0 & 0x1FFF) == tag
                    && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                    && (d0 as usize) <= pos
                {
                    let cand0 = pos - (d0 as usize);
                    let cand0_w = &w[cand0..cand0 + MAX_MATCH];
                    if (best_len < 4 || cand0_w[best_len] == cur_w[best_len])
                        && u32::from_le_bytes(cand0_w[..4].try_into().unwrap()) == val4
                    {
                        let l0 = extend_match_fast4_slim(cur_w, cand0_w);
                        if l0 > best_len {
                            best_len = l0;
                            best_dist = d0 as usize;
                        }
                    }
                }
                if best_len < s1_cap {
                    let s1 = (w01 >> 32) as u32;
                    let d1 = stored.wrapping_sub(s1 >> 13);
                    if (s1 & 0x1FFF) == tag
                        && d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (d1 as usize) <= pos
                    {
                        let cand1 = pos - (d1 as usize);
                        let cand1_w = &w[cand1..cand1 + MAX_MATCH];
                        if (best_len < 4 || cand1_w[best_len] == cur_w[best_len])
                            && u32::from_le_bytes(cand1_w[..4].try_into().unwrap()) == val4
                        {
                            let l1 = extend_match_fast4_slim(cur_w, cand1_w);
                            let min_gain = usize::from(best_dist == 1 && (d1 as usize) > 64);
                            if l1 > best_len + min_gain {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                    if best_len < s2_cap {
                        for s_cand in [w23 as u32, (w23 >> 32) as u32] {
                            let dc = stored.wrapping_sub(s_cand >> 13);
                            if (s_cand & 0x1FFF) == tag
                                && dc.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                                && (dc as usize) <= pos
                            {
                                let cand = pos - (dc as usize);
                                let cand_w = &w[cand..cand + MAX_MATCH];
                                if (best_len < 4 || cand_w[best_len] == cur_w[best_len])
                                    && u32::from_le_bytes(cand_w[..4].try_into().unwrap()) == val4
                                {
                                    let lc = extend_match_fast4_slim(cur_w, cand_w);
                                    let min_gain =
                                        usize::from(best_dist == 1 && (dc as usize) > 64);
                                    if lc > best_len + min_gain {
                                        best_len = lc;
                                        best_dist = dc as usize;
                                        if best_len >= s2_cap {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if want_ht3 && best_len < 3 {
                let d3 = stored.wrapping_sub(c3_raw);
                if d3.wrapping_sub(1) < 4095 {
                    let d3u = d3 as usize;
                    if d3u <= pos
                        && (u32::from_le_bytes(w[pos - d3u..pos - d3u + 4].try_into().unwrap())
                            ^ val4)
                            .trailing_zeros()
                            >= 24
                    {
                        best_len = 3;
                        best_dist = d3u;
                    }
                }
            }
            let mlen = if best_dist == 0 {
                0
            } else {
                best_len.min(MAX_MATCH)
            };
            let mut emit_mlen = 0usize;
            let mut emit_pos = 0usize;
            let mut emit_dist = 0usize;
            let mut next_pos = 0usize;
            if have_prev && !Self::lazy_win_better(mlen, min_len, best_dist, prev_len, prev_dist) {
                emit_mlen = prev_len;
                emit_pos = pos - 1;
                emit_dist = prev_dist;
                next_pos = pos + emit_mlen - 1;
            }
            if emit_mlen == 0 {
                if mlen >= 4 && mlen < eff_lazy {
                    prev_len = mlen;
                    prev_dist = best_dist;
                    pos += 1;
                    continue;
                }
                if mlen >= min_len {
                    emit_mlen = mlen;
                    emit_pos = pos;
                    emit_dist = best_dist;
                    next_pos = pos + emit_mlen;
                } else {
                    prev_len = 0;
                    misses += 1;
                    let step = if misses >= miss_thr {
                        (1 + ((misses - miss_thr) >> miss_shift) as usize).min(6)
                    } else {
                        1
                    };
                    pos += step.min(span_end - pos);
                    continue;
                }
            }
            misses = 0;
            record_match_seq(
                w, emit_pos, next_emit, emit_mlen, emit_dist, seqs, &mut nseqs, freqs, 16,
            );
            if emit_dist > 1 || emit_mlen <= 6 {
                let ins_count = emit_mlen - usize::from(emit_pos != pos);
                let ins_end = (pos + ins_count.min(eff_insert)).min(hash_limit);
                let ht3_end = (pos + ins_count.min(ht3_ins_lim)).min(ins_end);
                for p3 in (pos + 1)..ht3_end {
                    let v4_p = u32::from_le_bytes(w[p3..p3 + 4].try_into().unwrap());
                    ht3[hash3_u24(v4_p & 0x00FF_FFFF)] = (p3 as u32).wrapping_add(stored_bias);
                }
                let mut prev_v4 = val4;
                for idx_p in (pos + 1)..ins_end {
                    let v4 = u32::from_le_bytes(w[idx_p..idx_p + 4].try_into().unwrap());
                    if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                        continue;
                    }
                    prev_v4 = v4;
                    Self::ht4_packed13_insert(ht4, v4, (idx_p as u32).wrapping_add(stored_bias));
                }
                if emit_mlen > eff_insert && next_pos >= 2 {
                    let p_extra = (next_pos - 2).min(hash_limit.saturating_sub(1));
                    if p_extra >= ins_end {
                        let v4 = u32::from_le_bytes(w[p_extra..p_extra + 4].try_into().unwrap());
                        if v4 != v4.rotate_right(8) {
                            Self::ht4_packed13_insert(
                                ht4,
                                v4,
                                (p_extra as u32).wrapping_add(stored_bias),
                            );
                        }
                    }
                }
            } else if next_pos > pos + 2 {
                let p_last = (next_pos - 2).min(hash_limit.saturating_sub(1));
                if p_last > pos {
                    let v4 = u32::from_le_bytes(w[p_last..p_last + 4].try_into().unwrap());
                    if v4 != v4.rotate_right(8) {
                        Self::ht4_packed13_insert(
                            ht4,
                            v4,
                            (p_last as u32).wrapping_add(stored_bias),
                        );
                    }
                }
            }
            prev_len = 0;
            pos = next_pos;
            next_emit = pos;
        }
        (pos, next_emit, nseqs, prev_len, prev_dist, misses)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_ht_span_text(
        w: &[u8],
        ht4: &mut [[u64; 2]; HASH4_SIZE],
        ht3: &mut [u32; HASH3_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32; 320],
        mut pos: usize,
        fast_end: usize,
        _span_end: usize,
        hash_limit: usize,
        base_w: usize,
        min_len: usize,
        mut next_emit: usize,
        mut nseqs: usize,
        mut prev_len: usize,
        mut prev_dist: usize,
        mut misses: u32,
    ) -> (usize, usize, usize, usize, usize, u32) {
        let w = &w[..fast_end + MAX_MATCH + 4];
        let stored_bias = MAX_WINDOW_SIZE.wrapping_sub(base_w) as u32;

        while pos < fast_end {
            let have_prev = prev_len >= min_len;
            let min_req = if have_prev { prev_len } else { min_len };
            let stored = (pos as u32).wrapping_add(stored_bias);
            let cur_w = &w[pos..pos + MAX_MATCH];
            let val4 = u32::from_le_bytes(cur_w[..4].try_into().unwrap());
            let is_rle4 = val4 == val4.rotate_right(8);
            let rle_cont = is_rle4 && pos > 0 && w[pos - 1] == val4 as u8;
            let mut best_len = min_req - 1;
            let mut best_dist = 0usize;
            if rle_cont {
                let rle_len = extend_rle_fwd(w, pos, val4 as u8, MAX_MATCH);
                if rle_len > best_len {
                    best_len = rle_len;
                    best_dist = 1;
                }
            }
            let want_ht3 = !have_prev && misses < 7 && !rle_cont;
            let c3_raw = if want_ht3 {
                let h3 = hash3_u24(val4 & 0x00FF_FFFF);
                let c3 = ht3[h3];
                ht3[h3] = stored;
                c3
            } else {
                0
            };
            let h4 = hash4_u32(val4);
            let [s0, s1] = ht4[h4];
            if !rle_cont {
                ht4[h4] = [(u64::from(stored) << 32) | u64::from(val4), s0];
            }
            if best_len < 28 {
                let d0 = stored.wrapping_sub((s0 >> 32) as u32);
                if (s0 as u32) == val4
                    && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                    && (d0 as usize) <= pos
                {
                    let cand0 = pos - (d0 as usize);
                    let cand0_w = &w[cand0..cand0 + MAX_MATCH];
                    if best_len < 4 || cand0_w[best_len] == cur_w[best_len] {
                        let l0 = extend_match_fast4_slim(cur_w, cand0_w);
                        if l0 > best_len {
                            best_len = l0;
                            best_dist = d0 as usize;
                        }
                    }
                }
                if best_len < 8 && misses < 1 {
                    let d1 = stored.wrapping_sub((s1 >> 32) as u32);
                    if (s1 as u32) == val4
                        && d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (d1 as usize) <= pos
                    {
                        let cand1 = pos - (d1 as usize);
                        let cand1_w = &w[cand1..cand1 + MAX_MATCH];
                        if best_len < 4 || cand1_w[best_len] == cur_w[best_len] {
                            let l1 = extend_match_fast4_slim(cur_w, cand1_w);
                            let min_gain = usize::from(best_dist == 1 && (d1 as usize) > 64);
                            if l1 > best_len + min_gain {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                }
            }
            if want_ht3 && best_len < 3 {
                let d3 = stored.wrapping_sub(c3_raw);
                if d3.wrapping_sub(1) < 4095 {
                    let d3u = d3 as usize;
                    if d3u <= pos
                        && (u32::from_le_bytes(w[pos - d3u..pos - d3u + 4].try_into().unwrap())
                            ^ val4)
                            .trailing_zeros()
                            >= 24
                    {
                        best_len = 3;
                        best_dist = d3u;
                    }
                }
            }
            let mlen = if best_dist == 0 {
                0
            } else {
                best_len.min(MAX_MATCH)
            };
            let mut emit_mlen = 0usize;
            let mut emit_pos = 0usize;
            let mut emit_dist = 0usize;
            let mut next_pos = 0usize;
            if have_prev && !Self::lazy_win_better(mlen, min_len, best_dist, prev_len, prev_dist) {
                emit_mlen = prev_len;
                emit_pos = pos - 1;
                emit_dist = prev_dist;
                next_pos = pos + emit_mlen - 1;
            }
            if emit_mlen == 0 {
                if mlen == 4 {
                    prev_len = mlen;
                    prev_dist = best_dist;
                    pos += 1;
                    continue;
                }
                if mlen >= min_len {
                    emit_mlen = mlen;
                    emit_pos = pos;
                    emit_dist = best_dist;
                    next_pos = pos + emit_mlen;
                } else {
                    prev_len = 0;
                    misses += 1;
                    let step = if misses >= 9 {
                        (2 + ((misses - 9) >> 1) as usize).min(6)
                    } else {
                        1
                    };
                    pos += step.min(fast_end - pos);
                    continue;
                }
            }
            misses = 0;
            record_match_seq(
                w, emit_pos, next_emit, emit_mlen, emit_dist, seqs, &mut nseqs, freqs, 16,
            );
            if emit_dist > 1 || emit_mlen <= 6 {
                let ins_count = emit_mlen - usize::from(emit_pos != pos);
                let ins_end = (pos + ins_count.min(4)).min(hash_limit);
                if emit_dist > 1 && emit_mlen <= 6 && pos + 1 < hash_limit {
                    let v3 = u32::from_le_bytes(w[pos + 1..pos + 5].try_into().unwrap());
                    ht3[hash3_u24(v3 & 0x00FF_FFFF)] = ((pos + 1) as u32).wrapping_add(stored_bias);
                }
                let mut prev_v4 = val4;
                for idx_p in (pos + 1)..ins_end {
                    let v4 = u32::from_le_bytes(w[idx_p..idx_p + 4].try_into().unwrap());
                    if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                        continue;
                    }
                    prev_v4 = v4;
                    Self::ht4_2way_insert(ht4, v4, (idx_p as u32).wrapping_add(stored_bias));
                }
                if emit_mlen > 4 && next_pos >= 3 {
                    let p2 = (next_pos - 2).min(hash_limit.saturating_sub(1));
                    let p3 = (next_pos - 3).min(hash_limit.saturating_sub(1));
                    if p3 >= ins_end {
                        let v4 = u32::from_le_bytes(w[p3..p3 + 4].try_into().unwrap());
                        if v4 != v4.rotate_right(8) {
                            Self::ht4_2way_insert(ht4, v4, (p3 as u32).wrapping_add(stored_bias));
                        }
                    }
                    if p2 >= ins_end {
                        let v4 = u32::from_le_bytes(w[p2..p2 + 4].try_into().unwrap());
                        if v4 != v4.rotate_right(8) {
                            Self::ht4_2way_insert(ht4, v4, (p2 as u32).wrapping_add(stored_bias));
                        }
                    }
                }
            } else if next_pos > pos + 2 {
                let p_last = (next_pos - 2).min(hash_limit.saturating_sub(1));
                if p_last > pos {
                    let v4 = u32::from_le_bytes(w[p_last..p_last + 4].try_into().unwrap());
                    if v4 != v4.rotate_right(8) {
                        Self::ht4_2way_insert(ht4, v4, (p_last as u32).wrapping_add(stored_bias));
                    }
                }
            }
            prev_len = 0;
            pos = next_pos;
            next_emit = pos;
        }
        (pos, next_emit, nseqs, prev_len, prev_dist, misses)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_ht_span_2way(
        w: &[u8],
        ht4: &mut [[u64; 2]; HASH4_SIZE],
        ht3: &mut [u32; HASH3_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32; 320],
        mut pos: usize,
        fast_end: usize,
        span_end: usize,
        hash_limit: usize,
        base_w: usize,
        min_len: usize,
        cfg: FastLevelCfg,
        far4_max: usize,
        flat_entropy: bool,
        alpha_mode: u8,
        allow_len3: bool,
        mut next_emit: usize,
        mut nseqs: usize,
        mut prev_len: usize,
        mut prev_dist: usize,
        mut misses: u32,
    ) -> (usize, usize, usize, usize, usize, u32) {
        let fast_delta = !allow_len3 && far4_max < MAX_WINDOW_SIZE;
        let narrow_alpha = alpha_mode == 1 || alpha_mode == 2 || alpha_mode == 4;
        let delta_flat = alpha_mode == 3 && flat_entropy;
        let elf_l2 = (alpha_mode == 0 || alpha_mode == 4)
            && allow_len3
            && !flat_entropy
            && cfg.max_chain <= 2;
        let low_peak_l2 = alpha_mode == 5 && allow_len3 && !flat_entropy && cfg.max_chain <= 2;
        let raw_flat_l4 = allow_len3 && flat_entropy && !delta_flat && cfg.max_chain == 4;
        let eff_nice = if elf_l2 {
            28
        } else if low_peak_l2 {
            24
        } else if allow_len3 && cfg.max_chain <= 2 {
            cfg.nice_len
        } else if !allow_len3 && !fast_delta && cfg.max_chain <= 2 {
            if flat_entropy { 20 } else { 14 }
        } else if (!allow_len3 && cfg.max_chain <= 2) || (delta_flat && cfg.max_chain >= 8) {
            cfg.nice_len
        } else {
            cfg.nice_len.max(40)
        };
        let s1_cap = if fast_delta {
            4
        } else if !allow_len3 {
            if cfg.max_chain <= 2 {
                if flat_entropy { 10 } else { 4 }
            } else {
                8
            }
        } else if flat_entropy {
            if cfg.max_chain <= 2 { 3 } else { 0 }
        } else if elf_l2 {
            8
        } else if low_peak_l2 || cfg.max_chain <= 2 {
            4
        } else {
            6
        };
        let eff_lazy = if !allow_len3 {
            0
        } else if flat_entropy {
            if raw_flat_l4 { 5 } else { 0 }
        } else if elf_l2 {
            5
        } else if low_peak_l2 {
            4
        } else if cfg.max_chain <= 2 {
            if narrow_alpha { 5 } else { 0 }
        } else {
            7
        };
        let eff_insert = if !allow_len3 {
            if fast_delta || cfg.max_chain > 2 {
                2
            } else if flat_entropy {
                4
            } else {
                2
            }
        } else if flat_entropy {
            if cfg.max_chain <= 2 || raw_flat_l4 || (delta_flat && cfg.max_chain >= 8) {
                1
            } else if delta_flat {
                2
            } else {
                3
            }
        } else if elf_l2 {
            4
        } else if low_peak_l2 || cfg.max_chain <= 2 {
            3
        } else {
            5
        };
        let (miss_thr, miss_base, miss_shift) = if allow_len3 && flat_entropy {
            if cfg.max_chain <= 2 {
                if delta_flat {
                    (4, 2usize, 1u32)
                } else {
                    (3, 2usize, 1u32)
                }
            } else if raw_flat_l4 {
                (6, 2usize, 1u32)
            } else if delta_flat {
                (3, 2usize, 1u32)
            } else {
                (4, 2usize, 1u32)
            }
        } else if elf_l2 {
            (3, 1usize, 2u32)
        } else if low_peak_l2 {
            (5, 1usize, 2u32)
        } else if allow_len3 && cfg.max_chain <= 2 {
            if narrow_alpha {
                (7, 1usize, 2u32)
            } else {
                (8, 2usize, 2u32)
            }
        } else if !allow_len3 && !fast_delta && cfg.max_chain <= 2 {
            if flat_entropy {
                (7, 1usize, 2u32)
            } else {
                (4, 2usize, 2u32)
            }
        } else {
            let shift2 = fast_delta || (allow_len3 && !flat_entropy);
            (3, 1usize, if shift2 { 2u32 } else { 3u32 })
        };
        let ht3_miss_lim = if allow_len3 {
            if flat_entropy {
                if cfg.max_chain <= 2 {
                    if delta_flat { 11 } else { 7 }
                } else if raw_flat_l4 {
                    8
                } else if delta_flat {
                    3
                } else {
                    5
                }
            } else if elf_l2 || low_peak_l2 {
                9
            } else if cfg.max_chain <= 2 {
                if narrow_alpha { 12 } else { 6 }
            } else {
                8
            }
        } else {
            0
        };
        let (s1_miss_prev, s1_miss_normal) = if !allow_len3 && !fast_delta {
            if cfg.max_chain <= 2 && flat_entropy {
                (2u32, 2u32)
            } else {
                (1u32, 1u32)
            }
        } else if fast_delta {
            (1u32, 1u32)
        } else if flat_entropy {
            if cfg.max_chain <= 2 {
                if delta_flat { (0, 2) } else { (0, 1) }
            } else {
                (0, 0)
            }
        } else if !elf_l2 && !low_peak_l2 && allow_len3 && cfg.max_chain <= 2 {
            if narrow_alpha { (0, 2) } else { (0, 1) }
        } else {
            (2, 2)
        };
        let lazyhc_2way =
            allow_len3 && !flat_entropy && (cfg.max_chain >= 3 || elf_l2 || low_peak_l2);
        let extra2_only =
            (cfg.max_chain <= 2 && !elf_l2 && !low_peak_l2 && (!flat_entropy || delta_flat))
                || (allow_len3 && delta_flat && cfg.max_chain >= 8);

        let w = &w[..fast_end + MAX_MATCH + 4];
        let stored_bias = MAX_WINDOW_SIZE.wrapping_sub(base_w) as u32;

        while pos < fast_end {
            let have_prev = prev_len >= min_len;
            let min_req = if have_prev { prev_len } else { min_len };
            let stored = (pos as u32).wrapping_add(stored_bias);
            let cur_w = &w[pos..pos + MAX_MATCH];
            let val4 = u32::from_le_bytes(cur_w[..4].try_into().unwrap());
            let is_rle4 = val4 == val4.rotate_right(8);
            let rle_cont = is_rle4 && pos > 0 && w[pos - 1] == val4 as u8;
            let mut best_len = min_req - 1;
            let mut best_dist = 0usize;
            if rle_cont {
                let rle_len = extend_rle_fwd(w, pos, val4 as u8, MAX_MATCH);
                if rle_len > best_len {
                    best_len = rle_len;
                    best_dist = 1;
                }
            }
            let want_ht3 = !have_prev && misses < ht3_miss_lim && !rle_cont;
            let c3_raw = if want_ht3 {
                let h3 = hash3_u24(val4 & 0x00FF_FFFF);
                let c3 = ht3[h3];
                ht3[h3] = stored;
                c3
            } else {
                0
            };
            let h4 = hash4_u32(val4);
            let [s0, s1] = ht4[h4];
            if !rle_cont {
                ht4[h4] = [(u64::from(stored) << 32) | u64::from(val4), s0];
            }
            if best_len < eff_nice {
                let d0 = stored.wrapping_sub((s0 >> 32) as u32);
                if (s0 as u32) == val4
                    && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                    && (d0 as usize) <= pos
                {
                    let cand0 = pos - (d0 as usize);
                    let cand0_w = &w[cand0..cand0 + MAX_MATCH];
                    let ok_delta = !fast_delta
                        || ((d0 <= 1024 || cand0_w[4] == cur_w[4])
                            && (d0 <= 8192 || cand0_w[5] == cur_w[5]));
                    if ok_delta && (best_len < 4 || cand0_w[best_len] == cur_w[best_len]) {
                        let l0 = extend_match_fast4_slim(cur_w, cand0_w);
                        if l0 > best_len {
                            best_len = l0;
                            best_dist = d0 as usize;
                        }
                    }
                }
                let s1_miss_lim = if have_prev {
                    s1_miss_prev
                } else {
                    s1_miss_normal
                };
                if best_len < s1_cap && misses < s1_miss_lim {
                    let d1 = stored.wrapping_sub((s1 >> 32) as u32);
                    if (s1 as u32) == val4
                        && d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                        && (d1 as usize) <= pos
                    {
                        let cand1 = pos - (d1 as usize);
                        let cand1_w = &w[cand1..cand1 + MAX_MATCH];
                        let ok_delta = !fast_delta
                            || ((d1 <= 1024 || cand1_w[4] == cur_w[4])
                                && (d1 <= 8192 || cand1_w[5] == cur_w[5]));
                        if ok_delta && (best_len < 4 || cand1_w[best_len] == cur_w[best_len]) {
                            let l1 = extend_match_fast4_slim(cur_w, cand1_w);
                            let min_gain = usize::from(best_dist == 1 && (d1 as usize) > 64);
                            if l1 > best_len + min_gain {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                }
            }
            if want_ht3 && best_len < 3 {
                let d3 = stored.wrapping_sub(c3_raw);
                if d3.wrapping_sub(1) < 4095 {
                    let d3u = d3 as usize;
                    if d3u <= pos
                        && (u32::from_le_bytes(w[pos - d3u..pos - d3u + 4].try_into().unwrap())
                            ^ val4)
                            .trailing_zeros()
                            >= 24
                    {
                        best_len = 3;
                        best_dist = d3u;
                    }
                }
            }
            if fast_delta
                && ((best_len == 4 && best_dist > 1024) || (best_len == 5 && best_dist > 8192))
            {
                best_dist = 0;
            }
            let mlen = if best_dist == 0 {
                0
            } else {
                best_len.min(MAX_MATCH)
            };
            let mut emit_mlen = 0usize;
            let mut emit_pos = 0usize;
            let mut emit_dist = 0usize;
            let mut next_pos = 0usize;
            if have_prev && !Self::lazy_win_better(mlen, min_len, best_dist, prev_len, prev_dist) {
                emit_mlen = prev_len;
                emit_pos = pos - 1;
                emit_dist = prev_dist;
                next_pos = pos + emit_mlen - 1;
            }
            if emit_mlen == 0 {
                if eff_lazy > 0
                    && (mlen >= 4 || (lazyhc_2way && mlen == 3 && best_dist > 1536))
                    && mlen < eff_lazy
                {
                    prev_len = mlen;
                    prev_dist = best_dist;
                    pos += 1;
                    continue;
                }
                if mlen >= min_len {
                    emit_mlen = mlen;
                    emit_pos = pos;
                    emit_dist = best_dist;
                    next_pos = pos + emit_mlen;
                } else {
                    prev_len = 0;
                    misses += 1;
                    let step = if misses >= miss_thr {
                        (miss_base + ((misses - miss_thr) >> miss_shift) as usize).min(6)
                    } else {
                        1
                    };
                    pos += step.min(span_end - pos);
                    continue;
                }
            }
            misses = 0;
            record_match_seq(
                w, emit_pos, next_emit, emit_mlen, emit_dist, seqs, &mut nseqs, freqs, 16,
            );
            if emit_dist > 1 || emit_mlen <= 6 {
                let ins_count = emit_mlen - usize::from(emit_pos != pos);
                let ins_end = (pos + ins_count.min(eff_insert)).min(hash_limit);
                let mut prev_v4 = val4;
                for idx_p in (pos + 1)..ins_end {
                    let v4 = u32::from_le_bytes(w[idx_p..idx_p + 4].try_into().unwrap());
                    if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                        continue;
                    }
                    prev_v4 = v4;
                    Self::ht4_2way_insert(ht4, v4, (idx_p as u32).wrapping_add(stored_bias));
                }
                if emit_mlen > eff_insert && next_pos >= 3 {
                    let p2 = (next_pos - 2).min(hash_limit.saturating_sub(1));
                    if !extra2_only {
                        let p3 = (next_pos - 3).min(hash_limit.saturating_sub(1));
                        if p3 >= ins_end {
                            let v4 = u32::from_le_bytes(w[p3..p3 + 4].try_into().unwrap());
                            if v4 != v4.rotate_right(8) {
                                Self::ht4_2way_insert(
                                    ht4,
                                    v4,
                                    (p3 as u32).wrapping_add(stored_bias),
                                );
                            }
                        }
                    }
                    if p2 >= ins_end {
                        let v4 = u32::from_le_bytes(w[p2..p2 + 4].try_into().unwrap());
                        if v4 != v4.rotate_right(8) {
                            let st_p = (p2 as u32).wrapping_add(stored_bias);
                            Self::ht4_2way_insert(ht4, v4, st_p);
                        }
                    }
                }
            } else if next_pos > pos + 2 {
                let p_last = (next_pos - 2).min(hash_limit.saturating_sub(1));
                if p_last > pos {
                    let v4 = u32::from_le_bytes(w[p_last..p_last + 4].try_into().unwrap());
                    if v4 != v4.rotate_right(8) {
                        Self::ht4_2way_insert(ht4, v4, (p_last as u32).wrapping_add(stored_bias));
                    }
                }
            }
            prev_len = 0;
            pos = next_pos;
            next_emit = pos;
        }
        (pos, next_emit, nseqs, prev_len, prev_dist, misses)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_ht_inner(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        far4_max: usize,
        cfg: FastLevelCfg,
        flat_entropy: bool,
        alpha_mode: u8,
        allow_len3: bool,
        deep_ht: bool,
    ) -> usize {
        if state.ht4_l1_packed != deep_ht {
            state.ht4_l1.fill([0, 0]);
            state.ht4_l1_packed = deep_ht;
        }
        let mut pos = start;
        let mut base_w = state.base_w;
        let ht4: &mut [[u64; 2]; HASH4_SIZE] =
            (&mut state.ht4_l1[..HASH4_SIZE]).try_into().unwrap();
        let ht3: &mut [u32; HASH3_SIZE] = (&mut state.ht3_u32[..HASH3_SIZE]).try_into().unwrap();
        let max_seqs = (end - start) / MIN_MATCH + 4;
        if state.seqs.len() < max_seqs {
            state.seqs.resize(max_seqs, MatchSeq::tail(0));
        }
        let seqs = &mut state.seqs[..max_seqs];
        let mut nseqs = 0usize;
        state.l1_freqs.fill(0);
        let freqs = &mut state.l1_freqs;
        let w = &win[..end];
        let hash_limit = w.len().saturating_sub(3);
        let fast_limit = w.len().saturating_sub(MAX_MATCH + 8);
        let mut next_emit = start;
        let mut prev_len = 0usize;
        let mut prev_dist = 0usize;
        let mut misses = 0u32;

        while pos < hash_limit {
            while pos - base_w >= REBASE_STEP_L1 {
                Self::rebase_lazy_ht(ht4.as_flattened_mut(), ht3, allow_len3, deep_ht);
                base_w += REBASE_STEP_L1;
            }
            let span_end = hash_limit.min(base_w + REBASE_STEP_L1);
            let fast_end = span_end.min(fast_limit);

            if pos < fast_end {
                let freqs320: &mut [u32; 320] = (&mut freqs[..320]).try_into().unwrap();
                (pos, next_emit, nseqs, prev_len, prev_dist, misses) = if deep_ht
                    && !allow_len3
                    && cfg.max_chain <= 2
                    && min_len == 4
                    && prev_len == 0
                {
                    Self::tokenize_lazy_ht_2way(
                        w,
                        ht4,
                        seqs,
                        freqs320,
                        [fast_end, span_end, hash_limit, base_w],
                        pos,
                        next_emit,
                        nseqs,
                        misses,
                    )
                } else if deep_ht {
                    Self::tokenize_lazy_ht_span_deep(
                        w, ht4, ht3, seqs, freqs320, pos, fast_end, span_end, hash_limit, base_w,
                        min_len, cfg, allow_len3, next_emit, nseqs, prev_len, prev_dist, misses,
                    )
                } else if !flat_entropy && alpha_mode == 2 && allow_len3 && cfg.max_chain <= 2 {
                    Self::tokenize_lazy_ht_span_text(
                        w, ht4, ht3, seqs, freqs320, pos, fast_end, span_end, hash_limit, base_w,
                        min_len, next_emit, nseqs, prev_len, prev_dist, misses,
                    )
                } else {
                    Self::tokenize_lazy_ht_span_2way(
                        w,
                        ht4,
                        ht3,
                        seqs,
                        freqs320,
                        pos,
                        fast_end,
                        span_end,
                        hash_limit,
                        base_w,
                        min_len,
                        cfg,
                        far4_max,
                        flat_entropy,
                        alpha_mode,
                        allow_len3,
                        next_emit,
                        nseqs,
                        prev_len,
                        prev_dist,
                        misses,
                    )
                };
            }

            while pos < span_end {
                let limit = end - pos;
                let have_prev = prev_len >= min_len;
                let min_req = if have_prev { prev_len } else { min_len };
                let max_l = limit.min(MAX_MATCH);
                let mut best_len = min_req - 1;
                let mut best_dist = 0usize;
                if limit >= 4 {
                    let stored = ((pos - base_w) + MAX_WINDOW_SIZE) as u32;
                    let val4 = u32::from_le_bytes(w[pos..pos + 4].try_into().unwrap());
                    if deep_ht {
                        let mix = val4.wrapping_mul(0x1E35_A7BD);
                        let h4 = (mix >> (32 - HASH4_BITS)) as usize;
                        let tag = mix & 0x1FFF;
                        let cur32 = (stored << 13) | tag;
                        let [w01, w23] = ht4[h4];
                        ht4[h4] = [u64::from(cur32) | (w01 << 32), (w01 >> 32) | (w23 << 32)];
                        for sx in [w01 as u32, (w01 >> 32) as u32] {
                            let dc = stored.wrapping_sub(sx >> 13);
                            if (sx & 0x1FFF) == tag
                                && dc.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                                && (dc as usize) <= pos
                            {
                                let cand = pos - (dc as usize);
                                if u32::from_le_bytes(w[cand..cand + 4].try_into().unwrap()) == val4
                                {
                                    let lc = extend_match_fast4(w, pos, cand, max_l);
                                    if lc > best_len {
                                        best_len = lc;
                                        best_dist = dc as usize;
                                    }
                                }
                            }
                        }
                    } else {
                        let h4 = hash4_u32(val4);
                        let [s0, s1] = ht4[h4];
                        ht4[h4] = [(u64::from(stored) << 32) | u64::from(val4), s0];
                        let d0 = stored.wrapping_sub((s0 >> 32) as u32);
                        if (s0 as u32) == val4
                            && d0.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                            && (d0 as usize) <= pos
                        {
                            let cand0 = pos - (d0 as usize);
                            let l0 = extend_match_fast4(w, pos, cand0, max_l);
                            if l0 > best_len {
                                best_len = l0;
                                best_dist = d0 as usize;
                            }
                        }
                        let d1 = stored.wrapping_sub((s1 >> 32) as u32);
                        if (s1 as u32) == val4
                            && d1.wrapping_sub(1) < (MAX_WINDOW_SIZE as u32 - 1)
                            && (d1 as usize) <= pos
                        {
                            let cand1 = pos - (d1 as usize);
                            let l1 = extend_match_fast4(w, pos, cand1, max_l);
                            if l1 > best_len {
                                best_len = l1;
                                best_dist = d1 as usize;
                            }
                        }
                    }
                    if !allow_len3
                        && far4_max < MAX_WINDOW_SIZE
                        && ((best_len == 4 && best_dist > 1024)
                            || (best_len == 5 && best_dist > 8192))
                    {
                        best_dist = 0;
                    }
                }
                let mlen = if best_dist == 0 { 0 } else { best_len };
                let freqs320: &mut [u32; 320] = (&mut freqs[..320]).try_into().unwrap();
                if have_prev
                    && !Self::lazy_win_better(mlen, min_len, best_dist, prev_len, prev_dist)
                {
                    let emit_mlen = prev_len;
                    record_match_seq(
                        w,
                        pos - 1,
                        next_emit,
                        emit_mlen,
                        prev_dist,
                        seqs,
                        &mut nseqs,
                        freqs320,
                        16,
                    );
                    prev_len = 0;
                    pos = pos + emit_mlen - 1;
                    next_emit = pos;
                    continue;
                }
                if mlen >= min_len {
                    record_match_seq(
                        w, pos, next_emit, mlen, best_dist, seqs, &mut nseqs, freqs320, 16,
                    );
                    prev_len = 0;
                    pos += mlen;
                    next_emit = pos;
                } else {
                    prev_len = 0;
                    pos += 1;
                }
            }
        }
        if next_emit < end {
            tally_literals(
                (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
                &w[next_emit..end],
            );
        }
        let litrun = (end - next_emit) as u32;
        if (litrun > 0 || nseqs == 0) && nseqs < seqs.len() {
            seqs[nseqs] = MatchSeq::tail(litrun);
            nseqs += 1;
        }
        state.base_w = base_w;
        nseqs
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn lazy_win_better(
        mlen: usize,
        min_len: usize,
        best_dist: usize,
        prev_len: usize,
        prev_dist: usize,
    ) -> bool {
        mlen >= min_len
            && (mlen > prev_len + 1
                || (mlen == prev_len + 1 && (best_dist >> 2) <= prev_dist)
                || (mlen == prev_len
                    && (best_dist.leading_zeros().cast_signed()
                        - prev_dist.leading_zeros().cast_signed())
                        > 2))
    }

    #[cold]
    #[inline(never)]
    fn rebase_hc_tables(
        ht4: &mut [u32; HASH4_HC_SIZE],
        ht3: &mut [u16; HASH3_SIZE],
        prev: &mut [u32; MAX_WINDOW_SIZE],
        rebase_ht3: bool,
    ) {
        let threshold = (u32::from(REBASE_U16) + 1) << 16;
        let sub_top = u32::from(REBASE_U16) << 16;
        for x in ht4.iter_mut() {
            *x = if *x >= threshold { *x - sub_top } else { 0 };
        }
        if rebase_ht3 {
            for x in ht3.iter_mut() {
                *x = x.saturating_sub(REBASE_U16);
            }
        }
        for x in prev.iter_mut() {
            *x = if *x >= threshold { *x - sub_top } else { 0 };
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_hc_tail(
        w: &[u8],
        ht4: &mut [u32; HASH4_HC_SIZE],
        ht3: &mut [u16; HASH3_SIZE],
        prev: &mut [u32; MAX_WINDOW_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32],
        allow_len3: bool,
        min_len: usize,
        mut pos: usize,
        mut base_w: usize,
        mut next_emit: usize,
        mut nseqs: usize,
    ) -> (usize, usize, usize) {
        let end = w.len();
        while pos < end {
            while pos - base_w >= REBASE_STEP {
                Self::rebase_hc_tables(ht4, ht3, prev, allow_len3);
                base_w += REBASE_STEP;
            }
            let limit = end - pos;
            if limit < min_len {
                break;
            }
            let mut best_len = min_len - 1;
            let mut best_dist = 0usize;
            if allow_len3 {
                let cur_off = pos - base_w;
                let min_stored = cur_off as u16;
                let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                let b0 = w[pos];
                let b1 = w[pos + 1];
                let b2 = w[pos + 2];
                let h3 = hash3_bytes(b0, b1, b2);
                let c3 = ht3[h3];
                ht3[h3] = stored;
                if c3 > min_stored && c3 < stored {
                    let d3 = usize::from(stored - c3);
                    if d3 <= 8192
                        && let Some(cand3) = pos.checked_sub(d3)
                        && w[cand3] == b0
                        && w[cand3 + 1] == b1
                        && w[cand3 + 2] == b2
                    {
                        best_len = 3;
                        best_dist = d3;
                    }
                }
            }
            if best_dist != 0 {
                let mlen = best_len;
                let freqs320: &mut [u32; 320] = (&mut freqs[..320]).try_into().unwrap();
                record_match_seq(
                    w, pos, next_emit, mlen, best_dist, seqs, &mut nseqs, freqs320, 16,
                );
                pos += mlen;
                next_emit = pos;
            } else {
                pos += 1;
            }
        }
        (base_w, next_emit, nseqs)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_hc_with_stats(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        far4_max: usize,
        cfg: FastLevelCfg,
        dom_opt: Option<u8>,
        mild_skew: bool,
    ) -> usize {
        let allow_len3 = min_len <= 3;
        if let Some(dom_byte) = dom_opt {
            Self::tokenize_lazy_hc_inner(
                state, win, start, end, min_len, far4_max, cfg, dom_byte, 0, allow_len3, true,
            )
        } else {
            let init_ema = if mild_skew && allow_len3 { 176 } else { 0 };
            Self::tokenize_lazy_hc_inner(
                state, win, start, end, min_len, far4_max, cfg, 0, init_ema, allow_len3, false,
            )
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_hc_inner(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        far4_max: usize,
        cfg: FastLevelCfg,
        dom_byte: u8,
        init_ema: u32,
        allow_len3: bool,
        skewed: bool,
    ) -> usize {
        let params = lazy_hc_params(allow_len3, skewed, cfg, min_len, far4_max);
        let eff_chain = params.eff_chain;
        let eff_lazy = params.eff_lazy;
        let eff_insert = params.eff_insert;
        let eff_nice = if allow_len3 && !skewed && init_ema >= 176 {
            if cfg.max_chain >= 8 {
                params.eff_nice.max(52)
            } else if cfg.max_chain == 7 {
                params.eff_nice.max(36)
            } else {
                params.eff_nice
            }
        } else {
            params.eff_nice
        };
        let eff_good_len = params.eff_good_len;
        let min_lazy = params.min_lazy;
        let ins3_cap = params.ins3_cap;
        let lazy_chain = params.lazy_chain;
        let mut pos = start;
        let mut base_w = state.base_w;
        let ht3: &mut [u16; HASH3_SIZE] = (&mut state.ht3_u16[..HASH3_SIZE]).try_into().unwrap();
        let ht4: &mut [u32; HASH4_HC_SIZE] =
            (&mut state.ht4_tagged[..HASH4_HC_SIZE]).try_into().unwrap();
        let prev: &mut [u32; MAX_WINDOW_SIZE] = (&mut state.prev_tagged[..MAX_WINDOW_SIZE])
            .try_into()
            .unwrap();
        let max_seqs = (end - start) / MIN_MATCH + 4;
        if state.seqs.len() < max_seqs {
            state.seqs.resize(max_seqs, MatchSeq::tail(0));
        }
        let seqs = &mut state.seqs[..max_seqs];
        let mut nseqs = 0usize;
        state.l1_freqs.fill(0);
        let freqs = &mut state.l1_freqs;
        let w = &win[..end];
        let hash_limit = w.len().saturating_sub(3);
        let mut next_emit = start;
        let mut prev_len = 0usize;
        let mut prev_dist = 0usize;
        let mut misses = 0u32;
        let ema_floor = init_ema;
        let mut match_ema = ema_floor;
        let mut dense_ema = ema_floor;

        while pos < hash_limit {
            while pos - base_w >= REBASE_STEP {
                Self::rebase_hc_tables(ht4, ht3, prev, allow_len3);
                base_w += REBASE_STEP;
            }
            let span_end = hash_limit.min(base_w + REBASE_STEP);

            while pos < span_end {
                let limit = end - pos;
                let have_prev = prev_len >= min_len;
                let (min_req, chain_lim) = hc_pick_req_chain(
                    skewed,
                    have_prev,
                    min_len,
                    prev_len,
                    eff_chain,
                    lazy_chain,
                    cfg.max_chain,
                    misses,
                    match_ema,
                    dense_ema,
                    ema_floor,
                    allow_len3,
                );
                let max_l = limit.min(MAX_MATCH);
                let mut best_len = min_req - 1;
                let mut best_dist = 0usize;

                if limit >= min_req {
                    let cur_off = pos - base_w;
                    let min_stored = cur_off as u16;
                    let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                    let scan4 = u32::from_le_bytes(w[pos..pos + 4].try_into().unwrap());
                    let is_rle4 = scan4 == scan4.rotate_right(8);
                    let rle_cont = is_rle4 && pos > 0 && w[pos - 1] == scan4 as u8;
                    if rle_cont {
                        let rle_len = extend_rle_fwd(w, pos, scan4 as u8, max_l);
                        if rle_len > best_len {
                            best_len = rle_len;
                            best_dist = 1;
                        }
                    }
                    let want_ht3 = allow_len3
                        && !skewed
                        && min_req <= 3
                        && !rle_cont
                        && (misses < 5
                            || (dense_ema >= 64
                                && ((match_ema >= 64 && misses < 14)
                                    || (match_ema >= 176 && misses < 16))));
                    let c3_raw = hc_read_ht3(ht3, scan4, stored, want_ht3);
                    let (h4, tag) = hash4_hc_tag(scan4);
                    let cur = ht4[h4];
                    if !rle_cont {
                        prev[pos & (MAX_WINDOW_SIZE - 1)] = cur;
                        ht4[h4] = (u32::from(stored) << 16) | u32::from(tag);
                    }
                    let cur_pos = (cur >> 16) as u16;
                    if cur_pos > min_stored && cur_pos < stored {
                        let nice = eff_nice.min(max_l);
                        if best_len < nice {
                            if chain_lim == 1 {
                                let dist = usize::from(stored - cur_pos);
                                if dist > 0 && dist <= pos && (cur as u16) == tag {
                                    let l1 = extend_match_fast4_slices(
                                        &w[pos..pos + max_l],
                                        &w[pos - dist..pos - dist + max_l],
                                    );
                                    if l1 > best_len {
                                        best_len = l1;
                                        best_dist = dist;
                                    }
                                }
                            } else {
                                let cutoff =
                                    stored.saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16);
                                let cur_good = if !skewed && ema_floor >= 176 {
                                    eff_good_len.max(if cfg.max_chain >= 8 { 10 } else { 9 })
                                } else if !skewed && cfg.max_chain == 7 && dense_ema < 72 {
                                    eff_good_len.min(3)
                                } else if !skewed && match_ema < 176 && dense_ema < 96 {
                                    eff_good_len.min(6)
                                } else if !skewed && ema_floor == 0 {
                                    eff_good_len.min(if cfg.max_chain <= 8 { 6 } else { 8 })
                                } else {
                                    eff_good_len
                                };
                                (best_len, best_dist) = hc_chain_search(
                                    w, prev, pos, cur, stored, cutoff, tag, best_len, best_dist,
                                    chain_lim, cur_good, nice, max_l,
                                );
                            }
                        }
                    }
                    hc_resolve_ht3(
                        w,
                        pos,
                        stored,
                        min_stored,
                        c3_raw,
                        scan4,
                        want_ht3,
                        &mut best_len,
                        &mut best_dist,
                    );
                    if skewed {
                        hc_filter_match(w, pos, dom_byte, allow_len3, best_len, &mut best_dist);
                    }
                }

                let mlen = if best_dist == 0 {
                    0
                } else {
                    best_len.min(MAX_MATCH)
                };
                let mut emit_mlen = 0usize;
                let mut emit_pos = 0usize;
                let mut emit_dist = 0usize;
                let mut next_pos = pos;
                if have_prev
                    && !Self::lazy_win_better(mlen, min_len, best_dist, prev_len, prev_dist)
                {
                    emit_mlen = prev_len.min(MAX_MATCH);
                    emit_pos = pos - 1;
                    emit_dist = prev_dist;
                    next_pos = pos + emit_mlen - 1;
                }
                if emit_mlen == 0 {
                    let eff_lazy_cur = if allow_len3 && !skewed && match_ema >= 176 {
                        if ema_floor >= 176 {
                            match eff_chain {
                                4 => 16,
                                5 => 28,
                                _ => 48,
                            }
                        } else if match_ema >= 224 {
                            match eff_chain {
                                4 if cfg.max_chain < 7 => 8,
                                _ => 6,
                            }
                        } else {
                            match eff_chain {
                                4 if cfg.max_chain < 7 => 4,
                                _ => 5,
                            }
                        }
                    } else if allow_len3
                        && !skewed
                        && eff_chain <= 5
                        && misses
                            >= if (7..=8).contains(&cfg.max_chain) {
                                24
                            } else {
                                8
                            }
                    {
                        0
                    } else if allow_len3 && !skewed && eff_chain <= 5 {
                        if (eff_chain > 4 || cfg.max_chain >= 7)
                            && (dense_ema >= 112
                                || (dense_ema >= 72 && match_ema >= 56)
                                || ((7..=8).contains(&cfg.max_chain)
                                    && dense_ema >= 64
                                    && match_ema >= 48)
                                || ((7..=8).contains(&cfg.max_chain)
                                    && dense_ema >= 88
                                    && match_ema < 56))
                        {
                            if cfg.max_chain == 8 { 6 } else { 5 }
                        } else {
                            0
                        }
                    } else if allow_len3
                        && !skewed
                        && eff_chain >= 7
                        && match_ema < 176
                        && (dense_ema < 96 || (dense_ema < 112 && match_ema < 56))
                    {
                        if match_ema < 56 { 0 } else { 4 }
                    } else if !allow_len3 && !skewed && eff_chain <= 4 {
                        if dense_ema >= 48 || (dense_ema >= 32 && match_ema >= 32) {
                            eff_lazy
                        } else {
                            0
                        }
                    } else {
                        eff_lazy
                    };
                    if eff_lazy_cur > 0
                        && mlen >= min_lazy
                        && mlen < eff_lazy_cur
                        && pos + mlen < end
                    {
                        prev_len = mlen;
                        prev_dist = best_dist;
                        pos += 1;
                        continue;
                    }
                    if mlen >= min_len {
                        emit_mlen = mlen;
                        emit_pos = pos;
                        emit_dist = best_dist;
                        next_pos = pos + emit_mlen;
                    } else {
                        prev_len = 0;
                        misses += 1;
                        match_ema = match_ema.saturating_sub(2).max(ema_floor);
                        let step = hc_miss_step(
                            skewed,
                            misses,
                            match_ema,
                            dense_ema,
                            cfg.max_chain,
                            allow_len3,
                        );
                        dense_ema = dense_ema.saturating_sub((step as u32) * 2).max(ema_floor);
                        pos += step.min(span_end - pos);
                        continue;
                    }
                }
                if skewed || !allow_len3 || ema_floor >= 176 || emit_mlen >= 4 || emit_dist <= 512 {
                    misses = 0;
                }
                if emit_mlen >= 4 {
                    let gain = ((emit_mlen - 2).min(14) as u32) * 2;
                    dense_ema = (dense_ema + gain).min(256);
                } else {
                    dense_ema = dense_ema.saturating_sub(4).max(ema_floor);
                }
                if emit_mlen >= 7 {
                    let gain = ((emit_mlen - 6) as u32 * 3).min(48);
                    match_ema = (match_ema + gain).min(256);
                } else if emit_mlen <= 5 {
                    let dec = if emit_mlen <= 3 { 8 } else { 2 };
                    match_ema = match_ema.saturating_sub(dec).max(ema_floor);
                }
                let freqs320: &mut [u32; 320] = (&mut freqs[..320]).try_into().unwrap();
                record_match_seq(
                    w, emit_pos, next_emit, emit_mlen, emit_dist, seqs, &mut nseqs, freqs320, 16,
                );
                if emit_dist > 1 || emit_mlen <= 6 {
                    let ins_count = emit_mlen - usize::from(emit_pos != pos);
                    let eff_ins_cur = if allow_len3 && !skewed && match_ema >= 176 {
                        if ema_floor >= 176 {
                            match eff_chain {
                                4 => 10,
                                5 => 20,
                                _ => 40,
                            }
                        } else if match_ema >= 224 {
                            if eff_chain == 4 { 4 } else { 8 }
                        } else if eff_chain == 4 {
                            3
                        } else {
                            6
                        }
                    } else if allow_len3 && !skewed && eff_chain <= 5 {
                        if dense_ema >= 112 || (dense_ema >= 72 && match_ema >= 56) {
                            if eff_chain <= 4 && cfg.max_chain < 7 {
                                2
                            } else if (7..=8).contains(&cfg.max_chain)
                                && ((cfg.max_chain == 7 && dense_ema >= 88 && match_ema >= 56)
                                    || (cfg.max_chain == 8 && dense_ema >= 72 && match_ema >= 48))
                            {
                                if cfg.max_chain == 8 { 5 } else { 4 }
                            } else {
                                3
                            }
                        } else {
                            1
                        }
                    } else if allow_len3
                        && !skewed
                        && eff_chain >= 7
                        && match_ema < 176
                        && (dense_ema < 96 || (dense_ema < 112 && match_ema < 56))
                    {
                        if match_ema < 56 { 1 } else { 2 }
                    } else if !allow_len3
                        && !skewed
                        && far4_max >= MAX_WINDOW_SIZE
                        && eff_chain <= 4
                    {
                        if dense_ema >= 48 || (dense_ema >= 32 && match_ema >= 32) {
                            eff_insert
                        } else {
                            1
                        }
                    } else {
                        eff_insert
                    };
                    let ins3_cur = if allow_len3 && !skewed && match_ema >= 176 {
                        if ema_floor >= 176 {
                            match eff_chain {
                                4 => 1,
                                5 => 2,
                                _ => 3,
                            }
                        } else if match_ema >= 224 {
                            if eff_chain <= 5 { 2 } else { 1 }
                        } else {
                            usize::from(eff_chain <= 5)
                        }
                    } else if allow_len3
                        && !skewed
                        && ((cfg.max_chain >= 16 && (match_ema >= 176 || dense_ema >= 96))
                            || (cfg.max_chain > 7 && cfg.max_chain < 16 && dense_ema >= 112)
                            || (cfg.max_chain == 7 && dense_ema >= 112))
                    {
                        if cfg.max_chain >= 16 { 2 } else { 1 }
                    } else {
                        ins3_cap
                    };
                    let ins_end = (pos + ins_count.min(eff_ins_cur)).min(hash_limit);
                    let ins3_end = if ins3_cur > 0 {
                        (pos + ins_count.min(ins3_cur)).min(ins_end)
                    } else {
                        pos + 1
                    };
                    let mut prev_v4 = u32::from_le_bytes(w[pos..pos + 4].try_into().unwrap());
                    for p in (pos + 1)..ins3_end {
                        let v4 = u32::from_le_bytes(w[p..p + 4].try_into().unwrap());
                        if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                            continue;
                        }
                        prev_v4 = v4;
                        let st_p = ((p - base_w) + MAX_WINDOW_SIZE) as u16;
                        ht3[hash3_u24(v4 & 0x00FF_FFFF)] = st_p;
                        let (h4, tag) = hash4_hc_tag(v4);
                        prev[p & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                        ht4[h4] = (u32::from(st_p) << 16) | u32::from(tag);
                    }
                    for p in ins3_end.max(pos + 1)..ins_end {
                        let v4 = u32::from_le_bytes(w[p..p + 4].try_into().unwrap());
                        if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                            continue;
                        }
                        prev_v4 = v4;
                        let st_p = ((p - base_w) + MAX_WINDOW_SIZE) as u16;
                        let (h4, tag) = hash4_hc_tag(v4);
                        prev[p & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                        ht4[h4] = (u32::from(st_p) << 16) | u32::from(tag);
                    }
                    if emit_mlen > eff_ins_cur
                        && eff_chain > 5
                        && (cfg.max_chain != 7 || dense_ema >= 88 || skewed || ema_floor >= 176)
                    {
                        for p_extra in [
                            (pos + ins_count / 2).min(hash_limit.saturating_sub(1)),
                            (next_pos.saturating_sub(3)).min(hash_limit.saturating_sub(1)),
                            (next_pos.saturating_sub(2)).min(hash_limit.saturating_sub(1)),
                        ] {
                            if p_extra >= ins_end {
                                let v4 =
                                    u32::from_le_bytes(w[p_extra..p_extra + 4].try_into().unwrap());
                                if v4 != v4.rotate_right(8) {
                                    let st_p = ((p_extra - base_w) + MAX_WINDOW_SIZE) as u16;
                                    let (h4, tag) = hash4_hc_tag(v4);
                                    prev[p_extra & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                                    ht4[h4] = (u32::from(st_p) << 16) | u32::from(tag);
                                }
                            }
                        }
                    } else if emit_mlen > eff_ins_cur && next_pos >= 2 {
                        let p_extra = (next_pos - 2).min(hash_limit.saturating_sub(1));
                        if p_extra >= ins_end {
                            let v4 =
                                u32::from_le_bytes(w[p_extra..p_extra + 4].try_into().unwrap());
                            if v4 != v4.rotate_right(8) {
                                let st_p = ((p_extra - base_w) + MAX_WINDOW_SIZE) as u16;
                                let (h4, tag) = hash4_hc_tag(v4);
                                prev[p_extra & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                                ht4[h4] = (u32::from(st_p) << 16) | u32::from(tag);
                            }
                        }
                    }
                } else if next_pos > pos + 2 {
                    for p_last in [
                        (next_pos - 3).min(hash_limit.saturating_sub(1)),
                        (next_pos - 2).min(hash_limit.saturating_sub(1)),
                    ] {
                        if p_last > pos {
                            let v4 = u32::from_le_bytes(w[p_last..p_last + 4].try_into().unwrap());
                            if v4 != v4.rotate_right(8) {
                                let st_p = ((p_last - base_w) + MAX_WINDOW_SIZE) as u16;
                                if ins3_cap > 0 {
                                    ht3[hash3_u24(v4 & 0x00FF_FFFF)] = st_p;
                                }
                                let (h4, tag) = hash4_hc_tag(v4);
                                prev[p_last & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                                ht4[h4] = (u32::from(st_p) << 16) | u32::from(tag);
                            }
                        }
                    }
                }
                prev_len = 0;
                pos = next_pos;
                next_emit = pos;
            }
        }
        if pos < end {
            (base_w, next_emit, nseqs) = Self::tokenize_lazy_hc_tail(
                w, ht4, ht3, prev, seqs, freqs, allow_len3, min_len, pos, base_w, next_emit, nseqs,
            );
        }
        tally_literals(
            (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
            &w[next_emit..end],
        );
        let litrun = (end - next_emit) as u32;
        if (litrun > 0 || nseqs == 0) && nseqs < seqs.len() {
            seqs[nseqs] = MatchSeq::tail(litrun);
            nseqs += 1;
        }
        state.base_w = base_w;
        nseqs
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bt_collect_span(
        w: &[u8],
        start: usize,
        base_w: usize,
        mut i: usize,
        fast_span_limit: usize,
        allow_len3: bool,
        max_depth: usize,
        nice: usize,
        mut skip_left: usize,
        ht3: &mut [u32; HASH3_SIZE],
        ht4: &mut [u16; HASH4_BT_SIZE],
        bt: &mut [[u16; 2]; MAX_WINDOW_SIZE],
        match_offsets: &mut [u32],
        match_pool: &mut Vec<u32>,
        litlen_freq: &mut [u32; NUM_ACTIVE_LITLEN_SYMS],
    ) -> (usize, usize) {
        let nice_l = nice.min(MAX_MATCH);
        let skip_depth = if max_depth <= 12 { 2 } else { max_depth };
        while i < fast_span_limit {
            let pos = start + i;
            let pw: &[u8; MAX_MATCH] = w[pos..pos + MAX_MATCH].try_into().unwrap();
            let cur_off = pos - base_w;
            let min_stored = cur_off as u16;
            let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
            let cutoff = stored
                .saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16)
                .max(min_stored);

            if skip_left > 0 {
                let b0 = pw[0];
                let b1 = pw[1];
                let b2 = pw[2];
                if allow_len3 {
                    let (h3, tag3) = hash3_bytes_tag(b0, b1, b2);
                    ht3[h3 & (HASH3_SIZE - 1)] = (u32::from(stored) << 16) | u32::from(tag3);
                }
                let v4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
                let h4 = hash4_bt_u32(v4) & (HASH4_BT_SIZE - 1);
                let mut cur = ht4[h4];
                ht4[h4] = stored;
                let pos_slot = pos & (MAX_WINDOW_SIZE - 1);
                if cur <= cutoff || cur >= stored {
                    bt[pos_slot] = [0, 0];
                } else {
                    let mut left_is_right_branch = false;
                    let mut left_idx = pos_slot;
                    let mut right_is_right_branch = true;
                    let mut right_idx = pos_slot;
                    let mut match_len_left = 0usize;
                    let mut match_len_right = 0usize;
                    let mut spliced = false;
                    for _ in 0..skip_depth {
                        if cur <= cutoff || cur >= stored {
                            break;
                        }
                        let d = usize::from(stored - cur);
                        let cand = pos - d;
                        let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                        let cw: &[u8; MAX_MATCH] = w[cand..cand + MAX_MATCH].try_into().unwrap();
                        let l_start = match_len_left.min(match_len_right);
                        let l = if l_start == 0 {
                            let xor4 = u32::from_le_bytes(cw[..4].try_into().unwrap()) ^ v4;
                            if xor4 != 0 {
                                let m = (xor4.trailing_zeros() >> 3) as usize;
                                if cw[m] < pw[m] {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = m;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = m;
                                }
                                continue;
                            }
                            extend_match_258_from(pw, cw, 4)
                        } else {
                            let ca = cw[l_start];
                            let pa = pw[l_start];
                            if ca != pa {
                                if ca < pa {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = l_start;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = l_start;
                                }
                                continue;
                            }
                            extend_match_258_from(pw, cw, l_start + 1)
                        };
                        if l >= nice_l {
                            let [cl, cr] = bt[c_slot];
                            if l >= MAX_MATCH {
                                bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                bt[right_idx][usize::from(right_is_right_branch)] = cr;
                            } else if cw[l] < pw[l] {
                                bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                bt[right_idx][usize::from(right_is_right_branch)] = 0;
                            } else {
                                bt[left_idx][usize::from(left_is_right_branch)] = 0;
                                bt[right_idx][usize::from(right_is_right_branch)] = cr;
                            }
                            spliced = true;
                            break;
                        }
                        if cw[l] < pw[l] {
                            bt[left_idx][usize::from(left_is_right_branch)] = cur;
                            left_idx = c_slot;
                            left_is_right_branch = true;
                            cur = bt[c_slot][1];
                            match_len_left = l;
                        } else {
                            bt[right_idx][usize::from(right_is_right_branch)] = cur;
                            right_idx = c_slot;
                            right_is_right_branch = false;
                            cur = bt[c_slot][0];
                            match_len_right = l;
                        }
                    }
                    if !spliced {
                        bt[left_idx][usize::from(left_is_right_branch)] = 0;
                        bt[right_idx][usize::from(right_is_right_branch)] = 0;
                    }
                }
                skip_left -= 1;
                i += 1;
                continue;
            }

            let pool_start = match_pool.len();
            match_offsets[i] = pool_start as u32;
            let b0 = pw[0];
            litlen_freq[usize::from(b0)] += 1;
            let mut best_l = MIN_MATCH - 1;
            let mut best_d = 0usize;
            let v4 = u32::from_le_bytes(pw[..4].try_into().unwrap());
            let mut local = [0u32; 64];
            let mut n_local = 0usize;

            if v4 == v4.rotate_right(8) && pos > start && w[pos - 1] == b0 {
                let pat = u64::from_ne_bytes([b0; 8]);
                let mut rle_l = 4usize;
                while rle_l + 8 <= MAX_MATCH {
                    let v8 = u64::from_le_bytes(pw[rle_l..rle_l + 8].try_into().unwrap());
                    let diff = v8 ^ pat;
                    if diff != 0 {
                        rle_l += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    rle_l += 8;
                }
                while rle_l < MAX_MATCH && pw[rle_l] == b0 {
                    rle_l += 1;
                }
                if rle_l >= nice_l || rle_l == MAX_MATCH {
                    best_l = rle_l;
                    best_d = 1;
                }
            }

            let mut cand3_d = 0usize;
            if best_d == 0 {
                let b1 = pw[1];
                let b2 = pw[2];
                if allow_len3 {
                    let (h3, tag3) = hash3_bytes_tag(b0, b1, b2);
                    let c3 = ht3[h3 & (HASH3_SIZE - 1)];
                    ht3[h3 & (HASH3_SIZE - 1)] = (u32::from(stored) << 16) | u32::from(tag3);
                    let cand3_stored = (c3 >> 16) as u16;
                    if (c3 as u16) == tag3 && cand3_stored > min_stored && cand3_stored < stored {
                        let d3 = usize::from(stored - cand3_stored);
                        if d3 <= 16_384 && d3 <= pos {
                            let cand3 = pos - d3;
                            if w[cand3] == b0 && w[cand3 + 1] == b1 && w[cand3 + 2] == b2 {
                                let d3_sym = u32::from(fast_dist_sym(d3));
                                local[n_local] = (d3_sym << 23) | ((d3 - 1) as u32);
                                n_local += 1;
                                best_l = 3;
                                best_d = d3;
                                cand3_d = d3;
                            }
                        }
                    }
                }

                let h4 = hash4_bt_u32(v4) & (HASH4_BT_SIZE - 1);
                let mut cur = ht4[h4];
                ht4[h4] = stored;
                let pos_slot = pos & (MAX_WINDOW_SIZE - 1);
                if cur <= cutoff || cur >= stored {
                    bt[pos_slot] = [0, 0];
                } else {
                    let mut left_is_right_branch = false;
                    let mut left_idx = pos_slot;
                    let mut right_is_right_branch = true;
                    let mut right_idx = pos_slot;
                    let mut match_len_left = 0usize;
                    let mut match_len_right = 0usize;
                    let mut spliced = false;

                    for _ in 0..max_depth {
                        if cur <= cutoff || cur >= stored {
                            break;
                        }
                        let d = usize::from(stored - cur);
                        let cand = pos - d;
                        let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                        let cw: &[u8; MAX_MATCH] = w[cand..cand + MAX_MATCH].try_into().unwrap();
                        let l_start = match_len_left.min(match_len_right);
                        let l = if l_start == 0 {
                            let xor4 = u32::from_le_bytes(cw[..4].try_into().unwrap()) ^ v4;
                            if xor4 != 0 {
                                let m = (xor4.trailing_zeros() >> 3) as usize;
                                if cw[m] < pw[m] {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = m;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = m;
                                }
                                continue;
                            }
                            extend_match_258_from(pw, cw, 4)
                        } else {
                            let ca = cw[l_start];
                            let pa = pw[l_start];
                            if ca != pa {
                                if ca < pa {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = l_start;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = l_start;
                                }
                                continue;
                            }
                            extend_match_258_from(pw, cw, l_start + 1)
                        };
                        if l > best_l && l >= 4 {
                            if n_local < local.len() {
                                let d_sym = u32::from(fast_dist_sym(d));
                                local[n_local] =
                                    (d_sym << 23) | (((l - 3) as u32) << 15) | ((d - 1) as u32);
                                n_local += 1;
                            }
                            best_l = l;
                            best_d = d;
                            if l >= nice_l {
                                let [cl, cr] = bt[c_slot];
                                if l >= MAX_MATCH {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                    bt[right_idx][usize::from(right_is_right_branch)] = cr;
                                } else if cw[l] < pw[l] {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                    bt[right_idx][usize::from(right_is_right_branch)] = 0;
                                } else {
                                    bt[left_idx][usize::from(left_is_right_branch)] = 0;
                                    bt[right_idx][usize::from(right_is_right_branch)] = cr;
                                }
                                spliced = true;
                                break;
                            }
                        }
                        if cw[l] < pw[l] {
                            bt[left_idx][usize::from(left_is_right_branch)] = cur;
                            left_idx = c_slot;
                            left_is_right_branch = true;
                            cur = bt[c_slot][1];
                            match_len_left = l;
                        } else {
                            bt[right_idx][usize::from(right_is_right_branch)] = cur;
                            right_idx = c_slot;
                            right_is_right_branch = false;
                            cur = bt[c_slot][0];
                            match_len_right = l;
                        }
                    }
                    if !spliced {
                        bt[left_idx][usize::from(left_is_right_branch)] = 0;
                        bt[right_idx][usize::from(right_is_right_branch)] = 0;
                    }
                }
            }

            if best_l >= nice_l || (best_d == 1 && best_l == MAX_MATCH) {
                let best_d_sym = u32::from(fast_dist_sym(best_d));
                match_pool.push(
                    (best_d_sym << 23) | (((best_l - 3) as u32) << 15) | ((best_d - 1) as u32),
                );
                for &lit_b in &pw[1..best_l] {
                    litlen_freq[usize::from(lit_b)] += 1;
                }
                let end_off = match_pool.len() as u32;
                match_offsets[i + 1..i + best_l].fill(end_off);
                if best_d == 1 {
                    i += best_l;
                } else {
                    skip_left = best_l - 1;
                    i += 1;
                }
            } else {
                let start_local = usize::from(cand3_d > 1024 && best_l >= 4 && max_depth <= 20);
                if n_local > start_local {
                    match_pool.extend_from_slice(&local[start_local..n_local]);
                }
                i += 1;
            }
        }
        (i, skip_left)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bt_collect_matches(
        state: &mut CompressorState,
        w: &[u8],
        start: usize,
        end: usize,
        allow_len3: bool,
        max_depth: usize,
        nice: usize,
        litlen_freq: &mut [u32; NUM_ACTIVE_LITLEN_SYMS],
    ) {
        let len = end - start;
        state.match_offsets.resize(len + 1, 0);
        state.match_pool.clear();
        state.match_pool.reserve(len * 2);

        let mut skip_left = 0usize;
        let mut i = 0usize;
        while i < len {
            let pos = start + i;
            while pos - state.base_w >= REBASE_STEP {
                state.rebase_bt();
            }
            let base_w = state.base_w;
            let span_limit = len.min(i + (REBASE_STEP - (pos - base_w)));
            let fast_span_limit = span_limit.min(len.saturating_sub(MAX_MATCH));
            let ht3: &mut [u32; HASH3_SIZE] =
                (&mut state.ht3_u32[..HASH3_SIZE]).try_into().unwrap();
            let ht4: &mut [u16; HASH4_BT_SIZE] =
                (&mut state.ht4_hc[..HASH4_BT_SIZE]).try_into().unwrap();
            let bt: &mut [[u16; 2]; MAX_WINDOW_SIZE] =
                (&mut state.bt_child[..MAX_WINDOW_SIZE]).try_into().unwrap();

            if i < fast_span_limit {
                (i, skip_left) = Self::bt_collect_span(
                    w,
                    start,
                    base_w,
                    i,
                    fast_span_limit,
                    allow_len3,
                    max_depth,
                    nice,
                    skip_left,
                    ht3,
                    ht4,
                    bt,
                    &mut state.match_offsets[..=len],
                    &mut state.match_pool,
                    litlen_freq,
                );
            }

            let skip_depth = if max_depth <= 12 { 2 } else { max_depth };
            while i < span_limit {
                let pos = start + i;
                if skip_left > 0 {
                    if pos + 3 < end {
                        let cur_off = pos - base_w;
                        let min_stored = cur_off as u16;
                        let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                        let cutoff = stored
                            .saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16)
                            .max(min_stored);
                        let b0 = w[pos];
                        let b1 = w[pos + 1];
                        let b2 = w[pos + 2];
                        if allow_len3 {
                            let (h3, tag3) = hash3_bytes_tag(b0, b1, b2);
                            ht3[h3 & (HASH3_SIZE - 1)] =
                                (u32::from(stored) << 16) | u32::from(tag3);
                        }
                        let v4 = u32::from_le_bytes([b0, b1, b2, w[pos + 3]]);
                        let h4 = hash4_bt_u32(v4) & (HASH4_BT_SIZE - 1);
                        let mut cur = ht4[h4];
                        ht4[h4] = stored;
                        let pos_slot = pos & (MAX_WINDOW_SIZE - 1);
                        if cur <= cutoff || cur >= stored {
                            bt[pos_slot] = [0, 0];
                        } else {
                            let max_l = (len - i).min(MAX_MATCH);
                            let nice_l = nice.min(max_l);
                            let mut left_is_right_branch = false;
                            let mut left_idx = pos_slot;
                            let mut right_is_right_branch = true;
                            let mut right_idx = pos_slot;
                            let mut match_len_left = 0usize;
                            let mut match_len_right = 0usize;
                            let mut spliced = false;
                            for _ in 0..skip_depth {
                                if cur <= cutoff || cur >= stored {
                                    break;
                                }
                                let d = usize::from(stored - cur);
                                let cand = pos - d;
                                let l_start = match_len_left.min(match_len_right);
                                let l = extend_match_len(w, pos, cand, max_l, l_start);
                                if l >= nice_l {
                                    if l >= MAX_MATCH {
                                        let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                                        let [cl, cr] = bt[c_slot];
                                        bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                        bt[right_idx][usize::from(right_is_right_branch)] = cr;
                                        spliced = true;
                                    }
                                    break;
                                }
                                let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                                if w[cand + l] < w[pos + l] {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = l;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = l;
                                }
                            }
                            if !spliced {
                                bt[left_idx][usize::from(left_is_right_branch)] = 0;
                                bt[right_idx][usize::from(right_is_right_branch)] = 0;
                            }
                        }
                    }
                    skip_left -= 1;
                    i += 1;
                    continue;
                }
                let pool_start = state.match_pool.len();
                state.match_offsets[i] = pool_start as u32;
                let b0 = w[pos];
                litlen_freq[usize::from(b0)] += 1;
                let rem = len - i;
                let max_l = rem.min(MAX_MATCH);
                let mut best_l = MIN_MATCH - 1;
                let mut best_d = 0usize;

                if max_l >= 4
                    && pos > start
                    && w[pos - 1] == b0
                    && w[pos + 1] == b0
                    && w[pos + 2] == b0
                    && w[pos + 3] == b0
                {
                    let rle_l = extend_rle_fwd(w, pos, b0, max_l);
                    if rle_l >= nice || rle_l == max_l {
                        state.match_pool.push(((rle_l - 3) as u32) << 15);
                        best_l = rle_l;
                        best_d = 1;
                    }
                }

                if best_d == 0 && max_l >= MIN_MATCH && pos + 2 < end {
                    let cur_off = pos - base_w;
                    let min_stored = cur_off as u16;
                    let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                    let b1 = w[pos + 1];
                    let b2 = w[pos + 2];
                    if allow_len3 {
                        let (h3, tag3) = hash3_bytes_tag(b0, b1, b2);
                        let c3 = ht3[h3 & (HASH3_SIZE - 1)];
                        ht3[h3 & (HASH3_SIZE - 1)] = (u32::from(stored) << 16) | u32::from(tag3);
                        let cand3_stored = (c3 >> 16) as u16;
                        if (c3 as u16) == tag3 && cand3_stored > min_stored && cand3_stored < stored
                        {
                            let d3 = usize::from(stored - cand3_stored);
                            if d3 <= 16_384 && d3 <= pos {
                                let cand3 = pos - d3;
                                if w[cand3] == b0 && w[cand3 + 1] == b1 && w[cand3 + 2] == b2 {
                                    let d3_sym = u32::from(fast_dist_sym(d3));
                                    state.match_pool.push((d3_sym << 23) | ((d3 - 1) as u32));
                                    best_l = 3;
                                    best_d = d3;
                                }
                            }
                        }
                    }

                    if max_l >= 4 && pos + 3 < end {
                        let v4 = u32::from_le_bytes([b0, b1, b2, w[pos + 3]]);
                        let h4 = hash4_bt_u32(v4) & (HASH4_BT_SIZE - 1);
                        let mut cur = ht4[h4];
                        ht4[h4] = stored;
                        let pos_slot = pos & (MAX_WINDOW_SIZE - 1);
                        if cur <= min_stored || cur >= stored {
                            bt[pos_slot] = [0, 0];
                        } else {
                            let mut left_is_right_branch = false;
                            let mut left_idx = pos_slot;
                            let mut right_is_right_branch = true;
                            let mut right_idx = pos_slot;
                            let mut match_len_left = 0usize;
                            let mut match_len_right = 0usize;
                            let mut spliced = false;
                            let cutoff = stored
                                .saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16)
                                .max(min_stored);

                            for _ in 0..max_depth {
                                if cur <= cutoff || cur >= stored {
                                    break;
                                }
                                let d = usize::from(stored - cur);
                                let cand = pos - d;
                                let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                                let l_start = match_len_left.min(match_len_right);
                                let l = if l_start == 0 {
                                    let xor4 =
                                        u32::from_le_bytes(w[cand..cand + 4].try_into().unwrap())
                                            ^ v4;
                                    if xor4 != 0 {
                                        let m = (xor4.trailing_zeros() >> 3) as usize;
                                        if w[cand + m] < w[pos + m] {
                                            bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                            left_idx = c_slot;
                                            left_is_right_branch = true;
                                            cur = bt[c_slot][1];
                                            match_len_left = m;
                                        } else {
                                            bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                            right_idx = c_slot;
                                            right_is_right_branch = false;
                                            cur = bt[c_slot][0];
                                            match_len_right = m;
                                        }
                                        continue;
                                    }
                                    extend_match_len(w, pos, cand, max_l, 4)
                                } else {
                                    let ca = w[cand + l_start];
                                    let pa = w[pos + l_start];
                                    if ca != pa {
                                        if ca < pa {
                                            bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                            left_idx = c_slot;
                                            left_is_right_branch = true;
                                            cur = bt[c_slot][1];
                                            match_len_left = l_start;
                                        } else {
                                            bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                            right_idx = c_slot;
                                            right_is_right_branch = false;
                                            cur = bt[c_slot][0];
                                            match_len_right = l_start;
                                        }
                                        continue;
                                    }
                                    extend_match_len(w, pos, cand, max_l, l_start + 1)
                                };
                                if l > best_l && l >= 4 {
                                    let d_sym = u32::from(fast_dist_sym(d));
                                    state.match_pool.push(
                                        (d_sym << 23) | (((l - 3) as u32) << 15) | ((d - 1) as u32),
                                    );
                                    best_l = l;
                                    best_d = d;
                                    if l >= MAX_MATCH {
                                        let [cl, cr] = bt[c_slot];
                                        bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                        bt[right_idx][usize::from(right_is_right_branch)] = cr;
                                        spliced = true;
                                        break;
                                    }
                                    if l >= max_l {
                                        break;
                                    }
                                    if l >= nice {
                                        let [cl, cr] = bt[c_slot];
                                        if w[cand + l] < w[pos + l] {
                                            bt[left_idx][usize::from(left_is_right_branch)] = cl;
                                            bt[right_idx][usize::from(right_is_right_branch)] = 0;
                                        } else {
                                            bt[left_idx][usize::from(left_is_right_branch)] = 0;
                                            bt[right_idx][usize::from(right_is_right_branch)] = cr;
                                        }
                                        spliced = true;
                                        break;
                                    }
                                }
                                if w[cand + l] < w[pos + l] {
                                    bt[left_idx][usize::from(left_is_right_branch)] = cur;
                                    left_idx = c_slot;
                                    left_is_right_branch = true;
                                    cur = bt[c_slot][1];
                                    match_len_left = l;
                                } else {
                                    bt[right_idx][usize::from(right_is_right_branch)] = cur;
                                    right_idx = c_slot;
                                    right_is_right_branch = false;
                                    cur = bt[c_slot][0];
                                    match_len_right = l;
                                }
                            }
                            if !spliced {
                                bt[left_idx][usize::from(left_is_right_branch)] = 0;
                                bt[right_idx][usize::from(right_is_right_branch)] = 0;
                            }
                        }
                    }
                }

                if best_l >= nice || (best_d == 1 && best_l == max_l && best_l >= 4) {
                    let best_d_sym = u32::from(fast_dist_sym(best_d));
                    state.match_pool.truncate(pool_start);
                    state.match_pool.push(
                        (best_d_sym << 23) | (((best_l - 3) as u32) << 15) | ((best_d - 1) as u32),
                    );
                    for &lit_b in &w[pos + 1..pos + best_l] {
                        litlen_freq[usize::from(lit_b)] += 1;
                    }
                    let end_off = state.match_pool.len() as u32;
                    state.match_offsets[i + 1..i + best_l].fill(end_off);
                    if best_d == 1 {
                        i += best_l;
                    } else {
                        skip_left = best_l - 1;
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
        }
        state.match_offsets[len] = state.match_pool.len() as u32;
    }

    #[inline(never)]
    fn tokenize_near_optimal(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        cfg: FastLevelCfg,
    ) {
        let len = end - start;
        let w = &win[..end];
        let mut litlen_freq = [0u32; NUM_ACTIVE_LITLEN_SYMS];
        let (min_len, _) = choose_match_min_length(&win[start..end], cfg.max_chain);
        let allow_len3 = min_len <= 3;
        let (dom_opt, mild_skew) = dominant_literal_byte(&win[start..end]);
        let skew_or_dom = dom_opt.is_some() || mild_skew;
        let (max_depth, nice) = if cfg.max_chain == 17 && !skew_or_dom {
            (15, cfg.nice_len)
        } else {
            (cfg.max_chain, cfg.nice_len)
        };

        Self::bt_collect_matches(
            state,
            w,
            start,
            end,
            allow_len3,
            max_depth,
            nice,
            &mut litlen_freq,
        );

        litlen_freq[END_OF_BLOCK] = 1;
        compute_huffman_lengths(
            &litlen_freq,
            MAX_BITS,
            &mut state.litlen_lens,
            &mut state.emit.huffman,
        );
        for sym in 0..=END_OF_BLOCK {
            let l = state.litlen_lens[sym];
            let bits = if l == 0 { 11 } else { u32::from(l).max(3) };
            state.litlen_cost[sym] = bits << 4;
        }
        for (dst, &len_b) in state.litlen_cost[257..NUM_ACTIVE_LITLEN_SYMS]
            .iter_mut()
            .zip(&FIXED_LITLEN_LENS[257..NUM_ACTIVE_LITLEN_SYMS])
        {
            *dst = u32::from(len_b.saturating_sub(2)) << 4;
        }
        for (dst, &d_ex) in state.dist_sym_cost[..NUM_ACTIVE_DIST_SYMS]
            .iter_mut()
            .zip(&DIST_EXTRA[..NUM_ACTIVE_DIST_SYMS])
        {
            *dst = (3 + u32::from(d_ex)) << 4;
        }
        for (dst, &sym_code) in state.len_cost[3..=258].iter_mut().zip(&LEN_TO_SYM[3..=258]) {
            let l_sym = usize::from(sym_code);
            *dst = state.litlen_cost[l_sym] + (u32::from(LENGTH_EXTRA[l_sym - 257]) << 4);
        }

        state.dp.clear();
        state.dp.resize(
            len + 1,
            DpNode {
                cost: u32::MAX,
                len: 0,
                dist: 0,
            },
        );
        state.dp[0].cost = 0;

        let dp = &mut state.dp[..=len];
        let match_offsets = &state.match_offsets[..=len];
        let match_pool = &state.match_pool[..];
        let litlen_cost = &state.litlen_cost;
        let dist_sym_cost = &state.dist_sym_cost;
        let len_cost = &state.len_cost;

        let mut cur_i = 0usize;
        while cur_i < len {
            let cur_cost = dp[cur_i].cost;
            let m_start = match_offsets[cur_i] as usize;
            let m_end = match_offsets[cur_i + 1] as usize;
            if m_end == m_start + 1 {
                let packed = match_pool[m_start];
                let mlen = ((packed >> 15) & 0xFF) as usize + 3;
                if mlen >= nice || (cur_i + mlen == len && packed.trailing_zeros() >= 15) {
                    let d_sym = (packed >> 23) as usize;
                    let d = (packed & 0x7FFF) as usize + 1;
                    let total_c = cur_cost + dist_sym_cost[d_sym] + len_cost[mlen];
                    if total_c < dp[cur_i + mlen].cost {
                        dp[cur_i + mlen] = DpNode {
                            cost: total_c,
                            len: mlen as u16,
                            dist: d as u16,
                        };
                    }
                    cur_i += mlen;
                    continue;
                }
            }
            let lit_c = cur_cost + litlen_cost[usize::from(w[start + cur_i])];
            if lit_c < dp[cur_i + 1].cost {
                dp[cur_i + 1] = DpNode {
                    cost: lit_c,
                    len: 1,
                    dist: 0,
                };
            }

            if m_end > m_start {
                let dp_w = &mut dp[cur_i..];
                let mut prev_mlen = MIN_MATCH - 1;
                for &packed in &match_pool[m_start..m_end] {
                    let d_sym = (packed >> 23) as usize;
                    let mlen = ((packed >> 15) & 0xFF) as usize + 3;
                    let d = (packed & 0x7FFF) as usize + 1;
                    let base_c = cur_cost + dist_sym_cost[d_sym];
                    let len_cap = mlen.min(dp_w.len() - 1).min(MAX_MATCH);
                    for k in (prev_mlen + 1)..=len_cap {
                        let total_c = base_c + len_cost[k];
                        if total_c < dp_w[k].cost {
                            dp_w[k] = DpNode {
                                cost: total_c,
                                len: k as u16,
                                dist: d as u16,
                            };
                        }
                    }
                    prev_mlen = mlen;
                }
            }
            cur_i += 1;
        }

        state.seqs.clear();
        state.seqs.push(MatchSeq::tail(0));
        let mut cursor = len;
        let mut run = 0u32;
        while cursor > 0 {
            let node = dp[cursor];
            let step = usize::from(node.len);
            if node.dist == 0 {
                run += 1;
                cursor -= 1;
            } else {
                state.seqs.last_mut().unwrap().litrun = run;
                run = 0;
                state
                    .seqs
                    .push(MatchSeq::new(0, step, usize::from(node.dist)));
                cursor -= step;
            }
        }
        state.seqs.last_mut().unwrap().litrun = run;
        state.seqs.reverse();
    }

    #[inline(never)]
    fn emit_single_block(
        state: &mut CompressorState,
        input: &[u8],
        start: usize,
        end: usize,
        bfinal: bool,
        writer: &mut FastBitWriter<'_>,
    ) {
        let mut litlen_freq = [0u32; NUM_ACTIVE_LITLEN_SYMS];
        let mut dist_freq = [0u32; NUM_ACTIVE_DIST_SYMS];
        let mut bpos = start;
        for &seq in &state.seqs {
            let lr = seq.litrun as usize;
            tally_literals(&mut litlen_freq, &input[bpos..bpos + lr]);
            bpos += lr;
            if seq.dist != 0 {
                let len = usize::from(seq.len_m3) + MIN_MATCH;
                litlen_freq[usize::from(LEN_TO_SYM[len])] += 1;
                dist_freq[usize::from(seq.d_sym)] += 1;
                bpos += len;
            }
        }
        emit_block_fast(
            writer,
            &input[start..end],
            &state.seqs,
            &litlen_freq,
            &dist_freq,
            bfinal,
            &mut state.emit,
        );
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_split_blocks(
        state: &mut CompressorState,
        total_seqs: usize,
        input: &[u8],
        start: usize,
        end: usize,
        is_last_chunk: bool,
        min_block_bytes: usize,
        segment_target_seqs: usize,
        hysteresis_q4: u64,
        writer: &mut FastBitWriter<'_>,
    ) {
        let chunk = &input[start..end];
        let mut byte_cursor = 0usize;
        let mut s_i = 0usize;
        let mut seg_total = 0usize;

        while s_i < total_seqs {
            let seg_byte_start = byte_cursor;
            let seg_seq_start = s_i;
            let mut litlen_freq = [0u32; NUM_ACTIVE_LITLEN_SYMS];
            let mut dist_freq = [0u32; NUM_ACTIVE_DIST_SYMS];
            while s_i < total_seqs
                && (s_i - seg_seq_start < segment_target_seqs
                    || byte_cursor - seg_byte_start < min_block_bytes)
            {
                let seq = state.seqs[s_i];
                let lr = seq.litrun as usize;
                if lr != 0 {
                    tally_literals(&mut litlen_freq, &chunk[byte_cursor..byte_cursor + lr]);
                    byte_cursor += lr;
                }
                if seq.dist != 0 {
                    let len = usize::from(seq.len_m3) + MIN_MATCH;
                    litlen_freq[usize::from(LEN_TO_SYM[len])] += 1;
                    dist_freq[usize::from(seq.d_sym)] += 1;
                    byte_cursor += len;
                }
                s_i += 1;
            }
            if byte_cursor - seg_byte_start < min_block_bytes && seg_total > 0 {
                let prev = &mut state.segments[seg_total - 1];
                prev.seq_end = s_i;
                prev.byte_end = start + byte_cursor;
                for (s, &v) in litlen_freq.iter().enumerate() {
                    prev.litlen_freq[s] += v;
                }
                for (s, &v) in dist_freq.iter().enumerate() {
                    prev.dist_freq[s] += v;
                }
                prev.est_q4 = fast_entropy_q4(
                    &prev.litlen_freq,
                    &prev.dist_freq,
                    prev.byte_end - prev.byte_start,
                );
                continue;
            }
            let est_q4 = fast_entropy_q4(&litlen_freq, &dist_freq, byte_cursor - seg_byte_start);
            if seg_total == state.segments.len() {
                state.segments.push(BlockSegment {
                    seq_start: seg_seq_start,
                    seq_end: s_i,
                    byte_start: start + seg_byte_start,
                    byte_end: start + byte_cursor,
                    litlen_freq,
                    dist_freq,
                    est_q4,
                });
            } else {
                let slot = &mut state.segments[seg_total];
                slot.seq_start = seg_seq_start;
                slot.seq_end = s_i;
                slot.byte_start = start + seg_byte_start;
                slot.byte_end = start + byte_cursor;
                slot.litlen_freq = litlen_freq;
                slot.dist_freq = dist_freq;
                slot.est_q4 = est_q4;
            }
            seg_total += 1;
        }

        let mut keep = 0usize;
        for next_idx in 1..seg_total {
            let merged_bytes = state.segments[next_idx].byte_end - state.segments[keep].byte_start;
            let (left, right) = state.segments.split_at_mut(next_idx);
            let keep_seg = &mut left[keep];
            let next_seg = &right[0];
            let merged_q4 = fast_entropy_q4_merged(
                &keep_seg.litlen_freq,
                &keep_seg.dist_freq,
                &next_seg.litlen_freq,
                &next_seg.dist_freq,
                merged_bytes,
            );
            let pair_q4 = keep_seg.est_q4 + next_seg.est_q4;
            if merged_q4 <= pair_q4 + hysteresis_q4 {
                keep_seg.seq_end = next_seg.seq_end;
                keep_seg.byte_end = next_seg.byte_end;
                for (s, &v) in next_seg.litlen_freq.iter().enumerate() {
                    keep_seg.litlen_freq[s] += v;
                }
                for (s, &v) in next_seg.dist_freq.iter().enumerate() {
                    keep_seg.dist_freq[s] += v;
                }
                keep_seg.est_q4 = merged_q4;
            } else {
                keep += 1;
                if keep != next_idx {
                    state.segments.swap(keep, next_idx);
                }
            }
        }
        let seg_count = keep + 1;

        for (s_idx, seg) in state.segments[..seg_count].iter().enumerate() {
            let bfinal = is_last_chunk && s_idx + 1 == seg_count;
            emit_block_fast(
                writer,
                &input[seg.byte_start..seg.byte_end],
                &state.seqs[seg.seq_start..seg.seq_end],
                &seg.litlen_freq,
                &seg.dist_freq,
                bfinal,
                &mut state.emit,
            );
        }
    }
}

/// Fast whole-buffer RFC 1950/1951/1952 decompressor using 11-bit primary multi-literal
/// + secondary Huffman decode lookup tables.
pub struct LibdeflateDecompressor {
    fast: Box<FastDecompLuts>,
    cl_lut: [u16; 128],
    sorted_syms: [u16; 288],
}

impl Default for LibdeflateDecompressor {
    fn default() -> Self {
        Self::new()
    }
}

impl LibdeflateDecompressor {
    /// Allocate reusable decode tables (`11`-bit `LitLen`, `9`-bit `Dist`, `7`-bit `CodeLen`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            fast: Box::new(FastDecompLuts::new()),
            cl_lut: [0u16; 128],
            sorted_syms: [0u16; 288],
        }
    }

    /// Decompress raw RFC 1951 DEFLATE `input` into `output`, returning decoded byte count.
    pub fn deflate_decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let res = self.deflate_decompress_ex(input, output)?;
        Ok(res.bytes_written)
    }

    /// Decompress raw RFC 1951 DEFLATE `input` into `output`, returning input & output byte counts.
    pub fn deflate_decompress_ex(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<DecompressResult> {
        self.decode_raw_slice(input, output)
    }

    /// Decompress raw RFC 1951 DEFLATE requiring decoded length to equal `output.len()` exactly.
    pub fn deflate_decompress_exact(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let res = self.deflate_decompress_ex(input, output)?;
        if res.bytes_written < output.len() {
            return Err(DeflateError::ShortOutput {
                expected: output.len(),
                actual: res.bytes_written,
            });
        }
        Ok(res.bytes_read)
    }

    /// Decompress RFC 1950 zlib `input` into `output`, returning decoded byte count.
    pub fn zlib_decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let res = self.zlib_decompress_ex(input, output)?;
        Ok(res.bytes_written)
    }

    /// Decompress RFC 1950 zlib `input` into `output`, returning input & output byte counts.
    pub fn zlib_decompress_ex(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<DecompressResult> {
        let (res, expected) = self.zlib_decode_core(input, output)?;
        let actual = adler32(1, &output[..res.bytes_written]);
        if actual != expected {
            return Err(DeflateError::CorruptStream(
                "zlib Adler-32 checksum mismatch",
            ));
        }
        Ok(res)
    }

    /// Decompress RFC 1950 zlib requiring decoded length to equal `output.len()` exactly.
    pub fn zlib_decompress_exact(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let (res, expected) = self.zlib_decode_core(input, output)?;
        if res.bytes_written < output.len() {
            return Err(DeflateError::ShortOutput {
                expected: output.len(),
                actual: res.bytes_written,
            });
        }
        let actual = adler32(1, &output[..res.bytes_written]);
        if actual != expected {
            return Err(DeflateError::CorruptStream(
                "zlib Adler-32 checksum mismatch",
            ));
        }
        Ok(res.bytes_read)
    }

    fn zlib_decode_core(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(DecompressResult, u32)> {
        if input.len() < 6 {
            return Err(DeflateError::CorruptStream("truncated zlib stream"));
        }
        let (_, fdict) = parse_zlib_header(input[0], input[1], Some(15))?;
        if fdict {
            return Err(DeflateError::NeedDictionary {
                adler32: u32::from_be_bytes([input[2], input[3], input[4], input[5]]),
            });
        }
        let payload_end = input.len() - 4;
        let res = self.decode_raw_slice(&input[2..payload_end], output)?;
        let trailer_off = 2 + res.bytes_read;
        let expected = u32::from_be_bytes([
            input[trailer_off],
            input[trailer_off + 1],
            input[trailer_off + 2],
            input[trailer_off + 3],
        ]);
        Ok((
            DecompressResult {
                bytes_read: trailer_off + 4,
                bytes_written: res.bytes_written,
            },
            expected,
        ))
    }

    /// Decompress first RFC 1952 gzip member from `input` into `output`, returning decoded byte count.
    pub fn gzip_decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let res = self.gzip_decompress_ex(input, output)?;
        Ok(res.bytes_written)
    }

    /// Decompress first RFC 1952 gzip member from `input` into `output`, returning byte counts.
    pub fn gzip_decompress_ex(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<DecompressResult> {
        let (res, expected_crc, expected_isize) = self.gzip_decode_core(input, output)?;
        let actual_crc = crc32(0, &output[..res.bytes_written]);
        if actual_crc != expected_crc {
            return Err(DeflateError::CorruptStream("gzip CRC-32 checksum mismatch"));
        }
        if expected_isize != (res.bytes_written as u32) {
            return Err(DeflateError::CorruptStream("gzip ISIZE length mismatch"));
        }
        Ok(res)
    }

    /// Decompress first RFC 1952 gzip member requiring decoded length to equal `output.len()`.
    pub fn gzip_decompress_exact(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        let (res, expected_crc, expected_isize) = self.gzip_decode_core(input, output)?;
        if res.bytes_written < output.len() {
            return Err(DeflateError::ShortOutput {
                expected: output.len(),
                actual: res.bytes_written,
            });
        }
        let actual_crc = crc32(0, &output[..res.bytes_written]);
        if actual_crc != expected_crc {
            return Err(DeflateError::CorruptStream("gzip CRC-32 checksum mismatch"));
        }
        if expected_isize != (res.bytes_written as u32) {
            return Err(DeflateError::CorruptStream("gzip ISIZE length mismatch"));
        }
        Ok(res.bytes_read)
    }

    fn gzip_decode_core(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(DecompressResult, u32, u32)> {
        let (_hdr, payload_off) = parse_gzip_header_slice(input)?;
        if input.len() < payload_off + 8 {
            return Err(DeflateError::CorruptStream("truncated gzip trailer"));
        }
        let payload_end = input.len() - 8;
        let res = self.decode_raw_slice(&input[payload_off..payload_end], output)?;
        let trailer_off = payload_off + res.bytes_read;
        let expected_crc = u32::from_le_bytes([
            input[trailer_off],
            input[trailer_off + 1],
            input[trailer_off + 2],
            input[trailer_off + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            input[trailer_off + 4],
            input[trailer_off + 5],
            input[trailer_off + 6],
            input[trailer_off + 7],
        ]);
        Ok((
            DecompressResult {
                bytes_read: trailer_off + 8,
                bytes_written: res.bytes_written,
            },
            expected_crc,
            expected_isize,
        ))
    }

    /// Decompress raw DEFLATE into a `Vec<u8>` bounded by `max_output_bytes`.
    pub fn deflate_decompress_to_vec(
        &mut self,
        input: &[u8],
        max_output_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut dec = crate::zlib::ZlibDecoder::new_raw()?;
        dec.decompress_to_vec_with_limit(input, Some(max_output_bytes))
    }

    /// Decompress zlib into a `Vec<u8>` bounded by `max_output_bytes`.
    pub fn zlib_decompress_to_vec(
        &mut self,
        input: &[u8],
        max_output_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut dec = crate::zlib::ZlibDecoder::new();
        dec.decompress_to_vec_with_limit(input, Some(max_output_bytes))
    }

    /// Decompress gzip into a `Vec<u8>` bounded by `max_output_bytes`.
    pub fn gzip_decompress_to_vec(
        &mut self,
        input: &[u8],
        max_output_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut dec = crate::zlib::ZlibDecoder::new_gzip()?;
        dec.decompress_to_vec_with_limit(input, Some(max_output_bytes))
    }

    #[cold]
    fn ensure_hdr_bits(
        input: &[u8],
        in_pos: &mut usize,
        bitbuf: &mut u64,
        bits: &mut u8,
        need: u8,
        msg: &'static str,
    ) -> Result<()> {
        *bitbuf &= mask64(u32::from(*bits & 63));
        while *bits < need {
            if *in_pos >= input.len() {
                return Err(DeflateError::CorruptStream(msg));
            }
            *bitbuf |= u64::from(input[*in_pos]) << *bits;
            *bits += 8;
            *in_pos += 1;
        }
        Ok(())
    }

    fn decode_raw_slice(&mut self, input: &[u8], output: &mut [u8]) -> Result<DecompressResult> {
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut bitbuf = 0u64;
        let mut bits = 0u8;

        loop {
            if bits < 3 {
                Self::ensure_hdr_bits(
                    input,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    3,
                    "truncated DEFLATE block header",
                )?;
            }
            let hdr = (bitbuf & 0x7) as u32;
            bitbuf >>= 3;
            bits -= 3;
            let bfinal = (hdr & 1) != 0;
            let btype = hdr >> 1;

            match btype {
                0 => {
                    let rem = bits & 7;
                    bits -= rem;
                    in_pos -= usize::from(bits >> 3);
                    bitbuf = 0;
                    bits = 0;
                    let Some(hdr_in) = input.get(in_pos..in_pos + 4) else {
                        return Err(DeflateError::CorruptStream("truncated stored block header"));
                    };
                    let len = u16::from_le_bytes([hdr_in[0], hdr_in[1]]);
                    let nlen = u16::from_le_bytes([hdr_in[2], hdr_in[3]]);
                    in_pos += 4;
                    if (len ^ nlen) != 0xFFFF {
                        return Err(DeflateError::CorruptStream("stored block length mismatch"));
                    }
                    let ulen = usize::from(len);
                    if out_pos + ulen > output.len() {
                        return Err(DeflateError::OutputBufferTooSmall);
                    }
                    let Some(src) = input.get(in_pos..in_pos + ulen) else {
                        return Err(DeflateError::CorruptStream(
                            "truncated stored block payload",
                        ));
                    };
                    output[out_pos..out_pos + ulen].copy_from_slice(src);
                    in_pos += ulen;
                    out_pos += ulen;
                }
                1 => {
                    let mut fst = FastDecompState {
                        in_pos,
                        out_pos,
                        bitbuf,
                        bits,
                    };
                    let hit_eob = decode_block_symbols_fast::<PackOne>(
                        &FAST_FIXED_LUTS,
                        input,
                        output,
                        &mut fst,
                    );
                    in_pos = fst.in_pos;
                    out_pos = fst.out_pos;
                    bitbuf = fst.bitbuf;
                    bits = fst.bits;
                    if !hit_eob {
                        if bits >= 0xFD {
                            return Err(fast_loop_err(bits - 0xFB));
                        }
                        Self::decode_block_symbols_tail(
                            &FAST_FIXED_LUTS,
                            input,
                            &mut in_pos,
                            output,
                            &mut out_pos,
                            &mut bitbuf,
                            &mut bits,
                        )?;
                    }
                }
                2 => {
                    if bits < 14 {
                        Self::ensure_hdr_bits(
                            input,
                            &mut in_pos,
                            &mut bitbuf,
                            &mut bits,
                            14,
                            "truncated dynamic block header",
                        )?;
                    }
                    let dhdr = (bitbuf & 0x3FFF) as usize;
                    bitbuf >>= 14;
                    bits -= 14;
                    let hlit = (dhdr & 0x1F) + 257;
                    let hdist = ((dhdr >> 5) & 0x1F) + 1;
                    let hclen = ((dhdr >> 10) & 0x0F) + 4;
                    if hlit > NUM_ACTIVE_LITLEN_SYMS {
                        return Err(DeflateError::CorruptStream("HLIT exceeds 286 codes"));
                    }
                    let mut cl_lens = [0u8; NUM_CL_SYMS];
                    if bits < 57 {
                        bitbuf &= mask64(u32::from(bits & 63));
                        if let Some(iq) = input.get(in_pos..in_pos + 8) {
                            let w = u64::from_le_bytes(iq.try_into().unwrap());
                            bitbuf |= w << (bits & 63);
                            in_pos += usize::from((63 - bits) >> 3);
                            bits |= 0x38;
                        }
                    }
                    for &cl_idx in &CL_ORDER[..hclen] {
                        if bits < 3 {
                            bitbuf &= mask64(u32::from(bits & 63));
                            if let Some(iq) = input.get(in_pos..in_pos + 8) {
                                let w = u64::from_le_bytes(iq.try_into().unwrap());
                                bitbuf |= w << (bits & 63);
                                in_pos += usize::from((63 - bits) >> 3);
                                bits |= 0x38;
                            } else {
                                Self::ensure_hdr_bits(
                                    input,
                                    &mut in_pos,
                                    &mut bitbuf,
                                    &mut bits,
                                    3,
                                    "truncated code-length alphabet",
                                )?;
                            }
                        }
                        cl_lens[cl_idx] = (bitbuf & 0x7) as u8;
                        bitbuf >>= 3;
                        bits -= 3;
                    }
                    bitbuf &= mask64(u32::from(bits & 63));
                    build_cl_fast7(&cl_lens, &mut self.cl_lut)?;

                    let total = hlit + hdist;
                    let mut lens = [0u8; NUM_ACTIVE_LITLEN_SYMS + NUM_DIST_SYMS];
                    let mut idx = 0usize;
                    while idx < total {
                        if bits < 16 {
                            bitbuf &= mask64(u32::from(bits & 63));
                            if let Some(iq) = input.get(in_pos..in_pos + 8) {
                                let w = u64::from_le_bytes(iq.try_into().unwrap());
                                bitbuf |= w << (bits & 63);
                                in_pos += usize::from((63 - bits) >> 3);
                                bits |= 0x38;
                            } else {
                                while bits < 16 && in_pos < input.len() {
                                    bitbuf |= u64::from(input[in_pos]) << bits;
                                    bits += 8;
                                    in_pos += 1;
                                }
                            }
                        }
                        let ce = self.cl_lut[(bitbuf & 0x7F) as usize];
                        let cl_b = (ce & 0xF) as u8;
                        if cl_b == 0 || bits < cl_b {
                            return Err(DeflateError::CorruptStream(
                                "truncated dynamic code lengths",
                            ));
                        }
                        let sym = (ce >> 8) as u8;
                        bitbuf >>= cl_b;
                        bits -= cl_b;
                        match sym {
                            0..=15 => {
                                lens[idx] = sym;
                                idx += 1;
                            }
                            16 => {
                                if idx == 0 {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat at index 0",
                                    ));
                                }
                                if bits < 2 {
                                    Self::ensure_hdr_bits(
                                        input,
                                        &mut in_pos,
                                        &mut bitbuf,
                                        &mut bits,
                                        2,
                                        "truncated repeat extra bits",
                                    )?;
                                }
                                let rep = 3 + ((bitbuf & 0x3) as usize);
                                bitbuf >>= 2;
                                bits -= 2;
                                if idx + rep > total {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat overflows table",
                                    ));
                                }
                                let val = lens[idx - 1];
                                lens[idx] = val;
                                lens[idx + 1] = val;
                                lens[idx + 2] = val;
                                if rep > 3 {
                                    lens[idx + 3] = val;
                                    if rep > 4 {
                                        lens[idx + 4] = val;
                                        if rep > 5 {
                                            lens[idx + 5] = val;
                                        }
                                    }
                                }
                                idx += rep;
                            }
                            17 => {
                                if bits < 3 {
                                    Self::ensure_hdr_bits(
                                        input,
                                        &mut in_pos,
                                        &mut bitbuf,
                                        &mut bits,
                                        3,
                                        "truncated zero repeat extra bits",
                                    )?;
                                }
                                let rep = 3 + ((bitbuf & 0x7) as usize);
                                bitbuf >>= 3;
                                bits -= 3;
                                if idx + rep > total {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat overflows table",
                                    ));
                                }
                                idx += rep;
                            }
                            _ => {
                                if bits < 7 {
                                    Self::ensure_hdr_bits(
                                        input,
                                        &mut in_pos,
                                        &mut bitbuf,
                                        &mut bits,
                                        7,
                                        "truncated long zero repeat extra bits",
                                    )?;
                                }
                                let rep = 11 + ((bitbuf & 0x7F) as usize);
                                bitbuf >>= 7;
                                bits -= 7;
                                if idx + rep > total {
                                    return Err(DeflateError::CorruptStream(
                                        "code length repeat overflows table",
                                    ));
                                }
                                idx += rep;
                            }
                        }
                    }
                    bitbuf &= mask64(u32::from(bits & 63));

                    let pack_lits = build_fast_table_mode(
                        true,
                        false,
                        &lens[..hlit],
                        &mut self.fast.ll_lut,
                        &mut self.sorted_syms,
                    )?;
                    build_fast_table_mode(
                        false,
                        true,
                        &lens[hlit..total],
                        &mut self.fast.d_lut,
                        &mut self.sorted_syms,
                    )?;
                    let mut fst = FastDecompState {
                        in_pos,
                        out_pos,
                        bitbuf,
                        bits,
                    };
                    let hit_eob = if pack_lits {
                        decode_block_symbols_fast::<PackTwo>(&self.fast, input, output, &mut fst)
                    } else {
                        decode_block_symbols_fast::<PackOne>(&self.fast, input, output, &mut fst)
                    };
                    in_pos = fst.in_pos;
                    out_pos = fst.out_pos;
                    bitbuf = fst.bitbuf;
                    bits = fst.bits;
                    if !hit_eob {
                        if bits >= 0xFD {
                            return Err(fast_loop_err(bits - 0xFB));
                        }
                        Self::decode_block_symbols_tail(
                            &self.fast,
                            input,
                            &mut in_pos,
                            output,
                            &mut out_pos,
                            &mut bitbuf,
                            &mut bits,
                        )?;
                    }
                }
                _ => return Err(DeflateError::CorruptStream("invalid DEFLATE block type")),
            }

            if bfinal {
                break;
            }
        }

        let back = usize::from(bits / 8);
        in_pos -= back;
        Ok(DecompressResult {
            bytes_read: in_pos,
            bytes_written: out_pos,
        })
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn try_read_fast_ll(
        ll_lut: &[u32; 3072],
        bitbuf: &mut u64,
        bits: &mut u8,
        input: &[u8],
        in_pos: &mut usize,
    ) -> Option<u32> {
        loop {
            let e = ll_lut[(*bitbuf & 0x7FF) as usize];
            if (e & 0xE000_0000) != 0x4000_0000 {
                let len = if e.cast_signed() < 0 {
                    if (e & 0x4000_0000) != 0 {
                        ((e >> 24) & 0xF) as u8
                    } else {
                        (e & 0xF) as u8
                    }
                } else if (e & 0x2000_0000) != 0 {
                    (e & 0xF) as u8
                } else {
                    let extra = 63u8.wrapping_sub(((e >> 8) & 0xFF) as u8);
                    (e & 0xFF) as u8 - extra
                };
                if *bits >= len {
                    *bitbuf >>= len;
                    *bits -= len;
                    return Some(e);
                }
            } else if *bits > 11 {
                let sub_off = ((e >> 16) & 0x1FFF) as usize;
                let sub_bits = (e >> 8) & 0xF;
                let sub_e = ll_lut[sub_off + (((*bitbuf >> 11) & mask64(sub_bits)) as usize)];
                let len = if sub_e.cast_signed() < 0 || (sub_e & 0x2000_0000) != 0 {
                    (sub_e & 0xF) as u8
                } else {
                    let extra = 63u8.wrapping_sub(((sub_e >> 8) & 0xFF) as u8);
                    (sub_e & 0xFF) as u8 - extra
                };
                if *bits >= len {
                    *bitbuf >>= len;
                    *bits -= len;
                    return Some(sub_e);
                }
            }
            if *in_pos >= input.len() {
                return None;
            }
            *bitbuf |= u64::from(input[*in_pos]) << *bits;
            *bits += 8;
            *in_pos += 1;
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn try_read_fast_dist(
        d_lut: &[u32; 2048],
        bitbuf: &mut u64,
        bits: &mut u8,
        input: &[u8],
        in_pos: &mut usize,
    ) -> Option<u32> {
        loop {
            let e = d_lut[(*bitbuf & FAST_DIST_LUT_MASK) as usize];
            if (e & 0xC000_0000) != 0x8000_0000 {
                let len = if (e & 0xC000_0000) == 0xC000_0000 {
                    (e & 0xF) as u8
                } else {
                    let extra = 63u8.wrapping_sub(((e >> 8) & 0xFF) as u8);
                    (e & 0xFF) as u8 - extra
                };
                if *bits >= len {
                    *bitbuf >>= len;
                    *bits -= len;
                    return Some(e);
                }
            } else if usize::from(*bits) > FAST_DIST_LUT_BITS {
                let sub_off = ((e >> 16) & 0x1FFF) as usize;
                let sub_bits = (e >> 8) & 0xF;
                let sub_e = d_lut
                    [sub_off + (((*bitbuf >> FAST_DIST_LUT_BITS) & mask64(sub_bits)) as usize)];
                let len = if (sub_e & 0xC000_0000) == 0xC000_0000 {
                    (sub_e & 0xF) as u8
                } else {
                    let extra = 63u8.wrapping_sub(((sub_e >> 8) & 0xFF) as u8);
                    (sub_e & 0xFF) as u8 - extra
                };
                if *bits >= len {
                    *bitbuf >>= len;
                    *bits -= len;
                    return Some(sub_e);
                }
            }
            if *in_pos >= input.len() {
                return None;
            }
            *bitbuf |= u64::from(input[*in_pos]) << *bits;
            *bits += 8;
            *in_pos += 1;
        }
    }

    #[inline(never)]
    fn decode_block_symbols_tail(
        fast: &FastDecompLuts,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
        bitbuf: &mut u64,
        bits: &mut u8,
    ) -> Result<()> {
        let mut ip = *in_pos;
        let mut op = *out_pos;
        let mut bb = *bitbuf & mask64(u32::from(*bits & 63));
        let mut b = *bits;
        // Exact boundary tail loop: check output capacity BEFORE validating distance/extra bits.
        loop {
            let entry = Self::try_read_fast_ll(&fast.ll_lut, &mut bb, &mut b, input, &mut ip)
                .ok_or(DeflateError::CorruptStream(
                    "unexpected EOF in DEFLATE block",
                ))?;
            if entry.cast_signed() < 0 {
                if op >= output.len() {
                    return Err(DeflateError::OutputBufferTooSmall);
                }
                output[op] = ((entry >> 8) & 0xFF) as u8;
                op += 1;
            } else if (entry & 0x2000_0000) != 0 {
                if (entry & 0x1000_0000) != 0 {
                    return Err(DeflateError::CorruptStream("invalid literal/length symbol"));
                }
                *in_pos = ip;
                *out_pos = op;
                *bitbuf = bb & mask64(u32::from(b & 63));
                *bits = b;
                return Ok(());
            } else {
                let lextra = 63u8.wrapping_sub(((entry >> 8) & 0xFF) as u8);
                while b < lextra {
                    if ip >= input.len() {
                        return Err(DeflateError::CorruptStream(
                            "unexpected EOF reading length extra bits",
                        ));
                    }
                    bb |= u64::from(input[ip]) << b;
                    b += 8;
                    ip += 1;
                }
                let mlen =
                    ((entry >> 16) as usize) + ((bb & mask64(u32::from(lextra) & 15)) as usize);
                bb >>= lextra;
                b -= lextra;

                if op + mlen > output.len() {
                    return Err(DeflateError::OutputBufferTooSmall);
                }

                let de = Self::try_read_fast_dist(&fast.d_lut, &mut bb, &mut b, input, &mut ip)
                    .ok_or(DeflateError::CorruptStream(
                        "unexpected EOF reading distance symbol",
                    ))?;
                if (de & 0xC000_0000) == 0xC000_0000 {
                    return Err(DeflateError::CorruptStream("invalid distance symbol"));
                }
                let dextra = 63u8.wrapping_sub(((de >> 8) & 0xFF) as u8);
                while b < dextra {
                    if ip >= input.len() {
                        return Err(DeflateError::CorruptStream(
                            "unexpected EOF reading distance extra bits",
                        ));
                    }
                    bb |= u64::from(input[ip]) << b;
                    b += 8;
                    ip += 1;
                }
                let dist = ((de >> 16) as usize) + ((bb & mask64(u32::from(dextra) & 15)) as usize);
                bb >>= dextra;
                b -= dextra;

                if dist > op || dist > MAX_WINDOW_SIZE {
                    return Err(DeflateError::CorruptStream(
                        "distance exceeds decoded output",
                    ));
                }
                copy_match_in_slice(output, op, dist, mlen);
                op += mlen;
            }
        }
    }
}

#[cfg(test)]
mod fast_dispatch_tests {
    use super::*;

    #[test]
    fn fast_loop_scalar_fallback_and_reenter() {
        let mut luts = Box::new(FastDecompLuts {
            ll_lut: [0; 3072],
            d_lut: [0; 2048],
        });
        let mut bw_sym = Bw::default();
        let mut expected = Vec::new();
        // 1. `Tree A`: `pack2 = true` + `copy_mode = 1` (`wl >= 26%`, `wl19 < 26%`), exercising every match arm.
        let mut ll_a = [0u8; 286];
        for s in [b'A' as usize, b'B' as usize, b'C' as usize, 257, 265] {
            ll_a[s] = 3;
        }
        for s in [
            b'D' as usize,
            b'E' as usize,
            b'F' as usize,
            b'G' as usize,
            256,
            285,
        ] {
            ll_a[s] = 4;
        }
        let mut d_a = [0u8; 30];
        d_a[0] = 2; // dist 1
        d_a[4] = 2; // dist 5..6 (1 extra)
        d_a[8] = 3; // dist 17..24 (3 extra)
        d_a[10] = 3; // dist 33..48 (4 extra)
        d_a[1] = 3; // dist 2
        d_a[2] = 3; // dist 3
        let mut ll_a_c = [0u16; 286];
        let mut d_a_c = [0u16; 30];
        build_canonical_codes(&ll_a, &mut ll_a_c);
        build_canonical_codes(&d_a, &mut d_a_c);

        let alpha = b"ABCDEFG";
        for k in 0..64usize {
            let b = alpha[k % alpha.len()];
            expected.push(b);
            bw_sym.push(u32::from(ll_a_c[usize::from(b)]), ll_a[usize::from(b)]);
        }
        let mut emit_match = |sym: usize, mlen: usize, dsym: usize, dextra: u32, ddist: usize| {
            bw_sym.push(u32::from(ll_a_c[sym]), ll_a[sym]);
            if LENGTH_EXTRA[sym - 257] > 0 {
                bw_sym.push(0, LENGTH_EXTRA[sym - 257]);
            }
            bw_sym.push(u32::from(d_a_c[dsym]), d_a[dsym]);
            if DIST_EXTRA[dsym] > 0 {
                bw_sym.push(dextra, DIST_EXTRA[dsym]);
            }
            for _ in 0..mlen {
                let b = expected[expected.len() - ddist];
                expected.push(b);
            }
        };
        emit_match(285, 258, 10, 0, 33); // dist >= 32, mlen > 64
        emit_match(285, 258, 8, 0, 17); // dist in 8..31, mlen > 40
        emit_match(285, 258, 0, 0, 1); // dist == 1, mlen > 32
        emit_match(265, 11, 4, 0, 5); // dist in 4..7, mlen > 8
        emit_match(265, 11, 2, 0, 3); // dist < 4, mlen > dist+dist
        emit_match(285, 258, 2, 0, 3); // dist < 4, mlen > 32 -> long tail reenter
        for k in 0..620usize {
            let b = alpha[k % alpha.len()];
            expected.push(b);
            bw_sym.push(u32::from(ll_a_c[usize::from(b)]), ll_a[usize::from(b)]);
        }
        bw_sym.push(u32::from(ll_a_c[256]), ll_a[256]);
        let mut sym_padded = bw_sym.finish();
        sym_padded.resize(sym_padded.len() + 64, 0);

        build_fast_table(false, &ll_a, &mut luts.ll_lut).unwrap();
        build_fast_table(true, &d_a, &mut luts.d_lut).unwrap();
        let run_modes = |pk: bool, tbl: &FastDecompLuts, src: &[u8], exp: &[u8]| {
            let mut buf = vec![0u8; exp.len() + 640];
            for level in [tiff_simd::SimdLevel::Scalar, tiff_simd::SimdLevel::detect()] {
                let mut st = FastDecompState {
                    in_pos: 0,
                    out_pos: 0,
                    bitbuf: 0,
                    bits: 0,
                };
                buf.fill(0);
                let rc = if pk {
                    decode_block_symbols_fast_with_level::<PackTwo>(
                        level, tbl, src, &mut buf, &mut st,
                    )
                } else {
                    decode_block_symbols_fast_with_level::<PackOne>(
                        level, tbl, src, &mut buf, &mut st,
                    )
                };
                assert_eq!(rc, 1, "pk={pk} level={level:?}");
                assert_eq!(&buf[..st.out_pos], exp, "pk={pk} level={level:?}");
            }
        };
        run_modes(true, &luts, &sym_padded, &expected);

        let mut ll_np = [0u8; 286];
        for slot in &mut ll_np[b'A' as usize..b'A' as usize + 27] {
            *slot = 6;
        }
        for slot in &mut ll_np[b'a' as usize..b'a' as usize + 27] {
            *slot = 6;
        }
        for s in [256usize, 257, 265, 266, 285] {
            ll_np[s] = 5;
        }
        let mut ll_np_c = [0u16; 286];
        build_canonical_codes(&ll_np, &mut ll_np_c);
        let mut bw_np = Bw::default();
        let mut exp_np = Vec::new();
        for k in 0..64usize {
            let s = b'A' as usize + (k % 27);
            exp_np.push(s as u8);
            bw_np.push(u32::from(ll_np_c[s]), 6);
        }
        for &(sym, dsym, ddist, mlen) in &[
            (285usize, 10usize, 33usize, 258usize),
            (285, 8, 17, 258),
            (285, 0, 1, 258),
            (265, 4, 5, 11),
            (265, 2, 3, 11),
        ] {
            bw_np.push(u32::from(ll_np_c[sym]), 5);
            if LENGTH_EXTRA[sym - 257] > 0 {
                bw_np.push(0, LENGTH_EXTRA[sym - 257]);
            }
            bw_np.push(u32::from(d_a_c[dsym]), d_a[dsym]);
            if DIST_EXTRA[dsym] > 0 {
                bw_np.push(0, DIST_EXTRA[dsym]);
            }
            for _ in 0..mlen {
                let b = exp_np[exp_np.len() - ddist];
                exp_np.push(b);
            }
        }
        for k in 0..620usize {
            let s = b'A' as usize + (k % 27);
            exp_np.push(s as u8);
            bw_np.push(u32::from(ll_np_c[s]), 6);
        }
        bw_np.push(u32::from(ll_np_c[256]), 5);
        let mut sym_np_padded = bw_np.finish();
        sym_np_padded.resize(sym_np_padded.len() + 64, 0);
        assert!(!build_fast_table(false, &ll_np, &mut luts.ll_lut).unwrap());
        run_modes(false, &luts, &sym_np_padded, &exp_np);

        // Full dynamic block tests via `LibdeflateDecompressor`: Tree A (`pack2=true, mode=1`) and Tree B (`pack2=false, mode=1`).
        let raw_a = build_dyn_raw(&ll_a, &d_a, |bw, lc, dc| {
            for k in 0..64usize {
                let s = usize::from(alpha[k % alpha.len()]);
                bw.push(u32::from(lc[s]), ll_a[s]);
            }
            for &(sym, dsym) in &[
                (285usize, 10usize),
                (285, 8),
                (285, 0),
                (265, 4),
                (265, 2),
                (285, 2),
            ] {
                bw.push(u32::from(lc[sym]), ll_a[sym]);
                if LENGTH_EXTRA[sym - 257] > 0 {
                    bw.push(0, LENGTH_EXTRA[sym - 257]);
                }
                bw.push(u32::from(dc[dsym]), d_a[dsym]);
                if DIST_EXTRA[dsym] > 0 {
                    bw.push(0, DIST_EXTRA[dsym]);
                }
            }
            for k in 0..620usize {
                let s = usize::from(alpha[k % alpha.len()]);
                bw.push(u32::from(lc[s]), ll_a[s]);
            }
            bw.push(u32::from(lc[256]), ll_a[256]);
        });
        let mut ld = LibdeflateDecompressor::new();
        let mut out_a = vec![0u8; expected.len()];
        assert_eq!(
            ld.deflate_decompress(&raw_a, &mut out_a).unwrap(),
            expected.len()
        );
        assert_eq!(out_a, expected);
    }

    #[derive(Default)]
    struct Bw {
        buf: Vec<u8>,
        bb: u64,
        b: u8,
    }
    impl Bw {
        fn push(&mut self, val: u32, len: u8) {
            self.bb |= u64::from(val) << self.b;
            self.b += len;
            while self.b >= 8 {
                self.buf.push(self.bb as u8);
                self.bb >>= 8;
                self.b -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.b > 0 {
                self.buf.push(self.bb as u8);
            }
            self.buf
        }
    }

    fn build_dyn_raw(
        ll_lens: &[u8],
        d_lens: &[u8],
        emit: impl FnOnce(&mut Bw, &[u16], &[u16]),
    ) -> Vec<u8> {
        let cl_lens: [u8; 19] = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5];
        let mut cl_c = [0u16; 19];
        build_canonical_codes(&cl_lens, &mut cl_c);
        let mut lc = vec![0u16; ll_lens.len()];
        build_canonical_codes(ll_lens, &mut lc);
        let mut dc = vec![0u16; d_lens.len()];
        build_canonical_codes(d_lens, &mut dc);
        let mut bw = Bw::default();
        bw.push(0b101, 3);
        bw.push((ll_lens.len() - 257) as u32, 5);
        bw.push((d_lens.len() - 1) as u32, 5);
        bw.push(19 - 4, 4);
        for &s in &CL_ORDER {
            bw.push(u32::from(cl_lens[s]), 3);
        }
        for &l in ll_lens {
            let s = usize::from(l);
            bw.push(u32::from(cl_c[s]), cl_lens[s]);
        }
        for &l in d_lens {
            let s = usize::from(l);
            bw.push(u32::from(cl_c[s]), cl_lens[s]);
        }
        emit(&mut bw, &lc, &dc);
        bw.finish()
    }

    #[test]
    fn fast_loop_b_low_reentry_and_subtable_invalid() {
        // Trigger `b_low` (`status == 2` re-entry), `pack2=false, copy_mode=1`, subtable lits/EOB/invalid.
        let mut ll = [0u8; 286];
        ll[b'A' as usize] = 2;
        ll[b'O' as usize] = 2;
        ll[b'B' as usize] = 3;
        ll[b'C' as usize] = 3;
        ll[b'D' as usize] = 3;
        ll[b'E' as usize] = 4;
        ll[b'F' as usize] = 5;
        ll[b'G' as usize] = 6;
        ll[b'H' as usize] = 7;
        ll[b'I' as usize] = 8;
        ll[b'J' as usize] = 9;
        ll[b'K' as usize] = 10;
        ll[b'L' as usize] = 11;
        ll[b'M' as usize] = 12;
        ll[b'N' as usize] = 13;
        ll[256] = 14;
        ll[284] = 15; // mlen=227 + 5 extra
        ll[285] = 15; // completes Kraft sum = 1 exact

        let mut dl = [0u8; 30];
        dl[0] = 2;
        dl[9] = 2;
        dl[1] = 3;
        dl[2] = 3;
        dl[3] = 3;
        dl[4] = 4;
        dl[5] = 5;
        dl[6] = 6;
        dl[7] = 7;
        dl[28] = 8;
        dl[29] = 8; // dist=24577 + 13 extra

        let mut ld = LibdeflateDecompressor::new();
        for pad in 0..8usize {
            let mut exp = Vec::new();
            let raw = build_dyn_raw(&ll, &dl, |bw, lc, dc| {
                exp.resize(exp.len() + 33_000, b'A');
                for _ in 0..33_000 {
                    bw.push(u32::from(lc[b'A' as usize]), 2);
                }
                exp.resize(exp.len() + pad, b'E');
                for _ in 0..pad {
                    bw.push(u32::from(lc[b'E' as usize]), 4);
                }
                // 11-bit lit + 15+5 len + 8+13 dist (total 52 bits -> hits `b < 11` re-entry).
                exp.push(b'L');
                bw.push(u32::from(lc[b'L' as usize]), 11);
                bw.push(u32::from(lc[284]), 15);
                bw.push(0, 5);
                bw.push(u32::from(dc[29]), 8);
                bw.push(0, 13);
                for _ in 0..227 {
                    let b = exp[exp.len() - 24_577];
                    exp.push(b);
                }
                // Subtable literals (12b, 13b) + trailing literals + subtable EOB (14b).
                exp.push(b'M');
                bw.push(u32::from(lc[b'M' as usize]), 12);
                exp.push(b'N');
                bw.push(u32::from(lc[b'N' as usize]), 13);
                exp.resize(exp.len() + 600, b'A');
                for _ in 0..600 {
                    bw.push(u32::from(lc[b'A' as usize]), 2);
                }
                bw.push(u32::from(lc[256]), 14);
            });
            let mut out = vec![0u8; exp.len()];
            assert_eq!(ld.deflate_decompress(&raw, &mut out).unwrap(), exp.len());
            assert_eq!(out, exp);
        }

        assert_eq!(Bw::default().finish(), &[][..]);

        // Exercise all fast-loop subtable, invalid symbol, `dist > op`, and helper branches across `PackOne` & `PackTwo`.
        for use_p2 in [false, true] {
            let run_fast = |tbl: &FastDecompLuts, src: &[u8], st: &mut FastDecompState| -> u64 {
                let mut out_bad = vec![0u8; 1024];
                if use_p2 {
                    decode_block_symbols_fast_with_level::<PackTwo>(
                        tiff_simd::SimdLevel::detect(),
                        tbl,
                        src,
                        &mut out_bad,
                        st,
                    )
                } else {
                    decode_block_symbols_fast_with_level::<PackOne>(
                        tiff_simd::SimdLevel::detect(),
                        tbl,
                        src,
                        &mut out_bad,
                        st,
                    )
                }
            };
            let zeros = vec![0u8; 64];
            let lit_a = 0x8000_0000 | (u32::from(b'A') << 8) | 1;
            let mut tbl = Box::new(FastDecompLuts {
                ll_lut: [lit_a; 3072],
                d_lut: [0x0001_0001; 2048],
            });
            // Subtable invalid LL (`0x7000_0001`).
            tbl.ll_lut[0] = 0x4000_000B | (2048 << 16) | (1 << 8);
            tbl.ll_lut[2048] = 0x7000_0001;
            let mut st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl, &zeros, &mut st), 0);
            assert_eq!(st.bits, 0xFD);
            assert_eq!(
                fast_loop_err(st.bits - 0xFB),
                DeflateError::CorruptStream("invalid literal/length symbol")
            );
            // Subtable EOB (`0x6000_0001`) + subtable lit (`0x8000_0000`).
            tbl.ll_lut[2048] = 0x8000_0000 | (u32::from(b'Z') << 8) | 0x0C;
            tbl.ll_lut[0] = 0x4000_000B | (2048 << 16) | (1 << 8);
            // After sub_lit writes 'Z', next lookup sees ll_lut[..] == lit_a? Let's test subtable EOB cleanly:
            let mut tbl_eob = Box::new(FastDecompLuts {
                ll_lut: [lit_a; 3072],
                d_lut: [0x0001_0001; 2048],
            });
            tbl_eob.ll_lut[0] = 0x4000_000B | (2048 << 16) | (1 << 8);
            tbl_eob.ll_lut[2048] = 0x6000_000C;
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl_eob, &zeros, &mut st), 1);
            // Subtable literal followed by root EOB.
            tbl_eob.ll_lut[2048] = 0x8000_0000 | (u32::from(b'Z') << 8) | 0x0C;
            tbl_eob.ll_lut[1] = 0x6000_0001;
            let mut src_sub = vec![0u8; 64];
            src_sub[1] = 0x10; // at bit 12 -> low bit 1 selects ll_lut[1] = EOB!
            // Actually bit 11 is 0 (ll_lut[2048]); after consuming 12 bits, bit 12..23 is 1 -> src_sub[1] bit 4 = 1 -> 0x10!
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            let _ = run_fast(&tbl_eob, &src_sub, &mut st);
            // Root invalid LL (`0x7000_0001`), root EOB (`0x6000_0001`), d_lut root invalid (`0xC000_0001`),
            // d_lut subtable invalid (`0xC000_000A`), and `dist > op`.
            let mut tbl_err = Box::new(FastDecompLuts {
                ll_lut: [0x7000_0001; 3072],
                d_lut: [0x0001_0001; 2048],
            });
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl_err, &zeros, &mut st), 0);
            assert_eq!(st.bits, 0xFD);

            // Match entry (`len=3, no extra`, bit 31=0, bit 30=0, len_bits=1):
            tbl_err.ll_lut.fill(0x0003_3F01);
            // `dist > op` (`op == 0, dist == 1`).
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl_err, &zeros, &mut st), 0);
            assert_eq!(st.bits, 0xFF);
            // `d_lut` root invalid (`0xC000_0001`).
            tbl_err.d_lut.fill(0xC000_0001);
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl_err, &zeros, &mut st), 0);
            assert_eq!(st.bits, 0xFE);
            // `d_lut` subtable invalid (`0xC000_000A`).
            tbl_err.d_lut[0] = 0x8000_0000 | (512 << 16) | (1 << 8);
            tbl_err.d_lut[512] = 0xC000_000A;
            st = FastDecompState {
                in_pos: 0,
                out_pos: 0,
                bitbuf: 0,
                bits: 0,
            };
            assert_eq!(run_fast(&tbl_err, &zeros, &mut st), 0);
            assert_eq!(st.bits, 0xFE);
        }

        // Cover `rebase_u32_plain`, `chunk_l1_divergence(< 8192)`, and `compress_into_new_vec` capacity growth.
        let mut plain_ht = [0u32, 0x4000_0005, 0x3FFF_FFFF];
        LibdeflateCompressor::rebase_u32_plain(&mut plain_ht, 0x4000_0000);
        assert_eq!(plain_ht, [0, 5, 0]);
        assert_eq!(chunk_l1_divergence(&[1, 2, 3]), i32::MAX);
        let mut comp = LibdeflateCompressor::new(1).unwrap();
        let small_grow = LibdeflateCompressor::compress_into_new_vec(16, |out| {
            comp.deflate_compress(b"hello world", out)
        });
        assert!(!small_grow.is_empty());
        let inc: Vec<u8> = (0..128usize)
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let grown =
            LibdeflateCompressor::compress_into_new_vec(1, |out| comp.deflate_compress(&inc, out));
        assert!(grown.len() > 64);

        // Non-packed `copy_mode = 1` (`pack2 = false`) block through `deflate_decompress`.
        let mut ll_b = [0u8; 286];
        for slot in &mut ll_b[b'A' as usize..b'A' as usize + 25] {
            *slot = 5;
        }
        ll_b[257] = 5;
        ll_b[265] = 5;
        ll_b[266] = 5;
        for slot in &mut ll_b[b'a' as usize..b'a' as usize + 6] {
            *slot = 6;
        }
        ll_b[256] = 6;
        ll_b[269] = 6;
        let mut exp_b = Vec::new();
        let mut d_b = [0u8; 30];
        d_b[0] = 2;
        d_b[4] = 2;
        d_b[8] = 3;
        d_b[10] = 3;
        d_b[1] = 3;
        d_b[2] = 3;
        let raw_b = build_dyn_raw(&ll_b, &d_b, |bw, lc, dc| {
            for k in 0..80usize {
                let s = b'A' as usize + (k % 25);
                exp_b.push(s as u8);
                bw.push(u32::from(lc[s]), 5);
            }
            for &(sym, extra, dsym, ddist, mlen) in &[
                (266usize, 0u32, 10usize, 33usize, 13usize),
                (266, 1, 8, 17, 14),
                (266, 0, 0, 1, 13),
                (265, 0, 4, 5, 11),
                (265, 0, 2, 3, 11),
            ] {
                bw.push(u32::from(lc[sym]), 5);
                bw.push(extra, 1);
                bw.push(u32::from(dc[dsym]), d_b[dsym]);
                if DIST_EXTRA[dsym] > 0 {
                    bw.push(0, DIST_EXTRA[dsym]);
                }
                for _ in 0..mlen {
                    let b = exp_b[exp_b.len() - ddist];
                    exp_b.push(b);
                }
            }
            for k in 0..600usize {
                let s = b'A' as usize + (k % 25);
                exp_b.push(s as u8);
                bw.push(u32::from(lc[s]), 5);
            }
            bw.push(u32::from(lc[256]), 6);
        });
        let mut out_b = vec![0u8; exp_b.len()];
        assert_eq!(
            ld.deflate_decompress(&raw_b, &mut out_b).unwrap(),
            exp_b.len()
        );
        assert_eq!(out_b, exp_b);
    }
}
