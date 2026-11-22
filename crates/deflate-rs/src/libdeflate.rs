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
    FIXED_LITLEN_CODES, FIXED_LITLEN_LENS, HuffmanScratch, KIND_EOB, KIND_INVALID, KIND_LITERAL,
    LEN_TO_SYM, LENGTH_BASE, LENGTH_EXTRA, MAX_BITS, MAX_CL_BITS, NUM_ACTIVE_DIST_SYMS,
    NUM_ACTIVE_LITLEN_SYMS, NUM_CL_SYMS, NUM_DIST_SYMS, build_canonical_codes,
    compute_huffman_lengths, distance_to_symbol, entry_extra, entry_kind, entry_value,
};
use crate::inflate::{FIXED_INFLATE_TABLES, InflateTables, copy_match_in_slice, try_read_huffman};
use crate::zlib::{adler32, crc32, encode_zlib_header, parse_zlib_header};

const HASH3_BITS: usize = 15;
const HASH3_SIZE: usize = 1 << HASH3_BITS;
const HASH4_BITS: usize = 15;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH4_HC_BITS: usize = 16;
const HASH4_HC_SIZE: usize = 1 << HASH4_HC_BITS;
const OPT_CHUNK_SIZE: usize = 300_000;
const HC_CHUNK_SIZE: usize = 65_536;
const MIN_BLOCK_BYTES: usize = 32_768;
const SEGMENT_TARGET_SEQS: usize = 24_576;
const REBASE_STEP: usize = 32_256;
const REBASE_U16: u16 = 32_256;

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

#[repr(C)]
struct FastDecompLuts {
    ll_lut: [u32; 3072],
    d_lut: [u32; 1024],
}

impl FastDecompLuts {
    fn new() -> Self {
        Self {
            ll_lut: [0u32; 3072],
            d_lut: [0u32; 1024],
        }
    }
}

static FAST_FIXED_LUTS: std::sync::LazyLock<FastDecompLuts> = std::sync::LazyLock::new(|| {
    let mut f = FastDecompLuts::new();
    let _ = build_fast_table(false, &FIXED_LITLEN_LENS, &mut f.ll_lut);
    let _ = build_fast_table(true, &FIXED_DIST_LENS, &mut f.d_lut);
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

#[cold]
#[inline(never)]
fn apply_packed_lits(
    active_max: usize,
    count: &[u16; 16],
    offs: &[u16; 17],
    next_code: &[u32; 16],
    sorted_syms: &[u16; 288],
    out: &mut [u32],
) {
    let mut lits = [(0u16, 0u8, 0u8); 256];
    let mut end_idx = [0usize; 11];
    let mut n_short = 0usize;
    for len in 1..=active_max.min(10) {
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
    let p10 = end_idx[active_max.min(10)];
    for &(r1, s1, l1) in &lits[..p10] {
        let sh1 = usize::from(l1);
        let hi = end_idx[(11 - sh1).min(active_max)];
        let base1 = 0xC000_0000u32 | (u32::from(s1) << 8);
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

#[inline(never)]
fn build_fast_table(is_dist: bool, lengths: &[u8], out: &mut [u32]) -> Result<bool> {
    let primary_bits: usize = if is_dist { 8 } else { 11 };
    let primary_size: usize = 1usize << primary_bits;
    let inv: u32 = if is_dist { 0xC000_0001 } else { 0x7000_0001 };
    let base: &[u32] = if is_dist { &D_ENT_BASE } else { &LL_ENT_BASE };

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
    let mut sorted_syms = [0u16; 288];
    let mut offs_w = offs;
    for (s, &l) in lengths.iter().enumerate() {
        if l != 0 {
            let lu = usize::from(l);
            let p = usize::from(offs_w[lu]);
            offs_w[lu] += 1;
            sorted_syms[p] = s as u16;
        }
    }
    if active_max == 1 && count[1] == 1 {
        out[..primary_size].fill(inv);
        let sym = usize::from(sorted_syms[0]);
        let e = base[sym] + 1;
        let mut s = 0usize;
        while s < primary_size {
            out[s] = e;
            s += 2;
        }
        return Ok(false);
    }

    let mut short_4_count = 0usize;
    let mut short_weight = 0usize;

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
                let e = base[usize::from(sym16)] + sl;
                let rev = rev_bits_fast(cur_code, len);
                if !is_dist && sym16 < 256 && len <= 5 {
                    short_weight += 1usize << (5 - len);
                    if len <= 4 {
                        short_4_count += 1;
                    }
                }
                let mut slot = rev;
                while slot < 128 {
                    prim[slot] = e;
                    slot += step;
                }
            }
        }
    }
    let pack_lits = !is_dist && short_4_count >= 1 && short_weight >= 4;
    let mut tbl_sz = 128usize;
    while tbl_sz < primary_size {
        out.copy_within(0..tbl_sz, tbl_sz);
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
                    p[rev_bits_fast(cur_code, len)] = base[usize::from(sym16)] + sl;
                }
            }
        }
    }
    if pack_lits {
        apply_packed_lits(active_max, &count, &offs, &next_code, &sorted_syms, out);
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
            let e = base[usize::from(sym16)] + sl;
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

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_long_64_inl(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let w = &mut output[..op + m + 31];
    let mut off = 64usize;
    while off < m {
        let s: [u8; 32] = w[src + off..src + off + 32].try_into().unwrap();
        w[op + off..op + off + 32].copy_from_slice(&s);
        off += 32;
    }
}

#[inline(never)]
fn copy_long_32_tail(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let w = &mut output[..op + m + 31];
    let mut off = 32usize;
    while off < m {
        let s: [u8; 32] = w[src + off..src + off + 32].try_into().unwrap();
        w[op + off..op + off + 32].copy_from_slice(&s);
        off += 32;
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_d1_tail_inl(output: &mut [u8], op: usize, mlen: usize, val: u8) {
    let fill32 = [val; 32];
    let m32 = (mlen + 31) & !31;
    for c in output[op..op + m32].chunks_exact_mut(32) {
        c.copy_from_slice(&fill32);
    }
}

#[inline(never)]
fn copy_d1_tail(output: &mut [u8], op: usize, mlen: usize, val: u8) {
    copy_d1_tail_inl(output, op, mlen, val);
}

#[inline(never)]
fn copy_short_2_7(output: &mut [u8], dist: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let src = op - dist;
    for off in 0..m {
        output[op + off] = output[src + off];
    }
}

#[inline(never)]
fn copy_dist8_32_fast(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let w = &mut output[..op + m + 7];
    let mut off = 32usize;
    while off < m {
        let w8: [u8; 8] = w[src + off..src + off + 8].try_into().unwrap();
        w[op + off..op + off + 8].copy_from_slice(&w8);
        off += 8;
    }
}

#[inline(never)]
fn copy_dist8_tail(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let w = &mut output[..op + m + 7];
    let mut off = 40usize;
    while off < m {
        let w8: [u8; 8] = w[src + off..src + off + 8].try_into().unwrap();
        w[op + off..op + off + 8].copy_from_slice(&w8);
        off += 8;
    }
}

#[inline(never)]
fn copy_dist2_7_tail(output: &mut [u8], dist: usize, op: usize, mlen: usize) {
    let m = mlen.min(MAX_MATCH);
    let mut off = dist + dist;
    while off < m {
        let c: [u8; 8] = output[op + off - dist..op + off - dist + 8]
            .try_into()
            .unwrap();
        output[op + off..op + off + 8].copy_from_slice(&c);
        off += dist;
    }
}

/// Policy for packed vs single literal decoding inside `decode_block_symbols_fast_impl`.
trait LitPackPolicy {
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        output: &mut [u8],
        op: &mut usize,
        is_direct_match: &mut bool,
    ) -> bool;

    fn write_sub_lit(e: u32, output: &mut [u8], op: &mut usize);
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
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        output: &mut [u8],
        op: &mut usize,
        is_direct_match: &mut bool,
    ) -> bool {
        let mut cur_e = *e;
        let mut cur_nbb = *nbb;
        let w1 = (cur_e >> 8) & 0xFFFF;
        let lp1 = 1 + ((cur_e >> 30) & 1) as usize;
        cur_e = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
        *bb = cur_nbb;
        if cur_e.cast_signed() < 0 {
            cur_nbb = cur_nbb.wrapping_shr(cur_e);
            *b = b.wrapping_sub(cur_e as u8);
            let lp2 = 1 + ((cur_e >> 30) & 1) as usize;
            let combined = w1 | (((cur_e >> 8) & 0xFFFF) << (lp1 << 3));
            output[*op..*op + 4].copy_from_slice(&combined.to_le_bytes());
            *op += lp1 + lp2;
            *e = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
            *bb = refill_bb(rem, cur_nbb, b);
            return true;
        }
        output[*op..*op + 2].copy_from_slice(&(w1 as u16).to_le_bytes());
        *op += lp1;
        *is_direct_match = (cur_e & 0x4000_0000) == 0;
        *nbb = cur_nbb.wrapping_shr(cur_e);
        *b = b.wrapping_sub(cur_e as u8);
        *e = cur_e;
        false
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_sub_lit(e: u32, output: &mut [u8], op: &mut usize) {
        let lp = 1 + ((e >> 30) & 1) as usize;
        output[*op..*op + 2].copy_from_slice(&((e >> 8) as u16).to_le_bytes());
        *op += lp;
    }
}

impl LitPackPolicy for PackOne {
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_arguments)]
    fn handle_lit(
        e: &mut u32,
        nbb: &mut u64,
        bb: &mut u64,
        b: &mut u8,
        rem: &mut &[u8],
        fast: &FastDecompLuts,
        output: &mut [u8],
        op: &mut usize,
        is_direct_match: &mut bool,
    ) -> bool {
        let mut cur_e = *e;
        let mut cur_nbb = *nbb;
        let l0 = (cur_e >> 8) as u8;
        cur_e = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
        *bb = cur_nbb;
        if cur_e.cast_signed() < 0 {
            cur_nbb = cur_nbb.wrapping_shr(cur_e);
            *b = b.wrapping_sub(cur_e as u8);
            output[*op] = l0;
            output[*op + 1] = (cur_e >> 8) as u8;
            *op += 2;
            *e = fast.ll_lut[(cur_nbb & 0x7FF) as usize];
            *bb = refill_bb(rem, cur_nbb, b);
            return true;
        }
        output[*op] = l0;
        *op += 1;
        *is_direct_match = (cur_e & 0x4000_0000) == 0;
        *nbb = cur_nbb.wrapping_shr(cur_e);
        *b = b.wrapping_sub(cur_e as u8);
        *e = cur_e;
        false
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn write_sub_lit(e: u32, output: &mut [u8], op: &mut usize) {
        output[*op] = (e >> 8) as u8;
        *op += 1;
    }
}

/// Policy for block-level match-copy width specialization (`Short16` / `Med32` / `Ultra64`).
trait MatchCopyPolicy {
    fn copy_match(output: &mut [u8], dist: usize, src: usize, op: usize, mlen: usize);
}

struct CopyShort16;
struct CopyMed32;
struct CopyUltra64;

#[inline(always)]
#[allow(clippy::inline_always)]
fn cpy_u8x8(sl: &mut [u8], src: usize, op: usize, off: usize) {
    let w8: [u8; 8] = sl[src + off..src + off + 8].try_into().unwrap();
    sl[op + off..op + off + 8].copy_from_slice(&w8);
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_dist8_to_31(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let w40 = &mut output[..op + 40];
    cpy_u8x8(w40, src, op, 0);
    cpy_u8x8(w40, src, op, 8);
    cpy_u8x8(w40, src, op, 16);
    cpy_u8x8(w40, src, op, 24);
    if mlen > 32 {
        copy_dist8_32_fast(output, src, op, mlen);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_dist4_to_7(output: &mut [u8], dist: usize, src: usize, op: usize, mlen: usize) {
    let w16 = &mut output[..op + 16];
    let s0: [u8; 4] = w16[src..src + 4].try_into().unwrap();
    w16[op..op + 4].copy_from_slice(&s0);
    let s1: [u8; 4] = w16[src + 4..src + 8].try_into().unwrap();
    w16[op + 4..op + 8].copy_from_slice(&s1);
    if mlen > 8 {
        copy_short_2_7(output, dist, op, mlen);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn copy_dist1_head_and_cold_tail(output: &mut [u8], src: usize, op: usize, mlen: usize) {
    let w32 = &mut output[..op + 32];
    let v = w32[src];
    let fill32 = [v; 32];
    w32[op..op + 32].copy_from_slice(&fill32);
    if mlen > 32 {
        copy_d1_tail(output, op + 32, mlen - 32, v);
    }
}

impl MatchCopyPolicy for CopyUltra64 {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match(output: &mut [u8], dist: usize, src: usize, op: usize, mlen: usize) {
        if dist >= 32 {
            let w64 = &mut output[..op + 64];
            let c0: [u8; 32] = w64[src..src + 32].try_into().unwrap();
            w64[op..op + 32].copy_from_slice(&c0);
            let c1: [u8; 32] = w64[src + 32..src + 64].try_into().unwrap();
            w64[op + 32..op + 64].copy_from_slice(&c1);
            if mlen > 64 {
                copy_long_64_inl(output, src, op, mlen);
            }
        } else if dist >= 8 {
            copy_dist8_to_31(output, src, op, mlen);
        } else if dist == 1 {
            let w32 = &mut output[..op + 32];
            let v = w32[src];
            let fill32 = [v; 32];
            w32[op..op + 32].copy_from_slice(&fill32);
            if mlen > 32 {
                copy_d1_tail_inl(output, op + 32, mlen - 32, v);
            }
        } else if dist >= 4 {
            copy_dist4_to_7(output, dist, src, op, mlen);
        } else {
            copy_short_2_7(output, dist, op, mlen);
        }
    }
}

impl MatchCopyPolicy for CopyMed32 {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match(output: &mut [u8], dist: usize, src: usize, op: usize, mlen: usize) {
        if dist >= 32 {
            let w32 = &mut output[..op + 32];
            let c0: [u8; 32] = w32[src..src + 32].try_into().unwrap();
            w32[op..op + 32].copy_from_slice(&c0);
            if mlen > 32 {
                copy_long_32_tail(output, src, op, mlen);
            }
        } else if dist >= 8 {
            copy_dist8_to_31(output, src, op, mlen);
        } else if dist == 1 {
            copy_dist1_head_and_cold_tail(output, src, op, mlen);
        } else if dist >= 4 {
            copy_dist4_to_7(output, dist, src, op, mlen);
        } else {
            copy_short_2_7(output, dist, op, mlen);
        }
    }
}

impl MatchCopyPolicy for CopyShort16 {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn copy_match(output: &mut [u8], dist: usize, src: usize, op: usize, mlen: usize) {
        if dist >= 8 {
            let w40 = &mut output[..op + 40];
            cpy_u8x8(w40, src, op, 0);
            cpy_u8x8(w40, src, op, 8);
            if mlen > 16 {
                cpy_u8x8(w40, src, op, 16);
                cpy_u8x8(w40, src, op, 24);
                cpy_u8x8(w40, src, op, 32);
                if mlen > 40 {
                    copy_dist8_tail(output, src, op, mlen);
                }
            }
        } else if dist == 1 {
            copy_dist1_head_and_cold_tail(output, src, op, mlen);
        } else {
            let w16 = &mut output[..op + 16];
            let w8: [u8; 8] = w16[src..src + 8].try_into().unwrap();
            w16[op..op + 8].copy_from_slice(&w8);
            w16[op + dist..op + dist + 8].copy_from_slice(&w8);
            if mlen > dist + dist {
                copy_dist2_7_tail(output, dist, op, mlen);
            }
        }
    }
}

#[inline]
fn decode_block_symbols_fast<P: LitPackPolicy, C: MatchCopyPolicy>(
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    st: &mut FastDecompState,
) -> bool {
    let level = tiff_simd::SimdLevel::detect();
    loop {
        let status = decode_block_symbols_fast_with_level::<P, C>(level, fast, input, output, st);
        if status != 2 {
            return status == 1;
        }
    }
}

#[inline(never)]
fn decode_block_symbols_fast_with_level<P: LitPackPolicy, C: MatchCopyPolicy>(
    level: tiff_simd::SimdLevel,
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    st: &mut FastDecompState,
) -> u8 {
    // Separate closures give the AVX2/BMI2 path a single caller in `call_x86_v3_ctx` so LLVM
    // inlines the entire fast loop under `#[target_feature(enable = "avx2,bmi1,bmi2")]`.
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (fast, input, output, st),
        |(f, i, o, s)| decode_block_symbols_fast_impl::<P, C>(f, i, o, s),
        |(f, i, o, s)| decode_block_symbols_fast_impl::<P, C>(f, i, o, s),
    )
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn decode_block_symbols_fast_impl<P: LitPackPolicy, C: MatchCopyPolicy>(
    fast: &FastDecompLuts,
    input: &[u8],
    output: &mut [u8],
    st: &mut FastDecompState,
) -> u8 {
    let mut rem = &input[st.in_pos..];
    let mut op = st.out_pos;
    let Some(out_safe) = output.len().checked_sub(528) else {
        return 0;
    };
    if rem.len() < 24 || op > out_safe {
        return 0;
    }
    let mut bb = st.bitbuf;
    let mut b = st.bits;

    bb = refill_bb(&mut rem, bb, &mut b);
    let mut e = fast.ll_lut[(bb & 0x7FF) as usize];

    let status: u8 = 'outer: loop {
        if rem.len() < 24 || op > out_safe {
            break 'outer 0;
        }
        let mut nbb = bb.wrapping_shr(e);
        b = b.wrapping_sub(e as u8);
        let mut skip_sub = false;
        if e.cast_signed() < 0
            && P::handle_lit(
                &mut e,
                &mut nbb,
                &mut bb,
                &mut b,
                &mut rem,
                fast,
                output,
                &mut op,
                &mut skip_sub,
            )
        {
            continue 'outer;
        }

        if !skip_sub && (e & 0x4000_0000) != 0 {
            if (e & 0x2000_0000) != 0 {
                if (e & 0x1000_0000) == 0 {
                    bb = nbb;
                    break 'outer 1;
                }
                b = 0xFD;
                break 'outer 0;
            }
            b = b.wrapping_add(e as u8);
            let so = ((e >> 16) & 0xFFF) as usize;
            let sb = (e >> 8) & 0xF;
            e = fast.ll_lut[(so + (((bb >> 11) as u32 & ((1u32 << sb) - 1)) as usize)).min(3071)];
            nbb = bb.wrapping_shr(e);
            b = b.wrapping_sub(e as u8);
            if e.cast_signed() < 0 {
                P::write_sub_lit(e, output, &mut op);
                e = fast.ll_lut[(nbb & 0x7FF) as usize];
                bb = refill_bb(&mut rem, nbb, &mut b);
                continue 'outer;
            }
            if (e & 0x4000_0000) != 0 {
                if (e & 0x1000_0000) != 0 {
                    b = 0xFD;
                    break 'outer 0;
                }
                bb = nbb;
                break 'outer 1;
            }
        }

        let mut de = fast.d_lut[(nbb & 0xFF) as usize];
        // Valid symbols 257..=285 in LL_ENT_BASE produce lengths strictly in 3..=258.
        let mlen_raw = (e >> 16) as usize
            + (((bb.wrapping_shl(0u32.wrapping_sub(e)) >> ((e >> 8) as u8)) >> 1) as usize);
        debug_assert!((3..=MAX_MATCH).contains(&mlen_raw));
        let mlen = mlen_raw & 0x1FF;
        bb = nbb;

        if de.cast_signed() < 0 {
            if (de & 0x4000_0000) != 0 {
                b = 0xFE;
                break 'outer 0;
            }
            let dso = ((de >> 16) & 0x3FFF) as usize;
            let dsb = (de >> 8) & 0xF;
            de = fast.d_lut[(dso + (((bb >> 8) as u32 & ((1u32 << dsb) - 1)) as usize)).min(1023)];
            // Note: DIST_BASE[28..=29] (16385, 24577) set bit 30 (0x4000_0000), while invalid
            // slots and distance symbols 30..=31 have BOTH bit 31 and bit 30 set (0xC000_xxxx).
            if (de & 0xC000_0000) == 0xC000_0000 {
                b = 0xFE;
                break 'outer 0;
            }
            bb = refill_bb(&mut rem, bb, &mut b);
        }
        let dist = (de >> 16) as usize
            + (((bb.wrapping_shl(0u32.wrapping_sub(de)) >> ((de >> 8) as u8)) >> 1) as usize);
        // D_ENT_BASE[0..30] produces distances in 1..=32768 (symbols 30/31 trigger 0x4000_0000 above).
        if dist > op {
            b = 0xFF;
            break 'outer 0;
        }
        debug_assert!((1..=MAX_WINDOW_SIZE).contains(&dist));
        let w = u64::from_le_bytes(rem[..8].try_into().unwrap());
        let nbb2 = bb.wrapping_shr(de);
        b = b.wrapping_sub(de as u8);
        // Speculative lookup into `nbb2` only lacks 11 valid bits on rare `1-lit + >=15b ll + >=17b dist`
        // chains (`4 <= b < 11`); when `b_low` hits, exit after match copy so the loop re-enters cleanly.
        let b_low = b < 11;
        e = fast.ll_lut[(nbb2 & 0x7FF) as usize];
        bb = nbb2 | (w << (b & 63));
        rem = &rem[usize::from((63 - b) >> 3) & 7..];
        b |= 0x38;
        let src = op - dist;

        C::copy_match(output, dist, src, op, mlen);
        op += mlen;
        if b_low {
            break 'outer 2;
        }
    };

    st.in_pos = input.len() - rem.len();
    st.out_pos = op;
    st.bitbuf = bb & mask64(u32::from(b & 63));
    st.bits = b;
    status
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
    GreedyHc,
    LazyHc,
    NearOptBt,
}

#[derive(Clone, Copy)]
struct FastLevelCfg {
    mode: MatchMode,
    max_chain: usize,
    nice_len: usize,
    max_lazy: usize,
    max_insert: usize,
    good_len: usize,
    near_optimal_passes: u8,
}

const LIBDEFLATE_LEVELS: [FastLevelCfg; 13] = [
    FastLevelCfg {
        mode: MatchMode::Stored,
        max_chain: 0,
        nice_len: 0,
        max_lazy: 0,
        max_insert: 0,
        good_len: 0,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::GreedyHt,
        max_chain: 2,
        nice_len: 32,
        max_lazy: 0,
        max_insert: 0,
        good_len: 4,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::GreedyHc,
        max_chain: 6,
        nice_len: 10,
        max_lazy: 0,
        max_insert: 6,
        good_len: 4,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::GreedyHc,
        max_chain: 12,
        nice_len: 14,
        max_lazy: 0,
        max_insert: 12,
        good_len: 4,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::GreedyHc,
        max_chain: 16,
        nice_len: 30,
        max_lazy: 0,
        max_insert: 16,
        good_len: 6,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 8,
        nice_len: 28,
        max_lazy: 8,
        max_insert: 6,
        good_len: 5,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 10,
        nice_len: 40,
        max_lazy: 6,
        max_insert: 10,
        good_len: 6,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 20,
        nice_len: 64,
        max_lazy: 32,
        max_insert: 32,
        good_len: 10,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 40,
        nice_len: 128,
        max_lazy: 64,
        max_insert: 64,
        good_len: 14,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::LazyHc,
        max_chain: 112,
        nice_len: 192,
        max_lazy: 96,
        max_insert: 112,
        good_len: 16,
        near_optimal_passes: 0,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 48,
        nice_len: 128,
        max_lazy: 0,
        max_insert: 0,
        good_len: 16,
        near_optimal_passes: 1,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 64,
        nice_len: 258,
        max_lazy: 0,
        max_insert: 0,
        good_len: 24,
        near_optimal_passes: 1,
    },
    FastLevelCfg {
        mode: MatchMode::NearOptBt,
        max_chain: 72,
        nice_len: 258,
        max_lazy: 0,
        max_insert: 0,
        good_len: 24,
        near_optimal_passes: 1,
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
fn hash4_u32(v: u32) -> usize {
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH4_BITS)) as usize
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash4_hc_u32(v: u32) -> usize {
    (v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH4_HC_BITS)) as usize
}

fn choose_match_min_length(block: &[u8], _max_search_depth: usize) -> usize {
    if block.len() < 512 {
        return 3;
    }
    let mut seen_even = [0u8; 256];
    let mut seen_odd = [0u8; 256];
    let mut sample_window = |w: &[u8]| {
        let pairs = w.chunks_exact(2);
        let rem = pairs.remainder();
        for p in pairs {
            seen_even[usize::from(p[0])] = 1;
            seen_odd[usize::from(p[1])] = 1;
        }
        if let Some(&last) = rem.first() {
            seen_even[usize::from(last)] = 1;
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
    for i in 0..256 {
        let e = seen_even[i];
        let o = seen_odd[i];
        d_even += usize::from(e);
        d_odd += usize::from(o);
        distinct += usize::from((e | o) != 0);
    }
    if distinct >= 64 {
        let lo = d_even.min(d_odd);
        let hi = d_even.max(d_odd);
        if lo < 24 && hi >= lo.saturating_mul(4) {
            return 4;
        }
    }
    3
}

fn dominant_literal_byte(block: &[u8]) -> Option<u8> {
    if block.len() < 1024 {
        return None;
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
    for (b, &c) in counts.iter().enumerate() {
        if c > max_c {
            max_c = c;
            max_b = b as u8;
        }
    }
    if usize::from(max_c) * 3 >= n * 2 {
        Some(max_b)
    } else {
        None
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn extend_match_fast4_slices(pw: &[u8], cw: &[u8]) -> usize {
    let max_len = pw.len().min(cw.len());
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
fn extend_rle_fwd(w: &[u8], pos: usize, b: u8, max_l: usize) -> usize {
    debug_assert!(max_l >= 4 && pos + max_l <= w.len());
    let pat = u64::from_ne_bytes([b; 8]);
    let s = &w[pos..pos + max_l];
    let mut len = 4usize;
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

const DIST_SYM_LO: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut d = 0usize;
    while d < 256 {
        t[d] = if d < 2 {
            d as u8
        } else {
            let b = (d as u32).ilog2();
            ((b << 1) + (((d as u32) >> (b - 1)) & 1)) as u8
        };
        d += 1;
    }
    t
};

const DIST_SYM_HI: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut hi = 2usize;
    while hi < 256 {
        let d = (hi as u32) << 7;
        let b = d.ilog2();
        t[hi] = ((b << 1) + ((d >> (b - 1)) & 1)) as u8;
        hi += 1;
    }
    t
};

#[inline(always)]
#[allow(clippy::inline_always)]
fn fast_dist_sym(dist: usize) -> u8 {
    let d = dist - 1;
    if d < 256 {
        DIST_SYM_LO[d]
    } else {
        DIST_SYM_HI[(d >> 7).min(255)]
    }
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
    cl_luts: [u32; 320],
    cl_lens: [u8; NUM_CL_SYMS],
    cl_codes: [u16; NUM_CL_SYMS],
    cl_freqs: [u32; NUM_CL_SYMS],
    combined_lens: [u8; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
    rle_syms: Vec<(u8, u8, u8)>,
}

impl EmitTables {
    fn new() -> Self {
        Self {
            huffman: HuffmanScratch::new(),
            litlen_lens: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_lens: [0; NUM_ACTIVE_DIST_SYMS],
            litlen_codes: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_codes: [0; NUM_ACTIVE_DIST_SYMS],
            cl_luts: [0; 320],
            cl_lens: [0; NUM_CL_SYMS],
            cl_codes: [0; NUM_CL_SYMS],
            cl_freqs: [0; NUM_CL_SYMS],
            combined_lens: [0; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
            rle_syms: Vec::with_capacity(320),
        }
    }
}

struct CompressorState {
    ht4_l1: Vec<u32>,
    ht4_hc: Vec<u16>,
    ht3_u16: Vec<u16>,
    prev_u16: Vec<u16>,
    bt_child: Vec<[u16; 2]>,
    base_w: usize,
    l1_freqs: [u32; 320],
    seqs: Vec<MatchSeq>,
    emit: EmitTables,
    dp: Vec<DpNode>,
    match_offsets: Vec<u32>,
    match_pool: Vec<u32>,
    litlen_lens: [u8; NUM_ACTIVE_LITLEN_SYMS],
    dist_lens: [u8; NUM_ACTIVE_DIST_SYMS],
    litlen_cost: [u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_sym_cost: [u32; NUM_ACTIVE_DIST_SYMS],
    len_cost: [u32; 259],
    segments: Vec<BlockSegment>,
}

impl CompressorState {
    fn new() -> Self {
        Self {
            ht4_l1: Vec::new(),
            ht4_hc: vec![0; HASH4_HC_SIZE],
            ht3_u16: vec![0; HASH3_SIZE],
            prev_u16: vec![0; MAX_WINDOW_SIZE],
            bt_child: Vec::new(),
            base_w: 0,
            l1_freqs: [0; 320],
            seqs: Vec::with_capacity(33_000),
            emit: EmitTables::new(),
            dp: Vec::new(),
            match_offsets: Vec::new(),
            match_pool: Vec::new(),
            litlen_lens: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_lens: [0; NUM_ACTIVE_DIST_SYMS],
            litlen_cost: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_sym_cost: [0; NUM_ACTIVE_DIST_SYMS],
            len_cost: [0; 259],
            segments: Vec::with_capacity(64),
        }
    }

    fn prepare_tables(&mut self, mode: MatchMode) {
        self.base_w = 0;
        if mode == MatchMode::GreedyHt {
            if self.ht4_l1.is_empty() {
                self.ht4_l1.resize(HASH4_SIZE, 0);
            } else {
                self.ht4_l1.fill(0);
            }
            return;
        }
        self.ht4_hc.fill(0);
        self.ht3_u16.fill(0);
        if mode == MatchMode::NearOptBt && self.bt_child.is_empty() {
            self.bt_child.resize(MAX_WINDOW_SIZE, [0, 0]);
            self.dp.reserve(OPT_CHUNK_SIZE + 1);
            self.match_offsets.reserve(OPT_CHUNK_SIZE + 1);
            self.match_pool.reserve(OPT_CHUNK_SIZE * 4);
        }
    }

    fn rebase_bt(&mut self) {
        for x in &mut self.ht4_hc {
            *x = x.saturating_sub(REBASE_U16);
        }
        for x in &mut self.ht3_u16 {
            *x = x.saturating_sub(REBASE_U16);
        }
        for p in &mut self.bt_child {
            p[0] = p[0].saturating_sub(REBASE_U16);
            p[1] = p[1].saturating_sub(REBASE_U16);
        }
        self.base_w += REBASE_STEP;
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn hash3_u24(v3: u32) -> usize {
    (v3.wrapping_mul(0x1E35_A7BD) >> (32 - HASH3_BITS)) as usize
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn hc_chain_search(
    win: &[u8],
    prev: &[u16; MAX_WINDOW_SIZE],
    pos: usize,
    mut cur: u16,
    stored: u16,
    cutoff: u16,
    scan4: u32,
    mut best_len: usize,
    mut best_dist: usize,
    mut chain: usize,
    good_len: usize,
    nice: usize,
    max_len: usize,
) -> (usize, usize) {
    debug_assert!(pos + max_len <= win.len() && max_len >= 4);
    let w = &win[..pos + max_len];

    if best_len < 4 {
        while chain > 0 && cur >= cutoff {
            let dist = usize::from(stored - cur);
            let cand = pos - dist;
            if u32::from_le_bytes(w[cand..cand + 4].try_into().unwrap()) == scan4 {
                best_len = extend_match_fast4(w, pos, cand, max_len);
                best_dist = dist;
                cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
                chain -= 1;
                if best_len >= good_len {
                    chain >>= 1;
                }
                break;
            }
            cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
            chain -= 1;
        }
    }
    let nice_cap = nice.min(max_len);
    if best_len >= 4 && best_len < nice_cap {
        let mut off_m3 = best_len - 3;
        let mut scan_end =
            u32::from_le_bytes(w[pos + off_m3..pos + off_m3 + 4].try_into().unwrap());
        while chain > 0 && cur >= cutoff {
            let dist = usize::from(stored - cur);
            let cand = pos - dist;
            let cm3 = cand + off_m3;
            if u32::from_le_bytes(w[cm3..cm3 + 4].try_into().unwrap()) == scan_end
                && u32::from_le_bytes(w[cand..cand + 4].try_into().unwrap()) == scan4
            {
                let mlen = extend_match_fast4(w, pos, cand, max_len);
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                    if best_len >= nice_cap {
                        break;
                    }
                    off_m3 = best_len - 3;
                    scan_end =
                        u32::from_le_bytes(w[pos + off_m3..pos + off_m3 + 4].try_into().unwrap());
                }
            }
            cur = prev[cand & (MAX_WINDOW_SIZE - 1)];
            chain -= 1;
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

const LITLEN_EXTRA288: [u8; 288] = {
    let mut t = [0u8; 288];
    let mut s = 257usize;
    while s <= 285 {
        t[s] = LENGTH_EXTRA[s - 257];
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
        for (dst, ((&l, &c), &ex)) in scratch.cl_luts[..hlit].iter_mut().zip(
            scratch.litlen_lens[..hlit]
                .iter()
                .zip(&scratch.litlen_codes[..hlit])
                .zip(&LITLEN_EXTRA288[..hlit]),
        ) {
            let cl = u32::from(l);
            *dst = u32::from(c) | (cl << 16) | ((cl + u32::from(ex)) << 24);
        }
        for (dst, ((&l, &c), &ex)) in scratch.cl_luts[288..288 + hdist].iter_mut().zip(
            scratch.dist_lens[..hdist]
                .iter()
                .zip(&scratch.dist_codes[..hdist])
                .zip(&DIST_EXTRA[..hdist]),
        ) {
            let cl = u32::from(l);
            *dst = u32::from(c) | (cl << 16) | ((cl + u32::from(ex)) << 24);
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
        emit_sequences_fast(writer, raw_bytes, seqs, fixed_payload, &FIXED_CL_LUTS);
    }
}

#[inline]
fn emit_sequences_fast(
    writer: &mut FastBitWriter<'_>,
    raw_bytes: &[u8],
    seqs: &[MatchSeq],
    payload_bits: u64,
    cl_luts: &[u32; 320],
) {
    if writer.overflow {
        return;
    }
    let rem_bytes_needed = (usize::from(writer.bits) + payload_bits as usize).div_ceil(8);
    if writer.pos + rem_bytes_needed > writer.buf.len() {
        writer.overflow = true;
        return;
    }
    if writer.pos + rem_bytes_needed + 8 > writer.buf.len() {
        emit_sequences_slow(writer, raw_bytes, seqs, cl_luts);
        return;
    }
    let out_end = writer.pos + rem_bytes_needed + 8;
    let out = &mut writer.buf[..out_end];
    let mut pos = writer.pos;
    let mut bitbuf = writer.bitbuf;
    let mut bits = writer.bits;
    while bits >= 8 {
        out[pos] = bitbuf as u8;
        bitbuf >>= 8;
        bits -= 8;
        pos += 1;
    }
    let mut bpos = 0usize;

    for &seq in seqs {
        let lr = seq.litrun as usize;
        if lr != 0 {
            let mut lits = &raw_bytes[bpos..bpos + lr];
            while lits.len() >= 2 {
                let c0 = cl_luts[usize::from(lits[0])];
                let c1 = cl_luts[usize::from(lits[1])];
                let n0 = (c0 >> 16) as u8;
                let n1 = (c1 >> 16) as u8;
                let comb = u64::from(c0 as u16) | (u64::from(c1 as u16) << n0);
                bitbuf |= comb << bits;
                bits += n0 + n1;
                out[pos..pos + 8].copy_from_slice(&bitbuf.to_le_bytes());
                let adv = usize::from(bits >> 3);
                pos += adv;
                bitbuf >>= adv << 3;
                bits &= 7;
                lits = &lits[2..];
            }
            if let Some(&b) = lits.first() {
                let c = cl_luts[usize::from(b)];
                let val = u64::from(c as u16);
                let nbits = (c >> 16) as u8;
                bitbuf |= val << bits;
                bits += nbits;
                out[pos..pos + 8].copy_from_slice(&bitbuf.to_le_bytes());
                let adv = usize::from(bits >> 3);
                pos += adv;
                bitbuf >>= adv << 3;
                bits &= 7;
            }
            bpos += lr;
        }
        if seq.dist != 0 {
            let len = usize::from(seq.len_m3) + MIN_MATCH;
            let dist = usize::from(seq.dist);
            let l_off = usize::from(LEN_TO_SYM[len]) & 31;
            let lc = cl_luts[256 + l_off];
            let l_len = (lc >> 16) as u8;
            let l_tot = (lc >> 24) as u8;
            let l_bits =
                u64::from(lc as u16) | (u64::from((len as u16) - LENGTH_BASE32[l_off]) << l_len);

            let d_sym = usize::from(seq.d_sym) & 31;
            let dc = cl_luts[288 + d_sym];
            let d_len = (dc >> 16) as u8;
            let d_tot = (dc >> 24) as u8;
            let d_bits =
                u64::from(dc as u16) | (u64::from((dist as u16) - DIST_BASE32[d_sym]) << d_len);

            let comb = l_bits | (d_bits << l_tot);
            bitbuf |= comb << bits;
            bits += l_tot + d_tot;
            out[pos..pos + 8].copy_from_slice(&bitbuf.to_le_bytes());
            let adv = usize::from(bits >> 3);
            pos += adv;
            bitbuf >>= adv << 3;
            bits &= 7;
            bpos += len;
        }
    }

    let eob_c = cl_luts[END_OF_BLOCK];
    let eob_val = u64::from(eob_c as u16);
    let eob_len = (eob_c >> 16) as u8;
    bitbuf |= eob_val << bits;
    bits += eob_len;
    while bits >= 8 {
        out[pos] = bitbuf as u8;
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
) -> LazyHcParams {
    let min_lazy = if cfg.max_chain <= 16 { 4 } else { min_len };
    let eff_chain = if !allow_len3 {
        if cfg.max_chain <= 16 { 6 } else { 14 }
    } else if skewed {
        (cfg.max_chain * 4).clamp(36, 320)
    } else {
        cfg.max_chain
    };
    let eff_lazy = if allow_len3 {
        cfg.max_lazy
    } else if cfg.max_chain <= 16 {
        4
    } else {
        10
    };
    let eff_insert = if !allow_len3 {
        if cfg.max_chain <= 16 { 3 } else { 6 }
    } else if skewed {
        (cfg.max_insert * 3).clamp(28, 160)
    } else {
        cfg.max_insert
    };
    let eff_nice = if allow_len3 { cfg.nice_len } else { 48 };
    let eff_good_len = if skewed {
        (cfg.good_len * 2).max(16)
    } else {
        cfg.good_len
    };
    let ins3_cap = if !allow_len3 {
        0
    } else if cfg.max_chain >= 40 {
        eff_insert
    } else if cfg.max_chain <= 16 {
        2.min(eff_insert)
    } else {
        4.min(eff_insert)
    };
    let lazy_chain = if skewed {
        (eff_chain >> 1).max(24)
    } else if allow_len3 && cfg.max_chain <= 16 {
        (eff_chain >> 1).max(4)
    } else {
        (eff_chain >> 1).max(8)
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

trait Len3Policy {
    const ALLOW_LEN3: bool;
    fn read_ht3(ht3: &mut [u16; HASH3_SIZE], scan4: u32, stored: u16, want_ht3: bool) -> u16;
    #[allow(clippy::too_many_arguments)]
    fn resolve_ht3(
        w: &[u8],
        pos: usize,
        stored: u16,
        min_stored: u16,
        c3_raw: u16,
        scan4: u32,
        want_ht3: bool,
        best_len: &mut usize,
        best_dist: &mut usize,
    );
}

struct WithLen3;
struct NoLen3;

impl Len3Policy for WithLen3 {
    const ALLOW_LEN3: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read_ht3(ht3: &mut [u16; HASH3_SIZE], scan4: u32, stored: u16, want_ht3: bool) -> u16 {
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
    #[allow(clippy::inline_always)]
    fn resolve_ht3(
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
                && ((u32::from_le_bytes(w[cand3..cand3 + 4].try_into().unwrap()) ^ scan4)
                    & 0x00FF_FFFF)
                    == 0
            {
                *best_len = 3;
                *best_dist = d3;
            }
        }
    }
}

impl Len3Policy for NoLen3 {
    const ALLOW_LEN3: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read_ht3(_ht3: &mut [u16; HASH3_SIZE], _scan4: u32, _stored: u16, _want_ht3: bool) -> u16 {
        0
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn resolve_ht3(
        _w: &[u8],
        _pos: usize,
        _stored: u16,
        _min_stored: u16,
        _c3_raw: u16,
        _scan4: u32,
        _want_ht3: bool,
        _best_len: &mut usize,
        _best_dist: &mut usize,
    ) {
    }
}

trait SkewPolicy {
    const SKEWED: bool;
    fn can_ht3(min_req: usize, rle_cont: bool, misses: u32) -> bool;
    fn pick_req_chain(
        have_prev: bool,
        min_len: usize,
        prev_len: usize,
        eff_chain: usize,
        lazy_chain: usize,
        misses: u32,
    ) -> (usize, usize);
    fn filter_match(w: &[u8], pos: usize, dom_byte: u8, best_len: usize, best_dist: &mut usize);
}

struct NoSkew;
struct HasSkew;

impl SkewPolicy for NoSkew {
    const SKEWED: bool = false;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn can_ht3(min_req: usize, rle_cont: bool, misses: u32) -> bool {
        min_req <= 3 && !rle_cont && misses < 5
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pick_req_chain(
        have_prev: bool,
        min_len: usize,
        prev_len: usize,
        eff_chain: usize,
        lazy_chain: usize,
        misses: u32,
    ) -> (usize, usize) {
        if misses >= 8 {
            (if have_prev { prev_len } else { min_len }, eff_chain.min(3))
        } else if have_prev {
            (prev_len, lazy_chain)
        } else {
            (min_len, eff_chain)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn filter_match(
        _w: &[u8],
        _pos: usize,
        _dom_byte: u8,
        _best_len: usize,
        _best_dist: &mut usize,
    ) {
    }
}

impl SkewPolicy for HasSkew {
    const SKEWED: bool = true;

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn can_ht3(_min_req: usize, _rle_cont: bool, _misses: u32) -> bool {
        false
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn pick_req_chain(
        have_prev: bool,
        min_len: usize,
        prev_len: usize,
        eff_chain: usize,
        lazy_chain: usize,
        _misses: u32,
    ) -> (usize, usize) {
        if have_prev {
            (prev_len, lazy_chain)
        } else {
            (min_len, eff_chain)
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn filter_match(w: &[u8], pos: usize, dom_byte: u8, best_len: usize, best_dist: &mut usize) {
        if (*best_dist == 1 && w[pos] == dom_byte && best_len < 6)
            || (*best_dist > 1
                && (best_len < 6
                    || (best_len == 6 && *best_dist > 1024)
                    || (best_len == 7 && *best_dist > 8192)))
        {
            *best_dist = 0;
        }
    }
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
            state: Box::new(CompressorState::new()),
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
        state.prepare_tables(cfg.mode);

        let chunk_size = match cfg.mode {
            MatchMode::GreedyHt => 131_072,
            MatchMode::LazyHc => 262_144,
            MatchMode::NearOptBt => OPT_CHUNK_SIZE,
            _ => HC_CHUNK_SIZE,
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
                    let nseqs = Self::tokenize_greedy_ht(state, &input[..end], start, end, cfg);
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
                MatchMode::GreedyHc => {
                    let min_len = choose_match_min_length(&input[start..end], cfg.max_chain);
                    let nseqs =
                        Self::tokenize_greedy_hc(state, &input[..end], start, end, min_len, cfg);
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
                MatchMode::LazyHc => {
                    let min_len = choose_match_min_length(&input[start..end], cfg.max_chain);
                    let nseqs = if min_len <= 3 {
                        Self::tokenize_lazy_hc::<WithLen3>(
                            state,
                            &input[..end],
                            start,
                            end,
                            min_len,
                            cfg,
                        )
                    } else {
                        Self::tokenize_lazy_hc::<NoLen3>(
                            state,
                            &input[..end],
                            start,
                            end,
                            min_len,
                            cfg,
                        )
                    };
                    if min_len == 3
                        && end - start >= 32_768
                        && nseqs > 10_240
                        && chunk_l1_divergence(&input[start..end]) > 480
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
                MatchMode::NearOptBt | MatchMode::Stored => {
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

    #[inline(never)]
    fn tokenize_greedy_ht(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        _cfg: FastLevelCfg,
    ) -> usize {
        const REBASE_L1_STEP: usize = 0x4000_0000;
        const REBASE_L1_U32: u32 = 0x4000_0000;
        let mut pos = start;
        let mut base_w = state.base_w;
        let ht: &mut [u32; HASH4_SIZE] = (&mut state.ht4_l1[..HASH4_SIZE]).try_into().unwrap();
        let max_seqs = (end - start) / 4 + 2;
        if state.seqs.len() < max_seqs {
            state.seqs.resize(max_seqs, MatchSeq::tail(0));
        }
        let seqs = &mut state.seqs[..max_seqs];
        let mut nseqs = 0usize;
        state.l1_freqs.fill(0);
        let freqs = &mut state.l1_freqs;
        while end.saturating_sub(base_w) >= REBASE_L1_STEP {
            for p in ht.iter_mut() {
                *p = p.saturating_sub(REBASE_L1_U32);
            }
            base_w += REBASE_L1_STEP;
        }
        let mut next_emit = start;
        let w = &win[..end];
        let limit = w.len().saturating_sub(8);
        while pos < limit {
            let cur_off = pos - base_w;
            let stored = (cur_off + MAX_WINDOW_SIZE) as u32;
            let cur8 = &w[pos..pos + 8];
            let val4 = u32::from_le_bytes(cur8[..4].try_into().unwrap());
            let h = hash4_u32(val4);
            let c0 = ht[h];
            ht[h] = stored;

            let dist0 = stored.wrapping_sub(c0) as usize;
            if dist0 > 0 && dist0 <= MAX_WINDOW_SIZE && dist0 <= pos {
                let cand0 = pos - dist0;
                if u32::from_le_bytes(w[cand0..cand0 + 4].try_into().unwrap()) == val4 {
                    let end_m = (pos + MAX_MATCH).min(w.len());
                    let mwin = &w[..end_m];
                    let best_len = extend_match_fast4_slices(&mwin[pos..], &mwin[cand0..]);
                    let raw8 = u64::from_le_bytes(cur8.try_into().unwrap());
                    tally_literals(
                        (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
                        &w[next_emit..pos],
                    );
                    let seq = MatchSeq::new((pos - next_emit) as u32, best_len, dist0);
                    seqs[nseqs] = seq;
                    nseqs += 1;
                    freqs[256 + (usize::from(LEN_TO_SYM[best_len]) & 31)] += 1;
                    freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
                    ht[hash4_u32((raw8 >> 8) as u32)] = stored + 1;
                    ht[hash4_u32((raw8 >> 16) as u32)] = stored + 2;
                    if best_len < 6 {
                        ht[hash4_u32((raw8 >> 24) as u32)] = stored + 3;
                    } else if pos + best_len + 8 < w.len() {
                        let tp = pos + best_len - 2;
                        let v = u32::from_le_bytes(w[tp..tp + 4].try_into().unwrap());
                        ht[hash4_u32(v)] = stored + (best_len - 2) as u32;
                    }
                    pos += best_len;
                    next_emit = pos;
                    continue;
                }
            }
            pos += 1 + ((pos - next_emit) >> 5);
        }
        tally_literals(
            (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
            &w[next_emit..end],
        );
        let litrun = (end - next_emit) as u32;
        if litrun > 0 || nseqs == 0 {
            seqs[nseqs] = MatchSeq::tail(litrun);
            nseqs += 1;
        }
        state.base_w = base_w;
        nseqs
    }

    #[cold]
    #[inline(never)]
    fn rebase_hc_tables(
        ht4: &mut [u16; HASH4_HC_SIZE],
        ht3: &mut [u16; HASH3_SIZE],
        prev: &mut [u16; MAX_WINDOW_SIZE],
        rebase_ht3: bool,
    ) {
        for x in ht4.iter_mut() {
            *x = x.saturating_sub(REBASE_U16);
        }
        if rebase_ht3 {
            for x in ht3.iter_mut() {
                *x = x.saturating_sub(REBASE_U16);
            }
        }
        for x in prev.iter_mut() {
            *x = x.saturating_sub(REBASE_U16);
        }
    }

    #[inline(never)]
    fn tokenize_greedy_hc(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        cfg: FastLevelCfg,
    ) -> usize {
        let allow_len3 = min_len <= 3;
        let mut pos = start;
        let mut base_w = state.base_w;
        let ht3: &mut [u16; HASH3_SIZE] = (&mut state.ht3_u16[..HASH3_SIZE]).try_into().unwrap();
        let ht4: &mut [u16; HASH4_HC_SIZE] =
            (&mut state.ht4_hc[..HASH4_HC_SIZE]).try_into().unwrap();
        let prev: &mut [u16; MAX_WINDOW_SIZE] =
            (&mut state.prev_u16[..MAX_WINDOW_SIZE]).try_into().unwrap();
        let max_seqs = (end - start) / MIN_MATCH + 4;
        if state.seqs.len() < max_seqs {
            state.seqs.resize(max_seqs, MatchSeq::tail(0));
        }
        let seqs = &mut state.seqs[..max_seqs];
        let mut nseqs = 0usize;
        state.l1_freqs.fill(0);
        let freqs = &mut state.l1_freqs;
        let hash_limit = end.saturating_sub(3);
        let mut next_emit = start;

        while pos < end {
            while pos - base_w >= REBASE_STEP {
                for x in ht4.iter_mut() {
                    *x = x.saturating_sub(REBASE_U16);
                }
                for x in ht3.iter_mut() {
                    *x = x.saturating_sub(REBASE_U16);
                }
                for x in prev.iter_mut() {
                    *x = x.saturating_sub(REBASE_U16);
                }
                base_w += REBASE_STEP;
            }
            let span_end = end.min(base_w + REBASE_STEP);

            while pos < span_end {
                let limit = end - pos;
                if limit < min_len {
                    pos = end;
                    break;
                }
                let max_l = limit.min(MAX_MATCH);
                let cur_off = pos - base_w;
                let min_stored = cur_off as u16;
                let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                let mut best_len = min_len - 1;
                let mut best_dist = 0usize;

                if max_l >= 4 && pos + 3 < end {
                    let scan4 = u32::from_le_bytes(win[pos..pos + 4].try_into().unwrap());
                    let mut c3_raw = 0u16;
                    if allow_len3 {
                        let h3 = hash3_u24(scan4 & 0x00FF_FFFF);
                        c3_raw = ht3[h3];
                        ht3[h3] = stored;
                        if c3_raw > min_stored && c3_raw < stored {
                            let d3 = usize::from(stored - c3_raw);
                            #[allow(clippy::verbose_bit_mask)]
                            if d3 <= 8192
                                && let Some(cand3) = pos.checked_sub(d3)
                            {
                                let cval =
                                    u32::from_le_bytes(win[cand3..cand3 + 4].try_into().unwrap());
                                if cval == scan4 {
                                    best_len = extend_match_fast4(win, pos, cand3, max_l);
                                    best_dist = d3;
                                } else if ((cval ^ scan4) & 0x00FF_FFFF) == 0 {
                                    best_len = 3;
                                    best_dist = d3;
                                }
                            }
                        }
                    }
                    let h4 = hash4_hc_u32(scan4);
                    let mut cur = ht4[h4];
                    prev[pos & (MAX_WINDOW_SIZE - 1)] = cur;
                    ht4[h4] = stored;
                    if cur > min_stored && cur < stored {
                        if best_len >= 4 && cur == c3_raw {
                            cur = prev[(pos - best_dist) & (MAX_WINDOW_SIZE - 1)];
                        }
                        let nice = cfg.nice_len.min(max_l);
                        if best_len < nice && cur > min_stored && cur < stored {
                            let chain = if best_len >= cfg.good_len {
                                cfg.max_chain >> 2
                            } else {
                                cfg.max_chain
                            };
                            let cutoff = stored.saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16);
                            (best_len, best_dist) = hc_chain_search(
                                win,
                                prev,
                                pos,
                                cur,
                                stored,
                                cutoff,
                                scan4,
                                best_len,
                                best_dist,
                                chain,
                                cfg.good_len,
                                nice,
                                max_l,
                            );
                        }
                    }
                } else if allow_len3 && pos + 2 < end {
                    let b0 = win[pos];
                    let b1 = win[pos + 1];
                    let b2 = win[pos + 2];
                    let h3 = hash3_bytes(b0, b1, b2);
                    let c3 = ht3[h3];
                    ht3[h3] = stored;
                    if c3 > min_stored && c3 < stored {
                        let d3 = usize::from(stored - c3);
                        if d3 <= 8192
                            && let Some(cand3) = pos.checked_sub(d3)
                            && win[cand3] == b0
                            && win[cand3 + 1] == b1
                            && win[cand3 + 2] == b2
                        {
                            best_len = 3;
                            best_dist = d3;
                        }
                    }
                }

                let mlen = if best_dist == 0 { 0 } else { best_len };
                if mlen >= min_len {
                    tally_literals(
                        (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
                        &win[next_emit..pos],
                    );
                    let seq = MatchSeq::new((pos - next_emit) as u32, mlen, best_dist);
                    if nseqs < seqs.len() {
                        seqs[nseqs] = seq;
                        nseqs += 1;
                    }
                    freqs[256 + (usize::from(LEN_TO_SYM[mlen]) & 31)] += 1;
                    freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
                    let ins_end = (pos + mlen.min(cfg.max_insert)).min(hash_limit);
                    for p in pos + 1..ins_end {
                        let v4 = u32::from_le_bytes(win[p..p + 4].try_into().unwrap());
                        let h4 = hash4_hc_u32(v4);
                        prev[p & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                        ht4[h4] = ((p - base_w) + MAX_WINDOW_SIZE) as u16;
                    }
                    pos += mlen;
                    next_emit = pos;
                } else {
                    pos += 1;
                }
            }
        }
        tally_literals(
            (&mut freqs[..NUM_ACTIVE_LITLEN_SYMS]).try_into().unwrap(),
            &win[next_emit..end],
        );
        let litrun = (end - next_emit) as u32;
        if (litrun > 0 || nseqs == 0) && nseqs < seqs.len() {
            seqs[nseqs] = MatchSeq::tail(litrun);
            nseqs += 1;
        }
        state.base_w = base_w;
        nseqs
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tokenize_lazy_hc_tail(
        w: &[u8],
        ht4: &mut [u16; HASH4_HC_SIZE],
        ht3: &mut [u16; HASH3_SIZE],
        prev: &mut [u16; MAX_WINDOW_SIZE],
        seqs: &mut [MatchSeq],
        freqs: &mut [u32],
        allow_len3: bool,
        min_len: usize,
        mut pos: usize,
        mut base_w: usize,
        mut next_emit: usize,
        mut prev_len: usize,
        prev_dist: usize,
        mut nseqs: usize,
    ) -> (usize, usize, usize) {
        let end = w.len();
        while pos < end {
            while pos - base_w >= REBASE_STEP {
                Self::rebase_hc_tables(ht4, ht3, prev, allow_len3);
                base_w += REBASE_STEP;
            }
            let limit = end - pos;
            let have_prev = prev_len >= min_len;
            let min_req = if have_prev { prev_len } else { min_len };
            if limit < min_req && !have_prev {
                break;
            }
            let mut best_len = min_req - 1;
            let mut best_dist = 0usize;
            if allow_len3 && limit >= min_req && pos + 2 < end {
                let cur_off = pos - base_w;
                let min_stored = cur_off as u16;
                let stored = (cur_off + MAX_WINDOW_SIZE) as u16;
                let b0 = w[pos];
                let b1 = w[pos + 1];
                let b2 = w[pos + 2];
                let h3 = hash3_bytes(b0, b1, b2);
                let c3 = ht3[h3];
                ht3[h3] = stored;
                if min_req <= 3 && c3 > min_stored && c3 < stored {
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
            let mlen = if best_dist == 0 { 0 } else { best_len };
            if have_prev {
                let lazy_wins = mlen >= min_len
                    && ((best_dist.leading_zeros().cast_signed()
                        - prev_dist.leading_zeros().cast_signed())
                        > 2);
                if !lazy_wins {
                    let emit_mlen = prev_len.min(MAX_MATCH);
                    let emit_pos = pos - 1;
                    for &b in &w[next_emit..emit_pos] {
                        freqs[usize::from(b)] += 1;
                    }
                    let seq = MatchSeq::new((emit_pos - next_emit) as u32, emit_mlen, prev_dist);
                    if nseqs < seqs.len() {
                        seqs[nseqs] = seq;
                        nseqs += 1;
                    }
                    freqs[256 + (usize::from(LEN_TO_SYM[emit_mlen]) & 31)] += 1;
                    freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
                    prev_len = 0;
                    pos = pos + emit_mlen - 1;
                    next_emit = pos;
                    continue;
                }
            }
            if mlen >= min_len {
                for &b in &w[next_emit..pos] {
                    freqs[usize::from(b)] += 1;
                }
                let seq = MatchSeq::new((pos - next_emit) as u32, mlen, best_dist);
                if nseqs < seqs.len() {
                    seqs[nseqs] = seq;
                    nseqs += 1;
                }
                freqs[256 + (usize::from(LEN_TO_SYM[mlen]) & 31)] += 1;
                freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
                prev_len = 0;
                pos += mlen;
                next_emit = pos;
            } else {
                prev_len = 0;
                pos += 1;
            }
        }
        (base_w, next_emit, nseqs)
    }

    #[inline(never)]
    fn tokenize_lazy_hc<L: Len3Policy>(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        cfg: FastLevelCfg,
    ) -> usize {
        if let Some(dom_byte) = dominant_literal_byte(&win[start..end]) {
            Self::tokenize_lazy_hc_inner::<L, HasSkew>(
                state, win, start, end, min_len, cfg, dom_byte,
            )
        } else {
            Self::tokenize_lazy_hc_inner::<L, NoSkew>(state, win, start, end, min_len, cfg, 0)
        }
    }

    #[inline(never)]
    fn tokenize_lazy_hc_inner<L: Len3Policy, S: SkewPolicy>(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        min_len: usize,
        cfg: FastLevelCfg,
        dom_byte: u8,
    ) -> usize {
        let params = lazy_hc_params(L::ALLOW_LEN3, S::SKEWED, cfg, min_len);
        let eff_chain = params.eff_chain;
        let eff_lazy = params.eff_lazy;
        let eff_insert = params.eff_insert;
        let eff_nice = params.eff_nice;
        let eff_good_len = params.eff_good_len;
        let min_lazy = params.min_lazy;
        let ins3_cap = params.ins3_cap;
        let use_full_ht3 = ins3_cap > 0;
        let lazy_chain = params.lazy_chain;
        let mut pos = start;
        let mut base_w = state.base_w;
        let ht3: &mut [u16; HASH3_SIZE] = (&mut state.ht3_u16[..HASH3_SIZE]).try_into().unwrap();
        let ht4: &mut [u16; HASH4_HC_SIZE] =
            (&mut state.ht4_hc[..HASH4_HC_SIZE]).try_into().unwrap();
        let prev: &mut [u16; MAX_WINDOW_SIZE] =
            (&mut state.prev_u16[..MAX_WINDOW_SIZE]).try_into().unwrap();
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

        while pos < hash_limit {
            while pos - base_w >= REBASE_STEP {
                Self::rebase_hc_tables(ht4, ht3, prev, L::ALLOW_LEN3);
                base_w += REBASE_STEP;
            }
            let span_end = hash_limit.min(base_w + REBASE_STEP);

            while pos < span_end {
                let limit = end - pos;
                let have_prev = prev_len >= min_len;
                let (min_req, chain_lim) =
                    S::pick_req_chain(have_prev, min_len, prev_len, eff_chain, lazy_chain, misses);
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
                    let want_ht3 = S::can_ht3(min_req, rle_cont, misses);
                    let c3_raw = L::read_ht3(ht3, scan4, stored, want_ht3);
                    let h4 = hash4_hc_u32(scan4);
                    let cur = ht4[h4];
                    if !rle_cont {
                        prev[pos & (MAX_WINDOW_SIZE - 1)] = cur;
                        ht4[h4] = stored;
                    }
                    if cur > min_stored && cur < stored {
                        let nice = eff_nice.min(max_l);
                        if best_len < nice {
                            let chain = chain_lim;
                            let cutoff = stored.saturating_sub(pos.min(MAX_WINDOW_SIZE - 1) as u16);
                            (best_len, best_dist) = hc_chain_search(
                                w,
                                prev,
                                pos,
                                cur,
                                stored,
                                cutoff,
                                scan4,
                                best_len,
                                best_dist,
                                chain,
                                eff_good_len,
                                nice,
                                max_l,
                            );
                        }
                    }
                    L::resolve_ht3(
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
                    S::filter_match(w, pos, dom_byte, best_len, &mut best_dist);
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
                if have_prev {
                    let lazy_wins = mlen >= min_len
                        && (mlen > prev_len + 1
                            || (mlen == prev_len + 1 && (prev_dist > 128 || best_dist <= 8192))
                            || (mlen == prev_len
                                && (best_dist.leading_zeros().cast_signed()
                                    - prev_dist.leading_zeros().cast_signed())
                                    > 2));
                    if !lazy_wins {
                        emit_mlen = prev_len.min(MAX_MATCH);
                        emit_pos = pos - 1;
                        emit_dist = prev_dist;
                        next_pos = pos + emit_mlen - 1;
                    }
                }
                if emit_mlen == 0 {
                    if eff_lazy > 0 && mlen >= min_lazy && mlen < eff_lazy && pos + mlen < end {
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
                        pos += 1;
                        continue;
                    }
                }
                misses = 0;
                for &b in &w[next_emit..emit_pos] {
                    freqs[usize::from(b)] += 1;
                }
                let seq = MatchSeq::new((emit_pos - next_emit) as u32, emit_mlen, emit_dist);
                if nseqs < seqs.len() {
                    seqs[nseqs] = seq;
                    nseqs += 1;
                }
                freqs[256 + (usize::from(LEN_TO_SYM[emit_mlen]) & 31)] += 1;
                freqs[NUM_ACTIVE_LITLEN_SYMS + (usize::from(seq.d_sym) & 31)] += 1;
                if emit_dist > 1 || emit_mlen <= 6 {
                    let ins_count = emit_mlen - usize::from(emit_pos != pos);
                    let ins_end = (pos + ins_count.min(eff_insert)).min(hash_limit);
                    let ins3_end = if use_full_ht3 {
                        (pos + ins_count.min(ins3_cap)).min(ins_end)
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
                        let h4 = hash4_hc_u32(v4);
                        prev[p & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                        ht4[h4] = st_p;
                    }
                    for p in ins3_end.max(pos + 1)..ins_end {
                        let v4 = u32::from_le_bytes(w[p..p + 4].try_into().unwrap());
                        if v4 == prev_v4 && v4 == v4.rotate_right(8) {
                            continue;
                        }
                        prev_v4 = v4;
                        let st_p = ((p - base_w) + MAX_WINDOW_SIZE) as u16;
                        let h4 = hash4_hc_u32(v4);
                        prev[p & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                        ht4[h4] = st_p;
                    }
                    if emit_mlen > eff_insert {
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
                                    let h4 = hash4_hc_u32(v4);
                                    prev[p_extra & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                                    ht4[h4] = st_p;
                                }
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
                                if use_full_ht3 {
                                    ht3[hash3_u24(v4 & 0x00FF_FFFF)] = st_p;
                                }
                                let h4 = hash4_hc_u32(v4);
                                prev[p_last & (MAX_WINDOW_SIZE - 1)] = ht4[h4];
                                ht4[h4] = st_p;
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
                w,
                ht4,
                ht3,
                prev,
                seqs,
                freqs,
                L::ALLOW_LEN3,
                min_len,
                pos,
                base_w,
                next_emit,
                prev_len,
                prev_dist,
                nseqs,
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
    fn tokenize_near_optimal(
        state: &mut CompressorState,
        win: &[u8],
        start: usize,
        end: usize,
        cfg: FastLevelCfg,
    ) {
        let len = end - start;
        state.match_offsets.clear();
        state.match_pool.clear();
        let mut litlen_freq = [0u32; NUM_ACTIVE_LITLEN_SYMS];
        let mut dist_freq = [0u32; NUM_ACTIVE_DIST_SYMS];
        let max_depth = cfg.max_chain;
        let nice = cfg.nice_len;

        let mut i = 0usize;
        while i < len {
            let pos = start + i;
            while pos - state.base_w >= REBASE_STEP {
                state.rebase_bt();
            }
            let span_limit = (end - start).min(i + (REBASE_STEP - (pos - state.base_w)));

            while i < span_limit {
                state.match_offsets.push(state.match_pool.len() as u32);
                let pos = start + i;
                litlen_freq[usize::from(win[pos])] += 1;
                let rem = len - i;
                let max_l = rem.min(MAX_MATCH);
                let mut best_l = MIN_MATCH - 1;
                let mut best_d = 0usize;

                if max_l >= MIN_MATCH && pos + 2 < end {
                    let cur_off = pos - state.base_w;
                    let min_stored = cur_off as u16;
                    let stored = (cur_off + MAX_WINDOW_SIZE) as u16;

                    let b0 = win[pos];
                    let b1 = win[pos + 1];
                    let b2 = win[pos + 2];
                    let h3 = hash3_bytes(b0, b1, b2);
                    let cand3_stored = state.ht3_u16[h3];
                    state.ht3_u16[h3] = stored;
                    if cand3_stored > min_stored && cand3_stored < stored {
                        let d3 = usize::from(stored - cand3_stored);
                        if d3 <= 2048 && d3 <= pos {
                            let cand3 = pos - d3;
                            if win[cand3] == b0 && win[cand3 + 1] == b1 && win[cand3 + 2] == b2 {
                                let d3_sym = distance_to_symbol(d3) as u32;
                                state.match_pool.push((d3_sym << 23) | ((d3 - 1) as u32));
                                best_l = 3;
                                best_d = d3;
                            }
                        }
                    }

                    if max_l >= 4 && pos + 3 < end {
                        let v4 = u32::from_le_bytes([b0, b1, b2, win[pos + 3]]);
                        let h4 = hash4_hc_u32(v4);
                        let mut cur = state.ht4_hc[h4];
                        state.ht4_hc[h4] = stored;

                        let pos_slot = pos & (MAX_WINDOW_SIZE - 1);
                        let mut left_is_right_branch = false;
                        let mut left_idx = pos_slot;
                        let mut right_is_right_branch = true;
                        let mut right_idx = pos_slot;
                        let mut match_len_left = 0usize;
                        let mut match_len_right = 0usize;
                        let nice_l = nice.min(max_l);
                        let mut spliced = false;

                        for _ in 0..max_depth {
                            if cur <= min_stored || cur >= stored {
                                break;
                            }
                            let d = usize::from(stored - cur);
                            let cand = pos - d;
                            let l_start = match_len_left.min(match_len_right);
                            let l = extend_match_len(win, pos, cand, max_l, l_start);
                            if l > best_l && l >= 4 {
                                let d_sym = distance_to_symbol(d) as u32;
                                state.match_pool.push(
                                    (d_sym << 23) | (((l - 3) as u32) << 15) | ((d - 1) as u32),
                                );
                                best_l = l;
                                best_d = d;
                                if l >= nice_l {
                                    if l >= MAX_MATCH {
                                        let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                                        let [cl, cr] = state.bt_child[c_slot];
                                        state.bt_child[left_idx]
                                            [usize::from(left_is_right_branch)] = cl;
                                        state.bt_child[right_idx]
                                            [usize::from(right_is_right_branch)] = cr;
                                        spliced = true;
                                    }
                                    break;
                                }
                            }
                            let c_slot = cand & (MAX_WINDOW_SIZE - 1);
                            if win[cand + l] < win[pos + l] {
                                state.bt_child[left_idx][usize::from(left_is_right_branch)] = cur;
                                left_idx = c_slot;
                                left_is_right_branch = true;
                                cur = state.bt_child[c_slot][1];
                                match_len_left = l;
                            } else {
                                state.bt_child[right_idx][usize::from(right_is_right_branch)] = cur;
                                right_idx = c_slot;
                                right_is_right_branch = false;
                                cur = state.bt_child[c_slot][0];
                                match_len_right = l;
                            }
                        }
                        if !spliced {
                            state.bt_child[left_idx][usize::from(left_is_right_branch)] = 0;
                            state.bt_child[right_idx][usize::from(right_is_right_branch)] = 0;
                        }
                    }
                }

                if best_l >= MAX_MATCH && best_d == 1 {
                    for k in 1..best_l {
                        litlen_freq[usize::from(win[pos + k])] += 1;
                        state.match_offsets.push(state.match_pool.len() as u32);
                    }
                    i += best_l;
                } else {
                    i += 1;
                }
            }
        }
        state.match_offsets.push(state.match_pool.len() as u32);

        for pass in 0..=cfg.near_optimal_passes {
            if pass == 0 {
                litlen_freq[END_OF_BLOCK] = 1;
                compute_huffman_lengths(
                    &litlen_freq,
                    MAX_BITS,
                    &mut state.litlen_lens,
                    &mut state.emit.huffman,
                );
                for sym in 0..=END_OF_BLOCK {
                    let l = state.litlen_lens[sym];
                    let bits = if l == 0 { 13 } else { u32::from(l) };
                    state.litlen_cost[sym] = bits << 4;
                }
                for (dst, &len_b) in state.litlen_cost[257..NUM_ACTIVE_LITLEN_SYMS]
                    .iter_mut()
                    .zip(&FIXED_LITLEN_LENS[257..NUM_ACTIVE_LITLEN_SYMS])
                {
                    *dst = u32::from(len_b) << 4;
                }
                for sym in 0..NUM_ACTIVE_DIST_SYMS {
                    state.dist_sym_cost[sym] =
                        (u32::from(FIXED_DIST_LENS[sym]) + u32::from(DIST_EXTRA[sym])) << 4;
                }
            } else {
                litlen_freq.fill(0);
                dist_freq.fill(0);
                let mut bpos = start;
                for &seq in &state.seqs {
                    let lr = seq.litrun as usize;
                    for &b in &win[bpos..bpos + lr] {
                        litlen_freq[usize::from(b)] += 1;
                    }
                    bpos += lr;
                    if seq.dist != 0 {
                        let mlen = usize::from(seq.len_m3) + MIN_MATCH;
                        litlen_freq[usize::from(LEN_TO_SYM[mlen])] += 1;
                        dist_freq[usize::from(seq.d_sym)] += 1;
                        bpos += mlen;
                    }
                }
                litlen_freq[END_OF_BLOCK] = 1;
                compute_huffman_lengths(
                    &litlen_freq,
                    MAX_BITS,
                    &mut state.litlen_lens,
                    &mut state.emit.huffman,
                );
                compute_huffman_lengths(
                    &dist_freq,
                    MAX_BITS,
                    &mut state.dist_lens,
                    &mut state.emit.huffman,
                );
                for (sym, &l) in state.litlen_lens.iter().enumerate() {
                    let bits = if l == 0 { 13 } else { u32::from(l) };
                    state.litlen_cost[sym] = bits << 4;
                }
                for (sym, &l) in state.dist_lens.iter().enumerate() {
                    let bits = if l == 0 { 11 } else { u32::from(l) };
                    state.dist_sym_cost[sym] = (bits + u32::from(DIST_EXTRA[sym])) << 4;
                }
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

            let mut cur_i = 0usize;
            while cur_i < len {
                let cur_cost = state.dp[cur_i].cost;
                let lit_c = cur_cost + state.litlen_cost[usize::from(win[start + cur_i])];
                if lit_c < state.dp[cur_i + 1].cost {
                    state.dp[cur_i + 1] = DpNode {
                        cost: lit_c,
                        len: 1,
                        dist: 0,
                    };
                }

                let m_start = state.match_offsets[cur_i] as usize;
                let m_end = state.match_offsets[cur_i + 1] as usize;
                let mut prev_mlen = MIN_MATCH - 1;
                let mut jumped_rle = false;
                for m_idx in m_start..m_end {
                    let packed = state.match_pool[m_idx];
                    let d_sym = (packed >> 23) as usize;
                    let mlen = ((packed >> 15) & 0xFF) as usize + 3;
                    let d = (packed & 0x7FFF) as usize + 1;
                    let base_c = cur_cost + state.dist_sym_cost[d_sym];
                    for k in (prev_mlen + 1)..=mlen {
                        let total_c = base_c + state.len_cost[k];
                        if total_c < state.dp[cur_i + k].cost {
                            state.dp[cur_i + k] = DpNode {
                                cost: total_c,
                                len: k as u16,
                                dist: d as u16,
                            };
                        }
                    }
                    prev_mlen = mlen;
                    if mlen >= MAX_MATCH && d == 1 {
                        cur_i += mlen;
                        jumped_rle = true;
                        break;
                    }
                }
                if !jumped_rle {
                    cur_i += 1;
                }
            }

            state.seqs.clear();
            state.seqs.push(MatchSeq::tail(0));
            let mut cursor = len;
            let mut run = 0u32;
            while cursor > 0 {
                let node = state.dp[cursor];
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
    tables: Box<InflateTables>,
    fast: Box<FastDecompLuts>,
    cl_lut: [u16; 128],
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
            tables: Box::new(InflateTables::new()),
            fast: Box::new(FastDecompLuts::new()),
            cl_lut: [0u16; 128],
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

    #[inline]
    fn ensure_hdr_bits(
        input: &[u8],
        in_pos: &mut usize,
        bitbuf: &mut u64,
        bits: &mut u8,
        need: u8,
        msg: &'static str,
    ) -> Result<()> {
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
            Self::ensure_hdr_bits(
                input,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                3,
                "truncated DEFLATE block header",
            )?;
            let hdr = (bitbuf & 0x7) as u32;
            bitbuf >>= 3;
            bits -= 3;
            let bfinal = (hdr & 1) != 0;
            let btype = hdr >> 1;

            match btype {
                0 => {
                    let rem = bits % 8;
                    bitbuf >>= rem;
                    bits -= rem;
                    let mut hdr_bytes = [0u8; 4];
                    for b in &mut hdr_bytes {
                        if bits >= 8 {
                            *b = (bitbuf & 0xFF) as u8;
                            bitbuf >>= 8;
                            bits -= 8;
                        } else if in_pos < input.len() {
                            *b = input[in_pos];
                            in_pos += 1;
                        } else {
                            return Err(DeflateError::CorruptStream(
                                "truncated stored block header",
                            ));
                        }
                    }
                    let len = u16::from_le_bytes([hdr_bytes[0], hdr_bytes[1]]);
                    let nlen = u16::from_le_bytes([hdr_bytes[2], hdr_bytes[3]]);
                    if (len ^ nlen) != 0xFFFF {
                        return Err(DeflateError::CorruptStream("stored block length mismatch"));
                    }
                    let ulen = usize::from(len);
                    if out_pos + ulen > output.len() {
                        return Err(DeflateError::OutputBufferTooSmall);
                    }
                    let mut copied = 0usize;
                    while copied < ulen && bits >= 8 {
                        output[out_pos + copied] = (bitbuf & 0xFF) as u8;
                        bitbuf >>= 8;
                        bits -= 8;
                        copied += 1;
                    }
                    let rem_copy = ulen - copied;
                    if in_pos + rem_copy > input.len() {
                        return Err(DeflateError::CorruptStream(
                            "truncated stored block payload",
                        ));
                    }
                    output[out_pos + copied..out_pos + ulen]
                        .copy_from_slice(&input[in_pos..in_pos + rem_copy]);
                    in_pos += rem_copy;
                    out_pos += ulen;
                }
                1 => {
                    let mut fst = FastDecompState {
                        in_pos,
                        out_pos,
                        bitbuf,
                        bits,
                    };
                    let hit_eob = decode_block_symbols_fast::<PackOne, CopyShort16>(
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
                            &FIXED_INFLATE_TABLES,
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
                    Self::ensure_hdr_bits(
                        input,
                        &mut in_pos,
                        &mut bitbuf,
                        &mut bits,
                        14,
                        "truncated dynamic block header",
                    )?;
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
                    for &cl_idx in &CL_ORDER[..hclen] {
                        if bits < 3 {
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
                    build_cl_fast7(&cl_lens, &mut self.cl_lut)?;

                    let total = hlit + hdist;
                    let mut lens = [0u8; NUM_ACTIVE_LITLEN_SYMS + NUM_DIST_SYMS];
                    let mut idx = 0usize;
                    while idx < total {
                        if bits < 16 {
                            if let Some(iq) = input.get(in_pos..in_pos + 8) {
                                let w = u64::from_le_bytes(iq.try_into().unwrap());
                                bitbuf |= w << (bits & 63);
                                in_pos += usize::from((63 - bits) >> 3);
                                bits |= 0x38;
                            } else {
                                while bits < 7 && in_pos < input.len() {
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
                                lens[idx..idx + rep].fill(val);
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

                    // Select 3-tier copy order purely from Huffman match-length code weights:
                    // 2 = Ultra64 (>=19B >=26%), 1 = Med32 (>=11B >=26%), 0 = Short16.
                    let mut wl = 0u64;
                    let mut wl19 = 0u64;
                    let mut wm = 0u64;
                    for (s, &l) in lens[257..hlit].iter().enumerate() {
                        if l != 0 && l <= 15 {
                            let w = 1u64 << (15 - l);
                            wm += w;
                            if s + 257 >= 265 {
                                wl += w;
                            }
                            if s + 257 >= 269 {
                                wl19 += w;
                            }
                        }
                    }
                    let copy_mode: u8 = if wm > 0 && wl19 * 100 >= wm * 26 {
                        2
                    } else {
                        u8::from(wm > 0 && wl * 100 >= wm * 26)
                    };

                    let pack2 = build_fast_table(false, &lens[..hlit], &mut self.fast.ll_lut)?;
                    build_fast_table(true, &lens[hlit..total], &mut self.fast.d_lut)?;
                    let mut fst = FastDecompState {
                        in_pos,
                        out_pos,
                        bitbuf,
                        bits,
                    };
                    let hit_eob = match (copy_mode, pack2) {
                        (2, true) => decode_block_symbols_fast::<PackTwo, CopyUltra64>(
                            &self.fast, input, output, &mut fst,
                        ),
                        (2, false) => decode_block_symbols_fast::<PackOne, CopyUltra64>(
                            &self.fast, input, output, &mut fst,
                        ),
                        (1, true) => decode_block_symbols_fast::<PackTwo, CopyMed32>(
                            &self.fast, input, output, &mut fst,
                        ),
                        (1, false) => decode_block_symbols_fast::<PackOne, CopyMed32>(
                            &self.fast, input, output, &mut fst,
                        ),
                        (_, true) => decode_block_symbols_fast::<PackTwo, CopyShort16>(
                            &self.fast, input, output, &mut fst,
                        ),
                        (_, false) => decode_block_symbols_fast::<PackOne, CopyShort16>(
                            &self.fast, input, output, &mut fst,
                        ),
                    };
                    in_pos = fst.in_pos;
                    out_pos = fst.out_pos;
                    bitbuf = fst.bitbuf;
                    bits = fst.bits;
                    if !hit_eob {
                        if bits >= 0xFD {
                            return Err(fast_loop_err(bits - 0xFB));
                        }
                        self.tables
                            .build_dynamic(&lens[..hlit], &lens[hlit..total])?;
                        Self::decode_block_symbols_tail(
                            &self.tables,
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

    #[inline(never)]
    fn decode_block_symbols_tail(
        tables: &InflateTables,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
        bitbuf: &mut u64,
        bits: &mut u8,
    ) -> Result<()> {
        // Exact boundary tail loop: check output capacity BEFORE validating distance/extra bits.
        loop {
            let entry = try_read_huffman(&tables.litlen.entries, 11, bitbuf, bits, input, in_pos)
                .ok_or(DeflateError::CorruptStream(
                "unexpected EOF in DEFLATE block",
            ))?;
            match entry_kind(entry) {
                KIND_LITERAL => {
                    if *out_pos >= output.len() {
                        return Err(DeflateError::OutputBufferTooSmall);
                    }
                    output[*out_pos] = entry_value(entry) as u8;
                    *out_pos += 1;
                }
                KIND_EOB => return Ok(()),
                KIND_INVALID => {
                    return Err(DeflateError::CorruptStream("invalid literal/length symbol"));
                }
                _ => {
                    let lextra = entry_extra(entry);
                    while *bits < lextra {
                        if *in_pos >= input.len() {
                            return Err(DeflateError::CorruptStream(
                                "unexpected EOF reading length extra bits",
                            ));
                        }
                        *bitbuf |= u64::from(input[*in_pos]) << *bits;
                        *bits += 8;
                        *in_pos += 1;
                    }
                    let mlen =
                        entry_value(entry) + ((*bitbuf & mask64(u32::from(lextra) & 15)) as usize);
                    *bitbuf >>= lextra;
                    *bits -= lextra;

                    if *out_pos + mlen > output.len() {
                        return Err(DeflateError::OutputBufferTooSmall);
                    }

                    let de = try_read_huffman(&tables.dist.entries, 9, bitbuf, bits, input, in_pos)
                        .ok_or(DeflateError::CorruptStream(
                            "unexpected EOF reading distance symbol",
                        ))?;
                    if entry_kind(de) == KIND_INVALID {
                        return Err(DeflateError::CorruptStream("invalid distance symbol"));
                    }
                    let dextra = entry_extra(de);
                    while *bits < dextra {
                        if *in_pos >= input.len() {
                            return Err(DeflateError::CorruptStream(
                                "unexpected EOF reading distance extra bits",
                            ));
                        }
                        *bitbuf |= u64::from(input[*in_pos]) << *bits;
                        *bits += 8;
                        *in_pos += 1;
                    }
                    let dist =
                        entry_value(de) + ((*bitbuf & mask64(u32::from(dextra) & 15)) as usize);
                    *bitbuf >>= dextra;
                    *bits -= dextra;

                    if dist > *out_pos || dist > MAX_WINDOW_SIZE {
                        return Err(DeflateError::CorruptStream(
                            "distance exceeds decoded output",
                        ));
                    }
                    copy_match_in_slice(output, *out_pos, dist, mlen);
                    *out_pos += mlen;
                }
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
            d_lut: [0; 1024],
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
            for mode in [2u8, 1, 0] {
                let mut st = FastDecompState {
                    in_pos: 0,
                    out_pos: 0,
                    bitbuf: 0,
                    bits: 0,
                };
                buf.fill(0);
                let rc = match (pk, mode) {
                    (true, 2) => decode_block_symbols_fast_with_level::<PackTwo, CopyUltra64>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                    (true, 1) => decode_block_symbols_fast_with_level::<PackTwo, CopyMed32>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                    (true, _) => decode_block_symbols_fast_with_level::<PackTwo, CopyShort16>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                    (false, 2) => decode_block_symbols_fast_with_level::<PackOne, CopyUltra64>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                    (false, 1) => decode_block_symbols_fast_with_level::<PackOne, CopyMed32>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                    (false, _) => decode_block_symbols_fast_with_level::<PackOne, CopyShort16>(
                        tiff_simd::SimdLevel::Scalar,
                        tbl,
                        src,
                        &mut buf,
                        &mut st,
                    ),
                };
                assert_eq!(rc, 1, "pk={pk} mode={mode}");
                assert_eq!(&buf[..st.out_pos], exp, "pk={pk} mode={mode}");
            }
        };
        run_modes(true, &luts, &sym_padded, &expected);

        let mut ll_np = [0u8; 286];
        for slot in &mut ll_np[b'A' as usize..b'A' as usize + 27] {
            *slot = 5;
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
            bw_np.push(u32::from(ll_np_c[s]), 5);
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
            bw_np.push(u32::from(ll_np_c[s]), 5);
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
            for &(sym, dsym) in &[(285usize, 10usize), (285, 8), (285, 0), (265, 4), (265, 2)] {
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

        // Invalid slot (`0x7000_0001`) inside `ll_lut` subtable triggers `b = 0xFD` break.
        let mut bad_luts = Box::new(FastDecompLuts {
            ll_lut: [0x8000_0000 | (u32::from(b'A') << 8) | 1; 3072],
            d_lut: [0x0001_0001; 1024],
        });
        bad_luts.ll_lut[0] = 0x4000_000B | (2048 << 16) | (1 << 8);
        bad_luts.ll_lut[2048] = 0x7000_0001;
        let zeros = vec![0u8; 64];
        let mut out_bad = vec![0u8; 1024];
        let mut bad_st = FastDecompState {
            in_pos: 0,
            out_pos: 0,
            bitbuf: 0,
            bits: 0,
        };
        let rc_bad = decode_block_symbols_fast_with_level::<PackOne, CopyShort16>(
            tiff_simd::SimdLevel::detect(),
            &bad_luts,
            &zeros,
            &mut out_bad,
            &mut bad_st,
        );
        assert_eq!(rc_bad, 0);
        assert_eq!(bad_st.bits, 0xFD);
        assert!(matches!(
            fast_loop_err(bad_st.bits - 0xFB),
            DeflateError::CorruptStream(_)
        ));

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
