// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 1951 canonical Huffman encoding, length-limited Package-Merge code construction,
//! and 11-bit primary + secondary lookup table decoding.

use crate::error::{DeflateError, Result};

/// Maximum RFC 1951 Huffman code bit length for literal/length and distance alphabets.
pub const MAX_BITS: usize = 15;
/// Maximum RFC 1951 Huffman code bit length for the code-length alphabet.
pub const MAX_CL_BITS: usize = 7;
/// Number of symbols in the literal/length alphabet (`0..=287`, with `286..=287` unused).
pub const NUM_LITLEN_SYMS: usize = 288;
/// Number of active literal/length symbols (`0..=285`).
pub const NUM_ACTIVE_LITLEN_SYMS: usize = 286;
/// Number of symbols in the distance alphabet (`0..=31`, with `30..=31` unused).
pub const NUM_DIST_SYMS: usize = 32;
/// Number of active distance symbols (`0..=29`).
pub const NUM_ACTIVE_DIST_SYMS: usize = 30;
/// Number of symbols in the code-length alphabet (`0..=18`).
pub const NUM_CL_SYMS: usize = 19;

/// End-of-block symbol in the literal/length alphabet.
pub const END_OF_BLOCK: usize = 256;

/// Transmission order of the 19 code-length symbols in dynamic blocks (RFC 1951 §3.2.7).
pub const CL_ORDER: [usize; NUM_CL_SYMS] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Base lengths for literal/length codes `257..=285` (RFC 1951 §3.2.5).
pub const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for literal/length codes `257..=285` (RFC 1951 §3.2.5).
pub const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for distance codes `0..=29` (RFC 1951 §3.2.5).
pub const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance codes `0..=29` (RFC 1951 §3.2.5).
pub const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Fixed Huffman literal/length code lengths (RFC 1951 §3.2.6).
pub const FIXED_LITLEN_LENS: [u8; NUM_LITLEN_SYMS] = {
    let mut lens = [0u8; NUM_LITLEN_SYMS];
    let mut i = 0;
    while i <= 143 {
        lens[i] = 8;
        i += 1;
    }
    while i <= 255 {
        lens[i] = 9;
        i += 1;
    }
    while i <= 279 {
        lens[i] = 7;
        i += 1;
    }
    while i <= 287 {
        lens[i] = 8;
        i += 1;
    }
    lens
};

/// Fixed Huffman distance code lengths (`5` bits for codes `0..=31`, RFC 1951 §3.2.6).
pub const FIXED_DIST_LENS: [u8; NUM_DIST_SYMS] = [5; NUM_DIST_SYMS];

/// Lookup mapping match length (`3..=258`) to RFC 1951 symbol (`257..=285`).
pub const LEN_TO_SYM: [u16; 259] = {
    let mut map = [0u16; 259];
    let mut code = 0usize;
    while code < 28 {
        let base = LENGTH_BASE[code] as usize;
        let next = LENGTH_BASE[code + 1] as usize;
        let mut l = base;
        while l < next {
            map[l] = 257 + code as u16;
            l += 1;
        }
        code += 1;
    }
    map[258] = 285;
    map
};

/// Two-stage lookup mapping distance (`1..=32768`) to RFC 1951 distance symbol (`0..=29`).
pub const DIST_TO_SYM: [u8; 512] = {
    let mut map = [0u8; 512];
    let mut code = 0usize;
    while code < 16 {
        let base = DIST_BASE[code] as usize - 1;
        let count = 1usize << DIST_EXTRA[code];
        let mut k = 0;
        while k < count {
            map[base + k] = code as u8;
            k += 1;
        }
        code += 1;
    }
    while code < 30 {
        let base = (DIST_BASE[code] as usize - 1) >> 7;
        let count = 1usize << (DIST_EXTRA[code] - 7);
        let mut k = 0;
        while k < count {
            map[256 + base + k] = code as u8;
            k += 1;
        }
        code += 1;
    }
    map
};

/// Map a match distance (`1..=32768`) to its distance alphabet symbol (`0..=29`).
#[inline]
#[must_use]
pub fn distance_to_symbol(dist: usize) -> usize {
    debug_assert!((1..=32768).contains(&dist));
    let d = dist - 1;
    if d < 256 {
        usize::from(DIST_TO_SYM[d])
    } else {
        usize::from(DIST_TO_SYM[256 + (d >> 7)])
    }
}

/// Bit-reverse the lowest `len` bits of `code` (`1 <= len <= 15`).
#[inline]
#[must_use]
pub const fn reverse_bits(code: u32, len: u8) -> u16 {
    (code as u16).reverse_bits() >> (16 - len)
}

/// Build bit-reversed canonical Huffman codes from symbol `lengths` into `codes_out`.
pub const fn build_canonical_codes_const(lengths: &[u8], codes_out: &mut [u16]) {
    let mut count = [0u16; MAX_BITS + 1];
    let mut i = 0;
    while i < lengths.len() {
        let l = lengths[i] as usize;
        if l > 0 {
            count[l] += 1;
        }
        i += 1;
    }
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    let mut bits = 1;
    while bits <= MAX_BITS {
        code = (code + count[bits - 1] as u32) << 1;
        next_code[bits] = code;
        bits += 1;
    }
    let mut sym = 0;
    while sym < lengths.len() {
        let l = lengths[sym];
        if l != 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = c + 1;
            codes_out[sym] = reverse_bits(c, l);
        } else {
            codes_out[sym] = 0;
        }
        sym += 1;
    }
}

/// Build bit-reversed canonical Huffman codes from symbol `lengths` into `codes_out`.
pub fn build_canonical_codes(lengths: &[u8], codes_out: &mut [u16]) {
    build_canonical_codes_const(lengths, codes_out);
}

/// Fixed literal/length bit-reversed canonical Huffman codes.
pub const FIXED_LITLEN_CODES: [u16; NUM_LITLEN_SYMS] = {
    let mut codes = [0u16; NUM_LITLEN_SYMS];
    build_canonical_codes_const(&FIXED_LITLEN_LENS, &mut codes);
    codes
};

/// Fixed distance bit-reversed canonical Huffman codes.
pub const FIXED_DIST_CODES: [u16; NUM_DIST_SYMS] = {
    let mut codes = [0u16; NUM_DIST_SYMS];
    build_canonical_codes_const(&FIXED_DIST_LENS, &mut codes);
    codes
};

/// Single internal node in the Package-Merge DAG.
#[derive(Clone, Copy)]
struct PmNode {
    weight: u64,
    left: u16,
    right: u16,
}

/// Reusable scratch buffers for length-limited Package-Merge Huffman construction.
pub struct HuffmanScratch {
    leaves: Vec<(u64, u16)>,
    nodes: Vec<PmNode>,
    curr: Vec<u16>,
    pairs: Vec<u16>,
    next: Vec<u16>,
    counts: Vec<u8>,
}

impl Default for HuffmanScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl HuffmanScratch {
    /// Allocate reusable scratch space for Huffman tree construction.
    #[must_use]
    pub fn new() -> Self {
        Self {
            leaves: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS),
            nodes: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS * MAX_BITS),
            curr: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS * 2),
            pairs: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS),
            next: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS * 2),
            counts: Vec::with_capacity(NUM_ACTIVE_LITLEN_SYMS * MAX_BITS),
        }
    }
}

/// Compute optimal length-limited Huffman code lengths (`<= max_bits`) using Package-Merge.
pub fn compute_huffman_lengths(
    freqs: &[u32],
    max_bits: usize,
    lens_out: &mut [u8],
    scratch: &mut HuffmanScratch,
) {
    debug_assert!(freqs.len() == lens_out.len());
    debug_assert!((1..=MAX_BITS).contains(&max_bits));

    lens_out.fill(0);

    if freqs.len() <= NUM_LITLEN_SYMS {
        let mut leaves = [(0u64, 0u16); NUM_LITLEN_SYMS];
        let mut leaf_count = 0usize;
        for (sym, &freq) in freqs.iter().enumerate() {
            if freq > 0 {
                leaves[leaf_count] = (u64::from(freq), sym as u16);
                leaf_count += 1;
            }
        }
        if leaf_count == 0 {
            return;
        }
        if leaf_count <= 2 {
            for &(_, sym) in &leaves[..leaf_count] {
                lens_out[usize::from(sym)] = 1;
            }
            return;
        }
        leaves[..leaf_count].sort_unstable();
        let mut weights = [0u64; NUM_LITLEN_SYMS * 2];
        let mut parent = [0u16; NUM_LITLEN_SYMS * 2];
        for idx in 0..leaf_count {
            weights[idx] = leaves[idx].0;
        }
        let mut leaf_idx = 0usize;
        let mut r_head = leaf_count;
        let mut r_tail = leaf_count;
        for node_idx in leaf_count..(2 * leaf_count - 1) {
            let left = if leaf_idx < leaf_count
                && (r_head >= r_tail || weights[leaf_idx] <= weights[r_head])
            {
                let res = leaf_idx;
                leaf_idx += 1;
                res
            } else {
                let res = r_head;
                r_head += 1;
                res
            };
            let right = if leaf_idx < leaf_count
                && (r_head >= r_tail || weights[leaf_idx] <= weights[r_head])
            {
                let res = leaf_idx;
                leaf_idx += 1;
                res
            } else {
                let res = r_head;
                r_head += 1;
                res
            };
            weights[node_idx] = weights[left] + weights[right];
            parent[left] = node_idx as u16;
            parent[right] = node_idx as u16;
            r_tail = node_idx + 1;
        }
        let mut depths = [0u8; NUM_LITLEN_SYMS * 2];
        let root = 2 * leaf_count - 2;
        for idx in (0..root).rev() {
            depths[idx] = depths[usize::from(parent[idx])] + 1;
        }
        let mut exceeds = false;
        for &d in &depths[..leaf_count] {
            if usize::from(d) > max_bits {
                exceeds = true;
                break;
            }
        }
        if !exceeds {
            for i in 0..leaf_count {
                lens_out[usize::from(leaves[i].1)] = depths[i];
            }
            return;
        }
        scratch.leaves.clear();
        scratch.leaves.extend_from_slice(&leaves[..leaf_count]);
    } else {
        scratch.leaves.clear();
        for (sym, &freq) in freqs.iter().enumerate() {
            if freq > 0 {
                scratch.leaves.push((u64::from(freq), sym as u16));
            }
        }
        let n = scratch.leaves.len();
        if n == 0 {
            return;
        }
        if n <= 2 {
            for &(_, sym) in &scratch.leaves {
                lens_out[usize::from(sym)] = 1;
            }
            return;
        }
        scratch.leaves.sort_unstable();
    }

    let n = scratch.leaves.len();
    scratch.nodes.clear();
    scratch.curr.clear();
    for (idx, &(weight, sym)) in scratch.leaves.iter().enumerate() {
        scratch.nodes.push(PmNode {
            weight,
            left: u16::MAX,
            right: sym,
        });
        scratch.curr.push(idx as u16);
    }

    for _step in 1..max_bits {
        scratch.pairs.clear();
        scratch.next.clear();
        for pair in scratch.curr.chunks_exact(2) {
            let a = pair[0];
            let b = pair[1];
            let weight =
                scratch.nodes[usize::from(a)].weight + scratch.nodes[usize::from(b)].weight;
            let idx = scratch.nodes.len() as u16;
            scratch.nodes.push(PmNode {
                weight,
                left: a,
                right: b,
            });
            scratch.pairs.push(idx);
        }

        let mut li = 0usize;
        let mut pi = 0usize;
        while li < n && pi < scratch.pairs.len() {
            let p_idx = scratch.pairs[pi];
            if scratch.nodes[li].weight <= scratch.nodes[usize::from(p_idx)].weight {
                scratch.next.push(li as u16);
                li += 1;
            } else {
                scratch.next.push(p_idx);
                pi += 1;
            }
        }
        while li < n {
            scratch.next.push(li as u16);
            li += 1;
        }
        while pi < scratch.pairs.len() {
            scratch.next.push(scratch.pairs[pi]);
            pi += 1;
        }
        core::mem::swap(&mut scratch.curr, &mut scratch.next);
    }

    scratch.counts.clear();
    scratch.counts.resize(scratch.nodes.len(), 0);
    let take = 2 * n - 2;
    for &idx in &scratch.curr[..take] {
        scratch.counts[usize::from(idx)] += 1;
    }
    for idx in (n..scratch.nodes.len()).rev() {
        let c = scratch.counts[idx];
        if c != 0 {
            let node = scratch.nodes[idx];
            scratch.counts[usize::from(node.left)] += c;
            scratch.counts[usize::from(node.right)] += c;
        }
    }
    for idx in 0..n {
        let sym = usize::from(scratch.nodes[idx].right);
        lens_out[sym] = scratch.counts[idx];
    }
}

/// Alphabet classification for [`DecodeTable`] construction and validation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TableKind {
    /// Dynamic block code-length alphabet (`0..=18`, max `7` bits).
    CodeLen,
    /// Literal/length alphabet (`0..=287`, max `15` bits; EOB `256` must be present).
    LitLen,
    /// Distance alphabet (`0..=31`, max `15` bits; empty alphabet permitted).
    Dist,
}

/// Entry kind stored in bits `9..=11` of a packed [`DecodeEntry`].
pub const KIND_LITERAL: u32 = 0 << 9;
/// End-of-block symbol (`256`) entry kind.
pub const KIND_EOB: u32 = 1 << 9;
/// Base-plus-extra entry kind (length `257..=285`, distance `0..=29`, or code length `0..=18`).
pub const KIND_VALUE_EXTRA: u32 = 2 << 9;
/// Secondary subtable redirect entry kind.
pub const KIND_SUBTABLE: u32 = 3 << 9;
/// Invalid or oversubscribed/unused code entry kind.
pub const KIND_INVALID: u32 = 4 << 9;
/// Bitmask extracting entry kind from a packed `u32` entry.
pub const KIND_MASK: u32 = 0x7 << 9;

const ENTRY_INVALID_LEN1: u32 = KIND_INVALID | 1;

/// Unpacked helper methods over a packed `u32` Huffman decode table entry.
#[inline]
#[must_use]
pub const fn entry_len(entry: u32) -> u8 {
    (entry & 0x1F) as u8
}

/// Extract extra bits or subtable bit width from a packed `u32` decode entry.
#[inline]
#[must_use]
pub const fn entry_extra(entry: u32) -> u8 {
    ((entry >> 5) & 0xF) as u8
}

/// Extract kind tag (`KIND_*`) from a packed `u32` decode entry.
#[inline]
#[must_use]
pub const fn entry_kind(entry: u32) -> u32 {
    entry & KIND_MASK
}

/// Extract symbol/base/subtable-offset value from a packed `u32` decode entry.
#[inline]
#[must_use]
pub const fn entry_value(entry: u32) -> usize {
    (entry >> 16) as usize
}

#[inline]
const fn encode_entry(sym: usize, len: u8, kind: TableKind) -> u32 {
    let l = len as u32;
    match kind {
        TableKind::CodeLen => KIND_VALUE_EXTRA | ((sym as u32) << 16) | l,
        TableKind::LitLen => {
            if sym < 256 {
                KIND_LITERAL | ((sym as u32) << 16) | l
            } else if sym == 256 {
                KIND_EOB | l
            } else if sym <= 285 {
                let idx = sym - 257;
                KIND_VALUE_EXTRA
                    | ((LENGTH_BASE[idx] as u32) << 16)
                    | ((LENGTH_EXTRA[idx] as u32) << 5)
                    | l
            } else {
                KIND_INVALID | l
            }
        }
        TableKind::Dist => {
            if sym < 30 {
                KIND_VALUE_EXTRA
                    | ((DIST_BASE[sym] as u32) << 16)
                    | ((DIST_EXTRA[sym] as u32) << 5)
                    | l
            } else {
                KIND_INVALID | l
            }
        }
    }
}

#[inline]
const fn encode_fast_entry(sym: usize, len: u8, kind: TableKind) -> u32 {
    let l = len as u32;
    match kind {
        TableKind::LitLen => {
            if sym < 256 {
                FAST_TAG_LIT1 | ((sym as u32) << 8) | l
            } else if sym == 256 {
                FAST_TAG_EOB | l
            } else if sym <= 285 {
                let idx = sym - 257;
                let extra = LENGTH_EXTRA[idx] as u32;
                FAST_TAG_MATCH
                    | ((LENGTH_BASE[idx] as u32) << 16)
                    | (extra << 12)
                    | (l << 8)
                    | (l + extra)
            } else {
                FAST_TAG_INVALID | l
            }
        }
        TableKind::Dist | TableKind::CodeLen => {
            if sym < 30 {
                let extra = DIST_EXTRA[sym] as u32;
                FAST_TAG_MATCH
                    | ((DIST_BASE[sym] as u32) << 16)
                    | (extra << 12)
                    | (l << 8)
                    | (l + extra)
            } else {
                FAST_TAG_INVALID | l
            }
        }
    }
}

const fn fill_packed_lits_from_sorted(
    start_offs: &[u16; MAX_BITS + 1],
    end_offs: &[u16; MAX_BITS + 1],
    next_code: &[u32; MAX_BITS + 1],
    sorted_syms: &[u16; NUM_LITLEN_SYMS],
    min_lit_len: usize,
    out: &mut [u32],
) {
    let max_pair_len = 11 - min_lit_len;
    let mut short_syms = [(0u8, 0u8, 0u16); 256];
    let mut short_count = 0usize;
    let mut end_by_len = [0usize; 12];
    let mut b = min_lit_len;
    while b <= max_pair_len {
        let start = start_offs[b] as usize;
        let end = end_offs[b] as usize;
        let mut cur_code = next_code[b];
        let slen = b as u8;
        let mut idx = start;
        while idx < end {
            let cur_sym = sorted_syms[idx] as usize;
            if cur_sym < 256 {
                let rev = reverse_bits(cur_code, slen);
                short_syms[short_count] = (cur_sym as u8, slen, rev);
                short_count += 1;
            }
            cur_code += 1;
            idx += 1;
        }
        end_by_len[b] = short_count;
        b += 1;
    }

    let mut idx0 = 0usize;
    while idx0 < short_count {
        let (s0, l0, r0) = short_syms[idx0];
        let l0_u = l0 as usize;
        let end1 = end_by_len[11 - l0_u];
        let mut idx1 = 0usize;
        while idx1 < end1 {
            let (s1, l1, r1) = short_syms[idx1];
            let l01 = l0_u + (l1 as usize);
            let r01 = (r0 as usize) | ((r1 as usize) << l0_u);
            let step2 = 1usize << l01;
            let entry2 = FAST_TAG_LIT2 | ((s0 as u32) << 8) | ((s1 as u32) << 16) | (l01 as u32);
            let mut slot = r01;
            while slot < 2048 {
                out[slot] = entry2;
                slot += step2;
            }
            let end2 = end_by_len[11 - l01];
            let mut idx2 = 0usize;
            while idx2 < end2 {
                let (s2, l2, r2) = short_syms[idx2];
                let l012 = l01 + (l2 as usize);
                let r012 = r01 | ((r2 as usize) << l01);
                let step3 = 1usize << l012;
                let entry3 = FAST_TAG_LIT3
                    | ((s0 as u32) << 8)
                    | ((s1 as u32) << 16)
                    | ((s2 as u32) << 24)
                    | (l012 as u32);
                let mut slot3 = r012;
                while slot3 < 2048 {
                    out[slot3] = entry3;
                    slot3 += step3;
                }
                idx2 += 1;
            }
            idx1 += 1;
        }
        idx0 += 1;
    }
}

/// Primary + secondary Huffman decode lookup table with compile-time root width.
///
/// Primary table occupies `1 << PRIMARY_BITS` entries (`2048` entries = 11-bit root for
/// literal/length decoding), followed by secondary subtables up to `CAP`.
pub struct DecodeTable<const PRIMARY_BITS: usize, const CAP: usize> {
    /// Packed `u32` decode entries (`0..1<<PRIMARY_BITS` primary, remainder secondary).
    pub entries: [u32; CAP],
}

const fn build_table_core(
    entries: &mut [u32],
    fast_out: &mut [u32],
    primary_bits: usize,
    cap: usize,
    lengths: &[u8],
    kind: TableKind,
) -> Result<()> {
    if primary_bits == 0 || primary_bits > 11 {
        return Err(DeflateError::CorruptStream(
            "huffman primary table bits out of range",
        ));
    }
    let primary_size = 1usize << primary_bits;
    if cap < primary_size || entries.len() < cap {
        return Err(DeflateError::CorruptStream("huffman table overflow"));
    }
    let has_fast = fast_out.len() >= primary_size;
    let max_syms = match kind {
        TableKind::CodeLen => NUM_CL_SYMS,
        TableKind::LitLen => NUM_LITLEN_SYMS,
        TableKind::Dist => NUM_DIST_SYMS,
    };
    if lengths.len() > max_syms {
        return Err(DeflateError::CorruptStream(
            "code length table exceeds alphabet size",
        ));
    }
    let max_bits = match kind {
        TableKind::CodeLen => MAX_CL_BITS,
        TableKind::LitLen | TableKind::Dist => MAX_BITS,
    };
    let mut count = [0u16; MAX_BITS + 1];
    let mut max_len = 0usize;
    let mut scan_idx = 0;
    while scan_idx < lengths.len() {
        let sym_len = lengths[scan_idx] as usize;
        if sym_len > max_bits {
            return Err(DeflateError::CorruptStream("code length exceeds limit"));
        }
        if sym_len > 0 {
            count[sym_len] += 1;
            if sym_len > max_len {
                max_len = sym_len;
            }
        }
        scan_idx += 1;
    }

    if matches!(kind, TableKind::LitLen)
        && (lengths.len() <= END_OF_BLOCK || lengths[END_OF_BLOCK] == 0)
    {
        return Err(DeflateError::CorruptStream("missing end-of-block code"));
    }

    if max_len == 0 {
        if matches!(kind, TableKind::Dist) {
            let mut slot_idx = 0;
            while slot_idx < primary_size {
                entries[slot_idx] = ENTRY_INVALID_LEN1;
                if has_fast {
                    fast_out[slot_idx] = FAST_TAG_INVALID | 1;
                }
                slot_idx += 1;
            }
            return Ok(());
        }
        return Err(DeflateError::CorruptStream("empty code-length tree"));
    }

    // Validate Kraft inequality.
    let mut left: i32 = 1;
    let mut len_bits = 1usize;
    while len_bits <= max_len {
        left <<= 1;
        left -= count[len_bits] as i32;
        if left < 0 {
            return Err(DeflateError::CorruptStream("oversubscribed huffman tree"));
        }
        len_bits += 1;
    }
    if left > 0 && (matches!(kind, TableKind::CodeLen) || max_len != 1) {
        return Err(DeflateError::CorruptStream("incomplete huffman tree"));
    }

    // Compute canonical start code per length and offsets for sorting symbols by length.
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut offs = [0u16; MAX_BITS + 1];
    let mut code = 0u32;
    let mut offset_acc = 0u16;
    let mut bit_idx = 1usize;
    while bit_idx <= max_len {
        code = (code + count[bit_idx - 1] as u32) << 1;
        next_code[bit_idx] = code;
        offs[bit_idx] = offset_acc;
        offset_acc += count[bit_idx];
        bit_idx += 1;
    }

    let start_offs = offs;
    let mut sorted_syms = [0u16; NUM_LITLEN_SYMS];
    let mut sym = 0usize;
    while sym < lengths.len() {
        let slen = lengths[sym] as usize;
        if slen != 0 {
            let pos = offs[slen] as usize;
            offs[slen] += 1;
            sorted_syms[pos] = sym as u16;
        }
        sym += 1;
    }

    // Single-code incomplete tree (`max_len == 1, count[1] == 1`).
    if max_len == 1 && count[1] == 1 {
        let mut slot_idx = 0;
        while slot_idx < primary_size {
            entries[slot_idx] = ENTRY_INVALID_LEN1;
            if has_fast {
                fast_out[slot_idx] = FAST_TAG_INVALID | 1;
            }
            slot_idx += 1;
        }
        let s0 = sorted_syms[0] as usize;
        let entry = encode_entry(s0, 1, kind);
        let fentry = if has_fast {
            encode_fast_entry(s0, 1, kind)
        } else {
            0
        };
        let mut even_slot = 0;
        while even_slot < primary_size {
            entries[even_slot] = entry;
            if has_fast {
                fast_out[even_slot] = fentry;
            }
            even_slot += 2;
        }
        return Ok(());
    }

    let want_pack = has_fast && matches!(kind, TableKind::LitLen);
    let mut min_lit_len = 16usize;
    let prim_max = if max_len < primary_bits {
        max_len
    } else {
        primary_bits
    };
    let mut b = 1usize;
    while b <= prim_max {
        let start = start_offs[b] as usize;
        let end = offs[b] as usize;
        let mut cur_code = next_code[b];
        let step = 1usize << b;
        let slen = b as u8;
        let mut idx = start;
        while idx < end {
            let cur_sym = sorted_syms[idx] as usize;
            let rev = reverse_bits(cur_code, slen) as usize;
            cur_code += 1;
            let entry = encode_entry(cur_sym, slen, kind);
            let mut slot = rev;
            if has_fast {
                let fentry = encode_fast_entry(cur_sym, slen, kind);
                while slot < primary_size {
                    entries[slot] = entry;
                    fast_out[slot] = fentry;
                    slot += step;
                }
                if want_pack && cur_sym < 256 && b < min_lit_len {
                    min_lit_len = b;
                }
            } else {
                while slot < primary_size {
                    entries[slot] = entry;
                    slot += step;
                }
            }
            idx += 1;
        }
        b += 1;
    }

    if want_pack && min_lit_len <= 5 {
        fill_packed_lits_from_sorted(
            &start_offs,
            &offs,
            &next_code,
            &sorted_syms,
            min_lit_len,
            fast_out,
        );
    }

    if max_len <= primary_bits {
        return Ok(());
    }

    // Populate secondary subtables in descending length order so the first visit
    // to any primary prefix determines its maximum subtable bit width without `sub_bits`.
    let mut seen_sub = [0u64; 32];
    let mut table_len = primary_size;
    let mut lb = max_len;
    while lb > primary_bits {
        let start = start_offs[lb] as usize;
        let end = offs[lb] as usize;
        if start < end {
            let shift = lb - primary_bits;
            let suffix_mask = (1u32 << shift) - 1;
            let step = 1usize << shift;
            let slen = lb as u8;
            let mut cur_code = next_code[lb];
            let mut idx = start;
            while idx < end {
                let cur_sym = sorted_syms[idx] as usize;
                let rev_prefix = reverse_bits(cur_code >> shift, primary_bits as u8) as usize;
                let word = rev_prefix >> 6;
                let bit = 1u64 << (rev_prefix & 63);
                let (sub_off, sb) = if (seen_sub[word] & bit) != 0 {
                    let existing = entries[rev_prefix];
                    ((existing >> 16) as usize, ((existing >> 5) & 0xF) as usize)
                } else {
                    let sb = shift;
                    let sub_size = 1usize << sb;
                    if table_len + sub_size > cap {
                        return Err(DeflateError::CorruptStream("huffman table overflow"));
                    }
                    let off = table_len;
                    table_len += sub_size;
                    seen_sub[word] |= bit;
                    entries[rev_prefix] = KIND_SUBTABLE
                        | ((off as u32) << 16)
                        | ((sb as u32) << 5)
                        | (primary_bits as u32);
                    if has_fast {
                        fast_out[rev_prefix] = FAST_TAG_SUBTABLE
                            | ((off as u32) << 16)
                            | ((sb as u32) << 8)
                            | (primary_bits as u32);
                    }
                    (off, sb)
                };
                let rev_suffix = reverse_bits(cur_code & suffix_mask, shift as u8) as usize;
                let entry = encode_entry(cur_sym, slen, kind);
                let sub_size = 1usize << sb;
                let mut slot = rev_suffix;
                while slot < sub_size {
                    entries[sub_off + slot] = entry;
                    slot += step;
                }
                cur_code += 1;
                idx += 1;
            }
        }
        lb -= 1;
    }

    Ok(())
}

impl<const PRIMARY_BITS: usize, const CAP: usize> DecodeTable<PRIMARY_BITS, CAP> {
    /// Create a zero-initialized decode table.
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: [0; CAP] }
    }

    /// Build the lookup table in place from symbol bit-lengths (const-compatible).
    pub const fn build_const(&mut self, lengths: &[u8], kind: TableKind) -> Result<()> {
        build_table_core(&mut self.entries, &mut [], PRIMARY_BITS, CAP, lengths, kind)
    }

    /// Build both slow-path entries and packed fast primary entries in a single pass.
    pub const fn build_with_fast(
        &mut self,
        lengths: &[u8],
        kind: TableKind,
        fast_out: &mut [u32],
    ) -> Result<()> {
        build_table_core(
            &mut self.entries,
            fast_out,
            PRIMARY_BITS,
            CAP,
            lengths,
            kind,
        )
    }

    /// Build the lookup table in place from symbol bit-lengths.
    pub fn build(&mut self, lengths: &[u8], kind: TableKind) -> Result<()> {
        self.build_const(lengths, kind)
    }
}

impl<const PRIMARY_BITS: usize, const CAP: usize> Default for DecodeTable<PRIMARY_BITS, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

/// 11-bit primary + secondary fixed Huffman literal/length decode table.
pub const FIXED_LITLEN_TABLE: DecodeTable<11, 2048> = {
    let mut t = DecodeTable::new();
    let _ = t.build_const(&FIXED_LITLEN_LENS, TableKind::LitLen);
    t
};

/// 9-bit primary fixed Huffman distance decode table.
pub const FIXED_DIST_TABLE: DecodeTable<9, 512> = {
    let mut t = DecodeTable::new();
    let _ = t.build_const(&FIXED_DIST_LENS, TableKind::Dist);
    t
};

/// Fast-loop primary entry tag (`(entry >> 5) & 0x7`): match/dist with folded extra bits.
pub const FAST_TAG_MATCH: u32 = 0 << 5;
/// Fast-loop primary entry tag: secondary subtable redirect.
pub const FAST_TAG_SUBTABLE: u32 = 1 << 5;
/// Fast-loop primary entry tag: end-of-block symbol (`256`).
pub const FAST_TAG_EOB: u32 = 2 << 5;
/// Fast-loop primary entry tag: invalid Huffman symbol.
pub const FAST_TAG_INVALID: u32 = 3 << 5;
/// Fast-loop primary entry tag: single decoded literal (`(entry >> 8) as u8`, bit 7 set).
pub const FAST_TAG_LIT1: u32 = 5 << 5;
/// Fast-loop primary entry tag: two packed literals in bits `8..=23` (bit 7 set).
pub const FAST_TAG_LIT2: u32 = 6 << 5;
/// Fast-loop primary entry tag: three packed literals in bits `8..=31` (bit 7 set).
pub const FAST_TAG_LIT3: u32 = 7 << 5;

/// Build an 11-bit primary literal/length fast-decode table with packed multi-literal
/// entries and folded extra-bit counts from an already-validated `DecodeTable`.
pub const fn build_fast_litlen(lengths: &[u8], base_table: &[u32], out: &mut [u32; 2048]) {
    let mut entry_idx = 0usize;
    while entry_idx < 2048 {
        let e = base_table[entry_idx];
        let kind = entry_kind(e);
        let len = e & 0x1F;
        out[entry_idx] = match kind {
            KIND_LITERAL => FAST_TAG_LIT1 | (((e >> 16) & 0xFF) << 8) | len,
            KIND_EOB => FAST_TAG_EOB | len,
            KIND_SUBTABLE => {
                let sub_off = e >> 16;
                let sub_bits = (e >> 5) & 0xF;
                FAST_TAG_SUBTABLE | (sub_off << 16) | (sub_bits << 8) | 0b1011
            }
            KIND_VALUE_EXTRA => {
                let base = e >> 16;
                let extra = (e >> 5) & 0xF;
                FAST_TAG_MATCH | (base << 16) | (extra << 12) | (len << 8) | (len + extra)
            }
            _ => FAST_TAG_INVALID | len,
        };
        entry_idx += 1;
    }

    let lit_end = if lengths.len() < 256 {
        lengths.len()
    } else {
        256
    };
    let mut min_lit_len = 16usize;
    let mut sym_idx = 0usize;
    while sym_idx < lit_end {
        let l = lengths[sym_idx] as usize;
        if l != 0 && l < min_lit_len {
            min_lit_len = l;
        }
        sym_idx += 1;
    }
    if min_lit_len > 5 {
        return;
    }

    let mut codes = [0u16; NUM_LITLEN_SYMS];
    build_canonical_codes_const(lengths, &mut codes);
    let max_pair_len = 11 - min_lit_len;
    let mut len_counts = [0u16; 12];
    sym_idx = 0;
    while sym_idx < lit_end {
        let l = lengths[sym_idx] as usize;
        if l != 0 && l <= max_pair_len {
            len_counts[l] += 1;
        }
        sym_idx += 1;
    }

    let mut offsets = [0usize; 12];
    let mut end_by_len = [0usize; 12];
    let mut short_count = 0usize;
    let mut len = 1usize;
    while len <= 10 {
        offsets[len] = short_count;
        short_count += len_counts[len] as usize;
        end_by_len[len] = short_count;
        len += 1;
    }

    let mut short_syms = [(0u8, 0u8, 0u16); 256];
    sym_idx = 0;
    while sym_idx < lit_end {
        let l = lengths[sym_idx] as usize;
        if l != 0 && l <= max_pair_len {
            let dst = offsets[l];
            offsets[l] = dst + 1;
            short_syms[dst] = (sym_idx as u8, l as u8, codes[sym_idx]);
        }
        sym_idx += 1;
    }

    let mut idx0 = 0usize;
    while idx0 < short_count {
        let (s0, l0, r0) = short_syms[idx0];
        let l0_u = l0 as usize;
        let end1 = end_by_len[11 - l0_u];
        let mut idx1 = 0usize;
        while idx1 < end1 {
            let (s1, l1, r1) = short_syms[idx1];
            let l01 = l0_u + (l1 as usize);
            let r01 = (r0 as usize) | ((r1 as usize) << l0_u);
            let step2 = 1usize << l01;
            let entry2 = FAST_TAG_LIT2 | ((s0 as u32) << 8) | ((s1 as u32) << 16) | (l01 as u32);
            let mut slot = r01;
            while slot < 2048 {
                out[slot] = entry2;
                slot += step2;
            }
            let end2 = end_by_len[11 - l01];
            let mut idx2 = 0usize;
            while idx2 < end2 {
                let (s2, l2, r2) = short_syms[idx2];
                let l012 = l01 + (l2 as usize);
                let r012 = r01 | ((r2 as usize) << l01);
                let step3 = 1usize << l012;
                let entry3 = FAST_TAG_LIT3
                    | ((s0 as u32) << 8)
                    | ((s1 as u32) << 16)
                    | ((s2 as u32) << 24)
                    | (l012 as u32);
                let mut slot3 = r012;
                while slot3 < 2048 {
                    out[slot3] = entry3;
                    slot3 += step3;
                }
                idx2 += 1;
            }
            idx1 += 1;
        }
        idx0 += 1;
    }
}

/// Build a 9-bit primary distance fast-decode table with folded extra-bit counts.
pub const fn build_fast_dist(base_table: &[u32], out: &mut [u32; 512]) {
    let mut i = 0usize;
    while i < 512 {
        let e = base_table[i];
        let kind = entry_kind(e);
        let len = e & 0x1F;
        out[i] = match kind {
            KIND_VALUE_EXTRA => {
                let base = e >> 16;
                let extra = (e >> 5) & 0xF;
                FAST_TAG_MATCH | (base << 16) | (extra << 12) | (len << 8) | (len + extra)
            }
            KIND_SUBTABLE => {
                let sub_off = e >> 16;
                let sub_bits = (e >> 5) & 0xF;
                FAST_TAG_SUBTABLE | (sub_off << 16) | (sub_bits << 8) | 9
            }
            _ => FAST_TAG_INVALID | len,
        };
        i += 1;
    }
}

/// Precomputed 11-bit primary fixed Huffman fast-decode table.
pub const FAST_FIXED_LITLEN: [u32; 2048] = {
    let mut t = [0u32; 2048];
    build_fast_litlen(&FIXED_LITLEN_LENS, &FIXED_LITLEN_TABLE.entries, &mut t);
    t
};

/// Precomputed 9-bit primary fixed Huffman distance fast-decode table.
pub const FAST_FIXED_DIST: [u32; 512] = {
    let mut t = [0u32; 512];
    build_fast_dist(&FIXED_DIST_TABLE.entries, &mut t);
    t
};
