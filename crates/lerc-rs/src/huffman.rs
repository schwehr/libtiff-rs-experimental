// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! LERC2 Huffman table serialization and 2D-delta / direct entropy coding for 8-bit data.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::bitstuffer::{BitStuffFlavor, bitstuff_decode, bitstuff_encode};
use crate::error::{LercError, Result};
use crate::header::CodecVersion;

const HUFFMAN_VERSION: i32 = 4;
const MAX_CODE_LEN: usize = 32;
const LUT_BITS: usize = 12;
const LUT_SIZE: usize = 1 << LUT_BITS;

/// Parsed or constructed Huffman table mapping symbols `0..size` to variable-length MSB-first codes.
#[derive(Debug, Clone)]
pub struct HuffmanTable {
    /// Alphabet size (always 256 for LERC2 8-bit Huffman coding).
    pub size: usize,
    /// Code length (`0..=32`) per symbol.
    pub code_lengths: Vec<u8>,
    /// MSB-right-aligned bit pattern per symbol (`code & ((1 << len) - 1)`).
    pub codes: Vec<u32>,
}

enum BuildNode {
    Leaf(usize),
    Internal(usize, usize),
}

impl HuffmanTable {
    /// Build an optimal prefix-free Huffman table from symbol histogram `counts`, capped at 32-bit
    /// code lengths using canonical reverse length assignment (`max_len` down to `1`).
    #[must_use]
    pub fn from_counts(counts: &[u64]) -> Option<Self> {
        let size = counts.len();
        let active: Vec<(usize, u64)> = counts
            .iter()
            .enumerate()
            .filter_map(|(sym, &cnt)| if cnt > 0 { Some((sym, cnt)) } else { None })
            .collect();
        if active.is_empty() {
            return None;
        }
        if active.len() == 1 {
            let mut code_lengths = vec![0u8; size];
            let mut codes = vec![0u32; size];
            code_lengths[active[0].0] = 1;
            codes[active[0].0] = 0;
            return Some(Self {
                size,
                code_lengths,
                codes,
            });
        }

        // Standard binary-heap Huffman tree build.
        let mut nodes = Vec::with_capacity(active.len() * 2);
        let mut heap = BinaryHeap::with_capacity(active.len());
        for &(sym, cnt) in &active {
            let id = nodes.len();
            nodes.push(BuildNode::Leaf(sym));
            heap.push(Reverse((cnt, id)));
        }
        while heap.len() > 1 {
            let Reverse((c1, id1)) = heap.pop().expect("heap.len() > 1");
            let Reverse((c2, id2)) = heap.pop().expect("heap.len() > 1");
            let id = nodes.len();
            nodes.push(BuildNode::Internal(id1, id2));
            heap.push(Reverse((c1.saturating_add(c2), id)));
        }
        let Reverse((_, root)) = heap.pop().expect("heap non-empty");

        let mut raw_lengths = vec![0u16; size];
        let mut stack = vec![(root, 0u16)];
        let mut max_len = 0usize;
        while let Some((node_id, depth)) = stack.pop() {
            match nodes[node_id] {
                BuildNode::Leaf(sym) => {
                    raw_lengths[sym] = depth;
                    max_len = max_len.max(usize::from(depth));
                }
                BuildNode::Internal(l, r) => {
                    let next_d = depth.saturating_add(1);
                    stack.push((l, next_d));
                    stack.push((r, next_d));
                }
            }
        }

        // Clamp lengths to 32 bits if an extreme skewed histogram ever exceeded 32.
        if max_len > MAX_CODE_LEN {
            limit_code_lengths(&mut raw_lengths, MAX_CODE_LEN);
        }
        let code_lengths: Vec<u8> = raw_lengths.into_iter().map(|l| l as u8).collect();

        let codes = assign_canonical_codes(&code_lengths);
        Some(Self {
            size,
            code_lengths,
            codes,
        })
    }

    /// Find the most compact circular `[i0, i1)` window covering all non-zero code lengths,
    /// then write the LERC2 Huffman header + code lengths (`BitStuffer2`) + packed canonical codes.
    pub fn write_to_memory(&self, flavor: BitStuffFlavor, out: &mut Vec<u8>) -> Result<()> {
        if self.size == 0 || self.size > self.code_lengths.len() || self.size > self.codes.len() {
            return Err(LercError::WrongParam("invalid HuffmanTable dimensions"));
        }
        if self.code_lengths[..self.size].iter().any(|&len| len > 32) {
            return Err(LercError::WrongParam(
                "HuffmanTable code length exceeds 32 bits",
            ));
        }
        let (i0, i1) = find_circular_span(&self.code_lengths[..self.size])
            .ok_or(LercError::CorruptData("empty Huffman code table"))?;
        self.write_span_bytes(i0, i1, flavor, out);
        Ok(())
    }

    fn write_span_bytes(&self, i0: usize, i1: usize, flavor: BitStuffFlavor, out: &mut Vec<u8>) {
        out.extend_from_slice(&HUFFMAN_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.size as i32).to_le_bytes());
        out.extend_from_slice(&(i0 as i32).to_le_bytes());
        out.extend_from_slice(&(i1 as i32).to_le_bytes());

        let span_len = i1 - i0;
        let mut lengths_u32 = Vec::with_capacity(span_len);
        for idx in i0..i1 {
            lengths_u32.push(u32::from(self.code_lengths[idx % self.size]));
        }
        let _ = bitstuff_encode(&lengths_u32, flavor, out);

        // Pack the non-zero Huffman bit-codes MSB-first into u32 words (padded to u32 boundary).
        let mut writer = MsbWordWriter::new();
        for idx in i0..i1 {
            let sym = idx % self.size;
            let len = usize::from(self.code_lengths[sym]);
            if len > 0 {
                writer.write_bits(self.codes[sym], len, out);
            }
        }
        writer.finish_u32_padded(out);
    }

    /// Parse a LERC2 Huffman code table from `src`, returning `(table, bytes_consumed)`.
    pub fn read_from_memory(src: &[u8], flavor: BitStuffFlavor) -> Result<(Self, usize)> {
        if src.len() < 16 {
            return Err(LercError::Truncated("Huffman header truncated"));
        }
        let ver = i32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        if ver != HUFFMAN_VERSION {
            return Err(LercError::UnsupportedVersion(ver));
        }
        let size_i32 = i32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        let i0_i32 = i32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        let i1_i32 = i32::from_le_bytes([src[12], src[13], src[14], src[15]]);
        if size_i32 <= 0 || size_i32 > 65536 {
            return Err(LercError::InvalidHeader("invalid Huffman table size"));
        }
        let size = size_i32 as usize;
        if i0_i32 < 0 || i1_i32 <= i0_i32 || i1_i32 - i0_i32 > size_i32 {
            return Err(LercError::InvalidHeader(
                "invalid Huffman circular symbol bounds",
            ));
        }
        let i0 = i0_i32 as usize;
        let i1 = i1_i32 as usize;
        let span = i1 - i0;

        let (lengths_u32, bs_used) = bitstuff_decode(&src[16..], flavor, Some(span), span)?;
        let mut pos = 16 + bs_used;

        let mut code_lengths = vec![0u8; size];
        let mut total_code_bits = 0usize;
        for (offset, &len_u32) in lengths_u32.iter().enumerate() {
            if len_u32 > MAX_CODE_LEN as u32 {
                return Err(LercError::CorruptData("Huffman code length > 32"));
            }
            let sym = (i0 + offset) % size;
            let len_u8 = u8::try_from(len_u32).expect("<= 32");
            code_lengths[sym] = len_u8;
            total_code_bits += usize::from(len_u8);
        }
        if total_code_bits == 0 {
            return Err(LercError::CorruptData("Huffman table has no active codes"));
        }

        let code_words_u32 = total_code_bits.div_ceil(32);
        let code_bytes = code_words_u32
            .checked_mul(4)
            .ok_or(LercError::Overflow("Huffman code bytes"))?;
        let end_pos = pos
            .checked_add(code_bytes)
            .ok_or(LercError::Overflow("Huffman code end offset"))?;
        if end_pos > src.len() {
            return Err(LercError::Truncated("Huffman codes truncated"));
        }

        let mut codes = vec![0u32; size];
        let mut reader = MsbWordReader::new(&src[pos..pos + code_bytes]);
        for idx in i0..i1 {
            let sym = idx % size;
            let len = usize::from(code_lengths[sym]);
            if len > 0 {
                codes[sym] = reader.read_bits(len);
            }
        }
        pos += code_bytes;
        Ok((
            Self {
                size,
                code_lengths,
                codes,
            },
            pos,
        ))
    }

    /// Build a 12-bit primary lookup table plus fallback binary tree for codes longer than 12 bits.
    fn build_decoder(&self) -> Result<(Box<[u16; LUT_SIZE]>, Option<DecodeTree>)> {
        let mut lut = Box::new([0u16; LUT_SIZE]);
        let mut has_long = false;
        let mut nodes = Vec::new();
        for sym in 0..self.size {
            let len = usize::from(self.code_lengths[sym]);
            if len == 0 {
                continue;
            }
            let Ok(s) = u8::try_from(sym) else {
                return Err(LercError::CorruptData("Huffman symbol out of u8 range"));
            };
            let code = self.codes[sym];
            if len <= LUT_BITS {
                let shift = LUT_BITS - len;
                let base = (code as usize) << shift;
                let span = 1usize << shift;
                if base + span > LUT_SIZE {
                    return Err(LercError::CorruptData("Huffman code overflows LUT range"));
                }
                let entry = ((len as u16) << 8) | u16::from(s);
                for slot in &mut lut[base..base + span] {
                    if *slot != 0 {
                        return Err(LercError::CorruptData(
                            "duplicate or conflicting Huffman code",
                        ));
                    }
                    *slot = entry;
                }
            } else {
                has_long = true;
            }
        }

        let tree = if has_long {
            nodes.push(TreeNode::Empty);
            for sym in 0..self.size {
                let len = usize::from(self.code_lengths[sym]);
                if len == 0 {
                    continue;
                }
                let code = self.codes[sym];
                let mut cur = 0usize;
                for bit_idx in (0..len).rev() {
                    let bit = ((code >> bit_idx) & 1) as usize;
                    let next = match nodes[cur] {
                        TreeNode::Empty => {
                            let c0 = nodes.len();
                            nodes.push(TreeNode::Empty);
                            let c1 = nodes.len();
                            nodes.push(TreeNode::Empty);
                            nodes[cur] = TreeNode::Branch([c0, c1]);
                            if bit == 0 { c0 } else { c1 }
                        }
                        TreeNode::Branch(ch) => ch[bit],
                        TreeNode::Leaf(_) => {
                            return Err(LercError::CorruptData("non-prefix-free Huffman table"));
                        }
                    };
                    cur = next;
                }
                match nodes[cur] {
                    TreeNode::Empty => {
                        nodes[cur] = TreeNode::Leaf(sym as u8);
                    }
                    _ => {
                        return Err(LercError::CorruptData(
                            "duplicate or conflicting Huffman code",
                        ));
                    }
                }
            }
            Some(DecodeTree { nodes })
        } else {
            None
        };
        Ok((lut, tree))
    }
}

#[derive(Clone, Copy)]
enum TreeNode {
    Empty,
    Branch([usize; 2]),
    Leaf(u8),
}

struct DecodeTree {
    nodes: Vec<TreeNode>,
}

impl DecodeTree {
    #[inline]
    fn decode_one(&self, reader: &mut MsbWordReader<'_>) -> Result<u8> {
        let mut cur = 0usize;
        loop {
            match self.nodes[cur] {
                TreeNode::Leaf(sym) => return Ok(sym),
                TreeNode::Branch(ch) => {
                    let b = (reader.read_bit()? & 1) as usize;
                    cur = ch[b];
                }
                TreeNode::Empty => {
                    return Err(LercError::CorruptData("invalid Huffman code in bitstream"));
                }
            }
        }
    }
}

#[inline]
fn decode_next_sym(
    reader: &mut MsbWordReader<'_>,
    lut: &[u16],
    tree: Option<&DecodeTree>,
) -> Result<u8> {
    if reader.bits_left < 16 {
        reader.refill_word_if_possible();
    }
    let entry = lut[(reader.buf >> (64 - LUT_BITS)) as usize];
    if entry != 0 {
        let len = u32::from(entry >> 8);
        if len > reader.bits_left {
            return Err(LercError::Truncated("Huffman bitstream truncated"));
        }
        reader.buf <<= len;
        reader.bits_left -= len;
        return Ok(entry as u8);
    }
    match tree {
        Some(t) => t.decode_one(reader),
        None => Err(LercError::CorruptData("invalid Huffman code in bitstream")),
    }
}

fn find_circular_span(lengths: &[u8]) -> Option<(usize, usize)> {
    let n = lengths.len();
    let any = lengths.iter().any(|&l| l > 0);
    if !any {
        return None;
    }
    // Find longest contiguous run of zeros in circular buffer `lengths[0..n]`.
    let mut best_zero_len = 0usize;
    let mut best_zero_end = 0usize;
    let mut cur_zero = 0usize;
    for idx in 0..(2 * n) {
        if lengths[idx % n] == 0 {
            cur_zero += 1;
            if cur_zero > best_zero_len && cur_zero <= n {
                best_zero_len = cur_zero;
                best_zero_end = idx + 1;
            }
        } else {
            cur_zero = 0;
        }
    }
    let i0 = best_zero_end % n;
    let i1 = i0 + (n - best_zero_len);
    Some((i0, i1))
}

fn limit_code_lengths(lengths: &mut [u16], max_bits: usize) {
    // Package-merge-free Kraft adjustment preserving exact Kraft equality (`kraft == 2^max_bits`).
    let max_u16 = max_bits as u16;
    for len in lengths.iter_mut() {
        if *len > max_u16 {
            *len = max_u16;
        }
    }
    let target: u64 = 1u64 << max_bits;
    let mut cur_kraft: u64 = lengths
        .iter()
        .filter(|&&l| l > 0)
        .map(|&l| 1u64 << (max_bits - usize::from(l)))
        .sum();
    while cur_kraft > target {
        let Some(pos) = lengths
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l > 0 && l < max_u16)
            .max_by_key(|&(_, &l)| l)
            .map(|(idx, _)| idx)
        else {
            return;
        };
        lengths[pos] += 1;
        cur_kraft -= 1u64 << (max_bits - usize::from(lengths[pos]));
    }
    while cur_kraft < target {
        let deficit = target - cur_kraft;
        // Shortest length `l > 1` gives the largest exact dyadic `gain <= deficit`.
        let Some((pos, gain)) = lengths
            .iter()
            .enumerate()
            .filter_map(|(idx, &l)| {
                if l > 1 {
                    let g = 1u64 << (max_bits - usize::from(l));
                    (g <= deficit).then_some((idx, l, g))
                } else {
                    None
                }
            })
            .min_by_key(|&(_, l, _)| l)
            .map(|(idx, _, g)| (idx, g))
        else {
            return;
        };
        lengths[pos] -= 1;
        cur_kraft += gain;
    }
}

#[inline]
fn assign_canonical_codes_into(lengths: &[u8], codes: &mut [u32]) {
    let max_len = lengths.iter().copied().map(usize::from).max().unwrap_or(0);
    codes.fill(0);
    let mut code = 0u32;
    for bit_len in (1..=max_len).rev() {
        for (sym, &l) in lengths.iter().enumerate() {
            if usize::from(l) == bit_len {
                codes[sym] = code;
                code = code.wrapping_add(1);
            }
        }
        code >>= 1;
    }
}

fn assign_canonical_codes(lengths: &[u8]) -> Vec<u32> {
    let mut codes = vec![0u32; lengths.len()];
    assign_canonical_codes_into(lengths, &mut codes);
    codes
}

/// Zero-heap-allocation 256-symbol canonical Huffman table for fast repeated `BitPlane` / 8-bit trials.
#[derive(Clone)]
pub(crate) struct FastByteHuffman {
    i0: usize,
    i1: usize,
    pub(crate) code_lengths: [u8; 256],
    pub(crate) codes: [u32; 256],
}

impl FastByteHuffman {
    pub(crate) fn from_counts(counts: &[u64; 256]) -> Option<Self> {
        let mut active = [(0u64, 0u16); 256];
        let mut n_active = 0usize;
        for (sym, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                active[n_active] = (cnt, sym as u16);
                n_active += 1;
            }
        }
        if n_active == 0 {
            return None;
        }
        let mut code_lengths = [0u8; 256];
        let mut codes = [0u32; 256];
        if n_active == 1 {
            let sym = usize::from(active[0].1);
            code_lengths[sym] = 1;
            return Some(Self {
                i0: sym,
                i1: sym + 1,
                code_lengths,
                codes,
            });
        }

        active[..n_active].sort_unstable();
        let mut q2 = [(0u64, 0u16); 256];
        let mut children = [(0u16, 0u16); 256];
        let mut head1 = 0usize;
        let mut head2 = 0usize;

        let pop_min =
            |h1: &mut usize, h2: &mut usize, t2: usize, q2_ref: &[(u64, u16)]| -> (u64, u16) {
                if *h1 < n_active && (*h2 >= t2 || active[*h1].0 <= q2_ref[*h2].0) {
                    let c = active[*h1].0;
                    let id = *h1 as u16;
                    *h1 += 1;
                    (c, id)
                } else {
                    let pair = q2_ref[*h2];
                    *h2 += 1;
                    pair
                }
            };

        for (step, child) in children.iter_mut().enumerate().take(n_active - 1) {
            let (c1, id1) = pop_min(&mut head1, &mut head2, step, &q2);
            let (c2, id2) = pop_min(&mut head1, &mut head2, step, &q2);
            *child = (id1, id2);
            q2[step] = (c1.saturating_add(c2), (256 + step) as u16);
        }

        let root = (256 + n_active - 2) as u16;
        let mut raw_lengths = [0u16; 256];
        let mut stack = [(0u16, 0u16); 512];
        let mut sp = 1usize;
        stack[0] = (root, 0);
        let mut max_len = 0usize;
        while sp > 0 {
            sp -= 1;
            let (node_id, depth) = stack[sp];
            if usize::from(node_id) < n_active {
                let sym = usize::from(active[usize::from(node_id)].1);
                raw_lengths[sym] = depth;
                max_len = max_len.max(usize::from(depth));
            } else {
                let (l, r) = children[usize::from(node_id) - 256];
                let next_d = depth.saturating_add(1);
                stack[sp] = (l, next_d);
                stack[sp + 1] = (r, next_d);
                sp += 2;
            }
        }

        if max_len > MAX_CODE_LEN {
            limit_code_lengths(&mut raw_lengths, MAX_CODE_LEN);
        }
        for (dst, &l) in code_lengths.iter_mut().zip(raw_lengths.iter()) {
            *dst = l as u8;
        }
        assign_canonical_codes_into(&code_lengths, &mut codes);
        let (i0, i1) = find_circular_span(&code_lengths).expect("non-empty Huffman table");
        Some(Self {
            i0,
            i1,
            code_lengths,
            codes,
        })
    }

    pub(crate) fn write_non_empty(&self, flavor: BitStuffFlavor, out: &mut Vec<u8>) {
        out.extend_from_slice(&HUFFMAN_VERSION.to_le_bytes());
        out.extend_from_slice(&(256i32).to_le_bytes());
        out.extend_from_slice(&(self.i0 as i32).to_le_bytes());
        out.extend_from_slice(&(self.i1 as i32).to_le_bytes());

        let span_len = self.i1 - self.i0;
        let mut lengths_u32 = [0u32; 256];
        for (dst, idx) in lengths_u32[..span_len].iter_mut().zip(self.i0..self.i1) {
            *dst = u32::from(self.code_lengths[idx & 255]);
        }
        let _ = bitstuff_encode(&lengths_u32[..span_len], flavor, out);

        let mut writer = MsbWordWriter::new();
        for idx in self.i0..self.i1 {
            let sym = idx & 255;
            let len = usize::from(self.code_lengths[sym]);
            if len > 0 {
                writer.write_bits(self.codes[sym], len, out);
            }
        }
        writer.finish_u32_padded(out);
    }
}

/// Reusable single-allocation scratch buffer for estimating `FastByteHuffman` stream byte sizes.
pub(crate) struct FastHuffmanScratch {
    hdr_tmp: Vec<u8>,
}

impl FastHuffmanScratch {
    pub(crate) fn new() -> Self {
        Self {
            hdr_tmp: Vec::with_capacity(280),
        }
    }

    pub(crate) fn build_and_estimate(
        &mut self,
        counts: &[u64; 256],
        flavor: BitStuffFlavor,
    ) -> Option<(FastByteHuffman, usize, usize)> {
        let table = FastByteHuffman::from_counts(counts)?;
        self.hdr_tmp.clear();
        table.write_non_empty(flavor, &mut self.hdr_tmp);
        let mut total_bits = 0u64;
        for (&cnt, &len) in counts.iter().zip(table.code_lengths.iter()) {
            total_bits = total_bits.saturating_add(cnt.saturating_mul(u64::from(len)));
        }
        let words = total_bits.div_ceil(32);
        let body_bytes = usize::try_from(words.saturating_mul(4))
            .unwrap_or(usize::MAX)
            .saturating_add(4);
        Some((table, self.hdr_tmp.len(), body_bytes))
    }
}

struct MsbWordWriter {
    buf: u64,
    free_bits: u32,
}

impl MsbWordWriter {
    #[inline]
    fn new() -> Self {
        Self {
            buf: 0,
            free_bits: 64,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, num_bits: usize, out: &mut Vec<u8>) {
        let nb = num_bits as u32;
        let masked = u64::from(val) & ((1u64 << nb) - 1);
        self.free_bits -= nb;
        self.buf |= masked << self.free_bits;
        if self.free_bits <= 32 {
            out.extend_from_slice(&((self.buf >> 32) as u32).to_le_bytes());
            self.buf <<= 32;
            self.free_bits += 32;
        }
    }

    #[inline]
    fn write_bits_slice(&mut self, val: u32, num_bits: usize, dst: &mut [u8], pos: &mut usize) {
        let nb = num_bits as u32;
        let masked = u64::from(val) & ((1u64 << nb) - 1);
        self.free_bits -= nb;
        self.buf |= masked << self.free_bits;
        if self.free_bits <= 32 {
            let p = *pos;
            dst[p..p + 4].copy_from_slice(&((self.buf >> 32) as u32).to_le_bytes());
            *pos = p + 4;
            self.buf <<= 32;
            self.free_bits += 32;
        }
    }

    #[inline]
    fn finish_u32_padded(&mut self, out: &mut Vec<u8>) {
        if self.free_bits < 64 {
            out.extend_from_slice(&((self.buf >> 32) as u32).to_le_bytes());
            self.buf = 0;
            self.free_bits = 64;
        }
    }

    #[inline]
    fn finish_with_sentinel_slice(&mut self, dst: &mut [u8], pos: &mut usize) {
        let mut p = *pos;
        if self.free_bits < 64 {
            dst[p..p + 4].copy_from_slice(&((self.buf >> 32) as u32).to_le_bytes());
            p += 4;
            self.buf = 0;
            self.free_bits = 64;
        }
        dst[p..p + 4].copy_from_slice(&0u32.to_le_bytes());
        *pos = p + 4;
    }
}

struct MsbWordReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buf: u64,
    bits_left: u32,
}

impl<'a> MsbWordReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            byte_pos: 0,
            buf: 0,
            bits_left: 0,
        };
        r.refill_word_if_possible();
        r
    }

    #[inline]
    fn refill_word_if_possible(&mut self) {
        while self.bits_left <= 32 && self.byte_pos + 4 <= self.data.len() {
            let w = u32::from_le_bytes([
                self.data[self.byte_pos],
                self.data[self.byte_pos + 1],
                self.data[self.byte_pos + 2],
                self.data[self.byte_pos + 3],
            ]);
            self.buf |= u64::from(w) << (32 - self.bits_left);
            self.bits_left += 32;
            self.byte_pos += 4;
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32> {
        if self.bits_left == 0 {
            self.refill_word_if_possible();
            if self.bits_left == 0 {
                return Err(LercError::Truncated("Huffman bitstream truncated"));
            }
        }
        let b = (self.buf >> 63) as u32;
        self.buf <<= 1;
        self.bits_left -= 1;
        Ok(b)
    }

    #[inline]
    fn read_bits(&mut self, num_bits: usize) -> u32 {
        let nb = num_bits as u32;
        if self.bits_left < nb {
            self.refill_word_if_possible();
        }
        let val = if nb == 32 {
            (self.buf >> 32) as u32
        } else {
            (self.buf >> (64 - nb)) as u32
        };
        self.buf <<= nb;
        self.bits_left -= nb;
        val
    }

    #[inline]
    fn bytes_consumed(&self) -> usize {
        let unused_words = (self.bits_left / 32) as usize;
        self.byte_pos - unused_words * 4
    }
}

/// Compute 8-bit 2D-delta residuals for Huffman mode `1` (`src` has `n_rows * n_cols * n_depth`,
/// and `mask` if present has `n_rows * n_cols` bytes), using LERC2's exact depth-major sweep.
#[must_use]
pub fn compute_u8_deltas(
    src: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
) -> Vec<u8> {
    if n_cols == 0 || n_rows == 0 || n_depth == 0 {
        return Vec::new();
    }
    let Some(n_pixels) = n_cols.checked_mul(n_rows) else {
        return Vec::new();
    };
    let Some(total) = n_pixels.checked_mul(n_depth) else {
        return Vec::new();
    };
    if src.len() != total || mask.is_some_and(|m| m.len() != n_pixels) {
        return Vec::new();
    }
    let mut deltas = Vec::with_capacity(src.len());
    if let Some(m) = mask {
        for d in 0..n_depth {
            let mut prev = 0u8;
            for r in 0..n_rows {
                for c in 0..n_cols {
                    let px = r * n_cols + c;
                    if m[px] == 0 {
                        continue;
                    }
                    let v = src[px * n_depth + d];
                    let pred = if c > 0 && m[px - 1] != 0 {
                        prev
                    } else if r > 0 && m[px - n_cols] != 0 {
                        src[(px - n_cols) * n_depth + d]
                    } else {
                        prev
                    };
                    deltas.push(v.wrapping_sub(pred));
                    prev = v;
                }
            }
        }
    } else if n_depth == 1 {
        for r in 0..n_rows {
            let row = &src[r * n_cols..(r + 1) * n_cols];
            let pred0 = if r == 0 { 0u8 } else { src[(r - 1) * n_cols] };
            deltas.push(row[0].wrapping_sub(pred0));
            for c in 1..n_cols {
                deltas.push(row[c].wrapping_sub(row[c - 1]));
            }
        }
    } else {
        for d in 0..n_depth {
            for r in 0..n_rows {
                let pred0 = if r == 0 {
                    0u8
                } else {
                    src[((r - 1) * n_cols) * n_depth + d]
                };
                deltas.push(src[(r * n_cols) * n_depth + d].wrapping_sub(pred0));
                for c in 1..n_cols {
                    let px = r * n_cols + c;
                    deltas.push(src[px * n_depth + d].wrapping_sub(src[(px - 1) * n_depth + d]));
                }
            }
        }
    }
    deltas
}

#[inline]
fn write_huffman_body_slice(syms: &[u8], table: &FastByteHuffman, dst: &mut [u8]) {
    let mut writer = MsbWordWriter::new();
    let mut pos = 0usize;
    for &s in syms {
        let idx = usize::from(s);
        writer.write_bits_slice(
            table.codes[idx],
            usize::from(table.code_lengths[idx]),
            dst,
            &mut pos,
        );
    }
    writer.finish_with_sentinel_slice(dst, &mut pos);
}

#[inline]
fn write_huffman_delta_body_slice(plane: &[u8], table: &FastByteHuffman, dst: &mut [u8]) {
    let mut writer = MsbWordWriter::new();
    let mut pos = 0usize;
    let mut prev = 0u8;
    for &b in plane {
        let d = b.wrapping_sub(prev);
        prev = b;
        let idx = usize::from(d);
        writer.write_bits_slice(
            table.codes[idx],
            usize::from(table.code_lengths[idx]),
            dst,
            &mut pos,
        );
    }
    writer.finish_with_sentinel_slice(dst, &mut pos);
}

/// Append a Huffman-encoded stream (`delta_bytes == false` for raw `syms`, `true` for 1D byte
/// deltas `b - prev`) using pre-built `table` and `body_bytes` directly into `out`.
pub(crate) fn encode_huffman_stream_into(
    syms: &[u8],
    delta_bytes: bool,
    table: &FastByteHuffman,
    body_bytes: usize,
    flavor: BitStuffFlavor,
    out: &mut Vec<u8>,
) {
    table.write_non_empty(flavor, out);
    let body_start = out.len();
    out.resize(body_start + body_bytes, 0);
    if delta_bytes {
        write_huffman_delta_body_slice(syms, table, &mut out[body_start..]);
    } else {
        write_huffman_body_slice(syms, table, &mut out[body_start..]);
    }
}

#[inline]
fn checked_huff_dims(
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
) -> Result<(usize, usize)> {
    if n_cols == 0 || n_rows == 0 || n_depth == 0 {
        return Err(LercError::WrongParam(
            "Huffman dimensions n_cols, n_rows, and n_depth must be >= 1",
        ));
    }
    let n_pixels = n_cols
        .checked_mul(n_rows)
        .ok_or(LercError::Overflow("Huffman raster pixels"))?;
    let total_band = n_pixels
        .checked_mul(n_depth)
        .ok_or(LercError::Overflow("Huffman band bytes"))?;
    if let Some(m) = mask
        && m.len() != n_pixels
    {
        return Err(LercError::WrongParam("Huffman mask length mismatch"));
    }
    Ok((n_pixels, total_band))
}

#[inline]
fn count_huff_const_depth<const D: usize>(
    vals: &[u8],
    n_cols: usize,
    n_rows: usize,
    xor: u8,
    check_mode2: bool,
    counts1: &mut [u64; 256],
    counts2: &mut [u64; 256],
) {
    let row_stride = n_cols * D;
    let mut prev_col0 = [0u8; D];
    for r in 0..n_rows {
        let row = &vals[r * row_stride..(r + 1) * row_stride];
        let mut left = [0u8; D];
        for d in 0..D {
            let v0 = row[d];
            counts1[usize::from(v0.wrapping_sub(prev_col0[d]) ^ xor)] += 1;
            if check_mode2 {
                counts2[usize::from(v0 ^ xor)] += 1;
            }
            prev_col0[d] = v0;
            left[d] = v0;
        }
        for px in row[D..].chunks_exact(D) {
            for d in 0..D {
                let v = px[d];
                counts1[usize::from(v.wrapping_sub(left[d]) ^ xor)] += 1;
                if check_mode2 {
                    counts2[usize::from(v ^ xor)] += 1;
                }
                left[d] = v;
            }
        }
    }
}

/// Encode `vals` (`Byte` or `Char`) using Huffman mode `1` (2D delta) or `2` (direct, `v4+`),
/// returning `Some((mode, encoded_bytes))` if smaller than `max_bytes`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
/// Precomputed 8-bit Huffman encoding decision and exact byte cost before packing symbols.
pub(crate) struct HuffmanU8Plan {
    mode: u8,
    table: FastByteHuffman,
    tbl_bytes: usize,
    body_bytes: usize,
    xor: u8,
}

impl HuffmanU8Plan {
    #[inline]
    pub(crate) fn encoded_len(&self) -> usize {
        self.tbl_bytes + self.body_bytes
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_huffman_u8(
    vals: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
    version: CodecVersion,
    max_bytes: usize,
    signed_char: bool,
) -> Result<Option<HuffmanU8Plan>> {
    let (_n_pixels, total_band) = checked_huff_dims(n_cols, n_rows, n_depth, mask)?;
    if vals.len() != total_band {
        return Err(LercError::WrongParam("Huffman input length mismatch"));
    }
    let flavor = if version == CodecVersion::Lerc2V2 {
        BitStuffFlavor::V2
    } else {
        BitStuffFlavor::V3Plus
    };
    let xor = if signed_char { 0x80u8 } else { 0u8 };

    let mut counts1 = [0u64; 256];
    let mut counts2 = [0u64; 256];
    let mut n_syms = 0usize;
    let check_mode2 = version >= CodecVersion::Lerc2V4;

    if let Some(m) = mask {
        for d in 0..n_depth {
            let mut prev = 0u8;
            for r in 0..n_rows {
                for c in 0..n_cols {
                    let px = r * n_cols + c;
                    if m[px] == 0 {
                        continue;
                    }
                    let v = vals[px * n_depth + d];
                    let pred = if c > 0 && m[px - 1] != 0 {
                        prev
                    } else if r > 0 && m[px - n_cols] != 0 {
                        vals[(px - n_cols) * n_depth + d]
                    } else {
                        prev
                    };
                    let sym = v.wrapping_sub(pred) ^ xor;
                    counts1[usize::from(sym)] += 1;
                    if check_mode2 {
                        counts2[usize::from(v ^ xor)] += 1;
                    }
                    n_syms += 1;
                    prev = v;
                }
            }
        }
        if n_syms == 0 {
            return Ok(None);
        }
    } else if n_depth == 1 {
        for r in 0..n_rows {
            let row = &vals[r * n_cols..(r + 1) * n_cols];
            let pred0 = if r == 0 { 0u8 } else { vals[(r - 1) * n_cols] };
            let s0 = row[0].wrapping_sub(pred0) ^ xor;
            counts1[usize::from(s0)] += 1;
            if check_mode2 {
                counts2[usize::from(row[0] ^ xor)] += 1;
            }
            for c in 1..n_cols {
                let s = row[c].wrapping_sub(row[c - 1]) ^ xor;
                counts1[usize::from(s)] += 1;
                if check_mode2 {
                    counts2[usize::from(row[c] ^ xor)] += 1;
                }
            }
        }
    } else if n_depth == 2 {
        count_huff_const_depth::<2>(
            vals,
            n_cols,
            n_rows,
            xor,
            check_mode2,
            &mut counts1,
            &mut counts2,
        );
    } else if n_depth == 3 {
        count_huff_const_depth::<3>(
            vals,
            n_cols,
            n_rows,
            xor,
            check_mode2,
            &mut counts1,
            &mut counts2,
        );
    } else if n_depth == 4 {
        count_huff_const_depth::<4>(
            vals,
            n_cols,
            n_rows,
            xor,
            check_mode2,
            &mut counts1,
            &mut counts2,
        );
    } else {
        let row_stride = n_cols * n_depth;
        for d in 0..n_depth {
            for r in 0..n_rows {
                let row = &vals[r * row_stride..(r + 1) * row_stride];
                let pred0 = if r == 0 {
                    0u8
                } else {
                    vals[(r - 1) * row_stride + d]
                };
                let mut left = row[d];
                let s0 = left.wrapping_sub(pred0) ^ xor;
                counts1[usize::from(s0)] += 1;
                if check_mode2 {
                    counts2[usize::from(left ^ xor)] += 1;
                }
                for px in row[n_depth..].chunks_exact(n_depth) {
                    let v = px[d];
                    let s = v.wrapping_sub(left) ^ xor;
                    counts1[usize::from(s)] += 1;
                    if check_mode2 {
                        counts2[usize::from(v ^ xor)] += 1;
                    }
                    left = v;
                }
            }
        }
    }

    let mut hscratch = FastHuffmanScratch::new();
    let (t1, tbl1, body1) = hscratch
        .build_and_estimate(&counts1, flavor)
        .expect("non-empty Huffman counts");
    let est1 = tbl1.saturating_add(body1);

    let m2_opt = if check_mode2 {
        Some(
            hscratch
                .build_and_estimate(&counts2, flavor)
                .expect("non-empty mode2 counts"),
        )
    } else {
        None
    };
    let est2 = m2_opt
        .as_ref()
        .map_or(usize::MAX, |(_, a, b)| a.saturating_add(*b));

    if est2 < est1 && est2 < max_bytes {
        let (table, tbl_bytes, body_bytes) = m2_opt.expect("est2 < usize::MAX");
        return Ok(Some(HuffmanU8Plan {
            mode: 2,
            table,
            tbl_bytes,
            body_bytes,
            xor,
        }));
    }
    if est1 < max_bytes {
        return Ok(Some(HuffmanU8Plan {
            mode: 1,
            table: t1,
            tbl_bytes: tbl1,
            body_bytes: body1,
            xor,
        }));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_huffman_u8_plan(
    plan: &HuffmanU8Plan,
    vals: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
    version: CodecVersion,
) -> (u8, Vec<u8>) {
    let flavor = if version == CodecVersion::Lerc2V2 {
        BitStuffFlavor::V2
    } else {
        BitStuffFlavor::V3Plus
    };
    let table = &plan.table;
    let xor = plan.xor;
    let mut out = Vec::with_capacity(plan.tbl_bytes + plan.body_bytes);
    table.write_non_empty(flavor, &mut out);
    let body_start = out.len();
    out.resize(body_start + plan.body_bytes, 0);

    if plan.mode == 2 {
        if let Some(m) = mask {
            let mut writer = MsbWordWriter::new();
            let mut pos = 0usize;
            for (px, &mv) in m.iter().enumerate() {
                if mv != 0 {
                    let base = px * n_depth;
                    for &v in &vals[base..base + n_depth] {
                        let idx = usize::from(v ^ xor);
                        writer.write_bits_slice(
                            table.codes[idx],
                            usize::from(table.code_lengths[idx]),
                            &mut out[body_start..],
                            &mut pos,
                        );
                    }
                }
            }
            writer.finish_with_sentinel_slice(&mut out[body_start..], &mut pos);
        } else if xor == 0 {
            write_huffman_body_slice(vals, table, &mut out[body_start..]);
        } else {
            let mut writer = MsbWordWriter::new();
            let mut pos = 0usize;
            for &v in vals {
                let idx = usize::from(v ^ xor);
                writer.write_bits_slice(
                    table.codes[idx],
                    usize::from(table.code_lengths[idx]),
                    &mut out[body_start..],
                    &mut pos,
                );
            }
            writer.finish_with_sentinel_slice(&mut out[body_start..], &mut pos);
        }
        return (2u8, out);
    }

    let dst = &mut out[body_start..];
    let mut writer = MsbWordWriter::new();
    let mut pos = 0usize;
    if let Some(m) = mask {
        for d in 0..n_depth {
            let mut prev = 0u8;
            for r in 0..n_rows {
                for c in 0..n_cols {
                    let px = r * n_cols + c;
                    if m[px] == 0 {
                        continue;
                    }
                    let v = vals[px * n_depth + d];
                    let pred = if c > 0 && m[px - 1] != 0 {
                        prev
                    } else if r > 0 && m[px - n_cols] != 0 {
                        vals[(px - n_cols) * n_depth + d]
                    } else {
                        prev
                    };
                    let idx = usize::from(v.wrapping_sub(pred) ^ xor);
                    writer.write_bits_slice(
                        table.codes[idx],
                        usize::from(table.code_lengths[idx]),
                        dst,
                        &mut pos,
                    );
                    prev = v;
                }
            }
        }
    } else if n_depth == 1 {
        for r in 0..n_rows {
            let row = &vals[r * n_cols..(r + 1) * n_cols];
            let pred0 = if r == 0 { 0u8 } else { vals[(r - 1) * n_cols] };
            let idx0 = usize::from(row[0].wrapping_sub(pred0) ^ xor);
            writer.write_bits_slice(
                table.codes[idx0],
                usize::from(table.code_lengths[idx0]),
                dst,
                &mut pos,
            );
            let mut left = row[0];
            for &v in &row[1..] {
                let idx = usize::from(v.wrapping_sub(left) ^ xor);
                writer.write_bits_slice(
                    table.codes[idx],
                    usize::from(table.code_lengths[idx]),
                    dst,
                    &mut pos,
                );
                left = v;
            }
        }
    } else {
        let row_stride = n_cols * n_depth;
        for d in 0..n_depth {
            for r in 0..n_rows {
                let row = &vals[r * row_stride..(r + 1) * row_stride];
                let pred0 = if r == 0 {
                    0u8
                } else {
                    vals[(r - 1) * row_stride + d]
                };
                let mut left = row[d];
                let idx0 = usize::from(left.wrapping_sub(pred0) ^ xor);
                writer.write_bits_slice(
                    table.codes[idx0],
                    usize::from(table.code_lengths[idx0]),
                    dst,
                    &mut pos,
                );
                for px in row[n_depth..].chunks_exact(n_depth) {
                    let v = px[d];
                    let idx = usize::from(v.wrapping_sub(left) ^ xor);
                    writer.write_bits_slice(
                        table.codes[idx],
                        usize::from(table.code_lengths[idx]),
                        dst,
                        &mut pos,
                    );
                    left = v;
                }
            }
        }
    }
    writer.finish_with_sentinel_slice(dst, &mut pos);
    (1u8, out)
}

/// Try to Huffman-compress an 8-bit band (modes 1 and 2, skipping mode 2 on v2/v3),
/// returning `Some((sub_mode, payload))` if strictly smaller than `max_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn try_encode_huffman_u8(
    vals: &[u8],
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
    version: CodecVersion,
    max_bytes: usize,
    signed_char: bool,
) -> Result<Option<(u8, Vec<u8>)>> {
    let Some(plan) = plan_huffman_u8(
        vals,
        n_cols,
        n_rows,
        n_depth,
        mask,
        version,
        max_bytes,
        signed_char,
    )?
    else {
        return Ok(None);
    };
    let res = pack_huffman_u8_plan(&plan, vals, n_cols, n_rows, n_depth, mask, version);
    debug_assert!(res.1.len() < max_bytes);
    Ok(Some(res))
}

/// Encode raw `u8` symbols using a Huffman table without 2D differencing (used e.g. by `BitPlane`).
pub fn encode_huffman_raw(syms: &[u8], flavor: BitStuffFlavor) -> Result<Option<Vec<u8>>> {
    if syms.is_empty() {
        return Ok(None);
    }
    let mut counts = [0u64; 256];
    for &s in syms {
        counts[usize::from(s)] += 1;
    }
    let mut scratch = FastHuffmanScratch::new();
    let (table, tbl_len, body_bytes) = scratch
        .build_and_estimate(&counts, flavor)
        .expect("non-empty syms always yield a Huffman table");
    let mut out = Vec::with_capacity(tbl_len + body_bytes);
    encode_huffman_stream_into(syms, false, &table, body_bytes, flavor, &mut out);
    Ok(Some(out))
}

#[inline]
fn decode_huffman_syms_fast(
    reader: &mut MsbWordReader<'_>,
    lut_arr: &[u16; LUT_SIZE],
    tree: Option<&DecodeTree>,
    out: &mut [u8],
    xor: u8,
) -> Result<()> {
    let count = out.len();
    let mut i = 0usize;
    let data = reader.data;
    let data_len = data.len();
    let mut buf = reader.buf;
    let mut bits_left = reader.bits_left;
    let mut byte_pos = reader.byte_pos;

    while i + 1 < count && byte_pos + 8 <= data_len {
        if bits_left < 24 {
            let w = u32::from_le_bytes([
                data[byte_pos],
                data[byte_pos + 1],
                data[byte_pos + 2],
                data[byte_pos + 3],
            ]);
            buf |= u64::from(w) << (32 - bits_left);
            bits_left += 32;
            byte_pos += 4;
        }
        let e0 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
        if e0 == 0 {
            reader.buf = buf;
            reader.bits_left = bits_left;
            reader.byte_pos = byte_pos;
            out[i] = decode_long_or_err(reader, tree)? ^ xor;
            buf = reader.buf;
            bits_left = reader.bits_left;
            byte_pos = reader.byte_pos;
            i += 1;
            continue;
        }
        let l0 = u32::from(e0 >> 8);
        buf <<= l0;
        bits_left -= l0;
        out[i] = (e0 as u8) ^ xor;

        let e1 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
        if e1 == 0 {
            reader.buf = buf;
            reader.bits_left = bits_left;
            reader.byte_pos = byte_pos;
            out[i + 1] = decode_long_or_err(reader, tree)? ^ xor;
            buf = reader.buf;
            bits_left = reader.bits_left;
            byte_pos = reader.byte_pos;
            i += 2;
            continue;
        }
        let l1 = u32::from(e1 >> 8);
        buf <<= l1;
        bits_left -= l1;
        out[i + 1] = (e1 as u8) ^ xor;
        i += 2;
    }

    reader.buf = buf;
    reader.bits_left = bits_left;
    reader.byte_pos = byte_pos;
    for slot in &mut out[i..] {
        *slot = decode_next_sym(reader, lut_arr, tree)? ^ xor;
    }
    Ok(())
}

/// Decode a raw Huffman symbol stream of `count` bytes into `Vec<u8>`, returning `(bytes, consumed)`.
pub fn decode_huffman_raw(
    src: &[u8],
    count: usize,
    flavor: BitStuffFlavor,
) -> Result<(Vec<u8>, usize)> {
    let (table, tbl_used) = HuffmanTable::read_from_memory(src, flavor)?;
    let (lut, tree) = table.build_decoder()?;
    let mut reader = MsbWordReader::new(&src[tbl_used..]);
    let mut out = vec![0u8; count];
    decode_huffman_syms_fast(&mut reader, &lut, tree.as_ref(), &mut out, 0)?;
    let mut consumed = tbl_used + reader.bytes_consumed();
    if consumed + 4 <= src.len() {
        consumed += 4;
    }
    Ok((out, consumed))
}

/// Decode a LERC2 Huffman payload (`mode == 1` delta or `mode == 2` direct) into `u8` symbols
/// (returning decoded `u8` values in valid-pixel order, `n_valid * n_depth` elements, plus bytes consumed).
#[allow(clippy::too_many_arguments)]
pub fn decode_huffman_u8(
    src: &[u8],
    mode: u8,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
    flavor: BitStuffFlavor,
    signed_char: bool,
) -> Result<(Vec<u8>, usize)> {
    let (_n_pixels, total_band) = checked_huff_dims(n_cols, n_rows, n_depth, mask)?;
    let mut full = vec![0u8; total_band];
    let consumed = decode_huffman_u8_into(
        src,
        mode,
        n_cols,
        n_rows,
        n_depth,
        mask,
        flavor,
        signed_char,
        &mut full,
    )?;
    if let Some(m) = mask {
        let mut out = Vec::with_capacity(total_band);
        for (px, &mv) in m.iter().enumerate() {
            if mv != 0 {
                let base = px * n_depth;
                out.extend_from_slice(&full[base..base + n_depth]);
            }
        }
        Ok((out, consumed))
    } else {
        Ok((full, consumed))
    }
}

#[cold]
#[inline(never)]
fn decode_long_or_err(reader: &mut MsbWordReader<'_>, tree: Option<&DecodeTree>) -> Result<u8> {
    match tree {
        Some(t) => t.decode_one(reader),
        None => Err(LercError::CorruptData("invalid Huffman code in bitstream")),
    }
}

#[inline]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn decode_mode1_strided_fast<const CONST_STRIDE: usize>(
    reader: &mut MsbWordReader<'_>,
    lut_arr: &[u16; LUT_SIZE],
    tree: Option<&DecodeTree>,
    n_rows: usize,
    n_cols: usize,
    runtime_stride: usize,
    d_off: usize,
    xor: u8,
    dst: &mut [u8],
) -> Result<()> {
    let stride = if CONST_STRIDE != 0 {
        CONST_STRIDE
    } else {
        runtime_stride
    };
    let data = reader.data;
    let data_len = data.len();
    let mut buf = reader.buf;
    let mut bits_left = reader.bits_left;
    let mut byte_pos = reader.byte_pos;

    if CONST_STRIDE == 1 && xor == 0 {
        for r in 0..n_rows {
            let pred0 = if r == 0 { 0u8 } else { dst[(r - 1) * n_cols] };
            let row = &mut dst[r * n_cols..(r + 1) * n_cols];
            if bits_left < 16 {
                while bits_left <= 32 && byte_pos + 4 <= data_len {
                    let w = u32::from_le_bytes([
                        data[byte_pos],
                        data[byte_pos + 1],
                        data[byte_pos + 2],
                        data[byte_pos + 3],
                    ]);
                    buf |= u64::from(w) << (32 - bits_left);
                    bits_left += 32;
                    byte_pos += 4;
                }
            }
            let e_init = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
            let sym0 = if e_init != 0 && u32::from(e_init >> 8) <= bits_left {
                let len = u32::from(e_init >> 8);
                buf <<= len;
                bits_left -= len;
                e_init as u8
            } else {
                reader.buf = buf;
                reader.bits_left = bits_left;
                reader.byte_pos = byte_pos;
                let s = decode_next_sym(reader, lut_arr, tree)?;
                buf = reader.buf;
                bits_left = reader.bits_left;
                byte_pos = reader.byte_pos;
                s
            };
            let mut prev = pred0.wrapping_add(sym0);
            row[0] = prev;
            let mut c = 1usize;
            while c + 1 < n_cols && byte_pos + 8 <= data_len {
                if bits_left < 24 {
                    let w = u32::from_le_bytes([
                        data[byte_pos],
                        data[byte_pos + 1],
                        data[byte_pos + 2],
                        data[byte_pos + 3],
                    ]);
                    buf |= u64::from(w) << (32 - bits_left);
                    bits_left += 32;
                    byte_pos += 4;
                }
                let e0 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
                if e0 == 0 {
                    reader.buf = buf;
                    reader.bits_left = bits_left;
                    reader.byte_pos = byte_pos;
                    let s = decode_long_or_err(reader, tree)?;
                    buf = reader.buf;
                    bits_left = reader.bits_left;
                    byte_pos = reader.byte_pos;
                    prev = prev.wrapping_add(s);
                    row[c] = prev;
                    c += 1;
                    continue;
                }
                let l0 = u32::from(e0 >> 8);
                buf <<= l0;
                bits_left -= l0;
                prev = prev.wrapping_add(e0 as u8);
                row[c] = prev;

                let e1 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
                if e1 == 0 {
                    reader.buf = buf;
                    reader.bits_left = bits_left;
                    reader.byte_pos = byte_pos;
                    let s = decode_long_or_err(reader, tree)?;
                    buf = reader.buf;
                    bits_left = reader.bits_left;
                    byte_pos = reader.byte_pos;
                    prev = prev.wrapping_add(s);
                    row[c + 1] = prev;
                    c += 2;
                    continue;
                }
                let l1 = u32::from(e1 >> 8);
                buf <<= l1;
                bits_left -= l1;
                prev = prev.wrapping_add(e1 as u8);
                row[c + 1] = prev;
                c += 2;
            }
            if c < n_cols {
                reader.buf = buf;
                reader.bits_left = bits_left;
                reader.byte_pos = byte_pos;
                while c < n_cols {
                    let sym = decode_next_sym(reader, lut_arr, tree)?;
                    prev = prev.wrapping_add(sym);
                    row[c] = prev;
                    c += 1;
                }
                buf = reader.buf;
                bits_left = reader.bits_left;
                byte_pos = reader.byte_pos;
            }
        }
        reader.buf = buf;
        reader.bits_left = bits_left;
        reader.byte_pos = byte_pos;
        return Ok(());
    }

    let row_stride = n_cols * stride;
    for r in 0..n_rows {
        let pred0 = if r == 0 {
            0u8
        } else {
            dst[(r - 1) * row_stride + d_off]
        };
        let row = &mut dst[r * row_stride..(r + 1) * row_stride];
        reader.buf = buf;
        reader.bits_left = bits_left;
        reader.byte_pos = byte_pos;
        let sym0 = decode_next_sym(reader, lut_arr, tree)?;
        buf = reader.buf;
        bits_left = reader.bits_left;
        byte_pos = reader.byte_pos;
        let mut prev = pred0.wrapping_add(sym0 ^ xor);
        row[d_off] = prev;
        let mut c = 1usize;
        while c + 1 < n_cols && byte_pos + 8 <= data_len {
            if bits_left < 24 {
                let w = u32::from_le_bytes([
                    data[byte_pos],
                    data[byte_pos + 1],
                    data[byte_pos + 2],
                    data[byte_pos + 3],
                ]);
                buf |= u64::from(w) << (32 - bits_left);
                bits_left += 32;
                byte_pos += 4;
            }
            let e0 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
            if e0 == 0 {
                reader.buf = buf;
                reader.bits_left = bits_left;
                reader.byte_pos = byte_pos;
                let s = decode_long_or_err(reader, tree)?;
                buf = reader.buf;
                bits_left = reader.bits_left;
                byte_pos = reader.byte_pos;
                prev = prev.wrapping_add(s ^ xor);
                row[c * stride + d_off] = prev;
                c += 1;
                continue;
            }
            let l0 = u32::from(e0 >> 8);
            buf <<= l0;
            bits_left -= l0;
            prev = prev.wrapping_add((e0 as u8) ^ xor);
            row[c * stride + d_off] = prev;

            let e1 = lut_arr[(buf >> (64 - LUT_BITS)) as usize];
            if e1 == 0 {
                reader.buf = buf;
                reader.bits_left = bits_left;
                reader.byte_pos = byte_pos;
                let s = decode_long_or_err(reader, tree)?;
                buf = reader.buf;
                bits_left = reader.bits_left;
                byte_pos = reader.byte_pos;
                prev = prev.wrapping_add(s ^ xor);
                row[(c + 1) * stride + d_off] = prev;
                c += 2;
                continue;
            }
            let l1 = u32::from(e1 >> 8);
            buf <<= l1;
            bits_left -= l1;
            prev = prev.wrapping_add((e1 as u8) ^ xor);
            row[(c + 1) * stride + d_off] = prev;
            c += 2;
        }
        if c < n_cols {
            reader.buf = buf;
            reader.bits_left = bits_left;
            reader.byte_pos = byte_pos;
            while c < n_cols {
                let sym = decode_next_sym(reader, lut_arr, tree)?;
                prev = prev.wrapping_add(sym ^ xor);
                row[c * stride + d_off] = prev;
                c += 1;
            }
            buf = reader.buf;
            bits_left = reader.bits_left;
            byte_pos = reader.byte_pos;
        }
    }
    reader.buf = buf;
    reader.bits_left = bits_left;
    reader.byte_pos = byte_pos;
    Ok(())
}

/// Decode a LERC2 Huffman payload directly into full raster `dst` (`n_rows * n_cols * n_depth` bytes),
/// leaving masked-out slots untouched.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn decode_huffman_u8_into(
    src: &[u8],
    mode: u8,
    n_cols: usize,
    n_rows: usize,
    n_depth: usize,
    mask: Option<&[u8]>,
    flavor: BitStuffFlavor,
    signed_char: bool,
    dst: &mut [u8],
) -> Result<usize> {
    let (_n_pixels, total_band) = checked_huff_dims(n_cols, n_rows, n_depth, mask)?;
    if dst.len() != total_band {
        return Err(LercError::WrongParam("Huffman destination buffer mismatch"));
    }

    let (table, tbl_used) = HuffmanTable::read_from_memory(src, flavor)?;
    let (lut, tree) = table.build_decoder()?;
    let mut reader = MsbWordReader::new(&src[tbl_used..]);
    let xor = if signed_char { 0x80u8 } else { 0u8 };

    if mode == 2 {
        if let Some(m) = mask {
            for (px, &mv) in m.iter().enumerate() {
                if mv != 0 {
                    let base = px * n_depth;
                    for slot in &mut dst[base..base + n_depth] {
                        let sym = decode_next_sym(&mut reader, &*lut, tree.as_ref())?;
                        *slot = sym ^ xor;
                    }
                }
            }
        } else {
            decode_huffman_syms_fast(&mut reader, &lut, tree.as_ref(), dst, xor)?;
        }
    } else if mode == 1 {
        if let Some(m) = mask {
            for d in 0..n_depth {
                let mut prev = 0u8;
                for r in 0..n_rows {
                    for c in 0..n_cols {
                        let px = r * n_cols + c;
                        if m[px] == 0 {
                            continue;
                        }
                        let pred = if c > 0 && m[px - 1] != 0 {
                            prev
                        } else if r > 0 && m[px - n_cols] != 0 {
                            dst[(px - n_cols) * n_depth + d]
                        } else {
                            prev
                        };
                        let sym = decode_next_sym(&mut reader, &lut[..], tree.as_ref())?;
                        let val = pred.wrapping_add(sym ^ xor);
                        dst[px * n_depth + d] = val;
                        prev = val;
                    }
                }
            }
        } else if n_depth == 1 {
            decode_mode1_strided_fast::<1>(
                &mut reader,
                &lut,
                tree.as_ref(),
                n_rows,
                n_cols,
                1,
                0,
                xor,
                dst,
            )?;
        } else if n_depth == 3 {
            for d in 0..3 {
                decode_mode1_strided_fast::<3>(
                    &mut reader,
                    &lut,
                    tree.as_ref(),
                    n_rows,
                    n_cols,
                    3,
                    d,
                    xor,
                    dst,
                )?;
            }
        } else {
            for d in 0..n_depth {
                decode_mode1_strided_fast::<0>(
                    &mut reader,
                    &lut,
                    tree.as_ref(),
                    n_rows,
                    n_cols,
                    n_depth,
                    d,
                    xor,
                    dst,
                )?;
            }
        }
    } else {
        return Err(LercError::CorruptData("unsupported LERC2 Huffman mode"));
    }

    // LERC2 Huffman appends a 4-byte trailing 0u32 lookahead sentinel after the bit-stream words.
    let mut consumed = tbl_used + reader.bytes_consumed();
    if consumed + 4 <= src.len() {
        consumed += 4;
    }
    Ok(consumed)
}

#[cfg(test)]
mod huffman_cov_tests {
    use super::*;

    #[test]
    fn internal_huffman_error_guards() {
        let mut r = MsbWordReader::new(&[0u8; 8]);
        assert!(decode_long_or_err(&mut r, None).is_err());

        assert!(
            encode_huffman_raw(&[], BitStuffFlavor::V3Plus)
                .unwrap()
                .is_none()
        );

        let mut dst = [0u8; 4];
        assert!(
            decode_huffman_u8_into(
                &[0u8; 8],
                1,
                2,
                2,
                1,
                None,
                BitStuffFlavor::V3Plus,
                false,
                &mut [0u8; 3]
            )
            .is_err()
        );
        assert!(
            decode_huffman_u8_into(
                &[0u8; 8],
                1,
                2,
                2,
                1,
                Some(&[1u8; 2]),
                BitStuffFlavor::V3Plus,
                false,
                &mut dst,
            )
            .is_err()
        );
        assert!(
            decode_huffman_u8_into(
                &[],
                1,
                usize::MAX,
                2,
                1,
                None,
                BitStuffFlavor::V3Plus,
                false,
                &mut [],
            )
            .is_err()
        );
        assert!(
            decode_huffman_u8_into(
                &[],
                1,
                2,
                2,
                usize::MAX / 2,
                None,
                BitStuffFlavor::V3Plus,
                false,
                &mut [],
            )
            .is_err()
        );

        let mut lens = [0u16; 2];
        limit_code_lengths(&mut lens, 12);
        let mut lens2 = [2u16];
        limit_code_lengths(&mut lens2, 12);
        let mut lens3 = [12u16; 5000];
        limit_code_lengths(&mut lens3, 12);

        assert!(
            try_encode_huffman_u8(&[], 0, 0, 1, None, CodecVersion::Lerc2V4, 100, false).is_err()
        );
        assert!(
            try_encode_huffman_u8(&[1, 2], 2, 2, 1, None, CodecVersion::Lerc2V4, 100, false)
                .is_err()
        );
        assert!(decode_huffman_u8(&[], 1, 0, 1, 1, None, BitStuffFlavor::V3Plus, false).is_err());
        assert!(compute_u8_deltas(&[], 0, 1, 1, None).is_empty());
        assert!(compute_u8_deltas(&[1, 2], 2, 2, 1, None).is_empty());
        assert!(compute_u8_deltas(&[1, 2, 3, 4], 2, 2, 1, Some(&[1])).is_empty());
        let fib_fast = FastByteHuffman::from_counts(&{
            let mut fc = [0u64; 256];
            fc[17] = 1;
            fc[16] = 1;
            for i in (0..16).rev() {
                fc[i] = fc[i + 1] + fc[i + 2];
            }
            fc
        })
        .unwrap();
        assert!(fib_fast.code_lengths.iter().all(|&l| l <= 32));
        assert!(FastByteHuffman::from_counts(&[0u64; 256]).is_none());
        let mut s_one = [0u64; 256];
        s_one[5] = 10;
        let fast_one = FastByteHuffman::from_counts(&s_one).unwrap();
        assert_eq!(fast_one.code_lengths[5], 1);
        let empty_tbl = HuffmanTable {
            size: 0,
            code_lengths: Vec::new(),
            codes: Vec::new(),
        };
        assert!(
            empty_tbl
                .write_to_memory(BitStuffFlavor::V3Plus, &mut Vec::new())
                .is_err()
        );

        let mut fib_counts = [0u64; 256];
        fib_counts[17] = 1;
        fib_counts[16] = 1;
        for i in (0..16).rev() {
            fib_counts[i] = fib_counts[i + 1] + fib_counts[i + 2];
        }
        let tbl_fib = HuffmanTable::from_counts(&fib_counts).unwrap();
        assert!(tbl_fib.code_lengths[16] > 12 && tbl_fib.code_lengths[17] > 12);
        let mut huff_fib = Vec::new();
        tbl_fib
            .write_to_memory(BitStuffFlavor::V3Plus, &mut huff_fib)
            .unwrap();
        let mut syms = vec![0u8; 64 * 4];
        // Row 0 c=1 hits e0==0; Row 1 c=1 is short (0) and c=2 hits e1==0.
        syms[1] = 17;
        syms[64 + 2] = 16;
        let mut w_fib = MsbWordWriter::new();
        for &s in &syms {
            let idx = usize::from(s);
            w_fib.write_bits(
                tbl_fib.codes[idx],
                usize::from(tbl_fib.code_lengths[idx]),
                &mut huff_fib,
            );
        }
        w_fib.finish_u32_padded(&mut huff_fib);
        w_fib.finish_u32_padded(&mut huff_fib);
        huff_fib.extend_from_slice(&[0u8; 16]);
        let mut dec_fib = vec![0u8; 64 * 4];
        decode_huffman_u8_into(
            &huff_fib,
            1,
            64,
            4,
            1,
            None,
            BitStuffFlavor::V3Plus,
            false,
            &mut dec_fib,
        )
        .unwrap();
        assert_eq!(dec_fib[1], 17);
        assert_eq!(dec_fib[64 + 2], 16);

        let bad_lut = HuffmanTable {
            size: 1,
            code_lengths: vec![1],
            codes: vec![1u32 << 12],
        };
        assert!(bad_lut.build_decoder().is_err());

        let non_prefix = HuffmanTable {
            size: 2,
            code_lengths: vec![1, 13],
            codes: vec![0, 0],
        };
        assert!(non_prefix.build_decoder().is_err());

        let dup_long = HuffmanTable {
            size: 2,
            code_lengths: vec![13, 13],
            codes: vec![0, 0],
        };
        assert!(dup_long.build_decoder().is_err());

        let incomplete = HuffmanTable {
            size: 2,
            code_lengths: vec![1, 13],
            codes: vec![0, 1u32 << 12],
        };
        let (lut, tree) = incomplete.build_decoder().unwrap();
        let mut r2 = MsbWordReader::new(&[0, 0, 0, 0xC0, 0, 0, 0, 0]);
        assert!(decode_next_sym(&mut r2, &*lut, tree.as_ref()).is_err());
        let r_eof_bytes = 0x0000_0800u32.to_le_bytes();
        let mut r_eof = MsbWordReader::new(&r_eof_bytes);
        for _ in 0..20 {
            assert_eq!(
                decode_next_sym(&mut r_eof, &*lut, tree.as_ref()).unwrap(),
                0
            );
        }
        assert!(decode_next_sym(&mut r_eof, &*lut, tree.as_ref()).is_err());

        // Empty code table hits find_circular_span None + write_to_memory error.
        let empty_tbl = HuffmanTable {
            size: 2,
            code_lengths: vec![0, 0],
            codes: vec![0, 0],
        };
        assert!(
            empty_tbl
                .write_to_memory(BitStuffFlavor::V3Plus, &mut Vec::new())
                .is_err()
        );

        // Trigger decode_long_or_err / decode_next_sym error in decode_mode1_strided_fast & decode_huffman_raw.
        let mut inc_blob = Vec::new();
        incomplete
            .write_to_memory(BitStuffFlavor::V3Plus, &mut inc_blob)
            .unwrap();
        let tbl_len = inc_blob.len();
        let mut bad_tbl_blob = Vec::new();
        dup_long
            .write_to_memory(BitStuffFlavor::V3Plus, &mut bad_tbl_blob)
            .unwrap();
        assert!(
            decode_huffman_u8_into(
                &bad_tbl_blob,
                1,
                2,
                1,
                1,
                None,
                BitStuffFlavor::V3Plus,
                false,
                &mut [0u8; 2],
            )
            .is_err()
        );
        // sym0 at c=0 for both n_depth=1 (<1>) and n_depth=2 (<0>)
        let mut inc_c0 = inc_blob[..tbl_len].to_vec();
        inc_c0.extend_from_slice(&0xC000_0000u32.to_le_bytes());
        for d in [1usize, 2] {
            let mut d_buf = [0u8; 8];
            assert!(
                decode_huffman_u8_into(
                    &inc_c0,
                    1,
                    4,
                    1,
                    d,
                    None,
                    BitStuffFlavor::V3Plus,
                    false,
                    &mut d_buf[..4 * d]
                )
                .is_err()
            );
        }
        // tail c < n_cols with len < 8 bytes (c=2 triggers tail decode_next_sym)
        let mut inc_tail = inc_blob[..tbl_len].to_vec();
        inc_tail.extend_from_slice(&0x3000_0000u32.to_le_bytes());
        for d in [1usize, 2] {
            let mut d_buf = [0u8; 8];
            assert!(
                decode_huffman_u8_into(
                    &inc_tail,
                    1,
                    4,
                    1,
                    d,
                    None,
                    BitStuffFlavor::V3Plus,
                    false,
                    &mut d_buf[..4 * d]
                )
                .is_err()
            );
        }
        // e0==0 at c=1: c=0 bit '0' (MSB=0), c=1 bits '11...' -> word 0 = 0x6000_0000
        let mut inc_e0 = inc_blob[..tbl_len].to_vec();
        inc_e0.extend_from_slice(&0x6000_0000u32.to_le_bytes());
        inc_e0.extend_from_slice(&[0u8; 16]);
        let mut d_e0 = [0u8; 24];
        for d in [1usize, 3] {
            assert!(
                decode_huffman_u8_into(
                    &inc_e0,
                    1,
                    8,
                    1,
                    d,
                    None,
                    BitStuffFlavor::V3Plus,
                    false,
                    &mut d_e0[..8 * d]
                )
                .is_err()
            );
        }
        assert!(decode_huffman_raw(&inc_e0, 8, BitStuffFlavor::V3Plus).is_err());
        // e1==0 at c=2: c=0 bit '0', c=1 bit '0', c=2 bits '11...' -> word 0 = 0x3000_0000
        let mut inc_e1 = inc_blob[..tbl_len].to_vec();
        inc_e1.extend_from_slice(&0x3000_0000u32.to_le_bytes());
        inc_e1.extend_from_slice(&[0u8; 16]);
        for d in [1usize, 3] {
            assert!(
                decode_huffman_u8_into(
                    &inc_e1,
                    1,
                    8,
                    1,
                    d,
                    None,
                    BitStuffFlavor::V3Plus,
                    false,
                    &mut d_e0[..8 * d]
                )
                .is_err()
            );
        }
        assert!(decode_huffman_raw(&inc_e1, 8, BitStuffFlavor::V3Plus).is_err());
        // Truncated masked mode=2 and mode=1 in decode_huffman_u8_into.
        let m4 = [1u8, 0, 1, 1];
        assert!(
            decode_huffman_u8_into(
                &inc_blob,
                2,
                2,
                2,
                1,
                Some(&m4),
                BitStuffFlavor::V3Plus,
                false,
                &mut d_e0[..4]
            )
            .is_err()
        );
        assert!(
            decode_huffman_u8_into(
                &inc_blob,
                1,
                2,
                2,
                1,
                Some(&m4),
                BitStuffFlavor::V3Plus,
                false,
                &mut d_e0[..4]
            )
            .is_err()
        );

        let mut fibs = [0u64; 256];
        fibs[0] = 1;
        fibs[1] = 1;
        for i in 2..35 {
            fibs[i] = fibs[i - 1] + fibs[i - 2];
        }
        assert!(FastByteHuffman::from_counts(&fibs).is_some());

        let mut out = Vec::new();
        let mut w = MsbWordWriter::new();
        w.write_bits(0xFFFF, 16, &mut out);
        w.write_bits(1, 17, &mut out);
        w.finish_u32_padded(&mut out);
    }
}
