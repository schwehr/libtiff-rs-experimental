// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 1951 DEFLATE block compressor, hash-chain LZ77 search, and LSB-first bit writer.

use crate::error::{DeflateError, Result, Strategy, Z_DEFAULT_COMPRESSION};
use crate::huffman::{
    CL_ORDER, DIST_BASE, DIST_EXTRA, END_OF_BLOCK, FIXED_DIST_CODES, FIXED_DIST_LENS,
    FIXED_LITLEN_CODES, FIXED_LITLEN_LENS, HuffmanScratch, LEN_TO_SYM, LENGTH_BASE, LENGTH_EXTRA,
    MAX_BITS, MAX_CL_BITS, NUM_ACTIVE_DIST_SYMS, NUM_ACTIVE_LITLEN_SYMS, NUM_CL_SYMS,
    NUM_DIST_SYMS, NUM_LITLEN_SYMS, build_canonical_codes, compute_huffman_lengths,
    distance_to_symbol,
};

/// Minimum LZ77 match length in RFC 1951.
pub const MIN_MATCH: usize = 3;
/// Maximum LZ77 match length in RFC 1951.
pub const MAX_MATCH: usize = 258;
/// Default sliding window size (`32 KiB`).
pub const MAX_WINDOW_SIZE: usize = 32768;

const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_MASK: usize = HASH_SIZE - 1;
const BLOCK_TOKEN_LIMIT: usize = 16384;
const BLOCK_RAW_LIMIT: usize = 131_072;
const BLOCK_BYTE_LIMIT: usize = 65535;

/// Reusable LSB-first bit writer backed by a byte `Vec`.
pub struct BitWriter {
    /// Accumulated output bytes.
    pub buf: Vec<u8>,
    bitbuf: u64,
    bits: u8,
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BitWriter {
    /// Create an empty bit writer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            bitbuf: 0,
            bits: 0,
        }
    }

    /// Clear buffered bytes and bits while retaining allocation capacity.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.bitbuf = 0;
        self.bits = 0;
    }

    /// Number of whole buffered bytes and trailing partial bits (`0..=7`).
    #[inline]
    #[must_use]
    pub fn pending(&self) -> (usize, u8) {
        (self.buf.len() + usize::from(self.bits / 8), self.bits % 8)
    }

    /// Append up to `32` LSB-first bits (`val & ((1 << nbits) - 1)`).
    #[inline]
    pub fn write_bits(&mut self, val: u32, nbits: u8) {
        debug_assert!(nbits <= 32);
        self.bitbuf |= u64::from(val) << self.bits;
        self.bits += nbits;
        if self.bits >= 32 {
            self.buf
                .extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bits -= 32;
        }
    }

    /// Flush all complete 8-bit bytes into `buf`, leaving `0..=7` partial bits.
    #[inline]
    pub fn flush_whole_bytes(&mut self) {
        while self.bits >= 8 {
            self.buf.push(self.bitbuf as u8);
            self.bitbuf >>= 8;
            self.bits -= 8;
        }
    }

    /// Pad any trailing partial byte with zero bits and flush all bytes to `buf`.
    #[inline]
    pub fn align_to_byte(&mut self) {
        self.flush_whole_bytes();
        if self.bits > 0 {
            self.buf.push(self.bitbuf as u8);
            self.bitbuf = 0;
            self.bits = 0;
        }
    }

    /// Write an RFC 1951 stored (`BTYPE=00`) block of up to `65535` bytes.
    pub fn write_stored_block(&mut self, data: &[u8], bfinal: bool) {
        debug_assert!(data.len() <= BLOCK_BYTE_LIMIT);
        self.write_bits(u32::from(bfinal), 3);
        self.align_to_byte();
        let len = data.len() as u16;
        self.buf.extend_from_slice(&len.to_le_bytes());
        self.buf.extend_from_slice(&(!len).to_le_bytes());
        self.buf.extend_from_slice(data);
    }

    /// Write a `Z_SYNC_FLUSH` / `Z_FULL_FLUSH` empty stored block (`00 00 ff ff`).
    pub fn write_sync_flush_marker(&mut self) {
        self.write_stored_block(&[], false);
    }

    /// Write a `Z_PARTIAL_FLUSH` empty fixed Huffman block (`BTYPE=01`, 7-bit EOB = `10` bits).
    pub fn write_partial_flush_marker(&mut self) {
        self.write_bits(0b010, 3);
        self.write_bits(u32::from(FIXED_LITLEN_CODES[END_OF_BLOCK]), 7);
        self.flush_whole_bytes();
    }
}

/// Packed LZ77 item: literal (`< 256`) or `(length, distance)` match (`bit 31 = 1`).
#[inline]
#[must_use]
pub const fn encode_literal(byte: u8) -> u32 {
    byte as u32
}

/// Encode a match `(len in 3..=258, dist in 1..=32768)` into a packed `u32` token.
#[inline]
#[must_use]
pub const fn encode_match(len: usize, dist: usize) -> u32 {
    0x8000_0000 | (((len - MIN_MATCH) as u32) << 16) | (dist as u32)
}

/// Decode a packed token into `Ok(literal)` or `Err((len, dist))`.
#[inline]
pub const fn decode_token(tok: u32) -> core::result::Result<u8, (usize, usize)> {
    if (tok & 0x8000_0000) == 0 {
        Ok(tok as u8)
    } else {
        let len = ((tok >> 16) & 0xFF) as usize + MIN_MATCH;
        let dist = (tok & 0xFFFF) as usize;
        Err((len, dist))
    }
}

/// RLE-encode `litlen_lens[..hlit]` + `dist_lens[..hdist]` into code-length symbols `0..=18`.
pub fn rle_encode_code_lengths(
    combined: &[u8],
    out_syms: &mut Vec<(u8, u8, u8)>,
    cl_freqs: &mut [u32; NUM_CL_SYMS],
) {
    out_syms.clear();
    cl_freqs.fill(0);
    let mut i = 0usize;
    while i < combined.len() {
        let cur = combined[i];
        let mut run = 1usize;
        while i + run < combined.len() && combined[i + run] == cur {
            run += 1;
        }
        if cur == 0 {
            let mut rem = run;
            while rem >= 3 {
                if rem >= 11 {
                    let take = rem.min(138);
                    out_syms.push((18, 7, (take - 11) as u8));
                    cl_freqs[18] += 1;
                    rem -= take;
                } else {
                    let take = rem.min(10);
                    out_syms.push((17, 3, (take - 3) as u8));
                    cl_freqs[17] += 1;
                    rem -= take;
                }
            }
            for _ in 0..rem {
                out_syms.push((0, 0, 0));
                cl_freqs[0] += 1;
            }
        } else {
            out_syms.push((cur, 0, 0));
            cl_freqs[usize::from(cur)] += 1;
            let mut rem = run - 1;
            while rem >= 3 {
                let take = rem.min(6);
                out_syms.push((16, 2, (take - 3) as u8));
                cl_freqs[16] += 1;
                rem -= take;
            }
            for _ in 0..rem {
                out_syms.push((cur, 0, 0));
                cl_freqs[usize::from(cur)] += 1;
            }
        }
        i += run;
    }
}

/// Reusable scratch state for Huffman block header construction and block emission.
pub struct BlockEmitScratch {
    /// Reusable Package-Merge Huffman tree builder scratch buffers.
    pub huffman: HuffmanScratch,
    litlen_lens: [u8; NUM_LITLEN_SYMS],
    dist_lens: [u8; NUM_DIST_SYMS],
    litlen_codes: [u16; NUM_ACTIVE_LITLEN_SYMS],
    dist_codes: [u16; NUM_ACTIVE_DIST_SYMS],
    cl_lens: [u8; NUM_CL_SYMS],
    cl_codes: [u16; NUM_CL_SYMS],
    cl_freqs: [u32; NUM_CL_SYMS],
    combined_lens: [u8; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
    rle_syms: Vec<(u8, u8, u8)>,
}

impl Default for BlockEmitScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockEmitScratch {
    /// Create reusable scratch space for emitting DEFLATE blocks.
    #[must_use]
    pub fn new() -> Self {
        Self {
            huffman: HuffmanScratch::new(),
            litlen_lens: [0; NUM_LITLEN_SYMS],
            dist_lens: [0; NUM_DIST_SYMS],
            litlen_codes: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_codes: [0; NUM_ACTIVE_DIST_SYMS],
            cl_lens: [0; NUM_CL_SYMS],
            cl_codes: [0; NUM_CL_SYMS],
            cl_freqs: [0; NUM_CL_SYMS],
            combined_lens: [0; NUM_ACTIVE_LITLEN_SYMS + NUM_ACTIVE_DIST_SYMS],
            rle_syms: Vec::with_capacity(320),
        }
    }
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

/// Inputs describing one RFC 1951 DEFLATE block to emit.
#[derive(Clone, Copy)]
pub struct BlockSpec<'a> {
    /// Uncompressed raw bytes corresponding to this block (for stored-block fallback).
    pub raw_bytes: &'a [u8],
    /// Packed LZ77 tokens for this block.
    pub tokens: &'a [u32],
    /// Symbol frequencies for the literal/length alphabet (`0..=285`).
    pub litlen_freq: &'a [u32; NUM_ACTIVE_LITLEN_SYMS],
    /// Symbol frequencies for the distance alphabet (`0..=29`).
    pub dist_freq: &'a [u32; NUM_ACTIVE_DIST_SYMS],
    /// Restrict Huffman coding to fixed codes or stored blocks.
    pub force_fixed: bool,
    /// Set the `BFINAL` bit on the last emitted block.
    pub bfinal: bool,
}

/// Emit a single DEFLATE block (choosing best of Dynamic, Fixed, or Stored).
pub fn emit_deflate_block(
    writer: &mut BitWriter,
    block: BlockSpec<'_>,
    scratch: &mut BlockEmitScratch,
) {
    let raw_bytes = block.raw_bytes;
    let tokens = block.tokens;
    let dist_freq = block.dist_freq;
    let force_fixed = block.force_fixed;
    let bfinal = block.bfinal;
    let mut litlen_freq = *block.litlen_freq;
    litlen_freq[END_OF_BLOCK] = 1;

    let pad_bits = u64::from((8 - ((writer.bits + 3) % 8)) % 8);
    let num_stored_chunks = if raw_bytes.is_empty() {
        1u64
    } else {
        (raw_bytes.len() as u64).div_ceil(BLOCK_BYTE_LIMIT as u64)
    };
    let stored_bits =
        3 + pad_bits + 32 + (num_stored_chunks - 1) * 40 + (raw_bytes.len() as u64) * 8;
    let fixed_bits = 3 + payload_bits(
        &litlen_freq,
        dist_freq,
        &FIXED_LITLEN_LENS,
        &FIXED_DIST_LENS,
    );

    let use_dynamic = if force_fixed {
        false
    } else {
        compute_huffman_lengths(
            &litlen_freq,
            MAX_BITS,
            &mut scratch.litlen_lens[..NUM_ACTIVE_LITLEN_SYMS],
            &mut scratch.huffman,
        );
        compute_huffman_lengths(
            dist_freq,
            MAX_BITS,
            &mut scratch.dist_lens[..NUM_ACTIVE_DIST_SYMS],
            &mut scratch.huffman,
        );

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

        rle_encode_code_lengths(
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
        let dyn_bits = 3
            + cl_tree_bits
            + payload_bits(
                &litlen_freq,
                dist_freq,
                &scratch.litlen_lens,
                &scratch.dist_lens,
            );

        if stored_bits <= dyn_bits && stored_bits <= fixed_bits {
            emit_stored_chunks(writer, raw_bytes, bfinal);
            return;
        }
        dyn_bits < fixed_bits
    };

    if stored_bits <= fixed_bits && !use_dynamic {
        emit_stored_chunks(writer, raw_bytes, bfinal);
        return;
    }

    if use_dynamic {
        let mut hlit = NUM_ACTIVE_LITLEN_SYMS;
        while hlit > 257 && scratch.litlen_lens[hlit - 1] == 0 {
            hlit -= 1;
        }
        let mut hdist = NUM_ACTIVE_DIST_SYMS;
        while hdist > 1 && scratch.dist_lens[hdist - 1] == 0 {
            hdist -= 1;
        }
        let mut hclen = NUM_CL_SYMS;
        while hclen > 4 && scratch.cl_lens[CL_ORDER[hclen - 1]] == 0 {
            hclen -= 1;
        }

        build_canonical_codes(&scratch.cl_lens, &mut scratch.cl_codes);
        build_canonical_codes(
            &scratch.litlen_lens[..hlit],
            &mut scratch.litlen_codes[..hlit],
        );
        build_canonical_codes(
            &scratch.dist_lens[..hdist],
            &mut scratch.dist_codes[..hdist],
        );

        writer.write_bits(u32::from(bfinal) | (2 << 1), 3);
        writer.write_bits((hlit - 257) as u32, 5);
        writer.write_bits((hdist - 1) as u32, 5);
        writer.write_bits((hclen - 4) as u32, 4);
        for &cl_idx in &CL_ORDER[..hclen] {
            writer.write_bits(u32::from(scratch.cl_lens[cl_idx]), 3);
        }
        for &(sym, extra_bits, extra_val) in &scratch.rle_syms {
            let si = usize::from(sym);
            writer.write_bits(u32::from(scratch.cl_codes[si]), scratch.cl_lens[si]);
            if extra_bits != 0 {
                writer.write_bits(u32::from(extra_val), extra_bits);
            }
        }
        emit_tokens(
            writer,
            tokens,
            &scratch.litlen_codes,
            &scratch.litlen_lens[..NUM_ACTIVE_LITLEN_SYMS],
            &scratch.dist_codes,
            &scratch.dist_lens[..NUM_ACTIVE_DIST_SYMS],
        );
    } else {
        writer.write_bits(u32::from(bfinal) | (1 << 1), 3);
        emit_tokens(
            writer,
            tokens,
            &FIXED_LITLEN_CODES[..NUM_ACTIVE_LITLEN_SYMS],
            &FIXED_LITLEN_LENS[..NUM_ACTIVE_LITLEN_SYMS],
            &FIXED_DIST_CODES[..NUM_ACTIVE_DIST_SYMS],
            &FIXED_DIST_LENS[..NUM_ACTIVE_DIST_SYMS],
        );
    }
}

fn emit_stored_chunks(writer: &mut BitWriter, raw_bytes: &[u8], bfinal: bool) {
    let total_chunks = raw_bytes.len().div_ceil(BLOCK_BYTE_LIMIT);
    for (idx, chunk) in raw_bytes.chunks(BLOCK_BYTE_LIMIT).enumerate() {
        writer.write_stored_block(chunk, bfinal && idx + 1 == total_chunks);
    }
}

#[inline]
fn emit_tokens(
    writer: &mut BitWriter,
    tokens: &[u32],
    litlen_codes: &[u16],
    litlen_lens: &[u8],
    dist_codes: &[u16],
    dist_lens: &[u8],
) {
    let base = writer.buf.len();
    let max_bytes = tokens.len() * 6 + 16;
    writer.buf.resize(base + max_bytes, 0);
    let out = &mut writer.buf[..];
    let mut pos = base;
    let mut bitbuf = writer.bitbuf;
    let mut bits = writer.bits;

    for &tok in tokens {
        if (tok & 0x8000_0000) == 0 {
            let s = (tok & 0xFF) as usize;
            bitbuf |= u64::from(litlen_codes[s]) << bits;
            bits += litlen_lens[s];
            out[pos..pos + 8].copy_from_slice(&bitbuf.to_le_bytes());
            let adv = usize::from(bits >> 3);
            pos += adv;
            bitbuf >>= adv << 3;
            bits &= 7;
        } else {
            let len = ((tok >> 16) & 0xFF) as usize + MIN_MATCH;
            let dist = (tok & 0xFFFF) as usize;
            let l_sym = usize::from(LEN_TO_SYM[len]);
            let l_idx = l_sym - 257;
            let l_len = litlen_lens[l_sym];
            let l_tot = l_len + LENGTH_EXTRA[l_idx];
            let l_bits = u64::from(litlen_codes[l_sym])
                | (u64::from((len as u16) - LENGTH_BASE[l_idx]) << l_len);

            let d_sym = distance_to_symbol(dist);
            let d_len = dist_lens[d_sym];
            let d_tot = d_len + DIST_EXTRA[d_sym];
            let d_bits = u64::from(dist_codes[d_sym])
                | (u64::from((dist as u16) - DIST_BASE[d_sym]) << d_len);
            let ld_bits = l_bits | (d_bits << l_tot);
            bitbuf |= ld_bits << bits;
            bits += l_tot + d_tot;

            out[pos..pos + 8].copy_from_slice(&bitbuf.to_le_bytes());
            let adv = usize::from(bits >> 3);
            pos += adv;
            bitbuf >>= adv << 3;
            bits &= 7;
        }
    }
    bitbuf |= u64::from(litlen_codes[END_OF_BLOCK]) << bits;
    bits += litlen_lens[END_OF_BLOCK];
    while bits >= 8 {
        out[pos] = bitbuf as u8;
        bitbuf >>= 8;
        bits -= 8;
        pos += 1;
    }
    writer.buf.truncate(pos);
    writer.bitbuf = bitbuf;
    writer.bits = bits;
}

/// Level configuration tuple for streaming LZ77 compression.
#[derive(Clone, Copy)]
struct LevelParams {
    good_len: usize,
    max_lazy: usize,
    nice_len: usize,
    max_chain: usize,
    use_lazy: bool,
}

const LEVEL_TABLE: [LevelParams; 10] = [
    LevelParams {
        good_len: 0,
        max_lazy: 0,
        nice_len: 0,
        max_chain: 0,
        use_lazy: false,
    },
    LevelParams {
        good_len: 4,
        max_lazy: 4,
        nice_len: 8,
        max_chain: 2,
        use_lazy: false,
    },
    LevelParams {
        good_len: 4,
        max_lazy: 5,
        nice_len: 14,
        max_chain: 5,
        use_lazy: false,
    },
    LevelParams {
        good_len: 4,
        max_lazy: 6,
        nice_len: 32,
        max_chain: 32,
        use_lazy: false,
    },
    LevelParams {
        good_len: 4,
        max_lazy: 4,
        nice_len: 14,
        max_chain: 10,
        use_lazy: true,
    },
    LevelParams {
        good_len: 8,
        max_lazy: 16,
        nice_len: 32,
        max_chain: 32,
        use_lazy: true,
    },
    LevelParams {
        good_len: 8,
        max_lazy: 16,
        nice_len: 128,
        max_chain: 80,
        use_lazy: true,
    },
    LevelParams {
        good_len: 8,
        max_lazy: 32,
        nice_len: 128,
        max_chain: 256,
        use_lazy: true,
    },
    LevelParams {
        good_len: 32,
        max_lazy: 128,
        nice_len: 258,
        max_chain: 416,
        use_lazy: true,
    },
    LevelParams {
        good_len: 32,
        max_lazy: 256,
        nice_len: 258,
        max_chain: 768,
        use_lazy: true,
    },
];

/// Compute a fast 15-bit hash from 3 bytes at `data[pos..pos+3]`.
#[inline(always)]
#[allow(clippy::inline_always)]
#[must_use]
pub fn hash3(data: &[u8], pos: usize) -> usize {
    let b = &data[pos..pos + 3];
    let v = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
    ((v.wrapping_mul(0x1E35_A7BD) >> (32 - HASH_BITS)) as usize) & HASH_MASK
}

/// Measure longest match between `data[pos..]` and `data[cand..]` up to `max_len`.
#[inline]
#[must_use]
pub fn match_length(
    data: &[u8],
    pos: usize,
    cand: usize,
    max_len: usize,
    best_len: usize,
) -> usize {
    if best_len >= max_len {
        return 0;
    }
    if best_len >= MIN_MATCH && data[cand + best_len] != data[pos + best_len] {
        return 0;
    }
    if data[cand] != data[pos] || data[cand + 1] != data[pos + 1] || data[cand + 2] != data[pos + 2]
    {
        return 0;
    }
    let mut len = 3usize;
    while len + 8 <= max_len {
        let a = u64::from_le_bytes(data[pos + len..pos + len + 8].try_into().unwrap());
        let b = u64::from_le_bytes(data[cand + len..cand + len + 8].try_into().unwrap());
        let diff = a ^ b;
        if diff != 0 {
            len += (diff.trailing_zeros() >> 3) as usize;
            return len;
        }
        len += 8;
    }
    while len < max_len && data[pos + len] == data[cand + len] {
        len += 1;
    }
    len
}

trait PrevSlice {
    fn next_cand(&self, cand: usize) -> usize;
}

impl PrevSlice for [u16; MAX_WINDOW_SIZE] {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn next_cand(&self, cand: usize) -> usize {
        usize::from(self[cand & (MAX_WINDOW_SIZE - 1)])
    }
}

struct MaskedPrev<'a>(&'a [u16], usize);

impl PrevSlice for MaskedPrev<'_> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn next_cand(&self, cand: usize) -> usize {
        usize::from(self.0[cand & self.1])
    }
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn walk_match_chain<P: PrevSlice>(
    win: &[u8],
    prev: &P,
    cur_pos: usize,
    max_len: usize,
    min_pos: usize,
    nice: usize,
    mut cand_plus1: usize,
    mut chain: usize,
    mut best_len: usize,
    mut best_dist: usize,
) -> (usize, usize) {
    let pw = &win[cur_pos..cur_pos + max_len];
    let w_head = &win[..cur_pos + 2];
    let scan_start = u16::from_ne_bytes(pw[0..2].try_into().unwrap());
    let mut off_m1 = (best_len - 1).min(max_len - 2);
    let mut w_tail = &win[off_m1..cur_pos + off_m1 + 2];
    let mut scan_end = u16::from_ne_bytes(pw[off_m1..off_m1 + 2].try_into().unwrap());
    while cand_plus1 > min_pos && cand_plus1 <= cur_pos && chain > 0 {
        let cand = cand_plus1 - 1;
        if u16::from_ne_bytes(w_tail[cand..cand + 2].try_into().unwrap()) == scan_end
            && u16::from_ne_bytes(w_head[cand..cand + 2].try_into().unwrap()) == scan_start
        {
            let cw = &win[cand..cand + max_len];
            let len = 'm: {
                let mut l = 2usize;
                while l + 8 <= max_len {
                    let a = u64::from_le_bytes(pw[l..l + 8].try_into().unwrap());
                    let b = u64::from_le_bytes(cw[l..l + 8].try_into().unwrap());
                    let diff = a ^ b;
                    if diff != 0 {
                        break 'm l + (diff.trailing_zeros() >> 3) as usize;
                    }
                    l += 8;
                }
                while l < max_len && pw[l] == cw[l] {
                    l += 1;
                }
                l
            };
            if len > best_len {
                best_len = len;
                best_dist = cur_pos - cand;
                if best_len >= nice {
                    break;
                }
                off_m1 = (best_len - 1).min(max_len - 2);
                w_tail = &win[off_m1..cur_pos + off_m1 + 2];
                scan_end = u16::from_ne_bytes(pw[off_m1..off_m1 + 2].try_into().unwrap());
            }
        }
        chain = chain.saturating_sub(1);
        if chain == 0 {
            break;
        }
        cand_plus1 = prev.next_cand(cand);
    }
    (best_len, best_dist)
}

/// Streaming stateful RFC 1951 DEFLATE compressor supporting levels `0..=9` and strategies.
pub struct DeflateEngine {
    level: u8,
    strategy: Strategy,
    window_bits: u8,
    window_size: usize,
    buf_half: usize,
    buf_mask: usize,
    window: Vec<u8>,
    head: Box<[u16; HASH_SIZE]>,
    prev: Vec<u16>,
    strstart: usize,
    lookahead: usize,
    prev_match_len: usize,
    prev_match_dist: usize,
    match_available: bool,
    tokens: Vec<u32>,
    block_raw: Vec<u8>,
    litlen_freq: [u32; NUM_ACTIVE_LITLEN_SYMS],
    dist_freq: [u32; NUM_ACTIVE_DIST_SYMS],
    emit_scratch: BlockEmitScratch,
    finished: bool,
}

impl DeflateEngine {
    /// Create a streaming DEFLATE compressor with explicit `level` (`-1..=9`),
    /// `window_bits` (`8..=15`), and [`Strategy`].
    pub fn new(level: i32, window_bits: u8, strategy: Strategy) -> Result<Self> {
        let resolved = resolve_zlib_level(level)?;
        if !(8..=15).contains(&window_bits) {
            return Err(DeflateError::InvalidWindowBits(i32::from(window_bits)));
        }
        let window_size = 1usize << window_bits;
        let buf_half = window_size.max(2048);
        Ok(Self {
            level: resolved,
            strategy,
            window_bits,
            window_size,
            buf_half,
            buf_mask: buf_half - 1,
            window: vec![0u8; buf_half * 2],
            head: vec![0u16; HASH_SIZE].into_boxed_slice().try_into().unwrap(),
            prev: vec![0u16; buf_half],
            strstart: 0,
            lookahead: 0,
            prev_match_len: 0,
            prev_match_dist: 0,
            match_available: false,
            tokens: Vec::with_capacity(BLOCK_TOKEN_LIMIT),
            block_raw: Vec::with_capacity(BLOCK_RAW_LIMIT),
            litlen_freq: [0; NUM_ACTIVE_LITLEN_SYMS],
            dist_freq: [0; NUM_ACTIVE_DIST_SYMS],
            emit_scratch: BlockEmitScratch::new(),
            finished: false,
        })
    }

    /// Current compression level (`0..=9`).
    #[must_use]
    pub const fn level(&self) -> i32 {
        self.level as i32
    }

    /// Current compression strategy.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Configured window bits (`8..=15`).
    #[must_use]
    pub const fn window_bits(&self) -> u8 {
        self.window_bits
    }

    #[must_use]
    pub(crate) const fn buf_half(&self) -> usize {
        self.buf_half
    }

    /// Whether the final block (`BFINAL=1`) has been emitted.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Whether there are unconsumed lookahead bytes or buffered tokens waiting to be flushed.
    #[must_use]
    pub fn has_buffered_data(&self) -> bool {
        self.lookahead > 0
            || !self.tokens.is_empty()
            || !self.block_raw.is_empty()
            || self.match_available
    }

    /// Reset engine state while retaining allocated buffers, level, strategy, and window size.
    pub fn reset(&mut self) {
        self.head.fill(0);
        self.prev.fill(0);
        self.strstart = 0;
        self.lookahead = 0;
        self.prev_match_len = 0;
        self.prev_match_dist = 0;
        self.match_available = false;
        self.tokens.clear();
        self.block_raw.clear();
        self.litlen_freq.fill(0);
        self.dist_freq.fill(0);
        self.finished = false;
    }

    /// Clear match history for `Z_FULL_FLUSH` while preserving current byte cursor.
    pub fn clear_history(&mut self) {
        self.head.fill(0);
        self.prev.fill(0);
        self.match_available = false;
        self.prev_match_len = 0;
    }

    /// Preload preset dictionary into the sliding window and hash chains.
    pub fn set_dictionary(&mut self, dict: &[u8]) {
        self.reset();
        let max_dict = self.window_size.saturating_sub(MAX_MATCH + 4);
        let slice = if dict.len() > max_dict {
            &dict[dict.len() - max_dict..]
        } else {
            dict
        };
        if slice.is_empty() {
            return;
        }
        self.window[..slice.len()].copy_from_slice(slice);
        self.strstart = slice.len();
        if self.level > 0 && slice.len() >= MIN_MATCH {
            for pos in 0..=slice.len() - MIN_MATCH {
                self.insert_hash(pos);
            }
        }
    }

    /// Update compression level and strategy at a flushed block boundary.
    pub fn set_params(&mut self, level: i32, strategy: Strategy) -> Result<()> {
        let resolved = resolve_zlib_level(level)?;
        let was_stored = self.level == 0;
        self.level = resolved;
        self.strategy = strategy;
        if was_stored && resolved > 0 {
            self.head.fill(0);
            self.prev.fill(0);
            if self.strstart >= MIN_MATCH {
                let start = self.strstart.saturating_sub(self.window_size);
                for pos in start..=self.strstart - MIN_MATCH {
                    self.insert_hash(pos);
                }
            }
        }
        Ok(())
    }

    /// Feed input bytes into the sliding window, returning how many bytes were accepted.
    pub fn feed_input(&mut self, input: &[u8]) -> usize {
        if self.finished || input.is_empty() {
            return 0;
        }
        if self.strstart + self.lookahead >= self.window.len() - MAX_MATCH {
            self.slide_window();
        }
        let avail_space = self.window.len() - (self.strstart + self.lookahead);
        let take = input.len().min(avail_space);
        let dst = self.strstart + self.lookahead;
        self.window[dst..dst + take].copy_from_slice(&input[..take]);
        self.lookahead += take;
        take
    }

    /// Process buffered window bytes and emit completed blocks into `writer`.
    pub fn compress_step(&mut self, writer: &mut BitWriter, flush: bool, bfinal: bool) {
        if self.finished {
            return;
        }
        if self.level == 0 {
            self.compress_stored(writer, flush, bfinal);
            return;
        }

        match self.strategy {
            Strategy::HuffmanOnly => self.compress_huffman_only(writer, flush, bfinal),
            Strategy::Rle => self.compress_rle(writer, flush, bfinal),
            Strategy::Default | Strategy::Filtered | Strategy::Fixed => {
                let params = LEVEL_TABLE[usize::from(self.level)];
                if params.use_lazy {
                    self.compress_lazy(writer, flush, bfinal, params);
                } else {
                    self.compress_fast(writer, flush, bfinal, params);
                }
            }
        }

        if bfinal {
            self.finished = true;
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn insert_hash_val(&mut self, pos: usize, h: usize) {
        let hi = h & HASH_MASK;
        let prev = self.head[hi];
        let pi = pos & self.buf_mask;
        self.prev[pi] = prev;
        self.head[hi] = (pos + 1) as u16;
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn insert_hash(&mut self, pos: usize) {
        let h = hash3(&self.window, pos);
        self.insert_hash_val(pos, h);
    }

    fn slide_window(&mut self) {
        if self.strstart <= self.buf_half {
            return;
        }
        let w = self.buf_half;
        self.window.copy_within(w..w * 2, 0);
        self.strstart -= w;
        for h in self.head.iter_mut() {
            *h = (*h).saturating_sub(w as u16);
        }
        for p in &mut self.prev {
            *p = (*p).saturating_sub(w as u16);
        }
    }

    fn push_literal(&mut self, b: u8) {
        self.tokens.push(encode_literal(b));
        self.block_raw.push(b);
        self.litlen_freq[usize::from(b)] += 1;
    }

    fn push_match_at(&mut self, start_pos: usize, len: usize, dist: usize) {
        self.tokens.push(encode_match(len, dist));
        self.block_raw
            .extend_from_slice(&self.window[start_pos..start_pos + len]);
        self.litlen_freq[usize::from(LEN_TO_SYM[len])] += 1;
        self.dist_freq[distance_to_symbol(dist)] += 1;
    }

    fn flush_block(&mut self, writer: &mut BitWriter, bfinal: bool) {
        let force_fixed = self.strategy == Strategy::Fixed;
        emit_deflate_block(
            writer,
            BlockSpec {
                raw_bytes: &self.block_raw,
                tokens: &self.tokens,
                litlen_freq: &self.litlen_freq,
                dist_freq: &self.dist_freq,
                force_fixed,
                bfinal,
            },
            &mut self.emit_scratch,
        );
        self.block_raw.clear();
        self.tokens.clear();
        self.litlen_freq.fill(0);
        self.dist_freq.fill(0);
    }

    fn should_flush_block(&self) -> bool {
        self.tokens.len() >= BLOCK_TOKEN_LIMIT || self.block_raw.len() >= BLOCK_RAW_LIMIT
    }

    fn compress_stored(&mut self, writer: &mut BitWriter, flush: bool, bfinal: bool) {
        while self.lookahead > 0 {
            let take = self.lookahead.min(BLOCK_BYTE_LIMIT - self.block_raw.len());
            self.block_raw
                .extend_from_slice(&self.window[self.strstart..self.strstart + take]);
            self.strstart += take;
            self.lookahead -= take;
            if self.block_raw.len() == BLOCK_BYTE_LIMIT {
                let is_last = bfinal && self.lookahead == 0;
                writer.write_stored_block(&self.block_raw, is_last);
                self.block_raw.clear();
                if is_last {
                    self.finished = true;
                    return;
                }
            }
        }
        if flush && (!self.block_raw.is_empty() || (bfinal && !self.finished)) {
            writer.write_stored_block(&self.block_raw, bfinal);
            self.block_raw.clear();
            if bfinal {
                self.finished = true;
            }
        }
    }

    fn compress_huffman_only(&mut self, writer: &mut BitWriter, flush: bool, bfinal: bool) {
        while self.lookahead > 0 {
            let b = self.window[self.strstart];
            self.push_literal(b);
            self.strstart += 1;
            self.lookahead -= 1;
            if self.should_flush_block() {
                let is_last = bfinal && self.lookahead == 0;
                self.flush_block(writer, is_last);
                if is_last {
                    return;
                }
            }
        }
        if flush && (!self.tokens.is_empty() || bfinal) {
            self.flush_block(writer, bfinal);
        }
    }

    fn compress_rle(&mut self, writer: &mut BitWriter, flush: bool, bfinal: bool) {
        let min_look = if flush { 1 } else { MAX_MATCH + 1 };
        while self.lookahead >= min_look {
            let mut mlen = 0usize;
            if self.strstart > 0 && self.lookahead >= MIN_MATCH {
                let prev_b = self.window[self.strstart - 1];
                let max_l = self.lookahead.min(MAX_MATCH);
                while mlen < max_l && self.window[self.strstart + mlen] == prev_b {
                    mlen += 1;
                }
            }
            if mlen >= MIN_MATCH {
                self.push_match_at(self.strstart, mlen, 1);
                self.strstart += mlen;
                self.lookahead -= mlen;
            } else {
                let b = self.window[self.strstart];
                self.push_literal(b);
                self.strstart += 1;
                self.lookahead -= 1;
            }
            if self.should_flush_block() {
                let is_last = bfinal && self.lookahead == 0;
                self.flush_block(writer, is_last);
                if is_last {
                    return;
                }
            }
        }
        if flush && (!self.tokens.is_empty() || bfinal) {
            self.flush_block(writer, bfinal);
        }
    }

    fn longest_match(
        &self,
        cur_pos: usize,
        best_start: usize,
        params: LevelParams,
        h: usize,
    ) -> (usize, usize) {
        let max_len = self.lookahead.min(MAX_MATCH);
        if max_len < MIN_MATCH || best_start >= max_len {
            return (0, 0);
        }
        let Some(win) = self.window.get(..cur_pos + max_len) else {
            return (0, 0);
        };
        let min_pos = cur_pos.saturating_sub(self.window_size);
        let cand_plus1 = usize::from(self.head[h & HASH_MASK]);
        let mut best_len = best_start.max(MIN_MATCH - 1);
        let mut best_dist = 0usize;
        let nice = params.nice_len.min(max_len);
        if cur_pos > min_pos && cur_pos + 4 <= win.len() {
            let v4 = u32::from_le_bytes(win[cur_pos..cur_pos + 4].try_into().unwrap());
            let b0 = v4 as u8;
            if v4 == v4.rotate_right(8) && win[cur_pos - 1] == b0 {
                let pat = u64::from_ne_bytes([b0; 8]);
                let pw = &win[cur_pos..cur_pos + max_len];
                let mut rle = 4usize;
                while rle + 8 <= max_len {
                    let diff = u64::from_le_bytes(pw[rle..rle + 8].try_into().unwrap()) ^ pat;
                    if diff != 0 {
                        rle += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    rle += 8;
                }
                if rle + 8 > max_len {
                    while rle < max_len && pw[rle] == b0 {
                        rle += 1;
                    }
                }
                if rle >= nice {
                    return (rle, 1);
                }
                if rle > best_len {
                    best_len = rle;
                    best_dist = 1;
                }
            }
        }
        if best_dist == 0 && (cand_plus1 <= min_pos || cand_plus1 > cur_pos) {
            return (0, 0);
        }
        let chain = if best_start >= params.good_len {
            params.max_chain >> 2
        } else {
            params.max_chain
        };

        let prev = &self.prev[..self.buf_half];
        debug_assert!(prev.len().is_power_of_two());
        let mask = prev.len() - 1;
        let (best_len, best_dist) = if let Ok(prev32) = <&[u16; MAX_WINDOW_SIZE]>::try_from(prev) {
            walk_match_chain(
                win, prev32, cur_pos, max_len, min_pos, nice, cand_plus1, chain, best_len,
                best_dist,
            )
        } else {
            walk_match_chain(
                win,
                &MaskedPrev(prev, mask),
                cur_pos,
                max_len,
                min_pos,
                nice,
                cand_plus1,
                chain,
                best_len,
                best_dist,
            )
        };
        if self.strategy == Strategy::Filtered && best_len <= 5 {
            return (0, 0);
        }
        if self.strategy == Strategy::Default && best_len == MIN_MATCH && best_dist > 4096 {
            return (0, 0);
        }
        (best_len, best_dist)
    }

    fn try_emit_incompressible(
        &mut self,
        writer: &mut BitWriter,
        flush: bool,
        bfinal: bool,
    ) -> Option<bool> {
        if self.strategy != Strategy::Default
            || self.window_bits < 12
            || self.match_available
            || !self.tokens.is_empty()
            || !self.block_raw.is_empty()
            || self.lookahead < 16_384
        {
            return None;
        }
        let take = self.lookahead.min(BLOCK_BYTE_LIMIT);
        if !is_incompressible_slice(
            &self.window,
            self.strstart,
            self.strstart + take,
            self.window_size,
        ) {
            return None;
        }
        let tail_start = self.strstart + take.saturating_sub(MAX_MATCH);
        let tail_end = self.strstart + take.saturating_sub(2);
        for p in tail_start..tail_end {
            self.insert_hash(p);
        }
        let is_last = bfinal && flush && take == self.lookahead;
        writer.write_stored_block(&self.window[self.strstart..self.strstart + take], is_last);
        self.strstart += take;
        self.lookahead -= take;
        Some(is_last)
    }

    fn compress_fast(
        &mut self,
        writer: &mut BitWriter,
        flush: bool,
        bfinal: bool,
        params: LevelParams,
    ) {
        while let Some(finished) = self.try_emit_incompressible(writer, flush, bfinal) {
            if finished {
                return;
            }
        }
        let min_look = if flush { 1 } else { MAX_MATCH + 1 };
        let (skip_thr1, skip_thr2) = if self.strategy == Strategy::Default {
            match self.level {
                1 => (10u32, 24u32),
                2 => (18u32, 48u32),
                _ => (u32::MAX, u32::MAX),
            }
        } else {
            (u32::MAX, u32::MAX)
        };
        let mut misses = 0u32;
        while self.lookahead >= min_look {
            let (mlen, mdist) = if self.lookahead >= MIN_MATCH {
                let h = hash3(&self.window, self.strstart);
                let m = self.longest_match(self.strstart, MIN_MATCH - 1, params, h);
                self.insert_hash_val(self.strstart, h);
                m
            } else {
                (0, 0)
            };

            if mlen >= MIN_MATCH {
                misses = 0;
                self.push_match_at(self.strstart, mlen, mdist);
                if mlen <= params.max_lazy {
                    let end = (self.strstart + mlen).min(self.strstart + self.lookahead - 2);
                    let start_ins = if mdist == 1 && mlen >= 6 {
                        end.saturating_sub(2)
                    } else {
                        self.strstart + 1
                    };
                    for p in start_ins..end {
                        self.insert_hash(p);
                    }
                }
                self.strstart += mlen;
                self.lookahead -= mlen;
            } else if misses >= skip_thr1 && self.lookahead > min_look {
                let step = if misses >= skip_thr2 && self.lookahead > min_look + 2 {
                    3usize
                } else {
                    2usize
                };
                if self.tokens.len() + step <= BLOCK_TOKEN_LIMIT
                    && self.block_raw.len() + step <= BLOCK_RAW_LIMIT
                {
                    for off in 0..step {
                        let b = self.window[self.strstart + off];
                        self.push_literal(b);
                    }
                    self.strstart += step;
                    self.lookahead -= step;
                    misses += 1;
                } else {
                    misses += 1;
                    let b = self.window[self.strstart];
                    self.push_literal(b);
                    self.strstart += 1;
                    self.lookahead -= 1;
                }
            } else {
                misses += 1;
                let b = self.window[self.strstart];
                self.push_literal(b);
                self.strstart += 1;
                self.lookahead -= 1;
            }

            if self.should_flush_block() {
                let is_last = bfinal && self.lookahead == 0;
                self.flush_block(writer, is_last);
                if is_last {
                    return;
                }
            }
        }
        if flush && (!self.tokens.is_empty() || bfinal) {
            self.flush_block(writer, bfinal);
        }
    }

    fn compress_lazy(
        &mut self,
        writer: &mut BitWriter,
        flush: bool,
        bfinal: bool,
        params: LevelParams,
    ) {
        while let Some(finished) = self.try_emit_incompressible(writer, flush, bfinal) {
            if finished {
                return;
            }
        }
        let min_look = if flush { 1 } else { MAX_MATCH + 1 };
        while self.lookahead >= min_look {
            let (mlen, mdist) = if self.lookahead >= MIN_MATCH {
                let h = hash3(&self.window, self.strstart);
                let m = self.longest_match(
                    self.strstart,
                    self.prev_match_len.max(MIN_MATCH - 1),
                    params,
                    h,
                );
                self.insert_hash_val(self.strstart, h);
                m
            } else {
                (0, 0)
            };

            if self.match_available
                && self.prev_match_len >= MIN_MATCH
                && mlen <= self.prev_match_len
            {
                let emit_len = self.prev_match_len;
                let emit_dist = self.prev_match_dist;
                self.push_match_at(self.strstart - 1, emit_len, emit_dist);
                let max_insert = self.strstart + self.lookahead - 2;
                let end = (self.strstart + emit_len - 1).min(max_insert);
                let start_ins = if emit_dist == 1 && emit_len >= 6 {
                    end.saturating_sub(2)
                } else {
                    self.strstart + 1
                };
                for p in start_ins..end {
                    self.insert_hash(p);
                }
                self.strstart += emit_len - 1;
                self.lookahead -= emit_len - 1;
                self.match_available = false;
                self.prev_match_len = 0;
            } else if mlen >= MIN_MATCH && mlen < params.max_lazy && self.lookahead > mlen {
                if self.match_available {
                    let prev_b = self.window[self.strstart - 1];
                    self.push_literal(prev_b);
                }
                self.prev_match_len = mlen;
                self.prev_match_dist = mdist;
                self.match_available = true;
                self.strstart += 1;
                self.lookahead -= 1;
            } else if mlen >= MIN_MATCH {
                if self.match_available {
                    let prev_b = self.window[self.strstart - 1];
                    self.push_literal(prev_b);
                    self.match_available = false;
                    self.prev_match_len = 0;
                }
                self.push_match_at(self.strstart, mlen, mdist);
                let max_insert = self.strstart + self.lookahead - 2;
                let end = (self.strstart + mlen).min(max_insert);
                let start_ins = if mdist == 1 && mlen >= 6 {
                    end.saturating_sub(2)
                } else {
                    self.strstart + 1
                };
                for p in start_ins..end {
                    self.insert_hash(p);
                }
                self.strstart += mlen;
                self.lookahead -= mlen;
            } else if self.match_available {
                let prev_b = self.window[self.strstart - 1];
                self.push_literal(prev_b);
                self.match_available = false;
                self.prev_match_len = 0;
                self.push_literal(self.window[self.strstart]);
                self.strstart += 1;
                self.lookahead -= 1;
            } else {
                self.match_available = true;
                self.prev_match_len = 0;
                self.strstart += 1;
                self.lookahead -= 1;
            }

            if self.should_flush_block() && !self.match_available {
                let is_last = bfinal && self.lookahead == 0;
                self.flush_block(writer, is_last);
                if is_last {
                    return;
                }
                while let Some(finished) = self.try_emit_incompressible(writer, flush, bfinal) {
                    if finished {
                        return;
                    }
                }
            }
        }

        if flush {
            if self.match_available {
                let prev_b = self.window[self.strstart - 1];
                self.push_literal(prev_b);
                self.match_available = false;
                self.prev_match_len = 0;
            }
            if !self.tokens.is_empty() || bfinal {
                self.flush_block(writer, bfinal);
            }
        }
    }
}

/// Fast heuristic detecting incompressible chunks using strided byte distribution and 4-byte
/// repeat probes so stored blocks can bypass fruitless LZ77 search without harming mixed data.
pub(crate) fn is_incompressible_slice(
    window: &[u8],
    start: usize,
    end: usize,
    max_dist: usize,
) -> bool {
    let len = end.saturating_sub(start);
    if len < 16_384 || end > window.len() {
        return false;
    }

    let mut hist = [0u32; 256];
    let span = len - 512;
    for k in 0..8 {
        let off = start + (k * span) / 7;
        for &b in &window[off..off + 512] {
            hist[usize::from(b)] += 1;
        }
    }
    let mut sum_sq = 0u64;
    for &c in &hist {
        let v = u64::from(c);
        sum_sq += v * v;
    }
    if sum_sq > 80_000 {
        return false;
    }

    let mut table = [0u32; 2048];
    let mut hits = 0usize;
    let probe_end = start + 1020;
    for p in start..probe_end {
        let v = u32::from_le_bytes(window[p..p + 4].try_into().unwrap());
        let h = ((v.wrapping_mul(0x1E35_A7BD)) >> 21) as usize & 2047;
        let prev = table[h];
        if prev != 0 {
            let q = (prev - 1) as usize;
            if u32::from_le_bytes(window[q..q + 4].try_into().unwrap()) == v {
                hits += 1;
                if hits >= 2 {
                    return false;
                }
            }
        }
        table[h] = (p + 1) as u32;
    }

    let anchor = if len >= 32_768 {
        start + (len >> 1)
    } else {
        start + 1024
    };
    if anchor + 268 <= end {
        table.fill(0);
        for p in anchor..anchor + 260 {
            let v = u32::from_le_bytes(window[p..p + 4].try_into().unwrap());
            let h = ((v.wrapping_mul(0x1E35_A7BD)) >> 21) as usize & 2047;
            table[h] = (p + 1) as u32;
        }
        let hist_start = anchor.saturating_sub(max_dist);
        let mut q = hist_start;
        while q < anchor {
            let v = u32::from_le_bytes(window[q..q + 4].try_into().unwrap());
            let h = ((v.wrapping_mul(0x1E35_A7BD)) >> 21) as usize & 2047;
            let entry = table[h];
            if entry != 0 {
                let p = (entry - 1) as usize;
                let dist = p - q;
                if dist > 0 && dist <= max_dist && window[p..p + 8] == window[q..q + 8] {
                    return false;
                }
            }
            q += 256;
        }
    }

    true
}

/// Validate and normalize a `zlib` compression level (`-1` -> `6`, `0..=9` unchanged).
pub const fn resolve_zlib_level(level: i32) -> Result<u8> {
    if level == Z_DEFAULT_COMPRESSION {
        Ok(6)
    } else if level >= 0 && level <= 9 {
        Ok(level.cast_unsigned() as u8)
    } else {
        Err(DeflateError::InvalidLevel(level))
    }
}
