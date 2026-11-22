// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Huffman literal tree coding, 1-stream and 4-stream decompression and compression.

use crate::error::Error;
use crate::fse::{
    BitReaderRev, FseCTable, FseTable, compress_2state, decompress_2state, normalize_counts_into,
    write_ncount_header,
};

/// Maximum Huffman code bit length allowed by RFC 8878 (`11`).
pub const HUF_MAX_BITS: u8 = 11;

/// Decoded literal section layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiteralsKind {
    /// Raw uncompressed literals (`Literals_Block_Type = 0`).
    Raw,
    /// Single byte repeated `regen_size` times (`Literals_Block_Type = 1`).
    Rle,
    /// Huffman-compressed literals with an inline tree description (`2`).
    Compressed {
        /// True when 4 parallel streams are used instead of 1.
        four_streams: bool,
    },
    /// Huffman-compressed literals reusing the prior block/dictionary tree (`3`).
    Treeless {
        /// True when 4 parallel streams are used instead of 1.
        four_streams: bool,
    },
}

/// Decoded Huffman table for literal decompression.
#[derive(Debug, Clone)]
pub struct HuffmanTable {
    table_log: u8,
    min_bits: u8,
    dual_ready: bool,
    /// Packed `(u16::from(nb_bits) << 8) | u16::from(symbol)` entries (`len == 1 << HUF_MAX_BITS`).
    entries: Vec<u16>,
    /// Active symbols in canonical `entries` order: `(span << 16) | (bits << 8) | sym`.
    syms: Vec<u32>,
    /// 11-bit 2-symbol decode table (`s1 | (s2 << 8) | (total_bits << 16) | (nb_syms << 30)`).
    dual: Vec<u32>,
}

impl PartialEq for HuffmanTable {
    fn eq(&self, other: &Self) -> bool {
        self.table_log == other.table_log && self.entries == other.entries
    }
}

impl Eq for HuffmanTable {}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_stream_fast_entries(
    entries: &[u16; 2048],
    dual_opt: Option<&[u32; 2048]>,
    reader: &mut BitReaderRev<'_>,
    dst: &mut [u8],
) -> Result<(), Error> {
    let mut i = 0usize;
    let (mut c, mut bc, mut ptr, bytes) = reader.raw_parts();
    if bytes.len() >= 8 {
        let max_off = bytes.len() - 8;
        if let Some(dual) = dual_opt {
            while i + 8 <= dst.len() && ptr >= 8 {
                let consume = ((bc >> 3) as usize).min(ptr);
                ptr -= consume;
                bc -= (consume as u32) << 3;
                let off = ptr.min(max_off);
                c = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                let mut wc = c << (bc & 63);
                let mut word = 0u64;
                let mut sh = 0u32;
                for _ in 0..4 {
                    let e = dual[(wc >> 53) as usize];
                    let bits = (e >> 16) & 15;
                    wc <<= bits;
                    bc += bits;
                    word |= u64::from(e as u16) << sh;
                    sh += (e >> 30) << 3;
                }
                dst[i..i + 8].copy_from_slice(&word.to_le_bytes());
                i += (sh >> 3) as usize;
            }
        }
        while i + 4 <= dst.len() && ptr >= 8 {
            let consume = ((bc >> 3) as usize).min(ptr);
            ptr -= consume;
            bc -= (consume as u32) << 3;
            let off = ptr.min(max_off);
            c = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            let mut wc = c << (bc & 63);
            let e0 = entries[(wc >> 53) as usize];
            let l0 = u32::from(e0 >> 8);
            wc <<= l0;
            let e1 = entries[(wc >> 53) as usize];
            let l1 = u32::from(e1 >> 8);
            wc <<= l1;
            let e2 = entries[(wc >> 53) as usize];
            let l2 = u32::from(e2 >> 8);
            wc <<= l2;
            let e3 = entries[(wc >> 53) as usize];
            let l3 = u32::from(e3 >> 8);
            bc += l0 + l1 + l2 + l3;
            let w32 = u32::from(e0 as u8)
                | (u32::from(e1 as u8) << 8)
                | (u32::from(e2 as u8) << 16)
                | (u32::from(e3 as u8) << 24);
            dst[i..i + 4].copy_from_slice(&w32.to_le_bytes());
            i += 4;
        }
        reader.set_raw_parts(c, bc, ptr);
    }
    for slot in &mut dst[i..] {
        let (code, avail) = reader.peek_padded(HUF_MAX_BITS);
        let e = entries[(code as usize) & 2047];
        let len = (e >> 8) as u8;
        if len > avail {
            return Err(Error::Corruption("Huffman stream truncated mid-symbol"));
        }
        reader.consume(len);
        *slot = e as u8;
    }
    if !reader.is_empty() {
        return Err(Error::Corruption("trailing bits in Huffman 1-stream"));
    }
    Ok(())
}

impl HuffmanTable {
    /// Creates an empty placeholder Huffman table for workspace reuse.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            table_log: 0,
            min_bits: HUF_MAX_BITS,
            dual_ready: false,
            entries: Vec::new(),
            syms: Vec::new(),
            dual: Vec::new(),
        }
    }

    /// Rebuilds this canonical Zstandard Huffman decoding table in place from `weights`
    /// (including the final omitted weight), validating completeness and `w <= table_log`.
    pub fn reset_from_weights(&mut self, weights: &[u8]) -> Result<(), Error> {
        if weights.is_empty() || weights.len() > 256 {
            return Err(Error::Corruption("invalid Huffman symbol count"));
        }
        let mut weight_sum: u32 = 0;
        let mut rank_counts = [0u32; 13];
        let mut max_w = 0u8;
        for &w in weights {
            if w > HUF_MAX_BITS {
                return Err(Error::Corruption("Huffman weight exceeds max 11"));
            }
            max_w = max_w.max(w);
            if w > 0 {
                weight_sum = weight_sum.saturating_add(1u32 << (w - 1));
            }
            rank_counts[usize::from(w)] += 1;
        }
        if weight_sum == 0 || !weight_sum.is_power_of_two() {
            return Err(Error::Corruption(
                "Huffman weights do not form complete tree",
            ));
        }
        let table_log = weight_sum.ilog2() as u8;
        if table_log == 0 || table_log > HUF_MAX_BITS {
            return Err(Error::Corruption("Huffman tableLog out of bounds"));
        }
        if max_w > table_log {
            return Err(Error::Corruption("Huffman weight exceeds tableLog"));
        }
        if rank_counts[1] == 0 {
            return Err(Error::Corruption(
                "invalid Huffman tree without max-depth symbol",
            ));
        }
        self.reset_from_ranks(weights, &rank_counts, table_log, max_w);
        Ok(())
    }

    fn reset_from_ranks(
        &mut self,
        weights: &[u8],
        rank_counts: &[u32; 13],
        table_log: u8,
        max_w: u8,
    ) {
        let scale = HUF_MAX_BITS - table_log;
        let mut rank_start = [0usize; 13];
        let mut sym_pos = [0usize; 13];
        let mut next_idx = 0usize;
        let mut total_syms = 0usize;
        for w in 1..=usize::from(table_log) {
            rank_start[w] = next_idx;
            sym_pos[w] = total_syms;
            next_idx += (rank_counts[w] as usize) << (w - 1 + usize::from(scale));
            total_syms += rank_counts[w] as usize;
        }

        self.table_log = table_log;
        self.min_bits = table_log + 1 - max_w;
        self.dual_ready = false;
        let full_size = 1usize << HUF_MAX_BITS;
        if self.entries.len() != full_size {
            self.entries.resize(full_size, 0);
        }
        self.syms.resize(total_syms, 0);
        let entries: &mut [u16; 2048] = self.entries.as_mut_slice().try_into().unwrap();
        let shift_base = usize::from(scale);
        let log_plus_1 = table_log + 1;
        for (sym, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let wu = usize::from(w);
            let span = 1usize << (wu - 1 + shift_base);
            let start = rank_start[wu];
            rank_start[wu] = start + span;
            let bits = log_plus_1 - w;
            let packed = (u16::from(bits) << 8) | u16::from(sym as u8);
            if span == 1 {
                entries[start] = packed;
            } else {
                for d in &mut entries[start..start + span] {
                    *d = packed;
                }
            }
            let si = sym_pos[wu];
            sym_pos[wu] = si + 1;
            self.syms[si] = ((span as u32) << 16) | u32::from(packed);
        }
    }

    /// Lazily builds the 11-bit 2-symbol decode table for large multi-stream blocks.
    pub(crate) fn prepare_dual(&mut self) {
        if self.dual_ready || self.entries.len() != (1usize << HUF_MAX_BITS) {
            return;
        }
        const DUAL_SIZE: usize = 1usize << 11;
        if self.dual.len() != DUAL_SIZE {
            self.dual.resize(DUAL_SIZE, 0);
        }
        let dual: &mut [u32; 2048] = self.dual.as_mut_slice().try_into().unwrap();
        let max_l1 = 11u32.saturating_sub(u32::from(self.min_bits));
        let mut tmpl = [0u32; 1024];
        let mut cur_l1 = 0u32;
        let mut idx1 = 0usize;
        for &p1 in &self.syms {
            let span1 = (p1 >> 16) as usize;
            let l1 = (p1 >> 8) & 0xFF;
            let s1 = p1 & 0xFF;
            if l1 > max_l1 {
                let one = s1 | (l1 << 16) | (1 << 30);
                for d in &mut dual[idx1..idx1 + span1] {
                    *d = one;
                }
            } else {
                if l1 != cur_l1 {
                    cur_l1 = l1;
                    let l1_rem = 11 - l1;
                    let mut end2 = span1;
                    for &p2 in self.syms.iter().rev() {
                        let l2 = (p2 >> 8) & 0xFF;
                        if l2 > l1_rem {
                            break;
                        }
                        let span2 = ((p2 >> 16) as usize) >> l1;
                        let s2 = p2 & 0xFF;
                        let two = (2 << 30) | (s2 << 8) | ((l1 + l2) << 16);
                        let start2 = end2 - span2;
                        for d in &mut tmpl[start2..end2] {
                            *d = two;
                        }
                        end2 = start2;
                    }
                    if end2 > 0 {
                        let one_t = (1 << 30) | (l1 << 16);
                        for d in &mut tmpl[..end2] {
                            *d = one_t;
                        }
                    }
                }
                for (d, &t) in dual[idx1..idx1 + span1].iter_mut().zip(&tmpl[..span1]) {
                    *d = t | s1;
                }
            }
            idx1 += span1;
        }
        self.dual_ready = true;
    }

    /// Constructs a canonical Zstandard Huffman decoding table from `weights`
    /// (including all weights `0..=last`).
    pub fn from_weights(weights: &[u8]) -> Result<Self, Error> {
        let mut table = Self::empty();
        table.reset_from_weights(weights)?;
        Ok(table)
    }

    /// Decodes a `Huffman_Tree_Description` from `src` in place using caller scratch,
    /// returning `bytes_consumed`.
    pub fn decode_description_into(
        &mut self,
        src: &[u8],
        fse_scratch: &mut FseTable,
        weights_scratch: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        if src.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        let header_byte = src[0];
        weights_scratch.clear();

        let consumed: usize = if header_byte < 128 {
            let fse_size = usize::from(header_byte);
            if fse_size < 2 || src.len() < 1 + fse_size {
                return Err(if src.len() < 1 + fse_size {
                    Error::UnexpectedEof
                } else {
                    Error::Corruption("Huffman FSE weight size < 2")
                });
            }
            let fse_slice = &src[1..=fse_size];
            let hdr_bytes = fse_scratch.decode_header_into(fse_slice, 12, 6)?;
            if hdr_bytes >= fse_slice.len() {
                return Err(Error::Corruption("empty FSE weight bitstream"));
            }
            decompress_2state(&fse_slice[hdr_bytes..], fse_scratch, 255, weights_scratch)?;
            1 + fse_size
        } else {
            let num_weights = usize::from(header_byte) - 127;
            let num_bytes = num_weights.div_ceil(2);
            if src.len() < 1 + num_bytes {
                return Err(Error::UnexpectedEof);
            }
            weights_scratch.resize(num_weights, 0);
            let pairs = num_weights >> 1;
            for p in 0..pairs {
                let b = src[1 + p];
                weights_scratch[p * 2] = b >> 4;
                weights_scratch[p * 2 + 1] = b & 0x0F;
            }
            if (num_weights & 1) != 0 {
                weights_scratch[num_weights - 1] = src[1 + pairs] >> 4;
            }
            1 + num_bytes
        };

        if weights_scratch.len() > 255 {
            return Err(Error::Corruption("invalid Huffman symbol count"));
        }
        let mut partial_sum: u32 = 0;
        let mut rank_counts = [0u32; 13];
        let mut max_w = 0u8;
        for &w in weights_scratch.iter() {
            if w > HUF_MAX_BITS {
                return Err(Error::Corruption("Huffman weight exceeds max 11"));
            }
            max_w = max_w.max(w);
            if w > 0 {
                partial_sum = partial_sum.saturating_add(1u32 << (w - 1));
            }
            rank_counts[usize::from(w)] += 1;
        }
        if partial_sum == 0 {
            return Err(Error::Corruption("all Huffman weights are zero"));
        }

        let table_log = (32 - partial_sum.leading_zeros()) as u8;
        if table_log > HUF_MAX_BITS {
            return Err(Error::Corruption("Huffman tableLog exceeds 11"));
        }
        let total_power = 1u32 << table_log;
        let leftover = total_power - partial_sum;
        if !leftover.is_power_of_two() {
            return Err(Error::Corruption(
                "incomplete Huffman weight sum (remaining not power of 2)",
            ));
        }
        let last_weight = (leftover.ilog2() as u8) + 1;
        if last_weight > table_log || (rank_counts[1] == 0 && last_weight != 1) {
            return Err(Error::Corruption(
                "invalid Huffman tree without max-depth symbol",
            ));
        }
        weights_scratch.push(last_weight);
        rank_counts[usize::from(last_weight)] += 1;
        max_w = max_w.max(last_weight);

        self.reset_from_ranks(weights_scratch, &rank_counts, table_log, max_w);
        Ok(consumed)
    }

    /// Decodes a `Huffman_Tree_Description` from `src`, returning `(table, bytes_consumed)`.
    pub fn decode_description(src: &[u8]) -> Result<(Self, usize), Error> {
        let mut table = Self::empty();
        let mut fse_scratch = FseTable::empty();
        let mut weights = Vec::with_capacity(256);
        let consumed = table.decode_description_into(src, &mut fse_scratch, &mut weights)?;
        Ok((table, consumed))
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_stream_fast(
        &self,
        reader: &mut BitReaderRev<'_>,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        let entries: &[u16; 2048] = self
            .entries
            .as_slice()
            .try_into()
            .map_err(|_| Error::Corruption("uninitialized Huffman table"))?;
        let dual_opt = if self.dual_ready {
            <&[u32; 2048]>::try_from(self.dual.as_slice()).ok()
        } else {
            None
        };
        decode_stream_fast_entries(entries, dual_opt, reader, dst)
    }

    /// Decompresses a single Huffman-coded stream directly into `dst`.
    pub fn decompress_1_stream_into(&self, src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        if dst.is_empty() {
            if src.is_empty() || (src.len() == 1 && src[0] == 1) {
                return Ok(());
            }
            return Err(Error::Corruption("non-empty Huffman stream for 0 literals"));
        }
        let mut reader = BitReaderRev::new(src)?;
        self.decode_1_stream_at(tiff_simd::SimdLevel::detect(), &mut reader, dst)
    }

    pub(crate) fn decode_1_stream_at(
        &self,
        level: tiff_simd::SimdLevel,
        reader: &mut BitReaderRev<'_>,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        crate::dispatch_v3!(level, (self, reader, dst), |(me, r, d)| {
            me.decode_stream_fast(r, d)
        })
    }

    /// Decompresses a single Huffman-coded stream into `out[..expected_len]`.
    pub fn decompress_1_stream(
        &self,
        src: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let base = out.len();
        out.resize(base + expected_len, 0);
        self.decompress_1_stream_into(src, &mut out[base..])
    }

    /// Decompresses a 4-stream Huffman payload (6-byte jump table + 4 streams) directly into `dst`.
    pub fn decompress_4_stream_into(&self, src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        let expected_len = dst.len();
        self.decompress_4_stream_impl_at(tiff_simd::SimdLevel::detect(), src, expected_len, dst)
    }

    pub(crate) fn decompress_4_stream_impl_at(
        &self,
        level: tiff_simd::SimdLevel,
        src: &[u8],
        expected_len: usize,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        if src.len() < 6 {
            return Err(Error::UnexpectedEof);
        }
        if expected_len > dst.len() {
            return Err(Error::DstTooSmall {
                needed: expected_len,
                available: dst.len(),
            });
        }
        let s1 = usize::from(u16::from_le_bytes([src[0], src[1]]));
        let s2 = usize::from(u16::from_le_bytes([src[2], src[3]]));
        let s3 = usize::from(u16::from_le_bytes([src[4], src[5]]));
        let body = &src[6..];
        let s12 = s1 + s2;
        let s123 = s12 + s3;
        if s123 > body.len() {
            return Err(Error::Corruption(
                "Huffman 4-stream jump table exceeds payload",
            ));
        }
        let seg_012 = expected_len.div_ceil(4);
        let Some(seg_3) = expected_len.checked_sub(seg_012 * 3) else {
            return Err(Error::Corruption(
                "invalid regenerated size for 4-stream Huffman",
            ));
        };

        if expected_len == 0 {
            self.decompress_1_stream_into(&body[..s1], &mut [])?;
            self.decompress_1_stream_into(&body[s1..s12], &mut [])?;
            self.decompress_1_stream_into(&body[s12..s123], &mut [])?;
            return self.decompress_1_stream_into(&body[s123..], &mut []);
        }

        let r0 = BitReaderRev::new(&body[..s1])?;
        let r1 = BitReaderRev::new(&body[s1..s12])?;
        let r2 = BitReaderRev::new(&body[s12..s123])?;
        let r3 = BitReaderRev::new(&body[s123..])?;

        let entries: &[u16; 2048] = self
            .entries
            .as_slice()
            .try_into()
            .map_err(|_| Error::Corruption("uninitialized Huffman table"))?;
        let dual_opt = if self.dual_ready {
            <&[u32; 2048]>::try_from(self.dual.as_slice()).ok()
        } else {
            None
        };

        if expected_len <= 131_072
            && r0.ptr() >= 8
            && r1.ptr() >= 8
            && r2.ptr() >= 8
            && r3.ptr() >= 8
        {
            let starts = [0usize, s1, s12, s123];
            if seg_3 >= 10
                && let Some(dual) = dual_opt
                && let Some((buf_arr, _)) = dst.split_first_chunk_mut::<131_074>()
            {
                return tiff_simd::dispatch_fast_ctx_with_level(
                    level,
                    (
                        level,
                        body,
                        starts,
                        seg_012,
                        expected_len,
                        entries,
                        dual,
                        [r0, r1, r2, r3],
                        buf_arr,
                    ),
                    |(level, body, starts, seg_012, expected_len, entries, dual, rs, buf_arr)| {
                        decode_4x2_and_tail_core(
                            level,
                            body,
                            starts,
                            seg_012,
                            expected_len,
                            entries,
                            dual,
                            rs,
                            buf_arr,
                        )
                    },
                    |(level, body, starts, seg_012, expected_len, entries, dual, rs, buf_arr)| {
                        decode_4x2_and_tail_scalar(
                            level,
                            body,
                            starts,
                            seg_012,
                            expected_len,
                            entries,
                            dual,
                            rs,
                            buf_arr,
                        )
                    },
                );
            } else if seg_3 >= 4 {
                return tiff_simd::dispatch_fast_ctx_with_level(
                    level,
                    (
                        level,
                        body,
                        starts,
                        seg_012,
                        entries,
                        [r0, r1, r2, r3],
                        &mut dst[..expected_len],
                    ),
                    |(level, body, starts, seg_012, entries, rs, dst)| {
                        decode_4x1_and_tail_core(level, body, starts, seg_012, entries, rs, dst)
                    },
                    |(level, body, starts, seg_012, entries, rs, dst)| {
                        decode_4x1_and_tail_scalar(level, body, starts, seg_012, entries, rs, dst)
                    },
                );
            }
        }

        tiff_simd::dispatch_fast_ctx_with_level(
            level,
            (seg_012, entries, [r0, r1, r2, r3], &mut dst[..expected_len]),
            |(seg_012, entries, rs, dst)| decode_4_short_core(seg_012, entries, rs, dst),
            |(seg_012, entries, rs, dst)| decode_4_short_scalar(seg_012, entries, rs, dst),
        )
    }

    /// Decompresses a 4-stream Huffman payload into `buf[..expected_len]`.
    pub(crate) fn decompress_4_stream_padded(
        &self,
        src: &[u8],
        expected_len: usize,
        buf: &mut [u8],
    ) -> Result<(), Error> {
        self.decompress_4_stream_impl_at(tiff_simd::SimdLevel::detect(), src, expected_len, buf)
    }

    /// Decompresses a 4-stream Huffman payload (6-byte jump table + 4 streams) into `out`.
    pub fn decompress_4_stream(
        &self,
        src: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let base = out.len();
        out.resize(base + expected_len, 0);
        self.decompress_4_stream_into(src, &mut out[base..])
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4_tails_slice(
    level: tiff_simd::SimdLevel,
    entries: &[u16; 2048],
    dual_opt: Option<&[u32; 2048]>,
    readers: &mut [BitReaderRev<'_>; 4],
    ops: [usize; 4],
    seg_012: usize,
    dst: &mut [u8],
) -> Result<(), Error> {
    crate::dispatch_v3!(
        level,
        (entries, dual_opt, readers, ops, seg_012, dst),
        |(entries, dual_opt, readers, ops, seg_012, dst)| {
            let end0 = seg_012;
            let end1 = seg_012 * 2;
            let end2 = seg_012 * 3;
            let (d0, rem) = dst.split_at_mut(seg_012);
            let (d1, rem) = rem.split_at_mut(seg_012);
            let (d2, d3) = rem.split_at_mut(seg_012);
            let dsts = [
                &mut d0[ops[0]..],
                &mut d1[ops[1] - end0..],
                &mut d2[ops[2] - end1..],
                &mut d3[ops[3] - end2..],
            ];
            for (r, d) in readers.iter_mut().zip(dsts.into_iter()) {
                decode_stream_fast_entries(entries, dual_opt, r, d)?;
            }
            Ok(())
        }
    )
}

#[cold]
#[inline(never)]
fn decode_4_short_scalar(
    seg_012: usize,
    entries: &[u16; 2048],
    readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    decode_4_short_core(seg_012, entries, readers, dst)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_4_short_core(
    seg_012: usize,
    entries: &[u16; 2048],
    mut readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    let (d0, rem) = dst.split_at_mut(seg_012);
    let (d1, rem) = rem.split_at_mut(seg_012);
    let (d2, d3) = rem.split_at_mut(seg_012);
    for (r, d) in readers
        .iter_mut()
        .zip([d0, d1, d2, d3].into_iter())
    {
        decode_stream_fast_entries(entries, None, r, d)?;
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x2_and_tail_scalar(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    expected_len: usize,
    entries: &[u16; 2048],
    dual: &[u32; 2048],
    readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8; 131_074],
) -> Result<(), Error> {
    decode_4x2_and_tail_core(
        level,
        body,
        starts,
        seg_012,
        expected_len,
        entries,
        dual,
        readers,
        dst,
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_and_tail_core(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    expected_len: usize,
    entries: &[u16; 2048],
    dual: &[u32; 2048],
    mut readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8; 131_074],
) -> Result<(), Error> {
    let end0 = seg_012;
    let end1 = seg_012 * 2;
    let end2 = seg_012 * 3;
    let mut ops = [0usize, end0, end1, end2];
    let (c0, bc0, p0, _) = readers[0].raw_parts();
    let (c1, bc1, p1, _) = readers[1].raw_parts();
    let (c2, bc2, p2, _) = readers[2].raw_parts();
    let (c3, bc3, p3, _) = readers[3].raw_parts();
    let mut cs = [c0, c1, c2, c3];
    let mut bcs = [bc0, bc1, bc2, bc3];
    let mut poss = [p0, starts[1] + p1, starts[2] + p2, starts[3] + p3];
    decode_4x2_buf_inner(
        body,
        starts,
        &mut poss,
        dst,
        &mut ops,
        [end0, end1, end2, expected_len],
        dual,
        &mut cs,
        &mut bcs,
    );
    readers[0].set_raw_parts(cs[0], bcs[0], poss[0]);
    readers[1].set_raw_parts(cs[1], bcs[1], poss[1] - starts[1]);
    readers[2].set_raw_parts(cs[2], bcs[2], poss[2] - starts[2]);
    readers[3].set_raw_parts(cs[3], bcs[3], poss[3] - starts[3]);
    decode_4_tails_slice(
        level,
        entries,
        Some(dual),
        &mut readers,
        ops,
        seg_012,
        &mut dst[..expected_len],
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x1_and_tail_scalar(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    entries: &[u16; 2048],
    readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    decode_4x1_and_tail_core(level, body, starts, seg_012, entries, readers, dst)
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_and_tail_core(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    entries: &[u16; 2048],
    mut readers: [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    let expected_len = dst.len();
    let end0 = seg_012;
    let end1 = seg_012 * 2;
    let end2 = seg_012 * 3;
    let mut ops = [0usize, end0, end1, end2];
    let (c0, bc0, p0, _) = readers[0].raw_parts();
    let (c1, bc1, p1, _) = readers[1].raw_parts();
    let (c2, bc2, p2, _) = readers[2].raw_parts();
    let (c3, bc3, p3, _) = readers[3].raw_parts();
    let mut cs = [c0, c1, c2, c3];
    let mut bcs = [bc0, bc1, bc2, bc3];
    let mut poss = [
        p0,
        starts[1] + p1,
        starts[2] + p2,
        starts[3] + p3,
    ];
    decode_4x1_buf_inner(
        body,
        starts,
        &mut poss,
        dst,
        &mut ops,
        [end0, end1, end2, expected_len],
        entries,
        &mut cs,
        &mut bcs,
    );
    readers[0].set_raw_parts(cs[0], bcs[0], poss[0]);
    readers[1].set_raw_parts(cs[1], bcs[1], poss[1] - starts[1]);
    readers[2].set_raw_parts(cs[2], bcs[2], poss[2] - starts[2]);
    readers[3].set_raw_parts(cs[3], bcs[3], poss[3] - starts[3]);
    decode_4_tails_slice(level, entries, None, &mut readers, ops, seg_012, dst)
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_iters(
    body: &[u8],
    states: &mut [u64; 4],
    buf: &mut [u8; 131_074],
    dual: &[u32; 2048],
    iters: usize,
) {
    if body.len() < 8 {
        return;
    }
    let [mut s0, mut s1, mut s2, mut s3] = *states;

    macro_rules! refill {
        ($s:ident) => {{
            let adv_b = (($s >> 3) as u32) & 7;
            $s = ($s & !0x3FF8u64).wrapping_sub(u64::from(adv_b) << 32);
            let off = ($s >> 32) as usize;
            let bytes8: [u8; 8] = body
                .get(off..off + 8)
                .and_then(|s| s.try_into().ok())
                .unwrap_or([0; 8]);
            u64::from_le_bytes(bytes8).wrapping_shl($s as u32)
        }};
    }
    macro_rules! dual_step {
        ($s:ident, $c:ident) => {{
            let e = dual[($c >> 53) as usize];
            let k = (($s >> 14) & 0x1_FFFF) as usize;
            buf[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            let adv = u64::from(e >> 16);
            $s += adv;
            $c = $c.wrapping_shl(adv as u32);
        }};
    }
    macro_rules! dual_last {
        ($s:ident, $c:ident) => {{
            let e = dual[($c >> 53) as usize];
            let k = (($s >> 14) & 0x1_FFFF) as usize;
            buf[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $s += u64::from(e >> 16);
        }};
    }

    for _ in 0..iters {
        let mut c0 = refill!(s0);
        let mut c1 = refill!(s1);
        let mut c2 = refill!(s2);
        let mut c3 = refill!(s3);
        dual_step!(s0, c0);
        dual_step!(s1, c1);
        dual_step!(s2, c2);
        dual_step!(s3, c3);
        dual_step!(s0, c0);
        dual_step!(s1, c1);
        dual_step!(s2, c2);
        dual_step!(s3, c3);
        dual_step!(s0, c0);
        dual_step!(s1, c1);
        dual_step!(s2, c2);
        dual_step!(s3, c3);
        dual_step!(s0, c0);
        dual_step!(s1, c1);
        dual_step!(s2, c2);
        dual_step!(s3, c3);
        dual_last!(s0, c0);
        dual_last!(s1, c1);
        dual_last!(s2, c2);
        dual_last!(s3, c3);
    }
    *states = [s0, s1, s2, s3];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_buf_inner(
    body: &[u8],
    starts: [usize; 4],
    poss: &mut [usize; 4],
    buf: &mut [u8; 131_074],
    ops: &mut [usize; 4],
    ends: [usize; 4],
    dual: &[u32; 2048],
    cs: &mut [u64; 4],
    bcs: &mut [u32; 4],
) {
    let [s0, s1, s2, s3] = starts;
    let [p0, p1, p2, p3] = *poss;
    let [end0, end1, end2, end3] = ends;
    if body.len() < 8
        || p0 + 8 > body.len()
        || p1 + 8 > body.len()
        || p2 + 8 > body.len()
        || p3 + 8 > body.len()
        || p0 < s0
        || p1 < s1
        || p2 < s2
        || p3 < s3
        || end3 > 131_072
    {
        return;
    }
    let bmax = p0.max(p1).max(p2).max(p3) + 8;
    let Some(body_trim) = body.get(..bmax) else {
        return;
    };
    if body_trim.len() < 8 || body_trim.len() > 262_152 {
        return;
    }
    let mut states = [
        ((p0 as u64) << 32) | ((ops[0] as u64) << 14) | u64::from(bcs[0] & 63),
        ((p1 as u64) << 32) | ((ops[1] as u64) << 14) | u64::from(bcs[1] & 63),
        ((p2 as u64) << 32) | ((ops[2] as u64) << 14) | u64::from(bcs[2] & 63),
        ((p3 as u64) << 32) | ((ops[3] as u64) << 14) | u64::from(bcs[3] & 63),
    ];

    loop {
        let op0 = ((states[0] >> 14) & 0x3_FFFF) as usize;
        let op1 = ((states[1] >> 14) & 0x3_FFFF) as usize;
        let op2 = ((states[2] >> 14) & 0x3_FFFF) as usize;
        let op3 = ((states[3] >> 14) & 0x3_FFFF) as usize;
        if op0 > end0 || op1 > end1 || op2 > end2 || op3 > end3 {
            break;
        }
        let min_out = (end0 - op0).min(end1 - op1).min(end2 - op2).min(end3 - op3);
        let q0 = (states[0] >> 32) as usize;
        let q1 = (states[1] >> 32) as usize;
        let q2 = (states[2] >> 32) as usize;
        let q3 = (states[3] >> 32) as usize;
        if q0 < s0 || q1 < s1 || q2 < s2 || q3 < s3 {
            break;
        }
        let min_in = (q0 - s0).min(q1 - s1).min(q2 - s2).min(q3 - s3);
        if min_out < 10 || min_in < 8 {
            break;
        }
        let iters = (min_out / 10).min((min_in - 1) / 7);
        if iters == 0 {
            break;
        }
        decode_4x2_iters(body_trim, &mut states, buf, dual, iters);
    }

    let p0_out = (states[0] >> 32) as usize;
    let p1_out = (states[1] >> 32) as usize;
    let p2_out = (states[2] >> 32) as usize;
    let p3_out = (states[3] >> 32) as usize;
    *poss = [p0_out, p1_out, p2_out, p3_out];
    *ops = [
        ((states[0] >> 14) & 0x3_FFFF) as usize,
        ((states[1] >> 14) & 0x3_FFFF) as usize,
        ((states[2] >> 14) & 0x3_FFFF) as usize,
        ((states[3] >> 14) & 0x3_FFFF) as usize,
    ];
    *cs = [
        body_trim
            .get(p0_out..p0_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p1_out..p1_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p2_out..p2_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p3_out..p3_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
    ];
    *bcs = [
        (states[0] as u32) & 63,
        (states[1] as u32) & 63,
        (states[2] as u32) & 63,
        (states[3] as u32) & 63,
    ];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_iters(
    body: &[u8],
    states: &mut [u64; 4],
    dst: &mut [u8],
    entries: &[u16; 2048],
    iters: usize,
) {
    if body.len() < 8 || dst.len() < 4 || dst.len() > 131_072 {
        return;
    }
    let [mut s0, mut s1, mut s2, mut s3] = *states;

    macro_rules! refill1 {
        ($s:ident) => {{
            $s = $s.wrapping_sub(($s & 0x38) << 29) & !0x3FF8u64;
            let off = (($s >> 32) as usize).min(body.len() - 8);
            u64::from_le_bytes(body[off..off + 8].try_into().unwrap()).wrapping_shl($s as u32)
        }};
    }
    macro_rules! step1_4 {
        ($s:ident, $c:ident) => {{
            let e0 = entries[($c >> 53) as usize];
            let m0 = u64::from(e0 >> 8);
            $s += m0;
            $c = $c.wrapping_shl(m0 as u32);
            let mut w = u32::from(e0 as u8);

            let e1 = entries[($c >> 53) as usize];
            let m1 = u64::from(e1 >> 8);
            $s += m1;
            $c = $c.wrapping_shl(m1 as u32);
            w |= u32::from(e1 as u8) << 8;

            let e2 = entries[($c >> 53) as usize];
            let m2 = u64::from(e2 >> 8);
            $s += m2;
            $c = $c.wrapping_shl(m2 as u32);
            w |= u32::from(e2 as u8) << 16;

            let e3 = entries[($c >> 53) as usize];
            $s += u64::from(e3 >> 8);
            w |= u32::from(e3 as u8) << 24;

            let k = ((($s >> 14) & 0x3_FFFF) as usize).min(dst.len() - 4);
            dst[k..k + 4].copy_from_slice(&w.to_le_bytes());
            $s += 4 << 14;
        }};
    }

    for _ in 0..iters {
        let mut c0 = refill1!(s0);
        let mut c1 = refill1!(s1);
        step1_4!(s0, c0);
        step1_4!(s1, c1);

        let mut c2 = refill1!(s2);
        let mut c3 = refill1!(s3);
        step1_4!(s2, c2);
        step1_4!(s3, c3);
    }
    *states = [s0, s1, s2, s3];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_buf_inner(
    body: &[u8],
    starts: [usize; 4],
    poss: &mut [usize; 4],
    dst: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
    entries: &[u16; 2048],
    cs: &mut [u64; 4],
    bcs: &mut [u32; 4],
) {
    let [s0, s1, s2, s3] = starts;
    let [p0, p1, p2, p3] = *poss;
    let [end0, end1, end2, end3] = ends;
    if body.len() < 8
        || p0 + 8 > body.len()
        || p1 + 8 > body.len()
        || p2 + 8 > body.len()
        || p3 + 8 > body.len()
        || p0 < s0
        || p1 < s1
        || p2 < s2
        || p3 < s3
        || end3 > dst.len()
        || end3 > 131_072
    {
        return;
    }
    let bmax = p0.max(p1).max(p2).max(p3) + 8;
    let Some(body_trim) = body.get(..bmax) else {
        return;
    };
    if body_trim.len() < 8 || body_trim.len() > 262_152 {
        return;
    }
    let dst = &mut dst[..end3];
    let mut states = [
        ((p0 as u64) << 32) | ((ops[0] as u64) << 14) | u64::from(bcs[0] & 63),
        ((p1 as u64) << 32) | ((ops[1] as u64) << 14) | u64::from(bcs[1] & 63),
        ((p2 as u64) << 32) | ((ops[2] as u64) << 14) | u64::from(bcs[2] & 63),
        ((p3 as u64) << 32) | ((ops[3] as u64) << 14) | u64::from(bcs[3] & 63),
    ];

    loop {
        let op0 = ((states[0] >> 14) & 0x3_FFFF) as usize;
        let op1 = ((states[1] >> 14) & 0x3_FFFF) as usize;
        let op2 = ((states[2] >> 14) & 0x3_FFFF) as usize;
        let op3 = ((states[3] >> 14) & 0x3_FFFF) as usize;
        if op0 > end0 || op1 > end1 || op2 > end2 || op3 > end3 {
            break;
        }
        let min_out = (end0 - op0).min(end1 - op1).min(end2 - op2).min(end3 - op3);
        let q0 = (states[0] >> 32) as usize;
        let q1 = (states[1] >> 32) as usize;
        let q2 = (states[2] >> 32) as usize;
        let q3 = (states[3] >> 32) as usize;
        if q0 < s0 || q1 < s1 || q2 < s2 || q3 < s3 {
            break;
        }
        let min_in = (q0 - s0).min(q1 - s1).min(q2 - s2).min(q3 - s3);
        if min_out < 4 || min_in < 8 {
            break;
        }
        let iters = (min_out >> 2).min((min_in - 2) / 6);
        if iters == 0 {
            break;
        }
        decode_4x1_iters(body_trim, &mut states, dst, entries, iters);
    }

    let p0_out = (states[0] >> 32) as usize;
    let p1_out = (states[1] >> 32) as usize;
    let p2_out = (states[2] >> 32) as usize;
    let p3_out = (states[3] >> 32) as usize;
    *poss = [p0_out, p1_out, p2_out, p3_out];
    *ops = [
        ((states[0] >> 14) & 0x3_FFFF) as usize,
        ((states[1] >> 14) & 0x3_FFFF) as usize,
        ((states[2] >> 14) & 0x3_FFFF) as usize,
        ((states[3] >> 14) & 0x3_FFFF) as usize,
    ];
    *cs = [
        body_trim
            .get(p0_out..p0_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p1_out..p1_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p2_out..p2_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
        body_trim
            .get(p3_out..p3_out + 8)
            .and_then(|s| s.try_into().ok())
            .map(u64::from_le_bytes)
            .unwrap_or(0),
    ];
    *bcs = [
        (states[0] as u32) & 63,
        (states[1] as u32) & 63,
        (states[2] as u32) & 63,
        (states[3] as u32) & 63,
    ];
}

/// Huffman compression table assigning canonical prefix codes to byte symbols.
#[derive(Debug, Clone)]
pub struct HuffmanCTable {
    table_log: u8,
    num_weights: usize,
    weights: [u8; 256],
    nb_bits: [u8; 256],
    packed: [u32; 256],
}

impl HuffmanCTable {
    /// Builds a length-limited (`<= HUF_MAX_BITS`) canonical Huffman compression table from
    /// observed symbol counts using an O(N log N) two-queue builder with zero heap allocations.
    /// Returns `None` if fewer than 2 distinct byte symbols occur.
    #[must_use]
    pub fn from_counts(counts: &[u32; 256]) -> Option<Self> {
        let mut active = [(0u32, 0u8); 256];
        let mut num_active = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                active[num_active] = (c, s as u8);
                num_active += 1;
            }
        }
        if num_active <= 1 {
            return None;
        }

        active[..num_active].sort_unstable_by_key(|&(freq, sym)| (freq, sym));

        let mut parent = [0u16; 512];
        let mut int_freq = [0u64; 256];
        let mut leaf_head = 0usize;
        let mut int_head = 0usize;

        let total_nodes = 2 * num_active - 1;
        for (int_tail, next_int) in (0..(num_active - 1)).enumerate() {
            let mut pick = [0usize; 2];
            let mut sum_freq = 0u64;
            for slot in &mut pick {
                let take_leaf = if leaf_head < num_active && int_head < int_tail {
                    u64::from(active[leaf_head].0) <= int_freq[int_head]
                } else {
                    leaf_head < num_active
                };
                if take_leaf {
                    sum_freq += u64::from(active[leaf_head].0);
                    *slot = leaf_head;
                    leaf_head += 1;
                } else {
                    sum_freq += int_freq[int_head];
                    *slot = num_active + int_head;
                    int_head += 1;
                }
            }
            let node_idx = num_active + next_int;
            parent[pick[0]] = node_idx as u16;
            parent[pick[1]] = node_idx as u16;
            int_freq[int_tail] = sum_freq;
        }

        let mut depth = [0u8; 512];
        for idx in (0..total_nodes - 1).rev() {
            depth[idx] = depth[usize::from(parent[idx])] + 1;
        }

        let mut lengths = [0u8; 256];
        let mut max_len = 0u8;
        for i in 0..num_active {
            let d = depth[i].max(1);
            lengths[usize::from(active[i].1)] = d;
            max_len = max_len.max(d);
        }

        if max_len > HUF_MAX_BITS {
            for l in &mut lengths {
                if *l > HUF_MAX_BITS {
                    *l = HUF_MAX_BITS;
                }
            }
            let target = 1u32 << HUF_MAX_BITS;
            let mut kraft: u32 = lengths
                .iter()
                .filter(|&&l| l > 0)
                .map(|&l| 1u32 << (HUF_MAX_BITS - l))
                .sum();

            while kraft > target {
                for &(_, sym) in &active[..num_active] {
                    let l = lengths[usize::from(sym)];
                    if l > 0 && l < HUF_MAX_BITS {
                        lengths[usize::from(sym)] = l + 1;
                        kraft -= 1u32 << (HUF_MAX_BITS - l - 1);
                        if kraft <= target {
                            break;
                        }
                    }
                }
            }
            while kraft < target {
                let deficit = target - kraft;
                for &(_, sym) in active[..num_active].iter().rev() {
                    let l = lengths[usize::from(sym)];
                    if l > 1 {
                        let cost = 1u32 << (HUF_MAX_BITS - l);
                        if cost <= deficit {
                            lengths[usize::from(sym)] = l - 1;
                            kraft += cost;
                            break;
                        }
                    }
                }
            }
            max_len = HUF_MAX_BITS;
        }

        let table_log = max_len;
        let mut last_nz = 0usize;
        for (i, &l) in lengths.iter().enumerate() {
            if l > 0 {
                last_nz = i;
            }
        }
        let num_weights = last_nz + 1;
        let mut weights = [0u8; 256];
        let mut rank_counts = [0u32; 13];
        for (i, &l) in lengths[..num_weights].iter().enumerate() {
            if l > 0 {
                let w = table_log + 1 - l;
                weights[i] = w;
                rank_counts[usize::from(w)] += 1;
            }
        }

        let mut rank_start = [0u32; 13];
        let mut acc = 0u32;
        for w in 1..=usize::from(table_log) {
            rank_start[w] = acc;
            acc += rank_counts[w] << (w - 1);
        }

        let mut packed = [0u32; 256];
        for (sym, &w) in weights[..num_weights].iter().enumerate() {
            if w == 0 {
                continue;
            }
            let wu = usize::from(w);
            let bits = table_log + 1 - w;
            let base = rank_start[wu];
            rank_start[wu] += 1 << (wu - 1);
            let code = base >> (wu - 1);
            packed[sym] = code | (u32::from(bits) << 16);
            lengths[sym] = bits;
        }

        Some(Self {
            table_log,
            num_weights,
            weights,
            nb_bits: lengths,
            packed,
        })
    }

    /// Estimates the compressed payload size in bytes for `counts` using this existing table
    /// (for evaluating `Treeless` literal reuse), or returns `None` if any symbol is missing.
    #[must_use]
    pub fn estimate_compressed_bytes(&self, counts: &[u32; 256]) -> Option<usize> {
        let mut bits = 0usize;
        for (sym, &c) in counts.iter().enumerate() {
            if c > 0 {
                let nb = self.nb_bits[sym];
                if nb == 0 {
                    return None;
                }
                bits += (c as usize) * usize::from(nb);
            }
        }
        Some(bits.div_ceil(8) + 8)
    }

    /// Writes the compact `Huffman_Tree_Description` header using caller scratch buffers.
    pub fn write_description_with_scratch(
        &self,
        out: &mut Vec<u8>,
        fse_buf: &mut Vec<u8>,
        ctable: &mut FseCTable,
    ) -> bool {
        let num_encode = self.num_weights - 1;
        let encoded_weights = &self.weights[..num_encode];

        let mut use_fse = false;
        fse_buf.clear();
        if encoded_weights.len() >= 2 {
            let mut wcounts = [0u32; 13];
            for &w in encoded_weights {
                wcounts[usize::from(w)] += 1;
            }
            let mut norm = [0i16; 13];
            if normalize_counts_into(&wcounts, 5, &mut norm)
                && ctable.reset_from_normalized(&norm, 5).is_ok()
            {
                write_ncount_header(&norm, 5, fse_buf);
                if compress_2state(encoded_weights, ctable, fse_buf).is_ok() && fse_buf.len() < 128
                {
                    use_fse = true;
                }
            }
        }

        let raw_len = if num_encode <= 128 {
            Some(1 + num_encode.div_ceil(2))
        } else {
            None
        };

        match (use_fse, raw_len) {
            (true, Some(rlen)) if 1 + fse_buf.len() < rlen => {
                out.push(fse_buf.len() as u8);
                out.extend_from_slice(fse_buf);
                true
            }
            (true, None) => {
                out.push(fse_buf.len() as u8);
                out.extend_from_slice(fse_buf);
                true
            }
            (_, Some(_)) => {
                out.push((127 + num_encode) as u8);
                let mut i = 0usize;
                while i < num_encode {
                    let hi = encoded_weights[i];
                    let lo = if i + 1 < num_encode {
                        encoded_weights[i + 1]
                    } else {
                        0
                    };
                    out.push((hi << 4) | lo);
                    i += 2;
                }
                true
            }
            (false, None) => false,
        }
    }

    /// Writes the compact `Huffman_Tree_Description` header (choosing between FSE-compressed
    /// weights and 4-bit raw weights). Returns `false` if neither fits RFC 8878 bounds.
    pub fn write_description(&self, out: &mut Vec<u8>) -> bool {
        let mut fse_buf = Vec::new();
        let mut ctable = FseCTable::empty();
        self.write_description_with_scratch(out, &mut fse_buf, &mut ctable)
    }

    #[inline]
    pub(crate) fn compress_1_stream_with_buf(
        &self,
        src: &[u8],
        out: &mut Vec<u8>,
        local: &mut [u8; 2056],
    ) {
        if src.is_empty() {
            out.push(1);
            return;
        }
        out.reserve(src.len() + 16);
        let mut wp = 0usize;
        let mut bit_buf = 0u64;
        let mut bit_count = 0u32;
        let mut idx = src.len();

        while idx >= 4 {
            let end = idx;
            let nchunks = (idx >> 2).min(360);
            let nbytes = nchunks << 2;
            idx -= nbytes;
            for chunk_bytes in src[idx..end].rchunks_exact(4) {
                let chunk = u32::from_le_bytes(chunk_bytes.try_into().unwrap());
                let p0 = self.packed[((chunk >> 24) & 0xFF) as usize];
                let p1 = self.packed[((chunk >> 16) & 0xFF) as usize];
                let p2 = self.packed[((chunk >> 8) & 0xFF) as usize];
                let p3 = self.packed[(chunk & 0xFF) as usize];
                let n0 = p0 >> 16;
                let n1 = p1 >> 16;
                let n2 = p2 >> 16;
                let n3 = p3 >> 16;
                let n01 = n0 + n1;
                let n23 = n2 + n3;
                let c0123 = u64::from(p0 & 0xFFFF)
                    | (u64::from(p1 & 0xFFFF) << n0)
                    | (u64::from(p2 & 0xFFFF) << n01)
                    | (u64::from(p3 & 0xFFFF) << (n01 + n2));
                bit_buf |= c0123 << bit_count;
                bit_count += n01 + n23;
                let wi = wp.min(2048);
                local[wi..wi + 8].copy_from_slice(&bit_buf.to_le_bytes());
                let nb = bit_count >> 3;
                wp += nb as usize;
                bit_buf >>= bit_count & !7;
                bit_count &= 7;
            }
            if wp > 0 {
                out.extend_from_slice(&local[..wp.min(2048)]);
                wp = 0;
            }
        }

        while idx > 0 {
            idx -= 1;
            let p = self.packed[usize::from(src[idx])];
            let nb = p >> 16;
            bit_buf |= u64::from(p & 0xFFFF) << bit_count;
            bit_count += nb;
            let wi = wp.min(2048);
            local[wi..wi + 8].copy_from_slice(&bit_buf.to_le_bytes());
            let nbytes = bit_count >> 3;
            wp += nbytes as usize;
            bit_buf >>= bit_count & !7;
            bit_count &= 7;
        }

        bit_buf |= 1u64 << bit_count;
        bit_count += 1;
        while bit_count > 0 {
            local[wp.min(2055)] = (bit_buf & 0xFF) as u8;
            wp += 1;
            bit_buf >>= 8;
            bit_count = bit_count.saturating_sub(8);
        }
        out.extend_from_slice(&local[..wp.min(2056)]);
    }

    /// Encodes `src` as a single backward Huffman bitstream directly into `out`.
    pub fn compress_1_stream(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut local = [0u8; 2056];
        self.compress_1_stream_with_buf(src, out, &mut local);
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn compress_2_streams_pair(
        &self,
        a: &[u8],
        b: &[u8],
        out_a: &mut [u8],
        out_b: &mut [u8],
    ) -> (usize, usize) {
        let mut wpa = 0usize;
        let mut wpb = 0usize;
        let mut bba = 0u64;
        let mut bca = 0u32;
        let mut bbb = 0u64;
        let mut bcb = 0u32;
        let mut ia = a.len();
        let mut ib = b.len();
        let lim_a = out_a.len().saturating_sub(8);
        let lim_b = out_b.len().saturating_sub(8);

        let pairs = ia.min(ib) >> 2;
        if pairs > 0 {
            let nbytes = pairs << 2;
            ia -= nbytes;
            ib -= nbytes;
            let sa = &a[ia..ia + nbytes];
            let sb = &b[ib..ib + nbytes];
            for (ca, cb) in sa.rchunks_exact(4).zip(sb.rchunks_exact(4)) {
                let va = u32::from_le_bytes(ca.try_into().unwrap());
                let vb = u32::from_le_bytes(cb.try_into().unwrap());
                let pa0 = self.packed[((va >> 24) & 0xFF) as usize];
                let pa1 = self.packed[((va >> 16) & 0xFF) as usize];
                let pa2 = self.packed[((va >> 8) & 0xFF) as usize];
                let pa3 = self.packed[(va & 0xFF) as usize];
                let pb0 = self.packed[((vb >> 24) & 0xFF) as usize];
                let pb1 = self.packed[((vb >> 16) & 0xFF) as usize];
                let pb2 = self.packed[((vb >> 8) & 0xFF) as usize];
                let pb3 = self.packed[(vb & 0xFF) as usize];

                let na0 = pa0 >> 16;
                let na1 = pa1 >> 16;
                let na2 = pa2 >> 16;
                let na3 = pa3 >> 16;
                let na01 = na0 + na1;
                let nb0 = pb0 >> 16;
                let nb1 = pb1 >> 16;
                let nb2 = pb2 >> 16;
                let nb3 = pb3 >> 16;
                let nb01 = nb0 + nb1;

                let ca0123 = u64::from(pa0 & 0xFFFF)
                    | (u64::from(pa1 & 0xFFFF) << na0)
                    | (u64::from(pa2 & 0xFFFF) << na01)
                    | (u64::from(pa3 & 0xFFFF) << (na01 + na2));
                let cb0123 = u64::from(pb0 & 0xFFFF)
                    | (u64::from(pb1 & 0xFFFF) << nb0)
                    | (u64::from(pb2 & 0xFFFF) << nb01)
                    | (u64::from(pb3 & 0xFFFF) << (nb01 + nb2));

                bba |= ca0123 << bca;
                bbb |= cb0123 << bcb;
                bca += na01 + na2 + na3;
                bcb += nb01 + nb2 + nb3;
                let wia = wpa.min(lim_a);
                let wib = wpb.min(lim_b);
                out_a[wia..wia + 8].copy_from_slice(&bba.to_le_bytes());
                out_b[wib..wib + 8].copy_from_slice(&bbb.to_le_bytes());
                wpa += (bca >> 3) as usize;
                wpb += (bcb >> 3) as usize;
                bba >>= bca & !7;
                bbb >>= bcb & !7;
                bca &= 7;
                bcb &= 7;
            }
        }

        let finish_stream =
            |src: &[u8], mut idx: usize, mut wp: usize, mut bb: u64, mut bc: u32, dst: &mut [u8], lim: usize| -> usize {
                while idx >= 4 {
                    idx -= 4;
                    let chunk = u32::from_le_bytes(src[idx..idx + 4].try_into().unwrap());
                    let p0 = self.packed[((chunk >> 24) & 0xFF) as usize];
                    let p1 = self.packed[((chunk >> 16) & 0xFF) as usize];
                    let p2 = self.packed[((chunk >> 8) & 0xFF) as usize];
                    let p3 = self.packed[(chunk & 0xFF) as usize];
                    let n0 = p0 >> 16;
                    let n1 = p1 >> 16;
                    let n2 = p2 >> 16;
                    let n3 = p3 >> 16;
                    let n01 = n0 + n1;
                    let c0123 = u64::from(p0 & 0xFFFF)
                        | (u64::from(p1 & 0xFFFF) << n0)
                        | (u64::from(p2 & 0xFFFF) << n01)
                        | (u64::from(p3 & 0xFFFF) << (n01 + n2));
                    bb |= c0123 << bc;
                    bc += n01 + n2 + n3;
                    let wi = wp.min(lim);
                    dst[wi..wi + 8].copy_from_slice(&bb.to_le_bytes());
                    wp += (bc >> 3) as usize;
                    bb >>= bc & !7;
                    bc &= 7;
                }
                while idx > 0 {
                    idx -= 1;
                    let p = self.packed[usize::from(src[idx])];
                    let nb = p >> 16;
                    bb |= u64::from(p & 0xFFFF) << bc;
                    bc += nb;
                    let wi = wp.min(lim);
                    dst[wi..wi + 8].copy_from_slice(&bb.to_le_bytes());
                    wp += (bc >> 3) as usize;
                    bb >>= bc & !7;
                    bc &= 7;
                }
                bb |= 1u64 << bc;
                bc += 1;
                while bc > 0 {
                    if wp < dst.len() {
                        dst[wp] = (bb & 0xFF) as u8;
                    }
                    wp += 1;
                    bb >>= 8;
                    bc = bc.saturating_sub(8);
                }
                wp.min(dst.len())
            };

        let len_a = if a.is_empty() {
            out_a[0] = 1;
            1
        } else {
            finish_stream(a, ia, wpa, bba, bca, out_a, lim_a)
        };
        let len_b = if b.is_empty() {
            out_b[0] = 1;
            1
        } else {
            finish_stream(b, ib, wpb, bbb, bcb, out_b, lim_b)
        };
        (len_a, len_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compress_4_stream_at(
        &self,
        level: tiff_simd::SimdLevel,
        src: &[u8],
        seg: usize,
        stride: usize,
        need: usize,
        out: &mut Vec<u8>,
        scratch: &mut [u8],
    ) -> (usize, usize, usize, usize) {
        crate::dispatch_v3!(
            level,
            (self, src, seg, stride, need, out, scratch),
            |(me, src, seg, stride, need, out, scratch)| {
                let (buf0, buf1) = scratch[..need].split_at_mut(stride);
                let pairs = [
                    (&src[..seg], &src[seg..seg * 2]),
                    (&src[seg * 2..seg * 3], &src[seg * 3..]),
                ];
                let mut lens = [0usize; 4];
                for (i, (a, b)) in pairs.into_iter().enumerate() {
                    let (la, lb) = me.compress_2_streams_pair(a, b, buf0, buf1);
                    out.extend_from_slice(&buf0[..la]);
                    out.extend_from_slice(&buf1[..lb]);
                    lens[i * 2] = la;
                    lens[i * 2 + 1] = lb;
                }
                (lens[0], lens[1], lens[2], lens[3])
            }
        )
    }

    pub(crate) fn compress_4_stream_parallel(
        &self,
        src: &[u8],
        out: &mut Vec<u8>,
        scratch: &mut Vec<u8>,
    ) -> Result<(), Error> {
        if src.len() < 6 {
            return Err(Error::Corruption("input too small for 4-stream Huffman"));
        }
        let seg = src.len().div_ceil(4);
        let stride = seg * 2 + 16;
        let need = stride * 2;
        if scratch.len() < need {
            scratch.resize(need, 0);
        }
        let jump_pos = out.len();
        out.resize(jump_pos + 6, 0);

        let (s0_len, s1_len, s2_len, _s3_len) = self.compress_4_stream_at(
            tiff_simd::SimdLevel::detect(),
            src,
            seg,
            stride,
            need,
            out,
            scratch,
        );

        let j0 = u16::try_from(s0_len).map_err(|_| Error::InputTooLarge)?;
        let j1 = u16::try_from(s1_len).map_err(|_| Error::InputTooLarge)?;
        let j2 = u16::try_from(s2_len).map_err(|_| Error::InputTooLarge)?;
        out[jump_pos..jump_pos + 2].copy_from_slice(&j0.to_le_bytes());
        out[jump_pos + 2..jump_pos + 4].copy_from_slice(&j1.to_le_bytes());
        out[jump_pos + 4..jump_pos + 6].copy_from_slice(&j2.to_le_bytes());
        Ok(())
    }

    pub(crate) fn compress_4_stream_with_buf(
        &self,
        src: &[u8],
        out: &mut Vec<u8>,
        local: &mut [u8; 2056],
    ) -> Result<(), Error> {
        if src.len() < 6 {
            return Err(Error::Corruption("input too small for 4-stream Huffman"));
        }
        let seg = src.len().div_ceil(4);
        let jump_pos = out.len();
        out.resize(jump_pos + 6, 0);

        let s0_start = out.len();
        self.compress_1_stream_with_buf(&src[..seg], out, local);
        let s0_len = out.len() - s0_start;

        let s1_start = out.len();
        self.compress_1_stream_with_buf(&src[seg..seg * 2], out, local);
        let s1_len = out.len() - s1_start;

        let s2_start = out.len();
        self.compress_1_stream_with_buf(&src[seg * 2..seg * 3], out, local);
        let s2_len = out.len() - s2_start;

        self.compress_1_stream_with_buf(&src[seg * 3..], out, local);

        let j0 = u16::try_from(s0_len).map_err(|_| Error::InputTooLarge)?;
        let j1 = u16::try_from(s1_len).map_err(|_| Error::InputTooLarge)?;
        let j2 = u16::try_from(s2_len).map_err(|_| Error::InputTooLarge)?;
        out[jump_pos..jump_pos + 2].copy_from_slice(&j0.to_le_bytes());
        out[jump_pos + 2..jump_pos + 4].copy_from_slice(&j1.to_le_bytes());
        out[jump_pos + 4..jump_pos + 6].copy_from_slice(&j2.to_le_bytes());
        Ok(())
    }

    /// Encodes `src` (`src.len() >= 6`) as 4 streams with jump table directly into `out`.
    pub fn compress_4_stream(&self, src: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
        let mut local = [0u8; 2056];
        self.compress_4_stream_with_buf(src, out, &mut local)
    }

    /// Returns the accuracy log of this table.
    #[must_use]
    pub fn table_log(&self) -> u8 {
        self.table_log
    }
}

/// Parses a `Literals_Section_Header` from `src`, returning
/// `(kind, regen_size, compressed_payload_len_opt, header_len)`.
pub fn parse_literals_header(
    src: &[u8],
) -> Result<(LiteralsKind, usize, Option<usize>, usize), Error> {
    if src.is_empty() {
        return Err(Error::UnexpectedEof);
    }
    let b0 = src[0];
    let ltype = b0 & 0x03;
    let size_fmt = (b0 >> 2) & 0x03;

    match ltype {
        0 | 1 => {
            let kind = if ltype == 0 {
                LiteralsKind::Raw
            } else {
                LiteralsKind::Rle
            };
            let (regen, hlen) = match size_fmt {
                0 | 2 => (usize::from(b0 >> 3), 1usize),
                1 => {
                    if src.len() < 2 {
                        return Err(Error::UnexpectedEof);
                    }
                    let v = u16::from_le_bytes([b0, src[1]]);
                    (usize::from(v >> 4), 2usize)
                }
                _ => {
                    if src.len() < 3 {
                        return Err(Error::UnexpectedEof);
                    }
                    let v = u32::from(b0) | (u32::from(src[1]) << 8) | (u32::from(src[2]) << 16);
                    ((v >> 4) as usize, 3usize)
                }
            };
            Ok((kind, regen, None, hlen))
        }
        _ => {
            let four_streams = size_fmt != 0;
            let kind = if ltype == 2 {
                LiteralsKind::Compressed { four_streams }
            } else {
                LiteralsKind::Treeless { four_streams }
            };
            let (regen, comp, hlen) = match size_fmt {
                0 | 1 => {
                    if src.len() < 3 {
                        return Err(Error::UnexpectedEof);
                    }
                    let v = u32::from(b0) | (u32::from(src[1]) << 8) | (u32::from(src[2]) << 16);
                    (((v >> 4) & 0x3FF) as usize, (v >> 14) as usize, 3usize)
                }
                2 => {
                    if src.len() < 4 {
                        return Err(Error::UnexpectedEof);
                    }
                    let v = u32::from_le_bytes([b0, src[1], src[2], src[3]]);
                    (((v >> 4) & 0x3FFF) as usize, (v >> 18) as usize, 4usize)
                }
                _ => {
                    if src.len() < 5 {
                        return Err(Error::UnexpectedEof);
                    }
                    let v = u64::from(b0)
                        | (u64::from(src[1]) << 8)
                        | (u64::from(src[2]) << 16)
                        | (u64::from(src[3]) << 24)
                        | (u64::from(src[4]) << 32);
                    (((v >> 4) & 0x3_FFFF) as usize, (v >> 22) as usize, 5usize)
                }
            };
            Ok((kind, regen, Some(comp), hlen))
        }
    }
}

/// Writes a `Raw` (`0`) or `RLE` (`1`) literals section header to `out`.
pub fn write_raw_or_rle_literals_header(out: &mut Vec<u8>, is_rle: bool, regen_size: usize) {
    let ltype = u32::from(is_rle);
    if regen_size <= 31 {
        out.push(((regen_size as u32) << 3 | ltype) as u8);
    } else if regen_size <= 4095 {
        let v = ((regen_size as u32) << 4) | (1 << 2) | ltype;
        out.extend_from_slice(&(v as u16).to_le_bytes());
    } else {
        let v = ((regen_size as u32) << 4) | (3 << 2) | ltype;
        out.push((v & 0xFF) as u8);
        out.push(((v >> 8) & 0xFF) as u8);
        out.push(((v >> 16) & 0xFF) as u8);
    }
}

/// Writes a `Compressed` (`2`) or `Treeless` (`3`) literals section header to `out`.
pub fn write_compressed_literals_header(
    out: &mut Vec<u8>,
    treeless: bool,
    four_streams: bool,
    regen_size: usize,
    comp_size: usize,
) {
    let ltype = if treeless { 3u64 } else { 2u64 };
    if !four_streams && regen_size < 1024 && comp_size < 1024 {
        let v = ltype | ((regen_size as u64) << 4) | ((comp_size as u64) << 14);
        out.push((v & 0xFF) as u8);
        out.push(((v >> 8) & 0xFF) as u8);
        out.push(((v >> 16) & 0xFF) as u8);
    } else if regen_size < 1024 && comp_size < 1024 {
        let v = ltype | (1 << 2) | ((regen_size as u64) << 4) | ((comp_size as u64) << 14);
        out.push((v & 0xFF) as u8);
        out.push(((v >> 8) & 0xFF) as u8);
        out.push(((v >> 16) & 0xFF) as u8);
    } else if regen_size < 16_384 && comp_size < 16_384 {
        let v = ltype | (2 << 2) | ((regen_size as u64) << 4) | ((comp_size as u64) << 18);
        out.extend_from_slice(&(v as u32).to_le_bytes());
    } else {
        let v = ltype | (3 << 2) | ((regen_size as u64) << 4) | ((comp_size as u64) << 22);
        out.push((v & 0xFF) as u8);
        out.push(((v >> 8) & 0xFF) as u8);
        out.push(((v >> 16) & 0xFF) as u8);
        out.push(((v >> 24) & 0xFF) as u8);
        out.push(((v >> 32) & 0xFF) as u8);
    }
}
