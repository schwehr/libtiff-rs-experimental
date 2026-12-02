// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! RFC 8878 Huffman literal tree coding, 1-stream and 4-stream decompression and compression.

use crate::error::Error;
use crate::fse::{
    BitReaderRev, FseCTable, FseTable, compress_2state, normalize_counts_into, write_ncount_header,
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
    dual_bits: u8,
    num_syms: usize,
    /// Packed `(u16::from(symbol) << 8) | u16::from(nb_bits)` entries (`len == 1 << HUF_MAX_BITS`).
    entries: Vec<u16>,
    /// Active symbols in canonical `entries` order: `(span << 16) | (bits << 8) | sym`.
    syms: Vec<u32>,
    /// 11-bit or 12-bit 2-symbol decode table (`s1 | (s2 << 8) | (total_bits << 16) | (nb_syms << 30)`).
    dual: Vec<u32>,
    /// Reusable scratch buffer for `prepare_dual` (`len <= 1024`).
    dual_tmpl: Vec<u32>,
}

impl PartialEq for HuffmanTable {
    fn eq(&self, other: &Self) -> bool {
        self.table_log == other.table_log && self.entries == other.entries
    }
}

impl Eq for HuffmanTable {}

#[derive(Clone, Copy)]
enum TailDual<'a> {
    None,
    D11(&'a [u32; 2048]),
    D12(&'a [u32; 4096]),
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_stream_dual_prefix<const SHIFT_R: u32, const LEN: usize>(
    dual: &[u32; LEN],
    bytes: &[u8],
    max_off: usize,
    c: &mut u64,
    bc: &mut u32,
    ptr: &mut usize,
    dst: &mut [u8],
) -> usize {
    let mut i = 0usize;
    let mut lc = *c;
    let mut lbc = *bc;
    let mut lptr = *ptr;
    while i + 8 <= dst.len() && lptr >= 8 {
        let consume = ((lbc >> 3) as usize).min(lptr);
        lptr -= consume;
        lbc -= (consume as u32) << 3;
        let off = lptr.min(max_off);
        lc = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let mut wc = lc << (lbc & 63);
        for _ in 0..4 {
            let e = dual[(wc >> SHIFT_R) as usize];
            let bits = (e >> 16) & 15;
            wc <<= bits;
            lbc += bits;
            dst[i..i + 2].copy_from_slice(&(e as u16).to_le_bytes());
            i += 2 - (((e >> 30) as usize) & 1);
        }
    }
    *c = lc;
    *bc = lbc;
    *ptr = lptr;
    i
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn decode_2_dual_streams<const SHIFT_R: u32, const LEN: usize>(
    dual: &[u32; LEN],
    bytes_a: &[u8],
    bytes_b: &[u8],
    ca: &mut u64,
    bca: &mut u32,
    ptra: &mut usize,
    cb: &mut u64,
    bcb: &mut u32,
    ptrb: &mut usize,
    dsta: &mut [u8],
    dstb: &mut [u8],
) -> (usize, usize) {
    if bytes_a.len() < 8 || bytes_b.len() < 8 {
        return (0, 0);
    }
    let max_a = bytes_a.len() - 8;
    let max_b = bytes_b.len() - 8;
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut lca = *ca;
    let mut lbca = *bca;
    let mut lpa = *ptra;
    let mut lcb = *cb;
    let mut lbcb = *bcb;
    let mut lpb = *ptrb;
    let lima = dsta.len();
    let limb = dstb.len();
    while ia + 8 <= lima && ib + 8 <= limb && lpa >= 8 && lpb >= 8 {
        let ca_cons = ((lbca >> 3) as usize).min(lpa);
        let cb_cons = ((lbcb >> 3) as usize).min(lpb);
        lpa -= ca_cons;
        lpb -= cb_cons;
        lbca -= (ca_cons as u32) << 3;
        lbcb -= (cb_cons as u32) << 3;
        let off_a = lpa.min(max_a);
        let off_b = lpb.min(max_b);
        lca = u64::from_le_bytes(bytes_a[off_a..off_a + 8].try_into().unwrap());
        lcb = u64::from_le_bytes(bytes_b[off_b..off_b + 8].try_into().unwrap());
        let mut wca = lca << (lbca & 63);
        let mut wcb = lcb << (lbcb & 63);
        for _ in 0..4 {
            let ea = dual[(wca >> SHIFT_R) as usize];
            let eb = dual[(wcb >> SHIFT_R) as usize];
            let ba = (ea >> 16) & 15;
            let bb = (eb >> 16) & 15;
            wca <<= ba;
            wcb <<= bb;
            lbca += ba;
            lbcb += bb;
            dsta[ia..ia + 2].copy_from_slice(&(ea as u16).to_le_bytes());
            dstb[ib..ib + 2].copy_from_slice(&(eb as u16).to_le_bytes());
            ia += 2 - (((ea >> 30) as usize) & 1);
            ib += 2 - (((eb >> 30) as usize) & 1);
        }
    }
    *ca = lca;
    *bca = lbca;
    *ptra = lpa;
    *cb = lcb;
    *bcb = lbcb;
    *ptrb = lpb;
    (ia, ib)
}

#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
fn decode_stream_from_parts(
    entries: &[u16; 2048],
    dual_opt: TailDual<'_>,
    mut c: u64,
    mut bc: u32,
    mut ptr: usize,
    bytes: &[u8],
    dst: &mut [u8],
) -> Result<(), Error> {
    let mut i = 0usize;
    if bytes.len() >= 8 {
        let max_off = bytes.len() - 8;
        i = match dual_opt {
            TailDual::None => 0,
            TailDual::D11(dual) => decode_stream_dual_prefix::<53, 2048>(
                dual, bytes, max_off, &mut c, &mut bc, &mut ptr, dst,
            ),
            TailDual::D12(dual) => decode_stream_dual_prefix::<52, 4096>(
                dual, bytes, max_off, &mut c, &mut bc, &mut ptr, dst,
            ),
        };
        while i + 4 <= dst.len() && ptr >= 8 {
            let consume = ((bc >> 3) as usize).min(ptr);
            ptr -= consume;
            bc -= (consume as u32) << 3;
            let off = ptr.min(max_off);
            c = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            let mut wc = c << (bc & 63);
            let e0 = entries[(wc >> 53) as usize];
            let l0 = u32::from(e0 & 0xFF);
            wc = wc.wrapping_shl(l0);
            let e1 = entries[(wc >> 53) as usize];
            let l1 = u32::from(e1 & 0xFF);
            wc = wc.wrapping_shl(l1);
            let e2 = entries[(wc >> 53) as usize];
            let l2 = u32::from(e2 & 0xFF);
            wc = wc.wrapping_shl(l2);
            let e3 = entries[(wc >> 53) as usize];
            let l3 = u32::from(e3 & 0xFF);
            bc += l0 + l1 + l2 + l3;
            let w32 = u32::from(e0 >> 8)
                | u32::from(e1 & 0xFF00)
                | (u32::from(e2 >> 8) << 16)
                | (u32::from(e3 & 0xFF00) << 16);
            dst[i..i + 4].copy_from_slice(&w32.to_le_bytes());
            i += 4;
        }
    }
    let limit = if bytes.len() >= 8 {
        64u32
    } else {
        (bytes.len() as u32) * 8
    };
    for slot in &mut dst[i..] {
        let mut avail = limit.saturating_sub(bc);
        if avail < u32::from(HUF_MAX_BITS) && ptr > 0 && bc >= 8 {
            let step = ptr.min((bc >> 3) as usize);
            ptr -= step;
            bc -= (step as u32) << 3;
            c = u64::from_le_bytes(bytes[ptr..ptr + 8].try_into().unwrap());
            avail = limit.saturating_sub(bc);
        }
        if avail == 0 {
            return Err(Error::Corruption("Huffman stream truncated mid-symbol"));
        }
        let e = entries[(c.wrapping_shl(bc) >> 53) as usize];
        let len = u32::from(e & 0xFF);
        if len > avail {
            return Err(Error::Corruption("Huffman stream truncated mid-symbol"));
        }
        bc += len;
        *slot = (e >> 8) as u8;
    }
    if ptr != 0 || bc < limit {
        return Err(Error::Corruption("trailing bits in Huffman 1-stream"));
    }
    Ok(())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_stream_fast_entries(
    entries: &[u16; 2048],
    dual_opt: TailDual<'_>,
    reader: &mut BitReaderRev<'_>,
    dst: &mut [u8],
) -> Result<(), Error> {
    let (c, bc, ptr, bytes) = reader.raw_parts();
    decode_stream_from_parts(entries, dual_opt, c, bc, ptr, bytes, dst)
}

impl HuffmanTable {
    /// Minimum decoded code bit length across all symbols in this table.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn min_bits(&self) -> u8 {
        self.min_bits
    }

    pub(crate) fn should_use_dual_for(&self, regen_size: usize) -> bool {
        if self.min_bits <= 2 {
            return regen_size >= 1024;
        }
        if self.min_bits > 5 || regen_size < 4096 {
            return false;
        }
        let mut mass5 = 0u32;
        let mut mass6 = 0u32;
        for &s in self.syms[..self.num_syms.min(self.syms.len())].iter().rev() {
            let b = (s >> 8) & 0xFF;
            if b > 6 {
                break;
            }
            let sp = s >> 16;
            mass6 += sp;
            if b <= 5 {
                mass5 += sp;
            }
        }
        if self.min_bits <= 4 {
            mass5 >= 896 || mass6 >= 1152 || (regen_size >= 8192 && mass6 >= 896)
        } else {
            mass6 >= 1024 || (regen_size >= 12 * 1024 && mass6 >= 768)
        }
    }

    /// Creates an empty placeholder Huffman table for workspace reuse.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            table_log: 0,
            min_bits: HUF_MAX_BITS,
            dual_bits: 0,
            num_syms: 0,
            entries: Vec::new(),
            syms: Vec::new(),
            dual: Vec::new(),
            dual_tmpl: Vec::new(),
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
        self.reset_from_ranks_at(
            tiff_simd::SimdLevel::detect(),
            weights,
            rank_counts,
            table_log,
            max_w,
        );
    }

    pub(crate) fn reset_from_ranks_at(
        &mut self,
        level: tiff_simd::SimdLevel,
        weights: &[u8],
        rank_counts: &[u32; 13],
        table_log: u8,
        max_w: u8,
    ) {
        self.table_log = table_log;
        self.min_bits = table_log + 1 - max_w;
        self.dual_bits = 0;
        let full_size = 1usize << HUF_MAX_BITS;
        if self.entries.len() != full_size {
            self.entries.resize(full_size, 0);
        }
        if self.syms.len() < 256 {
            self.syms.resize(256, 0);
        }
        let entries: &mut [u16; 2048] = self.entries.as_mut_slice().try_into().unwrap();
        let syms_buf = &mut self.syms[..];
        self.num_syms = crate::dispatch_v3!(
            level,
            (entries, syms_buf, weights, rank_counts, table_log),
            |(entries, syms_buf, weights, rank_counts, table_log)| {
                Self::reset_from_ranks_core(entries, syms_buf, weights, rank_counts, table_log)
            }
        );
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn reset_from_ranks_core(
        entries: &mut [u16; 2048],
        syms_buf: &mut [u32],
        weights: &[u8],
        rank_counts: &[u32; 13],
        table_log: u8,
    ) -> usize {
        let shift_base = usize::from(HUF_MAX_BITS - table_log);
        let mut sp = [0usize; 13];
        let mut total_syms = 0usize;
        for w in 1..=usize::from(table_log) {
            sp[w] = total_syms;
            total_syms += rank_counts[w] as usize;
        }
        let log_plus_1 = table_log + 1;
        for (sym, &w) in weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let wu = usize::from(w);
            let si = sp[wu];
            sp[wu] = si + 1;
            let span = (1u32 << (wu + shift_base)) >> 1;
            let bits = u32::from(log_plus_1 - w);
            syms_buf[si] = (span << 16) | (bits << 8) | u32::from(sym as u8);
        }
        Self::fill_entries_from_ranks_core(
            entries,
            &syms_buf[..total_syms],
            rank_counts,
            table_log,
            shift_base,
        );
        total_syms
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn fill_entries_from_ranks_core(
        entries: &mut [u16; 2048],
        syms: &[u32],
        rank_counts: &[u32; 13],
        table_log: u8,
        shift_base: usize,
    ) {
        #[allow(clippy::inline_always)]
        #[inline(always)]
        fn pack_entry(s: u32) -> u16 {
            (((s & 0xFF) << 8) | ((s >> 8) & 0xFF)) as u16
        }
        let mut idx = 0usize;
        let mut s_start = 0usize;
        for (w, &rc) in rank_counts
            .iter()
            .enumerate()
            .take(usize::from(table_log) + 1)
            .skip(1)
        {
            let cnt = rc as usize;
            if cnt == 0 {
                continue;
            }
            let span = 1usize << (w - 1 + shift_base);
            let syms_slice = &syms[s_start..s_start + cnt];
            s_start += cnt;
            match span {
                1 => {
                    for (d, &s) in entries[idx..idx + cnt].iter_mut().zip(syms_slice) {
                        *d = pack_entry(s);
                    }
                }
                2 => {
                    let (chunks, _) = entries[idx..idx + cnt * 2].as_chunks_mut::<2>();
                    for (d, &s) in chunks.iter_mut().zip(syms_slice) {
                        *d = [pack_entry(s); 2];
                    }
                }
                4 => {
                    let (chunks, _) = entries[idx..idx + cnt * 4].as_chunks_mut::<4>();
                    for (d, &s) in chunks.iter_mut().zip(syms_slice) {
                        *d = [pack_entry(s); 4];
                    }
                }
                8 => {
                    let (chunks, _) = entries[idx..idx + cnt * 8].as_chunks_mut::<8>();
                    for (d, &s) in chunks.iter_mut().zip(syms_slice) {
                        *d = [pack_entry(s); 8];
                    }
                }
                _ => {
                    let mut p = idx;
                    for &s in syms_slice {
                        let pat = [pack_entry(s); 16];
                        let (chunks, _) = entries[p..p + span].as_chunks_mut::<16>();
                        for ch in chunks {
                            *ch = pat;
                        }
                        p += span;
                    }
                }
            }
            idx += cnt * span;
        }
    }

    /// Lazily builds the 11-bit (`min_bits <= 1`) or 12-bit (`2 <= min_bits <= 6`)
    /// 2-symbol decode table.
    pub(crate) fn prepare_dual(&mut self) {
        self.prepare_dual_at(tiff_simd::SimdLevel::detect());
    }

    pub(crate) fn prepare_dual_at(&mut self, level: tiff_simd::SimdLevel) {
        if self.dual_bits != 0
            || self.entries.len() != (1usize << HUF_MAX_BITS)
            || self.min_bits > 6
        {
            return;
        }
        if self.min_bits <= 2 {
            const DUAL_SIZE: usize = 1usize << 11;
            if self.dual.len() < DUAL_SIZE {
                self.dual.resize(DUAL_SIZE, 0);
            }
            let max_span1 = 1usize << (11usize.saturating_sub(usize::from(self.min_bits)));
            if self.dual_tmpl.len() < max_span1 {
                self.dual_tmpl.resize(max_span1, 0);
            }
            let dual: &mut [u32; 2048] = (&mut self.dual[..DUAL_SIZE]).try_into().unwrap();
            let tmpl = &mut self.dual_tmpl[..max_span1];
            let max_l1 = 11u32.saturating_sub(u32::from(self.min_bits));
            let syms = &self.syms[..self.num_syms];
            crate::dispatch_v3!(level, (dual, tmpl, max_l1, syms), |(
                dual,
                tmpl,
                max_l1,
                syms,
            )| {
                Self::prepare_dual_core::<0, 2048>(dual, tmpl, max_l1, syms);
            });
            self.dual_bits = 11;
        } else {
            const DUAL4K_SIZE: usize = 1usize << 12;
            if self.dual.len() < DUAL4K_SIZE {
                self.dual.resize(DUAL4K_SIZE, 0);
            }
            let max_l1 = 12u32.saturating_sub(u32::from(self.min_bits));
            let max_span1 = 1usize << max_l1;
            if self.dual_tmpl.len() < max_span1 {
                self.dual_tmpl.resize(max_span1, 0);
            }
            let dual: &mut [u32; 4096] = (&mut self.dual[..DUAL4K_SIZE]).try_into().unwrap();
            let tmpl = &mut self.dual_tmpl[..max_span1];
            let syms = &self.syms[..self.num_syms];
            crate::dispatch_v3!(level, (dual, tmpl, max_l1, syms), |(
                dual,
                tmpl,
                max_l1,
                syms,
            )| {
                Self::prepare_dual_core::<1, 4096>(dual, tmpl, max_l1, syms);
            });
            self.dual_bits = 12;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn prepare_dual_core<const SHIFT: u8, const LEN: usize>(
        dual: &mut [u32; LEN],
        tmpl: &mut [u32],
        max_l1: u32,
        syms: &[u32],
    ) {
        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn fill_fast(dst: &mut [u32], val: u32) {
            match dst.len() {
                1 => dst[0] = val,
                2 => {
                    dst[0] = val;
                    dst[1] = val;
                }
                4 => dst.copy_from_slice(&[val; 4]),
                8 => dst.copy_from_slice(&[val; 8]),
                _ => {
                    let pat = [val; 16];
                    if dst.len() >= 16 && dst.len().is_multiple_of(16) {
                        let (chunks, _) = dst.as_chunks_mut::<16>();
                        for ch in chunks {
                            *ch = pat;
                        }
                    } else {
                        dst.fill(val);
                    }
                }
            }
        }

        let bits_total = 11 + u32::from(SHIFT);
        let shift = usize::from(SHIFT);
        let mut cur_l1 = 0u32;
        let mut idx1 = 0usize;
        for &p1 in syms {
            let span1 = ((p1 >> 16) as usize) << shift;
            let l1 = (p1 >> 8) & 0xFF;
            let s1 = p1 & 0xFF;
            if l1 > max_l1 {
                let one = s1 | (l1 << 16) | (1 << 30);
                fill_fast(&mut dual[idx1..idx1 + span1], one);
            } else {
                if l1 != cur_l1 {
                    cur_l1 = l1;
                    let l1_rem = bits_total - l1;
                    let mut end2 = span1;
                    for &p2 in syms.iter().rev() {
                        let l2 = (p2 >> 8) & 0xFF;
                        if l2 > l1_rem {
                            break;
                        }
                        let span2 = (((p2 >> 16) as usize) << shift) >> l1;
                        let s2 = p2 & 0xFF;
                        let two = (2 << 30) | (s2 << 8) | ((l1 + l2) << 16);
                        let start2 = end2 - span2;
                        fill_fast(&mut tmpl[start2..end2], two);
                        end2 = start2;
                    }
                    if end2 > 0 {
                        let one_t = (1 << 30) | (l1 << 16);
                        fill_fast(&mut tmpl[..end2], one_t);
                    }
                }
                match span1 {
                    1 => dual[idx1] = tmpl[0] | s1,
                    2 => {
                        dual[idx1] = tmpl[0] | s1;
                        dual[idx1 + 1] = tmpl[1] | s1;
                    }
                    4 => {
                        for (d, &t) in dual[idx1..idx1 + 4].iter_mut().zip(&tmpl[..4]) {
                            *d = t | s1;
                        }
                    }
                    8 => {
                        let d: &mut [u32; 8] = (&mut dual[idx1..idx1 + 8]).try_into().unwrap();
                        let t: &[u32; 8] = (&tmpl[..8]).try_into().unwrap();
                        for i in 0..8 {
                            d[i] = t[i] | s1;
                        }
                    }
                    _ => {
                        let (d_chunks, _) = dual[idx1..idx1 + span1].as_chunks_mut::<16>();
                        let (t_chunks, _) = tmpl[..span1].as_chunks::<16>();
                        for (dc, tc) in d_chunks.iter_mut().zip(t_chunks) {
                            for i in 0..16 {
                                dc[i] = tc[i] | s1;
                            }
                        }
                    }
                }
            }
            idx1 += span1;
        }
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
        self.decode_description_into_at(
            tiff_simd::SimdLevel::detect(),
            src,
            fse_scratch,
            weights_scratch,
        )
    }

    pub(crate) fn decode_description_fast(&mut self, src: &[u8]) -> Result<usize, Error> {
        self.decode_description_inner(tiff_simd::SimdLevel::detect(), src, None)
    }

    pub(crate) fn decode_description_into_at(
        &mut self,
        level: tiff_simd::SimdLevel,
        src: &[u8],
        _fse_scratch: &mut FseTable,
        weights_scratch: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        weights_scratch.clear();
        self.decode_description_inner(level, src, Some(weights_scratch))
    }

    fn decode_description_inner(
        &mut self,
        level: tiff_simd::SimdLevel,
        src: &[u8],
        weights_out: Option<&mut Vec<u8>>,
    ) -> Result<usize, Error> {
        if src.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        let header_byte = src[0];
        if header_byte < 128 {
            let fse_size = usize::from(header_byte);
            if fse_size < 2 || src.len() < 1 + fse_size {
                return Err(if src.len() < 1 + fse_size {
                    Error::UnexpectedEof
                } else {
                    Error::Corruption("Huffman FSE weight size < 2")
                });
            }
        } else {
            let num_weights = usize::from(header_byte) - 127;
            let num_bytes = num_weights.div_ceil(2);
            if src.len() < 1 + num_bytes {
                return Err(Error::UnexpectedEof);
            }
        }
        let (consumed, total_syms, table_log, max_w) = tiff_simd::dispatch_fast_ctx_with_level(
            level,
            (
                header_byte,
                src,
                weights_out,
                &mut self.entries,
                &mut self.syms,
            ),
            |(header_byte, src, weights_out, entries_vec, syms_vec)| {
                Self::decode_description_core(header_byte, src, weights_out, entries_vec, syms_vec)
            },
            |(header_byte, src, weights_out, entries_vec, syms_vec)| {
                Self::decode_description_scalar(
                    header_byte,
                    src,
                    weights_out,
                    entries_vec,
                    syms_vec,
                )
            },
        )?;
        self.table_log = table_log;
        self.min_bits = table_log + 1 - max_w;
        self.dual_bits = 0;
        self.num_syms = total_syms;
        Ok(consumed)
    }

    #[cold]
    #[inline(never)]
    fn decode_description_scalar(
        header_byte: u8,
        src: &[u8],
        weights_out: Option<&mut Vec<u8>>,
        entries_vec: &mut Vec<u16>,
        syms_vec: &mut Vec<u32>,
    ) -> Result<(usize, usize, u8, u8), Error> {
        Self::decode_description_core(header_byte, src, weights_out, entries_vec, syms_vec)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_description_core(
        header_byte: u8,
        src: &[u8],
        weights_out: Option<&mut Vec<u8>>,
        entries_vec: &mut Vec<u16>,
        syms_vec: &mut Vec<u32>,
    ) -> Result<(usize, usize, u8, u8), Error> {
        let mut weights_buf = [0u8; 256];
        let (consumed, num_weights) = if header_byte < 128 {
            let fse_size = usize::from(header_byte);
            let fse_slice = &src[1..=fse_size];
            let mut norm = [0i16; 16];
            let (hdr_bytes, norm_len, fse_tlog) =
                crate::fse::decode_ncount_core_prezeroed(fse_slice, 12, 6, &mut norm)?;
            if hdr_bytes >= fse_slice.len() {
                return Err(Error::Corruption("empty FSE weight bitstream"));
            }
            let nw = crate::fse::decompress_2state_normalized_small_to_array(
                &fse_slice[hdr_bytes..],
                &norm[..norm_len],
                fse_tlog,
                &mut weights_buf,
            )?;
            (1 + fse_size, nw)
        } else {
            let nw = usize::from(header_byte) - 127;
            let num_bytes = nw.div_ceil(2);
            let pairs = nw >> 1;
            for p in 0..pairs {
                let b = src[1 + p];
                weights_buf[p * 2] = b >> 4;
                weights_buf[p * 2 + 1] = b & 0x0F;
            }
            if (nw & 1) != 0 {
                weights_buf[nw - 1] = src[1 + pairs] >> 4;
            }
            (1 + num_bytes, nw)
        };

        let mut bad_w = 0u8;
        let mut rank_counts = [0u32; 13];
        for &w in &weights_buf[..num_weights] {
            bad_w |= u8::from(w > HUF_MAX_BITS);
            rank_counts[usize::from(w.min(12))] += 1;
        }
        if bad_w != 0 {
            return Err(Error::Corruption("Huffman weight exceeds max 11"));
        }
        let mut partial_sum: u32 = 0;
        let mut max_w = 0u8;
        for (w, &cnt) in rank_counts.iter().enumerate().skip(1).take(11) {
            if cnt != 0 {
                partial_sum = partial_sum.saturating_add(cnt << (w - 1));
                max_w = w as u8;
            }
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
        if leftover == 0 || !leftover.is_power_of_two() {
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
        weights_buf[num_weights] = last_weight;
        if let Some(wout) = weights_out {
            wout.extend_from_slice(&weights_buf[..=num_weights]);
        }
        rank_counts[usize::from(last_weight)] += 1;
        max_w = max_w.max(last_weight);

        let full_size = 1usize << HUF_MAX_BITS;
        if entries_vec.len() != full_size {
            entries_vec.resize(full_size, 0);
        }
        if syms_vec.len() < 256 {
            syms_vec.resize(256, 0);
        }
        let entries: &mut [u16; 2048] = entries_vec.as_mut_slice().try_into().unwrap();
        let syms_buf = &mut syms_vec[..];
        let total_syms = Self::reset_from_ranks_core(
            entries,
            syms_buf,
            &weights_buf[..=num_weights],
            &rank_counts,
            table_log,
        );
        Ok((consumed, total_syms, table_log, max_w))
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
        let dual_opt = if self.dual_bits == 11 {
            self.dual
                .get(..2048)
                .and_then(|s| <&[u32; 2048]>::try_from(s).ok())
                .map_or(TailDual::None, TailDual::D11)
        } else if self.dual_bits == 12 {
            self.dual
                .get(..4096)
                .and_then(|s| <&[u32; 4096]>::try_from(s).ok())
                .map_or(TailDual::None, TailDual::D12)
        } else {
            TailDual::None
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
        let dual_opt = if self.dual_bits == 11 {
            self.dual
                .get(..2048)
                .and_then(|s| <&[u32; 2048]>::try_from(s).ok())
        } else {
            None
        };

        let mut readers = [r0, r1, r2, r3];
        if expected_len <= 131_072
            && readers[0].ptr() >= 8
            && readers[1].ptr() >= 8
            && readers[2].ptr() >= 8
            && readers[3].ptr() >= 8
        {
            let starts = [0usize, s1, s12, s123];
            if seg_3 >= 8
                && let Some(dual) = dual_opt
            {
                return decode_4x2_and_tail_core::<53, 5, 10, 7, 2, 2048>(
                    level,
                    body,
                    starts,
                    seg_012,
                    expected_len,
                    entries,
                    dual,
                    TailDual::D11(dual),
                    &mut readers,
                    dst,
                );
            } else if seg_3 >= 8
                && self.dual_bits == 12
                && let Some(dual) = self
                    .dual
                    .get(..4096)
                    .and_then(|s| <&[u32; 4096]>::try_from(s).ok())
            {
                return decode_4x2_and_tail_core::<52, 4, 8, 6, 2, 4096>(
                    level,
                    body,
                    starts,
                    seg_012,
                    expected_len,
                    entries,
                    dual,
                    TailDual::D12(dual),
                    &mut readers,
                    dst,
                );
            } else if seg_3 >= 4 {
                return decode_4x1_and_tail_core(
                    level,
                    body,
                    starts,
                    seg_012,
                    expected_len,
                    entries,
                    &mut readers,
                    dst,
                );
            }
        }

        tiff_simd::dispatch_fast_ctx_with_level(
            level,
            (seg_012, entries, &mut readers, &mut dst[..expected_len]),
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
    dual_opt: TailDual<'_>,
    readers: &mut [BitReaderRev<'_>; 4],
    ops: [usize; 4],
    seg_012: usize,
    dst: &mut [u8],
) -> Result<(), Error> {
    let end0 = seg_012;
    let end1 = seg_012 * 2;
    let end2 = seg_012 * 3;
    if matches!(dual_opt, TailDual::None) {
        let (d0, rem) = dst.split_at_mut(seg_012);
        let (d1, rem) = rem.split_at_mut(seg_012);
        let (d2, d3) = rem.split_at_mut(seg_012);
        let dsts = [
            &mut d0[ops[0]..],
            &mut d1[ops[1] - end0..],
            &mut d2[ops[2] - end1..],
            &mut d3[ops[3] - end2..],
        ];
        for (r, d) in readers.iter_mut().zip(dsts) {
            decode_stream_fast_entries(entries, TailDual::None, r, d)?;
        }
        return Ok(());
    }
    crate::dispatch_v3!(
        level,
        (
            entries, dual_opt, readers, ops, seg_012, end0, end1, end2, dst
        ),
        |(entries, dual_opt, readers, ops, seg_012, end0, end1, end2, dst)| {
            let (d0, rem) = dst.split_at_mut(seg_012);
            let (d1, rem) = rem.split_at_mut(seg_012);
            let (d2, d3) = rem.split_at_mut(seg_012);
            let mut dsts: [&mut [u8]; 4] = [
                &mut d0[ops[0]..],
                &mut d1[ops[1] - end0..],
                &mut d2[ops[2] - end1..],
                &mut d3[ops[3] - end2..],
            ];
            let mut offs = [0usize; 4];
            if !matches!(dual_opt, TailDual::None) {
                for _ in 0..3 {
                    let mut a = 4usize;
                    let mut b = 4usize;
                    for i in 0..4 {
                        if dsts[i].len() - offs[i] >= 16 && readers[i].ptr() >= 8 {
                            if a == 4 {
                                a = i;
                            } else {
                                b = i;
                                break;
                            }
                        }
                    }
                    if b == 4 {
                        break;
                    }
                    let (ra, rb) = {
                        let (left, right) = readers.split_at_mut(b);
                        (&mut left[a], &mut right[0])
                    };
                    let (da, db) = {
                        let (left, right) = dsts.split_at_mut(b);
                        (&mut left[a][offs[a]..], &mut right[0][offs[b]..])
                    };
                    let (mut ca, mut bca, mut pa, ba) = ra.raw_parts();
                    let (mut cb, mut bcb, mut pb, bb) = rb.raw_parts();
                    let (ia, ib) = match dual_opt {
                        TailDual::D11(dual) => decode_2_dual_streams::<53, 2048>(
                            dual, ba, bb, &mut ca, &mut bca, &mut pa, &mut cb, &mut bcb, &mut pb,
                            da, db,
                        ),
                        TailDual::D12(dual) => decode_2_dual_streams::<52, 4096>(
                            dual, ba, bb, &mut ca, &mut bca, &mut pa, &mut cb, &mut bcb, &mut pb,
                            da, db,
                        ),
                        TailDual::None => (0, 0),
                    };
                    ra.set_raw_parts(ca, bca, pa);
                    rb.set_raw_parts(cb, bcb, pb);
                    offs[a] += ia;
                    offs[b] += ib;
                }
            }
            for ((r, d), off) in readers.iter_mut().zip(dsts).zip(offs) {
                decode_stream_fast_entries(entries, dual_opt, r, &mut d[off..])?;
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
    readers: &mut [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    decode_4_short_core(seg_012, entries, readers, dst)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_4_short_core(
    seg_012: usize,
    entries: &[u16; 2048],
    readers: &mut [BitReaderRev<'_>; 4],
    dst: &mut [u8],
) -> Result<(), Error> {
    let (d0, rem) = dst.split_at_mut(seg_012);
    let (d1, rem) = rem.split_at_mut(seg_012);
    let (d2, d3) = rem.split_at_mut(seg_012);
    for (r, d) in readers.iter_mut().zip([d0, d1, d2, d3]) {
        decode_stream_fast_entries(entries, TailDual::None, r, d)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_4x2_and_tail_core<
    const SHIFT_R: u32,
    const STEPS: usize,
    const MIN_OUT: usize,
    const MAX_B: usize,
    const SLACK_B: usize,
    const LEN: usize,
>(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    expected_len: usize,
    entries: &[u16; 2048],
    dual: &[u32; LEN],
    tail_dual: TailDual<'_>,
    readers: &mut [BitReaderRev<'_>; 4],
    dst: &mut [u8],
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
    decode_4x2_buf_core::<SHIFT_R, STEPS, MIN_OUT, MAX_B, SLACK_B, LEN>(
        level,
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
        tail_dual,
        readers,
        ops,
        seg_012,
        &mut dst[..expected_len],
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_4x1_and_tail_core(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    seg_012: usize,
    expected_len: usize,
    entries: &[u16; 2048],
    readers: &mut [BitReaderRev<'_>; 4],
    dst: &mut [u8],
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
    decode_4x1_buf_at(
        level,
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
    decode_4_tails_slice(
        level,
        entries,
        TailDual::None,
        readers,
        ops,
        seg_012,
        &mut dst[..expected_len],
    )
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_buf_fixed<const SHIFT_R: u32, const STEPS: usize, const LEN: usize>(
    body_w: &[u8],
    s_states: &mut [u64; 4],
    out: &mut [u8; 131_076],
    dual: &[u32; LEN],
    iters: usize,
) {
    let Some(max_off) = body_w.len().checked_sub(8) else {
        return;
    };
    let [mut st0, mut st1, mut st2, mut st3] = *s_states;
    macro_rules! refill1 {
        ($s:ident, $oob:expr) => {{
            let adv = (($s as usize) >> 3) & 7;
            let off = (($s >> 32) as u32).wrapping_sub(adv as u32) as usize;
            if off > max_off {
                core::hint::cold_path();
                $oob
            }
            let chunk: [u8; 8] = body_w[off..off + 8].try_into().unwrap();
            $s = ($s.wrapping_sub((adv as u64) << 32)) & !0x38u64;
            u64::from_le_bytes(chunk).wrapping_shl($s as u32)
        }};
    }
    macro_rules! dstep_loaded {
        ($s:ident, $c:ident) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            let adv = e >> 16;
            $c = $c.wrapping_shl(adv);
            $s = $s.wrapping_add(u64::from(adv));
        }};
    }
    macro_rules! step1_loaded {
        ($c:ident, $s:ident) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let inc = e >> 16;
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $c = $c.wrapping_shl(inc);
            $s = $s.wrapping_add(u64::from(inc));
        }};
    }
    macro_rules! step1_last {
        ($c:ident, $s:ident) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $s = $s.wrapping_add(u64::from(e >> 16));
        }};
    }
    macro_rules! pair_steps {
        ($sa:ident, $sb:ident, $oob:expr) => {{
            let mut ca = refill1!($sa, $oob);
            let mut cb = refill1!($sb, $oob);
            if STEPS == 2 {
                dstep_loaded!($sa, ca);
                dstep_loaded!($sb, cb);
                step1_last!(ca, $sa);
                step1_last!(cb, $sb);
            } else {
                step1_loaded!(ca, $sa);
                step1_loaded!(cb, $sb);
                step1_loaded!(ca, $sa);
                step1_loaded!(cb, $sb);
                step1_loaded!(ca, $sa);
                step1_loaded!(cb, $sb);
                step1_loaded!(ca, $sa);
                step1_loaded!(cb, $sb);
                step1_last!(ca, $sa);
                step1_last!(cb, $sb);
            }
        }};
    }
    macro_rules! dstep_last {
        ($s:ident, $c:ident) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $s = $s.wrapping_add(u64::from(e >> 16));
        }};
    }
    'done: {
        if STEPS == 4 {
            for _ in 0..iters {
                let mut c0 = refill1!(st0, break 'done);
                let mut c1 = refill1!(st1, break 'done);
                let mut c2 = refill1!(st2, break 'done);
                let mut c3 = refill1!(st3, break 'done);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_last!(st0, c0);
                dstep_last!(st1, c1);
                dstep_last!(st2, c2);
                dstep_last!(st3, c3);
            }
        } else if STEPS == 5 {
            for _ in 0..iters {
                let mut c0 = refill1!(st0, break 'done);
                let mut c1 = refill1!(st1, break 'done);
                let mut c2 = refill1!(st2, break 'done);
                let mut c3 = refill1!(st3, break 'done);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_loaded!(st0, c0);
                dstep_loaded!(st1, c1);
                dstep_loaded!(st2, c2);
                dstep_loaded!(st3, c3);
                dstep_last!(st0, c0);
                dstep_last!(st1, c1);
                dstep_last!(st2, c2);
                dstep_last!(st3, c3);
            }
        } else {
            for _ in 0..iters {
                pair_steps!(st0, st1, break 'done);
                pair_steps!(st2, st3, break 'done);
            }
        }
    }
    *s_states = [st0, st1, st2, st3];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_buf_slice<const SHIFT_R: u32, const STEPS: usize, const LEN: usize>(
    body8: &[u8],
    s_states: &mut [u64; 4],
    buf: &mut [u8],
    end3: usize,
    dual: &[u32; LEN],
    iters: usize,
) {
    let Some(max_off) = body8.len().checked_sub(8) else {
        return;
    };
    if end3 < 2 || end3 > buf.len() {
        return;
    }
    let out = &mut buf[..end3];
    let max_out = out.len() - 2;
    let [mut st0, mut st1, mut st2, mut st3] = *s_states;
    macro_rules! refill1 {
        ($s:ident, $oob:expr) => {{
            let adv = (($s as usize) >> 3) & 7;
            let off = (($s >> 32) as u32).wrapping_sub(adv as u32) as usize;
            if off > max_off {
                core::hint::cold_path();
                $oob
            }
            let chunk: [u8; 8] = body8[off..off + 8].try_into().unwrap();
            $s = ($s.wrapping_sub((adv as u64) << 32)) & !0x38u64;
            u64::from_le_bytes(chunk).wrapping_shl($s as u32)
        }};
    }
    macro_rules! dstep {
        ($s:ident, $c:ident, $oob:expr) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            if k > max_out {
                core::hint::cold_path();
                $oob
            }
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            let adv = e >> 16;
            $s = $s.wrapping_add(u64::from(adv));
            $c = $c.wrapping_shl(adv);
        }};
    }
    macro_rules! step1_loaded {
        ($s:ident, $c:ident, $oob:expr) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let inc = e >> 16;
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            if k > max_out {
                core::hint::cold_path();
                $oob
            }
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $c = $c.wrapping_shl(inc);
            $s = $s.wrapping_add(u64::from(inc));
        }};
    }
    macro_rules! step1_last {
        ($s:ident, $c:ident, $oob:expr) => {{
            let e = dual[($c >> SHIFT_R) as usize];
            let k = (($s >> 14) as usize) & 0x1_FFFF;
            if k > max_out {
                core::hint::cold_path();
                $oob
            }
            out[k..k + 2].copy_from_slice(&(e as u16).to_le_bytes());
            $s = $s.wrapping_add(u64::from(e >> 16));
        }};
    }
    macro_rules! pair_steps {
        ($sa:ident, $sb:ident, $oob:expr) => {{
            let mut ca = refill1!($sa, $oob);
            let mut cb = refill1!($sb, $oob);
            step1_loaded!($sa, ca, $oob);
            step1_loaded!($sb, cb, $oob);
            if STEPS > 2 {
                step1_loaded!($sa, ca, $oob);
                step1_loaded!($sb, cb, $oob);
                step1_loaded!($sa, ca, $oob);
                step1_loaded!($sb, cb, $oob);
            }
            if STEPS > 4 {
                step1_loaded!($sa, ca, $oob);
                step1_loaded!($sb, cb, $oob);
            }
            step1_last!($sa, ca, $oob);
            step1_last!($sb, cb, $oob);
        }};
    }
    'done: {
        if STEPS == 4 {
            for _ in 0..iters {
                let mut c0 = refill1!(st0, break 'done);
                let mut c1 = refill1!(st1, break 'done);
                let mut c2 = refill1!(st2, break 'done);
                let mut c3 = refill1!(st3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                step1_last!(st0, c0, break 'done);
                step1_last!(st1, c1, break 'done);
                step1_last!(st2, c2, break 'done);
                step1_last!(st3, c3, break 'done);
            }
        } else if STEPS == 5 {
            for _ in 0..iters {
                let mut c0 = refill1!(st0, break 'done);
                let mut c1 = refill1!(st1, break 'done);
                let mut c2 = refill1!(st2, break 'done);
                let mut c3 = refill1!(st3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                dstep!(st0, c0, break 'done);
                dstep!(st1, c1, break 'done);
                dstep!(st2, c2, break 'done);
                dstep!(st3, c3, break 'done);
                step1_last!(st0, c0, break 'done);
                step1_last!(st1, c1, break 'done);
                step1_last!(st2, c2, break 'done);
                step1_last!(st3, c3, break 'done);
            }
        } else {
            for _ in 0..iters {
                pair_steps!(st0, st1, break 'done);
                pair_steps!(st2, st3, break 'done);
            }
        }
    }
    *s_states = [st0, st1, st2, st3];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_loop_body<
    const SHIFT_R: u32,
    const STEPS: usize,
    const MIN_OUT: usize,
    const MAX_B: usize,
    const SLACK_B: usize,
    const LEN: usize,
>(
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    s_states: &mut [u64; 4],
    buf: &mut [u8],
    ends: [usize; 4],
    dual: &[u32; LEN],
) {
    let [s0, s1, s2, s3] = starts;
    let [end0, end1, end2, end3] = ends;
    if let Some(buf131k) = buf.first_chunk_mut::<131_076>() {
        loop {
            let op0 = ((s_states[0] >> 14) & 0x3_FFFF) as usize;
            let op1 = ((s_states[1] >> 14) & 0x3_FFFF) as usize;
            let op2 = ((s_states[2] >> 14) & 0x3_FFFF) as usize;
            let op3 = ((s_states[3] >> 14) & 0x3_FFFF) as usize;
            if op0 > end0 || op1 > end1 || op2 > end2 || op3 > end3 {
                break;
            }
            let min_out = (end0 - op0).min(end1 - op1).min(end2 - op2).min(end3 - op3);
            let q0 = (s_states[0] >> 32) as usize;
            let q1 = (s_states[1] >> 32) as usize;
            let q2 = (s_states[2] >> 32) as usize;
            let q3 = (s_states[3] >> 32) as usize;
            let min_in = q0
                .saturating_sub(s0)
                .min(q1.saturating_sub(s1))
                .min(q2.saturating_sub(s2))
                .min(q3.saturating_sub(s3));
            if min_out < MIN_OUT
                || min_in < MAX_B + SLACK_B
                || q0 > max_off
                || q1 > max_off
                || q2 > max_off
                || q3 > max_off
            {
                break;
            }
            let iters = (min_out / MIN_OUT).min((min_in - SLACK_B) / MAX_B);
            if iters == 0 {
                break;
            }
            decode_4x2_buf_fixed::<SHIFT_R, STEPS, LEN>(body_trim, s_states, buf131k, dual, iters);
        }
    } else {
        loop {
            let op0 = ((s_states[0] >> 14) & 0x3_FFFF) as usize;
            let op1 = ((s_states[1] >> 14) & 0x3_FFFF) as usize;
            let op2 = ((s_states[2] >> 14) & 0x3_FFFF) as usize;
            let op3 = ((s_states[3] >> 14) & 0x3_FFFF) as usize;
            if op0 > end0 || op1 > end1 || op2 > end2 || op3 > end3 {
                break;
            }
            let min_out = (end0 - op0).min(end1 - op1).min(end2 - op2).min(end3 - op3);
            let q0 = (s_states[0] >> 32) as usize;
            let q1 = (s_states[1] >> 32) as usize;
            let q2 = (s_states[2] >> 32) as usize;
            let q3 = (s_states[3] >> 32) as usize;
            let min_in = q0
                .saturating_sub(s0)
                .min(q1.saturating_sub(s1))
                .min(q2.saturating_sub(s2))
                .min(q3.saturating_sub(s3));
            if min_out < MIN_OUT
                || min_in < MAX_B + SLACK_B
                || q0 > max_off
                || q1 > max_off
                || q2 > max_off
                || q3 > max_off
            {
                break;
            }
            let iters = (min_out / MIN_OUT).min((min_in - SLACK_B) / MAX_B);
            if iters == 0 {
                break;
            }
            decode_4x2_buf_slice::<SHIFT_R, STEPS, LEN>(
                body_trim, s_states, buf, end3, dual, iters,
            );
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x2_loop_scalar<
    const SHIFT_R: u32,
    const STEPS: usize,
    const MIN_OUT: usize,
    const MAX_B: usize,
    const SLACK_B: usize,
    const LEN: usize,
>(
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    s_states: &mut [u64; 4],
    buf: &mut [u8],
    ends: [usize; 4],
    dual: &[u32; LEN],
) {
    decode_4x2_loop_body::<SHIFT_R, STEPS, MIN_OUT, MAX_B, SLACK_B, LEN>(
        body_trim, max_off, starts, s_states, buf, ends, dual,
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x2_loop_at<
    const SHIFT_R: u32,
    const STEPS: usize,
    const MIN_OUT: usize,
    const MAX_B: usize,
    const SLACK_B: usize,
    const LEN: usize,
>(
    level: tiff_simd::SimdLevel,
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    s_states: &mut [u64; 4],
    buf: &mut [u8],
    ends: [usize; 4],
    dual: &[u32; LEN],
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (body_trim, max_off, starts, s_states, buf, ends, dual),
        |(body_trim, max_off, starts, s_states, buf, ends, dual)| {
            decode_4x2_loop_body::<SHIFT_R, STEPS, MIN_OUT, MAX_B, SLACK_B, LEN>(
                body_trim, max_off, starts, s_states, buf, ends, dual,
            );
        },
        |(body_trim, max_off, starts, s_states, buf, ends, dual)| {
            decode_4x2_loop_scalar::<SHIFT_R, STEPS, MIN_OUT, MAX_B, SLACK_B, LEN>(
                body_trim, max_off, starts, s_states, buf, ends, dual,
            );
        },
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_buf_inner(
    body: &[u8],
    starts: [usize; 4],
    poss: &mut [usize; 4],
    buf: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
    dual: &[u32; 2048],
    cs: &mut [u64; 4],
    bcs: &mut [u32; 4],
) {
    decode_4x2_buf_core::<53, 5, 10, 7, 1, 2048>(
        tiff_simd::SimdLevel::detect(),
        body,
        starts,
        poss,
        buf,
        ops,
        ends,
        dual,
        cs,
        bcs,
    );
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x2_buf_core<
    const SHIFT_R: u32,
    const STEPS: usize,
    const MIN_OUT: usize,
    const MAX_B: usize,
    const SLACK_B: usize,
    const LEN: usize,
>(
    level: tiff_simd::SimdLevel,
    body: &[u8],
    starts: [usize; 4],
    poss: &mut [usize; 4],
    buf: &mut [u8],
    ops: &mut [usize; 4],
    ends: [usize; 4],
    dual: &[u32; LEN],
    cs: &mut [u64; 4],
    bcs: &mut [u32; 4],
) {
    let [s0, s1, s2, s3] = starts;
    let [p0, p1, p2, p3] = *poss;
    let [_, _, _, end3] = ends;
    if !(8..=262_152).contains(&body.len())
        || p0 + 8 > body.len()
        || p1 + 8 > body.len()
        || p2 + 8 > body.len()
        || p3 + 8 > body.len()
        || p0 < s0
        || p1 < s1
        || p2 < s2
        || p3 < s3
        || end3 < 2
        || end3 > buf.len()
        || end3 > 131_072
    {
        return;
    }
    let bmax = p0.max(p1).max(p2).max(p3) + 8;
    let body_trim = &body[..bmax];
    let Some(max_off) = body_trim.len().checked_sub(8) else {
        return;
    };
    let mut s_states = [
        ((p0 as u64) << 32) | ((ops[0] as u64) << 14) | u64::from(bcs[0] & 63),
        ((p1 as u64) << 32) | ((ops[1] as u64) << 14) | u64::from(bcs[1] & 63),
        ((p2 as u64) << 32) | ((ops[2] as u64) << 14) | u64::from(bcs[2] & 63),
        ((p3 as u64) << 32) | ((ops[3] as u64) << 14) | u64::from(bcs[3] & 63),
    ];

    decode_4x2_loop_at::<SHIFT_R, STEPS, MIN_OUT, MAX_B, SLACK_B, LEN>(
        level,
        body_trim,
        max_off,
        starts,
        &mut s_states,
        buf,
        ends,
        dual,
    );

    let p0_out = (s_states[0] >> 32) as usize;
    let p1_out = (s_states[1] >> 32) as usize;
    let p2_out = (s_states[2] >> 32) as usize;
    let p3_out = (s_states[3] >> 32) as usize;
    *poss = [p0_out, p1_out, p2_out, p3_out];
    *ops = [
        ((s_states[0] >> 14) & 0x3_FFFF) as usize,
        ((s_states[1] >> 14) & 0x3_FFFF) as usize,
        ((s_states[2] >> 14) & 0x3_FFFF) as usize,
        ((s_states[3] >> 14) & 0x3_FFFF) as usize,
    ];
    *cs = [
        body_trim
            .get(p0_out..p0_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p1_out..p1_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p2_out..p2_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p3_out..p3_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
    ];
    *bcs = [
        (s_states[0] as u32) & 63,
        (s_states[1] as u32) & 63,
        (s_states[2] as u32) & 63,
        (s_states[3] as u32) & 63,
    ];
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_loop_core(
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    states: &mut [u64; 4],
    dst: &mut [u8],
    ends: [usize; 4],
    entries: &[u16; 2048],
) {
    decode_4x1_5step_slice(body_trim, max_off, starts, states, dst, ends, entries);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x1_loop_scalar(
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    states: &mut [u64; 4],
    dst: &mut [u8],
    ends: [usize; 4],
    entries: &[u16; 2048],
) {
    decode_4x1_loop_core(body_trim, max_off, starts, states, dst, ends, entries);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_4x1_loop_at(
    level: tiff_simd::SimdLevel,
    body_trim: &[u8],
    max_off: usize,
    starts: [usize; 4],
    states: &mut [u64; 4],
    dst: &mut [u8],
    ends: [usize; 4],
    entries: &[u16; 2048],
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (body_trim, max_off, starts, states, dst, ends, entries),
        |(body_trim, max_off, starts, states, dst, ends, entries)| {
            decode_4x1_loop_core(body_trim, max_off, starts, states, dst, ends, entries);
        },
        |(body_trim, max_off, starts, states, dst, ends, entries)| {
            decode_4x1_loop_scalar(body_trim, max_off, starts, states, dst, ends, entries);
        },
    );
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_5step_slice(
    body_w: &[u8],
    _max_off: usize,
    starts: [usize; 4],
    states: &mut [u64; 4],
    dst: &mut [u8],
    ends: [usize; 4],
    entries: &[u16; 2048],
) {
    let [s0_start, s1_start, s2_start, s3_start] = starts;
    let [end0, end1, end2, end3] = ends;
    let Some(max_off) = body_w.len().checked_sub(8) else {
        return;
    };
    let mut pos0 = ((states[0] >> 14) & 0x3_FFFF) as usize;
    let mut pos1 = ((states[1] >> 14) & 0x3_FFFF) as usize;
    let mut pos2 = ((states[2] >> 14) & 0x3_FFFF) as usize;
    let mut pos3 = ((states[3] >> 14) & 0x3_FFFF) as usize;
    if end3 < 5
        || end3 > dst.len()
        || end0 > end1
        || end1 > end2
        || end2 > end3
        || pos0 > end0
        || pos1 < end0
        || pos1 > end1
        || pos2 < end1
        || pos2 > end2
        || pos3 < end2
        || pos3 > end3
    {
        return;
    }
    pos1 -= end0;
    pos2 -= end1;
    pos3 -= end2;
    let (out0, rest) = dst[..end3].split_at_mut(end0);
    let (out1, rest) = rest.split_at_mut(end1 - end0);
    let (out2, out3) = rest.split_at_mut(end2 - end1);
    let mut st0 = (states[0] & 63) | (states[0] & !0xFFFF_FFFFu64);
    let mut st1 = (states[1] & 63) | (states[1] & !0xFFFF_FFFFu64);
    let mut st2 = (states[2] & 63) | (states[2] & !0xFFFF_FFFFu64);
    let mut st3 = (states[3] & 63) | (states[3] & !0xFFFF_FFFFu64);
    loop {
        let min_out = (out0.len() - pos0)
            .min(out1.len() - pos1)
            .min(out2.len() - pos2)
            .min(out3.len() - pos3);
        let p0 = (st0 >> 32) as usize;
        let p1 = (st1 >> 32) as usize;
        let p2 = (st2 >> 32) as usize;
        let p3 = (st3 >> 32) as usize;
        let min_in = p0
            .saturating_sub(s0_start)
            .min(p1.saturating_sub(s1_start))
            .min(p2.saturating_sub(s2_start))
            .min(p3.saturating_sub(s3_start));
        if min_out < 5 || min_in < 8 || p0 > max_off || p1 > max_off || p2 > max_off || p3 > max_off
        {
            break;
        }
        let iters = (min_out / 5).min((min_in - 1) / 7);
        let n_bytes = iters * 5;
        let (Some(sl0), Some(sl1), Some(sl2), Some(sl3)) = (
            out0.get_mut(pos0..pos0 + n_bytes),
            out1.get_mut(pos1..pos1 + n_bytes),
            out2.get_mut(pos2..pos2 + n_bytes),
            out3.get_mut(pos3..pos3 + n_bytes),
        ) else {
            break;
        };
        let (c0, _) = sl0.as_chunks_mut::<5>();
        let (c1, _) = sl1.as_chunks_mut::<5>();
        let (c2, _) = sl2.as_chunks_mut::<5>();
        let (c3, _) = sl3.as_chunks_mut::<5>();
        let mut done_bytes = n_bytes;
        for (step_idx, (((ch0, ch1), ch2), ch3)) in c0
            .iter_mut()
            .zip(c1.iter_mut())
            .zip(c2.iter_mut())
            .zip(c3.iter_mut())
            .enumerate()
        {
            macro_rules! refill1 {
                ($st:ident) => {{
                    let adv = (($st as usize) >> 3) & 7;
                    let off = (($st >> 32) as usize).wrapping_sub(adv);
                    if off > max_off {
                        core::hint::cold_path();
                        done_bytes = step_idx * 5;
                        break;
                    }
                    $st = $st.wrapping_sub((adv as u64) << 32) & !0x38u64;
                    u64::from_le_bytes(body_w[off..off + 8].try_into().unwrap())
                        .wrapping_shl($st as u32)
                }};
            }
            let mut r0 = refill1!(st0);
            let mut r1 = refill1!(st1);
            let mut r2 = refill1!(st2);
            let mut r3 = refill1!(st3);

            let e0 = entries[(r0 >> 53) as usize];
            let e1 = entries[(r1 >> 53) as usize];
            let e2 = entries[(r2 >> 53) as usize];
            let e3 = entries[(r3 >> 53) as usize];
            r0 = r0.wrapping_shl(u32::from(e0));
            r1 = r1.wrapping_shl(u32::from(e1));
            r2 = r2.wrapping_shl(u32::from(e2));
            r3 = r3.wrapping_shl(u32::from(e3));
            let mut w0 = u64::from(e0 >> 8);
            let mut w1 = u64::from(e1 >> 8);
            let mut w2 = u64::from(e2 >> 8);
            let mut w3 = u64::from(e3 >> 8);
            st0 = st0.wrapping_add(u64::from(e0 as u8));
            st1 = st1.wrapping_add(u64::from(e1 as u8));
            st2 = st2.wrapping_add(u64::from(e2 as u8));
            st3 = st3.wrapping_add(u64::from(e3 as u8));

            let e0 = entries[(r0 >> 53) as usize];
            let e1 = entries[(r1 >> 53) as usize];
            let e2 = entries[(r2 >> 53) as usize];
            let e3 = entries[(r3 >> 53) as usize];
            r0 = r0.wrapping_shl(u32::from(e0));
            r1 = r1.wrapping_shl(u32::from(e1));
            r2 = r2.wrapping_shl(u32::from(e2));
            r3 = r3.wrapping_shl(u32::from(e3));
            w0 |= u64::from(e0 & 0xFF00);
            w1 |= u64::from(e1 & 0xFF00);
            w2 |= u64::from(e2 & 0xFF00);
            w3 |= u64::from(e3 & 0xFF00);
            st0 = st0.wrapping_add(u64::from(e0 as u8));
            st1 = st1.wrapping_add(u64::from(e1 as u8));
            st2 = st2.wrapping_add(u64::from(e2 as u8));
            st3 = st3.wrapping_add(u64::from(e3 as u8));

            let e0 = entries[(r0 >> 53) as usize];
            let e1 = entries[(r1 >> 53) as usize];
            let e2 = entries[(r2 >> 53) as usize];
            let e3 = entries[(r3 >> 53) as usize];
            r0 = r0.wrapping_shl(u32::from(e0));
            r1 = r1.wrapping_shl(u32::from(e1));
            r2 = r2.wrapping_shl(u32::from(e2));
            r3 = r3.wrapping_shl(u32::from(e3));
            w0 |= u64::from(e0 & 0xFF00) << 8;
            w1 |= u64::from(e1 & 0xFF00) << 8;
            w2 |= u64::from(e2 & 0xFF00) << 8;
            w3 |= u64::from(e3 & 0xFF00) << 8;
            st0 = st0.wrapping_add(u64::from(e0 as u8));
            st1 = st1.wrapping_add(u64::from(e1 as u8));
            st2 = st2.wrapping_add(u64::from(e2 as u8));
            st3 = st3.wrapping_add(u64::from(e3 as u8));

            let e0 = entries[(r0 >> 53) as usize];
            let e1 = entries[(r1 >> 53) as usize];
            let e2 = entries[(r2 >> 53) as usize];
            let e3 = entries[(r3 >> 53) as usize];
            r0 = r0.wrapping_shl(u32::from(e0));
            r1 = r1.wrapping_shl(u32::from(e1));
            r2 = r2.wrapping_shl(u32::from(e2));
            r3 = r3.wrapping_shl(u32::from(e3));
            w0 |= u64::from(e0 & 0xFF00) << 16;
            w1 |= u64::from(e1 & 0xFF00) << 16;
            w2 |= u64::from(e2 & 0xFF00) << 16;
            w3 |= u64::from(e3 & 0xFF00) << 16;
            st0 = st0.wrapping_add(u64::from(e0 as u8));
            st1 = st1.wrapping_add(u64::from(e1 as u8));
            st2 = st2.wrapping_add(u64::from(e2 as u8));
            st3 = st3.wrapping_add(u64::from(e3 as u8));

            let e0 = entries[(r0 >> 53) as usize];
            let e1 = entries[(r1 >> 53) as usize];
            let e2 = entries[(r2 >> 53) as usize];
            let e3 = entries[(r3 >> 53) as usize];
            w0 |= u64::from(e0 & 0xFF00) << 24;
            w1 |= u64::from(e1 & 0xFF00) << 24;
            w2 |= u64::from(e2 & 0xFF00) << 24;
            w3 |= u64::from(e3 & 0xFF00) << 24;
            st0 = st0.wrapping_add(u64::from(e0 as u8));
            st1 = st1.wrapping_add(u64::from(e1 as u8));
            st2 = st2.wrapping_add(u64::from(e2 as u8));
            st3 = st3.wrapping_add(u64::from(e3 as u8));

            ch0[..4].copy_from_slice(&(w0 as u32).to_le_bytes());
            ch0[4] = (w0 >> 32) as u8;
            ch1[..4].copy_from_slice(&(w1 as u32).to_le_bytes());
            ch1[4] = (w1 >> 32) as u8;
            ch2[..4].copy_from_slice(&(w2 as u32).to_le_bytes());
            ch2[4] = (w2 >> 32) as u8;
            ch3[..4].copy_from_slice(&(w3 as u32).to_le_bytes());
            ch3[4] = (w3 >> 32) as u8;
        }
        pos0 += done_bytes;
        pos1 += done_bytes;
        pos2 += done_bytes;
        pos3 += done_bytes;
        if done_bytes < n_bytes {
            break;
        }
    }
    states[0] = (st0 & !0xFFFF_FFFFu64) | (st0 & 63) | ((pos0 as u64) << 14);
    states[1] = (st1 & !0xFFFF_FFFFu64) | (st1 & 63) | (((end0 + pos1) as u64) << 14);
    states[2] = (st2 & !0xFFFF_FFFFu64) | (st2 & 63) | (((end1 + pos2) as u64) << 14);
    states[3] = (st3 & !0xFFFF_FFFFu64) | (st3 & 63) | (((end2 + pos3) as u64) << 14);
}

#[cfg(test)]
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
    decode_4x1_buf_at(
        tiff_simd::SimdLevel::detect(),
        body,
        starts,
        poss,
        dst,
        ops,
        ends,
        entries,
        cs,
        bcs,
    );
}

#[allow(clippy::too_many_arguments, clippy::inline_always)]
#[inline(always)]
fn decode_4x1_buf_at(
    level: tiff_simd::SimdLevel,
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
    if !(8..=262_152).contains(&body.len())
        || p0 + 8 > body.len()
        || p1 + 8 > body.len()
        || p2 + 8 > body.len()
        || p3 + 8 > body.len()
        || p0 < s0
        || p1 < s1
        || p2 < s2
        || p3 < s3
        || end0 > end1
        || end1 > end2
        || end2 > end3
        || end3 < 4
        || end3 > dst.len()
        || end3 > 131_072
    {
        return;
    }
    let bmax = p0.max(p1).max(p2).max(p3) + 8;
    let body_trim = &body[..bmax];
    let Some(max_off) = body_trim.len().checked_sub(8) else {
        return;
    };
    let mut states = [
        ((p0 as u64) << 32) | ((ops[0] as u64) << 14) | u64::from(bcs[0] & 63),
        ((p1 as u64) << 32) | ((ops[1] as u64) << 14) | u64::from(bcs[1] & 63),
        ((p2 as u64) << 32) | ((ops[2] as u64) << 14) | u64::from(bcs[2] & 63),
        ((p3 as u64) << 32) | ((ops[3] as u64) << 14) | u64::from(bcs[3] & 63),
    ];

    decode_4x1_loop_at(
        level,
        body_trim,
        max_off,
        starts,
        &mut states,
        dst,
        ends,
        entries,
    );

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
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p1_out..p1_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p2_out..p2_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
        body_trim
            .get(p3_out..p3_out + 8)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes),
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

        while idx >= 5 {
            let end = idx;
            let nchunks = (idx / 5).min(288);
            let nbytes = nchunks * 5;
            idx -= nbytes;
            for chunk_bytes in src[idx..end].rchunks_exact(5) {
                let p0 = self.packed[usize::from(chunk_bytes[4])];
                let p1 = self.packed[usize::from(chunk_bytes[3])];
                let p2 = self.packed[usize::from(chunk_bytes[2])];
                let p3 = self.packed[usize::from(chunk_bytes[1])];
                let p4 = self.packed[usize::from(chunk_bytes[0])];
                let n0 = p0 >> 16;
                let n1 = p1 >> 16;
                let n2 = p2 >> 16;
                let n3 = p3 >> 16;
                let n4 = p4 >> 16;
                let n01 = n0 + n1;
                let n012 = n01 + n2;
                let n0123 = n012 + n3;
                let c01234 = u64::from(p0 & 0xFFFF)
                    | (u64::from(p1 & 0xFFFF) << n0)
                    | (u64::from(p2 & 0xFFFF) << n01)
                    | (u64::from(p3 & 0xFFFF) << n012)
                    | (u64::from(p4 & 0xFFFF) << n0123);
                bit_buf |= c01234 << bit_count;
                bit_count += n0123 + n4;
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
    #[allow(clippy::too_many_arguments)]
    fn compress_1_stream_tail(
        &self,
        src: &[u8],
        mut idx: usize,
        mut wp: usize,
        mut bb: u64,
        mut bc: u32,
        dst: &mut [u8],
        lim: usize,
    ) -> usize {
        while bc >= 8 {
            if wp < dst.len() {
                dst[wp] = (bb & 0xFF) as u8;
            }
            wp += 1;
            bb >>= 8;
            bc -= 8;
        }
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
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn compress_1_stream_4step(&self, src: &[u8], out: &mut [u8]) -> usize {
        if src.is_empty() {
            out[0] = 1;
            return 1;
        }
        if out.len() < 8 {
            return 0;
        }
        let lim = out.len() - 8;
        let out = &mut out[..lim + 8];
        let mut wp = 0usize;
        let mut bb = 0u64;
        let mut bc = 0u32;
        let mut idx = src.len();
        let quints = idx / 5;
        if quints > 0 {
            let nbytes = quints * 5;
            idx -= nbytes;
            let (chunks, _) = src[idx..idx + nbytes].as_chunks::<5>();
            for ch in chunks.iter().rev() {
                let p0 = self.packed[usize::from(ch[4])];
                let p1 = self.packed[usize::from(ch[3])];
                let p2 = self.packed[usize::from(ch[2])];
                let p3 = self.packed[usize::from(ch[1])];
                let p4 = self.packed[usize::from(ch[0])];
                let n0 = p0 >> 16;
                let n1 = p1 >> 16;
                let n2 = p2 >> 16;
                let n3 = p3 >> 16;
                let n4 = p4 >> 16;
                let n01 = n0 + n1;
                let n012 = n01 + n2;
                let n0123 = n012 + n3;
                let c01234 = u64::from(p0 & 0xFFFF)
                    | (u64::from(p1 & 0xFFFF) << n0)
                    | (u64::from(p2 & 0xFFFF) << n01)
                    | (u64::from(p3 & 0xFFFF) << n012)
                    | (u64::from(p4 & 0xFFFF) << n0123);
                bb |= c01234 << bc;
                bc += n0123 + n4;
                let wi = wp.min(lim);
                out[wi..wi + 8].copy_from_slice(&bb.to_le_bytes());
                wp += (bc >> 3) as usize;
                bb >>= bc & !7;
                bc &= 7;
            }
        }
        self.compress_1_stream_tail(src, idx, wp, bb, bc, out, lim)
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
        let len_a = self.compress_1_stream_4step(a, out_a);
        let len_b = self.compress_1_stream_4step(b, out_b);
        (len_a, len_b)
    }

    #[cfg(test)]
    #[inline(never)]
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
        if src.len() >= 1024 {
            let seg = src.len().div_ceil(4);
            let stride = seg * 2 + 64;
            let need = stride * 2;
            if scratch.len() < need {
                scratch.resize(need, 0);
            }
            let jump_pos = out.len();
            out.resize(jump_pos + 6, 0);
            let (buf0, buf1) = scratch[..need].split_at_mut(stride);
            let (l0, l1) =
                self.compress_2_streams_pair(&src[..seg], &src[seg..seg * 2], buf0, buf1);
            out.extend_from_slice(&buf0[..l0]);
            out.extend_from_slice(&buf1[..l1]);
            let (l2, l3) =
                self.compress_2_streams_pair(&src[seg * 2..seg * 3], &src[seg * 3..], buf0, buf1);
            out.extend_from_slice(&buf0[..l2]);
            out.extend_from_slice(&buf1[..l3]);
            let j0 = u16::try_from(l0).map_err(|_| Error::InputTooLarge)?;
            let j1 = u16::try_from(l1).map_err(|_| Error::InputTooLarge)?;
            let j2 = u16::try_from(l2).map_err(|_| Error::InputTooLarge)?;
            out[jump_pos..jump_pos + 2].copy_from_slice(&j0.to_le_bytes());
            out[jump_pos + 2..jump_pos + 4].copy_from_slice(&j1.to_le_bytes());
            out[jump_pos + 4..jump_pos + 6].copy_from_slice(&j2.to_le_bytes());
            return Ok(());
        }
        if scratch.len() < 2056 {
            scratch.resize(2056, 0);
        }
        let local: &mut [u8; 2056] = (&mut scratch[..2056]).try_into().unwrap();
        self.compress_4_stream_with_buf(src, out, local)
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
        if src.len() >= 1024 {
            let mut scratch = Vec::new();
            return self.compress_4_stream_parallel(src, out, &mut scratch);
        }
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

#[cfg(test)]
mod scalar_tests {
    use super::*;

    #[test]
    fn huffman_scalar_paths_dual_4x2_and_compress4() {
        // Dyadic symbol counts reaching weight=1..11 so table_log=11, min_bits=1 -> dual min_bits==1 branch.
        let mut counts = [0u32; 256];
        let mut w = 1u32;
        for (i, slot) in counts.iter_mut().take(12).enumerate() {
            *slot = w;
            if i > 0 {
                w <<= 1;
            }
        }
        let ctable = HuffmanCTable::from_counts(&counts).unwrap();
        let mut hdr = Vec::new();
        ctable.write_description(&mut hdr);

        let mut tbl_scalar = HuffmanTable::empty();
        let mut fse_scratch = FseTable::empty();
        let mut weights_scratch = Vec::new();
        let used = tbl_scalar
            .decode_description_into_at(
                tiff_simd::SimdLevel::Scalar,
                &hdr,
                &mut fse_scratch,
                &mut weights_scratch,
            )
            .unwrap();
        assert_eq!(used, hdr.len());

        let mut tbl_avx = HuffmanTable::empty();
        tbl_avx
            .decode_description_into_at(
                tiff_simd::SimdLevel::detect(),
                &hdr,
                &mut fse_scratch,
                &mut weights_scratch,
            )
            .unwrap();
        assert_eq!(tbl_scalar, tbl_avx);

        // Prepare dual under both Scalar and Avx2 + idempotent second call.
        tbl_scalar.prepare_dual_at(tiff_simd::SimdLevel::Scalar);
        tbl_scalar.prepare_dual_at(tiff_simd::SimdLevel::Scalar);
        tbl_avx.prepare_dual_at(tiff_simd::SimdLevel::detect());

        // Exercise reset_from_ranks_at under Scalar as well.
        let mut tbl_ranks = HuffmanTable::empty();
        let mut fake_weights = [0u8; 4];
        fake_weights[0] = 2;
        fake_weights[1] = 1;
        fake_weights[2] = 1;
        let mut ranks = [0u32; 13];
        ranks[1] = 2;
        ranks[2] = 1;
        tbl_ranks.reset_from_ranks_at(tiff_simd::SimdLevel::Scalar, &fake_weights, &ranks, 2, 2);

        // Compress + decompress 1-stream & 4-stream (including dual 4x2_scalar & >131K slice/padded).
        let src: Vec<u8> = (0..1024).map(|i| (i % 12) as u8).collect();
        let mut comp1 = Vec::new();
        ctable.compress_1_stream(&src, &mut comp1);
        let mut dec1 = vec![0u8; src.len()];
        let mut br1_s = BitReaderRev::new(&comp1).unwrap();
        tbl_scalar
            .decode_1_stream_at(tiff_simd::SimdLevel::Scalar, &mut br1_s, &mut dec1)
            .unwrap();
        assert_eq!(dec1, src);
        let mut dec1_fast = vec![0u8; src.len()];
        let mut br1_a = BitReaderRev::new(&comp1).unwrap();
        tbl_avx
            .decode_1_stream_at(tiff_simd::SimdLevel::detect(), &mut br1_a, &mut dec1_fast)
            .unwrap();
        assert_eq!(dec1_fast, src);

        // 4-stream compress under Scalar + 4-stream decompress under Scalar (dual 4x2_scalar).
        let mut comp4_scalar = Vec::new();
        let mut cscratch = vec![0u8; 4096];
        let seg = src.len().div_ceil(4);
        let stride = seg + 16;
        let need = stride * 4;
        let sizes = ctable.compress_4_stream_at(
            tiff_simd::SimdLevel::Scalar,
            &src,
            seg,
            stride,
            need,
            &mut comp4_scalar,
            &mut cscratch,
        );
        assert!(sizes.0 > 0);
        let mut comp4 = Vec::new();
        ctable.compress_4_stream(&src, &mut comp4).unwrap();
        let mut dec4 = vec![0u8; src.len()];
        tbl_scalar
            .decompress_4_stream_impl_at(tiff_simd::SimdLevel::Scalar, &comp4, src.len(), &mut dec4)
            .unwrap();
        assert_eq!(dec4, src);

        // Small buffer (< 131_076) vs >= 131_076 padded buffer for 4x1 & DstTooSmall / corruption.
        assert!(
            tbl_scalar
                .decompress_4_stream_impl_at(
                    tiff_simd::SimdLevel::Scalar,
                    &comp4,
                    src.len(),
                    &mut dec4[..src.len() - 1],
                )
                .is_err()
        );
        assert!(
            tbl_scalar
                .decompress_4_stream_impl_at(
                    tiff_simd::SimdLevel::Scalar,
                    &comp4[..5],
                    src.len(),
                    &mut dec4,
                )
                .is_err()
        );
        let mut huge_out = vec![0u8; 131_076];
        let _ = tbl_avx.decompress_4_stream_impl_at(
            tiff_simd::SimdLevel::Scalar,
            &comp4,
            src.len(),
            &mut huge_out,
        );
        assert_eq!(huge_out[..src.len()], src);

        // Tiny-segment 4-stream cases (seg == 0 -> segments 0..=2 empty, seg 3 non-empty).
        let mut tiny4 = Vec::new();
        let tsizes = ctable.compress_4_stream_at(
            tiff_simd::SimdLevel::Scalar,
            &src[..3],
            0,
            32,
            128,
            &mut tiny4,
            &mut cscratch,
        );
        assert!(tsizes.3 > 0);

        // Description decode error paths under Scalar.
        assert!(
            tbl_scalar
                .decode_description_into_at(
                    tiff_simd::SimdLevel::Scalar,
                    &[],
                    &mut fse_scratch,
                    &mut weights_scratch,
                )
                .is_err()
        );
        assert!(
            tbl_scalar
                .decode_description_into_at(
                    tiff_simd::SimdLevel::Scalar,
                    &[1u8, 0],
                    &mut fse_scratch,
                    &mut weights_scratch,
                )
                .is_err()
        );
        assert!(
            tbl_scalar
                .decode_description_into_at(
                    tiff_simd::SimdLevel::Scalar,
                    &[5u8, 0],
                    &mut fse_scratch,
                    &mut weights_scratch,
                )
                .is_err()
        );
        assert!(
            tbl_scalar
                .decode_description_into_at(
                    tiff_simd::SimdLevel::Scalar,
                    &[128u8],
                    &mut fse_scratch,
                    &mut weights_scratch,
                )
                .is_err()
        );

        // Cover prepare_dual_at with table_log=11, min_bits=1 (huffman.rs:454).
        let mut tbl_11 = HuffmanTable::empty();
        let w11 = [11u8, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1];
        let r11 = [0u32, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0];
        tbl_11.reset_from_ranks_at(tiff_simd::SimdLevel::Scalar, &w11, &r11, 11, 11);
        tbl_11.prepare_dual_at(tiff_simd::SimdLevel::Scalar);

        // Cover decode_4x2_buf_inner & decode_4x1_buf_inner early guards & iters==0 branches.
        let body16 = [0xAAu8; 32];
        let mut buf_vec = vec![0u8; 131_076];
        let buf_huge: &mut [u8; 131_076] = buf_vec.as_mut_slice().try_into().unwrap();
        let dual_z = [0u32; 2048];
        let ents_z = [0u16; 2048];
        let mut cs_z = [0u64; 4];
        let mut bcs_z = [0u32; 4];
        let mut poss_bad = [10usize, 10, 10, 10];
        let mut ops_ok = [0usize, 100, 200, 300];
        decode_4x2_buf_inner(
            &body16[..4],
            [0, 8, 16, 24],
            &mut poss_bad,
            buf_huge,
            &mut ops_ok,
            [100, 200, 300, 400],
            &dual_z,
            &mut cs_z,
            &mut bcs_z,
        );
        let mut poss_iters0 = [1usize, 9, 17, 25];
        decode_4x2_buf_inner(
            &body16,
            [0, 8, 16, 24],
            &mut poss_iters0,
            buf_huge,
            &mut ops_ok,
            [100, 200, 300, 400],
            &dual_z,
            &mut cs_z,
            &mut bcs_z,
        );
        let mut ops_over = [101usize, 100, 200, 300];
        decode_4x2_buf_inner(
            &body16,
            [0, 8, 16, 24],
            &mut [8usize, 16, 24, 24],
            buf_huge,
            &mut ops_over,
            [100, 200, 300, 400],
            &dual_z,
            &mut cs_z,
            &mut bcs_z,
        );
        let mut poss_q_low = [0usize, 8, 16, 24];
        decode_4x2_buf_inner(
            &body16,
            [0, 8, 16, 24],
            &mut poss_q_low,
            buf_huge,
            &mut ops_ok,
            [100, 200, 300, 400],
            &dual_z,
            &mut cs_z,
            &mut bcs_z,
        );

        let mut dst_small = [0u8; 400];
        decode_4x1_buf_inner(
            &body16[..4],
            [0, 8, 16, 24],
            &mut poss_bad,
            &mut dst_small,
            &mut ops_ok,
            [100, 200, 300, 400],
            &ents_z,
            &mut cs_z,
            &mut bcs_z,
        );
        for d_buf in [&mut buf_huge[..], &mut dst_small[..]] {
            let mut p0 = [1usize, 9, 17, 25];
            let mut o0 = [0usize, 100, 200, 300];
            decode_4x1_buf_inner(
                &body16,
                [0, 8, 16, 24],
                &mut p0,
                d_buf,
                &mut o0,
                [100, 200, 300, 400],
                &ents_z,
                &mut cs_z,
                &mut bcs_z,
            );
            let mut oo = [101usize, 100, 200, 300];
            decode_4x1_buf_inner(
                &body16,
                [0, 8, 16, 24],
                &mut [8usize, 16, 24, 24],
                d_buf,
                &mut oo,
                [100, 200, 300, 400],
                &ents_z,
                &mut cs_z,
                &mut bcs_z,
            );
            let mut pq = [0usize, 8, 16, 24];
            decode_4x1_buf_inner(
                &body16,
                [0, 8, 16, 24],
                &mut pq,
                d_buf,
                &mut o0,
                [100, 200, 300, 400],
                &ents_z,
                &mut cs_z,
                &mut bcs_z,
            );
            let mut ps = [8usize, 16, 24, 24];
            let mut oe = [99usize, 199, 299, 399];
            decode_4x1_buf_inner(
                &body16,
                [0, 8, 16, 24],
                &mut ps,
                d_buf,
                &mut oe,
                [100, 200, 300, 400],
                &ents_z,
                &mut cs_z,
                &mut bcs_z,
            );

            // Cover prepare_dual span1==1 (11-bit symbol), decode_description rank_counts[1]==0 error, and parallel len<6 error.
            let mut h11 =
                HuffmanTable::from_weights(&[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1]).unwrap();
            h11.prepare_dual();
            assert!(HuffmanTable::decode_description(&[129, 0x22]).is_err());
            let hc = HuffmanCTable::from_counts(&{
                let mut c = [0u32; 256];
                c[0] = 4;
                c[1] = 4;
                c
            })
            .unwrap();
            let mut p_out = Vec::new();
            let mut p_scr = Vec::new();
            assert!(
                hc.compress_4_stream_parallel(&[0; 3], &mut p_out, &mut p_scr)
                    .is_err()
            );

            let mut ht_empty = HuffmanTable::empty();
            assert!(
                ht_empty
                    .decompress_1_stream_into(&[1], &mut [0u8; 1])
                    .is_err()
            );
            assert!(
                ht_empty
                    .decompress_4_stream(&[1, 0, 1, 0, 1, 0, 1, 1, 1, 1], 4, &mut p_out)
                    .is_err()
            );
            assert!(HuffmanTable::decode_description(&[4, 0xFF, 0xFF, 0xFF, 0xFF]).is_err());
            let mut p_bad_tail = vec![9, 0, 9, 0, 9, 0];
            for _ in 0..4 {
                p_bad_tail
                    .extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]);
            }
            let ht2 = HuffmanTable::from_weights(&[1, 1]).unwrap();
            let mut tail_out = Vec::new();
            assert!(
                ht2.decompress_4_stream(&p_bad_tail, 280, &mut tail_out)
                    .is_err()
            );
            tail_out.resize(280, 0);
            assert!(
                ht2.decompress_4_stream_impl_at(
                    tiff_simd::SimdLevel::Scalar,
                    &p_bad_tail,
                    280,
                    &mut tail_out
                )
                .is_err()
            );
            ht_empty.reset_from_ranks_at(
                tiff_simd::SimdLevel::Scalar,
                &[1, 1],
                &[0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                1,
                1,
            );
            assert!(ht_empty.entries.len() == 2048);

            // Cover min_bits == 6 (dual4k 12-bit 2-symbol table) under both Scalar and detect().
            let mut c64 = [0u32; 256];
            for slot in c64.iter_mut().take(64) {
                *slot = 100;
            }
            let hc64 = HuffmanCTable::from_counts(&c64).unwrap();
            let mut d64 = Vec::new();
            assert!(hc64.write_description(&mut d64));
            let (mut ht64, _) = HuffmanTable::decode_description(&d64).unwrap();
            assert_eq!(ht64.min_bits(), 6);
            ht64.prepare_dual_at(tiff_simd::SimdLevel::Scalar);
            assert_eq!(ht64.dual_bits, 12);
            let src64: Vec<u8> = (0..4096usize).map(|i| (i & 63) as u8).collect();
            let mut c64_stream = Vec::new();
            hc64.compress_4_stream(&src64, &mut c64_stream).unwrap();
            let mut out64 = vec![0u8; 131_076];
            ht64.decompress_4_stream_impl_at(
                tiff_simd::SimdLevel::Scalar,
                &c64_stream,
                src64.len(),
                &mut out64,
            )
            .unwrap();
            assert_eq!(&out64[..src64.len()], &src64[..]);
            let mut ht64_v3 = HuffmanTable::decode_description(&d64).unwrap().0;
            ht64_v3.prepare_dual();
            out64[..src64.len()].fill(0);
            ht64_v3
                .decompress_4_stream_padded(&c64_stream, src64.len(), &mut out64)
                .unwrap();
            assert_eq!(&out64[..src64.len()], &src64[..]);

            // Cover min_bits 3..=6 + STEPS=4/5/2 in decode_4x2_buf_slice (<131_076), decode_4x1_5step_slice,
            // decode_stream_fast with dual_bits==12 (901-904), TailDual::D12 (1175-1186), and 1-stream tail.
            for nsym in [8usize, 16, 32, 64, 160] {
                let mut cs = [0u32; 256];
                for (idx, slot) in cs.iter_mut().take(nsym).enumerate() {
                    *slot = if nsym == 160 {
                        100 + (idx as u32 & 7)
                    } else {
                        100
                    };
                }
                let hc_n = HuffmanCTable::from_counts(&cs).unwrap();
                let mut d_n = Vec::new();
                assert!(hc_n.write_description(&mut d_n));
                let (ht_raw, _) = HuffmanTable::decode_description(&d_n).unwrap();
                let (mut ht_dual, _) = HuffmanTable::decode_description(&d_n).unwrap();
                let _ = ht_raw.should_use_dual_for(128);
                let _ = ht_raw.should_use_dual_for(4096);
                let _ = ht_raw.should_use_dual_for(65536);
                ht_dual.prepare_dual_at(tiff_simd::SimdLevel::Scalar);
                ht_dual.prepare_dual_at(tiff_simd::SimdLevel::detect());

                let src_n: Vec<u8> = (0..4096usize).map(|i| (i % nsym) as u8).collect();
                let mut c1_n = Vec::new();
                hc_n.compress_1_stream(&src_n, &mut c1_n);
                let mut c4_n = Vec::new();
                hc_n.compress_4_stream(&src_n, &mut c4_n).unwrap();
                for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
                    let mut d1 = vec![0u8; src_n.len()];
                    let mut br1 = BitReaderRev::new(&c1_n).unwrap();
                    ht_dual.decode_1_stream_at(lvl, &mut br1, &mut d1).unwrap();
                    assert_eq!(d1, src_n);

                    for tbl_ref in [&ht_raw, &ht_dual] {
                        let mut d4 = vec![0u8; src_n.len()];
                        tbl_ref
                            .decompress_4_stream_impl_at(lvl, &c4_n, src_n.len(), &mut d4)
                            .unwrap();
                        assert_eq!(d4, src_n);
                    }
                }
                // Short 4-stream (20..28B) + short 1-stream tail (1..=8B).
                for len_s in [1usize, 3, 7, 8, 20, 28, 36] {
                    let mut s1 = Vec::new();
                    hc_n.compress_1_stream(&src_n[..len_s], &mut s1);
                    let mut d1s = vec![0u8; len_s];
                    let mut brs = BitReaderRev::new(&s1).unwrap();
                    ht_dual
                        .decode_1_stream_at(tiff_simd::SimdLevel::Scalar, &mut brs, &mut d1s)
                        .unwrap();
                    assert_eq!(d1s, src_n[..len_s]);
                    if len_s >= 4 {
                        let mut s4 = Vec::new();
                        hc_n.compress_4_stream(&src_n[..len_s], &mut s4).unwrap();
                        let mut d4s = vec![0u8; len_s];
                        ht_dual
                            .decompress_4_stream_impl_at(
                                tiff_simd::SimdLevel::Scalar,
                                &s4,
                                len_s,
                                &mut d4s,
                            )
                            .unwrap();
                        assert_eq!(d4s, src_n[..len_s]);
                    }
                }
            }

            // 11-bit Huffman (max_bits=11, STEPS=2) on <131_076 + >64KB stream overflow error.
            let mut c11 = [0u32; 256];
            for (i, slot) in c11.iter_mut().enumerate().take(12usize) {
                *slot = 1u32 << i.min(10);
            }
            c11[0] = 1;
            c11[1] = 1;
            let hc11 = HuffmanCTable::from_counts(&c11).unwrap();
            let mut d11 = Vec::new();
            assert!(hc11.write_description(&mut d11));
            let (ht11_raw, _) = HuffmanTable::decode_description(&d11).unwrap();
            let (mut ht11_dual, _) = HuffmanTable::decode_description(&d11).unwrap();
            ht11_dual.prepare_dual();
            let src11: Vec<u8> = (0..4096usize)
                .map(|i| if i % 16 == 0 { 0 } else { ((i % 11) + 1) as u8 })
                .collect();
            let mut c4_11 = Vec::new();
            hc11.compress_4_stream(&src11, &mut c4_11).unwrap();
            for lvl in [tiff_simd::SimdLevel::detect(), tiff_simd::SimdLevel::Scalar] {
                for t in [&ht11_raw, &ht11_dual] {
                    let mut out_s = vec![0u8; src11.len()];
                    t.decompress_4_stream_impl_at(lvl, &c4_11, src11.len(), &mut out_s)
                        .unwrap();
                    assert_eq!(out_s, src11);
                    let mut out_h = vec![0u8; 131_076];
                    t.decompress_4_stream_padded(&c4_11, src11.len(), &mut out_h)
                        .unwrap();
                    assert_eq!(&out_h[..src11.len()], &src11[..]);
                }
            }
            let ovf_11 = vec![0u8; 4 * 50_000];
            let mut ovf_out = Vec::new();
            let mut ovf_scr = Vec::new();
            assert!(hc11.compress_4_stream(&ovf_11, &mut ovf_out).is_err());
            assert!(
                hc11.compress_4_stream_parallel(&ovf_11, &mut ovf_out, &mut ovf_scr)
                    .is_err()
            );
            let mut lit_hdr_4k = Vec::new();
            write_raw_or_rle_literals_header(&mut lit_hdr_4k, false, 4096);
            write_raw_or_rle_literals_header(&mut lit_hdr_4k, true, 4096);
        }
    }
}
