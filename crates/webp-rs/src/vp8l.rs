// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Lossless `VP8L` WebP encoder and decoder (canonical prefix codes, spatial/cross-color/
//! subtract-green/palette transforms, LZ77 + 2D distance mapping, color cache, and `exact` mode).

use crate::error::{Result, WebpError};

const VP8L_SIGNATURE: u8 = 0x2F;
const MAX_HUFFMAN_BITS: usize = 15;
const ROOT_BITS: usize = 8;
const ROOT_SIZE: usize = 1 << ROOT_BITS;
const NUM_LITERAL_CODES: usize = 256;
const NUM_LENGTH_CODES: usize = 24;
const NUM_DISTANCE_CODES: usize = 40;
const ARGB_BLACK: u32 = 0xFF00_0000;
const COLOR_CACHE_HASH_MUL: u32 = 0x1E35_A7BD;

type PrecompTokens = Option<(Vec<(EncodedToken, u16)>, Option<MetaClusters>)>;

#[allow(clippy::cast_precision_loss)]
#[inline]
const fn u64_to_f64(v: u64) -> f64 {
    v as f64
}

const CODE_LENGTH_CODE_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Canonical 120-entry 2D `(dx, dy)` distance mapping table from the WebP Lossless Specification.
const DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// Basic metadata parsed from a `VP8L` lossless bitstream header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8lHeaderInfo {
    /// Image width in pixels (`1..=16_384`).
    pub width: u32,
    /// Image height in pixels (`1..=16_384`).
    pub height: u32,
    /// Whether the bitstream signals an alpha channel (`alpha_is_used` flag).
    pub has_alpha: bool,
}

/// Configuration for `VP8L` lossless encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp8lEncodeConfig {
    /// Compression effort level (`0..=9`, where `0` is fastest and `9` is densest; default `6`).
    pub level: u8,
    /// If `true`, preserve RGB values where `alpha == 0` (`TIFFTAG_WEBP_LOSSLESS_EXACT = 1`).
    /// If `false`, zero RGB where `alpha == 0` to improve compression.
    pub exact: bool,
}

impl Default for Vp8lEncodeConfig {
    fn default() -> Self {
        Self {
            level: 6,
            exact: false,
        }
    }
}

#[derive(Clone, Copy)]
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
    pad_bytes: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
            pad_bytes: 0,
        };
        r.fill_to_56();
        r
    }

    #[inline]
    fn fill_to_56_fast(&mut self) {
        let p = self.pos;
        let w = u64::from_le_bytes([
            self.data[p],
            self.data[p + 1],
            self.data[p + 2],
            self.data[p + 3],
            self.data[p + 4],
            self.data[p + 5],
            self.data[p + 6],
            self.data[p + 7],
        ]);
        let b = self.bits;
        self.buf |= w << b;
        self.pos = p + (7 - usize::from(b >> 3));
        self.bits = b | 0x38;
    }

    #[inline]
    fn fill_to_56(&mut self) {
        if self.bits < 56 && self.pos + 8 <= self.data.len() {
            self.fill_to_56_fast();
        }
    }

    #[cold]
    fn fill_tail(&mut self, needed: u8) {
        while self.bits < needed {
            let b = if self.pos < self.data.len() {
                let v = self.data[self.pos];
                self.pos += 1;
                v
            } else {
                self.pad_bytes = self.pad_bytes.saturating_add(1);
                0
            };
            self.buf |= u64::from(b) << self.bits;
            self.bits += 8;
        }
    }

    #[inline]
    fn ensure_bits(&mut self, needed: u8) {
        if self.bits < needed {
            if self.pos + 8 <= self.data.len() {
                self.fill_to_56_fast();
            } else {
                self.fill_tail(needed);
            }
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32> {
        debug_assert!(n > 0 && n <= 32);
        self.ensure_bits(n);
        if self.pad_bytes != 0 {
            let real_bits = self.bits.saturating_sub(self.pad_bytes.saturating_mul(8));
            if real_bits < n {
                return Err(WebpError::InvalidBitstream("truncated VP8L bitstream"));
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn consume_fast(&mut self, n: u8) -> Result<()> {
        if self.pad_bytes != 0 {
            let real_bits = self.bits.saturating_sub(self.pad_bytes.saturating_mul(8));
            if real_bits < n {
                return Err(WebpError::InvalidBitstream("truncated VP8L bitstream"));
            }
        }
        self.buf >>= n;
        self.bits -= n;
        Ok(())
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u8) {
        if n == 0 {
            return;
        }
        self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

#[derive(Debug, Clone)]
struct PrefixCode {
    table: Box<[u32]>,
    mask: u32,
    single: u16,
    has_single: bool,
    max_bits: u8,
}

pub(crate) struct Vp8lMemBudget {
    pub(crate) rem_bytes: usize,
    pub(crate) max_single: usize,
}

impl Vp8lMemBudget {
    pub(crate) fn new(
        max_pixels: u64,
        max_memory_bytes: Option<usize>,
        max_single_alloc_bytes: Option<usize>,
    ) -> Self {
        let single_cap = max_single_alloc_bytes.unwrap_or(usize::MAX);
        if let Some(cap) = max_memory_bytes {
            Self {
                rem_bytes: cap,
                max_single: single_cap.min(cap),
            }
        } else {
            let default_budget = usize::try_from(max_pixels.min(67_108_864).saturating_mul(64))
                .unwrap_or(usize::MAX)
                .clamp(256 * 1024, 256 * 1024 * 1024);
            Self {
                rem_bytes: default_budget,
                max_single: single_cap,
            }
        }
    }

    pub(crate) fn charge(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.max_single || bytes > self.rem_bytes {
            return Err(WebpError::AllocationLimitExceeded(
                "VP8L decode memory budget exceeded",
            ));
        }
        self.rem_bytes -= bytes;
        Ok(())
    }

    pub(crate) fn release(&mut self, bytes: usize) {
        self.rem_bytes = self.rem_bytes.saturating_add(bytes);
    }
}

struct DecodeScratch {
    lengths: Vec<u8>,
    sym_codes: Vec<(u16, u8, u16)>,
}

impl DecodeScratch {
    fn new(budget: &mut Vp8lMemBudget) -> Result<Self> {
        const LENGTHS_BYTES: usize = 2330;
        const SYM_CODES_CAP: usize = 512;
        let sym_bytes = SYM_CODES_CAP * core::mem::size_of::<(u16, u8, u16)>();
        budget.charge(LENGTHS_BYTES)?;
        if let Err(e) = budget.charge(sym_bytes) {
            budget.release(LENGTHS_BYTES);
            return Err(e);
        }
        Ok(Self {
            lengths: Vec::with_capacity(LENGTHS_BYTES),
            sym_codes: Vec::with_capacity(SYM_CODES_CAP),
        })
    }

    fn charged_bytes(&self) -> usize {
        self.lengths.capacity() + self.sym_codes.capacity() * core::mem::size_of::<(u16, u8, u16)>()
    }
}

impl PrefixCode {
    fn validate_only(code_lengths: &[u8]) -> Result<()> {
        let mut counts = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut non_zero = 0usize;
        for &len in code_lengths {
            let l = usize::from(len);
            if l > 0 {
                counts[l] += 1;
                non_zero += 1;
            }
        }
        if non_zero == 0 {
            return Err(WebpError::InvalidBitstream("empty VP8L prefix code"));
        }
        if non_zero == 1 {
            return Ok(());
        }
        let mut kraft = 0u32;
        for (len, &cnt) in counts.iter().enumerate().skip(1) {
            kraft += cnt << (MAX_HUFFMAN_BITS - len);
        }
        if kraft != (1u32 << MAX_HUFFMAN_BITS) {
            return Err(WebpError::InvalidBitstream(
                "VP8L prefix code violates Kraft inequality",
            ));
        }
        Ok(())
    }

    #[inline]
    fn single(sym: u16) -> Self {
        Self {
            table: Box::new([]),
            mask: 0,
            single: sym,
            has_single: true,
            max_bits: 0,
        }
    }

    #[inline]
    fn simple2(s0: u16, s1: u16) -> Self {
        Self {
            table: vec![(1 << 16) | u32::from(s0), (1 << 16) | u32::from(s1)].into_boxed_slice(),
            mask: 1,
            single: 0,
            has_single: false,
            max_bits: 1,
        }
    }

    fn build(
        code_lengths: &[u8],
        sym_codes: &mut Vec<(u16, u8, u16)>,
        budget: &mut Vp8lMemBudget,
    ) -> Result<Self> {
        let mut counts = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut non_zero = 0usize;
        let mut s0 = 0u16;
        let mut s1 = 0u16;
        let mut max_len = 0usize;
        for (sym, &len) in code_lengths.iter().enumerate() {
            let l = usize::from(len);
            debug_assert!(l <= MAX_HUFFMAN_BITS);
            if l > 0 {
                counts[l] += 1;
                if l > max_len {
                    max_len = l;
                }
                if non_zero == 0 {
                    s0 = sym as u16;
                } else if non_zero == 1 {
                    s1 = sym as u16;
                }
                non_zero += 1;
            }
        }

        if non_zero == 0 {
            return Err(WebpError::InvalidBitstream("empty VP8L prefix code"));
        }
        if non_zero == 1 {
            return Ok(Self::single(s0));
        }

        let mut kraft = 0u32;
        for (len, &cnt) in counts.iter().enumerate().skip(1) {
            kraft += cnt << (MAX_HUFFMAN_BITS - len);
        }
        if kraft != (1u32 << MAX_HUFFMAN_BITS) {
            return Err(WebpError::InvalidBitstream(
                "VP8L prefix code violates Kraft inequality",
            ));
        }

        if non_zero == 2 {
            budget.charge(8)?;
            return Ok(Self::simple2(s0, s1));
        }

        let mut next_code = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=MAX_HUFFMAN_BITS {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let root_bits = max_len.min(ROOT_BITS);
        let root_size = 1usize << root_bits;
        let root_mask = (root_size - 1) as u32;
        let mut sub_roots = [0u32; ROOT_SIZE];

        if non_zero > sym_codes.capacity() {
            let old_bytes = sym_codes.capacity() * core::mem::size_of::<(u16, u8, u16)>();
            let new_bytes = non_zero * core::mem::size_of::<(u16, u8, u16)>();
            budget.release(old_bytes);
            *sym_codes = Vec::new();
            budget.charge(new_bytes)?;
            sym_codes.reserve_exact(non_zero);
        }
        sym_codes.clear();
        for (sym, &len_u8) in code_lengths.iter().enumerate() {
            let len = usize::from(len_u8);
            if len == 0 {
                continue;
            }
            let msb_code = next_code[len];
            next_code[len] += 1;
            let rev = reverse_bits(msb_code, len) as usize;
            sym_codes.push((sym as u16, len_u8, rev as u16));
            if len > ROOT_BITS {
                let root_idx = rev & (ROOT_SIZE - 1);
                let sub_len = (len - ROOT_BITS) as u32;
                if sub_len > sub_roots[root_idx] {
                    sub_roots[root_idx] = sub_len;
                }
            }
        }

        let mut sub_offsets = [0u32; ROOT_SIZE];
        let mut total_sub = 0usize;
        if max_len > ROOT_BITS {
            for (root_idx, &sub_bits) in sub_roots.iter().enumerate() {
                if sub_bits > 0 {
                    sub_offsets[root_idx] = (root_size + total_sub) as u32;
                    total_sub += 1usize << sub_bits;
                }
            }
        }
        let table_len = root_size + total_sub;
        budget.charge(table_len * 4)?;
        let mut table = vec![0xFFFF_FFFFu32; table_len];
        if max_len > ROOT_BITS {
            for (root_idx, &sub_bits) in sub_roots.iter().enumerate() {
                if sub_bits > 0 {
                    let sub_mask = (1u32 << sub_bits) - 1;
                    table[root_idx] = 0x8000_0000u32 | (sub_mask << 24) | sub_offsets[root_idx];
                }
            }
        }

        for &(sym, len_u8, rev_u16) in sym_codes.iter() {
            let len = usize::from(len_u8);
            let rev = usize::from(rev_u16);
            if len <= root_bits {
                let step = 1usize << len;
                let entry = ((len as u32) << 16) | u32::from(sym);
                let mut idx = rev;
                while idx < root_size {
                    table[idx] = entry;
                    idx += step;
                }
            } else {
                let root_idx = rev & (ROOT_SIZE - 1);
                let offset = sub_offsets[root_idx] as usize;
                let sub_bits = sub_roots[root_idx] as usize;
                let sub_len = len - ROOT_BITS;
                let step = 1usize << sub_len;
                let entry = ((len as u32) << 16) | u32::from(sym);
                let mut sub_idx = rev >> ROOT_BITS;
                let sub_size = 1usize << sub_bits;
                while sub_idx < sub_size {
                    table[offset + sub_idx] = entry;
                    sub_idx += step;
                }
            }
        }

        Ok(Self {
            table: table.into_boxed_slice(),
            mask: root_mask,
            single: 0,
            has_single: false,
            max_bits: max_len as u8,
        })
    }

    fn heap_bytes(&self) -> usize {
        self.table.len() * 4
    }

    #[inline]
    fn decode_subtable(table: &[u32], entry: u32, peek: usize) -> (u16, u8) {
        let sub_mask = ((entry >> 24) & 0x7F) as usize;
        let offset = (entry & 0x00FF_FFFF) as usize;
        let idx = offset + ((peek >> ROOT_BITS) & sub_mask);
        debug_assert!(idx < table.len());
        if let Some(&sub_entry) = table.get(idx) {
            ((sub_entry & 0xFFFF) as u16, (sub_entry >> 16) as u8)
        } else {
            (0, 0)
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn peek_decode(&self, peek: usize) -> (u16, u8) {
        let entry = self.table[peek & (self.mask as usize)];
        if (entry & 0x8000_0000) == 0 {
            ((entry & 0xFFFF) as u16, (entry >> 16) as u8)
        } else {
            Self::decode_subtable(&self.table, entry, peek)
        }
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16> {
        if let Some(sym) = self.single_sym() {
            return Ok(sym);
        }
        reader.ensure_bits(self.max_bits);
        let peek = reader.buf as usize;
        let (sym, bits) = self.peek_decode(peek);
        reader.consume_fast(bits)?;
        Ok(sym)
    }
}

#[inline]
const fn reverse_bits(mut code: u32, len: usize) -> u32 {
    let mut out = 0u32;
    let mut i = 0;
    while i < len {
        out = (out << 1) | (code & 1);
        code >>= 1;
        i += 1;
    }
    out
}

fn read_prefix_code(
    reader: &mut BitReader<'_>,
    alphabet_size: usize,
    build_lut: bool,
    budget: &mut Vp8lMemBudget,
    scratch: &mut DecodeScratch,
) -> Result<PrefixCode> {
    let is_simple = reader.read_bits(1)?;
    if is_simple == 1 {
        let num_symbols = reader.read_bits(1)? + 1;
        let is_first_8bits = reader.read_bits(1)?;
        let sym0 = reader.read_bits(if is_first_8bits == 1 { 8 } else { 1 })? as usize;
        if sym0 >= alphabet_size {
            return Err(WebpError::InvalidBitstream(
                "VP8L simple symbol out of range",
            ));
        }
        if num_symbols == 1 {
            return Ok(PrefixCode::single(sym0 as u16));
        }
        let sym1 = reader.read_bits(8)? as usize;
        if sym1 >= alphabet_size {
            return Err(WebpError::InvalidBitstream(
                "VP8L 2-symbol simple code invalid or duplicate",
            ));
        }
        if sym0 == sym1 {
            return Ok(PrefixCode::single(sym0 as u16));
        }
        if !build_lut {
            return Ok(PrefixCode::single(0));
        }
        budget.charge(8)?;
        let (s0, s1) = if sym0 < sym1 {
            (sym0, sym1)
        } else {
            (sym1, sym0)
        };
        return Ok(PrefixCode::simple2(s0 as u16, s1 as u16));
    }

    let num_code_lengths = (reader.read_bits(4)? as usize) + 4;
    let mut bcode_lengths = [0u8; 19];
    for &sym in CODE_LENGTH_CODE_ORDER.iter().take(num_code_lengths) {
        bcode_lengths[sym] = reader.read_bits(3)? as u8;
    }
    let bcode_tree = PrefixCode::build(&bcode_lengths, &mut scratch.sym_codes, budget)?;

    let mut rem_tokens = if reader.read_bits(1)? == 1 {
        let length_nbits = 2 + 2 * (reader.read_bits(3)? as u8);
        let max_sym = (reader.read_bits(length_nbits)? as usize) + 2;
        if max_sym > alphabet_size {
            return Err(WebpError::InvalidBitstream(
                "VP8L max_symbol exceeds alphabet",
            ));
        }
        max_sym
    } else {
        alphabet_size
    };

    if scratch.lengths.len() < alphabet_size {
        scratch.lengths.resize(alphabet_size, 0);
    }
    let lengths = &mut scratch.lengths[..alphabet_size];
    lengths.fill(0);
    let mut prev_nonzero_len = 8u8;
    let mut sym = 0usize;
    while sym < alphabet_size && rem_tokens > 0 {
        rem_tokens -= 1;
        let code = bcode_tree.decode(reader)?;
        match code {
            0..=15 => {
                let l = code as u8;
                lengths[sym] = l;
                if l != 0 {
                    prev_nonzero_len = l;
                }
                sym += 1;
            }
            16 => {
                let repeat = (reader.read_bits(2)? as usize) + 3;
                if sym + repeat > alphabet_size {
                    return Err(WebpError::InvalidBitstream(
                        "VP8L code length repeat overflow",
                    ));
                }
                lengths[sym..sym + repeat].fill(prev_nonzero_len);
                sym += repeat;
            }
            17 => {
                let repeat = (reader.read_bits(3)? as usize) + 3;
                if sym + repeat > alphabet_size {
                    return Err(WebpError::InvalidBitstream("VP8L zero repeat overflow"));
                }
                sym += repeat;
            }
            18 => {
                let repeat = (reader.read_bits(7)? as usize) + 11;
                if sym + repeat > alphabet_size {
                    return Err(WebpError::InvalidBitstream(
                        "VP8L long zero repeat overflow",
                    ));
                }
                sym += repeat;
            }
            _ => unreachable!(),
        }
    }
    let bcode_bytes = bcode_tree.heap_bytes();
    drop(bcode_tree);
    budget.release(bcode_bytes);

    if !build_lut {
        PrefixCode::validate_only(lengths)?;
        return Ok(PrefixCode::single(0));
    }
    PrefixCode::build(lengths, &mut scratch.sym_codes, budget)
}

#[inline]
fn read_lz77_prefix(reader: &mut BitReader<'_>, sym: usize) -> Result<usize> {
    if sym < 4 {
        return Ok(sym + 1);
    }
    let extra_bits = ((sym - 2) >> 1) as u8;
    let offset = (2 + (sym & 1)) << extra_bits;
    let extra = reader.read_bits(extra_bits)? as usize;
    Ok(offset + extra + 1)
}

const ARENA_ROOT_LEN: usize = ROOT_SIZE * 5;

#[derive(Debug, Clone)]
struct HtreeGroup {
    green: PrefixCode,
    red: PrefixCode,
    blue: PrefixCode,
    alpha: PrefixCode,
    distance: PrefixCode,
    arena: Box<[u32]>,
    max_lit_bits: u8,
    max_grb_bits: u8,
    max_ga_bits: u8,
}

impl HtreeGroup {
    fn read(
        reader: &mut BitReader<'_>,
        cache_size: usize,
        build_lut: bool,
        budget: &mut Vp8lMemBudget,
        scratch: &mut DecodeScratch,
    ) -> Result<Self> {
        let green = read_prefix_code(
            reader,
            NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size,
            build_lut,
            budget,
            scratch,
        )?;
        let red = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, budget, scratch)?;
        let blue = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, budget, scratch)?;
        let alpha = read_prefix_code(reader, NUM_LITERAL_CODES, build_lut, budget, scratch)?;
        let distance = read_prefix_code(reader, NUM_DISTANCE_CODES, build_lut, budget, scratch)?;
        let max_grb_bits = green.max_bits + red.max_bits + blue.max_bits;
        let max_ga_bits = green.max_bits + alpha.max_bits;
        let max_lit_bits = max_grb_bits + alpha.max_bits;
        Ok(Self {
            green,
            red,
            blue,
            alpha,
            distance,
            arena: Box::new([]),
            max_lit_bits,
            max_grb_bits,
            max_ga_bits,
        })
    }

    fn heap_bytes(&self) -> usize {
        self.green.heap_bytes()
            + self.red.heap_bytes()
            + self.blue.heap_bytes()
            + self.alpha.heap_bytes()
            + self.distance.heap_bytes()
            + self.arena.len() * 4
    }

    fn build_arena(&mut self, budget: &mut Vp8lMemBudget) {
        let trees = [
            &self.green,
            &self.red,
            &self.blue,
            &self.alpha,
            &self.distance,
        ];
        let mut total_sub = 0usize;
        for t in trees {
            total_sub += t.table.len().saturating_sub(ROOT_SIZE);
        }
        let arena_len = ARENA_ROOT_LEN + total_sub;
        if budget.charge(arena_len * 4).is_err() {
            return;
        }
        let mut arena = vec![0u32; arena_len];
        let mut sub_cursor = ARENA_ROOT_LEN;
        for (slot, t) in trees.iter().enumerate() {
            let root_base = slot * ROOT_SIZE;
            if let Some(sym) = t.single_sym() {
                arena[root_base..root_base + ROOT_SIZE].fill(u32::from(sym));
                continue;
            }
            let n = t.table.len().min(ROOT_SIZE);
            for chunk in arena[root_base..root_base + ROOT_SIZE].chunks_exact_mut(n) {
                chunk.copy_from_slice(&t.table[..n]);
            }
            let sub_len = t.table.len().saturating_sub(ROOT_SIZE);
            if sub_len > 0 {
                let delta = sub_cursor - ROOT_SIZE;
                for entry in &mut arena[root_base..root_base + ROOT_SIZE] {
                    if (*entry & 0x8000_0000) != 0 {
                        let old_off = (*entry & 0x00FF_FFFF) as usize;
                        *entry = (*entry & 0xFF00_0000) | ((old_off + delta) as u32);
                    }
                }
                arena[sub_cursor..sub_cursor + sub_len].copy_from_slice(&t.table[ROOT_SIZE..]);
                sub_cursor += sub_len;
            }
        }
        self.arena = arena.into_boxed_slice();
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn arena_peek(
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        slot_base: usize,
        peek: usize,
    ) -> (u16, u8) {
        let entry = roots[slot_base + (peek & (ROOT_SIZE - 1))];
        if (entry & 0x8000_0000) == 0 {
            ((entry & 0xFFFF) as u16, (entry >> 16) as u8)
        } else {
            PrefixCode::decode_subtable(arena, entry, peek)
        }
    }

    #[inline]
    const fn is_mono_rba(&self) -> bool {
        self.red.single_sym().is_some()
            && self.blue.single_sym().is_some()
            && self.alpha.single_sym().is_some()
    }

    #[inline]
    fn mono_base(&self) -> u32 {
        argb_pack(
            self.alpha.single_sym().unwrap_or(0) as u8,
            self.red.single_sym().unwrap_or(0) as u8,
            0,
            self.blue.single_sym().unwrap_or(0) as u8,
        )
    }

    #[inline]
    fn const_alpha_shifted(&self) -> u32 {
        u32::from(self.alpha.single_sym().unwrap_or(0) as u8) << 24
    }

    #[inline]
    fn const_rb_shifted(&self) -> u32 {
        (u32::from(self.red.single_sym().unwrap_or(0) as u8) << 16)
            | u32::from(self.blue.single_sym().unwrap_or(0) as u8)
    }
}

impl PrefixCode {
    #[inline]
    const fn single_sym(&self) -> Option<u16> {
        if self.has_single {
            Some(self.single)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
enum Vp8lTransform {
    Predictor {
        size_bits: u8,
        grid_width: usize,
        data: Vec<u32>,
    },
    CrossColor {
        size_bits: u8,
        grid_width: usize,
        data: Vec<u32>,
    },
    SubtractGreen,
    ColorIndexing {
        width_bits: u8,
        orig_width: usize,
        palette: Vec<u32>,
    },
}

/// Parse only the 5-byte `VP8L` lossless bitstream header.
pub fn parse_vp8l_header(data: &[u8]) -> Result<Vp8lHeaderInfo> {
    if data.len() < 5 {
        return Err(WebpError::InvalidBitstream(
            "VP8L header shorter than 5 bytes",
        ));
    }
    if data[0] != VP8L_SIGNATURE {
        return Err(WebpError::InvalidBitstream(
            "missing VP8L 0x2F signature byte",
        ));
    }
    let bits = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
    let width = (bits & 0x3FFF) + 1;
    let height = ((bits >> 14) & 0x3FFF) + 1;
    let has_alpha = ((bits >> 28) & 1) != 0;
    let version = (bits >> 29) & 7;
    if version != 0 {
        return Err(WebpError::UnsupportedFeature("unsupported VP8L version"));
    }
    Ok(Vp8lHeaderInfo {
        width,
        height,
        has_alpha,
    })
}

fn subsampled_size(dim: usize, size_bits: u8) -> usize {
    let step = 1usize << size_bits;
    dim.div_ceil(step)
}

#[inline]
const fn argb_pack(a: u8, r: u8, g: u8, b: u8) -> u32 {
    ((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

#[inline]
const fn add_pixels(a: u32, b: u32) -> u32 {
    let lo = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF) & 0x00FF_00FF;
    let hi = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00) & 0xFF00_FF00;
    lo | hi
}

#[inline]
const fn sub_pixels(a: u32, b: u32) -> u32 {
    let lo = ((a & 0x00FF_00FF) | 0x0100_0100).wrapping_sub(b & 0x00FF_00FF) & 0x00FF_00FF;
    let hi =
        (((a >> 8) & 0x00FF_00FF) | 0x0100_0100).wrapping_sub((b >> 8) & 0x00FF_00FF) & 0x00FF_00FF;
    lo | (hi << 8)
}

#[inline]
const fn average2(a: u32, b: u32) -> u32 {
    // Component-wise floor((a + b) / 2) without overflow using bit-trick:
    // (a & b) + (((a ^ b) & 0xFEFE_FEFE) >> 1)
    (a & b).wrapping_add(((a ^ b) & 0xFEFE_FEFE) >> 1)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn select_predictor(left: u32, top: u32, top_left: u32) -> u32 {
    let [t0, t1, t2, t3] = top.to_le_bytes();
    let [l0, l1, l2, l3] = left.to_le_bytes();
    let [tl0, tl1, tl2, tl3] = top_left.to_le_bytes();
    let pa = i32::from(t0.abs_diff(tl0))
        + i32::from(t1.abs_diff(tl1))
        + i32::from(t2.abs_diff(tl2))
        + i32::from(t3.abs_diff(tl3));
    let pb = i32::from(l0.abs_diff(tl0))
        + i32::from(l1.abs_diff(tl1))
        + i32::from(l2.abs_diff(tl2))
        + i32::from(l3.abs_diff(tl3));
    let mask = ((pa.wrapping_sub(pb)) >> 31) as u32;
    top ^ ((left ^ top) & mask)
}

#[inline]
fn clamp_add_subtract_full(a: u32, b: u32, c: u32) -> u32 {
    let lo = (0x0200_0200u32 + (a & 0x00FF_00FF) + (b & 0x00FF_00FF)) - (c & 0x00FF_00FF);
    let hi = (0x0200_0200u32 + ((a >> 8) & 0x00FF_00FF) + ((b >> 8) & 0x00FF_00FF))
        - ((c >> 8) & 0x00FF_00FF);
    let nonneg_lo = ((lo & 0x0200_0200) >> 9) * 0xFF;
    let sat_lo = ((lo & (lo << 1) & 0x0200_0200) >> 9) * 0xFF;
    let res_lo = (lo & nonneg_lo) | sat_lo;
    let nonneg_hi = ((hi & 0x0200_0200) >> 9) * 0xFF;
    let sat_hi = ((hi & (hi << 1) & 0x0200_0200) >> 9) * 0xFF;
    let res_hi = (hi & nonneg_hi) | sat_hi;
    res_lo | (res_hi << 8)
}

#[inline]
fn clamp_add_subtract_half(a: u32, b: u32) -> u32 {
    let a_lo = a & 0x00FF_00FF;
    let b_lo = b & 0x00FF_00FF;
    let u_lo = (0x0100_0100u32 + a_lo) - b_lo;
    let adj_lo = ((!(u_lo >> 8)) & u_lo) & 0x0001_0001;
    let lo = (0x0180_0180u32 + a_lo) + (((u_lo + adj_lo) >> 1) & 0x00FF_00FF);
    let nonneg_lo = ((lo & 0x0200_0200) >> 9) * 0xFF;
    let sat_lo = ((lo & (lo << 1) & 0x0200_0200) >> 9) * 0xFF;
    let res_lo = (lo & nonneg_lo) | sat_lo;

    let a_hi = (a >> 8) & 0x00FF_00FF;
    let b_hi = (b >> 8) & 0x00FF_00FF;
    let u_hi = (0x0100_0100u32 + a_hi) - b_hi;
    let adj_hi = ((!(u_hi >> 8)) & u_hi) & 0x0001_0001;
    let hi = (0x0180_0180u32 + a_hi) + (((u_hi + adj_hi) >> 1) & 0x00FF_00FF);
    let nonneg_hi = ((hi & 0x0200_0200) >> 9) * 0xFF;
    let sat_hi = ((hi & (hi << 1) & 0x0200_0200) >> 9) * 0xFF;
    let res_hi = (hi & nonneg_hi) | sat_hi;

    res_lo | (res_hi << 8)
}

#[inline]
const fn color_transform_delta(t: i8, c: i8) -> i32 {
    (t as i32 * c as i32) >> 5
}

struct Vp8lStreamHeader {
    color_cache_bits: u8,
    huffman_bits: u8,
    entropy_width: usize,
    entropy_img: Option<Vec<u32>>,
    groups: Vec<HtreeGroup>,
    lit_kind: u8,
    budget_bytes: usize,
}

fn read_vp8l_stream_header(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    allow_meta: bool,
    budget: &mut Vp8lMemBudget,
) -> Result<Vp8lStreamHeader> {
    let use_color_cache = reader.read_bits(1)?;
    let color_cache_bits = if use_color_cache == 1 {
        let bits = reader.read_bits(4)? as u8;
        if bits == 0 || bits > 11 {
            return Err(WebpError::InvalidBitstream("invalid VP8L color cache bits"));
        }
        bits
    } else {
        0
    };
    let cache_size = if color_cache_bits > 0 {
        1usize << color_cache_bits
    } else {
        0
    };

    let (
        huffman_bits,
        entropy_width,
        mut entropy_img,
        num_stream_groups,
        used_mask,
        remap,
        next_dense,
        eimg_bytes,
        used_bytes,
        map_bytes,
    ) = if allow_meta && reader.read_bits(1)? == 1 {
        let hbits = (reader.read_bits(3)? as u8) + 2;
        let ew = subsampled_size(width, hbits);
        let eh = subsampled_size(height, hbits);
        let eimg = decode_image_stream(reader, ew, eh, false, true, budget)?;
        let eimg_bytes = ew.saturating_mul(eh).saturating_mul(4);
        let mut max_id = 0usize;
        for &px in &eimg {
            let gid = ((px >> 8) & 0xFFFF) as usize;
            max_id = max_id.max(gid);
        }
        let num_stream = max_id + 1;
        let used_bytes = num_stream;
        budget.charge(used_bytes)?;
        let mut used = vec![false; num_stream];
        for &px in &eimg {
            used[((px >> 8) & 0xFFFF) as usize] = true;
        }
        let map_bytes = num_stream.saturating_mul(2);
        budget.charge(map_bytes)?;
        let mut map = vec![0u16; num_stream];
        let mut next_dense = 0usize;
        for (gid, &is_used) in used.iter().enumerate() {
            if is_used {
                map[gid] = next_dense as u16;
                next_dense += 1;
            }
        }
        (
            hbits,
            ew,
            Some(eimg),
            num_stream,
            Some(used),
            map,
            next_dense,
            eimg_bytes,
            used_bytes,
            map_bytes,
        )
    } else {
        (
            0u8,
            0usize,
            None,
            1usize,
            None,
            Vec::new(),
            1usize,
            0usize,
            0usize,
            0usize,
        )
    };

    let mut scratch = DecodeScratch::new(budget)?;
    let groups_bytes = next_dense.saturating_mul(core::mem::size_of::<HtreeGroup>());
    budget.charge(groups_bytes)?;
    let mut groups = Vec::with_capacity(next_dense);
    match used_mask {
        None => {
            groups.push(HtreeGroup::read(
                reader,
                cache_size,
                true,
                budget,
                &mut scratch,
            )?);
        }
        Some(ref used) => {
            for &is_used in used.iter().take(num_stream_groups) {
                let g = HtreeGroup::read(reader, cache_size, is_used, budget, &mut scratch)?;
                if is_used {
                    groups.push(g);
                }
            }
            if let Some(ref mut eimg) = entropy_img {
                for px in eimg.iter_mut() {
                    let dense = remap[((*px >> 8) & 0xFFFF) as usize];
                    *px = u32::from(dense);
                }
            }
        }
    }
    drop(used_mask);
    drop(remap);
    budget.release(used_bytes + map_bytes);
    let scratch_bytes = scratch.charged_bytes();
    drop(scratch);
    budget.release(scratch_bytes);

    if groups.len() <= 512 {
        for g in &mut groups {
            g.build_arena(budget);
        }
    }

    let all_mono = groups.iter().all(HtreeGroup::is_mono_rba);
    let all_const_alpha = groups.iter().all(|g| g.alpha.single_sym().is_some());
    let all_const_rb = groups
        .iter()
        .all(|g| g.red.single_sym().is_some() && g.blue.single_sym().is_some());
    let lit_kind = if all_mono {
        2
    } else if all_const_alpha {
        1
    } else if all_const_rb {
        3
    } else if groups.iter().all(|g| g.max_lit_bits <= 56) {
        4
    } else {
        0
    };
    let groups_heap: usize = groups.iter().map(HtreeGroup::heap_bytes).sum();
    Ok(Vp8lStreamHeader {
        color_cache_bits,
        huffman_bits,
        entropy_width,
        entropy_img,
        groups,
        lit_kind,
        budget_bytes: eimg_bytes + groups_bytes + groups_heap,
    })
}

fn decode_image_stream_u32(
    reader: &mut BitReader<'_>,
    hdr: &Vp8lStreamHeader,
    width: usize,
    height: usize,
) -> Result<Vec<u32>> {
    decode_image_stream_u32_with_level(reader, hdr, width, height, tiff_simd::SimdLevel::detect())
}

fn decode_image_stream_u32_with_level(
    reader: &mut BitReader<'_>,
    hdr: &Vp8lStreamHeader,
    width: usize,
    height: usize,
    level: tiff_simd::SimdLevel,
) -> Result<Vec<u32>> {
    let total_pixels = width * height;
    let mut pixels = vec![0u32; total_pixels];
    let has_fast = reader.data.len() >= 8;
    let fast_end = reader.data.len().saturating_sub(8);
    let cache_shift = 32 - u32::from(hdr.color_cache_bits.max(1));

    match (hdr.color_cache_bits != 0, hdr.entropy_img.as_deref()) {
        (false, None) => {
            let mut no_cache = ();
            dispatch_lit_driver::<NoCache, NoMeta>(
                reader,
                &hdr.groups,
                &[],
                0,
                0,
                hdr.lit_kind,
                &mut pixels,
                width,
                total_pixels,
                &mut no_cache,
                cache_shift,
                has_fast,
                fast_end,
                level,
            )?;
        }
        (true, None) => {
            let mut color_cache = [0u32; 2048];
            dispatch_lit_driver::<WithCache, NoMeta>(
                reader,
                &hdr.groups,
                &[],
                0,
                0,
                hdr.lit_kind,
                &mut pixels,
                width,
                total_pixels,
                &mut color_cache,
                cache_shift,
                has_fast,
                fast_end,
                level,
            )?;
        }
        (false, Some(eimg)) => {
            let mut no_cache = ();
            dispatch_lit_driver::<NoCache, WithMeta>(
                reader,
                &hdr.groups,
                eimg,
                hdr.huffman_bits,
                hdr.entropy_width,
                hdr.lit_kind,
                &mut pixels,
                width,
                total_pixels,
                &mut no_cache,
                cache_shift,
                has_fast,
                fast_end,
                level,
            )?;
        }
        (true, Some(eimg)) => {
            let mut color_cache = [0u32; 2048];
            dispatch_lit_driver::<WithCache, WithMeta>(
                reader,
                &hdr.groups,
                eimg,
                hdr.huffman_bits,
                hdr.entropy_width,
                hdr.lit_kind,
                &mut pixels,
                width,
                total_pixels,
                &mut color_cache,
                cache_shift,
                has_fast,
                fast_end,
                level,
            )?;
        }
    }

    Ok(pixels)
}

fn decode_image_stream(
    reader: &mut BitReader<'_>,
    width: usize,
    height: usize,
    allow_meta: bool,
    charge_output: bool,
    budget: &mut Vp8lMemBudget,
) -> Result<Vec<u32>> {
    if charge_output {
        budget.charge(width.saturating_mul(height).saturating_mul(4))?;
    }
    let hdr = read_vp8l_stream_header(reader, width, height, allow_meta, budget)?;
    let pixels = decode_image_stream_u32(reader, &hdr, width, height)?;
    let hdr_bytes = hdr.budget_bytes;
    drop(hdr);
    budget.release(hdr_bytes);
    Ok(pixels)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn read_le_u64_fast(data: &[u8], rpos: usize) -> u64 {
    let b = &data[rpos..rpos + 8];
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn fill_56_bytes_fast(data: &[u8], rpos: usize, buf: u64, bits: u8) -> (u64, usize, u8) {
    let w = read_le_u64_fast(data, rpos);
    let new_buf = buf | (w << bits);
    let new_rpos = rpos + (7 - usize::from(bits >> 3));
    let new_bits = bits | 0x38;
    (new_buf, new_rpos, new_bits)
}

#[inline]
fn read_lz77_prefix_locals(sym: usize, buf: u64) -> (usize, u64, u8) {
    if sym < 4 {
        return (sym + 1, buf, 0);
    }
    let extra_bits = ((sym - 2) >> 1) as u8;
    let offset = (2 + (sym & 1)) << extra_bits;
    let extra = (buf & ((1u64 << extra_bits) - 1)) as usize;
    (offset + extra + 1, buf >> extra_bits, extra_bits)
}

trait CachePolicy {
    const HAS_CACHE: bool;
    type Buf;
    fn update_one(color_cache: &mut Self::Buf, cache_shift: u32, px: u32);
    fn update_slice(color_cache: &mut Self::Buf, cache_shift: u32, slice: &[u32]);
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        color_cache: &mut Self::Buf,
        cache_shift: u32,
    );
    fn cache_get(color_cache: &Self::Buf, cache_idx: usize) -> u32;
    #[allow(clippy::too_many_arguments)]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut Self::Buf,
        cache_shift: u32,
    ) -> Result<()>;
}

struct NoCache;
struct WithCache;

impl CachePolicy for NoCache {
    const HAS_CACHE: bool = false;
    type Buf = ();

    #[inline]
    fn update_one(_color_cache: &mut (), _cache_shift: u32, _px: u32) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_slice(_color_cache: &mut (), _cache_shift: u32, _slice: &[u32]) {}

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        _color_cache: &mut (),
        _cache_shift: u32,
    ) {
        for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
            *d = s;
        }
    }

    #[inline]
    fn cache_get(_color_cache: &(), _cache_idx: usize) -> u32 {
        0
    }

    #[inline]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut (),
        cache_shift: u32,
    ) -> Result<()> {
        step_lz77_match_slow::<Self>(
            br,
            active_group,
            green_sym,
            pixels,
            pos,
            width,
            color_cache,
            cache_shift,
        )
    }
}

impl CachePolicy for WithCache {
    const HAS_CACHE: bool = true;
    type Buf = [u32; 2048];

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_one(color_cache: &mut [u32; 2048], cache_shift: u32, px: u32) {
        let h = (px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> (cache_shift & 31);
        color_cache[(h as usize) & 2047] = px;
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_slice(color_cache: &mut [u32; 2048], cache_shift: u32, slice: &[u32]) {
        let shift = cache_shift & 31;
        let mut c4 = slice.chunks_exact(4);
        for c in c4.by_ref() {
            let h0 = (((c[0].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize) & 2047;
            let h1 = (((c[1].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize) & 2047;
            let h2 = (((c[2].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize) & 2047;
            let h3 = (((c[3].wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize) & 2047;
            color_cache[h0] = c[0];
            color_cache[h1] = c[1];
            color_cache[h2] = c[2];
            color_cache[h3] = c[3];
        }
        for &px in c4.remainder() {
            let h = (px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift;
            color_cache[(h as usize) & 2047] = px;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn copy_short_non_overlap(
        dst_slice: &mut [u32],
        src_slice: &[u32],
        color_cache: &mut [u32; 2048],
        cache_shift: u32,
    ) {
        let shift = cache_shift & 31;
        for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
            *d = s;
            let h = (s.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift;
            color_cache[(h as usize) & 2047] = s;
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn cache_get(color_cache: &[u32; 2048], cache_idx: usize) -> u32 {
        color_cache[cache_idx & 2047]
    }

    #[inline]
    fn step_non_lit_slow(
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
        pixels: &mut [u32],
        pos: &mut usize,
        width: usize,
        color_cache: &mut [u32; 2048],
        cache_shift: u32,
    ) -> Result<()> {
        if green_sym < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
            step_lz77_match_slow::<Self>(
                br,
                active_group,
                green_sym,
                pixels,
                pos,
                width,
                color_cache,
                cache_shift,
            )
        } else {
            let cache_idx = green_sym - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            let px = Self::cache_get(color_cache, cache_idx);
            pixels[*pos] = px;
            Self::update_one(color_cache, cache_shift, px);
            *pos += 1;
            Ok(())
        }
    }
}

trait MetaPolicy {
    #[allow(clippy::too_many_arguments)]
    fn next_span<'a>(
        groups: &'a [HtreeGroup],
        entropy_img: &[u32],
        huffman_bits: u8,
        entropy_width: usize,
        pos: usize,
        x: usize,
        y: usize,
        width: usize,
        total_pixels: usize,
    ) -> (&'a HtreeGroup, usize, usize);

    #[allow(clippy::too_many_arguments)]
    fn advance_pos(
        pos: usize,
        total_pixels: usize,
        span_end: usize,
        span_len: usize,
        width: usize,
        x: &mut usize,
        y: &mut usize,
        row_start: &mut usize,
    );
}

struct NoMeta;
struct WithMeta;

impl MetaPolicy for NoMeta {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn next_span<'a>(
        groups: &'a [HtreeGroup],
        _entropy_img: &[u32],
        _huffman_bits: u8,
        _entropy_width: usize,
        pos: usize,
        _x: usize,
        _y: usize,
        _width: usize,
        total_pixels: usize,
    ) -> (&'a HtreeGroup, usize, usize) {
        (&groups[0], total_pixels - pos, total_pixels)
    }

    #[inline]
    fn advance_pos(
        _pos: usize,
        _total_pixels: usize,
        _span_end: usize,
        _span_len: usize,
        _width: usize,
        _x: &mut usize,
        _y: &mut usize,
        _row_start: &mut usize,
    ) {
    }
}

impl MetaPolicy for WithMeta {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn next_span<'a>(
        groups: &'a [HtreeGroup],
        entropy_img: &[u32],
        huffman_bits: u8,
        entropy_width: usize,
        pos: usize,
        x: usize,
        y: usize,
        width: usize,
        total_pixels: usize,
    ) -> (&'a HtreeGroup, usize, usize) {
        let tile_w = 1usize << huffman_bits;
        let row_off = (y >> huffman_bits) * entropy_width;
        let tx = x >> huffman_bits;
        let gid = entropy_img[row_off + tx] as usize;
        let mut end_x = ((tx + 1) << huffman_bits).min(width);
        let mut ntx = tx + 1;
        while end_x < width && (entropy_img[row_off + ntx] as usize) == gid {
            end_x = (end_x + tile_w).min(width);
            ntx += 1;
        }
        let slen = end_x - x;
        (&groups[gid], slen, (pos + slen).min(total_pixels))
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn advance_pos(
        pos: usize,
        total_pixels: usize,
        span_end: usize,
        span_len: usize,
        width: usize,
        x: &mut usize,
        y: &mut usize,
        row_start: &mut usize,
    ) {
        if pos < total_pixels {
            if pos == span_end {
                *x += span_len;
                if *x == width {
                    *x = 0;
                    *y += 1;
                    *row_start += width;
                }
            } else {
                let dx = pos - *row_start;
                if dx < width {
                    *x = dx;
                } else if dx < width * 2 {
                    *y += 1;
                    *x = dx - width;
                    *row_start += width;
                } else {
                    let dy = dx / width;
                    *y += dy;
                    *x = dx - dy * width;
                    *row_start += dy * width;
                }
            }
        }
    }
}

enum LitFastStep {
    Pixel(u32),
    ColdTail {
        argb: u32,
        rpos: usize,
        buf: u64,
        bits: u8,
        pad_bytes: u8,
    },
}

trait LitPolicy: Copy {
    fn init(group: &HtreeGroup) -> Self;
    fn need_top(group: &HtreeGroup) -> u8;
    #[allow(clippy::too_many_arguments)]
    fn decode_lit_fast(
        self,
        data: &[u8],
        fast_end: usize,
        rpos: &mut usize,
        buf: &mut u64,
        bits: &mut u8,
        active_group: &HtreeGroup,
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep>;
    fn decode_slow(
        self,
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32>;
}

#[derive(Clone, Copy)]
struct LitMono(u32);

#[derive(Clone, Copy)]
struct LitConstAlpha(u32);

#[derive(Clone, Copy)]
struct LitConstRb(u32);

#[derive(Clone, Copy)]
struct LitFull56;

#[derive(Clone, Copy)]
struct LitFull;

impl LitPolicy for LitMono {
    #[inline]
    fn init(group: &HtreeGroup) -> Self {
        Self(group.mono_base())
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.green.max_bits
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_lit_fast(
        self,
        _data: &[u8],
        _fast_end: usize,
        _rpos: &mut usize,
        _buf: &mut u64,
        _bits: &mut u8,
        _active_group: &HtreeGroup,
        _roots: &[u32; ARENA_ROOT_LEN],
        _arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep> {
        Ok(LitFastStep::Pixel(self.0 | ((green_sym as u32) << 8)))
    }

    #[inline]
    fn decode_slow(
        self,
        _br: &mut BitReader<'_>,
        _active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32> {
        Ok(self.0 | ((green_sym as u32) << 8))
    }
}

impl LitPolicy for LitConstAlpha {
    #[inline]
    fn init(group: &HtreeGroup) -> Self {
        Self(group.const_alpha_shifted())
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.max_grb_bits
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_lit_fast(
        self,
        _data: &[u8],
        _fast_end: usize,
        _rpos: &mut usize,
        buf: &mut u64,
        bits: &mut u8,
        _active_group: &HtreeGroup,
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep> {
        let (red, rb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE, *buf as usize);
        *buf >>= rb;
        *bits -= rb;
        let (blue, bb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 2, *buf as usize);
        *buf >>= bb;
        *bits -= bb;
        let argb = self.0
            | (u32::from(red as u8) << 16)
            | ((green_sym as u32) << 8)
            | u32::from(blue as u8);
        Ok(LitFastStep::Pixel(argb))
    }

    #[inline]
    fn decode_slow(
        self,
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32> {
        let red = active_group.red.decode(br)? as u8;
        let blue = active_group.blue.decode(br)? as u8;
        Ok(self.0 | (u32::from(red) << 16) | ((green_sym as u32) << 8) | u32::from(blue))
    }
}

impl LitPolicy for LitConstRb {
    #[inline]
    fn init(group: &HtreeGroup) -> Self {
        Self(group.const_rb_shifted())
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.max_ga_bits
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_lit_fast(
        self,
        _data: &[u8],
        _fast_end: usize,
        _rpos: &mut usize,
        buf: &mut u64,
        bits: &mut u8,
        _active_group: &HtreeGroup,
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep> {
        let (al, ab) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 3, *buf as usize);
        *buf >>= ab;
        *bits -= ab;
        let argb = self.0 | ((green_sym as u32) << 8) | (u32::from(al as u8) << 24);
        Ok(LitFastStep::Pixel(argb))
    }

    #[inline]
    fn decode_slow(
        self,
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32> {
        let alpha = active_group.alpha.decode(br)? as u8;
        Ok(self.0 | ((green_sym as u32) << 8) | (u32::from(alpha) << 24))
    }
}

impl LitPolicy for LitFull56 {
    #[inline]
    fn init(_group: &HtreeGroup) -> Self {
        Self
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.max_lit_bits
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_lit_fast(
        self,
        _data: &[u8],
        _fast_end: usize,
        _rpos: &mut usize,
        buf: &mut u64,
        bits: &mut u8,
        _active_group: &HtreeGroup,
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep> {
        let (red, rb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE, *buf as usize);
        *buf >>= rb;
        *bits -= rb;
        let (blue, bb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 2, *buf as usize);
        *buf >>= bb;
        *bits -= bb;
        let (al, ab) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 3, *buf as usize);
        *buf >>= ab;
        *bits -= ab;
        Ok(LitFastStep::Pixel(argb_pack(
            al as u8,
            red as u8,
            green_sym as u8,
            blue as u8,
        )))
    }

    #[inline]
    fn decode_slow(
        self,
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32> {
        let red = active_group.red.decode(br)? as u8;
        let blue = active_group.blue.decode(br)? as u8;
        let alpha = active_group.alpha.decode(br)? as u8;
        Ok(argb_pack(alpha, red, green_sym as u8, blue))
    }
}

impl LitPolicy for LitFull {
    #[inline]
    fn init(_group: &HtreeGroup) -> Self {
        Self
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn need_top(group: &HtreeGroup) -> u8 {
        group.green.max_bits
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn decode_lit_fast(
        self,
        data: &[u8],
        fast_end: usize,
        rpos: &mut usize,
        buf: &mut u64,
        bits: &mut u8,
        active_group: &HtreeGroup,
        roots: &[u32; ARENA_ROOT_LEN],
        arena: &[u32],
        green_sym: usize,
    ) -> Result<LitFastStep> {
        let rest_bits =
            active_group.red.max_bits + active_group.blue.max_bits + active_group.alpha.max_bits;
        if *bits < rest_bits {
            if *rpos <= fast_end {
                (*buf, *rpos, *bits) = fill_56_bytes_fast(data, *rpos, *buf, *bits);
            } else {
                return decode_lit_tail_cold(
                    data,
                    *rpos,
                    *buf,
                    *bits,
                    active_group,
                    green_sym as u8,
                );
            }
        }
        let (red, rb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE, *buf as usize);
        *buf >>= rb;
        *bits -= rb;
        let (blue, bb) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 2, *buf as usize);
        *buf >>= bb;
        *bits -= bb;
        let (al, ab) = HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 3, *buf as usize);
        *buf >>= ab;
        *bits -= ab;
        Ok(LitFastStep::Pixel(argb_pack(
            al as u8,
            red as u8,
            green_sym as u8,
            blue as u8,
        )))
    }

    #[inline]
    fn decode_slow(
        self,
        br: &mut BitReader<'_>,
        active_group: &HtreeGroup,
        green_sym: usize,
    ) -> Result<u32> {
        let red = active_group.red.decode(br)? as u8;
        let blue = active_group.blue.decode(br)? as u8;
        let alpha = active_group.alpha.decode(br)? as u8;
        Ok(argb_pack(alpha, red, green_sym as u8, blue))
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_lit_driver<C: CachePolicy, M: MetaPolicy>(
    reader: &mut BitReader<'_>,
    groups: &[HtreeGroup],
    entropy_img: &[u32],
    huffman_bits: u8,
    entropy_width: usize,
    lit_kind: u8,
    pixels: &mut [u32],
    width: usize,
    total_pixels: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
    has_fast: bool,
    fast_end: usize,
    level: tiff_simd::SimdLevel,
) -> Result<()> {
    match lit_kind {
        2 => decode_lz77_driver::<C, M, LitMono>(
            reader,
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pixels,
            width,
            total_pixels,
            color_cache,
            cache_shift,
            has_fast,
            fast_end,
            level,
        ),
        1 => decode_lz77_driver::<C, M, LitConstAlpha>(
            reader,
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pixels,
            width,
            total_pixels,
            color_cache,
            cache_shift,
            has_fast,
            fast_end,
            level,
        ),
        3 => decode_lz77_driver::<C, M, LitConstRb>(
            reader,
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pixels,
            width,
            total_pixels,
            color_cache,
            cache_shift,
            has_fast,
            fast_end,
            level,
        ),
        4 => decode_lz77_driver::<C, M, LitFull56>(
            reader,
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pixels,
            width,
            total_pixels,
            color_cache,
            cache_shift,
            has_fast,
            fast_end,
            level,
        ),
        _ => decode_lz77_driver::<C, M, LitFull>(
            reader,
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pixels,
            width,
            total_pixels,
            color_cache,
            cache_shift,
            has_fast,
            fast_end,
            level,
        ),
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_lz77_run_out<C: CachePolicy>(
    pixels: &mut [u32],
    pos: usize,
    length: usize,
    dist: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> usize {
    copy_lz77_run::<C>(pixels, pos, length, dist, color_cache, cache_shift)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_lz77_match_slow<C: CachePolicy>(
    br: &mut BitReader<'_>,
    active_group: &HtreeGroup,
    green_sym: usize,
    pixels: &mut [u32],
    pos: &mut usize,
    width: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> Result<()> {
    let length = read_lz77_prefix(br, green_sym - NUM_LITERAL_CODES)?;
    let dist_sym = usize::from(active_group.distance.decode(br)?);
    let dist_code = read_lz77_prefix(br, dist_sym)?;
    *pos = copy_lz77_match::<C>(
        pixels,
        *pos,
        width,
        length,
        dist_code,
        color_cache,
        cache_shift,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn decode_lit_tail_cold(
    data: &[u8],
    rpos: usize,
    buf: u64,
    bits: u8,
    active_group: &HtreeGroup,
    green: u8,
) -> Result<LitFastStep> {
    let mut br = BitReader {
        data,
        pos: rpos,
        buf,
        bits,
        pad_bytes: 0,
    };
    let red = active_group.red.decode(&mut br)? as u8;
    let blue = active_group.blue.decode(&mut br)? as u8;
    let al = active_group.alpha.decode(&mut br)? as u8;
    Ok(LitFastStep::ColdTail {
        argb: argb_pack(al, red, green, blue),
        rpos: br.pos,
        buf: br.buf,
        bits: br.bits,
        pad_bytes: br.pad_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn decode_lz77_match_cold<C: CachePolicy>(
    data: &[u8],
    rpos: usize,
    buf: u64,
    bits: u8,
    active_group: &HtreeGroup,
    green_sym: usize,
    pixels: &mut [u32],
    pos: usize,
    width: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> Result<(usize, usize, u64, u8, u8)> {
    let mut br = BitReader {
        data,
        pos: rpos,
        buf,
        bits,
        pad_bytes: 0,
    };
    let length = read_lz77_prefix(&mut br, green_sym - NUM_LITERAL_CODES)?;
    let dist_sym = usize::from(active_group.distance.decode(&mut br)?);
    let dist_code = read_lz77_prefix(&mut br, dist_sym)?;
    let new_pos = copy_lz77_match::<C>(
        pixels,
        pos,
        width,
        length,
        dist_code,
        color_cache,
        cache_shift,
    )?;
    Ok((new_pos, br.pos, br.buf, br.bits, br.pad_bytes))
}

#[inline]
fn copy_lz77_overlap<C: CachePolicy>(
    pixels: &mut [u32],
    pos: usize,
    length: usize,
    dist: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> usize {
    if dist <= 16 || length <= 32 {
        let cells =
            std::cell::Cell::from_mut(&mut pixels[pos - dist..pos + length]).as_slice_of_cells();
        for (d, s) in cells[dist..dist + length].iter().zip(&cells[..length]) {
            d.set(s.get());
        }
    } else {
        let mut copied = 0usize;
        while copied < length {
            let step = dist.min(length - copied);
            pixels.copy_within(pos - dist..pos - dist + step, pos + copied);
            copied += step;
        }
    }
    let tail = dist.min(length);
    C::update_slice(
        color_cache,
        cache_shift,
        &pixels[pos + length - tail..pos + length],
    );
    pos + length
}

#[cold]
#[inline(never)]
fn lz77_oob_err() -> WebpError {
    WebpError::InvalidBitstream("VP8L LZ77 backward reference out of bounds")
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn decode_lz77_tail_slow<C: CachePolicy, L: LitPolicy>(
    br: &mut BitReader<'_>,
    active_group: &HtreeGroup,
    lit: L,
    pixels: &mut [u32],
    pos: &mut usize,
    span_end: usize,
    width: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> Result<()> {
    while *pos < span_end {
        let green_sym = usize::from(active_group.green.decode(br)?);
        if green_sym < NUM_LITERAL_CODES {
            let argb = lit.decode_slow(br, active_group, green_sym)?;
            pixels[*pos] = argb;
            C::update_one(color_cache, cache_shift, argb);
            *pos += 1;
        } else {
            C::step_non_lit_slow(
                br,
                active_group,
                green_sym,
                pixels,
                pos,
                width,
                color_cache,
                cache_shift,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_lz77_driver<C: CachePolicy, M: MetaPolicy, L: LitPolicy>(
    reader: &mut BitReader<'_>,
    groups: &[HtreeGroup],
    entropy_img: &[u32],
    huffman_bits: u8,
    entropy_width: usize,
    pixels: &mut [u32],
    width: usize,
    total_pixels: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
    has_fast: bool,
    fast_end: usize,
    level: tiff_simd::SimdLevel,
) -> Result<()> {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (reader, pixels, color_cache),
        |(r, p, cc)| {
            decode_lz77_driver_inner::<C, M, L>(
                r,
                groups,
                entropy_img,
                huffman_bits,
                entropy_width,
                p,
                width,
                total_pixels,
                cc,
                cache_shift,
                has_fast,
                fast_end,
            )
        },
        |(r, p, cc)| {
            decode_lz77_driver_inner::<C, M, L>(
                r,
                groups,
                entropy_img,
                huffman_bits,
                entropy_width,
                p,
                width,
                total_pixels,
                cc,
                cache_shift,
                has_fast,
                fast_end,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_lz77_driver_inner<C: CachePolicy, M: MetaPolicy, L: LitPolicy>(
    reader: &mut BitReader<'_>,
    groups: &[HtreeGroup],
    entropy_img: &[u32],
    huffman_bits: u8,
    entropy_width: usize,
    pixels: &mut [u32],
    width: usize,
    total_pixels: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
    has_fast: bool,
    fast_end: usize,
) -> Result<()> {
    let pixels = &mut pixels[..total_pixels];
    let data = reader.data;
    if has_fast {
        assert!(fast_end + 8 <= data.len());
    }
    let mut pos = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;
    let mut row_start = 0usize;
    let mut rpos = reader.pos;
    let mut buf = reader.buf;
    let mut bits = reader.bits;
    let mut pad_bytes = reader.pad_bytes;
    let mut allow_fast = has_fast && pad_bytes == 0;

    while pos < total_pixels {
        let (active_group, span_len, span_end) = M::next_span(
            groups,
            entropy_img,
            huffman_bits,
            entropy_width,
            pos,
            x,
            y,
            width,
            total_pixels,
        );
        let lit = L::init(active_group);
        let need_top = L::need_top(active_group);

        if allow_fast {
            if let Some(roots) = active_group.arena.first_chunk::<ARENA_ROOT_LEN>() {
                let arena: &[u32] = &active_group.arena;
                while pos < span_end {
                    if bits < need_top {
                        if rpos > fast_end {
                            allow_fast = false;
                            break;
                        }
                        (buf, rpos, bits) = fill_56_bytes_fast(data, rpos, buf, bits);
                    }
                    let (gs, gb) = HtreeGroup::arena_peek(roots, arena, 0, buf as usize);
                    buf >>= gb;
                    bits -= gb;
                    let green_sym = usize::from(gs);
                    if green_sym < NUM_LITERAL_CODES {
                        match lit.decode_lit_fast(
                            data,
                            fast_end,
                            &mut rpos,
                            &mut buf,
                            &mut bits,
                            active_group,
                            roots,
                            arena,
                            green_sym,
                        )? {
                            LitFastStep::Pixel(argb) => {
                                pixels[pos] = argb;
                                C::update_one(color_cache, cache_shift, argb);
                                pos += 1;
                            }
                            LitFastStep::ColdTail {
                                argb,
                                rpos: nr,
                                buf: nb,
                                bits: nbits,
                                pad_bytes: npad,
                            } => {
                                rpos = nr;
                                buf = nb;
                                bits = nbits;
                                pixels[pos] = argb;
                                C::update_one(color_cache, cache_shift, argb);
                                pos += 1;
                                if npad != 0 {
                                    pad_bytes = npad;
                                    allow_fast = false;
                                    break;
                                }
                            }
                        }
                    } else if !C::HAS_CACHE || green_sym < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
                        if bits < 43 {
                            if rpos <= fast_end {
                                (buf, rpos, bits) = fill_56_bytes_fast(data, rpos, buf, bits);
                            } else {
                                let (npos, nr, nb, nbits, npad) = decode_lz77_match_cold::<C>(
                                    data,
                                    rpos,
                                    buf,
                                    bits,
                                    active_group,
                                    green_sym,
                                    pixels,
                                    pos,
                                    width,
                                    color_cache,
                                    cache_shift,
                                )?;
                                pos = npos;
                                rpos = nr;
                                buf = nb;
                                bits = nbits;
                                pad_bytes = npad;
                                allow_fast = false;
                                break;
                            }
                        }
                        let (length, nb1, lb) =
                            read_lz77_prefix_locals(green_sym - NUM_LITERAL_CODES, buf);
                        let (ds, db) =
                            HtreeGroup::arena_peek(roots, arena, ROOT_SIZE * 4, nb1 as usize);
                        let (dist_code, nb2, db_extra) =
                            read_lz77_prefix_locals(usize::from(ds), nb1 >> db);
                        buf = nb2;
                        bits -= lb + db + db_extra;
                        let dist = if dist_code > 120 {
                            dist_code - 120
                        } else {
                            let (dx, dy) = DISTANCE_MAP[dist_code - 1];
                            let d = isize::from(dy) * (width as isize) + isize::from(dx);
                            if d < 1 { 1 } else { d as usize }
                        };
                        if dist > pos || pos + length > pixels.len() {
                            return Err(lz77_oob_err());
                        }
                        if length == 1 {
                            let px = pixels[pos - dist];
                            pixels[pos] = px;
                            C::update_one(color_cache, cache_shift, px);
                            pos += 1;
                        } else {
                            pos = copy_lz77_run_out::<C>(
                                pixels,
                                pos,
                                length,
                                dist,
                                color_cache,
                                cache_shift,
                            );
                        }
                    } else {
                        let cache_idx = green_sym - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
                        let px = C::cache_get(color_cache, cache_idx);
                        pixels[pos] = px;
                        C::update_one(color_cache, cache_shift, px);
                        pos += 1;
                    }
                }
            } else {
                allow_fast = false;
            }
        }

        if !allow_fast && pos < span_end {
            let mut br = BitReader {
                data,
                pos: rpos,
                buf,
                bits,
                pad_bytes,
            };
            decode_lz77_tail_slow::<C, L>(
                &mut br,
                active_group,
                lit,
                pixels,
                &mut pos,
                span_end,
                width,
                color_cache,
                cache_shift,
            )?;
            rpos = br.pos;
            buf = br.buf;
            bits = br.bits;
            pad_bytes = br.pad_bytes;
        }

        M::advance_pos(
            pos,
            total_pixels,
            span_end,
            span_len,
            width,
            &mut x,
            &mut y,
            &mut row_start,
        );
    }

    reader.pos = rpos;
    reader.buf = buf;
    reader.bits = bits;
    reader.pad_bytes = pad_bytes;
    Ok(())
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn copy_lz77_run<C: CachePolicy>(
    pixels: &mut [u32],
    pos: usize,
    length: usize,
    dist: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> usize {
    if dist == 1 {
        let px = pixels[pos - 1];
        if length <= 8 {
            for slot in &mut pixels[pos..pos + length] {
                *slot = px;
            }
        } else {
            pixels[pos..pos + length].fill(px);
        }
        C::update_one(color_cache, cache_shift, px);
        pos + length
    } else if dist >= length {
        if length <= 16 {
            let (left, right) = pixels.split_at_mut(pos);
            let src_slice = &left[pos - dist..pos - dist + length];
            let dst_slice = &mut right[..length];
            C::copy_short_non_overlap(dst_slice, src_slice, color_cache, cache_shift);
        } else {
            pixels.copy_within(pos - dist..pos - dist + length, pos);
            C::update_slice(color_cache, cache_shift, &pixels[pos..pos + length]);
        }
        pos + length
    } else {
        copy_lz77_overlap::<C>(pixels, pos, length, dist, color_cache, cache_shift)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn copy_lz77_match<C: CachePolicy>(
    pixels: &mut [u32],
    pos: usize,
    width: usize,
    length: usize,
    dist_code: usize,
    color_cache: &mut C::Buf,
    cache_shift: u32,
) -> Result<usize> {
    let dist = if dist_code > 120 {
        dist_code - 120
    } else {
        let (dx, dy) = DISTANCE_MAP[dist_code - 1];
        let d = isize::from(dy) * (width as isize) + isize::from(dx);
        if d < 1 { 1 } else { d as usize }
    };
    if dist > pos || pos + length > pixels.len() {
        return Err(lz77_oob_err());
    }
    if length == 1 {
        let px = pixels[pos - dist];
        pixels[pos] = px;
        C::update_one(color_cache, cache_shift, px);
        Ok(pos + 1)
    } else {
        Ok(copy_lz77_run::<C>(
            pixels,
            pos,
            length,
            dist,
            color_cache,
            cache_shift,
        ))
    }
}

#[inline]
fn apply_subtract_green_row(row_px: &mut [u32]) {
    let mut chunks = row_px.chunks_exact_mut(4);
    for chunk in chunks.by_ref() {
        for px in chunk {
            let v = *px;
            let g = v & 0x0000_FF00;
            let rb = ((v & 0x00FF_00FF).wrapping_add((g >> 8) | (g << 8))) & 0x00FF_00FF;
            *px = (v & 0xFF00_FF00) | rb;
        }
    }
    for px in chunks.into_remainder() {
        let v = *px;
        let g = v & 0x0000_FF00;
        let rb = ((v & 0x00FF_00FF).wrapping_add((g >> 8) | (g << 8))) & 0x00FF_00FF;
        *px = (v & 0xFF00_FF00) | rb;
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_cross_color_row_inner(
    row_px: &mut [u32],
    cc_grid_row: &[u32],
    width: usize,
    tile_w: usize,
) {
    let mut gs = [0i16; 16];
    let mut r0 = [0i16; 16];
    let mut b0 = [0i16; 16];
    let mut ag = [0u32; 16];
    for (tx, &elem) in cc_grid_row.iter().enumerate() {
        let g_to_r = (elem & 0xFF) as u8 as i8;
        let g_to_b = ((elem >> 8) & 0xFF) as u8 as i8;
        let r_to_b = ((elem >> 16) & 0xFF) as u8 as i8;
        if g_to_r == 0 && g_to_b == 0 && r_to_b == 0 {
            continue;
        }
        let x0 = tx * tile_w;
        let x1 = (x0 + tile_w).min(width);
        let gr = i16::from(g_to_r);
        let gb = i16::from(g_to_b);
        let rb = i16::from(r_to_b);

        let mut chunks = row_px[x0..x1].chunks_exact_mut(16);
        for chunk in chunks.by_ref() {
            for k in 0..16 {
                let v = chunk[k];
                ag[k] = v & 0xFF00_FF00;
                gs[k] = i16::from((v >> 8) as u8 as i8);
                r0[k] = ((v >> 16) & 0xFF) as i16;
                b0[k] = (v & 0xFF) as i16;
            }
            for k in 0..16 {
                let r_sum = r0[k] + ((gr * gs[k]) >> 5);
                let rs = (r_sum << 8) >> 8;
                let b_sum = b0[k] + ((gb * gs[k]) >> 5) + ((rb * rs) >> 5);
                chunk[k] = ag[k] | (u32::from(r_sum as u8) << 16) | u32::from(b_sum as u8);
            }
        }
        for px in chunks.into_remainder() {
            let v = *px;
            let gs_s = i16::from((v >> 8) as u8 as i8);
            let r0_s = ((v >> 16) & 0xFF) as i16;
            let r_s = (r0_s + ((gr * gs_s) >> 5)) as u8;
            let rs_s = i16::from(r_s as i8);
            let b0_s = (v & 0xFF) as i16;
            let b_s = (b0_s + ((gb * gs_s) >> 5) + ((rb * rs_s) >> 5)) as u8;
            *px = (v & 0xFF00_FF00) | (u32::from(r_s) << 16) | u32::from(b_s);
        }
    }
}

pub(crate) fn apply_cross_color_row_with_level(
    row_px: &mut [u32],
    cc_grid_row: &[u32],
    width: usize,
    tile_w: usize,
    level: tiff_simd::SimdLevel,
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (row_px, cc_grid_row),
        |(rp, cg)| apply_cross_color_row_inner(rp, cg, width, tile_w),
        |(rp, cg)| apply_cross_color_row_inner(rp, cg, width, tile_w),
    );
}

#[inline(never)]
fn apply_cross_color_row(row_px: &mut [u32], cc_grid_row: &[u32], width: usize, tile_w: usize) {
    apply_cross_color_row_with_level(
        row_px,
        cc_grid_row,
        width,
        tile_w,
        tiff_simd::SimdLevel::detect(),
    );
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn unpack4(px: u32) -> u64 {
    (px as u64 & 0x00FF_00FF) | (((px as u64 >> 8) & 0x00FF_00FF) << 32)
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn pack4(v: u64) -> u32 {
    (v as u32) | ((v >> 24) as u32)
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn avg4(a: u64, b: u64) -> u64 {
    ((a + b) >> 1) & 0x00FF_00FF_00FF_00FF
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn clamp_full4(a: u64, b: u64, c: u64) -> u64 {
    let v = (0x0200_0200_0200_0200 + a + b) - c;
    let n9 = v & 0x0200_0200_0200_0200;
    let s9 = v & (v << 1) & 0x0200_0200_0200_0200;
    let nonneg = (n9 >> 1) - (n9 >> 9);
    let sat = (s9 >> 1) - (s9 >> 9);
    (v & nonneg) | sat
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn clamp_half4(a: u64, b: u64) -> u64 {
    let u = (0x0100_0100_0100_0100 + a) - b;
    let adj = (!(u >> 8)) & u & 0x0001_0001_0001_0001;
    let half = ((u + adj) >> 1) & 0x00FF_00FF_00FF_00FF;
    let v = (0x0180_0180_0180_0180 + a) + half;
    let n9 = v & 0x0200_0200_0200_0200;
    let s9 = v & (v << 1) & 0x0200_0200_0200_0200;
    let nonneg = (n9 >> 1) - (n9 >> 9);
    let sat = (s9 >> 1) - (s9 >> 9);
    (v & nonneg) | sat
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn add_row_slice_swar(cur_t: &mut [u32], src: &[u32]) {
    for (d, &s) in cur_t.iter_mut().zip(src) {
        let db = d.to_le_bytes();
        let sb = s.to_le_bytes();
        *d = u32::from_le_bytes([
            db[0].wrapping_add(sb[0]),
            db[1].wrapping_add(sb[1]),
            db[2].wrapping_add(sb[2]),
            db[3].wrapping_add(sb[3]),
        ]);
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn add_avg_row_slice_swar(cur_t: &mut [u32], src_a: &[u32], src_b: &[u32]) {
    for ((d, &sa), &sb) in cur_t.iter_mut().zip(src_a).zip(src_b) {
        let p = average2(sa, sb);
        let db = d.to_le_bytes();
        let pb = p.to_le_bytes();
        *d = u32::from_le_bytes([
            db[0].wrapping_add(pb[0]),
            db[1].wrapping_add(pb[1]),
            db[2].wrapping_add(pb[2]),
            db[3].wrapping_add(pb[3]),
        ]);
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_predictor_mode1(cur: &mut [u32], left: u32) -> u32 {
    let mut left_lo = left & 0x00FF_00FF;
    let mut left_hi = (left >> 8) & 0x00FF_00FF;
    if cur.len() <= 64 {
        let mut out = left;
        for px in cur {
            let v = *px;
            left_lo = left_lo.wrapping_add(v & 0x00FF_00FF);
            left_hi = left_hi.wrapping_add((v >> 8) & 0x00FF_00FF);
            out = (left_lo & 0x00FF_00FF) | ((left_hi & 0x00FF_00FF) << 8);
            *px = out;
        }
        return out;
    }
    let mut out = left;
    for chunk in cur.chunks_mut(64) {
        for px in chunk {
            let v = *px;
            left_lo = left_lo.wrapping_add(v & 0x00FF_00FF);
            left_hi = left_hi.wrapping_add((v >> 8) & 0x00FF_00FF);
            out = (left_lo & 0x00FF_00FF) | ((left_hi & 0x00FF_00FF) << 8);
            *px = out;
        }
        left_lo &= 0x00FF_00FF;
        left_hi &= 0x00FF_00FF;
    }
    out
}

#[allow(clippy::inline_always)]
#[inline(always)]
const fn sad4_no_mul(x: u64, y: u64) -> u16 {
    let d = (x | 0x0100_0100_0100_0100) - y;
    let neg_bit = (!d) & 0x0100_0100_0100_0100;
    let s1 = neg_bit >> 8;
    let mask = neg_bit - s1;
    let abs4 = ((d ^ mask) + s1) & 0x00FF_00FF_00FF_00FF;
    let s2 = abs4 + (abs4 >> 32);
    ((s2 + (s2 >> 16)) & 0x3FF) as u16
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_predictor_mode11(prev_t: &[u32], cur_t: &mut [u32], pa_t: &[u16], left: u32) -> u32 {
    let tlen = cur_t.len();
    let mut left64 = unpack4(left);
    let mut tl64 = unpack4(prev_t[0]);
    for ((dst, &t), &pa) in cur_t.iter_mut().zip(&prev_t[1..=tlen]).zip(&pa_t[..tlen]) {
        let pb = sad4_no_mul(left64, tl64);
        let t64 = unpack4(t);
        tl64 = t64;
        let pred = if pa < pb { left64 } else { t64 };
        left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
        *dst = pack4(left64);
    }
    pack4(left64)
}

#[inline]
fn apply_predictor_mode12(prev_t: &[u32], cur_t: &mut [u32], left: u32) -> u32 {
    let tlen = cur_t.len();
    let mut left64 = unpack4(left);
    let mut tl64 = unpack4(prev_t[0]);
    for (dst, &t) in cur_t.iter_mut().zip(&prev_t[1..=tlen]) {
        let t64 = unpack4(t);
        let pred = clamp_full4(left64, t64, tl64);
        tl64 = t64;
        left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
        *dst = pack4(left64);
    }
    pack4(left64)
}

#[inline]
fn apply_predictor_mode13(prev_t: &[u32], cur_t: &mut [u32], left: u32) -> u32 {
    let tlen = cur_t.len();
    let mut left64 = unpack4(left);
    let mut tl64 = unpack4(prev_t[0]);
    for (dst, &t) in cur_t.iter_mut().zip(&prev_t[1..=tlen]) {
        let t64 = unpack4(t);
        let pred = clamp_half4(avg4(left64, t64), tl64);
        tl64 = t64;
        left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
        *dst = pack4(left64);
    }
    pack4(left64)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_predictor_modes_blend(prev_t: &[u32], cur_t: &mut [u32], left: u32, mode: u8) -> u32 {
    let tlen = cur_t.len();
    let mut left64 = unpack4(left);
    match mode {
        5 => {
            let mut t64 = unpack4(prev_t[1]);
            for (dst, &tr) in cur_t.iter_mut().zip(&prev_t[2..tlen + 2]) {
                let tr64 = unpack4(tr);
                let pred = avg4(avg4(left64, tr64), t64);
                t64 = tr64;
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
        }
        6 => {
            for (dst, &tl) in cur_t.iter_mut().zip(&prev_t[..tlen]) {
                let pred = avg4(left64, unpack4(tl));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
        }
        7 => {
            for (dst, &t) in cur_t.iter_mut().zip(&prev_t[1..=tlen]) {
                let pred = avg4(left64, unpack4(t));
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
        }
        _ => {
            let mut tl64 = unpack4(prev_t[0]);
            let mut t64 = unpack4(prev_t[1]);
            for (dst, &tr) in cur_t.iter_mut().zip(&prev_t[2..tlen + 2]) {
                let tr64 = unpack4(tr);
                let pred = avg4(avg4(left64, tl64), avg4(t64, tr64));
                tl64 = t64;
                t64 = tr64;
                left64 = (pred + unpack4(*dst)) & 0x00FF_00FF_00FF_00FF;
                *dst = pack4(left64);
            }
        }
    }
    pack4(left64)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_predictor_mid_tile(
    prev_t: &[u32],
    cur_t: &mut [u32],
    pa_t: &[u16],
    left: u32,
    mode: u8,
) -> u32 {
    let tlen = cur_t.len();
    match mode {
        0 | 14 | 15 => {
            for px in &mut *cur_t {
                *px = px.wrapping_add(ARGB_BLACK);
            }
            cur_t[tlen - 1]
        }
        1 => apply_predictor_mode1(cur_t, left),
        2 => {
            add_row_slice_swar(cur_t, &prev_t[1..=tlen]);
            cur_t[tlen - 1]
        }
        3 => {
            add_row_slice_swar(cur_t, &prev_t[2..tlen + 2]);
            cur_t[tlen - 1]
        }
        4 => {
            add_row_slice_swar(cur_t, &prev_t[..tlen]);
            cur_t[tlen - 1]
        }
        5..=7 | 10 => apply_predictor_modes_blend(prev_t, cur_t, left, mode),
        8 => {
            add_avg_row_slice_swar(cur_t, &prev_t[..tlen], &prev_t[1..=tlen]);
            cur_t[tlen - 1]
        }
        9 => {
            add_avg_row_slice_swar(cur_t, &prev_t[1..=tlen], &prev_t[2..tlen + 2]);
            cur_t[tlen - 1]
        }
        11 => apply_predictor_mode11(prev_t, cur_t, pa_t, left),
        12 => apply_predictor_mode12(prev_t, cur_t, left),
        _ => apply_predictor_mode13(prev_t, cur_t, left),
    }
}

#[cold]
#[inline(never)]
fn apply_predictor_last_px(cur: &mut [u32], prev: &[u32], cur0: u32, n: usize, mode: u8) {
    let left = cur[n - 2];
    let t = prev[n - 1];
    let tl = prev[n - 2];
    let pred = match mode {
        0 | 14 | 15 => ARGB_BLACK,
        1 => left,
        2 => t,
        3 => cur0,
        4 => tl,
        5 => average2(average2(left, cur0), t),
        6 => average2(left, tl),
        7 => average2(left, t),
        8 => average2(tl, t),
        9 => average2(t, cur0),
        10 => average2(average2(left, tl), average2(t, cur0)),
        11 => select_predictor(left, t, tl),
        12 => clamp_add_subtract_full(left, t, tl),
        _ => clamp_add_subtract_half(average2(left, t), tl),
    };
    cur[n - 1] = add_pixels(cur[n - 1], pred);
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_predictor_row(
    prev: &[u32],
    cur: &mut [u32],
    pred_grid_row: &[u32],
    pa_row: &mut Vec<u16>,
    width: usize,
    tile_w: usize,
) {
    let n = width;
    let cur = &mut cur[..n];
    let prev = &prev[..n];
    cur[0] = add_pixels(cur[0], prev[0]);
    let cur0 = cur[0];
    if n == 1 || pred_grid_row.is_empty() {
        return;
    }
    let last_limit = n - 1;
    let mut left = cur0;
    let mut x0 = 1usize;
    let mut ti = 0usize;
    let grid_len = pred_grid_row.len();
    while ti < grid_len {
        let mode = (((pred_grid_row[ti] >> 8) & 0xFF) as u8) & 0x0F;
        let mut ti_end = ti + 1;
        while ti_end < grid_len && ((((pred_grid_row[ti_end] >> 8) & 0xFF) as u8) & 0x0F) == mode {
            ti_end += 1;
        }
        let tile_end = ti_end * tile_w;
        let x1 = tile_end.min(n);
        let xe = x1.min(last_limit);
        if x0 < xe {
            let pa_slice: &[u16] = if mode == 11 {
                let tlen = xe - x0;
                if pa_row.len() < tlen {
                    pa_row.resize(tlen, 0);
                }
                for ((o, &t), &tl) in pa_row[..tlen]
                    .iter_mut()
                    .zip(&prev[x0..xe])
                    .zip(&prev[x0 - 1..xe - 1])
                {
                    let [t0, t1, t2, t3] = t.to_le_bytes();
                    let [l0, l1, l2, l3] = tl.to_le_bytes();
                    *o = (u16::from(t0.abs_diff(l0)) + u16::from(t1.abs_diff(l1)))
                        + (u16::from(t2.abs_diff(l2)) + u16::from(t3.abs_diff(l3)));
                }
                &pa_row[..tlen]
            } else {
                &[]
            };
            left = apply_predictor_mid_tile(
                &prev[x0 - 1..=xe],
                &mut cur[x0..xe],
                pa_slice,
                left,
                mode,
            );
        }
        if x1 >= n {
            apply_predictor_last_px(cur, prev, cur0, n, mode);
            break;
        }
        x0 = x1;
        ti = ti_end;
    }
}

#[inline(never)]
fn apply_cross_color_then_subg_row(
    row_px: &mut [u32],
    cc_grid_row: &[u32],
    width: usize,
    tile_w: usize,
) {
    for (tx, &elem) in cc_grid_row.iter().enumerate() {
        let g_to_r = (elem & 0xFF) as u8 as i8;
        let g_to_b = ((elem >> 8) & 0xFF) as u8 as i8;
        let r_to_b = ((elem >> 16) & 0xFF) as u8 as i8;
        let x0 = tx * tile_w;
        let x1 = (x0 + tile_w).min(width);
        if g_to_r == 0 && g_to_b == 0 && r_to_b == 0 {
            apply_subtract_green_row(&mut row_px[x0..x1]);
            continue;
        }
        let gr = i16::from(g_to_r);
        let gb = i16::from(g_to_b);
        let rb = i16::from(r_to_b);

        let mut gs = [0i16; 8];
        let mut g_u8 = [0u8; 8];
        let mut r0 = [0i16; 8];
        let mut b0 = [0i16; 8];
        let mut chunks = row_px[x0..x1].chunks_exact_mut(8);
        for chunk in chunks.by_ref() {
            for k in 0..8 {
                let v = chunk[k];
                let gu = (v >> 8) as u8;
                g_u8[k] = gu;
                gs[k] = i16::from(gu as i8);
                r0[k] = ((v >> 16) & 0xFF) as i16;
                b0[k] = (v & 0xFF) as i16;
            }
            for k in 0..8 {
                let r_cc = (r0[k] + ((gr * gs[k]) >> 5)) as u8;
                let rs = i16::from(r_cc as i8);
                let b_cc = (b0[k] + ((gb * gs[k]) >> 5) + ((rb * rs) >> 5)) as u8;
                let r = r_cc.wrapping_add(g_u8[k]);
                let b = b_cc.wrapping_add(g_u8[k]);
                chunk[k] = (chunk[k] & 0xFF00_FF00) | (u32::from(r) << 16) | u32::from(b);
            }
        }
        for px in chunks.into_remainder() {
            let v = *px;
            let g_u8 = ((v >> 8) & 0xFF) as i16;
            let gs = i16::from(g_u8 as u8 as i8);
            let r0 = ((v >> 16) & 0xFF) as i16;
            let r_cc = (r0 + ((gr * gs) >> 5)) as u8;
            let rs = i16::from(r_cc as i8);
            let b0 = (v & 0xFF) as i16;
            let b_cc = (b0 + ((gb * gs) >> 5) + ((rb * rs) >> 5)) as u8;
            let r = r_cc.wrapping_add(g_u8 as u8);
            let b = b_cc.wrapping_add(g_u8 as u8);
            *px = (v & 0xFF00_FF00) | (u32::from(r) << 16) | u32::from(b);
        }
    }
}

fn apply_row_nonpred_transforms(
    row: &mut [u32],
    subg: bool,
    cc: Option<(u8, usize, &[u32])>,
    subg_first: bool,
    y: usize,
    width: usize,
) {
    if let Some((size_bits, grid_width, data)) = cc {
        let tile_w = 1usize << size_bits;
        let off = (y >> size_bits) * grid_width;
        if subg && !subg_first {
            apply_cross_color_then_subg_row(row, &data[off..off + grid_width], width, tile_w);
        } else {
            if subg {
                apply_subtract_green_row(row);
            }
            apply_cross_color_row(row, &data[off..off + grid_width], width, tile_w);
        }
    } else if subg {
        apply_subtract_green_row(row);
    }
}

type NonPredFlags<'a> = (bool, Option<(u8, usize, &'a [u32])>, bool);

fn extract_nonpred_flags(trs: &[Vp8lTransform]) -> NonPredFlags<'_> {
    let mut subg = false;
    let mut cc = None;
    let mut subg_first = true;
    for tr in trs.iter().rev() {
        match tr {
            Vp8lTransform::SubtractGreen => {
                if cc.is_some() {
                    subg_first = false;
                }
                subg = true;
            }
            Vp8lTransform::CrossColor {
                size_bits,
                grid_width,
                data,
            } => {
                cc = Some((*size_bits, *grid_width, data.as_slice()));
            }
            Vp8lTransform::Predictor { .. } | Vp8lTransform::ColorIndexing { .. } => {}
        }
    }
    (subg, cc, subg_first)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::inline_always)]
#[inline(always)]
fn apply_pred_pass_inner(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    p_bits: u8,
    p_gw: usize,
    p_data: &[u32],
    pre: NonPredFlags<'_>,
    post: NonPredFlags<'_>,
) {
    let (pre_subg, pre_cc, pre_subg_first) = pre;
    let (post_subg, post_cc, post_subg_first) = post;
    let has_post = post_subg || post_cc.is_some();
    let p_tw = 1usize << p_bits;
    let mut prev_buf = if has_post {
        vec![0u32; width]
    } else {
        Vec::new()
    };
    let mut pa_row = Vec::new();

    {
        let row0 = &mut pixels[..width];
        apply_row_nonpred_transforms(row0, pre_subg, pre_cc, pre_subg_first, 0, width);
        row0[0] = add_pixels(row0[0], ARGB_BLACK);
        if width > 1 {
            let left0 = row0[0];
            apply_predictor_mode1(&mut row0[1..], left0);
        }
        if has_post {
            if height > 1 {
                prev_buf.copy_from_slice(row0);
            }
            apply_row_nonpred_transforms(row0, post_subg, post_cc, post_subg_first, 0, width);
        }
    }

    if !has_post {
        for y in 1..height {
            let row = y * width;
            let (above_all, cur_all) = pixels.split_at_mut(row);
            let cur = &mut cur_all[..width];
            apply_row_nonpred_transforms(cur, pre_subg, pre_cc, pre_subg_first, y, width);
            let p_off = (y >> p_bits) * p_gw;
            let prev = &above_all[row - width..row];
            apply_predictor_row(
                prev,
                cur,
                &p_data[p_off..p_off + p_gw],
                &mut pa_row,
                width,
                p_tw,
            );
        }
        return;
    }

    for y in 1..height {
        let row = y * width;
        let cur = &mut pixels[row..row + width];
        apply_row_nonpred_transforms(cur, pre_subg, pre_cc, pre_subg_first, y, width);
        let p_off = (y >> p_bits) * p_gw;
        apply_predictor_row(
            prev_buf.as_slice(),
            cur,
            &p_data[p_off..p_off + p_gw],
            &mut pa_row,
            width,
            p_tw,
        );
        if post_cc.is_none() && post_subg && y + 1 < height {
            for (dst_p, c) in prev_buf.iter_mut().zip(cur.iter_mut()) {
                let v = *c;
                *dst_p = v;
                let g = v & 0x0000_FF00;
                let rb = ((v & 0x00FF_00FF).wrapping_add((g >> 8) | (g << 8))) & 0x00FF_00FF;
                *c = (v & 0xFF00_FF00) | rb;
            }
        } else {
            if y + 1 < height {
                prev_buf.copy_from_slice(cur);
            }
            apply_row_nonpred_transforms(cur, post_subg, post_cc, post_subg_first, y, width);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_pred_pass_with_level(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    p_bits: u8,
    p_gw: usize,
    p_data: &[u32],
    pre: NonPredFlags<'_>,
    post: NonPredFlags<'_>,
    level: tiff_simd::SimdLevel,
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        pixels,
        |px| apply_pred_pass_inner(px, width, height, p_bits, p_gw, p_data, pre, post),
        |px| apply_pred_pass_inner(px, width, height, p_bits, p_gw, p_data, pre, post),
    );
}

fn apply_inverse_transforms(
    mut pixels: Vec<u32>,
    mut width: usize,
    height: usize,
    transforms: &[Vp8lTransform],
) -> Vec<u32> {
    // Fast L1-cached row-by-row pass for any permutation of Predictor + CrossColor + SubtractGreen
    // (covers both webp-rs `[Pred, CC, SubG]` and libwebp `[SubG, Pred, CC]` / `[Pred, CC]`).
    if width > 0
        && height > 0
        && !transforms
            .iter()
            .any(|t| matches!(t, Vp8lTransform::ColorIndexing { .. }))
    {
        if let Some(pred_idx) = transforms
            .iter()
            .position(|t| matches!(t, Vp8lTransform::Predictor { .. }))
        {
            if let Vp8lTransform::Predictor {
                size_bits: p_bits,
                grid_width: p_gw,
                data: p_data,
            } = &transforms[pred_idx]
            {
                let pre = extract_nonpred_flags(&transforms[pred_idx + 1..]);
                let post = extract_nonpred_flags(&transforms[..pred_idx]);
                apply_pred_pass_with_level(
                    &mut pixels,
                    width,
                    height,
                    *p_bits,
                    *p_gw,
                    p_data,
                    pre,
                    post,
                    tiff_simd::SimdLevel::detect(),
                );
                return pixels;
            }
        } else if !transforms.is_empty() {
            let (subg, cc, subg_first) = extract_nonpred_flags(transforms);
            for y in 0..height {
                let row = y * width;
                let cur = &mut pixels[row..row + width];
                apply_row_nonpred_transforms(cur, subg, cc, subg_first, y, width);
            }
            return pixels;
        }
    }
    let mut pa_row = Vec::new();
    for tr in transforms.iter().rev() {
        match tr {
            Vp8lTransform::SubtractGreen => {
                apply_subtract_green_row(&mut pixels);
            }
            Vp8lTransform::CrossColor {
                size_bits,
                grid_width,
                data,
            } => {
                let tile_w = 1usize << size_bits;
                for y in 0..height {
                    let tile_row = (y >> size_bits) * *grid_width;
                    let row_start = y * width;
                    apply_cross_color_row(
                        &mut pixels[row_start..row_start + width],
                        &data[tile_row..tile_row + *grid_width],
                        width,
                        tile_w,
                    );
                }
            }
            Vp8lTransform::Predictor {
                size_bits,
                grid_width,
                data,
            } => {
                if width > 0 && height > 0 {
                    pixels[0] = add_pixels(pixels[0], ARGB_BLACK);
                    let mut left = pixels[0];
                    for px in &mut pixels[1..width] {
                        left = add_pixels(*px, left);
                        *px = left;
                    }
                    let tile_w = 1usize << size_bits;
                    for y in 1..height {
                        let row = y * width;
                        let (above_all, cur_all) = pixels.split_at_mut(row);
                        let prev = &above_all[row - width..row];
                        let cur = &mut cur_all[..width];
                        let tile_row = (y >> size_bits) * *grid_width;
                        apply_predictor_row(
                            prev,
                            cur,
                            &data[tile_row..tile_row + *grid_width],
                            &mut pa_row,
                            width,
                            tile_w,
                        );
                    }
                }
            }
            Vp8lTransform::ColorIndexing {
                width_bits,
                orig_width,
                palette,
            } => {
                let mut pal = [0u32; 256];
                let copy_n = palette.len().min(256);
                pal[..copy_n].copy_from_slice(&palette[..copy_n]);
                let wb = *width_bits;
                if wb == 0 || width == *orig_width {
                    let mask = if wb == 0 {
                        0xFF
                    } else {
                        (1u32 << (8usize >> wb)) - 1
                    };
                    for px in &mut pixels {
                        *px = pal[((*px >> 8) & mask) as usize];
                    }
                } else {
                    let pixels_per_byte = 1usize << wb;
                    let bits_per_pixel = 8usize >> wb;
                    let mask = (1u32 << bits_per_pixel) - 1;
                    let packed_width = width;
                    let target_w = *orig_width;
                    let mut out = Vec::with_capacity(target_w * height);
                    for y in 0..height {
                        let mut emitted = 0usize;
                        for &px_pack in &pixels[y * packed_width..(y + 1) * packed_width] {
                            let mut val = (px_pack >> 8) & 0xFF;
                            let take = (target_w - emitted).min(pixels_per_byte);
                            for _ in 0..take {
                                out.push(pal[(val & mask) as usize]);
                                val >>= bits_per_pixel;
                            }
                            emitted += take;
                        }
                    }
                    width = target_w;
                    pixels = out;
                }
            }
        }
    }
    pixels
}

fn read_vp8l_transforms(
    reader: &mut BitReader<'_>,
    mut curr_width: usize,
    height: usize,
    budget: &mut Vp8lMemBudget,
) -> Result<(usize, Vec<Vp8lTransform>)> {
    let mut transforms = Vec::new();
    let mut seen_mask = 0u8;

    while reader.read_bits(1)? == 1 {
        let tr_type = reader.read_bits(2)? as u8;
        if (seen_mask & (1 << tr_type)) != 0 {
            return Err(WebpError::InvalidBitstream("duplicate VP8L transform type"));
        }
        seen_mask |= 1 << tr_type;

        match tr_type {
            0 => {
                let size_bits = (reader.read_bits(3)? as u8) + 2;
                let gw = subsampled_size(curr_width, size_bits);
                let gh = subsampled_size(height, size_bits);
                let grid = decode_image_stream(reader, gw, gh, false, true, budget)?;
                transforms.push(Vp8lTransform::Predictor {
                    size_bits,
                    grid_width: gw,
                    data: grid,
                });
            }
            1 => {
                let size_bits = (reader.read_bits(3)? as u8) + 2;
                let gw = subsampled_size(curr_width, size_bits);
                let gh = subsampled_size(height, size_bits);
                let grid = decode_image_stream(reader, gw, gh, false, true, budget)?;
                transforms.push(Vp8lTransform::CrossColor {
                    size_bits,
                    grid_width: gw,
                    data: grid,
                });
            }
            2 => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            3 => {
                let table_size = (reader.read_bits(8)? as usize) + 1;
                let mut palette = decode_image_stream(reader, table_size, 1, false, true, budget)?;
                for i in 1..palette.len() {
                    palette[i] = add_pixels(palette[i], palette[i - 1]);
                }
                let width_bits = if table_size <= 2 {
                    3
                } else if table_size <= 4 {
                    2
                } else {
                    u8::from(table_size <= 16)
                };
                let orig_width = curr_width;
                if width_bits > 0 {
                    curr_width = curr_width.div_ceil(1usize << width_bits);
                }
                transforms.push(Vp8lTransform::ColorIndexing {
                    width_bits,
                    orig_width,
                    palette,
                });
            }
            _ => unreachable!(),
        }
    }
    Ok((curr_width, transforms))
}

pub(crate) fn decode_vp8l_raw(data: &[u8], width: u32, height: u32) -> Result<Vec<u32>> {
    decode_vp8l_raw_with_limit(data, width, height, 16_384 * 16_384)
}

fn decode_alpha_u8_predictor_row(
    prev: &[u8],
    cur: &mut [u8],
    pred_grid_row: &[u32],
    width: usize,
    tile_w: usize,
) {
    let n = width.min(cur.len()).min(prev.len());
    if n == 0 {
        return;
    }
    let cur = &mut cur[..n];
    let prev = &prev[..n];
    cur[0] = cur[0].wrapping_add(prev[0]);
    let cur0 = cur[0];
    for (tx, &elem) in pred_grid_row.iter().enumerate() {
        let x0 = (tx * tile_w).max(1);
        if x0 >= n {
            break;
        }
        let x1 = ((tx + 1) * tile_w).min(n);
        if x0 >= x1 {
            continue;
        }
        let xe = x1.min(n - 1);
        let mode = (((elem >> 8) & 0xFF) as u8) & 0x0F;
        let mut left = cur[x0 - 1];
        match mode {
            0 | 14 | 15 => {}
            1 => {
                for px in &mut cur[x0..x1] {
                    left = px.wrapping_add(left);
                    *px = left;
                }
            }
            2 => {
                for (dst, &top) in cur[x0..x1].iter_mut().zip(&prev[x0..x1]) {
                    *dst = dst.wrapping_add(top);
                }
            }
            3 => {
                if x0 < xe {
                    for (dst, &tr) in cur[x0..xe].iter_mut().zip(&prev[x0 + 1..=xe]) {
                        *dst = dst.wrapping_add(tr);
                    }
                }
                if x1 == n {
                    cur[n - 1] = cur[n - 1].wrapping_add(cur0);
                }
            }
            4 => {
                for (dst, &tl) in cur[x0..x1].iter_mut().zip(&prev[x0 - 1..x1 - 1]) {
                    *dst = dst.wrapping_add(tl);
                }
            }
            5 => {
                if x0 < xe {
                    for (dst, (&t, &tr)) in cur[x0..xe]
                        .iter_mut()
                        .zip(prev[x0..xe].iter().zip(&prev[x0 + 1..=xe]))
                    {
                        let pred = ((u16::from(left) + u16::from(tr)) >> 1) as u8;
                        let pred = ((u16::from(pred) + u16::from(t)) >> 1) as u8;
                        left = dst.wrapping_add(pred);
                        *dst = left;
                    }
                }
                if x1 == n {
                    let pred = ((u16::from(left) + u16::from(cur0)) >> 1) as u8;
                    let pred = ((u16::from(pred) + u16::from(prev[n - 1])) >> 1) as u8;
                    cur[n - 1] = cur[n - 1].wrapping_add(pred);
                }
            }
            6 => {
                for (dst, &tl) in cur[x0..x1].iter_mut().zip(&prev[x0 - 1..x1 - 1]) {
                    let pred = ((u16::from(left) + u16::from(tl)) >> 1) as u8;
                    left = dst.wrapping_add(pred);
                    *dst = left;
                }
            }
            7 => {
                for (dst, &t) in cur[x0..x1].iter_mut().zip(&prev[x0..x1]) {
                    let pred = ((u16::from(left) + u16::from(t)) >> 1) as u8;
                    left = dst.wrapping_add(pred);
                    *dst = left;
                }
            }
            8 => {
                for (dst, (&tl, &t)) in cur[x0..x1]
                    .iter_mut()
                    .zip(prev[x0 - 1..x1 - 1].iter().zip(&prev[x0..x1]))
                {
                    let pred = ((u16::from(tl) + u16::from(t)) >> 1) as u8;
                    *dst = dst.wrapping_add(pred);
                }
            }
            9 => {
                if x0 < xe {
                    for (dst, (&t, &tr)) in cur[x0..xe]
                        .iter_mut()
                        .zip(prev[x0..xe].iter().zip(&prev[x0 + 1..=xe]))
                    {
                        let pred = ((u16::from(t) + u16::from(tr)) >> 1) as u8;
                        *dst = dst.wrapping_add(pred);
                    }
                }
                if x1 == n {
                    let pred = ((u16::from(prev[n - 1]) + u16::from(cur0)) >> 1) as u8;
                    cur[n - 1] = cur[n - 1].wrapping_add(pred);
                }
            }
            10 => {
                if x0 < xe {
                    for (dst, ((&tl, &t), &tr)) in cur[x0..xe].iter_mut().zip(
                        prev[x0 - 1..xe - 1]
                            .iter()
                            .zip(&prev[x0..xe])
                            .zip(&prev[x0 + 1..=xe]),
                    ) {
                        let a = (u16::from(left) + u16::from(tl)) >> 1;
                        let b = (u16::from(t) + u16::from(tr)) >> 1;
                        let pred = ((a + b) >> 1) as u8;
                        left = dst.wrapping_add(pred);
                        *dst = left;
                    }
                }
                if x1 == n {
                    let a = (u16::from(left) + u16::from(prev[n - 2])) >> 1;
                    let b = (u16::from(prev[n - 1]) + u16::from(cur0)) >> 1;
                    let pred = ((a + b) >> 1) as u8;
                    cur[n - 1] = cur[n - 1].wrapping_add(pred);
                }
            }
            12 => {
                for (dst, (&t, &tl)) in cur[x0..x1]
                    .iter_mut()
                    .zip(prev[x0..x1].iter().zip(&prev[x0 - 1..x1 - 1]))
                {
                    let pred = (i32::from(left) + i32::from(t) - i32::from(tl)).clamp(0, 255) as u8;
                    left = dst.wrapping_add(pred);
                    *dst = left;
                }
            }
            _ => {
                for (dst, (&t, &tl)) in cur[x0..x1]
                    .iter_mut()
                    .zip(prev[x0..x1].iter().zip(&prev[x0 - 1..x1 - 1]))
                {
                    let avg = i32::from(((u16::from(left) + u16::from(t)) >> 1) as u8);
                    let pred = (avg + (avg - i32::from(tl)) / 2).clamp(0, 255) as u8;
                    left = dst.wrapping_add(pred);
                    *dst = left;
                }
            }
        }
    }
}

pub(crate) fn decode_vp8l_alpha_with_budget(
    data: &[u8],
    width: u32,
    height: u32,
    max_memory_bytes: Option<usize>,
    max_single_alloc_bytes: Option<usize>,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(WebpError::InvalidInput("invalid VP8L dimensions"));
    }
    let mut budget = Vp8lMemBudget::new(
        u64::from(width) * u64::from(height),
        max_memory_bytes,
        max_single_alloc_bytes,
    );
    let mut reader = BitReader::new(data);
    let w = width as usize;
    let h = height as usize;
    let (curr_width, transforms) = read_vp8l_transforms(&mut reader, w, h, &mut budget)?;
    let raw_pixels = decode_image_stream(&mut reader, curr_width, h, true, false, &mut budget)?;
    match transforms.as_slice() {
        [] => Ok(raw_pixels.into_iter().map(|s| (s >> 8) as u8).collect()),
        [
            Vp8lTransform::ColorIndexing {
                width_bits,
                orig_width,
                palette,
            },
        ] => {
            let mut pal = [0u8; 256];
            for (dst, &src) in pal.iter_mut().zip(palette.iter().take(256)) {
                *dst = (src >> 8) as u8;
            }
            let wb = *width_bits;
            if wb == 0 {
                return Ok(raw_pixels
                    .into_iter()
                    .map(|px| pal[((px >> 8) & 0xFF) as usize])
                    .collect());
            }
            let pixels_per_byte = 1usize << wb;
            let bits_per_pixel = 8usize >> wb;
            let mask = (1u32 << bits_per_pixel) - 1;
            let target_w = *orig_width;
            let mut out = vec![0u8; target_w * h];
            for (out_row, packed_row) in out
                .chunks_exact_mut(target_w)
                .zip(raw_pixels.chunks_exact(curr_width))
            {
                let mut chunks = out_row.chunks_exact_mut(pixels_per_byte);
                for (dst, &px_pack) in chunks.by_ref().zip(packed_row) {
                    let mut val = (px_pack >> 8) & 0xFF;
                    for slot in dst {
                        *slot = pal[(val & mask) as usize];
                        val >>= bits_per_pixel;
                    }
                }
                let rem = chunks.into_remainder();
                if !rem.is_empty()
                    && let Some(&last_pack) = packed_row.last()
                {
                    let mut val = (last_pack >> 8) & 0xFF;
                    for slot in rem {
                        *slot = pal[(val & mask) as usize];
                        val >>= bits_per_pixel;
                    }
                }
            }
            Ok(out)
        }
        [
            Vp8lTransform::Predictor {
                size_bits,
                grid_width,
                data: p_data,
            },
        ] if p_data.iter().all(|&p| ((p >> 8) & 0x0F) != 11) => {
            let mut out: Vec<u8> = raw_pixels.into_iter().map(|s| (s >> 8) as u8).collect();
            if w > 0 && h > 0 {
                let mut left = out[0];
                for px in &mut out[1..w] {
                    left = px.wrapping_add(left);
                    *px = left;
                }
                let tile_w = 1usize << size_bits;
                for y in 1..h {
                    let row = y * w;
                    let (above_all, cur_all) = out.split_at_mut(row);
                    let prev = &above_all[row - w..row];
                    let cur = &mut cur_all[..w];
                    let tile_row = (y >> size_bits) * *grid_width;
                    decode_alpha_u8_predictor_row(
                        prev,
                        cur,
                        &p_data[tile_row..tile_row + *grid_width],
                        w,
                        tile_w,
                    );
                }
            }
            Ok(out)
        }
        _ => {
            let argb = apply_inverse_transforms(raw_pixels, curr_width, h, &transforms);
            Ok(argb.into_iter().map(|s| (s >> 8) as u8).collect())
        }
    }
}

pub(crate) fn decode_vp8l_raw_with_options(
    data: &[u8],
    width: u32,
    height: u32,
    max_pixels: u64,
    max_memory_bytes: Option<usize>,
    max_single_alloc_bytes: Option<usize>,
) -> Result<Vec<u32>> {
    let h = height as usize;
    let mut budget = Vp8lMemBudget::new(max_pixels, max_memory_bytes, max_single_alloc_bytes);

    let mut reader = BitReader::new(data);
    let (curr_width, transforms) =
        read_vp8l_transforms(&mut reader, width as usize, h, &mut budget)?;
    let hdr = read_vp8l_stream_header(&mut reader, curr_width, h, true, &mut budget)?;
    let raw_pixels = decode_image_stream_u32(&mut reader, &hdr, curr_width, h)?;
    let hdr_bytes = hdr.budget_bytes;
    drop(hdr);
    budget.release(hdr_bytes);
    Ok(apply_inverse_transforms(
        raw_pixels,
        curr_width,
        h,
        &transforms,
    ))
}

pub(crate) fn decode_vp8l_raw_with_limit(
    data: &[u8],
    width: u32,
    height: u32,
    max_pixels: u64,
) -> Result<Vec<u32>> {
    decode_vp8l_raw_with_options(data, width, height, max_pixels, None, None)
}

/// Decode a `VP8L` lossless chunk into `(width, height, has_alpha, argb_u32_pixels)`.
pub fn decode_vp8l_argb(data: &[u8]) -> Result<(u32, u32, bool, Vec<u32>)> {
    let hdr = parse_vp8l_header(data)?;
    let pixels = decode_vp8l_raw(&data[5..], hdr.width, hdr.height)?;
    Ok((hdr.width, hdr.height, hdr.has_alpha, pixels))
}

pub(crate) fn decode_vp8l_rgba_with_options(
    data: &[u8],
    max_pixels: u64,
    max_memory_bytes: Option<usize>,
    max_single_alloc_bytes: Option<usize>,
) -> Result<(u32, u32, bool, Vec<u8>)> {
    let hdr = parse_vp8l_header(data)?;
    let argb = decode_vp8l_raw_with_options(
        &data[5..],
        hdr.width,
        hdr.height,
        max_pixels,
        max_memory_bytes,
        max_single_alloc_bytes,
    )?;
    let mut rgba = vec![0u8; argb.len() * 4];
    let n4 = argb.len() / 4;
    for (dst16, src4) in rgba[..n4 * 16]
        .chunks_exact_mut(16)
        .zip(argb[..n4 * 4].chunks_exact(4))
    {
        for k in 0..4 {
            let px = src4[k];
            let swapped = (px & 0xFF00_FF00) | ((px & 0xFF) << 16) | ((px >> 16) & 0xFF);
            dst16[k * 4..k * 4 + 4].copy_from_slice(&swapped.to_le_bytes());
        }
    }
    for (dst, &px) in rgba[n4 * 16..].chunks_exact_mut(4).zip(&argb[n4 * 4..]) {
        let swapped = (px & 0xFF00_FF00) | ((px & 0xFF) << 16) | ((px >> 16) & 0xFF);
        dst.copy_from_slice(&swapped.to_le_bytes());
    }
    Ok((hdr.width, hdr.height, hdr.has_alpha, rgba))
}

pub(crate) fn decode_vp8l_rgba_with_limit(
    data: &[u8],
    max_pixels: u64,
) -> Result<(u32, u32, bool, Vec<u8>)> {
    decode_vp8l_rgba_with_options(data, max_pixels, None, None)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn pack_argb_to_rgb_slice_inner(argb: &[u32], rgb: &mut [u8]) {
    let (dst_chunks, dst_rem) = rgb.as_chunks_mut::<24>();
    let (src_chunks, src_rem) = argb.as_chunks::<8>();
    for (dst24, src8) in dst_chunks.iter_mut().zip(src_chunks) {
        let q0 = u64::from((src8[0] << 8).swap_bytes());
        let q1 = u64::from((src8[1] << 8).swap_bytes());
        let q2 = u64::from((src8[2] << 8).swap_bytes());
        let q3 = u64::from((src8[3] << 8).swap_bytes());
        let q4 = u64::from((src8[4] << 8).swap_bytes());
        let q5 = u64::from((src8[5] << 8).swap_bytes());
        let q6 = u64::from((src8[6] << 8).swap_bytes());
        let q7 = u64::from((src8[7] << 8).swap_bytes());
        let out0 = (q0 | (q1 << 24) | (q2 << 48)).to_le_bytes();
        let out1 = ((q2 >> 16) | (q3 << 8) | (q4 << 32) | (q5 << 56)).to_le_bytes();
        let out2 = ((q5 >> 8) | (q6 << 16) | (q7 << 40)).to_le_bytes();
        *dst24 = [
            out0[0], out0[1], out0[2], out0[3], out0[4], out0[5], out0[6], out0[7], out1[0],
            out1[1], out1[2], out1[3], out1[4], out1[5], out1[6], out1[7], out2[0], out2[1],
            out2[2], out2[3], out2[4], out2[5], out2[6], out2[7],
        ];
    }
    for (dst3, &px) in dst_rem.chunks_exact_mut(3).zip(src_rem) {
        dst3[0] = (px >> 16) as u8;
        dst3[1] = (px >> 8) as u8;
        dst3[2] = px as u8;
    }
}

pub(crate) fn pack_argb_to_rgb_with_level(
    argb: &[u32],
    rgb: &mut [u8],
    level: tiff_simd::SimdLevel,
) {
    tiff_simd::dispatch_fast_ctx_with_level(
        level,
        (argb, rgb),
        |(a, r)| pack_argb_to_rgb_slice_inner(a, r),
        |(a, r)| pack_argb_to_rgb_slice_inner(a, r),
    );
}

#[inline(never)]
fn pack_argb_to_rgb_vec(argb: &[u32]) -> Vec<u8> {
    let mut rgb = vec![0u8; argb.len() * 3];
    pack_argb_to_rgb_with_level(argb, &mut rgb, tiff_simd::SimdLevel::detect());
    rgb
}

pub(crate) fn decode_vp8l_rgb_with_options(
    data: &[u8],
    max_pixels: u64,
    max_memory_bytes: Option<usize>,
    max_single_alloc_bytes: Option<usize>,
) -> Result<(u32, u32, Vec<u8>)> {
    let hdr = parse_vp8l_header(data)?;
    let argb = decode_vp8l_raw_with_options(
        &data[5..],
        hdr.width,
        hdr.height,
        max_pixels,
        max_memory_bytes,
        max_single_alloc_bytes,
    )?;
    let rgb = pack_argb_to_rgb_vec(&argb);
    Ok((hdr.width, hdr.height, rgb))
}

pub(crate) fn decode_vp8l_rgb_with_limit(
    data: &[u8],
    max_pixels: u64,
) -> Result<(u32, u32, Vec<u8>)> {
    decode_vp8l_rgb_with_options(data, max_pixels, None, None)
}

/// Decode a `VP8L` lossless chunk into `(width, height, has_alpha, rgba_bytes)`.
pub fn decode_vp8l_rgba(data: &[u8]) -> Result<(u32, u32, bool, Vec<u8>)> {
    decode_vp8l_rgba_with_limit(data, 16_384 * 16_384)
}

/// Decode a `VP8L` lossless chunk into `(width, height, rgb_bytes)` (discarding alpha).
pub fn decode_vp8l_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    decode_vp8l_rgb_with_limit(data, 16_384 * 16_384)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

struct HuffmanScratch {
    active: Vec<(usize, u64)>,
    slab_w: Vec<u64>,
    slab_lr: Vec<(i32, i32)>,
    curr: Vec<usize>,
    pairs: Vec<usize>,
    next: Vec<usize>,
    dfs: Vec<usize>,
    lengths: Vec<u8>,
    bcode_lengths: [u8; 19],
}

impl HuffmanScratch {
    fn new() -> Self {
        Self {
            active: Vec::with_capacity(512),
            slab_w: Vec::with_capacity(4096),
            slab_lr: Vec::with_capacity(4096),
            curr: Vec::with_capacity(1024),
            pairs: Vec::with_capacity(512),
            next: Vec::with_capacity(1024),
            dfs: Vec::with_capacity(512),
            lengths: Vec::with_capacity(2330),
            bcode_lengths: [0u8; 19],
        }
    }
}

fn compute_code_lengths_into(freqs: &[u32], max_bits: usize, sc: &mut HuffmanScratch) {
    if sc.lengths.len() < freqs.len() {
        sc.lengths.resize(freqs.len(), 0);
    }
    sc.lengths[..freqs.len()].fill(0);
    sc.active.clear();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            sc.active.push((sym, u64::from(f)));
        }
    }

    if sc.active.is_empty() {
        return;
    }
    if sc.active.len() == 1 {
        sc.lengths[sc.active[0].0] = 1;
        return;
    }
    if sc.active.len() == 2 {
        sc.lengths[sc.active[0].0] = 1;
        sc.lengths[sc.active[1].0] = 1;
        return;
    }

    sc.active
        .sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let k = sc.active.len();
    sc.slab_w.clear();
    sc.slab_lr.clear();
    for &(s, w) in &sc.active {
        sc.slab_w.push(w);
        sc.slab_lr.push((!(s as i32), -1));
    }

    sc.curr.clear();
    for _level in 0..max_bits {
        sc.pairs.clear();
        let mut i = 0;
        while i + 1 < sc.curr.len() {
            let l_idx = sc.curr[i];
            let r_idx = sc.curr[i + 1];
            let w = sc.slab_w[l_idx].saturating_add(sc.slab_w[r_idx]);
            let node_idx = sc.slab_w.len();
            sc.slab_w.push(w);
            sc.slab_lr.push((l_idx as i32, r_idx as i32));
            sc.pairs.push(node_idx);
            i += 2;
        }
        sc.next.clear();
        let (mut bi, mut pi) = (0usize, 0usize);
        while bi < k && pi < sc.pairs.len() {
            if sc.slab_w[bi] <= sc.slab_w[sc.pairs[pi]] {
                sc.next.push(bi);
                bi += 1;
            } else {
                sc.next.push(sc.pairs[pi]);
                pi += 1;
            }
        }
        while bi < k {
            sc.next.push(bi);
            bi += 1;
        }
        while pi < sc.pairs.len() {
            sc.next.push(sc.pairs[pi]);
            pi += 1;
        }
        core::mem::swap(&mut sc.curr, &mut sc.next);
    }

    let take_count = (2 * k - 2).min(sc.curr.len());
    sc.dfs.clear();
    sc.dfs.extend_from_slice(&sc.curr[..take_count]);
    while let Some(idx) = sc.dfs.pop() {
        let (left, right) = sc.slab_lr[idx];
        if left < 0 {
            sc.lengths[(!left) as usize] += 1;
        } else {
            sc.dfs.push(left as usize);
            sc.dfs.push(right as usize);
        }
    }
}

fn assign_canonical_codes_into(lengths: &[u8], out_codes: &mut [(u32, u8)]) {
    let mut counts = [0u32; MAX_HUFFMAN_BITS + 1];
    let mut non_zero = 0usize;
    let mut single_sym = 0usize;
    for (sym, &l) in lengths.iter().enumerate() {
        out_codes[sym] = (0, 0);
        if l > 0 {
            counts[usize::from(l)] += 1;
            non_zero += 1;
            single_sym = sym;
        }
    }
    if non_zero == 1 {
        out_codes[single_sym] = (0, 0);
        return;
    }
    let mut next_code = [0u32; MAX_HUFFMAN_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_HUFFMAN_BITS {
        code = (code + counts[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            let lu = usize::from(l);
            let msb = next_code[lu];
            next_code[lu] += 1;
            out_codes[sym] = (reverse_bits(msb, lu), l);
        }
    }
}

fn rle_encode_code_lengths(slice: &[u8]) -> (Vec<(usize, u32, u8)>, [u32; 19]) {
    let mut tokens: Vec<(usize, u32, u8)> = Vec::with_capacity(slice.len());
    let mut bcode_freqs = [0u32; 19];
    let mut i = 0usize;
    let mut prev_nonzero = 8u8;
    while i < slice.len() {
        let cur = slice[i];
        let mut run = 1usize;
        while i + run < slice.len() && slice[i + run] == cur {
            run += 1;
        }
        if cur == 0 {
            while run >= 11 {
                let take = run.min(138);
                tokens.push((18, (take - 11) as u32, 7));
                bcode_freqs[18] += 1;
                run -= take;
                i += take;
            }
            while run >= 3 {
                let take = run.min(10);
                tokens.push((17, (take - 3) as u32, 3));
                bcode_freqs[17] += 1;
                run -= take;
                i += take;
            }
            while run > 0 {
                tokens.push((0, 0, 0));
                bcode_freqs[0] += 1;
                run -= 1;
                i += 1;
            }
        } else {
            if cur == prev_nonzero && run >= 3 {
                let take = run.min(6);
                tokens.push((16, (take - 3) as u32, 2));
                bcode_freqs[16] += 1;
                run -= take;
                i += take;
            } else {
                tokens.push((usize::from(cur), 0, 0));
                bcode_freqs[usize::from(cur)] += 1;
                prev_nonzero = cur;
                run -= 1;
                i += 1;
            }
            while run >= 3 {
                let take = run.min(6);
                tokens.push((16, (take - 3) as u32, 2));
                bcode_freqs[16] += 1;
                run -= take;
                i += take;
            }
            while run > 0 {
                tokens.push((usize::from(cur), 0, 0));
                bcode_freqs[usize::from(cur)] += 1;
                run -= 1;
                i += 1;
            }
        }
    }
    (tokens, bcode_freqs)
}

fn write_prefix_code(
    writer: &mut BitWriter,
    freqs: &[u32],
    out_codes: &mut [(u32, u8)],
    sc: &mut HuffmanScratch,
) {
    out_codes[..freqs.len()].fill((0, 0));
    let mut act_count = 0usize;
    let mut s0 = 0usize;
    let mut s1 = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            if act_count == 0 {
                s0 = sym;
            } else if act_count == 1 {
                s1 = sym;
            }
            act_count += 1;
        }
    }
    if act_count == 0 {
        writer.write_bits(1, 1);
        writer.write_bits(0, 1);
        writer.write_bits(0, 1);
        writer.write_bits(0, 1);
        return;
    }
    if act_count == 1 && s0 < 256 {
        let s = s0 as u32;
        writer.write_bits(1, 1);
        writer.write_bits(0, 1);
        if s <= 1 {
            writer.write_bits(0, 1);
            writer.write_bits(s, 1);
        } else {
            writer.write_bits(1, 1);
            writer.write_bits(s, 8);
        }
        return;
    }
    if act_count == 2 && s0 < 256 && s1 < 256 {
        writer.write_bits(1, 1);
        writer.write_bits(1, 1);
        if s0 <= 1 {
            writer.write_bits(0, 1);
            writer.write_bits(s0 as u32, 1);
        } else {
            writer.write_bits(1, 1);
            writer.write_bits(s0 as u32, 8);
        }
        writer.write_bits(s1 as u32, 8);
        out_codes[s0] = (0, 1);
        out_codes[s1] = (1, 1);
        return;
    }

    compute_code_lengths_into(freqs, MAX_HUFFMAN_BITS, sc);
    assign_canonical_codes_into(&sc.lengths[..freqs.len()], &mut out_codes[..freqs.len()]);

    let mut trimmed_len = freqs.len();
    for (i, &l) in sc.lengths[..freqs.len()].iter().enumerate().rev() {
        if l != 0 {
            trimmed_len = (i + 1).max(2);
            break;
        }
    }

    let (use_max, tokens, bcode_freqs) = if freqs.len() - trimmed_len > 32 {
        let (tt, bf) = rle_encode_code_lengths(&sc.lengths[..trimmed_len]);
        (Some(tt.len()), tt, bf)
    } else {
        let (ft, ff) = rle_encode_code_lengths(&sc.lengths[..freqs.len()]);
        (None, ft, ff)
    };

    compute_code_lengths_into(&bcode_freqs, 7, sc);
    sc.bcode_lengths.copy_from_slice(&sc.lengths[..19]);
    let mut bcode_codes = [(0u32, 0u8); 19];
    assign_canonical_codes_into(&sc.bcode_lengths, &mut bcode_codes);

    let mut num_cl = 4usize;
    for idx in (4..19).rev() {
        if sc.bcode_lengths[CODE_LENGTH_CODE_ORDER[idx]] != 0 {
            num_cl = idx + 1;
            break;
        }
    }

    writer.write_bits(0, 1); // normal tree
    writer.write_bits((num_cl - 4) as u32, 4);
    for &sym in CODE_LENGTH_CODE_ORDER.iter().take(num_cl) {
        writer.write_bits(u32::from(sc.bcode_lengths[sym]), 3);
    }

    if let Some(max_sym) = use_max {
        let val = (max_sym - 2) as u32;
        let bits_needed = u32::BITS - val.max(1).leading_zeros();
        let k = (bits_needed.saturating_sub(1) / 2).min(7);
        let length_nbits = (2 + 2 * k) as u8;
        writer.write_bits(1, 1);
        writer.write_bits(k, 3);
        writer.write_bits(val, length_nbits);
    } else {
        writer.write_bits(0, 1);
    }

    for (sym, ex, eb) in tokens {
        let (c, l) = bcode_codes[sym];
        writer.write_bits(c, l);
        writer.write_bits(ex, eb);
    }
}

#[inline]
const fn encode_lz77_prefix(val: usize) -> (usize, u32, u8) {
    let v = val - 1;
    if v < 4 {
        return (v, 0, 0);
    }
    let eb = (usize::BITS - v.leading_zeros() - 2) as u8;
    let bit = (v >> eb) & 1;
    let sym = 2 * (eb as usize) + 2 + bit;
    let base = (2 + bit) << eb;
    (sym, (v - base) as u32, eb)
}

#[derive(Clone, Copy)]
enum RawMatchToken {
    Lit(u32),
    Copy { len: u16, dist_code: u32 },
}

#[derive(Clone, Copy)]
enum EncodedToken {
    Literal(u32),
    Copy {
        len_sym: u8,
        len_eb: u8,
        dist_sym: u8,
        dist_eb: u8,
        len_ex: u16,
        dist_ex: u32,
    },
    Cache(u16),
}

const _: () = assert!(core::mem::size_of::<EncodedToken>() <= 12);
const _: () = assert!(core::mem::size_of::<(EncodedToken, u16)>() <= 16);

// Inverse LUT for `DISTANCE_MAP`: `(dy in 0..=8, dx + 8 in 0..=16)` -> 1-based distance code (0 if none).
const INV_DIST_LUT: [[u8; 17]; 9] = {
    let mut tab = [[0u8; 17]; 9];
    let mut i = 0;
    while i < 120 {
        let (dx, dy) = DISTANCE_MAP[i];
        tab[dy as usize][(dx + 8) as usize] = (i + 1) as u8;
        i += 1;
    }
    tab
};

#[inline]
fn linear_to_dist_code(dist: usize, width: usize) -> usize {
    if width >= 16 && dist <= 8 * width + 8 {
        let dy = (dist + 7) / width;
        if dy <= 8 {
            let dx = (dist as isize) - (dy as isize) * (width as isize);
            if (-7..=8).contains(&dx) {
                let code = INV_DIST_LUT[dy][(dx + 8) as usize];
                if code != 0 {
                    return usize::from(code);
                }
            }
        }
    }
    dist + 120
}

#[inline]
fn dist_code_eb(dist_code: usize) -> u32 {
    if dist_code <= 4 {
        0
    } else {
        let v = dist_code - 1;
        usize::BITS - v.leading_zeros() - 2
    }
}

#[derive(Clone, Copy)]
struct MatchCand {
    len: usize,
    dist_code: usize,
    score: i32,
}

struct LitBitModel {
    g: [u8; 256],
    r: [u8; 256],
    b: [u8; 256],
    a: [u8; 256],
    avg_half_bits: i32,
}

impl LitBitModel {
    #[inline]
    fn px_half_bits(&self, px: u32) -> i32 {
        i32::from(self.g[((px >> 8) & 0xFF) as usize])
            + i32::from(self.r[((px >> 16) & 0xFF) as usize])
            + i32::from(self.b[(px & 0xFF) as usize])
            + i32::from(self.a[((px >> 24) & 0xFF) as usize])
    }

    #[inline]
    fn span_half_bits(&self, pixels: &[u32], pos: usize, len: usize) -> i32 {
        if len <= 6 {
            let mut sum = 0i32;
            for &px in &pixels[pos..pos + len] {
                sum += self.px_half_bits(px);
            }
            sum
        } else {
            let mut sum = 0i32;
            for &px in &pixels[pos..pos + 4] {
                sum += self.px_half_bits(px);
            }
            sum + ((len - 4) as i32) * self.avg_half_bits
        }
    }
}

#[inline]
fn match_len_eb(m: usize) -> i32 {
    if m <= 4 {
        0
    } else {
        (usize::BITS - (m - 1).leading_zeros() - 2) as i32
    }
}

#[inline]
fn est_copy_half_bits(len: usize, dc: usize, single_channel: bool) -> i32 {
    let base_bits = if dc == 2 {
        if single_channel { 8 } else { 9 }
    } else if dc <= 4 {
        if single_channel { 7 } else { 8 }
    } else if dc <= 12 {
        if single_channel { 9 } else { 10 }
    } else if dc <= 32 {
        10
    } else if dc <= 120 {
        if single_channel { 10 } else { 11 }
    } else if single_channel {
        if dc <= 1024 {
            10
        } else if dc <= 16_384 {
            12
        } else {
            14
        }
    } else {
        12
    };
    let eb = if dc == 2 { 0 } else { dist_code_eb(dc) as i32 };
    (base_bits + eb + match_len_eb(len)) * 2
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn find_best_match_at(
    pixels: &[u32],
    pos: usize,
    width: usize,
    lit_model: &LitBitModel,
    head2: &[u32],
    prev2: &[u32],
    head3: &[u32],
    prev3: &[u32],
    head4: &[u32],
    prev4: &[u32],
    max_chain: usize,
    dm_limit: usize,
    single_channel: bool,
    seed_best: MatchCand,
) -> MatchCand {
    const HASH_BITS: usize = 18;
    const MAX_BACKWARD_LIMIT: usize = (1 << 20) - 120;
    let hash_pair = |a: u32, b: u32| -> usize {
        (((a.wrapping_mul(0x9E37_79B1)) ^ (b.wrapping_mul(0x85EB_CA77))) >> (32 - HASH_BITS))
            as usize
    };
    let hash_tri = |a: u32, b: u32, c: u32| -> usize {
        let h =
            a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
        (h >> (32 - HASH_BITS)) as usize
    };
    let hash_quad = |a: u32, b: u32, c: u32, d: u32| -> usize {
        let h = a.wrapping_mul(0x9E37_79B1)
            ^ b.wrapping_mul(0x85EB_CA77)
            ^ c.wrapping_mul(0xC2B2_AE3D)
            ^ d.wrapping_mul(0x27D4_EB2F);
        (h >> (32 - HASH_BITS)) as usize
    };

    let mut best = seed_best;
    if pos == 0 || best.len >= 256 {
        return best;
    }

    let max_match = (pixels.len() - pos).min(4096);
    let cur_px = pixels[pos];

    // Fast path for dist == 1 horizontal RLE runs (DISTANCE_MAP[1] => dist_code = 2).
    if pixels[pos - 1] == cur_px && seed_best.len < 16 {
        let mut m = 1usize;
        while m < max_match && pixels[pos + m] == cur_px {
            m += 1;
        }
        let lit_hb = if m <= 8 {
            (m as i32) * lit_model.px_half_bits(cur_px)
        } else {
            (m as i32) * lit_model.px_half_bits(cur_px).max(4)
        };
        let copy_hb = est_copy_half_bits(m, 2, single_channel);
        let gain = lit_hb - copy_hb;
        if gain > best.score {
            best = MatchCand {
                len: m,
                dist_code: 2,
                score: gain,
            };
            if m >= 256 {
                return best;
            }
        }
    }

    if seed_best.len < 12 {
        for (dc_idx, &(dx, dy)) in DISTANCE_MAP[..dm_limit].iter().enumerate() {
            if dc_idx == 1 {
                continue;
            }
            let d = isize::from(dy) * (width as isize) + isize::from(dx);
            if d >= 1 && (d as usize) <= pos {
                let src = pos - (d as usize);
                if (best.len < 4
                    || (best.len < max_match
                        && pixels[src + best.len - 1] == pixels[pos + best.len - 1]))
                    && pixels[src] == cur_px
                {
                    let mut m = 1usize;
                    while m < max_match && pixels[src + m] == pixels[pos + m] {
                        m += 1;
                    }
                    if single_channel && m == 2 {
                        continue;
                    }
                    let copy_half_bits = est_copy_half_bits(m, dc_idx + 1, single_channel);
                    let gain = lit_model.span_half_bits(pixels, pos, m) - copy_half_bits;
                    if gain > best.score {
                        best = MatchCand {
                            len: m,
                            dist_code: dc_idx + 1,
                            score: gain,
                        };
                        if m >= 256 {
                            return best;
                        }
                    }
                }
            }
        }
    }

    if !head4.is_empty() && pos + 3 < pixels.len() && best.len < 256 {
        let h4 = hash_quad(cur_px, pixels[pos + 1], pixels[pos + 2], pixels[pos + 3]);
        let mut cur = head4[h4];
        let mut steps = 0usize;
        while cur != u32::MAX && steps < max_chain {
            let src = cur as usize;
            let dist = pos - src;
            if dist > MAX_BACKWARD_LIMIT || (single_channel && steps >= 12 && dist > 65_536) {
                break;
            }
            if (best.len < 6
                || (pixels[src + best.len - 1] == pixels[pos + best.len - 1]
                    && pixels[src + best.len / 2] == pixels[pos + best.len / 2]))
                && pixels[src] == cur_px
                && pixels[src + 1] == pixels[pos + 1]
                && pixels[src + 2] == pixels[pos + 2]
                && pixels[src + 3] == pixels[pos + 3]
            {
                let mut m = 4usize;
                while m < max_match && pixels[src + m] == pixels[pos + m] {
                    m += 1;
                }
                let dc = linear_to_dist_code(dist, width);
                let copy_half_bits = est_copy_half_bits(m, dc, single_channel);
                let gain = lit_model.span_half_bits(pixels, pos, m) - copy_half_bits;
                if gain > best.score {
                    best = MatchCand {
                        len: m,
                        dist_code: dc,
                        score: gain,
                    };
                    if m >= 256 {
                        return best;
                    }
                }
            }
            cur = prev4[src];
            steps += 1;
        }
    }

    if !head3.is_empty() && pos + 2 < pixels.len() && best.len < 4 {
        let h3 = hash_tri(cur_px, pixels[pos + 1], pixels[pos + 2]);
        let mut cur = head3[h3];
        let mut steps = 0usize;
        let has_head4 = !head4.is_empty();
        let chain3 = if has_head4 {
            (max_chain / 2).clamp(3, 6)
        } else {
            (max_chain * 2 / 3).max(8)
        };
        let max_d3 = if has_head4 {
            (4 * width + 8).clamp(136, 16_384)
        } else {
            MAX_BACKWARD_LIMIT
        };
        while cur != u32::MAX && steps < chain3 {
            let src = cur as usize;
            let dist = pos - src;
            if dist > max_d3 {
                break;
            }
            if pixels[src] == cur_px
                && pixels[src + 1] == pixels[pos + 1]
                && pixels[src + 2] == pixels[pos + 2]
            {
                let mut m = 3usize;
                while m < max_match && pixels[src + m] == pixels[pos + m] {
                    m += 1;
                }
                let dc = linear_to_dist_code(dist, width);
                if !(m == 3 && dc > 256) {
                    let copy_half_bits = est_copy_half_bits(m, dc, single_channel);
                    let gain = lit_model.span_half_bits(pixels, pos, m) - copy_half_bits;
                    if gain > best.score {
                        best = MatchCand {
                            len: m,
                            dist_code: dc,
                            score: gain,
                        };
                        if m >= 256 {
                            return best;
                        }
                    }
                }
            }
            cur = prev3[src];
            steps += 1;
        }
    }

    if !head2.is_empty() && pos + 1 < pixels.len() && best.len < 4 {
        let h = hash_pair(cur_px, pixels[pos + 1]);
        let mut cur = head2[h];
        let mut steps = 0usize;
        let chain2 = (max_chain / 2).clamp(4, 8);
        while cur != u32::MAX && steps < chain2 {
            let src = cur as usize;
            let dist = pos - src;
            if dist > 16_384 {
                break;
            }
            if pixels[src] == cur_px && pixels[src + 1] == pixels[pos + 1] {
                let mut m = 2usize;
                while m < max_match && pixels[src + m] == pixels[pos + m] {
                    m += 1;
                }
                let dc = linear_to_dist_code(dist, width);
                let copy_half_bits = est_copy_half_bits(m, dc, single_channel);
                let gain = lit_model.span_half_bits(pixels, pos, m) - copy_half_bits;
                if gain > best.score {
                    best = MatchCand {
                        len: m,
                        dist_code: dc,
                        score: gain,
                    };
                    if m >= 256 {
                        break;
                    }
                }
            }
            cur = prev2[src];
            steps += 1;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn find_raw_tokens_dp(
    pixels: &[u32],
    width: usize,
    lit_model: &LitBitModel,
    single_channel: bool,
    max_chain: usize,
    dm_limit: usize,
    head3: &mut [u32],
    prev3: &mut [u32],
    head4: &mut [u32],
    prev4: &mut [u32],
) -> Vec<RawMatchToken> {
    const HASH_BITS: usize = 18;
    let hash_tri = |a: u32, b: u32, c: u32| -> usize {
        let h =
            a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
        (h >> (32 - HASH_BITS)) as usize
    };
    let hash_quad = |a: u32, b: u32, c: u32, d: u32| -> usize {
        let h = a.wrapping_mul(0x9E37_79B1)
            ^ b.wrapping_mul(0x85EB_CA77)
            ^ c.wrapping_mul(0xC2B2_AE3D)
            ^ d.wrapping_mul(0x27D4_EB2F);
        (h >> (32 - HASH_BITS)) as usize
    };
    let insert_pos_dp =
        |p: usize, h3: &mut [u32], p3: &mut [u32], h4: &mut [u32], p4: &mut [u32]| {
            if !h3.is_empty() && p + 2 < pixels.len() {
                let ht = hash_tri(pixels[p], pixels[p + 1], pixels[p + 2]);
                p3[p] = h3[ht];
                h3[ht] = p as u32;
            }
            if !h4.is_empty() && p + 3 < pixels.len() {
                let hq = hash_quad(pixels[p], pixels[p + 1], pixels[p + 2], pixels[p + 3]);
                p4[p] = h4[hq];
                h4[hq] = p as u32;
            }
        };

    let n = pixels.len();
    let mut cand_len = vec![0u16; n];
    let mut cand_dc = vec![0u32; n];
    let mut pos = 0usize;
    while pos < n {
        let seed_best = if pos > 0 && cand_len[pos - 1] >= 8 {
            let pl = usize::from(cand_len[pos - 1]) - 1;
            let pdc = cand_dc[pos - 1] as usize;
            let max_m = (n - pos).min(4096);
            let m = pl.min(max_m);
            let copy_hb = est_copy_half_bits(m, pdc, single_channel);
            let gain = lit_model.span_half_bits(pixels, pos, m) - copy_hb;
            if gain > 0 {
                MatchCand {
                    len: m,
                    dist_code: pdc,
                    score: gain,
                }
            } else {
                MatchCand {
                    len: 0,
                    dist_code: 0,
                    score: 0,
                }
            }
        } else {
            MatchCand {
                len: 0,
                dist_code: 0,
                score: 0,
            }
        };
        let best = if seed_best.len >= 48 {
            seed_best
        } else {
            find_best_match_at(
                pixels,
                pos,
                width,
                lit_model,
                &[],
                &[],
                head3,
                prev3,
                head4,
                prev4,
                max_chain,
                dm_limit,
                single_channel,
                seed_best,
            )
        };
        if best.len >= 3 {
            cand_len[pos] = best.len as u16;
            cand_dc[pos] = best.dist_code as u32;
            if best.dist_code == 2 && best.len > 16 {
                let tail_start = pos + best.len - 16;
                for p in pos..(pos + 2).min(tail_start) {
                    insert_pos_dp(p, head3, prev3, head4, prev4);
                }
                for q in (pos + 1)..tail_start {
                    cand_len[q] = (pos + best.len - q) as u16;
                    cand_dc[q] = 2;
                }
                pos = tail_start;
                continue;
            }
            if best.len >= 256 {
                let tail_start = pos + best.len - 8;
                for p in pos..tail_start {
                    let skip_const = p >= 1
                        && p + 3 < n
                        && pixels[p] == pixels[p - 1]
                        && pixels[p + 1] == pixels[p]
                        && pixels[p + 2] == pixels[p]
                        && pixels[p + 3] == pixels[p];
                    if !skip_const {
                        insert_pos_dp(p, head3, prev3, head4, prev4);
                    }
                    if p > pos {
                        cand_len[p] = (pos + best.len - p) as u16;
                        cand_dc[p] = best.dist_code as u32;
                    }
                }
                pos = tail_start;
                continue;
            }
        }
        let skip_const = pos >= 1
            && pos + 3 < n
            && pixels[pos] == pixels[pos - 1]
            && pixels[pos + 1] == pixels[pos]
            && pixels[pos + 2] == pixels[pos]
            && pixels[pos + 3] == pixels[pos];
        if !skip_const {
            insert_pos_dp(pos, head3, prev3, head4, prev4);
        }
        pos += 1;
    }

    let mut dp = vec![0i32; n + 1];
    let mut choice = vec![0u16; n];
    for p in (0..n).rev() {
        debug_assert!(single_channel);
        let lit_hb = i32::from(lit_model.g[((pixels[p] >> 8) & 0xFF) as usize]);
        let mut best_cost = lit_hb.max(1).saturating_add(dp[p + 1]);
        let mut best_l = 0u16;
        let max_l = usize::from(cand_len[p]).min(n - p);
        if max_l >= 3 {
            let dc = cand_dc[p] as usize;
            let base_copy_hb = est_copy_half_bits(3, dc, single_channel);
            let full_cost = (base_copy_hb + 2 * match_len_eb(max_l)).saturating_add(dp[p + max_l]);
            if full_cost < best_cost {
                best_cost = full_cost;
                best_l = max_l as u16;
            }
            let short_cap = max_l.saturating_sub(1).min(14);
            for k in 3..=short_cap {
                let c = (base_copy_hb + 2 * match_len_eb(k)).saturating_add(dp[p + k]);
                if c < best_cost {
                    best_cost = c;
                    best_l = k as u16;
                }
            }
        }
        dp[p] = best_cost;
        choice[p] = best_l;
    }

    let mut out = Vec::with_capacity(n / 4 + 16);
    let mut p = 0usize;
    while p < n {
        let len = usize::from(choice[p]);
        if len >= 3 {
            out.push(RawMatchToken::Copy {
                len: len as u16,
                dist_code: cand_dc[p],
            });
            p += len;
        } else {
            out.push(RawMatchToken::Lit(pixels[p]));
            p += 1;
        }
    }
    out
}

fn find_raw_tokens(
    pixels: &[u32],
    width: usize,
    level: u8,
    lit_model: &LitBitModel,
    single_channel: bool,
    allow_dp: bool,
) -> Vec<RawMatchToken> {
    const HASH_BITS: usize = 18;
    const HASH_SIZE: usize = 1 << HASH_BITS;

    if level == 0 || pixels.len() < 4 {
        let mut out = Vec::with_capacity(pixels.len());
        for &px in pixels {
            out.push(RawMatchToken::Lit(px));
        }
        return out;
    }
    let mut out = Vec::with_capacity(pixels.len() / 2 + 16);

    let base_chain = match level {
        1..=2 => 4usize,
        3..=4 => 8,
        5..=6 => 10,
        _ => 28,
    };
    let is_dp = allow_dp && single_channel && level >= 7 && pixels.len() >= 16_384;
    let lazy_dp = allow_dp && single_channel && level >= 5 && !is_dp && pixels.len() >= 16_384;
    let max_chain = if lazy_dp {
        32
    } else if single_channel && level >= 4 && !is_dp {
        8
    } else {
        base_chain
    };
    let dm_limit = if level >= 7 {
        64
    } else if single_channel {
        16
    } else {
        32
    };
    let lazy_enabled = level >= 7 || lazy_dp;
    let use_quad = level >= 3 && pixels.len() >= 1024;
    let use_tri = single_channel && level >= 5 && (is_dp || level >= 7) && pixels.len() >= 1024;
    let use_pair = !single_channel && pixels.len() >= 1024;
    let lit_half_bits = lit_model.avg_half_bits;

    let mut head2 = if use_pair {
        vec![u32::MAX; HASH_SIZE]
    } else {
        Vec::new()
    };
    let mut prev2 = if use_pair {
        vec![u32::MAX; pixels.len()]
    } else {
        Vec::new()
    };
    let mut head3 = if use_tri {
        vec![u32::MAX; HASH_SIZE]
    } else {
        Vec::new()
    };
    let mut prev3 = if use_tri {
        vec![u32::MAX; pixels.len()]
    } else {
        Vec::new()
    };
    let mut head4 = if use_quad {
        vec![u32::MAX; HASH_SIZE]
    } else {
        Vec::new()
    };
    let mut prev4 = if use_quad {
        vec![u32::MAX; pixels.len()]
    } else {
        Vec::new()
    };
    if is_dp {
        let dp_chain = 48usize;
        let dp_dm = if level >= 7 { 32usize } else { 16usize };
        return find_raw_tokens_dp(
            pixels,
            width,
            lit_model,
            single_channel,
            dp_chain,
            dp_dm,
            &mut head3,
            &mut prev3,
            &mut head4,
            &mut prev4,
        );
    }
    let mut pos = 0usize;

    let hash_pair = |a: u32, b: u32| -> usize {
        (((a.wrapping_mul(0x9E37_79B1)) ^ (b.wrapping_mul(0x85EB_CA77))) >> (32 - HASH_BITS))
            as usize
    };
    let hash_tri = |a: u32, b: u32, c: u32| -> usize {
        let h =
            a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
        (h >> (32 - HASH_BITS)) as usize
    };
    let hash_quad = |a: u32, b: u32, c: u32, d: u32| -> usize {
        let h = a.wrapping_mul(0x9E37_79B1)
            ^ b.wrapping_mul(0x85EB_CA77)
            ^ c.wrapping_mul(0xC2B2_AE3D)
            ^ d.wrapping_mul(0x27D4_EB2F);
        (h >> (32 - HASH_BITS)) as usize
    };
    let insert_pos = |p: usize,
                      h2: &mut [u32],
                      p2: &mut [u32],
                      h3: &mut [u32],
                      p3: &mut [u32],
                      h4: &mut [u32],
                      p4: &mut [u32]| {
        if p + 1 < pixels.len() {
            if !h2.is_empty() {
                let h = hash_pair(pixels[p], pixels[p + 1]);
                p2[p] = h2[h];
                h2[h] = p as u32;
            }
            if !h3.is_empty() && p + 2 < pixels.len() {
                let ht = hash_tri(pixels[p], pixels[p + 1], pixels[p + 2]);
                p3[p] = h3[ht];
                h3[ht] = p as u32;
            }
            if !h4.is_empty() && p + 3 < pixels.len() {
                let hq = hash_quad(pixels[p], pixels[p + 1], pixels[p + 2], pixels[p + 3]);
                p4[p] = h4[hq];
                h4[hq] = p as u32;
            }
        }
    };

    let mut carried: Option<MatchCand> = None;
    while pos < pixels.len() {
        let best = if let Some(c) = carried.take() {
            c
        } else {
            find_best_match_at(
                pixels,
                pos,
                width,
                lit_model,
                &head2,
                &prev2,
                &head3,
                &prev3,
                &head4,
                &prev4,
                max_chain,
                dm_limit,
                single_channel,
                MatchCand {
                    len: 0,
                    dist_code: 0,
                    score: 0,
                },
            )
        };

        let min_len_ok = if single_channel {
            best.len >= 3
        } else {
            best.len >= 2 || (best.len == 1 && best.score > 2 && best.dist_code <= 8)
        };
        if min_len_ok {
            if lazy_enabled && best.len >= 3 && best.len <= 128 && pos + 2 < pixels.len() {
                insert_pos(
                    pos, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                );
                let next_best = find_best_match_at(
                    pixels,
                    pos + 1,
                    width,
                    lit_model,
                    &head2,
                    &prev2,
                    &head3,
                    &prev3,
                    &head4,
                    &prev4,
                    if lazy_dp { max_chain } else { max_chain / 2 },
                    if lazy_dp { dm_limit } else { dm_limit / 2 },
                    single_channel,
                    MatchCand {
                        len: 0,
                        dist_code: 0,
                        score: 0,
                    },
                );
                let margin = if lazy_dp {
                    0
                } else {
                    (lit_half_bits / 2).max(2)
                };
                if next_best.score > best.score + margin {
                    out.push(RawMatchToken::Lit(pixels[pos]));
                    carried = Some(next_best);
                    pos += 1;
                    continue;
                }
                if lazy_dp && best.len <= 14 && pos + 3 < pixels.len() {
                    let next_best2 = find_best_match_at(
                        pixels,
                        pos + 2,
                        width,
                        lit_model,
                        &head2,
                        &prev2,
                        &head3,
                        &prev3,
                        &head4,
                        &prev4,
                        max_chain / 2,
                        dm_limit,
                        single_channel,
                        MatchCand {
                            len: 0,
                            dist_code: 0,
                            score: 0,
                        },
                    );
                    if next_best2.score > best.score + 2 {
                        out.push(RawMatchToken::Lit(pixels[pos]));
                        carried = Some(next_best);
                        pos += 1;
                        continue;
                    }
                    if best.len <= 5 && pos + 4 < pixels.len() {
                        let next_best3 = find_best_match_at(
                            pixels,
                            pos + 3,
                            width,
                            lit_model,
                            &head2,
                            &prev2,
                            &head3,
                            &prev3,
                            &head4,
                            &prev4,
                            max_chain / 3,
                            dm_limit,
                            single_channel,
                            MatchCand {
                                len: 0,
                                dist_code: 0,
                                score: 0,
                            },
                        );
                        if next_best3.score > best.score + 6 {
                            out.push(RawMatchToken::Lit(pixels[pos]));
                            carried = Some(next_best);
                            pos += 1;
                            continue;
                        }
                    }
                }
            } else {
                insert_pos(
                    pos, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                );
            }
            out.push(RawMatchToken::Copy {
                len: best.len as u16,
                dist_code: best.dist_code as u32,
            });
            let end = (pos + best.len).min(pixels.len().saturating_sub(1));
            if best.dist_code == 2 && best.len > 16 {
                for p in (pos + 1)..pos + 2 {
                    insert_pos(
                        p, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                    );
                }
                for p in end.saturating_sub(8)..end {
                    insert_pos(
                        p, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                    );
                }
            } else {
                for p in (pos + 1)..end {
                    if p >= 1
                        && p + 3 < end
                        && pixels[p] == pixels[p - 1]
                        && pixels[p + 1] == pixels[p]
                        && pixels[p + 2] == pixels[p]
                        && pixels[p + 3] == pixels[p]
                    {
                        continue;
                    }
                    insert_pos(
                        p, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                    );
                }
            }
            pos += best.len;
        } else {
            out.push(RawMatchToken::Lit(pixels[pos]));
            if !(pos >= 1
                && pos + 3 < pixels.len()
                && pixels[pos] == pixels[pos - 1]
                && pixels[pos + 1] == pixels[pos]
                && pixels[pos + 2] == pixels[pos]
                && pixels[pos + 3] == pixels[pos])
            {
                insert_pos(
                    pos, &mut head2, &mut prev2, &mut head3, &mut prev3, &mut head4, &mut prev4,
                );
            }
            pos += 1;
        }
    }

    out
}

fn find_rle_tokens(
    pixels: &[u32],
    width: usize,
    lit_model: &LitBitModel,
    single_channel: bool,
) -> Vec<RawMatchToken> {
    let mut out = Vec::with_capacity(pixels.len() / 2 + 16);
    if pixels.len() < 4 {
        for &px in pixels {
            out.push(RawMatchToken::Lit(px));
        }
        return out;
    }
    let len_eb = |m: usize| -> i32 {
        if m <= 4 {
            0
        } else {
            (usize::BITS - (m - 1).leading_zeros() - 2) as i32
        }
    };
    let base_bits = if single_channel { 6i32 } else { 7i32 };
    let mut pos = 0usize;
    while pos < pixels.len() {
        let max_match = (pixels.len() - pos).min(4096);
        let cur_px = pixels[pos];
        let mut best_len = 0usize;
        let mut best_dc = 0u32;
        let mut best_gain = 0i32;

        if pos >= 1 && pixels[pos - 1] == cur_px {
            let mut m = 1usize;
            while m < max_match && pixels[pos + m] == cur_px {
                m += 1;
            }
            let min_ok = m >= 4 || !single_channel;
            if min_ok {
                let lit_hb = (m as i32)
                    * lit_model
                        .px_half_bits(cur_px)
                        .max(if m > 8 { 4 } else { 0 });
                let copy_hb = (base_bits + len_eb(m)) * 2;
                let gain = lit_hb - copy_hb;
                if gain > 0 {
                    best_len = m;
                    best_dc = 2;
                    best_gain = gain;
                }
            }
        }
        if pos >= width && pixels[pos - width] == cur_px && best_len < 256 {
            let src = pos - width;
            let mut m = 1usize;
            while m < max_match && pixels[src + m] == pixels[pos + m] {
                m += 1;
            }
            let min_ok = m >= 4 || !single_channel;
            if min_ok {
                let copy_hb = (base_bits + len_eb(m)) * 2;
                let gain = lit_model.span_half_bits(pixels, pos, m) - copy_hb;
                if gain > best_gain {
                    best_len = m;
                    best_dc = 1;
                }
            }
        }
        if best_len >= 2 {
            out.push(RawMatchToken::Copy {
                len: best_len as u16,
                dist_code: best_dc,
            });
            pos += best_len;
        } else {
            out.push(RawMatchToken::Lit(cur_px));
            pos += 1;
        }
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn xlog2x_lut() -> &'static [f64] {
    static LUT: std::sync::OnceLock<Box<[f64]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = vec![0.0f64; 2049];
        for (i, slot) in arr.iter_mut().enumerate().skip(2) {
            let fi = i as f64;
            *slot = fi * fi.log2();
        }
        arr.into_boxed_slice()
    })
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn x_log2_x(x: u32, lut: &[f64]) -> f64 {
    if let Some(&v) = lut.get(x as usize) {
        v
    } else {
        let xf = f64::from(x);
        xf * xf.log2()
    }
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn huffman_tree_cost_bits(freqs: &[u32]) -> f64 {
    let lut = xlog2x_lut();
    let mut total = 0u64;
    let mut sum_xlog2x = 0.0f64;
    let mut active = 0usize;
    let mut last_nz = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            total += u64::from(f);
            sum_xlog2x += x_log2_x(f, lut);
            active += 1;
            last_nz = sym;
        }
    }
    if total == 0 {
        return 4.0;
    }
    if active == 1 {
        return if last_nz < 256 { 10.0 } else { 48.0 };
    }
    if active == 2 {
        return (total as f64) + if last_nz < 256 { 19.0 } else { 64.0 };
    }
    let tf = total as f64;
    let bits = (tf * tf.log2() - sum_xlog2x).max(0.0);
    bits + 50.0 + (active as f64) * 4.2 + (last_nz as f64) * 0.12
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn shannon_cost_bits(freqs: &[u32]) -> f64 {
    let lut = xlog2x_lut();
    let mut total = 0u64;
    let mut sum_xlog2x = 0.0f64;
    let mut active = 0usize;
    for &f in freqs {
        if f > 0 {
            total += u64::from(f);
            sum_xlog2x += x_log2_x(f, lut);
            active += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let bits = (tf * tf.log2() - sum_xlog2x).max(0.0);
    bits + (active as f64) * 5.5
}

struct EvalBucket {
    g: Vec<u32>,
    r: [u32; NUM_LITERAL_CODES],
    b: [u32; NUM_LITERAL_CODES],
    a: [u32; NUM_LITERAL_CODES],
    d: [u32; NUM_DISTANCE_CODES],
}

impl EvalBucket {
    fn new(g_len: usize) -> Self {
        Self {
            g: vec![0u32; g_len],
            r: [0u32; NUM_LITERAL_CODES],
            b: [0u32; NUM_LITERAL_CODES],
            a: [0u32; NUM_LITERAL_CODES],
            d: [0u32; NUM_DISTANCE_CODES],
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn huffman_exact_cost_bits(freqs: &[u32], sc: &mut HuffmanScratch) -> f64 {
    compute_code_lengths_into(freqs, MAX_HUFFMAN_BITS, sc);
    let mut payload = 0u64;
    let mut active = 0usize;
    let mut last_nz = 0usize;
    for (i, (&f, &l)) in freqs.iter().zip(&sc.lengths[..freqs.len()]).enumerate() {
        if f > 0 {
            payload += u64::from(f) * u64::from(l);
            active += 1;
            last_nz = i;
        }
    }
    let header = if active <= 1 {
        0.0
    } else if active == 2 {
        16.0
    } else {
        (active as f64) * 5.2 + (last_nz as f64) * 0.12
    };
    (payload as f64) + header
}

fn eval_cache_bits_cost(
    raw: &[RawMatchToken],
    pixels: &[u32],
    width: usize,
    cache_bits: u8,
    allow_meta: bool,
    sc: &mut HuffmanScratch,
) -> f64 {
    let _ = (width, allow_meta);
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let g_len = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
    let mut cache = vec![0u32; cache_size];
    let mut cache_init = vec![false; cache_size];
    let shift = 32 - u32::from(cache_bits.max(1));
    let mut pos = 0usize;
    let mut extra_bits = 0u64;
    let max_prune_len = if cache_bits >= 8 {
        6usize
    } else if cache_bits >= 6 {
        4usize
    } else {
        3usize
    };
    let per_cache_est = if cache_bits >= 8 {
        4u32
    } else {
        u32::from(cache_bits).clamp(3, 5)
    };
    let mut bk = EvalBucket::new(g_len);

    for &tok in raw {
        match tok {
            RawMatchToken::Lit(px) => {
                if cache_bits > 0 {
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        bk.g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                        pos += 1;
                        continue;
                    }
                    cache[ch] = px;
                    cache_init[ch] = true;
                }
                bk.g[((px >> 8) & 0xFF) as usize] += 1;
                bk.r[((px >> 16) & 0xFF) as usize] += 1;
                bk.b[(px & 0xFF) as usize] += 1;
                bk.a[((px >> 24) & 0xFF) as usize] += 1;
                pos += 1;
            }
            RawMatchToken::Copy { len, dist_code } => {
                let len_u = usize::from(len);
                if len_u <= max_prune_len && cache_bits > 0 {
                    let mut all_cached = true;
                    for &px in &pixels[pos..pos + len_u] {
                        let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                        if !(cache_init[ch] && cache[ch] == px) {
                            all_cached = false;
                            break;
                        }
                    }
                    let est_cache_cost = per_cache_est * (len_u as u32);
                    if all_cached
                        && (len_u == 1 || est_cache_cost <= 14 + dist_code_eb(dist_code as usize))
                    {
                        for &px in &pixels[pos..pos + len_u] {
                            let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                            bk.g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                        }
                        pos += len_u;
                        continue;
                    }
                }
                let (ls, _, leb) = encode_lz77_prefix(len_u);
                let (ds, _, deb) = encode_lz77_prefix(dist_code as usize);
                bk.g[NUM_LITERAL_CODES + ls] += 1;
                bk.d[ds] += 1;
                extra_bits += u64::from(leb) + u64::from(deb);
                if cache_bits > 0 {
                    for &px in &pixels[pos..pos + len_u] {
                        let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                        cache[ch] = px;
                        cache_init[ch] = true;
                    }
                }
                pos += len_u;
            }
        }
    }

    huffman_exact_cost_bits(&bk.g, sc)
        + huffman_exact_cost_bits(&bk.r, sc)
        + huffman_exact_cost_bits(&bk.b, sc)
        + huffman_exact_cost_bits(&bk.a, sc)
        + huffman_exact_cost_bits(&bk.d, sc)
        + u64_to_f64(extra_bits)
}

#[allow(clippy::cast_precision_loss)]
fn sym_bit_table(freqs: &[u32]) -> Vec<u8> {
    let mut tot = 0u64;
    let mut nz = 0usize;
    for &f in freqs {
        tot += u64::from(f);
        if f > 0 {
            nz += 1;
        }
    }
    let mut bits = vec![16u8; freqs.len()];
    if nz <= 1 || tot == 0 {
        for (i, &f) in freqs.iter().enumerate() {
            if f > 0 {
                bits[i] = 0;
            }
        }
        return bits;
    }
    let log_t = (tot as f64).log2();
    for (i, &f) in freqs.iter().enumerate() {
        if f > 0 {
            let b = ((log_t - f64::from(f).log2()) * 2.0).round() as i32;
            bits[i] = b.clamp(1, 30) as u8;
        }
    }
    bits
}

fn materialize_tokens(
    raw: &[RawMatchToken],
    pixels: &[u32],
    cache_bits: u8,
    allow_prune: bool,
) -> Vec<(EncodedToken, u16)> {
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let mut cache = vec![0u32; cache_size];
    let mut cache_init = vec![false; cache_size];
    let shift = 32 - u32::from(cache_bits.max(1));
    let local_meta = allow_prune && pixels.len() >= 16_384 && raw.len() >= 2_048;
    let num_bands = if local_meta { 8usize } else { 1usize };

    let is_pal_zero = (pixels.first().copied().unwrap_or(0) >> 24) == 0xFF
        && (pixels.get(1).copied().unwrap_or(0) >> 24) == 0xFF;
    let max_prune_len = if local_meta && cache_bits >= 6 {
        24usize
    } else if cache_bits >= 6 {
        12usize
    } else if cache_bits == 0 {
        if is_pal_zero { 4usize } else { 12usize }
    } else if cache_bits <= 2 {
        6usize
    } else {
        8usize
    };

    // Pass A (optional): collect per-band symbol frequencies to prune unprofitable short copies.
    let (band_tables, prune) = if allow_prune && raw.len() >= 128 {
        let mut gf = vec![0u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size];
        let mut rf = [0u32; NUM_LITERAL_CODES];
        let mut bf = [0u32; NUM_LITERAL_CODES];
        let mut af = [0u32; NUM_LITERAL_CODES];
        let mut df = [0u32; NUM_DISTANCE_CODES];
        let seed_cache_bits_u32 = if local_meta && cache_bits >= 6 {
            3u32
        } else {
            u32::from(cache_bits).clamp(3, 5)
        };
        let band_stride = pixels.len().div_ceil(num_bands).max(1);
        let mut band_end = band_stride;
        let mut tables = Vec::with_capacity(num_bands);
        let flush_tab = |gf: &mut [u32],
                         rf: &mut [u32; NUM_LITERAL_CODES],
                         bf: &mut [u32; NUM_LITERAL_CODES],
                         af: &mut [u32; NUM_LITERAL_CODES],
                         df: &mut [u32; NUM_DISTANCE_CODES]| {
            let (mut gf_tab, r_tab, b_tab, a_tab, d_tab) = (
                sym_bit_table(gf),
                sym_bit_table(rf),
                sym_bit_table(bf),
                sym_bit_table(af),
                sym_bit_table(df),
            );
            if cache_bits > 0 {
                let mut sum = 0u64;
                let mut cnt = 0u64;
                for &f in &gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES..] {
                    sum += u64::from(f);
                    if f > 0 {
                        cnt += 1;
                    }
                }
                let avg_cache_hb = if cnt > 0 && sum > 0 {
                    let mut weighted = 0u64;
                    for (i, &f) in gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES..]
                        .iter()
                        .enumerate()
                    {
                        if f > 0 {
                            weighted += u64::from(f)
                                * u64::from(gf_tab[NUM_LITERAL_CODES + NUM_LENGTH_CODES + i]);
                        }
                    }
                    ((weighted / sum).clamp(4, 16)) as u8
                } else {
                    cache_bits.saturating_mul(2).clamp(2, 16)
                };
                for (i, &f) in gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES..]
                    .iter()
                    .enumerate()
                {
                    if f == 0 {
                        gf_tab[NUM_LITERAL_CODES + NUM_LENGTH_CODES + i] = avg_cache_hb;
                    }
                }
            }
            gf.fill(0);
            rf.fill(0);
            bf.fill(0);
            af.fill(0);
            df.fill(0);
            (gf_tab, r_tab, b_tab, a_tab, d_tab)
        };
        let mut pos = 0usize;
        for &tok in raw {
            match tok {
                RawMatchToken::Lit(px) => {
                    if cache_bits > 0 {
                        let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                        if cache_init[ch] && cache[ch] == px {
                            gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                            pos += 1;
                            if local_meta && pos >= band_end && tables.len() + 1 < num_bands {
                                tables.push(flush_tab(&mut gf, &mut rf, &mut bf, &mut af, &mut df));
                                band_end = (band_end + band_stride).min(pixels.len());
                            }
                            continue;
                        }
                        cache[ch] = px;
                        cache_init[ch] = true;
                    }
                    gf[((px >> 8) & 0xFF) as usize] += 1;
                    rf[((px >> 16) & 0xFF) as usize] += 1;
                    bf[(px & 0xFF) as usize] += 1;
                    af[((px >> 24) & 0xFF) as usize] += 1;
                    pos += 1;
                }
                RawMatchToken::Copy { len, dist_code } => {
                    let len_u = usize::from(len);
                    let deb = dist_code_eb(dist_code as usize);
                    if cache_bits > 0 && len_u <= max_prune_len {
                        let mut all_cached = true;
                        for &px in &pixels[pos..pos + len_u] {
                            let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                            if !(cache_init[ch] && cache[ch] == px) {
                                all_cached = false;
                                break;
                            }
                        }
                        if all_cached
                            && (len_u == 1 || seed_cache_bits_u32 * (len_u as u32) <= 14 + deb)
                        {
                            for &px in &pixels[pos..pos + len_u] {
                                let ch =
                                    ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                                gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch] += 1;
                            }
                            pos += len_u;
                            if local_meta && pos >= band_end && tables.len() + 1 < num_bands {
                                tables.push(flush_tab(&mut gf, &mut rf, &mut bf, &mut af, &mut df));
                                band_end = (band_end + band_stride).min(pixels.len());
                            }
                            continue;
                        }
                    }
                    let (ls, _, _) = encode_lz77_prefix(len_u);
                    let (ds, _, _) = encode_lz77_prefix(dist_code as usize);
                    gf[NUM_LITERAL_CODES + ls] += 1;
                    df[ds] += 1;
                    if cache_bits > 0 {
                        for &px in &pixels[pos..pos + len_u] {
                            let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                            cache[ch] = px;
                            cache_init[ch] = true;
                        }
                    }
                    pos += len_u;
                }
            }
            if local_meta && pos >= band_end && tables.len() + 1 < num_bands {
                tables.push(flush_tab(&mut gf, &mut rf, &mut bf, &mut af, &mut df));
                band_end = (band_end + band_stride).min(pixels.len());
            }
        }
        cache_init.fill(false);
        tables.push(flush_tab(&mut gf, &mut rf, &mut bf, &mut af, &mut df));
        (tables, true)
    } else {
        (Vec::new(), false)
    };
    let band_stride = pixels.len().div_ceil(band_tables.len().max(1)).max(1);

    let out_cap = if prune {
        let mut max_tokens = raw.len();
        for &tok in raw {
            if let RawMatchToken::Copy { len, .. } = tok {
                let l = usize::from(len);
                if l <= max_prune_len {
                    max_tokens += l - 1;
                }
            }
        }
        max_tokens.min(pixels.len())
    } else {
        raw.len()
    };
    let mut out = Vec::with_capacity(out_cap);
    let mut pos = 0usize;
    for &tok in raw {
        match tok {
            RawMatchToken::Lit(px) => {
                if cache_bits > 0 {
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        out.push((EncodedToken::Cache(ch as u16), 1));
                        pos += 1;
                        continue;
                    }
                    cache[ch] = px;
                    cache_init[ch] = true;
                }
                out.push((EncodedToken::Literal(px), 1));
                pos += 1;
            }
            RawMatchToken::Copy { len, dist_code } => {
                let len_u = usize::from(len);
                if len_u == 1 && cache_bits > 0 {
                    let px = pixels[pos];
                    let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                    if cache_init[ch] && cache[ch] == px {
                        out.push((EncodedToken::Cache(ch as u16), 1));
                        pos += 1;
                        continue;
                    }
                }
                let (len_sym, len_ex, len_eb) = encode_lz77_prefix(len_u);
                let (dist_sym, dist_ex, dist_eb) = encode_lz77_prefix(dist_code as usize);
                if prune && len_u <= max_prune_len {
                    let b_idx = (pos / band_stride).min(band_tables.len() - 1);
                    let (g_hb, r_hb, b_hb, a_hb, d_hb) = &band_tables[b_idx];
                    let copy_hb = i32::from(g_hb[NUM_LITERAL_CODES + len_sym])
                        + i32::from(d_hb[dist_sym])
                        + 2 * (i32::from(len_eb) + i32::from(dist_eb));
                    let mut lit_hb = 0i32;
                    for &px in &pixels[pos..pos + len_u] {
                        if cache_bits > 0 {
                            let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                            if cache_init[ch] && cache[ch] == px {
                                lit_hb +=
                                    i32::from(g_hb[NUM_LITERAL_CODES + NUM_LENGTH_CODES + ch]);
                                continue;
                            }
                        }
                        lit_hb += i32::from(g_hb[((px >> 8) & 0xFF) as usize])
                            + i32::from(r_hb[((px >> 16) & 0xFF) as usize])
                            + i32::from(b_hb[(px & 0xFF) as usize])
                            + i32::from(a_hb[((px >> 24) & 0xFF) as usize]);
                    }
                    if lit_hb <= copy_hb {
                        for &px in &pixels[pos..pos + len_u] {
                            if cache_bits > 0 {
                                let ch =
                                    ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                                if cache_init[ch] && cache[ch] == px {
                                    out.push((EncodedToken::Cache(ch as u16), 1));
                                    continue;
                                }
                                cache[ch] = px;
                                cache_init[ch] = true;
                            }
                            out.push((EncodedToken::Literal(px), 1));
                        }
                        pos += len_u;
                        continue;
                    }
                }
                out.push((
                    EncodedToken::Copy {
                        len_sym: len_sym as u8,
                        len_eb,
                        dist_sym: dist_sym as u8,
                        dist_eb,
                        len_ex: len_ex as u16,
                        dist_ex,
                    },
                    len,
                ));
                if cache_bits > 0 {
                    for &px in &pixels[pos..pos + len_u] {
                        let ch = ((px.wrapping_mul(COLOR_CACHE_HASH_MUL)) >> shift) as usize;
                        cache[ch] = px;
                        cache_init[ch] = true;
                    }
                }
                pos += len_u;
            }
        }
    }
    out
}

#[derive(Clone)]
struct ClusterHist {
    g: Vec<u32>,
    r: [u32; NUM_LITERAL_CODES],
    b: [u32; NUM_LITERAL_CODES],
    a: [u32; NUM_LITERAL_CODES],
    d: [u32; NUM_DISTANCE_CODES],
    cost: f64,
    sig: [u16; 32],
}

impl ClusterHist {
    fn new(g_len: usize) -> Self {
        Self {
            g: vec![0u32; g_len],
            r: [0u32; NUM_LITERAL_CODES],
            b: [0u32; NUM_LITERAL_CODES],
            a: [0u32; NUM_LITERAL_CODES],
            d: [0u32; NUM_DISTANCE_CODES],
            cost: 0.0,
            sig: [0u16; 32],
        }
    }

    fn recompute_cost(&mut self) {
        self.cost = huffman_tree_cost_bits(&self.g)
            + huffman_tree_cost_bits(&self.r)
            + huffman_tree_cost_bits(&self.b)
            + huffman_tree_cost_bits(&self.a)
            + huffman_tree_cost_bits(&self.d);
        let mut bins = [0u32; 32];
        let mut g_tot = 0u64;
        for (i, &f) in self.g.iter().enumerate() {
            if f > 0 {
                bins[(i ^ (i >> 5)) & 31] += f;
                g_tot += u64::from(f);
            }
        }
        if g_tot == 0 {
            self.sig = [0u16; 32];
        } else {
            for (dst, &b) in self.sig.iter_mut().zip(&bins) {
                *dst = (u64::from(b) * 256).checked_div(g_tot).unwrap_or(0) as u16;
            }
        }
    }

    #[inline]
    fn sig_dist(&self, other: &Self) -> u32 {
        let mut d = 0u32;
        for i in 0..32 {
            d += u32::from(self.sig[i].abs_diff(other.sig[i]));
        }
        d
    }

    fn add_other(&mut self, other: &Self) {
        for (dst, &src) in self.g.iter_mut().zip(&other.g) {
            *dst += src;
        }
        for (dst, &src) in self.r.iter_mut().zip(&other.r) {
            *dst += src;
        }
        for (dst, &src) in self.b.iter_mut().zip(&other.b) {
            *dst += src;
        }
        for (dst, &src) in self.a.iter_mut().zip(&other.a) {
            *dst += src;
        }
        for (dst, &src) in self.d.iter_mut().zip(&other.d) {
            *dst += src;
        }
        self.recompute_cost();
    }

    #[allow(clippy::cast_precision_loss)]
    fn combined_cost(&self, other: &Self) -> f64 {
        fn comb(a: &[u32], b: &[u32], lut: &[f64]) -> f64 {
            let mut tot = 0u64;
            let mut sum_xlog2x = 0.0f64;
            let mut act = 0usize;
            let mut last_nz = 0usize;
            for (sym, (&x, &y)) in a.iter().zip(b).enumerate() {
                let s = x + y;
                if s > 0 {
                    tot += u64::from(s);
                    sum_xlog2x += x_log2_x(s, lut);
                    act += 1;
                    last_nz = sym;
                }
            }
            if tot == 0 {
                return 4.0;
            }
            if act == 1 {
                return if last_nz < 256 { 10.0 } else { 48.0 };
            }
            if act == 2 {
                return (tot as f64) + if last_nz < 256 { 19.0 } else { 64.0 };
            }
            let tf = tot as f64;
            let bits = (tf * tf.log2() - sum_xlog2x).max(0.0);
            bits + 50.0 + (act as f64) * 4.2 + (last_nz as f64) * 0.12
        }
        let lut = xlog2x_lut();
        comb(&self.g, &other.g, lut)
            + comb(&self.r, &other.r, lut)
            + comb(&self.b, &other.b, lut)
            + comb(&self.a, &other.a, lut)
            + comb(&self.d, &other.d, lut)
    }
}

struct MetaClusters {
    hbits: u8,
    ew: usize,
    tile_gids: Vec<u32>,
    clusters: Vec<ClusterHist>,
}

fn build_meta_clusters(
    tokens: &[(EncodedToken, u16)],
    width: usize,
    height: usize,
    hbits: u8,
    g_len: usize,
) -> Option<MetaClusters> {
    let ew = subsampled_size(width, hbits);
    let eh = subsampled_size(height, hbits);
    let num_tiles = ew * eh;

    let mut tile_hists: Vec<ClusterHist> =
        (0..num_tiles).map(|_| ClusterHist::new(g_len)).collect();
    let mut x = 0usize;
    let mut y = 0usize;
    for &(tok, px_len) in tokens {
        let tid = (y >> hbits) * ew + (x >> hbits);
        let h = &mut tile_hists[tid];
        match tok {
            EncodedToken::Literal(px) => {
                h.g[((px >> 8) & 0xFF) as usize] += 1;
                h.r[((px >> 16) & 0xFF) as usize] += 1;
                h.b[(px & 0xFF) as usize] += 1;
                h.a[((px >> 24) & 0xFF) as usize] += 1;
            }
            EncodedToken::Copy {
                len_sym, dist_sym, ..
            } => {
                h.g[NUM_LITERAL_CODES + usize::from(len_sym)] += 1;
                h.d[usize::from(dist_sym)] += 1;
            }
            EncodedToken::Cache(ch) => {
                h.g[NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(ch)] += 1;
            }
        }
        x += usize::from(px_len);
        while x >= width {
            x -= width;
            y += 1;
        }
    }
    for h in &mut tile_hists {
        h.recompute_cost();
    }

    #[allow(clippy::items_after_statements)]
    const MAX_INIT_CLUSTERS: usize = 64;
    let mut cluster_of = vec![usize::MAX; num_tiles];
    let mut clusters: Vec<ClusterHist> = Vec::with_capacity(MAX_INIT_CLUSTERS);
    let mut step = (num_tiles / 17).max(1) | 1;
    let gcd = |mut a: usize, mut b: usize| -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    };
    while gcd(step, num_tiles) > 1 {
        step += 2;
    }
    let mut cur_tid = 0usize;
    for _ in 0..num_tiles {
        let tid = cur_tid;
        cur_tid = (cur_tid + step) % num_tiles;
        let th = &tile_hists[tid];
        if clusters.is_empty() {
            clusters.push(th.clone());
            cluster_of[tid] = 0;
            continue;
        }
        let mut cands = [usize::MAX; 4];
        let mut ncands = 0usize;
        let mut push_cand = |c: usize| {
            if c < clusters.len() && !cands[..ncands].contains(&c) && ncands < 4 {
                cands[ncands] = c;
                ncands += 1;
            }
        };
        if !tid.is_multiple_of(ew) && cluster_of[tid - 1] != usize::MAX {
            push_cand(cluster_of[tid - 1]);
        }
        if tid >= ew && cluster_of[tid - ew] != usize::MAX {
            push_cand(cluster_of[tid - ew]);
        }
        let (mut b0, mut d0) = (usize::MAX, u32::MAX);
        let (mut b1, mut d1) = (usize::MAX, u32::MAX);
        for (ci, cl) in clusters.iter().enumerate() {
            let sd = cl.sig_dist(th);
            if sd < d0 {
                b1 = b0;
                d1 = d0;
                b0 = ci;
                d0 = sd;
            } else if sd < d1 {
                b1 = ci;
                d1 = sd;
            }
        }
        push_cand(b0);
        push_cand(b1);

        let mut best_c = cands[0];
        let mut best_delta = f64::INFINITY;
        for &c in &cands[..ncands] {
            let d = clusters[c].combined_cost(th) - (clusters[c].cost + th.cost);
            if d < best_delta {
                best_delta = d;
                best_c = c;
            }
        }
        if best_delta < 40.0 || clusters.len() >= MAX_INIT_CLUSTERS {
            clusters[best_c].add_other(th);
            cluster_of[tid] = best_c;
        } else {
            let nc = clusters.len();
            clusters.push(th.clone());
            cluster_of[tid] = nc;
        }
    }

    let k_cnt = clusters.len();
    let mut alive = vec![true; k_cnt];
    let mut active_cnt = k_cnt;
    let mut parent: Vec<usize> = (0..k_cnt).collect();
    let mut pair_deltas = vec![f64::INFINITY; k_cnt * k_cnt];
    for i in 0..k_cnt {
        for j in (i + 1)..k_cnt {
            pair_deltas[i * k_cnt + j] =
                clusters[i].combined_cost(&clusters[j]) - (clusters[i].cost + clusters[j].cost);
        }
    }
    while active_cnt > 1 {
        let mut best_pair = None;
        let mut best_delta = f64::INFINITY;
        for i in 0..k_cnt {
            if !alive[i] {
                continue;
            }
            let row = i * k_cnt;
            for j in (i + 1)..k_cnt {
                if alive[j] && pair_deltas[row + j] < best_delta {
                    best_delta = pair_deltas[row + j];
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else {
            break;
        };
        if active_cnt <= 32 && best_delta > 4.0 {
            break;
        }
        let c_j = clusters[j].clone();
        clusters[i].add_other(&c_j);
        alive[j] = false;
        parent[j] = i;
        active_cnt -= 1;
        for k in 0..i {
            if alive[k] {
                pair_deltas[k * k_cnt + i] =
                    clusters[k].combined_cost(&clusters[i]) - (clusters[k].cost + clusters[i].cost);
            }
        }
        for k in (i + 1)..k_cnt {
            if alive[k] {
                pair_deltas[i * k_cnt + k] =
                    clusters[i].combined_cost(&clusters[k]) - (clusters[i].cost + clusters[k].cost);
            }
        }
    }

    if active_cnt <= 1 {
        return None;
    }

    let mut dense_map = vec![0usize; clusters.len()];
    let mut num_groups = 0usize;
    let mut final_clusters: Vec<ClusterHist> = Vec::with_capacity(active_cnt);
    for (i, &is_alive) in alive.iter().enumerate() {
        if is_alive {
            dense_map[i] = num_groups;
            final_clusters.push(clusters[i].clone());
            num_groups += 1;
        }
    }
    let resolve = |mut c: usize| -> usize {
        while parent[c] != c {
            c = parent[c];
        }
        dense_map[c]
    };
    let mut tile_gids = Vec::with_capacity(num_tiles);
    for &c in &cluster_of {
        tile_gids.push(resolve(c) as u32);
    }

    // Pass 3: one fast K-means reassignment pass over all tiles using global cluster sketches.
    if final_clusters.len() > 1 && num_tiles <= 4096 {
        let k = final_clusters.len();
        let mut counts = vec![0usize; k];
        let mut rebuilt: Vec<ClusterHist> = (0..k).map(|_| ClusterHist::new(g_len)).collect();
        for tid in 0..num_tiles {
            let th = &tile_hists[tid];
            let cur_g = tile_gids[tid] as usize;
            let mut cands = [cur_g, usize::MAX, usize::MAX, usize::MAX];
            let mut ncands = 1usize;
            let (mut b0, mut d0) = (usize::MAX, u32::MAX);
            let (mut b1, mut d1) = (usize::MAX, u32::MAX);
            let (mut b2, mut d2) = (usize::MAX, u32::MAX);
            for (gi, cl) in final_clusters.iter().enumerate() {
                let sd = cl.sig_dist(th);
                if sd < d0 {
                    b2 = b1;
                    d2 = d1;
                    b1 = b0;
                    d1 = d0;
                    b0 = gi;
                    d0 = sd;
                } else if sd < d1 {
                    b2 = b1;
                    d2 = d1;
                    b1 = gi;
                    d1 = sd;
                } else if sd < d2 {
                    b2 = gi;
                    d2 = sd;
                }
            }
            for b in [b0, b1, b2] {
                if b < k && !cands[..ncands].contains(&b) && ncands < 4 {
                    cands[ncands] = b;
                    ncands += 1;
                }
            }
            let mut best_g = cur_g;
            let mut best_inc = f64::INFINITY;
            for &g in &cands[..ncands] {
                let inc = final_clusters[g].combined_cost(th) - final_clusters[g].cost;
                if inc < best_inc {
                    best_inc = inc;
                    best_g = g;
                }
            }
            tile_gids[tid] = best_g as u32;
            counts[best_g] += 1;
            let rb = &mut rebuilt[best_g];
            for (dst, &src) in rb.g.iter_mut().zip(&th.g) {
                *dst += src;
            }
            for (dst, &src) in rb.r.iter_mut().zip(&th.r) {
                *dst += src;
            }
            for (dst, &src) in rb.b.iter_mut().zip(&th.b) {
                *dst += src;
            }
            for (dst, &src) in rb.a.iter_mut().zip(&th.a) {
                *dst += src;
            }
            for (dst, &src) in rb.d.iter_mut().zip(&th.d) {
                *dst += src;
            }
        }
        let mut remap = vec![0u32; k];
        let mut out_clusters = Vec::with_capacity(k);
        for (gi, mut rb) in rebuilt.into_iter().enumerate() {
            if counts[gi] > 0 {
                remap[gi] = out_clusters.len() as u32;
                rb.recompute_cost();
                out_clusters.push(rb);
            }
        }
        if out_clusters.len() <= 1 {
            return None;
        }
        for gid in &mut tile_gids {
            *gid = remap[*gid as usize];
        }
        final_clusters = out_clusters;
    }

    Some(MetaClusters {
        hbits,
        ew,
        tile_gids,
        clusters: final_clusters,
    })
}

fn sum_hist_bits(freqs: &[u32], codes: &[(u32, u8)]) -> usize {
    let mut bits = 0usize;
    for (&f, &(_, len)) in freqs.iter().zip(codes) {
        if f > 0 {
            bits += (f as usize) * usize::from(len);
        }
    }
    bits
}

fn choose_meta_hbits(width: usize, height: usize, pixels: usize) -> u8 {
    let mut hbits = if pixels >= 524_288 { 5u8 } else { 4u8 };
    while hbits < 9 {
        let nt = subsampled_size(width, hbits).saturating_mul(subsampled_size(height, hbits));
        if nt <= 64 || nt.saturating_mul(4096) <= pixels.saturating_mul(12) {
            break;
        }
        hbits += 1;
    }
    hbits
}

fn prepare_and_measure_stream(
    raw: &[RawMatchToken],
    pixels: &[u32],
    width: usize,
    level: u8,
    cache_bits: u8,
    allow_meta: bool,
    sc: &mut HuffmanScratch,
) -> (Vec<(EncodedToken, u16)>, Option<MetaClusters>, usize) {
    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let g_len = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
    let tokens = materialize_tokens(raw, pixels, cache_bits, allow_meta && level >= 2);
    let do_meta = allow_meta && level >= 3 && pixels.len() >= 16_384 && tokens.len() >= 2_048;
    let meta = if do_meta {
        let hbits = choose_meta_hbits(width, pixels.len() / width, pixels.len());
        build_meta_clusters(&tokens, width, pixels.len() / width, hbits, g_len)
    } else {
        None
    };

    let mut extra_bits = 0usize;
    for &(tok, _) in &tokens {
        if let EncodedToken::Copy {
            len_eb, dist_eb, ..
        } = tok
        {
            extra_bits += usize::from(len_eb) + usize::from(dist_eb);
        }
    }

    let mut tmp_w = BitWriter::new(4096);
    if cache_bits > 0 {
        tmp_w.write_bits(1, 1);
        tmp_w.write_bits(u32::from(cache_bits), 4);
    } else {
        tmp_w.write_bits(0, 1);
    }

    let mut tmp_g = vec![(0u32, 0u8); g_len];
    let mut tmp_r = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut tmp_b = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut tmp_a = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut tmp_d = [(0u32, 0u8); NUM_DISTANCE_CODES];
    let mut payload_bits = extra_bits;

    if let Some(ref mc) = meta {
        tmp_w.write_bits(1, 1);
        tmp_w.write_bits(u32::from(mc.hbits - 2), 3);
        let entropy_img: Vec<u32> = mc
            .tile_gids
            .iter()
            .map(|&gid| ARGB_BLACK | (gid << 8))
            .collect();
        let em = sample_lit_bit_model(&entropy_img);
        write_image_stream(
            &mut tmp_w,
            &entropy_img,
            mc.ew,
            2,
            false,
            false,
            false,
            &em,
            sc,
        );
        for h in &mc.clusters {
            write_prefix_code(&mut tmp_w, &h.g, &mut tmp_g, sc);
            write_prefix_code(&mut tmp_w, &h.r, &mut tmp_r, sc);
            write_prefix_code(&mut tmp_w, &h.b, &mut tmp_b, sc);
            write_prefix_code(&mut tmp_w, &h.a, &mut tmp_a, sc);
            write_prefix_code(&mut tmp_w, &h.d, &mut tmp_d, sc);
            payload_bits += sum_hist_bits(&h.g, &tmp_g)
                + sum_hist_bits(&h.r, &tmp_r)
                + sum_hist_bits(&h.b, &tmp_b)
                + sum_hist_bits(&h.a, &tmp_a)
                + sum_hist_bits(&h.d, &tmp_d);
        }
    } else {
        if allow_meta {
            tmp_w.write_bits(0, 1);
        }
        let mut gf = vec![0u32; g_len];
        let mut rf = [0u32; NUM_LITERAL_CODES];
        let mut bf = [0u32; NUM_LITERAL_CODES];
        let mut af = [0u32; NUM_LITERAL_CODES];
        let mut df = [0u32; NUM_DISTANCE_CODES];
        for &(tok, _) in &tokens {
            match tok {
                EncodedToken::Literal(px) => {
                    gf[((px >> 8) & 0xFF) as usize] += 1;
                    rf[((px >> 16) & 0xFF) as usize] += 1;
                    bf[(px & 0xFF) as usize] += 1;
                    af[((px >> 24) & 0xFF) as usize] += 1;
                }
                EncodedToken::Copy {
                    len_sym, dist_sym, ..
                } => {
                    gf[NUM_LITERAL_CODES + usize::from(len_sym)] += 1;
                    df[usize::from(dist_sym)] += 1;
                }
                EncodedToken::Cache(ch) => {
                    gf[NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(ch)] += 1;
                }
            }
        }
        write_prefix_code(&mut tmp_w, &gf, &mut tmp_g, sc);
        write_prefix_code(&mut tmp_w, &rf, &mut tmp_r, sc);
        write_prefix_code(&mut tmp_w, &bf, &mut tmp_b, sc);
        write_prefix_code(&mut tmp_w, &af, &mut tmp_a, sc);
        write_prefix_code(&mut tmp_w, &df, &mut tmp_d, sc);
        payload_bits += sum_hist_bits(&gf, &tmp_g)
            + sum_hist_bits(&rf, &tmp_r)
            + sum_hist_bits(&bf, &tmp_b)
            + sum_hist_bits(&af, &tmp_a)
            + sum_hist_bits(&df, &tmp_d);
    }

    let hdr_bytes = tmp_w.finish().len();
    (tokens, meta, hdr_bytes * 8 + payload_bits)
}

#[allow(clippy::too_many_arguments)]
fn write_image_stream(
    writer: &mut BitWriter,
    pixels: &[u32],
    width: usize,
    level: u8,
    allow_cache: bool,
    allow_meta: bool,
    allow_dp: bool,
    lit_model: &LitBitModel,
    sc: &mut HuffmanScratch,
) {
    let single_channel = lit_model.r.iter().all(|&b| b == 0)
        && lit_model.b.iter().all(|&b| b == 0)
        && lit_model.a.iter().all(|&b| b == 0);
    let mut raw = find_raw_tokens(pixels, width, level, lit_model, single_channel, allow_dp);
    let cb_penalty = |cb: u8| -> f64 { f64::from(u32::from(cb > 0) << cb) * 0.25 };
    let select_best_cb =
        |toks: &[RawMatchToken], cands: &[u8], sc: &mut HuffmanScratch| -> (u8, f64) {
            let mut best_cb = 0u8;
            let mut best_cost = eval_cache_bits_cost(toks, pixels, width, 0, allow_meta, sc);
            for &cb in cands {
                if cb == 0 {
                    continue;
                }
                let c =
                    eval_cache_bits_cost(toks, pixels, width, cb, allow_meta, sc) + cb_penalty(cb);
                if c < best_cost {
                    best_cost = c;
                    best_cb = cb;
                }
            }
            (best_cb, best_cost)
        };
    let (cache_bits, best_std_cost): (u8, f64) = if !allow_cache
        || level == 0
        || pixels.len() < 16
        || (single_channel && allow_meta && level >= 3 && pixels.len() >= 16_384)
    {
        (0, f64::INFINITY)
    } else if level >= 3 && pixels.len() >= 1024 {
        let cands: &[u8] = if single_channel {
            &[1, 2, 4, 8]
        } else {
            &[1, 4, 8, 10]
        };
        let (mut best_cb, mut best_cost) = select_best_cb(&raw, cands, sc);
        if !single_channel && level >= 7 && (3..8).contains(&best_cb) {
            for cb in [best_cb - 1, (best_cb + 1).min(10)] {
                let c =
                    eval_cache_bits_cost(&raw, pixels, width, cb, allow_meta, sc) + cb_penalty(cb);
                if c < best_cost {
                    best_cost = c;
                    best_cb = cb;
                }
            }
        }
        (best_cb, best_cost)
    } else {
        (6, f64::INFINITY)
    };

    let is_pal_packed = single_channel && (pixels.get(1).copied().unwrap_or(0) >> 24) == 0xFF;
    let (cache_bits, precomputed): (u8, PrecompTokens) = if allow_meta
        && !allow_dp
        && (!single_channel || is_pal_packed)
        && level >= 4
        && pixels.len() >= 16_384
    {
        let try_rle = {
            let mut hits = 0usize;
            let mut total = 0usize;
            for i in (width..pixels.len()).step_by(8) {
                let px = pixels[i];
                if px == pixels[i - 1] || px == pixels[i - width] {
                    hits += 1;
                }
                total += 1;
            }
            if level >= 7 {
                hits * 4 >= total
            } else {
                hits * 3 >= total
            }
        };
        if try_rle {
            let rle_raw = find_rle_tokens(pixels, width, lit_model, single_channel);
            let (rle_cb, rle_cost_opt, check_exact) = if is_pal_packed {
                (0u8, 0.0f64, true)
            } else {
                debug_assert!(allow_cache && !single_channel && best_std_cost.is_finite());
                let (rcb, rle_cost) = select_best_cb(&rle_raw, &[cache_bits, 9, 10], sc);
                (rcb, rle_cost, level >= 5 && rle_cost < best_std_cost * 1.01)
            };
            if check_exact {
                let (std_toks, std_meta, std_bits) = prepare_and_measure_stream(
                    &raw, pixels, width, level, cache_bits, allow_meta, sc,
                );
                let (rle_toks, rle_meta, rle_bits) = prepare_and_measure_stream(
                    &rle_raw, pixels, width, level, rle_cb, allow_meta, sc,
                );
                if rle_bits < std_bits {
                    (rle_cb, Some((rle_toks, rle_meta)))
                } else {
                    (cache_bits, Some((std_toks, std_meta)))
                }
            } else if !is_pal_packed && rle_cost_opt < best_std_cost {
                raw = rle_raw;
                (rle_cb, None)
            } else {
                (cache_bits, None)
            }
        } else {
            (cache_bits, None)
        }
    } else {
        (cache_bits, None)
    };

    if cache_bits > 0 {
        writer.write_bits(1, 1);
        writer.write_bits(u32::from(cache_bits), 4);
    } else {
        writer.write_bits(0, 1);
    }

    let cache_size = if cache_bits > 0 {
        1usize << cache_bits
    } else {
        0
    };
    let g_len = NUM_LITERAL_CODES + NUM_LENGTH_CODES + cache_size;
    let (tokens, meta) = if let Some((toks, mc)) = precomputed {
        (toks, mc)
    } else {
        let toks = materialize_tokens(&raw, pixels, cache_bits, allow_meta && level >= 2);
        let do_meta = allow_meta && level >= 3 && pixels.len() >= 16_384 && toks.len() >= 2_048;
        let mc = if do_meta {
            let hbits = choose_meta_hbits(width, pixels.len() / width, pixels.len());
            build_meta_clusters(&toks, width, pixels.len() / width, hbits, g_len)
        } else {
            None
        };
        (toks, mc)
    };

    if let Some(mc) = meta {
        let num_groups = mc.clusters.len();
        writer.write_bits(1, 1); // meta prefix present
        writer.write_bits(u32::from(mc.hbits - 2), 3);
        let entropy_img: Vec<u32> = mc
            .tile_gids
            .iter()
            .map(|&gid| ARGB_BLACK | (gid << 8))
            .collect();
        let em = sample_lit_bit_model(&entropy_img);
        write_image_stream(writer, &entropy_img, mc.ew, 2, false, false, false, &em, sc);

        let mut all_g = Vec::with_capacity(num_groups * g_len);
        let mut all_r = Vec::with_capacity(num_groups * NUM_LITERAL_CODES);
        let mut all_b = Vec::with_capacity(num_groups * NUM_LITERAL_CODES);
        let mut all_a = Vec::with_capacity(num_groups * NUM_LITERAL_CODES);
        let mut all_d = Vec::with_capacity(num_groups * NUM_DISTANCE_CODES);

        let mut tmp_g = vec![(0u32, 0u8); g_len];
        let mut tmp_r = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut tmp_b = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut tmp_a = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut tmp_d = [(0u32, 0u8); NUM_DISTANCE_CODES];

        for h in &mc.clusters {
            write_prefix_code(writer, &h.g, &mut tmp_g, sc);
            write_prefix_code(writer, &h.r, &mut tmp_r, sc);
            write_prefix_code(writer, &h.b, &mut tmp_b, sc);
            write_prefix_code(writer, &h.a, &mut tmp_a, sc);
            write_prefix_code(writer, &h.d, &mut tmp_d, sc);
            all_g.extend_from_slice(&tmp_g);
            all_r.extend_from_slice(&tmp_r);
            all_b.extend_from_slice(&tmp_b);
            all_a.extend_from_slice(&tmp_a);
            all_d.extend_from_slice(&tmp_d);
        }

        let mut px_x = 0usize;
        let mut px_y = 0usize;
        for (tok, px_len) in tokens {
            let tid = (px_y >> mc.hbits) * mc.ew + (px_x >> mc.hbits);
            let gid = mc.tile_gids[tid] as usize;
            let g_base = gid * g_len;
            let rgb_base = gid * NUM_LITERAL_CODES;
            let d_base = gid * NUM_DISTANCE_CODES;
            match tok {
                EncodedToken::Literal(px) => {
                    let (gc, gl) = all_g[g_base + ((px >> 8) & 0xFF) as usize];
                    let (rc, rl) = all_r[rgb_base + ((px >> 16) & 0xFF) as usize];
                    let (bc, bl) = all_b[rgb_base + (px & 0xFF) as usize];
                    let (ac, al) = all_a[rgb_base + ((px >> 24) & 0xFF) as usize];
                    writer.write_bits(gc, gl);
                    writer.write_bits(rc, rl);
                    writer.write_bits(bc, bl);
                    writer.write_bits(ac, al);
                }
                EncodedToken::Copy {
                    len_sym,
                    len_ex,
                    len_eb,
                    dist_sym,
                    dist_ex,
                    dist_eb,
                } => {
                    let (gc, gl) = all_g[g_base + NUM_LITERAL_CODES + usize::from(len_sym)];
                    writer.write_bits(gc, gl);
                    writer.write_bits(u32::from(len_ex), len_eb);
                    let (dc, dl) = all_d[d_base + usize::from(dist_sym)];
                    writer.write_bits(dc, dl);
                    writer.write_bits(dist_ex, dist_eb);
                }
                EncodedToken::Cache(ch) => {
                    let (gc, gl) =
                        all_g[g_base + NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(ch)];
                    writer.write_bits(gc, gl);
                }
            }
            px_x += usize::from(px_len);
            while px_x >= width {
                px_x -= width;
                px_y += 1;
            }
        }
        return;
    }

    if allow_meta {
        writer.write_bits(0, 1); // single Huffman group
    }

    let mut green_freqs = vec![0u32; g_len];
    let mut red_freqs = [0u32; NUM_LITERAL_CODES];
    let mut blue_freqs = [0u32; NUM_LITERAL_CODES];
    let mut alpha_freqs = [0u32; NUM_LITERAL_CODES];
    let mut dist_freqs = [0u32; NUM_DISTANCE_CODES];

    for &(tok, _) in &tokens {
        match tok {
            EncodedToken::Literal(px) => {
                green_freqs[((px >> 8) & 0xFF) as usize] += 1;
                red_freqs[((px >> 16) & 0xFF) as usize] += 1;
                blue_freqs[(px & 0xFF) as usize] += 1;
                alpha_freqs[((px >> 24) & 0xFF) as usize] += 1;
            }
            EncodedToken::Copy {
                len_sym, dist_sym, ..
            } => {
                green_freqs[NUM_LITERAL_CODES + usize::from(len_sym)] += 1;
                dist_freqs[usize::from(dist_sym)] += 1;
            }
            EncodedToken::Cache(ch) => {
                green_freqs[NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(ch)] += 1;
            }
        }
    }

    let mut g_codes = vec![(0u32, 0u8); g_len];
    let mut r_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut b_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut a_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
    let mut d_codes = [(0u32, 0u8); NUM_DISTANCE_CODES];

    write_prefix_code(writer, &green_freqs, &mut g_codes, sc);
    write_prefix_code(writer, &red_freqs, &mut r_codes, sc);
    write_prefix_code(writer, &blue_freqs, &mut b_codes, sc);
    write_prefix_code(writer, &alpha_freqs, &mut a_codes, sc);
    write_prefix_code(writer, &dist_freqs, &mut d_codes, sc);

    for (tok, _) in tokens {
        match tok {
            EncodedToken::Literal(px) => {
                let (gc, gl) = g_codes[((px >> 8) & 0xFF) as usize];
                let (rc, rl) = r_codes[((px >> 16) & 0xFF) as usize];
                let (bc, bl) = b_codes[(px & 0xFF) as usize];
                let (ac, al) = a_codes[((px >> 24) & 0xFF) as usize];
                writer.write_bits(gc, gl);
                writer.write_bits(rc, rl);
                writer.write_bits(bc, bl);
                writer.write_bits(ac, al);
            }
            EncodedToken::Copy {
                len_sym,
                len_ex,
                len_eb,
                dist_sym,
                dist_ex,
                dist_eb,
            } => {
                let (gc, gl) = g_codes[NUM_LITERAL_CODES + usize::from(len_sym)];
                writer.write_bits(gc, gl);
                writer.write_bits(u32::from(len_ex), len_eb);
                let (dc, dl) = d_codes[usize::from(dist_sym)];
                writer.write_bits(dc, dl);
                writer.write_bits(dist_ex, dist_eb);
            }
            EncodedToken::Cache(ch) => {
                let (gc, gl) = g_codes[NUM_LITERAL_CODES + NUM_LENGTH_CODES + usize::from(ch)];
                writer.write_bits(gc, gl);
            }
        }
    }
}

fn apply_forward_subtract_green(pixels: &mut [u32]) {
    for px in pixels {
        let v = *px;
        let g = (v >> 8) & 0xFF;
        let r = v.wrapping_sub(g << 16) & 0x00FF_0000;
        let b = v.wrapping_sub(g) & 0xFF;
        *px = (v & 0xFF00_FF00) | r | b;
    }
}

#[inline]
fn argb_l1_abs(res: u32) -> u64 {
    let a = u64::from(((res >> 24) as u8 as i8).unsigned_abs());
    let r = u64::from(((res >> 16) as u8 as i8).unsigned_abs());
    let g = u64::from(((res >> 8) as u8 as i8).unsigned_abs());
    let b = u64::from((res as u8 as i8).unsigned_abs());
    a + r + g + b
}

#[allow(clippy::too_many_lines)]
fn apply_forward_predictor(
    pixels: &[u32],
    width: usize,
    height: usize,
    size_bits: u8,
) -> (Vec<u32>, usize, Vec<u32>) {
    let gw = subsampled_size(width, size_bits);
    let gh = subsampled_size(height, size_bits);
    let mut grid = vec![ARGB_BLACK; gw * gh];
    let mut out = pixels.to_vec();
    let tile_size = 1usize << size_bits;

    for ty in 0..gh {
        let y0 = (ty * tile_size).max(1);
        let y1 = ((ty + 1) * tile_size).min(height);
        for tx in 0..gw {
            let x0 = (tx * tile_size).max(1);
            let x1 = ((tx + 1) * tile_size).min(width);
            let mut best_mode = 1u8;
            let mut best_score = u64::MAX;

            if y0 < y1 && x0 < x1 {
                let step = if tile_size >= 16 && (y1 - y0) >= 8 && (x1 - x0) >= 8 {
                    2usize
                } else {
                    1usize
                };
                let mut scores = [0u64; 14];
                for y in (y0..y1).step_by(step) {
                    let row = y * width;
                    let prev = (y - 1) * width;
                    for x in (x0..x1).step_by(step) {
                        let cur = pixels[row + x];
                        let left = pixels[row + x - 1];
                        let top = pixels[prev + x];
                        let tl = pixels[prev + x - 1];
                        let tr = pixels[prev + x + 1];
                        let avg_l_t = average2(left, top);
                        let avg_l_tl = average2(left, tl);
                        let avg_tl_t = average2(tl, top);
                        let avg_t_tr = average2(top, tr);
                        let preds = [
                            ARGB_BLACK,
                            left,
                            top,
                            tr,
                            tl,
                            average2(average2(left, tr), top),
                            avg_l_tl,
                            avg_l_t,
                            avg_tl_t,
                            avg_t_tr,
                            average2(avg_l_tl, avg_t_tr),
                            select_predictor(left, top, tl),
                            clamp_add_subtract_full(left, top, tl),
                            clamp_add_subtract_half(avg_l_t, tl),
                        ];
                        for (s, p) in scores.iter_mut().zip(preds) {
                            *s += argb_l1_abs(sub_pixels(cur, p));
                        }
                    }
                }
                for (mode, &score) in scores.iter().enumerate() {
                    if score < best_score {
                        best_score = score;
                        best_mode = mode as u8;
                    }
                }
            }
            grid[ty * gw + tx] = ARGB_BLACK | (u32::from(best_mode) << 8);
        }
    }

    debug_assert!(width > 0 && height > 0);
    out[0] = sub_pixels(pixels[0], ARGB_BLACK);
    for x in 1..width {
        out[x] = sub_pixels(pixels[x], pixels[x - 1]);
    }
    for y in 1..height {
        let row = y * width;
        let prev = (y - 1) * width;
        out[row] = sub_pixels(pixels[row], pixels[prev]);
        let tile_row = (y >> size_bits) * gw;
        for tx in 0..gw {
            let x0 = (tx * tile_size).max(1);
            if x0 >= width {
                break;
            }
            let x1 = ((tx + 1) * tile_size).min(width);
            let mode = ((grid[tile_row + tx] >> 8) & 0xFF) as u8;
            match mode {
                0 => {
                    for x in x0..x1 {
                        out[row + x] = sub_pixels(pixels[row + x], ARGB_BLACK);
                    }
                }
                1 => {
                    for x in x0..x1 {
                        out[row + x] = sub_pixels(pixels[row + x], pixels[row + x - 1]);
                    }
                }
                2 => {
                    for x in x0..x1 {
                        out[row + x] = sub_pixels(pixels[row + x], pixels[prev + x]);
                    }
                }
                3 => {
                    for x in x0..x1 {
                        out[row + x] = sub_pixels(pixels[row + x], pixels[prev + x + 1]);
                    }
                }
                4 => {
                    for x in x0..x1 {
                        out[row + x] = sub_pixels(pixels[row + x], pixels[prev + x - 1]);
                    }
                }
                5 => {
                    for x in x0..x1 {
                        let p = average2(
                            average2(pixels[row + x - 1], pixels[prev + x + 1]),
                            pixels[prev + x],
                        );
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                6 => {
                    for x in x0..x1 {
                        let p = average2(pixels[row + x - 1], pixels[prev + x - 1]);
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                7 => {
                    for x in x0..x1 {
                        let p = average2(pixels[row + x - 1], pixels[prev + x]);
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                8 => {
                    for x in x0..x1 {
                        let p = average2(pixels[prev + x - 1], pixels[prev + x]);
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                9 => {
                    for x in x0..x1 {
                        let p = average2(pixels[prev + x], pixels[prev + x + 1]);
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                10 => {
                    for x in x0..x1 {
                        let p = average2(
                            average2(pixels[row + x - 1], pixels[prev + x - 1]),
                            average2(pixels[prev + x], pixels[prev + x + 1]),
                        );
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                11 => {
                    for x in x0..x1 {
                        let p = select_predictor(
                            pixels[row + x - 1],
                            pixels[prev + x],
                            pixels[prev + x - 1],
                        );
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                12 => {
                    for x in x0..x1 {
                        let p = clamp_add_subtract_full(
                            pixels[row + x - 1],
                            pixels[prev + x],
                            pixels[prev + x - 1],
                        );
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
                _ => {
                    for x in x0..x1 {
                        let p = clamp_add_subtract_half(
                            average2(pixels[row + x - 1], pixels[prev + x]),
                            pixels[prev + x - 1],
                        );
                        out[row + x] = sub_pixels(pixels[row + x], p);
                    }
                }
            }
        }
    }

    (out, gw, grid)
}

#[allow(clippy::many_single_char_names)]
fn try_apply_forward_cross_color(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
) -> Option<(usize, Vec<u32>)> {
    let gw = subsampled_size(width, size_bits);
    let gh = subsampled_size(height, size_bits);
    let mut grid = vec![ARGB_BLACK; gw * gh];
    let tile_size = 1usize << size_bits;
    let mut before_err = 0u64;
    let mut after_err = 0u64;

    let mut r_before = [0u32; NUM_LITERAL_CODES];
    let mut b_before = [0u32; NUM_LITERAL_CODES];
    let mut r_after = [0u32; NUM_LITERAL_CODES];
    let mut b_after = [0u32; NUM_LITERAL_CODES];
    let tune_step = if tile_size >= 16 { 4 } else { 2 };

    for ty in 0..gh {
        let y0 = ty * tile_size;
        let y1 = (y0 + tile_size).min(height);
        for tx in 0..gw {
            let x0 = tx * tile_size;
            let x1 = (x0 + tile_size).min(width);
            let mut sum_gg = 0i64;
            let mut sum_gr = 0i64;
            let mut sum_gb = 0i64;
            let mut sum_rr = 0i64;
            let mut sum_rb = 0i64;
            let mut tile_before = 0u64;

            for y in y0..y1 {
                let row = y * width;
                for &px in &pixels[row + x0..row + x1] {
                    let r = i64::from(((px >> 16) & 0xFF) as u8 as i8);
                    let g = i64::from(((px >> 8) & 0xFF) as u8 as i8);
                    let b = i64::from((px & 0xFF) as u8 as i8);
                    sum_gg += g * g;
                    sum_gr += g * r;
                    sum_gb += g * b;
                    sum_rr += r * r;
                    sum_rb += r * b;
                    tile_before += r.unsigned_abs() + b.unsigned_abs();
                }
            }

            let best_g_to_r = ((sum_gr * 32) / sum_gg.max(1)).clamp(-128, 127) as i8;
            let g_b_est = ((sum_gb * 32) / sum_gg.max(1)).clamp(-128, 127);
            let r_b_rem = sum_rb - (g_b_est * sum_gr) / 32;
            let best_g_to_b = g_b_est as i8;
            let best_r_to_b = ((r_b_rem * 32) / sum_rr.max(1)).clamp(-128, 127) as i8;

            // Fine L1 tuning on subsampled tile pixels around LS estimate.
            let mut cur_gr = best_g_to_r;
            let mut cur_gb = best_g_to_b;
            let mut cur_rb = best_r_to_b;
            let mut best_l1_r = u64::MAX;
            for delta in [-8i32, -4, -2, -1, 0, 1, 2, 4, 8] {
                let cand = (i32::from(best_g_to_r) + delta).clamp(-128, 127) as i8;
                let mut err = 0u64;
                for y in (y0..y1).step_by(tune_step) {
                    let row = y * width;
                    for &px in pixels[row + x0..row + x1].iter().step_by(tune_step) {
                        let r = ((px >> 16) & 0xFF) as i32;
                        let g = ((px >> 8) & 0xFF) as u8 as i8;
                        let rn = ((r - color_transform_delta(cand, g)) & 0xFF) as u8 as i8;
                        err += u64::from(rn.unsigned_abs());
                    }
                }
                if err < best_l1_r {
                    best_l1_r = err;
                    cur_gr = cand;
                }
            }
            let mut best_l1_b = u64::MAX;
            for dg in [-4i32, -2, 0, 2, 4] {
                let cgb = (i32::from(best_g_to_b) + dg).clamp(-128, 127) as i8;
                for dr in [-4i32, 0, 4] {
                    let crb = (i32::from(best_r_to_b) + dr).clamp(-128, 127) as i8;
                    let mut err = 0u64;
                    for y in (y0..y1).step_by(tune_step) {
                        let row = y * width;
                        for &px in pixels[row + x0..row + x1].iter().step_by(tune_step) {
                            let r = ((px >> 16) & 0xFF) as u8 as i8;
                            let g = ((px >> 8) & 0xFF) as u8 as i8;
                            let b = (px & 0xFF) as i32;
                            let bn = ((b
                                - color_transform_delta(cgb, g)
                                - color_transform_delta(crb, r))
                                & 0xFF) as u8 as i8;
                            err += u64::from(bn.unsigned_abs());
                        }
                    }
                    if err < best_l1_b {
                        best_l1_b = err;
                        cur_gb = cgb;
                        cur_rb = crb;
                    }
                }
            }

            let mut tile_after = 0u64;
            for y in y0..y1 {
                let row = y * width;
                let sample_row = (y & 1) == 0;
                for (dx, &px) in pixels[row + x0..row + x1].iter().enumerate() {
                    let r = ((px >> 16) & 0xFF) as i32;
                    let g = ((px >> 8) & 0xFF) as u8 as i8;
                    let b = (px & 0xFF) as i32;
                    let rn_u8 = (r - color_transform_delta(cur_gr, g)) as u8;
                    let bn_u8 = (b
                        - color_transform_delta(cur_gb, g)
                        - color_transform_delta(cur_rb, (r as u8) as i8))
                        as u8;
                    tile_after += u64::from((rn_u8 as i8).unsigned_abs())
                        + u64::from((bn_u8 as i8).unsigned_abs());
                    if sample_row && (dx & 1) == 0 {
                        r_before[r as usize] += 1;
                        b_before[b as usize] += 1;
                        r_after[rn_u8 as usize] += 1;
                        b_after[bn_u8 as usize] += 1;
                    }
                }
            }

            before_err += tile_before;
            if tile_after < tile_before {
                after_err += tile_after;
                grid[ty * gw + tx] = ARGB_BLACK
                    | (u32::from(cur_rb as u8) << 16)
                    | (u32::from(cur_gb as u8) << 8)
                    | u32::from(cur_gr as u8);
            } else {
                after_err += tile_before;
                grid[ty * gw + tx] = ARGB_BLACK; // multipliers (0, 0, 0)
            }
        }
    }

    // Commit CrossColor when it reduces R/B L1 residual or sampled R/B Shannon entropy enough to cover grid overhead.
    let grid_overhead_bits = u64_to_f64((gw * gh * 12) as u64);
    let before_rb_bits = (shannon_cost_bits(&r_before) + shannon_cost_bits(&b_before)) * 4.0;
    let after_rb_bits = (shannon_cost_bits(&r_after) + shannon_cost_bits(&b_after)) * 4.0;
    let improves_l1 = after_err + (gw * gh * 8) as u64 <= before_err;
    let improves_entropy = after_rb_bits + grid_overhead_bits < before_rb_bits;
    if !improves_l1 && !improves_entropy {
        return None;
    }

    for ty in 0..gh {
        let y0 = ty * tile_size;
        let y1 = (y0 + tile_size).min(height);
        for tx in 0..gw {
            let elem = grid[ty * gw + tx];
            let g_to_r = (elem & 0xFF) as u8 as i8;
            let g_to_b = ((elem >> 8) & 0xFF) as u8 as i8;
            let r_to_b = ((elem >> 16) & 0xFF) as u8 as i8;
            if g_to_r == 0 && g_to_b == 0 && r_to_b == 0 {
                continue;
            }
            let x0 = tx * tile_size;
            let x1 = (x0 + tile_size).min(width);
            for y in y0..y1 {
                let row = y * width;
                for px in &mut pixels[row + x0..row + x1] {
                    let v = *px;
                    let a = v & 0xFF00_0000;
                    let r = ((v >> 16) & 0xFF) as i32;
                    let g = ((v >> 8) & 0xFF) as i32;
                    let b = (v & 0xFF) as i32;
                    let gs = (g as u8) as i8;
                    let rs = (r as u8) as i8;
                    let rn = (r - color_transform_delta(g_to_r, gs)) & 0xFF;
                    let bn =
                        (b - color_transform_delta(g_to_b, gs) - color_transform_delta(r_to_b, rs))
                            & 0xFF;
                    *px = a | ((rn as u32) << 16) | ((g as u32) << 8) | (bn as u32);
                }
            }
        }
    }
    Some((gw, grid))
}

struct PaletteTable {
    palette: Vec<u32>,
    keys: [u32; 512],
    vals: [u16; 512],
}

impl PaletteTable {
    #[inline]
    fn lookup(&self, px: u32) -> u32 {
        let mut slot = ((px.wrapping_mul(0x9E37_79B1)) >> 23) as usize & 511;
        loop {
            let v = self.vals[slot];
            if v == u16::MAX {
                return 0;
            }
            if self.keys[slot] == px {
                return u32::from(v);
            }
            slot = (slot + 1) & 511;
        }
    }
}

fn try_build_palette(pixels: &[u32]) -> Option<PaletteTable> {
    let mut keys = [0u32; 512];
    let mut vals = [u16::MAX; 512];
    let mut palette = Vec::with_capacity(256);

    for &px in pixels {
        let mut slot = ((px.wrapping_mul(0x9E37_79B1)) >> 23) as usize & 511;
        loop {
            let v = vals[slot];
            if v == u16::MAX {
                if palette.len() >= 256 {
                    return None;
                }
                keys[slot] = px;
                vals[slot] = palette.len() as u16;
                palette.push(px);
                break;
            }
            if keys[slot] == px {
                break;
            }
            slot = (slot + 1) & 511;
        }
    }

    palette.sort_unstable();
    vals.fill(u16::MAX);
    for (idx, &px) in palette.iter().enumerate() {
        let mut slot = ((px.wrapping_mul(0x9E37_79B1)) >> 23) as usize & 511;
        while vals[slot] != u16::MAX {
            slot = (slot + 1) & 511;
        }
        keys[slot] = px;
        vals[slot] = idx as u16;
    }

    Some(PaletteTable {
        palette,
        keys,
        vals,
    })
}

/// Encode packed `RGBA` pixels into a `VP8L` lossless bitstream.
#[allow(clippy::many_single_char_names)]
pub fn encode_vp8l_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    config: &Vp8lEncodeConfig,
) -> Result<Vec<u8>> {
    validate_packed_pixels(rgba, width, height, stride, 4)?;
    let w = width as usize;
    let h = height as usize;
    let min_stride = w * 4;
    let mut argb = Vec::with_capacity(w * h);
    let mut all_opaque = 0xFFu8;
    if config.exact {
        for y in 0..h {
            let row = &rgba[y * stride..y * stride + min_stride];
            for px in row.chunks_exact(4) {
                all_opaque &= px[3];
                argb.push(argb_pack(px[3], px[0], px[1], px[2]));
            }
        }
    } else {
        for y in 0..h {
            let row = &rgba[y * stride..y * stride + min_stride];
            for px in row.chunks_exact(4) {
                let a = px[3];
                all_opaque &= a;
                let v = if a == 0 {
                    0
                } else {
                    argb_pack(a, px[0], px[1], px[2])
                };
                argb.push(v);
            }
        }
    }
    encode_vp8l_argb(&argb, width, height, all_opaque != 0xFF, config)
}

/// Encode packed `RGB` pixels into a `VP8L` lossless bitstream (`has_alpha = false`).
pub fn encode_vp8l_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    config: &Vp8lEncodeConfig,
) -> Result<Vec<u8>> {
    validate_packed_pixels(rgb, width, height, stride, 3)?;
    let w = width as usize;
    let h = height as usize;
    let min_stride = w * 3;
    let mut argb = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &rgb[y * stride..y * stride + min_stride];
        for px in row.chunks_exact(3) {
            argb.push(argb_pack(255, px[0], px[1], px[2]));
        }
    }
    encode_vp8l_argb(&argb, width, height, false, config)
}

fn validate_packed_pixels(
    data: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    bpp: usize,
) -> Result<()> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(WebpError::InvalidInput("invalid VP8L dimensions"));
    }
    let min_stride = (width as usize) * bpp;
    if stride < min_stride {
        return Err(WebpError::InvalidInput("stride smaller than width * bpp"));
    }
    let required = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(min_stride))
        .ok_or(WebpError::InvalidInput("pixel buffer size overflow"))?;
    if data.len() < required {
        return Err(WebpError::InvalidInput(
            "pixel buffer shorter than declared dimensions",
        ));
    }
    Ok(())
}

pub(crate) fn encode_vp8l_raw(
    argb: &[u32],
    width: u32,
    height: u32,
    config: Vp8lEncodeConfig,
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    debug_assert!(width > 0 && height > 0 && width <= 16_384 && height <= 16_384);
    debug_assert_eq!(argb.len(), w * h);
    let mut writer = BitWriter::new(argb.len() / 2 + 64);
    encode_vp8l_raw_into(&mut writer, argb, w, h, config);
    writer.finish()
}

/// Encode `ARGB` `u32` pixels (`0xAARRGGBB`) into a `VP8L` lossless bitstream.
pub fn encode_vp8l_argb(
    argb: &[u32],
    width: u32,
    height: u32,
    has_alpha: bool,
    config: &Vp8lEncodeConfig,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(WebpError::InvalidInput("invalid VP8L dimensions"));
    }
    let w = width as usize;
    let h = height as usize;
    if argb.len() != w * h {
        return Err(WebpError::InvalidInput("ARGB buffer length mismatch"));
    }

    let mut writer = BitWriter::new(argb.len() / 2 + 64);
    writer.write_bits(u32::from(VP8L_SIGNATURE), 8);
    writer.write_bits(width - 1, 14);
    writer.write_bits(height - 1, 14);
    writer.write_bits(u32::from(has_alpha), 1);
    writer.write_bits(0, 3); // version = 0
    encode_vp8l_raw_into(&mut writer, argb, w, h, *config);
    Ok(writer.finish())
}

#[allow(clippy::cast_precision_loss)]
fn sample_lit_bit_model_2d(pixels: &[u32], width: usize) -> LitBitModel {
    if pixels.is_empty() {
        return LitBitModel {
            g: [6; 256],
            r: [6; 256],
            b: [6; 256],
            a: [6; 256],
            avg_half_bits: 24,
        };
    }
    let step = (pixels.len() / 32_768).max(1);
    let mut gh = [0u32; 256];
    let mut rh = [0u32; 256];
    let mut bh = [0u32; 256];
    let mut ah = [0u32; 256];
    let mut fb_gh = [0u32; 256];
    let mut fb_rh = [0u32; 256];
    let mut fb_bh = [0u32; 256];
    let mut fb_ah = [0u32; 256];
    let mut samples = 0usize;
    let mut fb_samples = 0usize;
    let mut idx = 0usize;
    while idx < pixels.len() {
        let px = pixels[idx];
        fb_ah[((px >> 24) & 0xFF) as usize] += 1;
        fb_rh[((px >> 16) & 0xFF) as usize] += 1;
        fb_gh[((px >> 8) & 0xFF) as usize] += 1;
        fb_bh[(px & 0xFF) as usize] += 1;
        fb_samples += 1;
        let dup = (idx > 0 && px == pixels[idx - 1])
            || (width > 0 && idx >= width && px == pixels[idx - width]);
        if !dup {
            ah[((px >> 24) & 0xFF) as usize] += 1;
            rh[((px >> 16) & 0xFF) as usize] += 1;
            gh[((px >> 8) & 0xFF) as usize] += 1;
            bh[(px & 0xFF) as usize] += 1;
            samples += 1;
        }
        idx += step;
    }
    let use_full = samples < 256 || (fb_gh[0] as usize) * 3 >= fb_samples;
    let (gh, rh, bh, ah, samples) = if use_full {
        (&fb_gh, &fb_rh, &fb_bh, &fb_ah, fb_samples)
    } else {
        (&gh, &rh, &bh, &ah, samples)
    };
    let nf = samples as f64;
    let log_n = nf.log2();
    let mut avg_bits = 0.0f64;
    let count_active = |h: &[u32; 256]| h.iter().filter(|&&c| c > 0).count();
    let single_ch = count_active(rh) <= 1
        && count_active(bh) <= 1
        && count_active(ah) <= 1
        && count_active(gh) > 8;
    let build_tab = |hist: &[u32; 256], min_hb: f64, avg: &mut f64| -> [u8; 256] {
        let active = count_active(hist);
        if active <= 1 {
            return [0u8; 256];
        }
        let mut tab = [16u8; 256];
        for (i, &c) in hist.iter().enumerate() {
            if c > 0 {
                let cf = f64::from(c);
                let b = log_n - cf.log2();
                *avg += (cf / nf) * b;
                tab[i] = (b * 2.0).round().clamp(min_hb, 24.0) as u8;
            }
        }
        tab
    };
    let g = build_tab(gh, if single_ch { 2.5 } else { 2.0 }, &mut avg_bits);
    let r = build_tab(rh, 1.0, &mut avg_bits);
    let b = build_tab(bh, 1.0, &mut avg_bits);
    let a = build_tab(ah, 1.0, &mut avg_bits);
    LitBitModel {
        g,
        r,
        b,
        a,
        avg_half_bits: ((avg_bits * 2.0).round() as i32).clamp(2, 56),
    }
}

#[allow(clippy::cast_precision_loss)]
fn sample_lit_bit_model(pixels: &[u32]) -> LitBitModel {
    sample_lit_bit_model_2d(pixels, 0)
}

/// Fast row-sampled stream size estimate (in bits) to compare `NoPred` vs `Pred` pipelines.
#[allow(clippy::cast_precision_loss)]
fn estimate_stream_cost_bits(pixels: &[u32], width: usize, height: usize) -> f64 {
    if pixels.is_empty() || width < 2 || height < 2 {
        return f64::INFINITY;
    }
    let mut gh = [0u32; 256];
    let mut rh = [0u32; 256];
    let mut bh = [0u32; 256];
    let mut ah = [0u32; 256];
    let row_step = (height / 96).max(1);
    let mut lit_count = 0usize;
    let mut run_matches = 0usize;
    let mut neighbor_matches = 0usize;
    let mut total_sampled = 0usize;

    let mut y = 1usize;
    while y < height {
        let row = y * width;
        let prev = (y - 1) * width;
        let mut run_len = 0usize;
        for x in 1..width {
            let px = pixels[row + x];
            total_sampled += 1;
            if px == pixels[row + x - 1] {
                run_matches += 1;
                run_len += 1;
                if run_len <= 1 {
                    // First match of a run may start a copy
                }
                continue;
            }
            run_len = 0;
            if px == pixels[prev + x]
                || px == pixels[prev + x - 1]
                || (x >= 2 && px == pixels[row + x - 2])
                || (x + 1 < width && px == pixels[prev + x + 1])
            {
                neighbor_matches += 1;
                continue;
            }
            ah[((px >> 24) & 0xFF) as usize] += 1;
            rh[((px >> 16) & 0xFF) as usize] += 1;
            gh[((px >> 8) & 0xFF) as usize] += 1;
            bh[(px & 0xFF) as usize] += 1;
            lit_count += 1;
        }
        y += row_step;
    }

    let lit_bits = if lit_count == 0 {
        0.0
    } else {
        let nf = lit_count as f64;
        let log_n = nf.log2();
        let mut b = 0.0f64;
        for hist in [&gh, &rh, &bh, &ah] {
            for &c in hist {
                if c > 0 {
                    let cf = f64::from(c);
                    b += cf * (log_n - cf.log2());
                }
            }
        }
        b
    };
    let match_bits = (run_matches as f64) * 1.2 + (neighbor_matches as f64) * 3.5;
    let scale = (pixels.len() as f64) / (total_sampled.max(1) as f64);
    (lit_bits + match_bits) * scale
}

#[allow(clippy::cast_precision_loss)]
fn is_incompressible_noise(argb: &[u32], width: usize) -> bool {
    let len = argb.len();
    if width < 32 || len < 16_384 {
        return false;
    }
    let step = (len / 8_192).max(1);
    let mut g_hist = [0u32; 256];
    let mut r_hist = [0u32; 256];
    let mut b_hist = [0u32; 256];
    let mut a_hist = [0u32; 256];
    let mut dg_hist = [0u32; 256];
    let mut dr_hist = [0u32; 256];
    let mut db_hist = [0u32; 256];
    let mut samples = 0usize;
    let mut matches = 0usize;
    let mut idx = 1usize;
    while idx < len {
        let px = argb[idx];
        let prev = argb[idx - 1];
        if px == prev || (idx >= width && px == argb[idx - width]) {
            matches += 1;
        }
        let gr = ((px >> 8) & 0xFF) as usize;
        let rd = ((px >> 16) & 0xFF) as usize;
        let bl = (px & 0xFF) as usize;
        let al = ((px >> 24) & 0xFF) as usize;
        g_hist[gr] += 1;
        r_hist[rd] += 1;
        b_hist[bl] += 1;
        a_hist[al] += 1;
        dg_hist[(gr.wrapping_sub(((prev >> 8) & 0xFF) as usize)) & 0xFF] += 1;
        dr_hist[(rd.wrapping_sub(((prev >> 16) & 0xFF) as usize)) & 0xFF] += 1;
        db_hist[(bl.wrapping_sub((prev & 0xFF) as usize)) & 0xFF] += 1;
        samples += 1;
        idx += step;
    }
    if samples < 1024 || matches * 50 > samples {
        return false;
    }
    let nf = samples as f64;
    let log_n = nf.log2();
    let entropy = |hist: &[u32; 256]| -> f64 {
        let mut h = 0.0f64;
        for &c in hist {
            if c > 0 {
                let cf = f64::from(c);
                h += (cf / nf) * (log_n - cf.log2());
            }
        }
        h
    };
    let raw_rgb_ent = entropy(&r_hist) + entropy(&g_hist) + entropy(&b_hist);
    let delta_rgb_ent = entropy(&dr_hist) + entropy(&dg_hist) + entropy(&db_hist);
    let a_ent = entropy(&a_hist);
    raw_rgb_ent >= 22.8 && delta_rgb_ent >= 22.8 && (a_ent <= 0.05 || a_ent >= 7.5)
}

#[inline]
fn forward_sub_green_px(v: u32) -> u32 {
    let g = (v >> 8) & 0xFF;
    let r = v.wrapping_sub(g << 16) & 0x00FF_0000;
    let b = v.wrapping_sub(g) & 0xFF;
    (v & 0xFF00_FF00) | r | b
}

fn should_use_subtract_green(pixels: &[u32], w: usize, h: usize) -> bool {
    if w < 16 || h < 16 {
        return true;
    }
    let y_step = (h / 64).max(1);
    let x_step = (w / 128).max(1);
    let mut raw_score = 0u64;
    let mut sg_score = 0u64;
    for y in (1..h).step_by(y_step) {
        let row = y * w;
        let prev = (y - 1) * w;
        for x in (1..w).step_by(x_step) {
            let cur = pixels[row + x];
            let left = pixels[row + x - 1];
            let top = pixels[prev + x];
            let tl = pixels[prev + x - 1];
            let p_raw = clamp_add_subtract_full(left, top, tl);
            raw_score += argb_l1_abs(sub_pixels(cur, p_raw));

            let sg_cur = forward_sub_green_px(cur);
            let sg_l = forward_sub_green_px(left);
            let sg_t = forward_sub_green_px(top);
            let sg_tl = forward_sub_green_px(tl);
            let p_sg = clamp_add_subtract_full(sg_l, sg_t, sg_tl);
            sg_score += argb_l1_abs(sub_pixels(sg_cur, p_sg));
        }
    }
    sg_score < raw_score
}

#[allow(clippy::many_single_char_names)]
fn encode_vp8l_raw_into(
    writer: &mut BitWriter,
    argb: &[u32],
    w: usize,
    h: usize,
    config: Vp8lEncodeConfig,
) {
    let mut sc = HuffmanScratch::new();
    let pal_tab = if config.level >= 1 {
        try_build_palette(argb).filter(|p| w * h >= p.palette.len() * 2)
    } else {
        None
    };

    if let Some(ref pt) = pal_tab
        && pt.palette.len() <= 16
    {
        let pal = &pt.palette;
        let width_bits = if pal.len() <= 2 {
            3u8
        } else if pal.len() <= 4 {
            2
        } else {
            1
        };
        let mut pal_deltas = Vec::with_capacity(pal.len());
        pal_deltas.push(pal[0]);
        for i in 1..pal.len() {
            pal_deltas.push(sub_pixels(pal[i], pal[i - 1]));
        }

        writer.write_bits(1, 1); // transform present
        writer.write_bits(3, 2); // ColorIndexing
        writer.write_bits((pal.len() - 1) as u32, 8);
        let pal_bm = sample_lit_bit_model(&pal_deltas);
        write_image_stream(
            writer,
            &pal_deltas,
            pal.len(),
            2,
            false,
            false,
            false,
            &pal_bm,
            &mut sc,
        );

        let ppb = 1usize << width_bits;
        let bpp = 8usize >> width_bits;
        let pw = w.div_ceil(ppb);
        let mut packed = Vec::with_capacity(pw * h);
        for y in 0..h {
            let row = &argb[y * w..(y + 1) * w];
            for chunk in row.chunks(ppb) {
                let mut byte = 0u32;
                for (k, &px) in chunk.iter().enumerate() {
                    byte |= pt.lookup(px) << (k * bpp);
                }
                packed.push(ARGB_BLACK | (byte << 8));
            }
        }

        let packed_bm = sample_lit_bit_model_2d(&packed, pw);
        writer.write_bits(0, 1); // end of transforms
        write_image_stream(
            writer,
            &packed,
            packed_w_or(pw),
            config.level,
            true,
            true,
            false,
            &packed_bm,
            &mut sc,
        );
        return;
    }

    if let Some(ref pt) = pal_tab {
        // Palette with 17..=256 colors (`width_bits = 0`).
        // Prefer palette unless image is already 1-channel (`R=B` constant) AND predictor beats raw.
        let mut indices = Vec::with_capacity(argb.len());
        for &px in argb {
            indices.push(ARGB_BLACK | (pt.lookup(px) << 8));
        }
        let single_ch_pal = pt
            .palette
            .iter()
            .all(|&p| ((p ^ pt.palette[0]) & 0xFFFF_00FF) == 0);
        let use_pred_over_pal =
            if config.level >= 2 && w >= 16 && h >= 16 && pt.palette.len() >= 160 {
                let idx_est = estimate_stream_cost_bits(&indices, w, h);
                let quick_pred_ok = if single_ch_pal {
                    // Fast sampled Green predictor residual entropy check before full predictor allocation.
                    let mut gh = [0u32; 256];
                    let mut cnt = 0usize;
                    let rstep = (h / 48).max(1);
                    let mut y = 1usize;
                    while y < h {
                        let row = y * w;
                        let prev = (y - 1) * w;
                        for x in (1..w).step_by(2) {
                            let c = ((argb[row + x] >> 8) & 0xFF) as i32;
                            let l = ((argb[row + x - 1] >> 8) & 0xFF) as i32;
                            let t = ((argb[prev + x] >> 8) & 0xFF) as i32;
                            let tl = ((argb[prev + x - 1] >> 8) & 0xFF) as i32;
                            let p = ((l + t) >> 1) + (((l + t) >> 1) - tl) / 2;
                            let pred = p.clamp(0, 255);
                            gh[((c - pred) & 0xFF) as usize] += 1;
                            cnt += 1;
                        }
                        y += rstep;
                    }
                    let nf = u64_to_f64(cnt.max(1) as u64);
                    let log_n = nf.log2();
                    let ent: f64 = gh
                        .iter()
                        .filter(|&&c| c > 0)
                        .map(|&c| f64::from(c) * (log_n - f64::from(c).log2()))
                        .sum();
                    let q_est = ent * (u64_to_f64((w * h) as u64) / nf);
                    q_est < idx_est * 1.15
                } else {
                    true
                };
                if quick_pred_ok {
                    let mut work = argb.to_vec();
                    let use_subg = !single_ch_pal && should_use_subtract_green(&work, w, h);
                    if use_subg {
                        apply_forward_subtract_green(&mut work);
                    }
                    let size_bits = if w * h >= 524_288 { 5u8 } else { 4u8 };
                    let (pred_work, gw, grid) = apply_forward_predictor(&work, w, h, size_bits);
                    let pred_est = estimate_stream_cost_bits(&pred_work, w, h)
                        + u64_to_f64((gw * subsampled_size(h, size_bits) * 8) as u64);
                    if pred_est * 1.05 < idx_est {
                        Some((use_subg, pred_work, size_bits, gw, grid))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        if let Some((use_subg, mut work, size_bits, gw, grid)) = use_pred_over_pal {
            if use_subg {
                writer.write_bits(1, 1);
                writer.write_bits(2, 2); // SubtractGreen
            }
            writer.write_bits(1, 1);
            writer.write_bits(0, 2); // Predictor
            writer.write_bits(u32::from(size_bits - 2), 3);
            let grid_bm = sample_lit_bit_model(&grid);
            write_image_stream(writer, &grid, gw, 2, false, false, false, &grid_bm, &mut sc);
            if !single_ch_pal && config.level >= 4 && w >= 16 && h >= 16 {
                let cc_bits = if w * h >= 524_288 { 5u8 } else { 4u8 };
                if let Some((cc_gw, cc_grid)) =
                    try_apply_forward_cross_color(&mut work, w, h, cc_bits)
                {
                    writer.write_bits(1, 1);
                    writer.write_bits(1, 2); // CrossColor
                    writer.write_bits(u32::from(cc_bits - 2), 3);
                    let cc_bm = sample_lit_bit_model(&cc_grid);
                    write_image_stream(
                        writer, &cc_grid, cc_gw, 2, false, false, false, &cc_bm, &mut sc,
                    );
                }
            }
            let bm = sample_lit_bit_model_2d(&work, w);
            writer.write_bits(0, 1); // no more transforms
            write_image_stream(
                writer,
                &work,
                w,
                config.level,
                true,
                true,
                false,
                &bm,
                &mut sc,
            );
            return;
        }

        let pal = &pt.palette;
        let mut pal_deltas = Vec::with_capacity(pal.len());
        pal_deltas.push(pal[0]);
        for i in 1..pal.len() {
            pal_deltas.push(sub_pixels(pal[i], pal[i - 1]));
        }
        writer.write_bits(1, 1); // transform present
        writer.write_bits(3, 2); // ColorIndexing
        writer.write_bits((pal.len() - 1) as u32, 8);
        let pal_bm = sample_lit_bit_model(&pal_deltas);
        write_image_stream(
            writer,
            &pal_deltas,
            pal.len(),
            2,
            false,
            false,
            false,
            &pal_bm,
            &mut sc,
        );

        let idx_bm = sample_lit_bit_model_2d(&indices, w);
        writer.write_bits(0, 1); // end of transforms
        write_image_stream(
            writer,
            &indices,
            w,
            config.level,
            true,
            true,
            pal.len() >= 180,
            &idx_bm,
            &mut sc,
        );
        return;
    }

    if config.level >= 1 && is_incompressible_noise(argb, w) {
        writer.out.reserve(argb.len() * 3 + 512);
        writer.write_bits(0, 1); // no transforms
        writer.write_bits(0, 1); // no color cache
        writer.write_bits(0, 1); // no meta prefix

        let mut g_freqs = vec![0u32; NUM_LITERAL_CODES + NUM_LENGTH_CODES];
        let mut r_freqs = [0u32; NUM_LITERAL_CODES];
        let mut b_freqs = [0u32; NUM_LITERAL_CODES];
        let mut a_freqs = [0u32; NUM_LITERAL_CODES];
        let mut d_freqs = [0u32; NUM_DISTANCE_CODES];
        for &px in argb {
            g_freqs[((px >> 8) & 0xFF) as usize] += 1;
            r_freqs[((px >> 16) & 0xFF) as usize] += 1;
            b_freqs[(px & 0xFF) as usize] += 1;
            a_freqs[((px >> 24) & 0xFF) as usize] += 1;
        }
        d_freqs[0] = 1;

        let mut g_codes = vec![(0u32, 0u8); g_freqs.len()];
        let mut r_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut b_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut a_codes = [(0u32, 0u8); NUM_LITERAL_CODES];
        let mut d_codes = [(0u32, 0u8); NUM_DISTANCE_CODES];

        write_prefix_code(writer, &g_freqs, &mut g_codes, &mut sc);
        write_prefix_code(writer, &r_freqs, &mut r_codes, &mut sc);
        write_prefix_code(writer, &b_freqs, &mut b_codes, &mut sc);
        write_prefix_code(writer, &a_freqs, &mut a_codes, &mut sc);
        write_prefix_code(writer, &d_freqs, &mut d_codes, &mut sc);

        for &px in argb {
            let (gc, gl) = g_codes[((px >> 8) & 0xFF) as usize];
            let (rc, rl) = r_codes[((px >> 16) & 0xFF) as usize];
            let (bc, bl) = b_codes[(px & 0xFF) as usize];
            let (ac, al) = a_codes[((px >> 24) & 0xFF) as usize];
            writer.write_bits(gc, gl);
            writer.write_bits(rc, rl);
            writer.write_bits(bc, bl);
            writer.write_bits(ac, al);
        }
        return;
    }

    let mut work = argb.to_vec();
    let use_subg = config.level >= 1
        && (config.level < 2 || w < 4 || h < 4 || should_use_subtract_green(&work, w, h));
    if use_subg {
        writer.write_bits(1, 1);
        writer.write_bits(2, 2); // SubtractGreen
        apply_forward_subtract_green(&mut work);
    }

    if config.level >= 2 && w >= 4 && h >= 4 {
        // Fast check: when raw/SubG has many exact 2D repeats/runs, compare against Predictor!
        let nopred_est = if w >= 16 && h >= 16 {
            estimate_stream_cost_bits(&work, w, h)
        } else {
            f64::INFINITY
        };
        let size_bits = if w * h >= 524_288 { 5u8 } else { 4u8 };
        let (mut res, gw, grid) = apply_forward_predictor(&work, w, h, size_bits);
        let pred_only_est = if w >= 16 && h >= 16 {
            estimate_stream_cost_bits(&res, w, h)
                + u64_to_f64((gw * subsampled_size(h, size_bits) * 8) as u64)
        } else {
            0.0
        };
        let cc_opt =
            if config.level >= 4 && w >= 16 && h >= 16 && pred_only_est <= nopred_est * 1.15 {
                let cc_bits = if w * h >= 524_288 { 5u8 } else { 4u8 };
                try_apply_forward_cross_color(&mut res, w, h, cc_bits)
                    .map(|(cc_gw, cc_grid)| (cc_bits, cc_gw, cc_grid))
            } else {
                None
            };
        let pred_est = if cc_opt.is_some() && w >= 16 && h >= 16 {
            let overhead = u64_to_f64(
                ((gw * subsampled_size(h, size_bits) * 8)
                    + cc_opt
                        .as_ref()
                        .map_or(0, |(cb, cgw, _)| cgw * subsampled_size(h, *cb) * 24))
                    as u64,
            );
            estimate_stream_cost_bits(&res, w, h) + overhead
        } else {
            pred_only_est
        };
        if pred_est <= nopred_est {
            work = res;
            writer.write_bits(1, 1);
            writer.write_bits(0, 2); // Predictor
            writer.write_bits(u32::from(size_bits - 2), 3);
            let grid_bm = sample_lit_bit_model(&grid);
            write_image_stream(writer, &grid, gw, 2, false, false, false, &grid_bm, &mut sc);

            if let Some((cc_bits, cc_gw, cc_grid)) = cc_opt {
                writer.write_bits(1, 1);
                writer.write_bits(1, 2); // CrossColor
                writer.write_bits(u32::from(cc_bits - 2), 3);
                let cc_bm = sample_lit_bit_model(&cc_grid);
                write_image_stream(
                    writer, &cc_grid, cc_gw, 2, false, false, false, &cc_bm, &mut sc,
                );
            }
        }
    }

    let lit_bm = sample_lit_bit_model_2d(&work, w);
    writer.write_bits(0, 1); // no more transforms
    write_image_stream(
        writer,
        &work,
        w,
        config.level,
        true,
        true,
        false,
        &lit_bm,
        &mut sc,
    );
}

#[inline]
const fn packed_w_or(pw: usize) -> usize {
    pw
}

#[cfg(test)]
mod tests {
    use super::{
        BitReader, BitWriter, CachePolicy, HuffmanScratch, LitBitModel, NoCache, RawMatchToken,
        Vp8lEncodeConfig, Vp8lMemBudget, apply_cross_color_row_with_level,
        apply_pred_pass_with_level, decode_image_stream_u32_with_level, encode_vp8l_rgb,
        encode_vp8l_rgba, estimate_stream_cost_bits, eval_cache_bits_cost, find_rle_tokens,
        pack_argb_to_rgb_with_level, prepare_and_measure_stream, read_vp8l_stream_header,
        read_vp8l_transforms, sample_lit_bit_model_2d, try_apply_forward_cross_color,
        write_image_stream,
    };
    use tiff_simd::SimdLevel;

    #[test]
    fn test_vp8l_scalar_dispatch_fallbacks() {
        assert_eq!(NoCache::cache_get(&(), 0), 0);
        let mut rgba = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                rgba.extend_from_slice(&[
                    ((x * 7 + y * 3) & 255) as u8,
                    ((x * 5 + y * 11) & 255) as u8,
                    ((x * 13 + y * 2) & 255) as u8,
                    if (x + y) & 1 == 0 { 255 } else { 200 },
                ]);
            }
        }
        let vp8l = encode_vp8l_rgba(&rgba, 64, 64, 64 * 4, &Vp8lEncodeConfig::default()).unwrap();
        let mut br = BitReader::new(&vp8l[5..]);
        let mut budget = Vp8lMemBudget::new(16_384 * 16_384, Some(1usize << 20), None);
        let (cw, _) = read_vp8l_transforms(&mut br, 64, 64, &mut budget).unwrap();
        let hdr = read_vp8l_stream_header(&mut br, cw, 64, true, &mut budget).unwrap();
        let scalar_px =
            decode_image_stream_u32_with_level(&mut br, &hdr, cw, 64, SimdLevel::Scalar).unwrap();
        assert_eq!(scalar_px.len(), cw * 64);

        let tiny_rgb = [10u8, 20, 30, 10, 20, 30, 40, 50, 60, 10, 20, 30];
        let tiny_vp8l = encode_vp8l_rgb(
            &tiny_rgb,
            2,
            2,
            6,
            &Vp8lEncodeConfig {
                level: 0,
                exact: false,
            },
        )
        .unwrap();
        let mut br_t = BitReader::new(&tiny_vp8l[5..]);
        let mut b_t = Vp8lMemBudget::new(16_384 * 16_384, Some(1usize << 18), None);
        let (tcw, _) = read_vp8l_transforms(&mut br_t, 2, 2, &mut b_t).unwrap();
        let thdr = read_vp8l_stream_header(&mut br_t, tcw, 2, true, &mut b_t).unwrap();
        assert_eq!(
            decode_image_stream_u32_with_level(&mut br_t, &thdr, tcw, 2, SimdLevel::Scalar)
                .unwrap()
                .len(),
            tcw * 2
        );

        let mut mono = Vec::with_capacity(16 * 16 * 3);
        let mut rb_const = Vec::with_capacity(16 * 16 * 4);
        for i in 0..256u32 {
            mono.extend_from_slice(&[7, ((i * 17) & 255) as u8, 9]);
            rb_const.extend_from_slice(&[12, ((i * 13) & 255) as u8, 34, ((i * 7) & 255) as u8]);
        }
        for (data, w, h, stride, is_rgba) in [
            (&mono[..], 16u32, 16u32, 48usize, false),
            (&rb_const[..], 16, 16, 64, true),
        ] {
            let enc = if is_rgba {
                encode_vp8l_rgba(
                    data,
                    w,
                    h,
                    stride,
                    &Vp8lEncodeConfig {
                        level: 0,
                        exact: true,
                    },
                )
                .unwrap()
            } else {
                encode_vp8l_rgb(
                    data,
                    w,
                    h,
                    stride,
                    &Vp8lEncodeConfig {
                        level: 0,
                        exact: false,
                    },
                )
                .unwrap()
            };
            let mut b = BitReader::new(&enc[5..]);
            let mut bd = Vp8lMemBudget::new(16_384 * 16_384, Some(1usize << 18), None);
            let (cw2, _) = read_vp8l_transforms(&mut b, w as usize, h as usize, &mut bd).unwrap();
            let h2 = read_vp8l_stream_header(&mut b, cw2, h as usize, true, &mut bd).unwrap();
            assert_eq!(
                decode_image_stream_u32_with_level(&mut b, &h2, cw2, h as usize, SimdLevel::Scalar)
                    .unwrap()
                    .len(),
                cw2 * h as usize
            );
        }

        let mut row = vec![0xFF10_2030u32; 20];
        let grid = vec![0x0003_0405u32; 2];
        apply_cross_color_row_with_level(&mut row, &grid, 20, 16, SimdLevel::Scalar);
        let mut rgb = vec![0u8; 20 * 3];
        pack_argb_to_rgb_with_level(&row, &mut rgb, SimdLevel::Scalar);
        assert_eq!(rgb.len(), 60);
        let mut img = vec![0xFF01_0203u32; 64 * 3];
        let pdata: Vec<u32> = (0..16 * 3).map(|i| ((i as u32) & 15) << 8).collect();
        let ccdata = vec![0x0003_0405u32; 16 * 3];
        apply_pred_pass_with_level(
            &mut img,
            64,
            3,
            2,
            16,
            &pdata,
            (true, Some((2, 16, &ccdata)), false),
            (true, None, true),
            SimdLevel::Scalar,
        );
        apply_pred_pass_with_level(
            &mut img,
            64,
            3,
            2,
            16,
            &pdata,
            (true, Some((2, 16, &ccdata)), true),
            (true, Some((2, 16, &ccdata)), false),
            SimdLevel::Scalar,
        );
        apply_pred_pass_with_level(
            &mut img,
            64,
            3,
            2,
            16,
            &pdata,
            (false, None, true),
            (true, Some((2, 16, &ccdata)), true),
            SimdLevel::Scalar,
        );
        let mut img1 = vec![0xFF01_0203u32; 1];
        apply_pred_pass_with_level(
            &mut img1,
            1,
            1,
            2,
            1,
            &[11u32 << 8],
            (true, Some((2, 1, &[0])), true),
            (false, None, true),
            SimdLevel::Scalar,
        );

        let bm = sample_lit_bit_model_2d(&[], 0);
        assert_eq!(bm.avg_half_bits, 24);
        assert!(estimate_stream_cost_bits(&[], 0, 0).is_infinite());
        let tiny_rle = find_rle_tokens(
            &[1, 2],
            2,
            &LitBitModel {
                g: [6; 256],
                r: [6; 256],
                b: [6; 256],
                a: [6; 256],
                avg_half_bits: 24,
            },
            false,
        );
        assert_eq!(tiny_rle.len(), 2);

        let mut cc_small: Vec<u32> = (0..16 * 16)
            .map(|i| {
                0xFF00_0000
                    | (((i as u32 * 5) & 0xFF) << 16)
                    | (((i as u32 * 3) & 0xFF) << 8)
                    | ((i as u32 * 9) & 0xFF)
            })
            .collect();
        let _ = try_apply_forward_cross_color(&mut cc_small, 16, 16, 2);

        let mut sc = HuffmanScratch::new();
        let seq_px = vec![0xFF11_2233u32, 0xFF44_5566, 0xFF11_2233, 0xFF77_8899];
        let raw_toks = vec![
            RawMatchToken::Lit(seq_px[0]),
            RawMatchToken::Lit(seq_px[1]),
            RawMatchToken::Lit(seq_px[2]),
            RawMatchToken::Copy {
                len: 1,
                dist_code: 121,
            },
        ];
        assert!(eval_cache_bits_cost(&raw_toks, &seq_px, 4, 6, false, &mut sc) > 0.0);
        let (toks, meta_none, bits_cnt) =
            prepare_and_measure_stream(&raw_toks, &seq_px, 4, 5, 4, true, &mut sc);
        assert!(meta_none.is_none() && bits_cnt > 0 && toks.len() == 4);

        let mut rle_band = Vec::with_capacity(128 * 128 * 3);
        for y in 0..128u32 {
            for x in 0..128u32 {
                let b = (x >> 4) + (y >> 2) * 8;
                rle_band.extend_from_slice(&[
                    ((b * 13) & 255) as u8,
                    ((b * 37) & 255) as u8,
                    ((b * 59) & 255) as u8,
                ]);
            }
        }
        assert!(
            encode_vp8l_rgb(
                &rle_band,
                128,
                128,
                128 * 3,
                &Vp8lEncodeConfig {
                    level: 5,
                    exact: false
                }
            )
            .is_ok()
        );

        let sc_px: Vec<u32> = (0..128 * 128u32)
            .map(|i| 0xFF00_0000 | (((i.wrapping_mul(5) ^ (i >> 3)) & 0xFF) << 8))
            .collect();
        let sc_bm = sample_lit_bit_model_2d(&sc_px, 128);
        let mut bw = BitWriter::new(1024);
        write_image_stream(&mut bw, &sc_px, 128, 7, false, true, true, &sc_bm, &mut sc);
        assert!(!bw.finish().is_empty());

        let mut big = Vec::with_capacity(768 * 700 * 3);
        for y in 0..700u32 {
            for x in 0..768u32 {
                let v = ((x.wrapping_mul(3) ^ y.wrapping_mul(5)) & 0xFF) as u8;
                big.extend_from_slice(&[
                    v,
                    v.wrapping_add((x & 7) as u8),
                    v.wrapping_add((y & 15) as u8),
                ]);
            }
        }
        assert!(
            encode_vp8l_rgb(
                &big,
                768,
                700,
                768 * 3,
                &Vp8lEncodeConfig {
                    level: 4,
                    exact: false
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn cov_choose_meta_hbits() {
        assert_eq!(super::choose_meta_hbits(128, 128, 16_384), 4);
        assert_eq!(super::choose_meta_hbits(1024, 512, 524_288), 5);
        assert_eq!(super::choose_meta_hbits(16_383, 2, 32_766), 8);
        assert_eq!(super::choose_meta_hbits(100_000, 1, 100_000), 9);
    }
}
